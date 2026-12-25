//! One training step on a batch, spread over CPU threads (std::thread::scope).
//! Hand-written backprop through the small JEPA network in model.rs, plus a
//! VICReg-style variance term that keeps embeddings from collapsing.
use crate::features::Feats;
use crate::linalg::{axpy, dot, matvec_t_acc, norm, outer_acc};
use crate::model::Model;
use std::collections::HashSet;

pub struct Sample {
    pub ctx: Feats,
    pub tgt: Feats,
    pub rel: usize,
}

pub struct StepOut {
    pub loss: f32,
    pub losses: Vec<f32>,
    /// 1.0 = embeddings spread over all directions, 0.0 = collapsed.
    pub spread: f32,
    /// Unit target embeddings (for the search index).
    pub zt: Vec<Vec<f32>>,
}

#[derive(Default, Clone)]
struct Cache {
    h: Vec<f32>,
    zc: Vec<f32>,
    q: Vec<f32>,
    u: Vec<f32>,
    p: Vec<f32>,
    zt: Vec<f32>,
    dp: Vec<f32>,
    loss: f32,
}

const VAR_WEIGHT: f32 = 1.0;
const VAR_TARGET: f32 = 0.5;

fn forward(m: &Model, s: &Sample) -> Cache {
    let mut c = Cache::default();
    let (mut ht, mut zt) = (Vec::new(), Vec::new());
    m.tgt.forward(&s.tgt, &mut ht, &mut zt);
    let zn = norm(&zt).max(1e-8);
    c.zt = zt.iter().map(|v| v / zn).collect();
    m.enc.forward(&s.ctx, &mut c.h, &mut c.zc);
    m.pred.forward(&c.zc, s.rel, &mut c.q, &mut c.u, &mut c.p);
    let pn = norm(&c.p).max(1e-8);
    let ph: Vec<f32> = c.p.iter().map(|v| v / pn).collect();
    let cos = dot(&ph, &c.zt);
    c.loss = 2.0 - 2.0 * cos;
    // d loss / d p  through the normalisation: (-2 zt + 2 cos p̂) / |p|
    c.dp = c.zt.iter().zip(&ph).map(|(t, h)| (-2.0 * t + 2.0 * cos * h) / pn).collect();
    c
}

/// Per-thread gradient of the dense parameters (same order as Model::dense_mut).
fn zero_grads(m: &mut Model) -> Vec<Vec<f32>> {
    m.dense_mut().iter().map(|v| vec![0.0; v.len()]).collect()
}

/// Backprop one sample; returns d(loss)/d(hidden pre-activation) for the sparse E update.
fn backward(m: &Model, s: &Sample, c: &Cache, dzc_extra: &[f32], g: &mut [Vec<f32>]) -> Vec<f32> {
    let (e, p) = (&m.enc, &m.pred);
    // predictor: p = P2 u + c2
    outer_acc(&mut g[6], p.hid, &c.dp, &c.u);
    axpy(&mut g[7], 1.0, &c.dp);
    let mut du = vec![0.0; p.hid];
    matvec_t_acc(&p.p2, p.hid, &c.dp, &mut du);
    let da: Vec<f32> = du.iter().zip(&c.u).map(|(d, u)| d * (1.0 - u * u)).collect();
    outer_acc(&mut g[4], p.z, &da, &c.q);
    axpy(&mut g[5], 1.0, &da);
    let mut dq = dzc_extra.to_vec();
    matvec_t_acc(&p.p1, p.z, &da, &mut dq); // dq now = d/dq + variance term on z_ctx
    // relation vector gets only the predictor part
    let mut dr = vec![0.0; p.z];
    matvec_t_acc(&p.p1, p.z, &da, &mut dr);
    axpy(&mut g[3][s.rel * p.z..(s.rel + 1) * p.z], 1.0, &dr);
    // encoder: z = W2 h + b2
    outer_acc(&mut g[1], e.hid, &dq, &c.h);
    axpy(&mut g[2], 1.0, &dq);
    let mut dh = vec![0.0; e.hid];
    matvec_t_acc(&e.w2, e.hid, &dq, &mut dh);
    let da1: Vec<f32> = dh.iter().zip(&c.h).map(|(d, h)| d * (1.0 - h * h)).collect();
    axpy(&mut g[0], 1.0, &da1);
    da1
}

#[allow(clippy::needless_range_loop)]
pub fn step(m: &mut Model, batch: &[Sample], threads: usize) -> StepOut {
    let b = batch.len();
    let threads = threads.clamp(1, b.max(1));
    let per = b.div_ceil(threads);
    // 1) forward, in parallel
    let caches: Vec<Cache> = {
        let mr = &*m;
        std::thread::scope(|sc| {
            let hs: Vec<_> = batch.chunks(per).map(|ch| sc.spawn(move || ch.iter().map(|s| forward(mr, s)).collect::<Vec<_>>())).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    };
    // 2) variance term on z_ctx across the batch (anti-collapse)
    let zd = m.enc.z;
    let mut extra = vec![vec![0.0f32; zd]; b];
    let mut spread = 0.0;
    if b > 1 {
        for j in 0..zd {
            let mean = caches.iter().map(|c| c.zc[j]).sum::<f32>() / b as f32;
            let var = caches.iter().map(|c| (c.zc[j] - mean).powi(2)).sum::<f32>() / b as f32;
            let sd = (var + 1e-4).sqrt();
            if sd < VAR_TARGET {
                for (i, c) in caches.iter().enumerate() {
                    extra[i][j] = -VAR_WEIGHT / zd as f32 * (c.zc[j] - mean) / (b as f32 * sd) * b as f32;
                }
            }
            let tmean = caches.iter().map(|c| c.zt[j]).sum::<f32>() / b as f32;
            spread += caches.iter().map(|c| (c.zt[j] - tmean).powi(2)).sum::<f32>() / b as f32;
        }
    }
    let spread = spread.sqrt().min(1.0);
    // 3) backward, in parallel; each thread has its own dense gradient
    let template = zero_grads(m);
    type Grads = Vec<Vec<f32>>;
    let (grads, da1s): (Vec<Grads>, Vec<Grads>) = {
        let mr = &*m;
        let (cr, er, tr) = (&caches, &extra, &template);
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..b)
                .step_by(per)
                .map(|start| {
                    sc.spawn(move || {
                        let mut g = tr.clone();
                        let end = (start + per).min(b);
                        let d: Vec<Vec<f32>> = (start..end).map(|i| backward(mr, &batch[i], &cr[i], &er[i], &mut g)).collect();
                        (g, d)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).unzip()
        })
    };
    let mut g = template;
    for tg in grads {
        for (a, t) in g.iter_mut().zip(tg) {
            axpy(a, 1.0, &t);
        }
    }
    apply(m, batch, g, da1s.into_iter().flatten().collect());
    let losses: Vec<f32> = caches.iter().map(|c| c.loss).collect();
    StepOut { loss: losses.iter().sum::<f32>() / b.max(1) as f32, losses, spread, zt: caches.into_iter().map(|c| c.zt).collect() }
}

fn apply(m: &mut Model, batch: &[Sample], mut g: Vec<Vec<f32>>, da1s: Vec<Vec<f32>>) {
    let b = batch.len().max(1) as f32;
    let t = m.steps + 1;
    // dense: momentum SGD with global-norm clipping
    let gn: f32 = g.iter().map(|v| dot(v, v)).sum::<f32>().sqrt() / b;
    let scale = if gn > 5.0 { 5.0 / gn } else { 1.0 } / b;
    let (lr, ema) = (m.lr, m.ema);
    let mut vel = std::mem::take(&mut m.vel);
    for ((p, v), gr) in m.dense_mut().into_iter().zip(vel.iter_mut()).zip(g.iter_mut()) {
        for ((pi, vi), gi) in p.iter_mut().zip(v.iter_mut()).zip(gr.iter()) {
            *vi = 0.9 * *vi + gi * scale;
            *pi -= lr * *vi;
        }
    }
    m.vel = vel;
    // sparse rows of E: catch the target up, then SGD only on the touched rows
    let h = m.enc.hid;
    let mut touched = HashSet::new();
    for (s, da1) in batch.iter().zip(&da1s) {
        for &(i, v) in &s.ctx {
            let i = i as usize;
            if touched.insert(i) {
                m.catch_up_row(i, t - 1);
            }
            axpy(&mut m.enc.e[i * h..(i + 1) * h], -m.lr_sparse * v / b, da1);
        }
    }
    for &i in &touched {
        let (on, tg) = (&m.enc.e[i * h..(i + 1) * h], &mut m.tgt.e[i * h..(i + 1) * h]);
        for (x, o) in tg.iter_mut().zip(on) {
            *x = ema * *x + (1.0 - ema) * o;
        }
        m.last[i] = t;
    }
    // dense target parts: plain EMA
    let (on, tg) = (&m.enc, &mut m.tgt);
    for (x, o) in [(&mut tg.b1, &on.b1), (&mut tg.w2, &on.w2), (&mut tg.b2, &on.b2)] {
        for (a, c) in x.iter_mut().zip(o) {
            *a = ema * *a + (1.0 - ema) * c;
        }
    }
    m.steps = t;
}
