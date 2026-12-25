//! Output layer of the core: next-word scores over the vocabulary.
//! Training splits the rows of O across threads: each thread updates only its own rows and
//! returns its share of d(loss)/dh — no locks, no data races.
use crate::linalg::{axpy, dot, Rng};
use crate::vocab::{Vocab, NL, UNK};

/// One batch: returns (summed loss, d loss / d h for each example). Updates O and c.
#[allow(clippy::too_many_arguments)]
pub fn step(o: &mut [f32], c: &mut [f32], d: usize, v: usize, hs: &[&Vec<f32>], ys: &[(u32, f32)], extra: &[Vec<(u32, f32)>], lr: f32, threads: usize) -> (f32, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let bn = hs.len();
    let rows = v.div_ceil(threads.max(1)).max(64);
    let mut l = vec![0f32; v * bn]; // L[r][b]
    {
        let (o, c) = (&*o, &*c);
        std::thread::scope(|sc| {
            for (ci, chunk) in l.chunks_mut(rows * bn).enumerate() {
                sc.spawn(move || {
                    for (k, out) in chunk.chunks_mut(bn).enumerate() {
                        let r = ci * rows + k;
                        let w = &o[r * d..(r + 1) * d];
                        for (b, x) in out.iter_mut().enumerate() {
                            *x = c[r] + dot(w, hs[b]);
                        }
                    }
                });
            }
        });
    }
    // copy-head boosts
    for (b, ex) in extra.iter().enumerate() {
        for &(t, x) in ex {
            l[t as usize * bn + b] += x;
        }
    }
    let mut loss = 0.0;
    for (b, &(y, w)) in ys.iter().enumerate() {
        let mx = (0..v).map(|r| l[r * bn + b]).fold(f32::MIN, f32::max);
        let s: f32 = (0..v).map(|r| (l[r * bn + b] - mx).exp()).sum();
        loss += mx + s.ln() - l[y as usize * bn + b];
        for r in 0..v {
            l[r * bn + b] = w * (l[r * bn + b] - mx).exp() / s;
        }
        l[y as usize * bn + b] -= w;
    }
    let gx: Vec<Vec<f32>> = extra.iter().enumerate().map(|(b, ex)| ex.iter().map(|&(t, _)| l[t as usize * bn + b]).collect()).collect();
    let dh = std::thread::scope(|sc| {
        let hands: Vec<_> = l
            .chunks(rows * bn)
            .zip(o[..v * d].chunks_mut(rows * d))
            .zip(c[..v].chunks_mut(rows))
            .map(|((lg, ow), cw)| {
                sc.spawn(move || {
                    let mut dh = vec![vec![0f32; d]; bn];
                    for (k, g) in lg.chunks(bn).enumerate() {
                        let w = &mut ow[k * d..(k + 1) * d];
                        for (b, &gb) in g.iter().enumerate() {
                            if gb.abs() > 1e-6 {
                                axpy(&mut dh[b], gb, w);
                            }
                        }
                        for (b, &gb) in g.iter().enumerate() {
                            if gb.abs() > 1e-6 {
                                axpy(w, -lr * gb, hs[b]);
                            }
                        }
                        cw[k] -= lr * g.iter().sum::<f32>();
                    }
                    dh
                })
            })
            .collect();
        let mut tot = vec![vec![0f32; d]; bn];
        for h in hands {
            for (t, x) in tot.iter_mut().zip(h.join().unwrap()) {
                axpy(t, 1.0, &x);
            }
        }
        tot
    });
    (loss, dh, gx)
}

/// Pick the next word: temperature `temp`, top-20, recent words discouraged.
#[allow(clippy::too_many_arguments)]
pub fn sample(o: &[f32], c: &[f32], d: usize, vocab: &Vocab, h: &[f32], recent: &[u32], rng: &mut Rng, temp: f32, extra: &[(u32, f32)]) -> u32 {
    let v = vocab.len();
    let mut l: Vec<(f32, u32)> = (0..v).map(|r| (c[r] + dot(&o[r * d..(r + 1) * d], h), r as u32)).collect();
    for &(t, x) in extra {
        l[t as usize].0 += x;
    }
    l[UNK as usize].0 = f32::MIN;
    for &t in recent.iter().rev().take(8) {
        if t as usize >= 2 && vocab.words[t as usize].chars().all(char::is_alphanumeric) {
            l[t as usize].0 -= 1.5;
        }
    }
    let top = 20.min(l.len());
    l.select_nth_unstable_by(top - 1, |a, b| b.0.total_cmp(&a.0));
    l.truncate(top);
    let mx = l.iter().map(|x| x.0).fold(f32::MIN, f32::max);
    let ps: Vec<f32> = l.iter().map(|(x, _)| ((x - mx) / temp.max(0.05)).exp()).collect();
    let mut u = rng.f32() * ps.iter().sum::<f32>();
    for (p, (_, t)) in ps.iter().zip(&l) {
        u -= p;
        if u <= 0.0 {
            return *t;
        }
    }
    l.first().map(|x| x.1).unwrap_or(NL)
}

/// −log p(y | h): loss of one position, no learning.
#[allow(clippy::too_many_arguments)]
pub fn nll(o: &[f32], c: &[f32], d: usize, v: usize, h: &[f32], y: u32, extra: &[(u32, f32)]) -> f32 {
    let mut l: Vec<f32> = (0..v).map(|r| c[r] + dot(&o[r * d..(r + 1) * d], h)).collect();
    for &(t, x) in extra {
        l[t as usize] += x;
    }
    let mx = l.iter().cloned().fold(f32::MIN, f32::max);
    mx + l.iter().map(|x| (x - mx).exp()).sum::<f32>().ln() - l[y as usize]
}
