//! Product-key memory layer: a huge table of value rows, of which each word reads only
//! `heads × k` rows (directed, minimal activation).
//!
//! The address of a row has `parts` digits, each 0..n. A query is cut into `parts` pieces,
//! each piece is compared with only n small sub-keys, and a beam joins the best digits.
//! Rows = n^parts: n = 256, parts = 4 → 4.3 billion rows; with d = 256 that is 1.1 trillion
//! parameters in one layer, yet a word costs ~ heads·parts·n·(d/parts) multiply-adds.
use crate::linalg::{axpy, dot, Rng};
use crate::rowstore::RowStore;
use std::path::Path;

pub const MAXP: usize = 8;

pub struct Pkm {
    pub d: usize,
    pub heads: usize,
    pub parts: usize,
    pub n: usize,
    pub k: usize,
    pub dp: usize,
    pub wq: Vec<f32>,   // heads × d × d
    pub keys: Vec<f32>, // heads × parts × n × dp
    pub values: RowStore,
}

pub struct Sel {
    pub row: u64,
    pub idx: [u16; MAXP],
    pub w: f32,
    pub v: Vec<f32>,
}

pub struct Cache {
    pub q: Vec<Vec<f32>>,   // per head
    pub sel: Vec<Vec<Sel>>, // per head
}

/// Dense gradients of one layer (per thread, summed later).
pub struct Grad {
    pub wq: Vec<f32>,
    pub keys: Vec<f32>,
}

impl Pkm {
    #[allow(clippy::too_many_arguments)]
    pub fn new(d: usize, heads: usize, parts: usize, n: usize, k: usize, file: &Path, cache_bytes: u64, rng: &mut Rng) -> std::io::Result<Pkm> {
        assert!(parts <= MAXP && d.is_multiple_of(parts) && n <= 1 << 16);
        let dp = d / parts;
        let rows = (n as u64).pow(parts as u32);
        Ok(Pkm {
            d,
            heads,
            parts,
            n,
            k,
            dp,
            wq: (0..heads * d * d).map(|_| rng.normal() / (d as f32).sqrt()).collect(),
            keys: (0..heads * parts * n * dp).map(|_| rng.normal() / (dp as f32).sqrt()).collect(),
            values: RowStore::open(file, rows, d, cache_bytes)?,
        })
    }

    pub fn params(&self) -> u64 {
        self.values.rows * self.d as u64 + (self.wq.len() + self.keys.len()) as u64
    }

    pub fn zero_grad(&self) -> Grad {
        Grad { wq: vec![0.0; self.wq.len()], keys: vec![0.0; self.keys.len()] }
    }

    fn key(&self, h: usize, p: usize, j: usize) -> &[f32] {
        let o = ((h * self.parts + p) * self.n + j) * self.dp;
        &self.keys[o..o + self.dp]
    }

    /// x is the (normalised) input. Returns Σ_heads Σ_selected w · value.
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Cache) {
        let (d, k) = (self.d, self.k);
        let mut out = vec![0.0; d];
        let mut cache = Cache { q: Vec::with_capacity(self.heads), sel: Vec::with_capacity(self.heads) };
        for h in 0..self.heads {
            let w = &self.wq[h * d * d..(h + 1) * d * d];
            let q: Vec<f32> = (0..d).map(|r| dot(&w[r * d..(r + 1) * d], x)).collect();
            // beam over the address digits
            let mut beam: Vec<(f32, [u16; MAXP])> = vec![(0.0, [0; MAXP])];
            for p in 0..self.parts {
                let qp = &q[p * self.dp..(p + 1) * self.dp];
                let mut s: Vec<(f32, u16)> = (0..self.n).map(|j| (dot(qp, self.key(h, p, j)), j as u16)).collect();
                let kk = k.min(s.len());
                s.select_nth_unstable_by(kk - 1, |a, b| b.0.total_cmp(&a.0));
                s.truncate(kk);
                let mut next = Vec::with_capacity(beam.len() * kk);
                for (bs, bi) in &beam {
                    for &(ss, j) in &s {
                        let mut idx = *bi;
                        idx[p] = j;
                        next.push((bs + ss, idx));
                    }
                }
                let keep = k.min(next.len());
                next.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
                next.truncate(keep);
                beam = next;
            }
            let mx = beam.iter().map(|b| b.0).fold(f32::MIN, f32::max);
            let z: f32 = beam.iter().map(|b| (b.0 - mx).exp()).sum();
            let mut sel = Vec::with_capacity(beam.len());
            for (s, idx) in beam {
                let row = idx[..self.parts].iter().fold(0u64, |a, &j| a * self.n as u64 + j as u64);
                let mut v = vec![0.0; d];
                self.values.read(row, &mut v);
                let w = (s - mx).exp() / z;
                axpy(&mut out, w, &v);
                sel.push(Sel { row, idx, w, v });
            }
            cache.q.push(q);
            cache.sel.push(sel);
        }
        (out, cache)
    }

    /// Back-propagate `dout`; value rows are updated right away (sparse SGD),
    /// dense gradients go to `g`. Returns d(loss)/dx.
    pub fn backward(&self, x: &[f32], c: &Cache, dout: &[f32], lr_v: f32, g: &mut Grad) -> Vec<f32> {
        let d = self.d;
        let mut dx = vec![0.0; d];
        for h in 0..self.heads {
            let sel = &c.sel[h];
            let gs: Vec<f32> = sel.iter().map(|s| dot(dout, &s.v)).collect();
            let mean: f32 = sel.iter().zip(&gs).map(|(s, g)| s.w * g).sum();
            let mut dq = vec![0.0; d];
            for (s, &gi) in sel.iter().zip(&gs) {
                self.values.add(s.row, -lr_v * s.w, dout);
                let ds = s.w * (gi - mean);
                if ds == 0.0 {
                    continue;
                }
                for p in 0..self.parts {
                    let j = s.idx[p] as usize;
                    let o = ((h * self.parts + p) * self.n + j) * self.dp;
                    axpy(&mut g.keys[o..o + self.dp], ds, &c.q[h][p * self.dp..(p + 1) * self.dp]);
                    axpy(&mut dq[p * self.dp..(p + 1) * self.dp], ds, self.key(h, p, j));
                }
            }
            let w = &self.wq[h * d * d..(h + 1) * d * d];
            for (r, &dr) in dq.iter().enumerate() {
                if dr != 0.0 {
                    axpy(&mut g.wq[h * d * d + r * d..h * d * d + (r + 1) * d], dr, x);
                    axpy(&mut dx, dr, &w[r * d..(r + 1) * d]);
                }
            }
        }
        dx
    }

    pub fn apply(&mut self, g: &Grad, lr: f32) {
        axpy(&mut self.wq, -lr, &g.wq);
        axpy(&mut self.keys, -lr, &g.keys);
    }
}
