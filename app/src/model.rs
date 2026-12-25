//! JEPA-style world model, CPU only, small matrices.
//!
//!   context x ──Encoder──► z_ctx ──(+ relation r)──Predictor──► p
//!   target  y ──Target encoder (EMA of Encoder, no gradients)──► z_tgt
//!   loss = 2 − 2·cos(p, z_tgt)          (predict in latent space, not pixels/bytes)
//!
//! Encoder layer 1 is an embedding bag over hashed sparse features (sum of a few rows),
//! the rest are small dense matrices (≤ 512 × 512).
use crate::features::Feats;
use crate::linalg::{matvec, normalized, Rng};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Relations the predictor knows: what is the target, relative to the context?
pub const REL_NEXT: usize = 0; // the bytes that follow
pub const REL_ELSEWHERE: usize = 1; // another part of the same file
pub const REL_PATH: usize = 2; // the content of a file, given only its path
pub const RELS: usize = 3;

#[derive(Clone)]
pub struct Encoder {
    pub inp: usize,
    pub hid: usize,
    pub z: usize,
    pub e: Vec<f32>,  // inp × hid (row per feature)
    pub b1: Vec<f32>, // hid
    pub w2: Vec<f32>, // z × hid
    pub b2: Vec<f32>, // z
}

impl Encoder {
    fn new(inp: usize, hid: usize, z: usize, rng: &mut Rng) -> Self {
        let s2 = 1.0 / (hid as f32).sqrt();
        Encoder {
            inp,
            hid,
            z,
            e: (0..inp * hid).map(|_| rng.normal() * 0.8).collect(),
            b1: vec![0.0; hid],
            w2: (0..z * hid).map(|_| rng.normal() * s2).collect(),
            b2: vec![0.0; z],
        }
    }

    /// h = tanh(b1 + Σ v·E[i]),  out = W2 h + b2
    pub fn forward(&self, x: &Feats, h: &mut Vec<f32>, out: &mut Vec<f32>) {
        h.clear();
        h.extend_from_slice(&self.b1);
        for &(i, v) in x {
            let row = &self.e[i as usize * self.hid..(i as usize + 1) * self.hid];
            crate::linalg::axpy(h, v, row);
        }
        for v in h.iter_mut() {
            *v = v.tanh();
        }
        out.resize(self.z, 0.0);
        matvec(&self.w2, self.hid, h, &self.b2, out);
    }

    /// Unit-length embedding.
    pub fn embed(&self, x: &Feats) -> Vec<f32> {
        let (mut h, mut z) = (Vec::new(), Vec::new());
        self.forward(x, &mut h, &mut z);
        normalized(&z)
    }
}

#[derive(Clone)]
pub struct Predictor {
    pub z: usize,
    pub hid: usize,
    pub r: Vec<f32>,  // RELS × z
    pub p1: Vec<f32>, // hid × z
    pub c1: Vec<f32>, // hid
    pub p2: Vec<f32>, // z × hid
    pub c2: Vec<f32>, // z
}

impl Predictor {
    fn new(z: usize, hid: usize, rng: &mut Rng) -> Self {
        Predictor {
            z,
            hid,
            r: (0..RELS * z).map(|_| rng.normal() * 0.1).collect(),
            p1: (0..hid * z).map(|_| rng.normal() / (z as f32).sqrt()).collect(),
            c1: vec![0.0; hid],
            p2: (0..z * hid).map(|_| rng.normal() / (hid as f32).sqrt()).collect(),
            c2: vec![0.0; z],
        }
    }

    /// q = z_ctx + R[rel],  u = tanh(P1 q + c1),  p = P2 u + c2
    pub fn forward(&self, zc: &[f32], rel: usize, q: &mut Vec<f32>, u: &mut Vec<f32>, p: &mut Vec<f32>) {
        q.clear();
        q.extend(zc.iter().zip(&self.r[rel * self.z..(rel + 1) * self.z]).map(|(a, b)| a + b));
        u.resize(self.hid, 0.0);
        matvec(&self.p1, self.z, q, &self.c1, u);
        for v in u.iter_mut() {
            *v = v.tanh();
        }
        p.resize(self.z, 0.0);
        matvec(&self.p2, self.hid, u, &self.c2, p);
    }
}

pub struct Model {
    pub enc: Encoder,
    pub tgt: Encoder,
    pub pred: Predictor,
    /// Step at which each target row of E was last brought up to date (lazy EMA).
    pub last: Vec<u64>,
    pub steps: u64,
    pub ema: f32,
    pub lr: f32,
    pub lr_sparse: f32,
    /// Momentum buffers for the dense parameters (same order as `dense_mut`).
    pub vel: Vec<Vec<f32>>,
}

/// Choose a size that fits in about a quarter of the memory budget.
pub fn auto_dims(budget: u64) -> (usize, usize) {
    let cands = [(1 << 16, 384), (1 << 16, 256), (1 << 15, 256), (1 << 15, 192), (1 << 14, 128), (1 << 13, 64)];
    for (inp, hid) in cands {
        if bytes_for(inp, hid) <= budget / 4 {
            return (inp, hid);
        }
    }
    (1 << 12, 32)
}

/// Approximate RAM of a model: online + target E, lazy-EMA stamps, small dense parts ×3.
pub fn bytes_for(inp: usize, hid: usize) -> u64 {
    let z = (hid / 2).max(32);
    (inp * hid * 8 + inp * 8 + 12 * (hid * z * 3 + hid * 4)) as u64
}

impl Model {
    pub fn new(inp: usize, hid: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let z = (hid / 2).max(32);
        let enc = Encoder::new(inp, hid, z, &mut rng);
        let pred = Predictor::new(z, hid, &mut rng);
        let mut m = Model { tgt: enc.clone(), enc, pred, last: vec![0; inp], steps: 0, ema: 0.99, lr: 0.05, lr_sparse: 0.5, vel: vec![] };
        m.vel = m.dense_mut().iter().map(|v| vec![0.0; v.len()]).collect();
        m
    }

    pub fn bytes(&self) -> u64 {
        bytes_for(self.enc.inp, self.enc.hid)
    }

    pub fn params(&self) -> usize {
        let e = &self.enc;
        let p = &self.pred;
        e.e.len() + e.b1.len() + e.w2.len() + e.b2.len() + p.r.len() + p.p1.len() + p.c1.len() + p.p2.len() + p.c2.len()
    }

    /// Dense trainable parameters (order shared with train::Grad and `vel`).
    pub fn dense_mut(&mut self) -> [&mut Vec<f32>; 8] {
        let (e, p) = (&mut self.enc, &mut self.pred);
        [&mut e.b1, &mut e.w2, &mut e.b2, &mut p.r, &mut p.p1, &mut p.c1, &mut p.p2, &mut p.c2]
    }

    /// Bring target row `i` up to date with the online row (it has not changed since `last[i]`).
    pub fn catch_up_row(&mut self, i: usize, upto: u64) {
        let gap = upto.saturating_sub(self.last[i]);
        if gap == 0 {
            return;
        }
        let f = self.ema.powi(gap.min(10_000) as i32);
        let h = self.enc.hid;
        let (on, tg) = (&self.enc.e[i * h..(i + 1) * h], &mut self.tgt.e[i * h..(i + 1) * h]);
        for (t, o) in tg.iter_mut().zip(on) {
            *t = o + (*t - o) * f;
        }
        self.last[i] = upto;
    }

    /// Make the whole target encoder current (before saving or searching).
    pub fn flush(&mut self) {
        let s = self.steps;
        for i in 0..self.enc.inp {
            self.catch_up_row(i, s);
        }
    }

    // ---------- save / load (plain little-endian f32, written atomically) ----------

    pub fn save(&mut self, path: &Path) -> std::io::Result<()> {
        self.flush();
        if let Some(d) = path.parent() {
            fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        {
            let mut w = BufWriter::new(fs::File::create(&tmp)?);
            w.write_all(b"CPUMIND1")?;
            for v in [self.enc.inp, self.enc.hid, self.enc.z, self.pred.hid] {
                w.write_all(&(v as u32).to_le_bytes())?;
            }
            w.write_all(&self.steps.to_le_bytes())?;
            for a in self.arrays() {
                for x in a {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
            w.flush()?;
        }
        fs::rename(tmp, path)
    }

    fn arrays(&self) -> [&Vec<f32>; 13] {
        let (e, t, p) = (&self.enc, &self.tgt, &self.pred);
        [&e.e, &e.b1, &e.w2, &e.b2, &t.e, &t.b1, &t.w2, &t.b2, &p.r, &p.p1, &p.c1, &p.p2, &p.c2]
    }

    pub fn load(path: &Path) -> std::io::Result<Model> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut r = BufReader::new(fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"CPUMIND1" {
            return Err(bad("not a Moomenta model file"));
        }
        let mut u = [0u8; 4];
        let mut dims = [0usize; 4];
        for d in dims.iter_mut() {
            r.read_exact(&mut u)?;
            *d = u32::from_le_bytes(u) as usize;
        }
        let mut s8 = [0u8; 8];
        r.read_exact(&mut s8)?;
        let [inp, hid, _z, _ph] = dims;
        if inp == 0 || hid == 0 || inp > 1 << 24 || hid > 4096 {
            return Err(bad("model dimensions look wrong"));
        }
        let mut m = Model::new(inp, hid, 1);
        if m.enc.z != dims[2] || m.pred.hid != dims[3] {
            return Err(bad("model shape not supported by this version"));
        }
        m.steps = u64::from_le_bytes(s8);
        let (e, t, p) = (&mut m.enc, &mut m.tgt, &mut m.pred);
        for a in [&mut e.e, &mut e.b1, &mut e.w2, &mut e.b2, &mut t.e, &mut t.b1, &mut t.w2, &mut t.b2, &mut p.r, &mut p.p1, &mut p.c1, &mut p.p2, &mut p.c2] {
            let mut buf = vec![0u8; a.len() * 4];
            r.read_exact(&mut buf)?;
            for (x, c) in a.iter_mut().zip(buf.chunks_exact(4)) {
                *x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        m.last = vec![m.steps; inp];
        Ok(m)
    }
}
