//! SAM — Sparse Associative Memory language model: Moomenta's own talking core.
//!
//!   words so far ─hash─► sparse features ─bag─┐
//!   JEPA embedding of the previous line ──────┴► h  (d = 256)
//!   h += PKM_1(norm h);  h += PKM_2(norm h) …       ← each reads heads·k rows of a huge table
//!   next-word scores = O · norm(h)
//!
//! Compute per word is small and fixed; capacity (parameters) grows with disk, not with RAM
//! or compute. Training touches only the rows it used. Threads: examples in parallel, the
//! output layer split by rows (no locks), the huge tables behind 64 lock shards.
use crate::copyhead::{self, Copy};
use crate::recall::{self, Cand, Recall};
use crate::linalg::{axpy, dot, Rng};
use crate::pkm::{self, Pkm};
use crate::vocab::{Vocab, NL, UNK};
use appinfo::config;
use std::fs;
use std::path::{Path, PathBuf};

const BATCH: usize = 64;

#[derive(Clone, Copy)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub parts: usize,
    pub rows_log2: usize,
    pub heads: usize,
    pub k: usize,
    pub feat_log2: usize,
    pub vocab: usize,
}

impl Cfg {
    pub fn n(&self) -> usize {
        1 << (self.rows_log2 / self.parts)
    }
    pub fn rows(&self) -> u64 {
        (self.n() as u64).pow(self.parts as u32)
    }
    pub(crate) fn to_cfg(self) -> config::Config {
        [("d", self.d), ("layers", self.layers), ("parts", self.parts), ("rows_log2", self.rows_log2), ("heads", self.heads), ("k", self.k), ("feat_log2", self.feat_log2), ("vocab", self.vocab)]
            .iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }
    pub(crate) fn from_cfg(c: &config::Config, dflt: Cfg) -> Cfg {
        let g = |k: &str, v: usize| c.get(k).and_then(|x| x.parse().ok()).unwrap_or(v);
        let mut x = Cfg { d: g("d", dflt.d), layers: g("layers", dflt.layers), parts: g("parts", dflt.parts), rows_log2: g("rows_log2", dflt.rows_log2),
                          heads: g("heads", dflt.heads), k: g("k", dflt.k), feat_log2: g("feat_log2", dflt.feat_log2), vocab: g("vocab", dflt.vocab) };
        x.parts = x.parts.clamp(1, pkm::MAXP);
        x.rows_log2 = (x.rows_log2.clamp(x.parts, 16 * x.parts) / x.parts) * x.parts;
        x.d = (x.d.clamp(32, 2048) / x.parts) * x.parts;
        x
    }
}

pub struct Sam {
    pub cfg: Cfg,
    pub vocab: Vocab,
    pub zd: usize,
    pub(crate) e: Vec<f32>,
    pub(crate) wz: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub mems: Vec<Pkm>,
    pub(crate) o: Vec<f32>,
    pub copy: Copy,
    /// long-range recall pointer over the conversation (recall.rs)
    pub recall: Recall,
    pub(crate) c: Vec<f32>,
    pub tokens_seen: u64,
    pub lr: f32,
    pub lr_v: f32,
    /// Use word-order features of the previous line (off only for experiments).
    pub ordered: bool,
    /// Use match (copy/compare) features (off only for experiments).
    pub matching: bool,
    /// Use the recall pointer (off only for experiments: MOOMENTA_NO_RECALL).
    pub recalling: bool,
}

struct Ex {
    f: Vec<(u32, f32)>,
    z: usize,
    y: u32,
    /// copyable (slot, word) pairs at this position
    sl: Vec<(usize, u32)>,
    /// recall candidates at this position
    rc: Vec<Cand>,
    /// 1.0 = imitate; in reward learning, the advantage (+ more likely, − less likely).
    w: f32,
}

pub(crate) struct Fwd {
    h0: Vec<f32>,
    ys: Vec<(Vec<f32>, f32)>,
    caches: Vec<pkm::Cache>,
    pub(crate) hn: (Vec<f32>, f32),
}

fn mix(a: u64, b: u64) -> u64 {
    let mut h = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 29)
}

fn rms(x: &[f32]) -> (Vec<f32>, f32) {
    let r = (dot(x, x) / x.len() as f32 + 1e-5).sqrt();
    (x.iter().map(|v| v / r).collect(), r)
}

fn rms_back(y: &[f32], r: f32, dy: &[f32]) -> Vec<f32> {
    let m = dot(dy, y) / y.len() as f32;
    dy.iter().zip(y).map(|(d, y)| (d - y * m) / r).collect()
}

impl Sam {
    pub fn default_cfg(budget: u64, vocab: usize, rows_log2: usize) -> Cfg {
        Cfg { d: 256, layers: 2, parts: 4, rows_log2, heads: 4, k: 8, feat_log2: if budget > 2_000_000_000 { 18 } else { 16 }, vocab }
    }

    pub(crate) fn mem_file(dir: &Path, l: usize) -> PathBuf {
        dir.join(format!("mem-{}.bin", l))
    }

    /// Start from another core's language layers (vocabulary, word output, copy head, input
    /// projection; feature embeddings too when the shapes match). Memory tables stay its own.
    pub fn inherit(&mut self, from: &Sam) {
        if from.cfg.d != self.cfg.d || from.zd != self.zd || from.o.len() != self.o.len() {
            return;
        }
        self.vocab = from.vocab.clone();
        self.o.clone_from(&from.o);
        self.c.clone_from(&from.c);
        self.copy = from.copy.clone();
        self.recall = from.recall.clone();
        self.wz.clone_from(&from.wz);
        self.b.clone_from(&from.b);
        // features index rows by hash % size (a power of two): a smaller table is the bigger one
        // folded, rows that share their low bits averaged (exactly what collisions would merge)
        let (big, small) = (from.e.len(), self.e.len());
        if big >= small && big % small == 0 {
            let k = (big / small) as f32;
            self.e.iter_mut().for_each(|x| *x = 0.0);
            for (i, x) in from.e.iter().enumerate() {
                self.e[i % small] += x / k;
            }
        }
    }

    pub fn new(cfg: Cfg, zd: usize, dir: &Path, cache_bytes: u64, seed: u64) -> std::io::Result<Sam> {
        fs::create_dir_all(dir)?;
        let mut r = Rng::new(seed);
        let d = cfg.d;
        let per = cache_bytes / cfg.layers.max(1) as u64;
        let mut mems = Vec::new();
        for l in 0..cfg.layers {
            mems.push(Pkm::new(d, cfg.heads, cfg.parts, cfg.n(), cfg.k, &Self::mem_file(dir, l), per, &mut r)?);
        }
        let _ = config::save(&dir.join("core.cfg"), &cfg.to_cfg());
        Ok(Sam {
            cfg,
            vocab: Vocab::new(cfg.vocab),
            zd,
            e: (0..(1usize << cfg.feat_log2) * d).map(|_| r.normal() * 0.3).collect(),
            wz: (0..d * zd).map(|_| r.normal() / (zd as f32).sqrt()).collect(),
            b: vec![0.0; d],
            mems,
            o: (0..cfg.vocab * d).map(|_| r.normal() * 0.01).collect(),
            copy: Copy::new(d, &mut r),
            recall: Recall::new(d),
            c: vec![0.0; cfg.vocab],
            tokens_seen: 0,
            lr: std::env::var("MOOMENTA_LR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.002),
            lr_v: std::env::var("MOOMENTA_LRV").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
            ordered: std::env::var("MOOMENTA_NO_ORDER").is_err(),
            matching: std::env::var("MOOMENTA_NO_MATCH").is_err(),
            recalling: std::env::var("MOOMENTA_NO_RECALL").is_err(),
        })
    }

    /// Remove a model's tables (before making a new one under the same name).
    pub fn wipe(dir: &Path) {
        for l in 0..64 {
            let _ = fs::remove_file(Self::mem_file(dir, l));
        }
        let _ = fs::remove_file(dir.join("core.bin"));
    }

    /// RAM in use: dense parts + row caches.
    pub fn bytes(&self) -> u64 {
        let dense = self.e.len() + self.o.len() + self.wz.len() + self.mems.iter().map(|m| m.wq.len() + m.keys.len()).sum::<usize>();
        dense as u64 * 4 + self.mems.iter().map(|m| m.values.cached_bytes()).sum::<u64>()
    }

    pub fn set_cache(&self, bytes: u64) {
        for m in &self.mems {
            m.values.set_cache(bytes / self.mems.len().max(1) as u64);
        }
    }

    pub fn params(&self) -> u64 {
        (self.e.len() + self.o.len() + self.wz.len()) as u64 + self.mems.iter().map(|m| m.params()).sum::<u64>()
    }

    pub fn active_params_per_word(&self) -> u64 {
        let c = &self.cfg;
        (c.layers * c.heads * (c.d * c.d + c.parts * c.n() * c.d / c.parts + c.k * c.d)) as u64
    }

    pub fn disk_bytes(&self) -> u64 {
        self.mems.iter().map(|m| m.values.disk_bytes()).sum()
    }

    pub fn hit_rate(&self) -> f64 {
        let (h, m) = self.mems.iter().fold((0, 0), |a, x| (a.0 + x.values.hits.load(std::sync::atomic::Ordering::Relaxed), a.1 + x.values.misses.load(std::sync::atomic::Ordering::Relaxed)));
        h as f64 / (h + m).max(1) as f64
    }

    pub(crate) fn feats(&self, prev: &[u32], bag: &[u32]) -> Vec<(u32, f32)> {
        let m = 1u64 << self.cfg.feat_log2;
        let at = |k: usize| if prev.len() >= k { prev[prev.len() - k] as u64 } else { NL as u64 };
        let mut f = Vec::with_capacity(48 + bag.len());
        let mut push = |h: u64, v: f32| f.push(((h % m) as u32, v));
        push(mix(1, at(1)), 1.0);
        push(mix(2, at(2)), 0.7);
        push(mix(3, at(3)), 0.5);
        push(mix(5, mix(at(1), at(2))), 1.0);
        push(mix(6, mix(mix(at(1), at(2)), at(3))), 1.0);
        let since_nl = prev.iter().rev().take_while(|&&t| t != NL).count().min(20) as u64;
        push(mix(7, since_nl), 0.5);
        for (salt, lam) in [(10u64, 0.8f32), (11, 0.97)] {
            let mut w = 0.25;
            for k in 4..=32.min(prev.len()) {
                push(mix(salt, at(k)), w);
                w *= lam;
            }
        }
        let w = 0.6 / (bag.len().max(1) as f32).sqrt();
        for &t in bag {
            push(mix(8, t as u64), w);
        }
        // match signals (attention-like): "the word k back is the same as the word j from the
        // end of what was said". Value-free, so it works for words never seen in that role:
        // copying, comparing, knowing when a count reaches the number asked for.
        if self.matching {
            for k in 1..=3usize.min(prev.len()) {
                let t = prev[prev.len() - k];
                if t == NL {
                    continue;
                }
                for (j, &bt) in bag.iter().rev().take(16).enumerate() {
                    if bt == t {
                        push(mix(12, mix(k as u64, j as u64)), 1.0);
                    }
                }
            }
        }
        // word order of what was said: neighbouring pairs ("three plus", "plus four")
        if self.ordered {
            for p in bag.windows(2) {
                push(mix(9, mix(p[0] as u64, p[1] as u64)), w);
            }
        }
        f
    }

    /// Recall candidates after `prev` answering `bag` (role words are never offered).
    pub(crate) fn cands(&self, prev: &[u32], bag: &[u32]) -> Vec<Cand> {
        if !self.recalling {
            return vec![];
        }
        let roles: Vec<u32> = self.vocab.lookup("user bot").into_iter().filter(|&t| t != UNK).collect();
        recall::candidates(prev, bag, &roles)
    }

    /// Output boosts of the copy head and the recall pointer.
    pub(crate) fn boosts(&self, h: &[f32], sl: &[(usize, u32)], rc: &[Cand]) -> Vec<(u32, f32)> {
        let mut b = self.copy.boosts(h, sl);
        b.extend(self.recall.boosts(h, rc));
        b
    }

    /// Word ids of earlier conversation turns ("User: …" / "Bot: …" lines), newest last,
    /// at most the recall window.
    pub(crate) fn history_ids(&self, history: &str) -> Vec<u32> {
        let mut v = vec![NL];
        for line in history.lines().map(str::trim).filter(|l| !l.is_empty()) {
            v.extend(self.vocab.lookup(line));
            v.push(NL);
        }
        if v.len() > recall::WINDOW {
            v.drain(..v.len() - recall::WINDOW);
        }
        v
    }

    pub(crate) fn forward(&self, f: &[(u32, f32)], z: &[f32]) -> Fwd {
        let d = self.cfg.d;
        let mut h = self.b.clone();
        for &(i, v) in f {
            axpy(&mut h, v, &self.e[i as usize * d..(i as usize + 1) * d]);
        }
        for (k, hk) in h.iter_mut().enumerate() {
            *hk = (*hk + dot(&self.wz[k * self.zd..(k + 1) * self.zd], z)).tanh();
        }
        let h0 = h.clone();
        let (mut ys, mut caches) = (Vec::new(), Vec::new());
        for m in &self.mems {
            let (y, r) = rms(&h);
            let (out, c) = m.forward(&y);
            axpy(&mut h, 1.0, &out);
            ys.push((y, r));
            caches.push(c);
        }
        Fwd { h0, ys, caches, hn: rms(&h) }
    }

    /// Training positions of `text`. `learn[i]` false: line i (of the non-empty lines) is only
    /// read as context, not learned (it is already known), so the context stays complete.
    fn examples(&mut self, text: &str, grow: bool, embed: &dyn Fn(&str) -> Vec<f32>, zs: &mut Vec<Vec<f32>>, learn: Option<&[bool]>) -> Vec<Ex> {
        let mut out = Vec::new();
        let mut prev: Vec<u32> = vec![NL];
        let mut bag: Vec<u32> = vec![];
        zs.push(vec![0.0; self.zd]);
        for (li, line) in text.lines().map(str::trim).filter(|l| !l.is_empty()).enumerate() {
            let ids = self.vocab.encode(line, grow && learn.is_none_or(|m| m.get(li).copied().unwrap_or(true)));
            let on = learn.is_none_or(|m| m.get(li).copied().unwrap_or(true));
            for &y in ids.iter().chain(std::iter::once(&NL)) {
                if on && y != UNK {
                    out.push(Ex { f: self.feats(&prev, &bag), z: zs.len() - 1, y, sl: copyhead::slots(&prev, &bag), rc: self.cands(&prev, &bag), w: 1.0 });
                }
                prev.push(y);
            }
            if prev.len() > 2 * recall::WINDOW {
                prev.drain(..prev.len() - recall::WINDOW);
            }
            bag = ids;
            zs.push(embed(line));
        }
        out
    }

    /// Learn from text (`epochs` passes). Returns average loss (nats per word).
    /// Learn from text (`epochs` passes); lines whose `learn` flag is false are only read as
    /// context. Returns average loss (nats per word).
    pub fn train_masked(&mut self, text: &str, learn: Option<&[bool]>, epochs: usize, threads: usize, embed: &dyn Fn(&str) -> Vec<f32>, rng: &mut Rng) -> f32 {
        let mut zs = Vec::new();
        let mut ex = self.examples(text, true, embed, &mut zs, learn);
        let (mut tot, mut n) = (0.0, 0usize);
        for _ in 0..epochs {
            for i in (1..ex.len()).rev() {
                ex.swap(i, rng.below(i + 1));
            }
            for batch in ex.chunks(BATCH) {
                let l = self.step(batch, &zs, threads);
                // brake: if a batch is far worse than guessing, learning is unstable → slow down
                if !l.is_finite() || l / batch.len() as f32 > 2.0 * (self.vocab.len().max(2) as f32).ln() + 5.0 {
                    self.lr *= 0.7;
                    self.lr_v *= 0.7;
                }
                tot += if l.is_finite() { l } else { 0.0 };
                n += batch.len();
            }
        }
        self.tokens_seen += n as u64;
        tot / n.max(1) as f32
    }

    fn step(&mut self, batch: &[Ex], zs: &[Vec<f32>], threads: usize) -> f32 {
        let threads = threads.max(1);
        let per = batch.len().div_ceil(threads);
        // 1) forward, examples in parallel
        let fw: Vec<Fwd> = {
            let me = &*self;
            std::thread::scope(|sc| {
                let hs: Vec<_> = batch.chunks(per).map(|ch| sc.spawn(move || ch.iter().map(|e| me.forward(&e.f, &zs[e.z])).collect::<Vec<_>>())).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        };
        // 2) output layer, split by vocabulary rows
        let hs: Vec<&Vec<f32>> = fw.iter().map(|f| &f.hn.0).collect();
        let ys: Vec<(u32, f32)> = batch.iter().map(|e| (e.y, e.w)).collect();
        let extra: Vec<Vec<(u32, f32)>> = batch.iter().zip(&hs).map(|(e, h)| self.boosts(h, &e.sl, &e.rc)).collect();
        let (loss, mut dhn, gx) = crate::sam_out::step(&mut self.o, &mut self.c, self.cfg.d, self.vocab.len(), &hs, &ys, &extra, self.lr, threads);
        let (mut dwc, mut dbc) = (vec![0.0; self.copy.wc.len()], vec![0.0; self.copy.bc.len()]);
        let (mut dth, mut dwg) = (vec![0.0; recall::F], vec![0.0; self.cfg.d]);
        for ((e, h), (g, dh)) in batch.iter().zip(&hs).zip(gx.iter().zip(dhn.iter_mut())) {
            let (gc, gr) = g.split_at(e.sl.len());
            self.copy.backward(h, &e.sl, gc, &mut dwc, &mut dbc, dh);
            self.recall.backward(h, &e.rc, gr, &mut dth, &mut dwg, dh);
        }
        self.copy.apply(&dwc, &dbc, self.lr * 5.0);
        self.recall.apply(&dth, &dwg, self.lr * 5.0);
        // 3) backward through the memories, examples in parallel
        let (lr_v, nl) = (self.lr_v, self.mems.len());
        let results: Vec<(Vec<pkm::Grad>, Vec<Vec<f32>>)> = {
            let me = &*self;
            let (fw, dhn) = (&fw, &dhn);
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..batch.len()).step_by(per).map(|s0| sc.spawn(move || {
                    let mut g: Vec<pkm::Grad> = me.mems.iter().map(|m| m.zero_grad()).collect();
                    let mut das = Vec::new();
                    for i in s0..(s0 + per).min(fw.len()) {
                        let f = &fw[i];
                        let mut dh = rms_back(&f.hn.0, f.hn.1, &dhn[i]);
                        for l in (0..nl).rev() {
                            let (y, r) = &f.ys[l];
                            let dy = me.mems[l].backward(y, &f.caches[l], &dh, lr_v, &mut g[l]);
                            axpy(&mut dh, 1.0, &rms_back(y, *r, &dy));
                        }
                        das.push(dh.iter().zip(&f.h0).map(|(d, h)| (d * (1.0 - h * h)).clamp(-5.0, 5.0)).collect());
                    }
                    (g, das)
                })).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            })
        };
        // 4) apply dense + sparse-feature updates
        let (d, lr) = (self.cfg.d, self.lr);
        let lr_m = lr * 0.2 / (batch.len() as f32).sqrt();
        let mut das = Vec::with_capacity(batch.len());
        for (g, ds) in results {
            for (m, gl) in self.mems.iter_mut().zip(&g) {
                m.apply(gl, lr_m);
            }
            das.extend(ds);
        }
        for (e, da) in batch.iter().zip(&das) {
            axpy(&mut self.b, -lr, da);
            for &(i, v) in &e.f {
                axpy(&mut self.e[i as usize * d..(i as usize + 1) * d], -lr * v, da);
            }
            let z = &zs[e.z];
            for (k, &dk) in da.iter().enumerate() {
                if dk != 0.0 {
                    axpy(&mut self.wz[k * self.zd..(k + 1) * self.zd], -lr * 0.3 * dk, z);
                }
            }
        }
        loss
    }

    /// Sample a reply to a user line, after the earlier turns in `history` ("User: …" /
    /// "Bot: …" lines; may be empty): word ids (ending with <nl> if it finished).
    pub fn generate(&self, history: &str, user: &str, embed: &dyn Fn(&str) -> Vec<f32>, rng: &mut Rng, max: usize, temp: f32) -> Vec<u32> {
        let line = format!("User: {}", user.trim());
        let bag = self.vocab.lookup(&line);
        let z = embed(&line);
        let mut prev = self.history_ids(history);
        prev.extend(&bag);
        prev.push(NL);
        prev.extend(self.vocab.lookup("Bot:"));
        let start = prev.len();
        for _ in 0..max {
            let f = self.forward(&self.feats(&prev, &bag), &z);
            let boost = self.boosts(&f.hn.0, &copyhead::slots(&prev, &bag), &self.cands(&prev, &bag));
            let pick = crate::sam_out::sample(&self.o, &self.c, self.cfg.d, &self.vocab, &f.hn.0, &prev[start..], rng, temp, &boost);
            prev.push(pick);
            if pick == NL {
                break;
            }
        }
        prev[start..].to_vec()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let ids: Vec<u32> = ids.iter().copied().filter(|&t| t != NL).collect();
        self.vocab.decode(&ids)
    }

    /// Reward learning (policy gradient): each of Moomenta's own replies to `user` is made
    /// more likely (advantage > 0) or less likely (advantage < 0), word by word.
    pub fn reinforce(&mut self, user: &str, replies: &[(Vec<u32>, f32)], embed: &dyn Fn(&str) -> Vec<f32>, threads: usize) {
        let line = format!("User: {}", user.trim());
        let bag = self.vocab.encode(&line, false);
        let zs = vec![embed(&line)];
        let mut ex = Vec::new();
        for (ids, adv) in replies {
            if adv.abs() < 1e-4 {
                continue;
            }
            let mut prev = bag.clone();
            prev.push(NL);
            prev.extend(self.vocab.encode("Bot:", false));
            for &y in ids {
                ex.push(Ex { f: self.feats(&prev, &bag), z: 0, y, sl: copyhead::slots(&prev, &bag), rc: self.cands(&prev, &bag), w: adv.clamp(-1.0, 1.0) });
                prev.push(y);
            }
        }
        for batch in ex.chunks(BATCH) {
            self.step(batch, &zs, threads);
        }
    }
}
