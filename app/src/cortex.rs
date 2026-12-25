//! The cortex: many small learning modules ("columns") instead of one big talking core —
//! the Thousand Brains idea (Jeff Hawkins, Numenta) applied to Moomenta's training loop.
//!
//!   text block ──signature──► router ──wakes──► 1 column (learning) / up to k columns (answering)
//!   each column = a complete SAM core of its own, in its own files, learning only locally
//!
//! Low power, by design:
//!   * sparse wake-up — a cheap, fixed signature of the input (hashed words) is compared with
//!     each column's prototype; only the best one learns, only the few relevant ones answer.
//!     Cost per word stays the same however many columns exist.
//!   * learn only what surprises — before learning a piece, the column checks it (forward pass
//!     only, ~1/3 of a training step); pieces it already predicts well are skipped.
//!   * modules — a block nothing knows well starts a new column (up to `max_cols`, within the
//!     memory budget), so new topics do not overwrite old ones (catastrophic forgetting).
//!   * voting — when several columns wake up for a question, each proposes an answer and all of
//!     them score every proposal; the answer they agree on most wins.
//!
//! Columns share no weights, only the message format (words), like Monty's learning modules.
use crate::linalg::{dot, Rng};
use crate::router::{blocks, pieces, signature, SIG};
use crate::sam::{Cfg, Sam};
use crate::sam_eval::PieceLoss;
use appinfo::config;
use std::path::{Path, PathBuf};

/// A reply: which column wrote it, and its word ids (in that column's vocabulary).
pub type Reply = (usize, Vec<u32>);
type Embed<'a> = &'a dyn Fn(&str) -> Vec<f32>;

#[derive(Clone, Copy, Debug)]
pub struct Power {
    /// columns that may answer one question
    pub k: usize,
    /// skip a piece whose answer loss (nats/word) is below this
    pub skip: f32,
    /// below this similarity to every column, a block starts a new column
    pub novelty: f32,
}

impl Power {
    pub fn named(name: &str) -> Power {
        let p = Power::level(name);
        // experiments only: MOOMENTA_SKIP=0 learns everything again every time
        match std::env::var("MOOMENTA_SKIP").ok().and_then(|v| v.parse().ok()) {
            Some(skip) => Power { skip, ..p },
            None => p,
        }
    }

    fn level(name: &str) -> Power {
        match name {
            "low" => Power { k: 1, skip: 0.30, novelty: 0.35 },
            "full" => Power { k: 3, skip: 0.05, novelty: 0.35 },
            _ => Power { k: 2, skip: 0.15, novelty: 0.35 },
        }
    }
}

/// Threads to use for a power level (when the settings leave `threads` at 0 = automatic).
pub fn power_threads(name: &str, cores: usize) -> usize {
    match name {
        "low" => (cores / 4).max(1),
        "full" => cores,
        _ => (cores / 2).max(1),
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub learned: u64,
    pub skipped: u64,
    pub questions: u64,
    pub woken: u64,
}

pub struct Column {
    pub sam: Sam,
    pub proto: Vec<f32>,
    pub blocks: u64,
    pub loss: f32,
    pub label: String,
    pub dir: PathBuf,
    /// changed since the last save (only changed columns are written)
    pub dirty: std::cell::Cell<bool>,
}

pub struct Cortex {
    pub cols: Vec<Column>,
    pub max_cols: usize,
    pub power: Power,
    pub stats: Stats,
    dir: PathBuf,
    new_cfg: Cfg,
    cache: u64,
    seed: u64,
}

fn col_dir(dir: &Path, i: usize) -> PathBuf {
    if i == 0 { dir.to_path_buf() } else { dir.join(format!("col-{}", i)) }
}

impl Cortex {
    /// RAM one new column needs (dense parts), to size `max_cols` inside the budget.
    pub fn column_bytes(cfg: &Cfg, zd: usize) -> u64 {
        let d = cfg.d as u64;
        ((1u64 << cfg.feat_log2) * d + cfg.vocab as u64 * d + d * zd as u64 + cfg.layers as u64 * d * d * 4) * 4
    }

    pub fn new(first: Sam, dir: &Path, new_cfg: Cfg, max_cols: usize, power: Power, cache: u64) -> Cortex {
        let c0 = Column { sam: first, proto: vec![0.0; SIG], blocks: 0, loss: f32::NAN, label: String::new(), dir: dir.to_path_buf(), dirty: true.into() };
        Cortex { cols: vec![c0], max_cols: max_cols.max(1), power, stats: Stats::default(), dir: dir.to_path_buf(), new_cfg, cache, seed: 7 }
    }

    /// Loads the columns listed in cortex.cfg (column 0 is `first`, already loaded).
    pub fn load(first: Sam, dir: &Path, new_cfg: Cfg, max_cols: usize, power: Power, cache: u64) -> Cortex {
        let mut cx = Cortex::new(first, dir, new_cfg, max_cols, power, cache);
        let c = config::load(&dir.join("cortex.cfg"));
        let protos = std::fs::read(dir.join("cortex.bin")).unwrap_or_default();
        let n: usize = c.get("columns").and_then(|v| v.parse().ok()).unwrap_or(1);
        for i in 0..n {
            if i > 0 {
                let d = col_dir(dir, i);
                match Sam::load(&d, new_cfg, cache) {
                    Ok(s) => cx.cols.push(Column { sam: s, proto: vec![0.0; SIG], blocks: 0, loss: f32::NAN, label: String::new(), dir: d, dirty: false.into() }),
                    Err(_) => break,
                }
            }
            let col = cx.cols.last_mut().unwrap();
            let g = |k: &str| c.get(&format!("col{}.{}", i, k)).cloned().unwrap_or_default();
            col.blocks = g("blocks").parse().unwrap_or(0);
            col.loss = g("loss").parse().unwrap_or(f32::NAN);
            col.label = g("label");
            if protos.len() >= (i + 1) * SIG * 4 {
                for (k, x) in col.proto.iter_mut().enumerate() {
                    let o = (i * SIG + k) * 4;
                    *x = f32::from_le_bytes([protos[o], protos[o + 1], protos[o + 2], protos[o + 3]]);
                }
            }
        }
        if let Some(s) = c.get("learned").and_then(|v| v.parse().ok()) {
            cx.stats.learned = s;
        }
        if let Some(s) = c.get("skipped").and_then(|v| v.parse().ok()) {
            cx.stats.skipped = s;
        }
        cx.set_cache(cache);
        cx
    }

    pub fn save(&self) -> std::io::Result<()> {
        let mut c = config::Config::new();
        c.insert("columns".into(), self.cols.len().to_string());
        c.insert("learned".into(), self.stats.learned.to_string());
        c.insert("skipped".into(), self.stats.skipped.to_string());
        let mut protos = Vec::with_capacity(self.cols.len() * SIG * 4);
        for (i, col) in self.cols.iter().enumerate() {
            if col.dirty.get() || !col.dir.join("core.bin").is_file() {
                col.sam.save(&col.dir)?;
                col.dirty.set(false);
            }
            c.insert(format!("col{}.blocks", i), col.blocks.to_string());
            c.insert(format!("col{}.loss", i), if col.loss.is_finite() { format!("{:.4}", col.loss) } else { "nan".into() });
            c.insert(format!("col{}.label", i), col.label.replace(['\n', '='], " "));
            protos.extend(col.proto.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(self.dir.join("cortex.bin"), protos)?;
        config::save(&self.dir.join("cortex.cfg"), &c)
    }

    /// Removes every column but the first one's files (for a new model under the same name).
    pub fn wipe(dir: &Path) {
        for i in 1..256 {
            let _ = std::fs::remove_dir_all(col_dir(dir, i));
        }
        let _ = std::fs::remove_file(dir.join("cortex.cfg"));
        let _ = std::fs::remove_file(dir.join("cortex.bin"));
    }

    /// Similarity of a signature to every column that has learned something.
    fn sims(&self, sig: &[f32]) -> Vec<(usize, f32)> {
        let mut v: Vec<(usize, f32)> = self.cols.iter().enumerate().filter(|(_, c)| c.blocks > 0).map(|(i, c)| (i, dot(&c.proto, sig))).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// The columns that wake up for a question: the best match and those close to it (≤ k).
    pub fn wake(&self, user: &str) -> Vec<(usize, f32)> {
        let s = self.sims(&signature(user));
        let Some(&(_, best)) = s.first() else { return vec![(0, 1.0)] };
        s.into_iter().filter(|&(_, x)| x >= best - 0.12).take(self.power.k.max(1)).collect()
    }

    /// The column that learns a block (a new one if nothing knows it and there is room).
    fn route(&mut self, sig: &[f32], label: &str) -> usize {
        let s = self.sims(sig);
        let unused = self.cols.iter().position(|c| c.blocks == 0);
        let pick = match (s.first(), unused) {
            (Some(&(i, x)), _) if x >= self.power.novelty => i,
            (_, Some(i)) => i,
            (best, None) if self.cols.len() < self.max_cols => {
                let i = self.cols.len();
                let d = col_dir(&self.dir, i);
                Sam::wipe(&d);
                self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                match Sam::new(self.new_cfg, self.cols[0].sam.zd, &d, self.cache / (i as u64 + 1), self.seed) {
                    Ok(mut s) => {
                        s.inherit(&self.cols[0].sam); // starts knowing the basic language of column 0
                        self.cols.push(Column { sam: s, proto: vec![0.0; SIG], blocks: 0, loss: f32::NAN, label: String::new(), dir: d, dirty: true.into() });
                        self.set_cache(self.cache);
                        i
                    }
                    Err(e) => {
                        eprintln!("cannot start a new column in {}: {}", d.display(), e);
                        best.map(|b| b.0).unwrap_or(0)
                    }
                }
            }
            (best, None) => best.map(|b| b.0).unwrap_or(0),
        };
        let c = &mut self.cols[pick];
        let a = 1.0 / (c.blocks as f32 + 1.0).min(50.0);
        for (p, x) in c.proto.iter_mut().zip(sig) {
            *p = *p * (1.0 - a) + x * a;
        }
        let n = dot(&c.proto, &c.proto).sqrt().max(1e-6);
        c.proto.iter_mut().for_each(|p| *p /= n);
        if c.label.is_empty() {
            c.label = label.chars().take(60).collect();
        }
        c.blocks += 1;
        pick
    }

    /// Learn text: each block goes to one column; each pass learns only the pieces that
    /// column does not know yet. Returns the average loss of what was learned.
    pub fn train_text(&mut self, text: &str, epochs: usize, threads: usize, embed: Embed, rng: &mut Rng) -> f32 {
        let (mut tot, mut n) = (0.0, 0);
        for block in blocks(text) {
            let first = block.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().trim_start_matches("User:").trim().to_string();
            let ci = self.route(&signature(&block), &first);
            let (t, k) = self.learn_block(ci, &block, epochs, threads, embed, rng);
            tot += t;
            n += k;
        }
        if n == 0 { 0.0 } else { tot / n as f32 }
    }

    /// Learn general language into column 0, the base every new column starts from (fast start).
    pub fn train_base(&mut self, text: &str, epochs: usize, threads: usize, embed: Embed, rng: &mut Rng) -> f32 {
        let (mut tot, mut n) = (0.0, 0);
        for block in blocks(text) {
            let c = &mut self.cols[0];
            let sig = signature(&block);
            let a = 1.0 / (c.blocks as f32 + 1.0).min(50.0);
            for (p, x) in c.proto.iter_mut().zip(&sig) {
                *p = *p * (1.0 - a) + x * a;
            }
            let m = dot(&c.proto, &c.proto).sqrt().max(1e-6);
            c.proto.iter_mut().for_each(|p| *p /= m);
            c.blocks += 1;
            c.label = "basic language".into();
            let (t, k) = self.learn_block(0, &block, epochs, threads, embed, rng);
            tot += t;
            n += k;
        }
        if n == 0 { 0.0 } else { tot / n as f32 }
    }

    fn learn_block(&mut self, ci: usize, block: &str, epochs: usize, threads: usize, embed: Embed, rng: &mut Rng) -> (f32, usize) {
        let (mut tot, mut n) = (0.0, 0);
        let ps = pieces(block);
        for _ in 0..epochs {
            let col = &mut self.cols[ci];
            let fresh = col.sam.tokens_seen == 0;
            let refs: Vec<&str> = ps.iter().map(String::as_str).collect();
            let ls: Vec<PieceLoss> = if fresh { vec![] } else { col.sam.losses(&refs, embed, threads) };
            // known pieces are not learned again, but stay as context (long-range recall needs
            // what was said earlier, even if that part is already known)
            let mut learn: Vec<bool> = Vec::new();
            let mut any = false;
            for (i, p) in ps.iter().enumerate() {
                let known = ls.get(i).is_some_and(|l| l.unknown == 0 && l.n > 0 && l.mean < self.power.skip);
                let words = p.split_whitespace().count() as u64;
                if known { self.stats.skipped += words } else { self.stats.learned += words; any = true }
                learn.extend(p.lines().filter(|l| !l.trim().is_empty()).map(|_| !known));
            }
            if !any {
                break; // the column knows it all: no more passes needed
            }
            let l = col.sam.train_masked(&ps.join("\n"), Some(&learn), 1, threads, embed, rng);
            col.dirty.set(true);
            col.loss = if col.loss.is_finite() { col.loss * 0.8 + l * 0.2 } else { l };
            tot += l;
            n += 1;
        }
        (tot, n)
    }

    /// Proposals for a question from the awake columns, in turn (for exploration / rewards).
    pub fn propose(&mut self, user: &str, embed: Embed, rng: &mut Rng, max: usize, temp: f32, n: usize) -> Vec<Reply> {
        let w = self.wake(user);
        self.stats.questions += 1;
        self.stats.woken += w.len() as u64;
        (0..n).map(|i| { let c = w[i % w.len()].0; (c, self.cols[c].sam.generate("", user, embed, rng, max, temp)) }).collect()
    }

    /// One answer: every awake column proposes, all of them score every proposal (weighted by
    /// how well they match the question), and the most agreed-on proposal wins.
    /// The answer to `user` after the earlier turns `history` (may be empty): the awake
    /// columns each propose one and vote.
    pub fn answer(&mut self, history: &str, user: &str, embed: Embed, rng: &mut Rng, max: usize, temp: f32) -> Reply {
        let w = self.wake(user);
        self.stats.questions += 1;
        self.stats.woken += w.len() as u64;
        let props: Vec<Reply> = w.iter().map(|&(c, _)| (c, self.cols[c].sam.generate(history, user, embed, rng, max, temp))).collect();
        if props.len() == 1 {
            return props.into_iter().next().unwrap();
        }
        let top = w[0].1;
        let weights: Vec<f32> = w.iter().map(|&(_, s)| ((s - top) / 0.04).exp()).collect();
        let mut best = (f32::INFINITY, 0);
        for (pi, p) in props.iter().enumerate() {
            let text = self.decode(p);
            let score: f32 = w.iter().zip(&weights).map(|(&(c, _), wt)| wt * self.cols[c].sam.reply_loss(history, user, &text, embed)).sum::<f32>()
                / weights.iter().sum::<f32>();
            if score < best.0 {
                best = (score, pi);
            }
        }
        props.into_iter().nth(best.1).unwrap()
    }

    pub fn decode(&self, r: &Reply) -> String {
        self.cols[r.0].sam.decode(&r.1)
    }

    /// Rewards go to the column that wrote each reply.
    pub fn reinforce(&mut self, user: &str, replies: &[(Reply, f32)], embed: Embed, threads: usize) {
        for ci in 0..self.cols.len() {
            let mine: Vec<(Vec<u32>, f32)> = replies.iter().filter(|(r, _)| r.0 == ci).map(|(r, a)| (r.1.clone(), *a)).collect();
            if !mine.is_empty() {
                self.cols[ci].sam.reinforce(user, &mine, embed, threads);
                self.cols[ci].dirty.set(true);
            }
        }
    }

    /// Loss on text, each block scored by the column it would go to (no learning).
    pub fn eval_text(&self, text: &str, embed: Embed) -> f32 {
        let bs = blocks(text);
        let tot: f32 = bs.iter().map(|b| {
            let c = self.sims(&signature(b)).first().map(|x| x.0).unwrap_or(0);
            self.cols[c].sam.eval_text(b, embed)
        }).sum();
        tot / bs.len().max(1) as f32
    }

    /// Loss on the answers only (lines that are not "User:"), each block by its column.
    pub fn eval_answers(&self, text: &str, embed: Embed) -> f32 {
        let (mut tot, mut n) = (0.0, 0);
        for b in blocks(text) {
            let c = self.sims(&signature(&b)).first().map(|x| x.0).unwrap_or(0);
            let ps = pieces(&b);
            let refs: Vec<&str> = ps.iter().map(String::as_str).collect();
            for l in self.cols[c].sam.losses(&refs, embed, 4) {
                tot += l.mean * l.n as f32;
                n += l.n;
            }
        }
        tot / n.max(1) as f32
    }

    pub fn set_cache(&self, bytes: u64) {
        let n = self.cols.len().max(1) as u64;
        self.cols.iter().for_each(|c| c.sam.set_cache(bytes / n));
    }
    pub fn set_cache_budget(&mut self, bytes: u64) {
        self.cache = bytes;
        self.set_cache(bytes);
    }
    pub fn bytes(&self) -> u64 {
        self.cols.iter().map(|c| c.sam.bytes()).sum()
    }
    pub fn cached_bytes(&self) -> u64 {
        self.cols.iter().flat_map(|c| c.sam.mems.iter()).map(|m| m.values.cached_bytes()).sum()
    }
    pub fn params(&self) -> u64 {
        self.cols.iter().map(|c| c.sam.params()).sum()
    }
    /// Per word, one column works (the others sleep).
    pub fn active_params_per_word(&self) -> u64 {
        self.cols[0].sam.active_params_per_word()
    }
    pub fn disk_bytes(&self) -> u64 {
        self.cols.iter().map(|c| c.sam.disk_bytes()).sum()
    }
    pub fn hit_rate(&self) -> f64 {
        self.cols.iter().map(|c| c.sam.hit_rate()).sum::<f64>() / self.cols.len() as f64
    }
    pub fn tokens_seen(&self) -> u64 {
        self.cols.iter().map(|c| c.sam.tokens_seen).sum()
    }
    pub fn vocab_len(&self) -> usize {
        self.cols.iter().map(|c| c.sam.vocab.len()).max().unwrap_or(0)
    }
    pub fn cfg(&self) -> Cfg {
        self.cols[0].sam.cfg
    }
}
