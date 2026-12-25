//! The agent: a model + an environment + a memory of what it has seen (the index).
//! It learns continually from its own stream of experience, chooses where to look
//! next by curiosity (prediction error), and keeps everything inside the memory budget.
use crate::env::{Env, CHUNK};
use crate::linalg::{dot, normalized, Rng};
use crate::memory::{human, Budget, Mem};
use crate::model::{Model, REL_PATH};
use crate::cortex::Cortex;
use crate::train;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

pub struct Entry {
    pub file: Arc<str>,
    pub offset: u64,
    pub preview: String,
    pub z: Vec<f32>,
}

#[derive(Default)]
pub struct Index {
    pub entries: Vec<Entry>,
    map: HashMap<(Arc<str>, u64), usize>,
    pub cap: usize,
}

impl Index {
    fn insert(&mut self, e: Entry, rng: &mut Rng) {
        let key = (e.file.clone(), e.offset / CHUNK as u64);
        if let Some(&i) = self.map.get(&key) {
            self.entries[i] = e;
        } else if self.entries.len() < self.cap {
            self.map.insert(key, self.entries.len());
            self.entries.push(e);
        } else if self.cap > 0 {
            let i = rng.below(self.entries.len());
            let old = &self.entries[i];
            self.map.remove(&(old.file.clone(), old.offset / CHUNK as u64));
            self.map.insert(key, i);
            self.entries[i] = e;
        }
    }

    fn retain(&mut self, keep: impl Fn(&Entry) -> bool, max: usize) {
        let mut v = std::mem::take(&mut self.entries);
        v.retain(|e| keep(e));
        v.truncate(max);
        self.map = v.iter().enumerate().map(|(i, e)| ((e.file.clone(), e.offset / CHUNK as u64), i)).collect();
        self.entries = v;
    }

    pub fn search(&self, z: &[f32], k: usize) -> Vec<(f32, &Entry)> {
        let mut v: Vec<(f32, &Entry)> = self.entries.iter().map(|e| (dot(z, &e.z), e)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        v.truncate(k);
        v
    }

    fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| (e.z.len() * 4 + e.preview.len() + 96) as u64).sum()
    }
}

pub struct Brain {
    pub name: String,
    pub model: Model,
    pub core: Cortex,
    pub env: Option<Env>,
    pub env_name: String,
    pub index: Index,
    pub mem: Mem,
    pub budget: Budget,
    pub threads: usize,
    pub batch: usize,
    pub last_loss: f32,
    pub last_spread: f32,
    /// the chat so far (user, reply), oldest first, kept within the recall window
    pub convo: Vec<(String, String)>,
    pub(crate) rng: Rng,
}

impl Brain {
    pub fn new(name: String, model: Model, core: Cortex, mem: Mem, threads: usize, batch: usize) -> Brain {
        let mut b = Brain {
            name,
            model,
            core,
            env: None,
            env_name: String::new(),
            index: Index::default(),
            mem,
            budget: Budget::default(),
            threads,
            batch,
            last_loss: f32::NAN,
            last_spread: f32::NAN,
            convo: Vec::new(),
            rng: Rng::from_time(),
        };
        b.rebalance();
        b
    }

    pub fn set_env(&mut self, name: String, env: Env) {
        self.index = Index { cap: self.index.cap, ..Default::default() };
        self.env = Some(env);
        self.env_name = name;
        self.rebalance();
    }

    /// Re-measure memory and size the index / file list to fit the budget.
    pub fn rebalance(&mut self) {
        self.budget = self.mem.measure();
        let free = self.budget.budget.saturating_sub(self.model.bytes() + self.core.bytes() + 48_000_000);
        let entry = (self.model.enc.z * 4 + 70 + 96) as u64;
        let cached = self.core.cached_bytes();
        let free = free + cached; // the cache is part of what we may hand out
        self.core.set_cache_budget((free as f64 * 0.5) as u64);
        let icap = ((free as f64 * 0.3) as u64 / entry) as usize;
        let fcap = (((free as f64 * 0.15) as u64 / 160) as usize).max(1000);
        if let Some(env) = &self.env {
            env.cap.store(fcap, Ordering::Relaxed);
        }
        self.index.cap = icap;
        if self.index.entries.len() > icap {
            self.index.retain(|_| true, icap);
        }
    }

    /// Take in the newest folder scan; forget memories of files that disappeared.
    pub fn sync_env(&mut self) {
        if let Some(gone) = self.env.as_mut().and_then(|e| e.poll()) {
            if !gone.is_empty() {
                let gone: HashSet<Arc<str>> = gone.into_iter().collect();
                self.index.retain(|e| !gone.contains(&e.file), usize::MAX);
            }
        }
    }

    pub fn used_bytes(&self) -> u64 {
        let files = self.env.as_ref().map(|e| e.files.iter().map(|f| f.rel.len() as u64 + 64).sum()).unwrap_or(0);
        self.model.bytes() + self.core.bytes() + self.index.bytes() + files
    }

    /// Up to `n` learning steps on the environment (one short burst of a job). Returns the
    /// number of steps done: 0 means the folder has nothing to learn from right now.
    pub fn learn_steps(&mut self, n: usize) -> usize {
        let dim = self.model.enc.inp;
        self.sync_env();
        for k in 0..n {
            let Some(env) = self.env.as_mut() else { return k };
            let mut picks = Vec::with_capacity(self.batch);
            for _ in 0..self.batch * 4 {
                if picks.len() == self.batch {
                    break;
                }
                if let Some(p) = env.sample(&mut self.rng, dim) {
                    picks.push(p);
                }
            }
            if picks.len() < 2 {
                return k; // empty / vanished folder
            }
            let batch: Vec<train::Sample> = picks.iter_mut().map(|p| std::mem::replace(&mut p.sample, train::Sample { ctx: vec![], tgt: vec![], rel: 0 })).collect();
            let out = train::step(&mut self.model, &batch, self.threads);
            self.last_loss = if self.last_loss.is_nan() { out.loss } else { 0.98 * self.last_loss + 0.02 * out.loss };
            self.last_spread = out.spread;
            let env = self.env.as_mut().unwrap();
            for ((p, l), z) in picks.into_iter().zip(out.losses).zip(out.zt) {
                if let Some(f) = env.files.get_mut(p.fi) {
                    f.surprise = 0.8 * f.surprise + 0.2 * l;
                }
                self.index.insert(Entry { file: p.file, offset: p.offset, preview: p.preview, z }, &mut self.rng);
            }
        }
        n
    }

    pub fn status_line(&self, rate: f64) -> String {
        let (files, seen) = self.env.as_ref().map(|e| (e.files.len(), e.seen)).unwrap_or((0, 0));
        format!(
            "step {} | loss {:.3} | spread {:.2} | files {}/{} | memories {}/{} | using ~{} of {} budget | {:.0} steps/s",
            self.model.steps, self.last_loss, self.last_spread, files, seen, self.index.entries.len(), self.index.cap,
            human(self.used_bytes()), human(self.budget.budget), rate
        )
    }

    /// Find remembered chunks closest to a text (meaning-space search).
    pub fn ask(&mut self, text: &str, k: usize) -> Vec<(f32, &Entry)> {
        self.model.flush();
        let z = self.model.tgt.embed(&Env::feats_for_text(text, self.model.enc.inp));
        self.index.search(&z, k)
    }

    /// Imagine the content of a (possibly non-existent) path, then show the closest memories.
    pub fn imagine(&mut self, path: &str, k: usize) -> Vec<(f32, &Entry)> {
        self.model.flush();
        let m = &self.model;
        let x = crate::features::from_path(path, m.enc.inp);
        let (mut h, mut zc, mut q, mut u, mut p) = (vec![], vec![], vec![], vec![], vec![]);
        m.enc.forward(&x, &mut h, &mut zc);
        m.pred.forward(&zc, REL_PATH, &mut q, &mut u, &mut p);
        let z = normalized(&p);
        self.index.search(&z, k)
    }

    /// JEPA learns which line follows which (in embedding space), from a dialogue text.
    pub fn learn_dialogue(&mut self, text: &str) {
        let dim = self.model.enc.inp;
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let mut batch: Vec<train::Sample> = lines
            .windows(2)
            .map(|w| train::Sample { ctx: crate::features::from_bytes(w[0].as_bytes(), dim), tgt: crate::features::from_bytes(w[1].as_bytes(), dim), rel: crate::model::REL_NEXT })
            .collect();
        for _ in 0..2 {
            for i in (1..batch.len()).rev() {
                batch.swap(i, self.rng.below(i + 1));
            }
            for ch in batch.chunks(self.batch) {
                if ch.len() >= 2 {
                    let out = train::step(&mut self.model, ch, self.threads);
                    self.last_loss = out.loss;
                    self.last_spread = out.spread;
                }
            }
        }
    }

    /// Train the talking core on text; returns its average loss.
    pub fn lm_train(&mut self, text: &str, epochs: usize) -> f32 {
        self.model.flush();
        let (tgt, dim) = (&self.model.tgt, self.model.enc.inp);
        let embed = |s: &str| tgt.embed(&crate::features::from_bytes(s.as_bytes(), dim));
        self.core.train_text(text, epochs, self.threads, &embed, &mut self.rng)
    }

    /// Fast start: general language into the base column (see Cortex::train_base).
    pub fn lm_train_base(&mut self, text: &str, epochs: usize) -> f32 {
        self.model.flush();
        let (tgt, dim) = (&self.model.tgt, self.model.enc.inp);
        let embed = |s: &str| tgt.embed(&crate::features::from_bytes(s.as_bytes(), dim));
        self.core.train_base(text, epochs, self.threads, &embed, &mut self.rng)
    }

    /// One answer without the conversation (exams, tests): nothing is remembered.
    pub fn ask_once(&mut self, msg: &str) -> String {
        let keep = std::mem::take(&mut self.convo);
        let r = self.chat(msg).0;
        self.convo = keep;
        r
    }

    /// Talk, remembering the conversation: returns (reply, words generated per second).
    pub fn chat(&mut self, msg: &str) -> (String, f64) {
        self.model.flush();
        let t = Instant::now();
        let (tgt, dim) = (&self.model.tgt, self.model.enc.inp);
        let embed = |s: &str| tgt.embed(&crate::features::from_bytes(s.as_bytes(), dim));
        let history: String = self.convo.iter().map(|(u, b)| format!("User: {}\nBot: {}\n", u, b)).collect();
        let r = self.core.answer(&history, msg, &embed, &mut self.rng, 60, 0.7);
        let words = r.1.len();
        let r = restore_case(&self.core.decode(&r), self.convo.iter().map(|(u, _)| u.as_str()).chain([msg]));
        self.convo.push((msg.trim().to_string(), r.clone()));
        // keep what fits in the recall window (about 0.8 of it, in words)
        while self.convo.len() > 1 && self.convo.iter().map(|(u, b)| u.split_whitespace().count() + b.split_whitespace().count() + 4).sum::<usize>() > crate::recall::WINDOW * 4 / 5 {
            self.convo.remove(0);
        }
        (r, words as f64 / t.elapsed().as_secs_f64().max(1e-6))
    }

    /// Save the JEPA model, the language model and info.cfg.
    pub fn save_all(&mut self) -> std::io::Result<()> {
        let f = crate::store::model_file(&self.name);
        self.model.save(&f)?;
        self.core.save()?;
        let env = self.env.as_ref().map(|e| e.root.to_string_lossy().into_owned()).unwrap_or_default();
        crate::store::save_info(&self.name, &env, self.model.steps);
        Ok(())
    }
}

/// The vocabulary is lower case: give words back the capitals the user wrote them with
/// ("joaquin" → "Joaquin"), using capitalized words that were not at the start of a sentence.
fn restore_case<'a>(reply: &str, said: impl Iterator<Item = &'a str>) -> String {
    let mut caps = std::collections::HashMap::new();
    for line in said {
        let mut start = true;
        for w in line.split_whitespace() {
            let core: String = w.chars().filter(|c| c.is_alphanumeric()).collect();
            if !start && core.chars().next().is_some_and(char::is_uppercase) {
                caps.insert(core.to_lowercase(), core.clone());
            }
            start = w.ends_with(['.', '!', '?']);
        }
    }
    reply.split(' ').map(|w| {
        let core: String = w.chars().filter(|c| c.is_alphanumeric()).collect();
        match caps.get(&core) {
            Some(c) => w.replacen(&core, c, 1),
            None => w.to_string(),
        }
    }).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    #[test]
    fn restores_capitals() {
        let r = super::restore_case("Your name is joaquin.", ["Hi.", "My name is Joaquin."].into_iter());
        assert_eq!(r, "Your name is Joaquin.");
    }
}
