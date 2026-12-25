//! The environment: ANY folder. A background thread re-walks it again and again; files may
//! appear, change or vanish at any moment (read errors are expected, never fatal).
//! Huge trees: reservoir sampling keeps a uniform random subset that fits the memory budget.
use crate::features::{self, Feats};
use crate::linalg::Rng;
use crate::model::{REL_ELSEWHERE, REL_NEXT, REL_PATH};
use crate::train::Sample;
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const CHUNK: usize = 256;

pub struct FileInfo {
    pub rel: Arc<str>,
    pub size: u64,
    pub visits: u32,
    /// Running average of prediction error: how surprising this file still is.
    pub surprise: f32,
}

struct Snapshot {
    files: Vec<(String, u64)>,
    seen: usize,
    exists: bool,
}

pub struct Env {
    pub root: PathBuf,
    pub files: Vec<FileInfo>,
    pub seen: usize,
    pub exists: bool,
    pub scans: u64,
    pub cap: Arc<AtomicUsize>,
    rx: Receiver<Snapshot>,
    stop: Arc<AtomicBool>,
    total_visits: u64,
}

pub struct Picked {
    pub file: Arc<str>,
    pub fi: usize,
    pub offset: u64,
    pub preview: String,
    pub sample: Sample,
}

impl Env {
    pub fn open(root: PathBuf, cap: usize) -> Env {
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let capa = Arc::new(AtomicUsize::new(cap));
        let (r, s, c) = (root.clone(), stop.clone(), capa.clone());
        std::thread::spawn(move || {
            let mut rng = Rng::from_time();
            while !s.load(Ordering::Relaxed) {
                let t0 = Instant::now();
                let snap = walk(&r, c.load(Ordering::Relaxed), &mut rng, &s);
                if tx.send(snap).is_err() {
                    break;
                }
                let wait = (t0.elapsed() * 2).max(Duration::from_secs(3));
                let until = Instant::now() + wait;
                while Instant::now() < until && !s.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        });
        Env { root, files: vec![], seen: 0, exists: true, scans: 0, cap: capa, rx, stop, total_visits: 0 }
    }

    /// Merge the newest folder snapshot. Returns the files that disappeared.
    pub fn poll(&mut self) -> Option<Vec<Arc<str>>> {
        let snap = self.rx.try_iter().last()?;
        let old: HashMap<Arc<str>, FileInfo> = self.files.drain(..).map(|f| (f.rel.clone(), f)).collect();
        let mut old = old;
        for (rel, size) in snap.files {
            let f = match old.remove(rel.as_str()) {
                Some(mut f) => {
                    if f.size != size {
                        f.surprise = f.surprise.max(1.0); // changed: worth another look
                        f.size = size;
                    }
                    f
                }
                None => FileInfo { rel: rel.into(), size, visits: 0, surprise: 1.0 },
            };
            self.files.push(f);
        }
        self.seen = snap.seen;
        self.exists = snap.exists;
        self.scans += 1;
        Some(old.into_keys().collect())
    }

    /// Curiosity: a small tournament between random files, scored by surprise + novelty bonus.
    fn pick(&mut self, rng: &mut Rng) -> Option<usize> {
        let n = self.files.len();
        if n == 0 {
            return None;
        }
        if rng.f32() < 0.1 {
            return Some(rng.below(n));
        }
        let ln = ((self.total_visits + 2) as f32).ln();
        let mut best = (f32::MIN, 0);
        for _ in 0..8 {
            let i = rng.below(n);
            let f = &self.files[i];
            let score = f.surprise + 0.3 * (ln / (f.visits as f32 + 1.0)).sqrt();
            if score > best.0 {
                best = (score, i);
            }
        }
        Some(best.1)
    }

    /// Make one training example (context → target) from the environment.
    pub fn sample(&mut self, rng: &mut Rng, dim: usize) -> Option<Picked> {
        let fi = self.pick(rng)?;
        self.total_visits += 1;
        self.files[fi].visits += 1;
        let (rel, size) = (self.files[fi].rel.clone(), self.files[fi].size);
        if size < 8 {
            self.files[fi].surprise *= 0.5; // nothing to learn inside
            return None;
        }
        let path = self.root.join(&*rel);
        let roll = rng.f32();
        let read = |off: u64, len: usize| read_at(&path, off, len);
        let res = if roll < 0.5 {
            // next bytes
            let len = (2 * CHUNK as u64).min(size) as usize;
            let off = if size > len as u64 { rng.next_u64() % (size - len as u64) } else { 0 };
            read(off, len).map(|d| {
                let half = d.len() / 2;
                let (a, b) = d.split_at(half);
                (features::from_bytes(a, dim), b.to_vec(), off + half as u64, REL_NEXT)
            })
        } else if roll < 0.75 && size >= 4 * CHUNK as u64 {
            // two distant parts of the same file
            let o1 = rng.next_u64() % (size - CHUNK as u64);
            let o2 = rng.next_u64() % (size - CHUNK as u64);
            read(o1, CHUNK).and_then(|a| read(o2, CHUNK).map(|b| (features::from_bytes(&a, dim), b, o2, REL_ELSEWHERE)))
        } else {
            // content from the path alone
            let off = if size > CHUNK as u64 { rng.next_u64() % (size - CHUNK as u64) } else { 0 };
            read(off, CHUNK).map(|b| (features::from_path(&rel, dim), b, off, REL_PATH))
        };
        match res {
            Ok((ctx, tdata, toff, r)) if !tdata.is_empty() => Some(Picked {
                file: rel,
                fi,
                offset: toff,
                preview: features::preview(&tdata, 70),
                sample: Sample { ctx, tgt: features::from_bytes(&tdata, dim), rel: r },
            }),
            _ => {
                // vanished, locked or shrunk: forget it until the next scan says otherwise
                self.files[fi].size = 0;
                None
            }
        }
    }

    pub fn most_surprising(&self, k: usize) -> Vec<(&str, f32, u32)> {
        let mut v: Vec<_> = self.files.iter().filter(|f| f.visits > 0).map(|f| (&*f.rel, f.surprise, f.visits)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.truncate(k);
        v
    }

    pub fn feats_for_text(text: &str, dim: usize) -> Feats {
        features::from_bytes(text.as_bytes(), dim)
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn read_at(path: &Path, off: u64, len: usize) -> std::io::Result<Vec<u8>> {
    let mut f = fs::File::open(path)?;
    f.seek(SeekFrom::Start(off))?;
    let mut buf = Vec::with_capacity(len);
    f.take(len as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Walk the folder without following links; keep at most `cap` files (reservoir sample).
fn walk(root: &Path, cap: usize, rng: &mut Rng, stop: &AtomicBool) -> Snapshot {
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut seen = 0usize;
    if !root.is_dir() {
        return Snapshot { files: out, seen, exists: false };
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            let p = ent.path();
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
                let Ok(rel) = p.strip_prefix(root) else { continue };
                let rel = rel.to_string_lossy().replace('\\', "/");
                seen += 1;
                if out.len() < cap {
                    out.push((rel, size));
                } else {
                    let j = rng.below(seen);
                    if j < cap {
                        out[j] = (rel, size);
                    }
                }
            }
        }
    }
    Snapshot { files: out, seen, exists: true }
}
