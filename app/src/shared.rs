//! The model shared between background jobs and the user. A job never owns the model: it takes it
//! for one short step at a time (`step`), and a user request (`now`: chat, search, builds…) goes
//! ahead of the job's next step, so the model stays usable while it trains.
use crate::agent::Brain;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

#[derive(Default)]
pub struct Shared {
    brain: Mutex<Option<Brain>>,
    waiting: AtomicUsize,
}

struct Waiting<'a>(&'a AtomicUsize);
impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Shared {
    pub fn new(b: Option<Brain>) -> Shared {
        Shared { brain: Mutex::new(b), waiting: AtomicUsize::new(0) }
    }
    fn guard(&self) -> MutexGuard<'_, Option<Brain>> {
        self.brain.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// A job's step: lets waiting user requests go first. None if no model is loaded.
    pub fn step<R>(&self, f: impl FnOnce(&mut Brain) -> R) -> Option<R> {
        while self.waiting.load(Ordering::SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
        self.guard().as_mut().map(f)
    }
    /// A user request: waits only for the job's current step to end.
    pub fn now<R>(&self, f: impl FnOnce(&mut Brain) -> R) -> Option<R> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let _w = Waiting(&self.waiting);
        let mut g = self.guard();
        drop(_w);
        g.as_mut().map(f)
    }
    /// Only if the model is free right now (never waits): Err(()) when it is busy.
    pub fn try_now<R>(&self, f: impl FnOnce(&mut Brain) -> R) -> Result<Option<R>, ()> {
        match self.brain.try_lock() {
            Ok(mut g) => Ok(g.as_mut().map(f)),
            Err(std::sync::TryLockError::Poisoned(e)) => Ok(e.into_inner().as_mut().map(f)),
            Err(std::sync::TryLockError::WouldBlock) => Err(()),
        }
    }
    /// Swap the whole model (load, reset). Returns the old one.
    pub fn replace(&self, b: Option<Brain>) -> Option<Brain> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let _w = Waiting(&self.waiting);
        std::mem::replace(&mut *self.guard(), b)
    }
}

/// What a running job reports: the log, progress, and whether it should stop.
pub struct Ctx<'a> {
    pub sh: &'a Shared,
    pub stop: &'a mut dyn FnMut() -> bool,
    pub log: &'a mut dyn FnMut(&str),
    /// (done, total) in the job's units (rounds, steps); total 0 = open-ended.
    pub prog: &'a mut dyn FnMut(f64, f64),
    /// Called after a save with the number of rounds that save holds (for resuming).
    pub mark: &'a mut dyn FnMut(u64),
}

impl Ctx<'_> {
    pub fn log(&mut self, s: &str) {
        (self.log)(s)
    }
    pub fn stop(&mut self) -> bool {
        (self.stop)()
    }
    pub fn prog(&mut self, done: f64, total: f64) {
        (self.prog)(done, total)
    }
}

/// Text split into small pieces (paragraphs, grouped) so each training step is short.
pub fn pieces(text: &str, per: usize) -> Vec<String> {
    let paras: Vec<&str> = text.split("\n\n").filter(|p| !p.trim().is_empty()).collect();
    if paras.len() > 1 {
        return paras.chunks(per.max(1)).map(|c| c.join("\n\n")).collect();
    }
    let lines: Vec<&str> = text.lines().collect();
    lines.chunks(40).map(|c| c.join("\n")).collect()
}
