//! Copy head (output-side pointer). Next to "which word of the vocabulary?", the core can say
//! "copy the word at slot s" — slots are the last RECENT words written and the words of what
//! the user said. A slot's boost is learned per POSITION, not per word, so it works for any
//! word: repeating the last counted number as the answer, echoing a name, etc.
//!   logit[word at slot s] += bc[s] + wc[s] · h
use crate::linalg::{axpy, dot, Rng};
use crate::vocab::{NL, UNK};

pub const RECENT: usize = 6;
pub const FROM_BAG: usize = 16;
pub const SLOTS: usize = RECENT + FROM_BAG;

#[derive(Clone)]
pub struct Copy {
    pub wc: Vec<f32>, // SLOTS × d
    pub bc: Vec<f32>, // SLOTS
    d: usize,
}

/// (slot, word) pairs that can be copied now.
pub fn slots(prev: &[u32], bag: &[u32]) -> Vec<(usize, u32)> {
    let mut v = Vec::with_capacity(SLOTS);
    for k in 1..=RECENT.min(prev.len()) {
        let t = prev[prev.len() - k];
        if t != NL && t != UNK {
            v.push((k - 1, t));
        }
    }
    for (j, &t) in bag.iter().rev().take(FROM_BAG).enumerate() {
        if t != NL && t != UNK {
            v.push((RECENT + j, t));
        }
    }
    v
}

impl Copy {
    pub fn new(d: usize, rng: &mut Rng) -> Self {
        Copy { wc: (0..SLOTS * d).map(|_| rng.normal() * 0.01).collect(), bc: vec![0.0; SLOTS], d }
    }

    /// Logit boosts (word, amount) for hidden state h.
    pub fn boosts(&self, h: &[f32], sl: &[(usize, u32)]) -> Vec<(u32, f32)> {
        sl.iter().map(|&(s, t)| (t, self.bc[s] + dot(&self.wc[s * self.d..(s + 1) * self.d], h))).collect()
    }

    /// `g[i]` = d loss / d boost i. Accumulates into dwc/dbc and dh.
    pub fn backward(&self, h: &[f32], sl: &[(usize, u32)], g: &[f32], dwc: &mut [f32], dbc: &mut [f32], dh: &mut [f32]) {
        for (&(s, _), &gi) in sl.iter().zip(g) {
            if gi != 0.0 {
                axpy(&mut dwc[s * self.d..(s + 1) * self.d], gi, h);
                dbc[s] += gi;
                axpy(dh, gi, &self.wc[s * self.d..(s + 1) * self.d]);
            }
        }
    }

    pub fn apply(&mut self, dwc: &[f32], dbc: &[f32], lr: f32) {
        axpy(&mut self.wc, -lr, dwc);
        axpy(&mut self.bc, -lr, dbc);
    }
}
