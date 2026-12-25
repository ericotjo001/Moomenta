//! Long-range recall: a pointer over the last WINDOW words of the conversation, CPU-cheap.
//! It finds earlier places that match the present and offers the word found there:
//! - **induction** ("…X Y … X" → Y): the word just written appeared before; what followed it?
//! - **question match** ("my name is Pedro … what is my name?" → Pedro): the words just before
//!   an earlier word also occur in the question being answered.
//!
//! Each candidate word gets a few value-free match features (so it works for any word, also
//! ones never seen in that role); a tiny learned score turns them into a logit boost:
//!   logit[word] += th · features(word) + wg · h
//! All weights start at zero, so a model trained before this existed behaves exactly as before
//! and keeps every parameter it learned; only the recall weights have to be learned.
use crate::copyhead::RECENT;
use crate::linalg::{axpy, dot};
use crate::vocab::{NL, UNK};

/// Words of context the recall pointer (and chat history) can look back over.
pub const WINDOW: usize = 1024;
/// Features per candidate.
pub const F: usize = 14;
/// Most candidates offered per position.
const MAX: usize = 16;

pub type Cand = (u32, [f32; F]);

#[derive(Clone)]
pub struct Recall {
    pub th: Vec<f32>, // F
    pub wg: Vec<f32>, // d
}

impl Recall {
    pub fn new(d: usize) -> Recall {
        Recall { th: vec![0.0; F], wg: vec![0.0; d] }
    }
    pub fn boosts(&self, h: &[f32], cs: &[Cand]) -> Vec<(u32, f32)> {
        if cs.is_empty() {
            return vec![];
        }
        let gate = dot(&self.wg, h);
        cs.iter().map(|(t, f)| (*t, dot(&self.th, f) + gate)).collect()
    }
    /// `g[i]` = d loss / d boost i: accumulates into dth, dwg and dh.
    pub fn backward(&self, h: &[f32], cs: &[Cand], g: &[f32], dth: &mut [f32], dwg: &mut [f32], dh: &mut [f32]) {
        for ((_, f), &gi) in cs.iter().zip(g) {
            if gi != 0.0 {
                axpy(dth, gi, f);
                axpy(dwg, gi, h);
                axpy(dh, gi, &self.wg);
            }
        }
    }
    pub fn apply(&mut self, dth: &[f32], dwg: &[f32], lr: f32) {
        axpy(&mut self.th, -lr, dth);
        axpy(&mut self.wg, -lr, dwg);
    }
}

/// Candidates for the next word after `prev` (all words so far, oldest first), answering
/// `bag` (the line being answered). `skip`: words never offered (role words like "user").
/// Features: 0 induction (word before it = last word written), 1 induction over two words,
/// 2-4 the word 1/2/3 before it is in the question, 5 share of the 4 words before it in the
/// question, 6 it is itself in the question (an echo), 7-10 how long ago (≤16, ≤64, ≤256,
/// more words), 11 how often it was found, 12 always 1, 13 induction and question match.
pub fn candidates(prev: &[u32], bag: &[u32], skip: &[u32]) -> Vec<Cand> {
    let n = prev.len();
    if n <= RECENT + 2 {
        return vec![];
    }
    let mut q: Vec<u32> = bag.iter().copied().filter(|t| *t != NL && *t != UNK && !skip.contains(t)).collect();
    q.sort_unstable();
    q.dedup();
    let inq = |t: u32| q.binary_search(&t).is_ok();
    let (l1, l2) = (prev[n - 1], prev[n - 2]);
    let mut out: Vec<Cand> = Vec::new();
    for p in n.saturating_sub(WINDOW).max(1)..n - RECENT {
        let c = prev[p];
        if c == NL || c == UNK || skip.contains(&c) {
            continue;
        }
        let ind1 = l1 != NL && prev[p - 1] == l1;
        let ind2 = ind1 && p >= 2 && prev[p - 2] == l2;
        let (mut nb, mut cnt) = ([false; 3], 0);
        for d in 1..=4.min(p) {
            if inq(prev[p - d]) {
                if d <= 3 {
                    nb[d - 1] = true;
                }
                cnt += 1;
            }
        }
        if !ind1 && cnt == 0 {
            continue;
        }
        let i = match out.iter().position(|x| x.0 == c) {
            Some(i) => i,
            None => {
                out.push((c, [0.0; F]));
                out.len() - 1
            }
        };
        let f = &mut out[i].1;
        let age = n - p;
        let set = |f: &mut [f32; F], k: usize, on: bool| if on { f[k] = 1.0 };
        set(f, 0, ind1);
        set(f, 1, ind2);
        for (k, &b) in nb.iter().enumerate() {
            set(f, 2 + k, b);
        }
        f[5] = f[5].max(cnt as f32 / 4.0);
        set(f, 6, inq(c));
        f[7 + match age { 0..=16 => 0, 17..=64 => 1, 65..=256 => 2, _ => 3 }] = 1.0;
        f[11] = (f[11] + 0.25).min(1.0);
        f[12] = 1.0;
        set(f, 13, ind1 && cnt > 0);
    }
    if out.len() > MAX {
        let strength = |f: &[f32; F]| f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[13] + 0.1 * f[7];
        out.sort_by(|a, b| strength(&b.1).total_cmp(&strength(&a.1)));
        out.truncate(MAX);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finds_answers_far_back() {
        // ids: 1 user, 2 bot, 10 my, 11 name, 12 is, 13 pedro, 20..40 filler, 14 what
        let mut prev = vec![NL, 1, 10, 11, 12, 13, NL, 2];
        prev.extend((0..300).map(|i| 20 + (i % 20)));
        prev.extend([NL, 1, 14, 12, 10, 11, NL, 2, 50, 11, 12]); // "…bot: your name is"
        let bag = vec![1, 14, 12, 10, 11];
        let c = candidates(&prev, &bag, &[1, 2]);
        let p = c.iter().find(|x| x.0 == 13).expect("pedro offered");
        assert_eq!(p.1[0], 1.0, "induction: 'is' was followed by pedro");
        assert_eq!(p.1[13], 1.0);
        assert_eq!(p.1[10], 1.0, "more than 256 words back");
    }
}
