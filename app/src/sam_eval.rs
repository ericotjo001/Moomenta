//! Read-only scoring with the SAM core (no learning): used to skip what a column already
//! knows (low-power learning) and for voting between columns.
use crate::copyhead;
use crate::sam::Sam;
use crate::vocab::{NL, UNK};

/// Loss of one piece of text: mean nats per counted word, words counted, unknown words.
#[derive(Clone, Copy, Debug)]
pub struct PieceLoss {
    pub mean: f32,
    pub n: usize,
    pub unknown: usize,
}

type Pos = (Vec<(u32, f32)>, usize, u32, Vec<(usize, u32)>, Vec<crate::recall::Cand>);

impl Sam {
    /// Positions to score in `text`: words of every line that is not a "User:" line (the
    /// answer is what is learned; a question's own words are not predictable), or of all
    /// lines if there is no other line. Returns (positions, line embeddings, unknown words).
    fn positions(&self, text: &str, embed: &dyn Fn(&str) -> Vec<f32>) -> (Vec<Pos>, Vec<Vec<f32>>, usize) {
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let any_answer = lines.iter().any(|l| !l.starts_with("User:"));
        let (mut prev, mut bag, mut zs, mut out, mut unk) = (vec![NL], vec![], vec![vec![0.0; self.zd]], vec![], 0);
        for line in lines {
            let ids = self.vocab.lookup(line);
            let count = !any_answer || !line.starts_with("User:");
            for &y in ids.iter().chain(std::iter::once(&NL)) {
                if count {
                    if y == UNK {
                        unk += 1;
                    } else {
                        out.push((self.feats(&prev, &bag), zs.len() - 1, y, copyhead::slots(&prev, &bag), self.cands(&prev, &bag)));
                    }
                }
                prev.push(y);
            }
            if prev.len() > 2 * crate::recall::WINDOW {
                prev.drain(..prev.len() - crate::recall::WINDOW);
            }
            bag = ids;
            zs.push(embed(line));
        }
        (out, zs, unk)
    }

    fn nll_at(&self, p: &Pos, zs: &[Vec<f32>]) -> f32 {
        let f = self.forward(&p.0, &zs[p.1]);
        let boost = self.boosts(&f.hn.0, &p.3, &p.4);
        crate::sam_out::nll(&self.o, &self.c, self.cfg.d, self.vocab.len(), &f.hn.0, p.2, &boost)
    }

    /// Loss of each piece, pieces scored in parallel.
    pub fn losses(&self, pieces: &[&str], embed: &dyn Fn(&str) -> Vec<f32>, threads: usize) -> Vec<PieceLoss> {
        let sets: Vec<(Vec<Pos>, Vec<Vec<f32>>, usize)> = pieces.iter().map(|t| self.positions(t, embed)).collect();
        let per = sets.len().div_ceil(threads.max(1)).max(1);
        std::thread::scope(|sc| {
            let hs: Vec<_> = sets.chunks(per).map(|ch| sc.spawn(move || {
                ch.iter().map(|(ps, zs, unk)| {
                    let tot: f32 = ps.iter().map(|p| self.nll_at(p, zs)).sum();
                    PieceLoss { mean: tot / ps.len().max(1) as f32, n: ps.len(), unknown: *unk }
                }).collect::<Vec<_>>()
            })).collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    /// How well this core agrees with `reply` as the answer to `user` after the earlier turns
    /// `history` (mean nats per word; a word it does not know costs a blind guess plus a bit).
    pub fn reply_loss(&self, history: &str, user: &str, reply: &str, embed: &dyn Fn(&str) -> Vec<f32>) -> f32 {
        let line = format!("User: {}", user.trim());
        let bag = self.vocab.lookup(&line);
        let zs = vec![embed(&line)];
        let mut prev = self.history_ids(history);
        prev.extend(&bag);
        prev.push(NL);
        prev.extend(self.vocab.lookup("Bot:"));
        let blind = (self.vocab.len().max(2) as f32).ln() + 3.0;
        let ids = self.vocab.lookup(reply.trim());
        let mut tot = 0.0;
        for &y in ids.iter().chain(std::iter::once(&NL)) {
            tot += if y == UNK { blind } else { self.nll_at(&(self.feats(&prev, &bag), 0, y, copyhead::slots(&prev, &bag), self.cands(&prev, &bag)), &zs) };
            prev.push(y);
        }
        tot / (ids.len() + 1) as f32
    }

    /// Average loss on text without learning (lower = better).
    pub fn eval_text(&self, text: &str, embed: &dyn Fn(&str) -> Vec<f32>) -> f32 {
        let (ps, zs, _) = self.positions_all(text, embed);
        ps.iter().map(|p| self.nll_at(p, &zs)).sum::<f32>() / ps.len().max(1) as f32
    }

    /// Like `positions` but every known word counts (for plain evaluation).
    fn positions_all(&self, text: &str, embed: &dyn Fn(&str) -> Vec<f32>) -> (Vec<Pos>, Vec<Vec<f32>>, usize) {
        let (mut prev, mut bag, mut zs, mut out) = (vec![NL], vec![], vec![vec![0.0; self.zd]], vec![]);
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let ids = self.vocab.lookup(line);
            for &y in ids.iter().chain(std::iter::once(&NL)) {
                if y != UNK {
                    out.push((self.feats(&prev, &bag), zs.len() - 1, y, copyhead::slots(&prev, &bag), self.cands(&prev, &bag)));
                }
                prev.push(y);
            }
            if prev.len() > 2 * crate::recall::WINDOW {
                prev.drain(..prev.len() - crate::recall::WINDOW);
            }
            bag = ids;
            zs.push(embed(line));
        }
        (out, zs, 0)
    }
}
