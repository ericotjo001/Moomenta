//! The cortex's router: a fixed, cheap signature of a block of text (no learning, no model),
//! and how text is cut into blocks (one column each) and pieces (skipped when known).
use crate::linalg::dot;

pub const SIG: usize = 512;
const STOP: [&str; 64] = ["the", "a", "an", "is", "are", "am", "was", "be", "i", "you", "he", "she", "it", "we", "they",
    "me", "my", "your", "his", "her", "its", "our", "their", "this", "that", "these", "those", "do", "does", "did",
    "what", "who", "how", "why", "where", "when", "can", "will", "to", "of", "in", "on", "at", "for", "with", "and",
    "or", "but", "not", "no", "yes", "so", "very", "have", "has", "like", "some", "there", "here", "too", "s", "t", "m", "user"];
/// The fixed, cheap signature of a block: hashed words and word pairs (numbers count as one
/// word, so "What is two plus five?" and "What is six plus one?" look the same).
pub fn signature(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; SIG];
    for line in text.lines() {
        let ws: Vec<String> = crate::vocab::tokenize(line.trim_start_matches("User:").trim_start_matches("Bot:"))
            .into_iter()
            .filter(|w| w.chars().all(char::is_alphanumeric))
            .map(|w| if crate::rl::NUM.contains(&w.as_str()) || w.parse::<u64>().is_ok() { "#".into() } else { w })
            .collect();
        // numbers say little about the kind of text: a bare number is ignored, a number next to
        // a word keeps the pattern ("plus #"); each feature counts once per line
        // everyday small words (the, you, is …) say little about the topic either
        let wt = |w: &str| if STOP.contains(&w) { 0.1 } else { 1.0 };
        let mut feats: Vec<(String, f32)> = ws.iter().filter(|w| *w != "#").map(|w| (w.clone(), wt(w))).collect();
        for p in ws.windows(2) {
            if p[0] != "#" || p[1] != "#" {
                feats.push((format!("{} {}", p[0], p[1]), 0.5 * wt(&p[0]).max(wt(&p[1]))));
            }
        }
        feats.sort_by(|a, b| a.0.cmp(&b.0));
        feats.dedup_by(|a, b| a.0 == b.0);
        for (f, w) in feats {
            v[(hash(&f) % SIG as u64) as usize] += w;
        }
    }
    let n = dot(&v, &v).sqrt().max(1e-6);
    v.iter_mut().for_each(|x| *x /= n);
    v
}

fn hash(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Blocks: paragraphs (blank-line separated), else the whole text (cut every 400 lines).
pub fn blocks(text: &str) -> Vec<String> {
    let paras: Vec<String> = text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).map(String::from).collect();
    let src = if paras.len() > 1 { paras } else { vec![text.trim().to_string()] };
    let mut out = Vec::new();
    for p in src {
        let lines: Vec<&str> = p.lines().collect();
        for ch in lines.chunks(400) {
            out.push(ch.join("\n"));
        }
    }
    out
}

/// Pieces: a "User:" line with the lines that answer it; text without "User:" in 4-line pieces.
pub fn pieces(block: &str) -> Vec<String> {
    let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
    if !lines.iter().any(|l| l.trim_start().starts_with("User:")) {
        return lines.chunks(4).map(|c| c.join("\n")).collect();
    }
    let mut out: Vec<String> = Vec::new();
    for l in lines {
        if l.trim_start().starts_with("User:") || out.is_empty() {
            out.push(l.to_string());
        } else {
            let last = out.last_mut().unwrap();
            last.push('\n');
            last.push_str(l);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signatures_group_by_kind() {
        let a = signature("User: What is three plus four?\nBot: start three. one four.");
        let b = signature("User: What is six plus two?\nBot: start six. one seven.");
        let c = signature("User: Build a tower of four at two five.\nBot: one put up, two put.");
        let d = signature("User: I like apples and bread.\nBot: Apples are sweet. Bread is warm.");
        assert!(dot(&a, &b) > 0.9, "{}", dot(&a, &b));
        assert!(dot(&a, &c) < 0.35 && dot(&a, &d) < 0.35 && dot(&c, &d) < 0.35, "{} {} {}", dot(&a, &c), dot(&a, &d), dot(&c, &d));
        assert_eq!(pieces("User: a\nBot: b\nUser: c\nBot: d").len(), 2);
        assert_eq!(blocks("x\ny\n\nz").len(), 2);
    }

    #[test]
    fn real_lessons_go_to_different_columns() {
        let mut r = crate::linalg::Rng::new(3);
        let d = signature(&crate::drills::text(true, 100, &mut r));
        let b = signature(&crate::blocks::lessons(100, &mut r));
        let (q, g) = (signature("What is three plus four?"), signature("Build a tower of four at two five."));
        assert!(dot(&d, &b) < 0.2 && dot(&q, &b) < 0.2 && dot(&g, &d) < 0.2);
        assert!(dot(&q, &d) > 0.5 && dot(&g, &b) > 0.3);
    }
}
