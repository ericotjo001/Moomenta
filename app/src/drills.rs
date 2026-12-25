//! Built-in reasoning drills (made by the program, checkable, no human, no teacher).
//!
//! Sums are taught as a short procedure — "chain of thought" by counting up — instead of a
//! table to memorise, so the same few skills (next number, count steps, stop at the second
//! number) carry over to pairs never seen:
//!   User: What is three plus four?
//!   Bot: start three. one four, two five, three six, four seven. answer seven.
//! Every step needs only the last three words + the question, which the core can see.
//! A fixed 30% of pairs is held out of training so generalisation can be measured.
use crate::linalg::Rng;
use crate::rl::NUM;

/// Pairs (a, b) with a, b in 0..=9 that are never used for training.
pub fn held_out(a: usize, b: usize) -> bool {
    (a * 7 + b * 3) % 10 < 3
}

pub fn cot(a: usize, b: usize) -> String {
    let mut s = format!("start {}.", NUM[a]);
    if b > 0 {
        let steps: Vec<String> = (1..=b).map(|k| format!("{} {}", NUM[k], NUM[a + k])).collect();
        s.push(' ');
        s.push_str(&steps.join(", "));
        s.push('.');
    }
    format!("{} answer {}.", s, NUM[a + b])
}

pub fn question(a: usize, b: usize) -> String {
    format!("What is {} plus {}?", NUM[a], NUM[b])
}

/// Training text. `steps` = true: chain of thought; false: answer only.
pub fn text(steps: bool, n: usize, rng: &mut Rng) -> String {
    let mut out = String::new();
    let mut k = 0;
    while k < n {
        let (a, b) = (rng.below(10), rng.below(10));
        if held_out(a, b) {
            continue;
        }
        k += 1;
        let ans = if steps { cot(a, b) } else { format!("{}.", NUM[a + b]) };
        out.push_str(&format!("User: {}\nBot: {}\n", question(a, b), ans));
        // shared basic skills, for both styles: counting up
        let s = rng.below(12);
        let l = 2 + rng.below(6);
        let seq: Vec<&str> = (s..(s + l).min(NUM.len())).map(|i| NUM[i]).collect();
        out.push_str(&format!("User: Count from {}.\nBot: {}.\n", NUM[s], seq.join(" ")));
    }
    out
}

/// The last number word in a reply (the answer after the reasoning).
pub fn final_number(reply: &str) -> Option<usize> {
    crate::vocab::tokenize(reply).iter().rev().find_map(|w| NUM.iter().position(|n| n == w).or_else(|| w.parse::<usize>().ok()))
}

/// Quiz: accuracy on (trained pairs, held-out pairs), nearly greedy replies.
pub fn quiz(b: &mut crate::agent::Brain) -> (f32, f32) {
    let (mut tr, mut ho, mut ntr, mut nho) = (0.0, 0.0, 0, 0);
    for a in 0..10 {
        for c in 0..10 {
            let r = b.chat_with_temp(&question(a, c), 0.05);
            let ok = (final_number(&r) == Some(a + c)) as u8 as f32;
            if held_out(a, c) { ho += ok; nho += 1 } else { tr += ok; ntr += 1 }
        }
    }
    (tr / ntr as f32, ho / nho as f32)
}
