//! Word-level tokenizer for the language model: lowercase words (with inner ' ),
//! single punctuation marks, and <nl> for line ends. The vocabulary grows as new
//! words appear, up to a fixed capacity (then unknown words map to <unk>).
use std::collections::HashMap;

pub const UNK: u32 = 0;
pub const NL: u32 = 1;

#[derive(Clone)]
pub struct Vocab {
    pub words: Vec<String>,
    map: HashMap<String, u32>,
    pub cap: usize,
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let inner_apos = c == '\'' && !cur.is_empty() && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric());
        if c.is_alphanumeric() || inner_apos {
            cur.extend(c.to_lowercase());
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        if c == '\n' {
            out.push("<nl>".into());
        } else if !c.is_whitespace() && !matches!(c, '*' | '#' | '_' | '`' | '"') {
            out.push(c.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

impl Vocab {
    pub fn new(cap: usize) -> Self {
        let mut v = Vocab { words: vec![], map: HashMap::new(), cap: cap.max(16) };
        for w in ["<unk>", "<nl>"] {
            v.map.insert(w.into(), v.words.len() as u32);
            v.words.push(w.into());
        }
        v
    }

    pub fn from_words(words: Vec<String>, cap: usize) -> Self {
        let map = words.iter().enumerate().map(|(i, w)| (w.clone(), i as u32)).collect();
        Vocab { words, map, cap }
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn id(&mut self, w: &str, grow: bool) -> u32 {
        if let Some(&i) = self.map.get(w) {
            return i;
        }
        if grow && self.words.len() < self.cap {
            let i = self.words.len() as u32;
            self.map.insert(w.to_string(), i);
            self.words.push(w.to_string());
            return i;
        }
        UNK
    }

    pub fn encode(&mut self, text: &str, grow: bool) -> Vec<u32> {
        tokenize(text).iter().map(|w| self.id(w, grow)).collect()
    }

    /// Encode without adding words (read-only).
    pub fn lookup(&self, text: &str) -> Vec<u32> {
        tokenize(text).iter().map(|w| self.map.get(w.as_str()).copied().unwrap_or(UNK)).collect()
    }

    /// Ids back to readable text (no space before punctuation, capital after . ! ?).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        let mut cap_next = true;
        for &i in ids {
            let w = self.words.get(i as usize).map(String::as_str).unwrap_or("?");
            if w == "<nl>" {
                s.push('\n');
                cap_next = true;
                continue;
            }
            let punct = w.len() == 1 && !w.chars().next().unwrap().is_alphanumeric();
            if !s.is_empty() && !s.ends_with('\n') && !punct {
                s.push(' ');
            }
            if cap_next && !punct {
                let mut c = w.chars();
                if let Some(f) = c.next() {
                    s.extend(f.to_uppercase());
                    s.push_str(c.as_str());
                }
            } else if w == "i" {
                s.push('I');
            } else {
                s.push_str(w);
            }
            cap_next = matches!(w, "." | "!" | "?");
        }
        s
    }
}
