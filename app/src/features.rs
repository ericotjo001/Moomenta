//! Turns raw bytes (any file type) or a path into a sparse feature vector by
//! hashing: byte trigrams + lowercase words. No vocabulary, no tokenizer: works for
//! text, code, binaries, images — anything in the environment folder.
//! The first network layer then needs only a sum of a few rows (an "embedding bag"),
//! never a big matrix multiplication.

/// Sparse, L2-normalized: (feature index, value).
pub type Feats = Vec<(u32, f32)>;

fn fnv(bytes: &[u8], salt: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ salt;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^ (h >> 29)
}

fn finish(mut idx: Vec<u32>) -> Feats {
    idx.sort_unstable();
    let mut out: Feats = Vec::with_capacity(idx.len());
    for i in idx {
        match out.last_mut() {
            Some((j, c)) if *j == i => *c += 1.0,
            _ => out.push((i, 1.0)),
        }
    }
    let mut n = 0.0;
    for (_, c) in out.iter_mut() {
        *c = c.sqrt();
        n += *c * *c;
    }
    let n = n.sqrt().max(1e-8);
    for (_, c) in out.iter_mut() {
        *c /= n;
    }
    out
}

fn words(data: &[u8], salt: u64, dim: usize, idx: &mut Vec<u32>) {
    for w in data.split(|b| !b.is_ascii_alphanumeric()) {
        if !w.is_empty() && w.len() <= 32 {
            let lw: Vec<u8> = w.iter().map(|b| b.to_ascii_lowercase()).collect();
            idx.push((fnv(&lw, salt) % dim as u64) as u32);
        }
    }
}

/// Content features of a chunk of bytes.
pub fn from_bytes(data: &[u8], dim: usize) -> Feats {
    let mut idx = Vec::with_capacity(data.len() + data.len() / 4);
    for t in data.windows(3) {
        idx.push((fnv(t, 1) % dim as u64) as u32);
    }
    words(data, 2, dim, &mut idx);
    if idx.is_empty() {
        idx.push((fnv(data, 3) % dim as u64) as u32);
    }
    finish(idx)
}

/// Features of a relative path (folder names, file name words, extension, depth).
pub fn from_path(rel: &str, dim: usize) -> Feats {
    let mut idx = Vec::new();
    words(rel.as_bytes(), 4, dim, &mut idx);
    if let Some(ext) = rel.rsplit_once('.').map(|(_, e)| e).filter(|e| !e.contains('/') && e.len() <= 10) {
        idx.push((fnv(ext.to_ascii_lowercase().as_bytes(), 5) % dim as u64) as u32);
    }
    let depth = rel.matches('/').count().min(16) as u8;
    idx.push((fnv(&[depth], 6) % dim as u64) as u32);
    finish(idx)
}

/// Printable one-line preview of a chunk.
pub fn preview(data: &[u8], max: usize) -> String {
    let mut s = String::new();
    let mut last_space = true;
    for &b in data {
        let c = if b.is_ascii_graphic() { b as char } else if b.is_ascii_whitespace() { ' ' } else { '·' };
        if c == ' ' && last_space {
            continue;
        }
        last_space = c == ' ';
        s.push(c);
        if s.len() >= max {
            break;
        }
    }
    s
}
