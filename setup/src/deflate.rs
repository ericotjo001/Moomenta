//! Minimal DEFLATE compressor (fixed Huffman + LZ77 hash chains), CRC-32 and
//! Adler-32. Std only. Used for PNG/ICNS icons (setup) and the release zip (xtask).
#![allow(dead_code)]

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
    67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5,
    5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385,
    513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
    11, 11, 12, 12, 13, 13];

struct Bits {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl Bits {
    fn put(&mut self, v: u32, len: u32) {
        self.acc |= v << self.n;
        self.n += len;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// Huffman codes are stored most-significant bit first.
    fn huff(&mut self, code: u32, len: u32) {
        let mut r = 0;
        for i in 0..len {
            r |= ((code >> i) & 1) << (len - 1 - i);
        }
        self.put(r, len);
    }
    fn lit(&mut self, sym: u32) {
        match sym {
            0..=143 => self.huff(0x30 + sym, 8),
            144..=255 => self.huff(0x190 + sym - 144, 9),
            256..=279 => self.huff(sym - 256, 7),
            _ => self.huff(0xC0 + sym - 280, 8),
        }
    }
    fn matched(&mut self, len: usize, dist: usize) {
        let i = (0..29).rev().find(|&i| LBASE[i] as usize <= len).unwrap();
        self.lit(257 + i as u32);
        self.put((len - LBASE[i] as usize) as u32, LEXT[i] as u32);
        let j = (0..30).rev().find(|&j| DBASE[j] as usize <= dist).unwrap();
        self.huff(j as u32, 5);
        self.put((dist - DBASE[j] as usize) as u32, DEXT[j] as u32);
    }
}

/// Raw DEFLATE stream (no zlib header).
pub fn deflate(data: &[u8]) -> Vec<u8> {
    const HB: usize = 15;
    let mut b = Bits { out: Vec::with_capacity(data.len() / 4 + 64), acc: 0, n: 0 };
    b.put(1, 1); // BFINAL
    b.put(1, 2); // BTYPE = fixed Huffman
    let n = data.len();
    let hash = |i: usize| -> usize {
        (((data[i] as usize) << 10) ^ ((data[i + 1] as usize) << 5) ^ data[i + 2] as usize) & ((1 << HB) - 1)
    };
    let mut head = vec![usize::MAX; 1 << HB];
    let mut prev = vec![usize::MAX; n];
    let mut i = 0;
    while i < n {
        let (mut best_len, mut best_d) = (0, 0);
        if i + 2 < n {
            let mut c = head[hash(i)];
            let mut chain = 0;
            let max = (n - i).min(258);
            while c != usize::MAX && i - c <= 32768 && chain < 32 {
                let mut l = 0;
                while l < max && data[c + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_d = i - c;
                    if l == max {
                        break;
                    }
                }
                c = prev[c];
                chain += 1;
            }
        }
        let step = if best_len >= 3 {
            b.matched(best_len, best_d);
            best_len
        } else {
            b.lit(data[i] as u32);
            1
        };
        for k in i..i + step {
            if k + 2 < n {
                let h = hash(k);
                prev[k] = head[h];
                head[h] = k;
            }
        }
        i += step;
    }
    b.lit(256);
    if b.n > 0 {
        b.out.push(b.acc as u8);
    }
    b.out
}

/// zlib stream (as used inside PNG IDAT).
pub fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    out.extend(deflate(data));
    out.extend(adler32(data).to_be_bytes());
    out
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &x in data {
        c = table[((c ^ x as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}
