//! The app icon for a label, in pure Rust (std only): a rounded square with
//! appinfo::ICON_TOP on top and the label's first 2 characters below.
//! Writes icon-16..512.png, app.ico, app.icns, app.svg and icon-64.rgba
//! (raw RGBA for the app's window icon). Glyphs: Inter ExtraBold atlas (glyphs.bin).
use crate::deflate::{crc32, zlib};
use appinfo::{ICON_BG, ICON_BOTTOM_COLOR, ICON_TOP, ICON_TOP_COLOR};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

const SIZE: usize = 512;
const RADIUS: usize = 96;
const BASELINES: [i32; 2] = [238, 448];
const MAX_LINE_W: i32 = 452;
const PNG_SIZES: [usize; 6] = [16, 32, 64, 128, 256, 512];

struct Glyph {
    adv: i32,
    xo: i32,
    yo: i32,
    w: usize,
    h: usize,
    mask: Vec<u8>,
}

fn atlas() -> HashMap<char, Glyph> {
    let d: &[u8] = include_bytes!("glyphs.bin");
    assert_eq!(&d[..4], b"GLY1");
    let n = u16::from_le_bytes([d[4], d[5]]) as usize;
    let i16at = |p: usize| i16::from_le_bytes([d[p], d[p + 1]]) as i32;
    let u16at = |p: usize| u16::from_le_bytes([d[p], d[p + 1]]) as usize;
    let mut map = HashMap::new();
    let mut p = 6;
    for _ in 0..n {
        let ch = d[p] as char;
        let (adv, xo, yo, w, h) = (i16at(p + 1), i16at(p + 3), i16at(p + 5), u16at(p + 7), u16at(p + 9));
        let len = u32::from_le_bytes([d[p + 11], d[p + 12], d[p + 13], d[p + 14]]) as usize;
        p += 15;
        let rle = &d[p..p + len];
        p += len;
        let mut mask = Vec::with_capacity(w * h);
        let mut k = 0;
        while k < rle.len() {
            let v = rle[k];
            if v == 0 || v == 255 {
                mask.extend(std::iter::repeat_n(v, rle[k + 1] as usize));
                k += 2;
            } else {
                mask.push(v);
                k += 1;
            }
        }
        map.insert(ch, Glyph { adv, xo, yo, w, h, mask });
    }
    map
}

fn pick(text: &str, g: &HashMap<char, Glyph>, fallback: &str) -> String {
    let s: String = text.chars().filter(|c| g.contains_key(c)).take(2).collect();
    if s.is_empty() { fallback.to_string() } else { s }
}

fn background() -> Vec<u8> {
    let mut cov = vec![255u8; SIZE * SIZE];
    let r = RADIUS as f64;
    for y in 0..RADIUS {
        for x in 0..RADIUS {
            let mut n = 0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let dx = r - (x as f64 + (sx as f64 + 0.5) / 4.0);
                    let dy = r - (y as f64 + (sy as f64 + 0.5) / 4.0);
                    if dx * dx + dy * dy <= r * r {
                        n += 1;
                    }
                }
            }
            let v = (n * 255 / 16) as u8;
            for (px, py) in [(x, y), (SIZE - 1 - x, y), (x, SIZE - 1 - y), (SIZE - 1 - x, SIZE - 1 - y)] {
                cov[py * SIZE + px] = v;
            }
        }
    }
    cov
}

fn draw_line(text: &str, baseline: i32, color: [u8; 3], g: &HashMap<char, Glyph>,
             rgb: &mut [[u8; 3]], alpha: &mut [u8]) {
    let width: i32 = text.chars().map(|c| g[&c].adv).sum();
    let mut pen = (SIZE as i32 - width.min(MAX_LINE_W)).div_euclid(2);
    for c in text.chars() {
        let gl = &g[&c];
        let (x0, y0) = (pen + gl.xo, baseline + gl.yo);
        for j in 0..gl.h {
            let y = y0 + j as i32;
            if y < 0 || y >= SIZE as i32 {
                continue;
            }
            for i in 0..gl.w {
                let a = gl.mask[j * gl.w + i];
                let x = x0 + i as i32;
                if a > 0 && x >= 0 && x < SIZE as i32 {
                    let k = y as usize * SIZE + x as usize;
                    if a > alpha[k] {
                        alpha[k] = a;
                        rgb[k] = color;
                    }
                }
            }
        }
        pen += gl.adv;
    }
}

fn render(top: &str, bottom: &str, g: &HashMap<char, Glyph>) -> Vec<u8> {
    let bg = background();
    let mut alpha = vec![0u8; SIZE * SIZE];
    let mut rgb = vec![[0u8; 3]; SIZE * SIZE];
    draw_line(top, BASELINES[0], ICON_TOP_COLOR, g, &mut rgb, &mut alpha);
    draw_line(bottom, BASELINES[1], ICON_BOTTOM_COLOR, g, &mut rgb, &mut alpha);
    let mut out = vec![0u8; SIZE * SIZE * 4];
    for k in 0..SIZE * SIZE {
        let a = alpha[k] as u32;
        for ch in 0..3 {
            out[4 * k + ch] = ((rgb[k][ch] as u32 * a + ICON_BG[ch] as u32 * (255 - a)) / 255) as u8;
        }
        out[4 * k + 3] = bg[k];
    }
    out
}

/// Box-filter downscale by an integer factor (premultiplied alpha).
fn downscale(rgba: &[u8], size: usize, new: usize) -> Vec<u8> {
    let f = size / new;
    let mut out = vec![0u8; new * new * 4];
    for ny in 0..new {
        for nx in 0..new {
            let (mut r, mut g, mut b, mut a) = (0u64, 0u64, 0u64, 0u64);
            for y in ny * f..ny * f + f {
                for x in nx * f..nx * f + f {
                    let i = (y * size + x) * 4;
                    let pa = rgba[i + 3] as u64;
                    r += rgba[i] as u64 * pa;
                    g += rgba[i + 1] as u64 * pa;
                    b += rgba[i + 2] as u64 * pa;
                    a += pa;
                }
            }
            let k = (ny * new + nx) * 4;
            if a > 0 {
                out[k] = (r / a) as u8;
                out[k + 1] = (g / a) as u8;
                out[k + 2] = (b / a) as u8;
            }
            out[k + 3] = (a / (f * f) as u64) as u8;
        }
    }
    out
}

fn png(rgba: &[u8], size: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(size * (size * 4 + 1));
    for y in 0..size {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * size * 4..(y + 1) * size * 4]);
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend((data.len() as u32).to_be_bytes());
        let mut c = kind.to_vec();
        c.extend_from_slice(data);
        out.extend_from_slice(&c);
        out.extend(crc32(&c).to_be_bytes());
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend((size as u32).to_be_bytes());
    ihdr.extend((size as u32).to_be_bytes());
    ihdr.extend([8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn ico(pngs: &HashMap<usize, Vec<u8>>) -> Vec<u8> {
    let sizes = [16usize, 32, 64, 128, 256];
    let mut out = Vec::new();
    out.extend(0u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend((sizes.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * sizes.len();
    let mut blobs = Vec::new();
    for s in sizes {
        let d = &pngs[&s];
        out.extend([(s % 256) as u8, (s % 256) as u8, 0, 0]);
        out.extend(1u16.to_le_bytes());
        out.extend(32u16.to_le_bytes());
        out.extend((d.len() as u32).to_le_bytes());
        out.extend((offset as u32).to_le_bytes());
        offset += d.len();
        blobs.extend_from_slice(d);
    }
    out.extend(blobs);
    out
}

fn icns(pngs: &HashMap<usize, Vec<u8>>) -> Vec<u8> {
    let mut body = Vec::new();
    for (code, s) in [(b"icp4", 16), (b"icp5", 32), (b"icp6", 64), (b"ic07", 128), (b"ic08", 256), (b"ic09", 512)] {
        body.extend_from_slice(code);
        body.extend(((pngs[&s].len() + 8) as u32).to_be_bytes());
        body.extend_from_slice(&pngs[&s]);
    }
    let mut out = b"icns".to_vec();
    out.extend(((body.len() + 8) as u32).to_be_bytes());
    out.extend(body);
    out
}

fn svg(top: &str, bottom: &str) -> String {
    let hex = |c: [u8; 3]| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"512\" height=\"512\" viewBox=\"0 0 512 512\">\n  \
         <rect width=\"512\" height=\"512\" rx=\"{}\" fill=\"{}\"/>\n  \
         <g font-family=\"Inter, Arial, Helvetica, sans-serif\" font-weight=\"800\" font-size=\"206\" text-anchor=\"middle\">\n    \
         <text x=\"256\" y=\"{}\" fill=\"{}\">{}</text>\n    <text x=\"256\" y=\"{}\" fill=\"{}\">{}</text>\n  </g>\n</svg>\n",
        RADIUS, hex(ICON_BG), BASELINES[0], hex(ICON_TOP_COLOR), top, BASELINES[1], hex(ICON_BOTTOM_COLOR), bottom)
}

pub fn make_icons(label: &str, out_dir: &Path) -> io::Result<()> {
    fs::create_dir_all(out_dir)?;
    let g = atlas();
    let (top, bottom) = (pick(ICON_TOP, &g, "AP"), pick(label, &g, "00"));
    let big = render(&top, &bottom, &g);
    let mut pngs = HashMap::new();
    for s in PNG_SIZES {
        let img = if s == SIZE { big.clone() } else { downscale(&big, SIZE, s) };
        if s == 64 {
            fs::write(out_dir.join("icon-64.rgba"), &img)?;
        }
        let p = png(&img, s);
        fs::write(out_dir.join(format!("icon-{}.png", s)), &p)?;
        pngs.insert(s, p);
    }
    fs::write(out_dir.join("app.ico"), ico(&pngs))?;
    fs::write(out_dir.join("app.icns"), icns(&pngs))?;
    fs::write(out_dir.join("app.svg"), svg(&top, &bottom))?;
    Ok(())
}
