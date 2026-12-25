//! Save / load of the SAM core: dense parts in core.bin, the big tables are their own files.
use crate::sam::{Cfg, Sam};
use crate::vocab::Vocab;
use appinfo::config;
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

impl Sam {
    // ---------- save / load: dense parts in core.bin, the tables are their own files ----------

    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        for m in &self.mems {
            m.values.flush()?;
        }
        let path = dir.join("core.bin");
        let tmp = path.with_extension("tmp");
        {
            let mut w = BufWriter::new(fs::File::create(&tmp)?);
            w.write_all(b"CMSAM003")?;
            for x in [self.zd, self.vocab.len()] {
                w.write_all(&(x as u32).to_le_bytes())?;
            }
            w.write_all(&self.tokens_seen.to_le_bytes())?;
            for word in &self.vocab.words {
                w.write_all(&(word.len() as u16).to_le_bytes())?;
                w.write_all(word.as_bytes())?;
            }
            let mut arrs: Vec<&Vec<f32>> = vec![&self.e, &self.wz, &self.b, &self.o, &self.c, &self.copy.wc, &self.copy.bc];
            for m in &self.mems {
                arrs.push(&m.wq);
                arrs.push(&m.keys);
            }
            arrs.push(&self.recall.th);
            arrs.push(&self.recall.wg);
            let mut buf = Vec::with_capacity(1 << 20);
            for a in arrs {
                for ch in a.chunks(1 << 18) {
                    buf.clear();
                    buf.extend(ch.iter().flat_map(|x| x.to_le_bytes()));
                    w.write_all(&buf)?;
                }
            }
            w.flush()?;
        }
        let _ = config::save(&dir.join("core.cfg"), &self.cfg.to_cfg());
        fs::rename(tmp, path)
    }

    pub fn load(dir: &Path, dflt: Cfg, cache_bytes: u64) -> std::io::Result<Sam> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a Moomenta core");
        let cfg = Cfg::from_cfg(&config::load(&dir.join("core.cfg")), dflt);
        let mut r = BufReader::new(fs::File::open(dir.join("core.bin"))?);
        let mut m = [0u8; 8];
        r.read_exact(&mut m)?;
        // CMSAM001 = before the copy head, 002 = before recall (those parts then start fresh;
        // everything else learned is kept)
        let v1 = &m == b"CMSAM001";
        let v3 = &m == b"CMSAM003";
        if !v1 && !v3 && &m != b"CMSAM002" {
            return Err(bad());
        }
        let mut u = [0u8; 4];
        r.read_exact(&mut u)?;
        let zd = u32::from_le_bytes(u) as usize;
        r.read_exact(&mut u)?;
        let nw = u32::from_le_bytes(u) as usize;
        if zd > 4096 || nw > cfg.vocab {
            return Err(bad());
        }
        let mut s8 = [0u8; 8];
        r.read_exact(&mut s8)?;
        let mut words = Vec::with_capacity(nw);
        for _ in 0..nw {
            let mut l = [0u8; 2];
            r.read_exact(&mut l)?;
            let mut b = vec![0u8; u16::from_le_bytes(l) as usize];
            r.read_exact(&mut b)?;
            words.push(String::from_utf8_lossy(&b).into_owned());
        }
        let mut s = Sam::new(cfg, zd, dir, cache_bytes, 1)?;
        s.vocab = Vocab::from_words(words, cfg.vocab);
        s.tokens_seen = u64::from_le_bytes(s8);
        let mut arrs: Vec<&mut Vec<f32>> = vec![&mut s.e, &mut s.wz, &mut s.b, &mut s.o, &mut s.c];
        if !v1 {
            arrs.push(&mut s.copy.wc);
            arrs.push(&mut s.copy.bc);
        }
        for m in s.mems.iter_mut() {
            arrs.push(&mut m.wq);
            arrs.push(&mut m.keys);
        }
        if v3 {
            arrs.push(&mut s.recall.th);
            arrs.push(&mut s.recall.wg);
        }
        for a in arrs {
            let mut buf = vec![0u8; a.len() * 4];
            r.read_exact(&mut buf)?;
            for (x, c) in a.iter_mut().zip(buf.chunks_exact(4)) {
                *x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Ok(s)
    }
}
