//! Disk-backed table of rows (the huge, sparse part of the model).
//!
//! * Stored as bf16 in one sparse file: rows never written cost no disk space and read as 0,
//!   so a table can be "trillions of parameters" while only the used rows exist.
//! * Hot rows are cached in RAM as f32, inside a byte budget (clock eviction, dirty write-back).
//! * 64 lock shards: many threads read/update different rows at once.
//! * Updates are rounded stochastically to bf16, so small learning steps still count on average.
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const SHARDS: usize = 64;

struct Slot {
    row: u64,
    data: Vec<f32>,
    dirty: bool,
    used: bool,
}

#[derive(Default)]
struct Shard {
    map: HashMap<u64, usize>,
    slots: Vec<Slot>,
    hand: usize,
    cap: usize,
}

pub struct RowStore {
    file: File,
    #[allow(dead_code)]
    path: std::path::PathBuf,
    pub rows: u64,
    pub dim: usize,
    shards: Vec<Mutex<Shard>>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    seed: AtomicU64,
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.read_exact_at(buf, off)
}
#[cfg(unix)]
fn write_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    f.write_all_at(buf, off)
}
#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = f.seek_read(&mut buf[done..], off + done as u64)?;
        if n == 0 {
            break;
        }
        done += n;
    }
    buf[done..].fill(0);
    Ok(())
}
#[cfg(windows)]
fn write_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        done += f.seek_write(&buf[done..], off + done as u64)?;
    }
    Ok(())
}

/// Linux/macOS files are sparse by default; NTFS needs FSCTL_SET_SPARSE (std has no call for it).
#[cfg(windows)]
fn make_sparse(f: &File) {
    use std::os::windows::io::AsRawHandle;
    let mut ret = 0u32;
    // SAFETY: valid open handle; no in/out buffers; synchronous call.
    unsafe {
        win::DeviceIoControl(f.as_raw_handle(), 0x0009_00C4, std::ptr::null(), 0, std::ptr::null_mut(), 0, &mut ret, std::ptr::null_mut());
    }
}
#[cfg(not(windows))]
fn make_sparse(_: &File) {}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn DeviceIoControl(h: *mut c_void, code: u32, inb: *const c_void, insz: u32, outb: *mut c_void, outsz: u32, ret: *mut u32, ov: *mut c_void) -> i32;
        fn GetCompressedFileSizeW(name: *const u16, high: *mut u32) -> u32;
    }
    /// Bytes really allocated on disk (sparse holes excluded).
    pub fn disk_size(p: &std::path::Path) -> Option<u64> {
        use std::os::windows::ffi::OsStrExt;
        let w: Vec<u16> = p.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut hi = 0u32;
        // SAFETY: NUL-terminated wide string, valid out pointer.
        let lo = unsafe { GetCompressedFileSizeW(w.as_ptr(), &mut hi) };
        (lo != u32::MAX).then_some(((hi as u64) << 32) | lo as u64)
    }
}

fn mix(x: u64) -> u64 {
    let mut h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 32;
    h.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (h >> 29)
}

impl RowStore {
    /// Open (or create) `path` holding `rows` × `dim` bf16 values; `cache_bytes` of RAM for hot rows.
    pub fn open(path: &Path, rows: u64, dim: usize, cache_bytes: u64) -> io::Result<RowStore> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
        let want = rows * dim as u64 * 2;
        if file.metadata()?.len() < want {
            make_sparse(&file); // Windows: must be asked for, or the whole size is reserved on disk
            file.set_len(want).map_err(|e| io::Error::new(e.kind(), format!(
                "cannot size {} to {} bytes ({}); the drive may not support large sparse files — lower memory_rows_log2 in states/settings.cfg",
                path.display(), want, e)))?;
        }
        let s = RowStore {
            file,
            path: path.to_path_buf(),
            rows,
            dim,
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            seed: AtomicU64::new(0x1234_5678),
        };
        s.set_cache(cache_bytes);
        Ok(s)
    }

    fn row_bytes(&self) -> u64 {
        self.dim as u64 * 4 + 64
    }

    /// Change the RAM cache size (evicts, writing dirty rows back).
    pub fn set_cache(&self, bytes: u64) {
        let per = ((bytes / self.row_bytes()) as usize / SHARDS).max(8);
        for m in &self.shards {
            let mut sh = m.lock().unwrap();
            sh.cap = per;
            while sh.slots.len() > per {
                let slot = sh.slots.pop().unwrap();
                sh.map.remove(&slot.row);
                if slot.dirty {
                    let _ = self.write_row(slot.row, &slot.data);
                }
            }
            sh.hand = 0;
        }
    }

    pub fn cached_bytes(&self) -> u64 {
        self.shards.iter().map(|m| m.lock().unwrap().slots.len() as u64).sum::<u64>() * self.row_bytes()
    }

    fn write_row(&self, row: u64, data: &[f32]) -> io::Result<()> {
        let mut r = mix(self.seed.fetch_add(1, Ordering::Relaxed) ^ row);
        let mut buf = Vec::with_capacity(data.len() * 2);
        for &x in data {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            let bits = x.to_bits().wrapping_add((r & 0xFFFF) as u32); // stochastic rounding
            buf.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
        }
        write_at(&self.file, &buf, row * self.dim as u64 * 2)
    }

    fn read_row(&self, row: u64, out: &mut [f32]) {
        let mut buf = vec![0u8; self.dim * 2];
        if read_at(&self.file, &mut buf, row * self.dim as u64 * 2).is_err() {
            buf.fill(0);
        }
        for (o, c) in out.iter_mut().zip(buf.chunks_exact(2)) {
            *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
        }
    }

    /// Run `f` on the cached row (loading it, evicting another if needed).
    fn with_row<R>(&self, row: u64, f: impl FnOnce(&mut Slot) -> R) -> R {
        let mut sh = self.shards[(mix(row) % SHARDS as u64) as usize].lock().unwrap();
        if let Some(&i) = sh.map.get(&row) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            let s = &mut sh.slots[i];
            s.used = true;
            return f(s);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let i = if sh.slots.len() < sh.cap {
            sh.slots.push(Slot { row, data: vec![0.0; self.dim], dirty: false, used: true });
            sh.slots.len() - 1
        } else {
            loop {
                let h = sh.hand % sh.slots.len();
                sh.hand = h + 1;
                if sh.slots[h].used {
                    sh.slots[h].used = false;
                } else {
                    break h;
                }
            }
        };
        let old = sh.slots[i].row;
        if sh.map.get(&old) == Some(&i) {
            sh.map.remove(&old);
            if sh.slots[i].dirty {
                let _ = self.write_row(old, &sh.slots[i].data);
            }
        }
        sh.map.insert(row, i);
        let s = &mut sh.slots[i];
        self.read_row(row, &mut s.data);
        s.row = row;
        s.dirty = false;
        s.used = true;
        f(s)
    }

    pub fn read(&self, row: u64, out: &mut [f32]) {
        self.with_row(row, |s| out.copy_from_slice(&s.data));
    }

    /// row += scale · delta
    pub fn add(&self, row: u64, scale: f32, delta: &[f32]) {
        self.with_row(row, |s| {
            for (v, d) in s.data.iter_mut().zip(delta) {
                *v += scale * d;
            }
            s.dirty = true;
        });
    }

    /// Write every dirty cached row to disk.
    pub fn flush(&self) -> io::Result<()> {
        for m in &self.shards {
            let mut sh = m.lock().unwrap();
            for s in sh.slots.iter_mut().filter(|s| s.dirty) {
                self.write_row(s.row, &s.data)?;
                s.dirty = false;
            }
        }
        self.file.sync_data()
    }

    /// Disk space really used (sparse file), where the OS tells us.
    pub fn disk_bytes(&self) -> u64 {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            self.file.metadata().map(|m| m.blocks() * 512).unwrap_or(0)
        }
        #[cfg(windows)]
        {
            win::disk_size(&self.path).unwrap_or_else(|| self.file.metadata().map(|m| m.len()).unwrap_or(0))
        }
        #[cfg(not(any(unix, windows)))]
        {
            self.file.metadata().map(|m| m.len()).unwrap_or(0)
        }
    }
}
