//! Developer tasks (std only):
//!
//!   cargo xtask build   [--target TRIPLE]... [--out DIR]
//!       cargo build --release the app + setup, copy them to DIR/<os>-<arch>/ (default dist/bin)
//!   cargo xtask release [--target TRIPLE]... [--collect DIR]... [--no-build]
//!       build (unless --no-build), stage dist/<NAME>-<VERSION>/ (README.md, installer-*,
//!       states/README.txt, resources/, bin/<platforms> from dist/bin and every --collect DIR)
//!       and zip it to dist/<NAME>-<VERSION>.zip (Unix exec bits kept).
#[path = "../../setup/src/deflate.rs"]
mod deflate;

use appinfo::{EXE, NAME, VERSION};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn ws() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn die(msg: &str) -> ! {
    eprintln!("xtask: {}", msg);
    std::process::exit(1)
}

/// appinfo::EXE must be the app's binary name.
fn check_bin_name() {
    let t = fs::read_to_string(ws().join("app").join("Cargo.toml")).unwrap_or_default();
    let after = t.split("[[bin]]").nth(1).unwrap_or("");
    let name = after.lines().find_map(|l| {
        let l = l.trim();
        l.strip_prefix("name").map(|r| r.trim_start().trim_start_matches('=').trim().trim_matches('"').to_string())
    });
    if name.as_deref() != Some(EXE) {
        die(&format!("app/Cargo.toml [[bin]] name ({:?}) must equal appinfo::EXE ({:?})", name, EXE));
    }
}

/// "<os>-<arch>" for a target triple (None = this machine).
fn plat(target: Option<&str>) -> (String, &'static str) {
    match target {
        None => (format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH), std::env::consts::EXE_SUFFIX),
        Some(t) => {
            let arch = t.split('-').next().unwrap_or("x86_64");
            let (os, suf) = if t.contains("windows") { ("windows", ".exe") }
                else if t.contains("apple-darwin") { ("macos", "") }
                else if t.contains("linux") { ("linux", "") }
                else { die(&format!("unsupported target {}", t)) };
            (format!("{}-{}", os, arch), suf)
        }
    }
}

fn copy_all(src: &Path, dst: &Path) {
    if src.is_dir() {
        fs::create_dir_all(dst).unwrap();
        for e in fs::read_dir(src).unwrap().flatten() {
            copy_all(&e.path(), &dst.join(e.file_name()));
        }
    } else {
        fs::copy(src, dst).unwrap_or_else(|e| die(&format!("copy {}: {}", src.display(), e)));
    }
}

fn build(targets: &[String], out: &Path) {
    check_bin_name();
    let list: Vec<Option<&str>> = if targets.is_empty() { vec![None] } else { targets.iter().map(|t| Some(t.as_str())).collect() };
    for t in list {
        let mut cmd = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
        cmd.current_dir(ws()).args(["build", "--release", "-p", "app", "-p", "setup"]);
        if let Some(t) = t {
            cmd.args(["--target", t]);
        }
        if !cmd.status().map(|s| s.success()).unwrap_or(false) {
            die("cargo build failed");
        }
        let dir = match t { Some(t) => ws().join("target").join(t).join("release"), None => ws().join("target").join("release") };
        let (p, suf) = plat(t);
        let dst = out.join(&p);
        fs::create_dir_all(&dst).unwrap();
        for stem in [EXE, "setup"] {
            let f = format!("{}{}", stem, suf);
            copy_all(&dir.join(&f), &dst.join(&f));
        }
        println!("built {}", dst.display());
    }
}

// ------------------------------------------------------------------ zip
fn dos_time(path: &Path) -> (u16, u16) {
    let secs = fs::metadata(path).and_then(|m| m.modified()).ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0);
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = (yoe + era * 400 + if m <= 2 { 1 } else { 0 }).max(1980);
    let time = ((rem / 3600) << 11 | (rem % 3600 / 60) << 5 | ((rem % 60) / 2)) as u16;
    let date = ((y - 1980) << 9 | m << 5 | d) as u16;
    (time, date)
}

fn executable(path: &Path, rel: &str) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if fs::metadata(path).map(|m| m.permissions().mode() & 0o111 != 0).unwrap_or(false) {
            return true;
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    let name = rel.rsplit('/').next().unwrap_or("");
    rel.ends_with(".sh") || rel.ends_with(".command") || (rel.contains("/bin/") && !name.contains('.'))
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut v: Vec<_> = fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    v.sort();
    for p in v {
        if p.is_dir() { walk(&p, out) } else { out.push(p) }
    }
}

fn zip(stage: &Path, out: &Path) -> usize {
    let base = stage.parent().unwrap();
    let mut files = Vec::new();
    walk(stage, &mut files);
    let (mut body, mut central) = (Vec::<u8>::new(), Vec::<u8>::new());
    for p in &files {
        let rel = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
        let data = fs::read(p).unwrap();
        let crc = deflate::crc32(&data);
        let packed = deflate::deflate(&data);
        let (method, payload) = if packed.len() < data.len() { (8u16, packed) } else { (0u16, data.clone()) };
        let (time, date) = dos_time(p);
        let mode: u32 = if executable(p, &rel) { 0o100755 } else { 0o100644 };
        let offset = body.len() as u32;
        let le16 = |v: &mut Vec<u8>, x: u16| v.extend(x.to_le_bytes());
        let le32 = |v: &mut Vec<u8>, x: u32| v.extend(x.to_le_bytes());
        // local header
        le32(&mut body, 0x0403_4b50); le16(&mut body, 20); le16(&mut body, 0x0800); le16(&mut body, method);
        le16(&mut body, time); le16(&mut body, date); le32(&mut body, crc);
        le32(&mut body, payload.len() as u32); le32(&mut body, data.len() as u32);
        le16(&mut body, rel.len() as u16); le16(&mut body, 0);
        body.extend(rel.as_bytes()); body.extend(&payload);
        // central directory entry
        le32(&mut central, 0x0201_4b50); le16(&mut central, (3 << 8) | 20); le16(&mut central, 20);
        le16(&mut central, 0x0800); le16(&mut central, method); le16(&mut central, time); le16(&mut central, date);
        le32(&mut central, crc); le32(&mut central, payload.len() as u32); le32(&mut central, data.len() as u32);
        le16(&mut central, rel.len() as u16); le16(&mut central, 0); le16(&mut central, 0); le16(&mut central, 0);
        le16(&mut central, 0); le32(&mut central, mode << 16); le32(&mut central, offset);
        central.extend(rel.as_bytes());
    }
    let mut z = body;
    let cd_off = z.len() as u32;
    z.extend(&central);
    z.extend(0x0605_4b50u32.to_le_bytes());
    z.extend([0u8; 4]);
    z.extend((files.len() as u16).to_le_bytes());
    z.extend((files.len() as u16).to_le_bytes());
    z.extend((central.len() as u32).to_le_bytes());
    z.extend(cd_off.to_le_bytes());
    z.extend([0u8; 2]);
    fs::write(out, z).unwrap();
    files.len()
}

fn release(targets: &[String], collect: &[String], no_build: bool) {
    let dist = ws().join("dist");
    let bins = dist.join("bin");
    if !no_build {
        build(targets, &bins);
    } else {
        check_bin_name();
    }
    let name = format!("{}-{}", NAME, VERSION);
    let stage = dist.join("stage").join(&name);
    let _ = fs::remove_dir_all(dist.join("stage"));
    fs::create_dir_all(stage.join("states")).unwrap();
    for item in ["README.md", "installer-windows", "installer-macos", "installer-linux", "resources"] {
        let p = ws().join(item);
        if p.exists() {
            copy_all(&p, &stage.join(item));
        }
    }
    copy_all(&ws().join("states").join("README.txt"), &stage.join("states").join("README.txt"));
    let mut sources = vec![bins];
    sources.extend(collect.iter().map(PathBuf::from));
    for s in sources {
        if s.is_dir() {
            copy_all(&s, &stage.join("bin"));
        }
    }
    let plats: Vec<String> = fs::read_dir(stage.join("bin")).map(|r| r.flatten()
        .map(|e| e.file_name().to_string_lossy().to_string()).collect()).unwrap_or_default();
    if plats.is_empty() {
        die("no binaries: build first or pass --collect DIR");
    }
    let out = dist.join(format!("{}.zip", name));
    let n = zip(&stage, &out);
    println!("{} ({} files; platforms: {})", out.display(), n, plats.join(", "));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut targets, mut collect, mut out, mut no_build) = (vec![], vec![], None, false);
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => { i += 1; targets.push(args.get(i).cloned().unwrap_or_else(|| die("--target TRIPLE"))) }
            "--collect" => { i += 1; collect.push(args.get(i).cloned().unwrap_or_else(|| die("--collect DIR"))) }
            "--out" => { i += 1; out = Some(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| die("--out DIR")))) }
            "--no-build" => no_build = true,
            x => die(&format!("unknown option {}", x)),
        }
        i += 1;
    }
    match args.first().map(String::as_str) {
        Some("build") => build(&targets, &out.unwrap_or_else(|| ws().join("dist").join("bin"))),
        Some("release") => release(&targets, &collect, no_build),
        _ => die("usage: cargo xtask build|release [--target TRIPLE]... [--collect DIR]... [--out DIR] [--no-build]"),
    }
}
