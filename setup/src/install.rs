//! Put the main folder where the user wants it: `<location>/<NAME>-<label>`.
//! A copy gets only this platform's program binary (no setup, no installer-*,
//! no dev files). An existing copy there is UPDATED: bin/ is replaced, states/ kept.
use appinfo::{paths, EXE, NAME};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Never copied into an installed copy (dev files + the installer itself).
pub const SKIP_TOP: &[&str] = &[
    ".git", ".github", ".gitignore", ".cargo", "CLAUDE.md", "Cargo.toml", "Cargo.lock", "target",
    "dist", "appinfo", "app", "setup", "xtask", "installer-windows", "installer-macos",
    "installer-linux",
];
const LAUNCHER_EXT: &[&str] = &[".app", ".desktop", ".sh", ".bat", ".lnk"];

pub fn is_launcher(name: &str) -> bool {
    name.starts_with(&format!("{}-", NAME)) && LAUNCHER_EXT.iter().any(|e| name.ends_with(e))
}

pub fn app_exe(root: &Path) -> PathBuf {
    root.join("bin").join(paths::platform()).join(paths::exe_name(EXE))
}

pub fn is_install(dest: &Path) -> bool {
    app_exe(dest).is_file() && dest.join("states").is_dir()
}

pub fn same(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn expand(p: &str) -> PathBuf {
    let p = p.trim();
    if p == "~" {
        home()
    } else if let Some(rest) = p.strip_prefix("~/") {
        home().join(rest)
    } else {
        PathBuf::from(p)
    }
}

pub fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// The user's Desktop folder (handles OneDrive / localised names).
pub fn desktop() -> PathBuf {
    let h = home();
    let out = match std::env::consts::OS {
        "windows" => hidden(Command::new("powershell").args(["-NoProfile", "-Command",
            "[Environment]::GetFolderPath('Desktop')"])).output().ok(),
        "linux" => Command::new("xdg-user-dir").arg("DESKTOP").output().ok(),
        _ => None,
    };
    if let Some(o) = out {
        let p = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
        if o.status.success() && p.is_dir() && p != h {
            return p;
        }
    }
    let d = h.join("Desktop");
    if d.is_dir() { d } else { h }
}

/// `<parent>/<NAME>-<label>`; picking this folder itself ("keep here") keeps it.
pub fn target_for(here: &Path, parent: &Path, label: &str) -> PathBuf {
    if same(parent, here) {
        return here.to_path_buf();
    }
    let d = parent.join(format!("{}-{}", NAME, label));
    if same(&d, here) { here.to_path_buf() } else { d }
}

pub fn check_target(here: &Path, dest: &Path) -> Result<(), String> {
    if dest == here {
        return Ok(());
    }
    if let (Some(Ok(p)), Ok(h)) = (dest.parent().map(fs::canonicalize), fs::canonicalize(here)) {
        if p.starts_with(&h) {
            return Err(format!("The new location can't be inside the current {} folder.", NAME));
        }
    }
    if dest.exists() {
        if !dest.is_dir() {
            return Err(format!("{} exists and is not a folder.", dest.display()));
        }
        let empty = fs::read_dir(dest).map(|mut d| d.next().is_none()).unwrap_or(false);
        if !empty && !is_install(dest) {
            return Err(format!("{} already exists and is not a {} folder.\nChoose another location.",
                               dest.display(), NAME));
        }
    }
    match dest.parent() {
        Some(p) if p.is_dir() => Ok(()),
        _ => Err(format!("The folder {} does not exist.",
                         dest.parent().unwrap_or(Path::new("?")).display())),
    }
}

fn copy_all(src: &Path, dst: &Path) -> std::io::Result<()> {
    if src.is_dir() {
        fs::create_dir_all(dst)?;
        for e in fs::read_dir(src)? {
            let e = e?;
            copy_all(&e.path(), &dst.join(e.file_name()))?;
        }
        Ok(())
    } else {
        fs::copy(src, dst).map(|_| ()) // keeps permissions (exec bit) on Unix
    }
}

fn copy_tree(here: &Path, dest: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dest)?;
    let plat = paths::platform();
    let setup = paths::exe_name("setup");
    for e in fs::read_dir(here)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().to_string();
        if SKIP_TOP.contains(&name.as_str()) || is_launcher(&name) || name.starts_with("bin.old-") {
            continue;
        }
        match name.as_str() {
            "states" => {
                // never copy (or overwrite) config/data; only the README
                fs::create_dir_all(dest.join("states"))?;
                let r = e.path().join("README.txt");
                if r.is_file() {
                    fs::copy(&r, dest.join("states").join("README.txt"))?;
                }
            }
            "bin" => {
                // only this platform's program (not setup, not other platforms)
                let src = e.path().join(&plat);
                let dst = dest.join("bin").join(&plat);
                fs::create_dir_all(&dst)?;
                for f in fs::read_dir(&src)? {
                    let f = f?;
                    if f.file_name().to_string_lossy() != setup {
                        copy_all(&f.path(), &dst.join(f.file_name()))?;
                    }
                }
            }
            _ => copy_all(&e.path(), &dest.join(&name))?,
        }
    }
    Ok(())
}

/// Copy the program to `dest`. Returns true when an existing copy was updated.
pub fn copy_to(here: &Path, dest: &Path) -> Result<bool, String> {
    let update = is_install(dest) && !same(dest, here);
    let mut old = None;
    if update {
        // Move the old program aside first: on Windows this fails while that copy
        // is running (its files are in use), before anything has been changed.
        let o = dest.join(format!("bin.old-{}", std::process::id()));
        fs::rename(dest.join("bin"), &o).map_err(|e| {
            format!("{} seems to be running ({}).\nClose it and run setup again.",
                    dest.file_name().unwrap_or_default().to_string_lossy(), e)
        })?;
        old = Some(o);
    }
    match copy_tree(here, dest) {
        Err(e) => {
            if let Some(o) = &old {
                let _ = fs::remove_dir_all(dest.join("bin"));
                let _ = fs::rename(o, dest.join("bin"));
            }
            Err(format!("Could not copy {} to {}:\n{}", NAME, dest.display(), e))
        }
        Ok(()) => {
            if let Some(o) = old {
                let _ = fs::remove_dir_all(o);
            }
            Ok(update)
        }
    }
}
