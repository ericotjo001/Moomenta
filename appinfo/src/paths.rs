//! Every path the app uses, relative to the main folder (never the CWD).
//!
//! `<main>/bin/<os>-<arch>/`  the program (and, in a release, `setup`)
//! `<main>/states/`           written at runtime: install.cfg, settings, data, icons/
//! `<main>/resources/`        optional read-only data shipped with the app
use std::path::{Path, PathBuf};

/// e.g. "windows-x86_64", "macos-aarch64", "linux-x86_64".
pub fn platform() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// `stem` + ".exe" on Windows.
pub fn exe_name(stem: &str) -> String {
    format!("{}{}", stem, std::env::consts::EXE_SUFFIX)
}

fn exe_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    #[cfg(unix)]
    let exe = exe.canonicalize().unwrap_or(exe);
    exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
}

/// The main folder. Released/installed: `<root>/bin/<platform>/<exe>`.
/// Development (`cargo run`): the workspace folder that holds `target/`.
pub fn root() -> PathBuf {
    let dir = exe_dir();
    if let Some(bin) = dir.parent() {
        if bin.file_name().is_some_and(|n| n == "bin") {
            if let Some(r) = bin.parent() {
                return r.to_path_buf();
            }
        }
    }
    for a in dir.ancestors() {
        if a.file_name().is_some_and(|n| n == "target") {
            if let Some(ws) = a.parent() {
                if ws.join("Cargo.toml").is_file() {
                    return ws.to_path_buf();
                }
            }
        }
    }
    dir
}

pub fn states_dir() -> PathBuf {
    root().join("states")
}

pub fn resources_dir() -> PathBuf {
    root().join("resources")
}

/// Icons made by setup for this copy's label (icon-*.png, app.ico, app.icns, icon-64.rgba).
pub fn icons_dir() -> PathBuf {
    states_dir().join("icons")
}

/// Written by setup: label, version, platform.
pub fn config_file() -> PathBuf {
    states_dir().join("install.cfg")
}
