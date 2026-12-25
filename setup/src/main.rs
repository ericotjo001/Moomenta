//! Setup: label + location → copy the main folder to `<location>/<NAME>-<label>`
//! (or update the copy there, keeping its states/), write states/install.cfg,
//! the labelled icon and the OS launchers. Started by installer-*/setup.*.
//!
//! Options: --yes                accept defaults, no questions
//!          --label LABEL        label of this copy (default 00)
//!          --dest FOLDER        put <NAME>-LABEL in FOLDER (default: Desktop)
//!          --here               keep it in this folder (no copy)
//!          --extra / --no-extra also / don't add Start menu + Desktop (Windows) or
//!                               applications-menu (Linux) entries
//!          --make-icons LABEL DIR   only write the icon files
mod deflate;
mod icon;
mod install;
mod launchers;

use appinfo::{config, paths, NAME, VERSION};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Default)]
struct Args {
    yes: bool,
    here: bool,
    label: Option<String>,
    dest: Option<String>,
    extra: Option<bool>,
    make_icons: Option<(String, String)>,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        match x.as_str() {
            "--yes" | "-y" => a.yes = true,
            "--here" => a.here = true,
            "--extra" => a.extra = Some(true),
            "--no-extra" => a.extra = Some(false),
            "--label" => a.label = Some(it.next().ok_or("--label needs a value")?),
            "--dest" => a.dest = Some(it.next().ok_or("--dest needs a value")?),
            "--make-icons" => {
                let l = it.next().ok_or("--make-icons LABEL DIR")?;
                let d = it.next().ok_or("--make-icons LABEL DIR")?;
                a.make_icons = Some((l, d));
            }
            "--help" | "-h" => {
                println!("{} {} setup\n  --yes  --label LABEL  --dest FOLDER  --here  --extra/--no-extra\n  \
                          --make-icons LABEL DIR", NAME, VERSION);
                std::process::exit(0);
            }
            _ => return Err(format!("Unknown option: {}", x)),
        }
    }
    Ok(a)
}

/// Prompt; Enter, EOF or no terminal = default.
fn ask(prompt: &str, default: &str) -> String {
    print!("{}", prompt);
    let _ = io::stdout().flush();
    let mut s = String::new();
    match io::stdin().lock().read_line(&mut s) {
        Ok(n) if n > 0 && !s.trim().is_empty() => s.trim().to_string(),
        _ => default.to_string(),
    }
}

fn open_folder(folder: &Path) {
    let prog = match std::env::consts::OS {
        "windows" => "explorer",
        "macos" => "open",
        _ => "xdg-open",
    };
    if let Err(e) = Command::new(prog).arg(folder).spawn() {
        println!("Could not open the folder: {}", e);
    }
}

/// states/install.cfg, labelled icon, launchers. Returns warning lines.
fn configure(root: &Path, label: &str, extra: bool) -> Result<Vec<String>, String> {
    let mut warns = Vec::new();
    let cfg_path = root.join("states").join("install.cfg");
    let mut cfg = config::load(&cfg_path);
    cfg.insert("label".into(), label.into());
    cfg.insert("version".into(), VERSION.into());
    cfg.insert("platform".into(), paths::platform());
    config::save(&cfg_path, &cfg).map_err(|e| format!("Could not write {}: {}", cfg_path.display(), e))?;
    if let Err(e) = icon::make_icons(label, &root.join("states").join("icons")) {
        warns.push(format!("Icon: FAILED ({})", e));
    }
    launchers::remove_old(root);
    let note = launchers::make(root, label, extra, &mut warns)
        .map_err(|e| format!("Creating the launcher failed: {}\nYou can still start {} with:\n  {}",
                             e, NAME, install::app_exe(root).display()))?;
    println!("{}", note);
    Ok(warns)
}

fn finished(folder: &Path, label: &str, updated: bool, warns: &[String], interactive: bool) {
    let name = format!("{}-{}", NAME, label);
    let mut text = if updated {
        format!("{} was updated to {}.\nYour settings and data (states/) were kept.", name, VERSION)
    } else {
        format!("{} {} is installed in:\n{}", NAME, VERSION, folder.display())
    };
    text.push_str(&format!("\n\nOpen the folder and start {} from there.", name));
    if !warns.is_empty() {
        text.push_str("\n\nNote:\n");
        text.push_str(&warns.join("\n"));
    }
    println!("\n{}\n", text);
    if interactive && ask("Open the folder now? [Y/n]: ", "y").to_lowercase().starts_with('y') {
        open_folder(folder);
    }
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    if let Some((l, d)) = &a.make_icons {
        return icon::make_icons(l, Path::new(d)).map_err(|e| e.to_string());
    }
    let here = paths::root();
    let plat = paths::platform();
    println!("\n{} {} setup   (OS: {})\n", NAME, VERSION, plat);
    if !install::app_exe(&here).is_file() {
        return Err(format!("This folder has no {} build for {}:\n  {} is missing.",
                           NAME, plat, install::app_exe(&here).display()));
    }
    let interactive = !a.yes;
    let current = config::load(&paths::config_file()).get("label").cloned()
        .filter(|l| config::valid_label(l)).unwrap_or_else(|| "00".into());
    let mut label = a.label.clone().unwrap_or(current);
    if a.label.is_none() && interactive {
        label = ask(&format!("Label for this copy (folder {}-LABEL; the icon shows its first 2 characters)\n\
                              [{}]: ", NAME, label), &label);
    }
    if !config::valid_label(&label) {
        return Err("The label may only use letters, digits, '-' and '_' (1-24 characters),\n\
                    e.g. 00, 01, work.".into());
    }
    let dest: PathBuf = if a.here {
        here.clone()
    } else if let Some(d) = &a.dest {
        install::target_for(&here, &install::expand(d), &label)
    } else {
        let desk = install::desktop();
        let parent = if interactive {
            let ans = ask(&format!("\nWhere should {}-{} go?  Enter = {}   '.' = keep it here\nFolder: ",
                                   NAME, label, desk.display()), "");
            if ans.is_empty() { desk } else if ans == "." { here.clone() } else { install::expand(&ans) }
        } else {
            desk
        };
        install::target_for(&here, &parent, &label)
    };
    install::check_target(&here, &dest)?;
    let os = std::env::consts::OS;
    let extra = match (a.extra, os) {
        (Some(x), _) => x,
        (None, "macos") => false,
        (None, _) if !interactive => os == "windows",
        (None, "windows") => ask("\nAlso add shortcuts to the Start menu and Desktop? [Y/n]: ", "y")
            .to_lowercase().starts_with('y'),
        (None, _) => ask("\nAlso add it to the applications menu? [y/N]: ", "n")
            .to_lowercase().starts_with('y'),
    };
    let updated = if dest != here {
        println!("\nCopying {} to {} ...", NAME, dest.display());
        install::copy_to(&here, &dest)?
    } else {
        false
    };
    let warns = configure(&dest, &label, extra)?;
    finished(&dest, &label, updated, &warns, interactive);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("\nERROR: {}", e);
        std::process::exit(1);
    }
}
