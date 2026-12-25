//! OS launchers created in the main folder: Windows .lnk/.bat, macOS .app,
//! Linux .desktop/.sh. All named `<NAME>-<label>` and using the label's icon.
use crate::install::{app_exe, desktop, hidden, home, is_launcher};
use appinfo::{paths, BUNDLE_PREFIX, CONSOLE, DESCRIPTION, EXE, LINUX_CATEGORIES, NAME, VERSION};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

fn write(path: &Path, text: &str, executable: bool) -> io::Result<()> {
    fs::write(path, text)?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    #[cfg(not(unix))]
    let _ = executable;
    Ok(())
}

fn icon(root: &Path, name: &str) -> Option<PathBuf> {
    let p = root.join("states").join("icons").join(name);
    if p.is_file() { Some(p) } else { None }
}

/// Launchers from an earlier setup (maybe another label).
pub fn remove_old(root: &Path) {
    if let Ok(rd) = fs::read_dir(root) {
        for e in rd.flatten() {
            if is_launcher(&e.file_name().to_string_lossy()) {
                let p = e.path();
                let _ = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
            }
        }
    }
}

pub fn make(root: &Path, label: &str, extra: bool, warns: &mut Vec<String>) -> io::Result<String> {
    match std::env::consts::OS {
        "windows" => windows(root, label, extra, warns),
        "macos" => macos(root, label),
        _ => linux(root, label, extra),
    }
}

// ------------------------------------------------------------------ Windows
fn ps_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn make_lnk(lnk: &Path, target: &Path, workdir: &Path, ico: &Option<PathBuf>, title: &str) -> bool {
    let icon = ico.as_ref().map(|i| format!("$s.IconLocation={};", ps_quote(&format!("{},0", i.display()))))
        .unwrap_or_default();
    let script = format!(
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut({});$s.TargetPath={};\
         $s.WorkingDirectory={};{}$s.Description={};$s.Save()",
        ps_quote(&lnk.display().to_string()), ps_quote(&target.display().to_string()),
        ps_quote(&workdir.display().to_string()), icon, ps_quote(title));
    hidden(Command::new("powershell").args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &script]))
        .output().map(|o| o.status.success()).unwrap_or(false)
}

fn windows(root: &Path, label: &str, extra: bool, warns: &mut Vec<String>) -> io::Result<String> {
    let title = format!("{}-{}", NAME, label);
    let exe = app_exe(root);
    let rel = format!("bin\\{}\\{}", paths::platform(), paths::exe_name(EXE));
    let bat = if CONSOLE {
        format!("@echo off\r\n\"%~dp0{}\" %*\r\n", rel)
    } else {
        format!("@echo off\r\nstart \"\" \"%~dp0{}\" %*\r\n", rel)
    };
    write(&root.join(format!("{}.bat", title)), &bat, false)?;
    let ico = icon(root, "app.ico");
    let mut notes = Vec::new();
    let lnk = root.join(format!("{}.lnk", title));
    let main_ok = make_lnk(&lnk, &exe, root, &ico, &title);
    if !main_ok {
        warns.push(format!("Shortcut: FAILED to create {}", lnk.display()));
    }
    if extra {
        let mut places = vec![("Desktop", desktop())];
        if let Some(a) = std::env::var_os("APPDATA") {
            let sm = PathBuf::from(a).join("Microsoft").join("Windows").join("Start Menu").join("Programs");
            let _ = fs::create_dir_all(&sm);
            places.push(("Start menu", sm));
        }
        for (what, dir) in places {
            let l = dir.join(format!("{}.lnk", title));
            if make_lnk(&l, &exe, root, &ico, &title) {
                notes.push(format!("{}: {}", what, l.display()));
            } else {
                warns.push(format!("{}: FAILED to create {}", what, l.display()));
            }
        }
    }
    let start = format!("{}.{}", title, if main_ok { "lnk" } else { "bat" });
    Ok(format!("Start {} by double-clicking {} in the main folder.\n{}", NAME, start, notes.join("\n")))
}

// -------------------------------------------------------------------- macOS
fn unquarantine(p: &Path) {
    let _ = Command::new("xattr").args(["-dr", "com.apple.quarantine"]).arg(p).output();
}

fn macos(root: &Path, label: &str) -> io::Result<String> {
    let title = format!("{}-{}", NAME, label);
    let app = root.join(format!("{}.app", title));
    if app.exists() {
        fs::remove_dir_all(&app)?;
    }
    let contents = app.join("Contents");
    fs::create_dir_all(contents.join("MacOS"))?;
    fs::create_dir_all(contents.join("Resources"))?;
    if let Some(i) = icon(root, "app.icns") {
        fs::copy(i, contents.join("Resources").join("app.icns"))?;
    }
    let ident: String = label.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    let ver = VERSION.trim_start_matches("v-").replace('-', ".");
    let plist = format!(r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>{t}</string>
  <key>CFBundleDisplayName</key><string>{t}</string>
  <key>CFBundleIdentifier</key><string>{b}.{i}</string>
  <key>CFBundleExecutable</key><string>{n}</string>
  <key>CFBundleIconFile</key><string>app</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>{v}</string>
  <key>CFBundleShortVersionString</key><string>{v}</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
"#, t = title, b = BUNDLE_PREFIX, i = ident, n = NAME, v = ver);
    write(&contents.join("Info.plist"), &plist, false)?;
    let bin = format!("$ROOT/bin/{}/{}", paths::platform(), EXE);
    let run = if CONSOLE {
        format!("exec open -a Terminal \"{}\"", bin)
    } else {
        format!("exec \"{}\" \"$@\"", bin)
    };
    write(&contents.join("MacOS").join(NAME),
          &format!("#!/bin/sh\nROOT=\"$(cd \"$(dirname \"$0\")/../../..\" && pwd)\"\n{}\n", run), true)?;
    unquarantine(root);
    Ok(format!("Start {} by double-clicking {}.app in the main folder.\n\
                First launch: right-click it > Open, then confirm (macOS warns\n\
                about apps from unidentified developers).", NAME, title))
}

// -------------------------------------------------------------------- Linux
fn desktop_quote(s: &str) -> String {
    if s.chars().any(|c| " \t\"'\\$`<>~|&;*?#()".contains(c)) {
        let mut q = String::from("\"");
        for c in s.chars() {
            if "\"`$\\".contains(c) {
                q.push('\\');
            }
            q.push(c);
        }
        q.push('"');
        q
    } else {
        s.to_string()
    }
}

fn linux(root: &Path, label: &str, extra: bool) -> io::Result<String> {
    let title = format!("{}-{}", NAME, label);
    let exe = app_exe(root);
    let png = icon(root, "icon-256.png").map(|p| p.display().to_string()).unwrap_or_default();
    let entry = format!(
        "[Desktop Entry]\nType=Application\nName={t}\nComment={c}\nExec={e} %F\nPath={p}\nIcon={i}\n\
         Terminal={term}\nCategories={cat}\nStartupWMClass={t}\n",
        t = title, c = DESCRIPTION, e = desktop_quote(&exe.display().to_string()), p = root.display(),
        i = png, term = CONSOLE, cat = LINUX_CATEGORIES);
    let desk = root.join(format!("{}.desktop", title));
    write(&desk, &entry, true)?;
    let _ = Command::new("gio").args(["set"]).arg(&desk).args(["metadata::trusted", "true"]).output();
    write(&root.join(format!("{}.sh", title)),
          &format!("#!/bin/sh\nROOT=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nexec \"$ROOT/bin/{}/{}\" \"$@\"\n",
                   paths::platform(), EXE), true)?;
    let mut msg = format!("Start {} by double-clicking {}.desktop in the main folder (if\n\
                           your file manager asks, choose 'Allow Launching' / 'Trust'), or run ./{}.sh",
                          NAME, title, title);
    if extra {
        let apps = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from)
            .unwrap_or_else(|| home().join(".local").join("share")).join("applications");
        fs::create_dir_all(&apps)?;
        let f = apps.join(format!("{}-{}.desktop", NAME.to_lowercase(), label));
        write(&f, &entry, true)?;
        msg.push_str(&format!("\nAdded to the applications menu: {}", f.display()));
    }
    Ok(msg)
}
