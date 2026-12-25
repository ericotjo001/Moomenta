//! Tiny `key = value` files (std only), used for states/install.cfg.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub type Config = BTreeMap<String, String>;

pub fn load(path: &Path) -> Config {
    fs::read_to_string(path)
        .map(|t| {
            t.lines()
                .filter_map(|l| {
                    let l = l.trim();
                    if l.starts_with('#') {
                        return None;
                    }
                    let (k, v) = l.split_once('=')?;
                    Some((k.trim().to_string(), v.trim().to_string()))
                })
                .collect()
        })
        .unwrap_or_default()
}

pub fn save(path: &Path, cfg: &Config) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut s = String::from("# written by setup / the app\n");
    for (k, v) in cfg {
        s.push_str(&format!("{} = {}\n", k, v));
    }
    fs::write(path, s)
}

/// Labels: letters, digits, '-' and '_', 1-24 characters.
pub fn valid_label(l: &str) -> bool {
    !l.is_empty() && l.len() <= 24 && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// This copy's label (chosen in setup; several labelled copies can coexist).
pub fn label() -> String {
    load(&crate::paths::config_file())
        .get("label")
        .filter(|l| valid_label(l))
        .cloned()
        .unwrap_or_else(|| "00".into())
}

/// Per-copy window class / title / app id: "<NAME>-<label>".
pub fn wm_class() -> String {
    format!("{}-{}", crate::NAME, label())
}
