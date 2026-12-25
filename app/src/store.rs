//! Where models and remembered environments live (all under states/).
//!   states/models/<name>/model.bin + info.cfg
//!   states/environments.cfg   name = folder path
//!   states/settings.cfg       memory_fraction, threads, batch
use appinfo::{config, paths};
use std::path::PathBuf;

pub fn models_dir() -> PathBuf {
    paths::states_dir().join("models")
}

pub fn model_file(name: &str) -> PathBuf {
    models_dir().join(name).join("model.bin")
}

pub fn list_models() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(models_dir())
        .map(|rd| rd.flatten().filter(|e| e.path().join("model.bin").is_file()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

pub fn save_info(name: &str, env: &str, steps: u64) {
    let f = models_dir().join(name).join("info.cfg");
    let mut c = config::load(&f);
    c.insert("steps".into(), steps.to_string());
    if !env.is_empty() {
        c.insert("last_environment".into(), env.into());
    }
    let _ = config::save(&f, &c);
}

pub fn last_env_of(name: &str) -> Option<String> {
    config::load(&models_dir().join(name).join("info.cfg")).get("last_environment").cloned()
}

fn envs_file() -> PathBuf {
    paths::states_dir().join("environments.cfg")
}

pub fn list_envs() -> Vec<(String, String)> {
    config::load(&envs_file()).into_iter().collect()
}

pub fn remember_env(name: &str, path: &str) {
    let mut c = config::load(&envs_file());
    c.insert(name.into(), path.into());
    let _ = config::save(&envs_file(), &c);
}

pub fn valid_name(n: &str) -> bool {
    config::valid_label(n)
}

#[derive(Clone)]
pub struct Settings {
    pub memory_fraction: f64,
    pub threads: usize,
    pub batch: usize,
    pub vocab: usize,
    pub memory_rows_log2: usize,
    pub memory_layers: usize,
    pub ollama_url: String,
    pub ollama_model: String,
    pub lessons: usize,
    pub target: f32,
    /// low | balanced | full (threads, columns answering, how much is skipped as known)
    pub power: String,
    /// most columns (learning modules) a model may grow
    pub columns: usize,
}

pub fn settings() -> Settings {
    let f = paths::states_dir().join("settings.cfg");
    let mut c = config::load(&f);
    let get = |c: &config::Config, k: &str| c.get(k).and_then(|v| v.parse::<f64>().ok());
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let s = Settings {
        memory_fraction: get(&c, "memory_fraction").unwrap_or(0.5).clamp(0.05, 0.5),
        threads: get(&c, "threads").filter(|t| *t >= 1.0).map(|t| t as usize)
            .unwrap_or_else(|| crate::cortex::power_threads(c.get("power").map(String::as_str).unwrap_or("balanced"), cores)),
        batch: get(&c, "batch").filter(|b| *b >= 2.0).map(|b| b as usize).unwrap_or(32),
        vocab: get(&c, "vocab").filter(|v| *v >= 100.0).map(|v| v as usize).unwrap_or(16000),
        memory_rows_log2: get(&c, "memory_rows_log2").map(|v| v as usize).unwrap_or(24),
        memory_layers: get(&c, "memory_layers").map(|v| v as usize).unwrap_or(2),
        ollama_url: c.get("ollama_url").cloned().unwrap_or_else(|| "http://127.0.0.1:11434".into()),
        ollama_model: c.get("ollama_model").cloned().unwrap_or_else(|| "gemma4:latest".into()),
        lessons: get(&c, "lessons").filter(|v| *v >= 1.0).map(|v| v as usize).unwrap_or(4),
        target: get(&c, "target").map(|v| v as f32).unwrap_or(7.0),
        power: c.get("power").filter(|p| matches!(p.as_str(), "low" | "balanced" | "full")).cloned().unwrap_or_else(|| "balanced".into()),
        columns: get(&c, "columns").filter(|v| *v >= 1.0).map(|v| (v as usize).min(64)).unwrap_or(16),
    };
    let missing = ["power", "columns", "vocab", "memory_rows_log2", "memory_layers", "ollama_url", "ollama_model", "lessons", "target"].iter().any(|k| !c.contains_key(*k));
    if missing {
        for (k, v) in [("vocab", s.vocab.to_string()), ("memory_rows_log2", s.memory_rows_log2.to_string()), ("memory_layers", s.memory_layers.to_string()), ("ollama_url", s.ollama_url.clone()), ("ollama_model", s.ollama_model.clone()),
                       ("lessons", s.lessons.to_string()), ("target", s.target.to_string()), ("power", s.power.clone()), ("columns", s.columns.to_string())] {
            c.entry(k.into()).or_insert(v);
        }
    }
    if !f.is_file() || missing {
        c.insert("memory_fraction".into(), "0.5".into());
        c.insert("threads".into(), "0".into());
        c.insert("batch".into(), "32".into());
        let _ = config::save(&f, &c);
    }
    s
}

/// An unfinished job of a model (`states/models/<name>/job.cfg`), so it can be resumed later.
#[derive(Clone, Debug, PartialEq)]
pub struct Unfinished {
    pub kind: String,
    pub done: u64,
    pub total: u64,
}

fn job_file(name: &str) -> PathBuf {
    models_dir().join(name).join("job.cfg")
}

pub fn unfinished(name: &str) -> Option<Unfinished> {
    let c = config::load(&job_file(name));
    let num = |k: &str| c.get(k).and_then(|v| v.parse().ok()).unwrap_or(0);
    Some(Unfinished { kind: c.get("kind")?.clone(), done: num("done"), total: num("total") })
}

pub fn set_unfinished(name: &str, u: Option<&Unfinished>) {
    match u {
        Some(u) => {
            let mut c = std::collections::BTreeMap::new();
            c.insert("kind".to_string(), u.kind.clone());
            c.insert("done".to_string(), u.done.to_string());
            c.insert("total".to_string(), u.total.to_string());
            let _ = config::save(&job_file(name), &c);
        }
        None => {
            let _ = std::fs::remove_file(job_file(name));
        }
    }
}

fn last_file() -> PathBuf {
    paths::states_dir().join("last.cfg")
}

/// The model that was open last time (loaded again when the app starts).
pub fn last_model() -> Option<String> {
    config::load(&last_file()).get("model").cloned().filter(|n| list_models().contains(n))
}

pub fn set_last_model(name: Option<&str>) {
    let mut c = config::load(&last_file());
    match name {
        Some(n) => c.insert("model".into(), n.into()),
        None => c.remove("model"),
    };
    let _ = config::save(&last_file(), &c);
}
