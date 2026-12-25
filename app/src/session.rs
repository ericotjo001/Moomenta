//! Operations shared by the web UI and the command-line flags. They report through a `log`
//! callback (web: activity panel, CLI: stdout) and stop when `stop()` says so.
use crate::agent::Brain;
use crate::memory::{human, Mem};
use crate::cortex::{Cortex, Power};
use crate::model::{self, Model};
use crate::sam::Cfg;
use crate::{drills, env, linalg, ollama, sam, store, teacher};
use appinfo::paths;
use serde_json::{json, Value};
use std::path::PathBuf;

pub type Log<'a> = &'a mut dyn FnMut(&str);
pub type Stop<'a> = &'a mut dyn FnMut() -> bool;

/// `<main folder>/ws/` — the workspace for environments.
pub fn ws_dir() -> PathBuf {
    paths::root().join("ws")
}

/// `ws/<model>-env/`, created with a short README if missing.
pub fn default_env(name: &str) -> PathBuf {
    let d = ws_dir().join(format!("{}-env", name));
    if !d.is_dir() && std::fs::create_dir_all(&d).is_ok() {
        let _ = std::fs::write(d.join("README.txt"), format!(
            "This is the default environment of the model '{}'.\n\
             Put any files or folders here (text, code, notes, anything). Moomenta reads them while it\n\
             learns and keeps watching: add, change or delete files at any time.\n", name));
    }
    d
}

fn load_or_new(name: &str, force_new: bool, mem: &mut Mem, log: Log) -> Model {
    let f = store::model_file(name);
    if !force_new && f.is_file() {
        match Model::load(&f) {
            Ok(m) => {
                log(&format!("loaded model '{}' ({} steps learned, ~{} RAM)", name, m.steps, human(m.bytes())));
                return m;
            }
            Err(e) => log(&format!("could not load '{}': {} — starting a new one", name, e)),
        }
    }
    let (inp, hid) = model::auto_dims(mem.measure().budget);
    let m = Model::new(inp, hid, linalg::Rng::from_time().next_u64());
    log(&format!("new model '{}': {} parameters in the folder model, ~{} RAM", name, m.params(), human(m.bytes())));
    m
}

/// Folder model + talking core of `name` (loaded, or new and sized to the memory budget).
/// Opens its environment: the last one used, else `ws/<name>-env`.
pub fn make_brain(name: &str, force_new: bool, env_path: Option<String>, st: &store::Settings, log: Log) -> Result<Brain, String> {
    if !store::valid_name(name) {
        return Err("names may use letters, digits, - and _ (1–24 characters)".into());
    }
    let mut mem = Mem::new(st.memory_fraction);
    let m = load_or_new(name, force_new, &mut mem, log);
    let dir = store::model_file(name).parent().unwrap().to_path_buf();
    let budget = mem.measure().budget;
    let mut dflt = sam::Sam::default_cfg(budget, st.vocab, st.memory_rows_log2);
    dflt.layers = st.memory_layers.min(16);
    let cache = budget / 8;
    let loaded = if force_new { None } else { sam::Sam::load(&dir, dflt, cache).ok().filter(|c| c.zd == m.enc.z) };
    // new columns: same shape, smaller feature table (each column must stay cheap)
    let mut new_cfg = dflt;
    new_cfg.feat_log2 = dflt.feat_log2.min(16);
    let max_cols = st.columns.min((budget as f64 * 0.4 / Cortex::column_bytes(&new_cfg, m.enc.z) as f64) as usize).max(1);
    let power = Power::named(&st.power);
    let core = match loaded {
        Some(c) => {
            let new_cfg = Cfg { feat_log2: c.cfg.feat_log2.min(16), ..c.cfg };
            Cortex::load(c, &dir, new_cfg, max_cols, power, cache)
        }
        None => {
            sam::Sam::wipe(&dir);
            Cortex::wipe(&dir);
            let s = sam::Sam::new(dflt, m.enc.z, &dir, cache, linalg::Rng::from_time().next_u64())
                .map_err(|e| format!("cannot create the memory tables in {}: {}", dir.display(), e))?;
            Cortex::new(s, &dir, new_cfg, max_cols, power, cache)
        }
    };
    let c = core.cfg();
    log(&format!("cortex: {} column(s) of up to {} ({} power) · each column {:.1} billion parameters ({} layers × {} rows × {}), {} active per word",
                 core.cols.len(), core.max_cols, st.power, core.cols[0].sam.params() as f64 / 1e9, c.layers, c.rows(), c.d, core.active_params_per_word()));
    let mut b = Brain::new(name.to_string(), m, core, Mem::new(st.memory_fraction), st.threads, st.batch);
    let env = env_path
        .or_else(|| if force_new { None } else { store::last_env_of(name) })
        .unwrap_or_else(|| default_env(name).to_string_lossy().into_owned());
    open_env(&mut b, &env, log);
    if force_new {
        save(&mut b, log);
    }
    Ok(b)
}

pub fn open_env(b: &mut Brain, path: &str, log: Log) {
    let p = PathBuf::from(path.trim().trim_matches('"'));
    let p = p.canonicalize().unwrap_or(p);
    if !p.is_dir() {
        log(&format!("note: {} is not a folder (yet) — Moomenta will wait for it to appear", p.display()));
    }
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "root".into());
    let name: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(24).collect();
    store::remember_env(&name, &p.to_string_lossy());
    b.set_env(name.clone(), env::Env::open(p.clone(), 100_000));
    store::save_info(&b.name, &p.to_string_lossy(), b.model.steps);
    log(&format!("environment '{}' = {}", name, p.display()));
}

pub fn save(b: &mut Brain, log: Log) {
    match b.save_all() {
        Ok(()) => log(&format!("saved '{}'", b.name)),
        Err(e) => log(&format!("save failed: {}", e)),
    }
}

pub fn learn(b: &mut Brain, steps: Option<u64>, stop: Stop, log: Log) {
    if b.env.is_none() {
        log("open an environment first");
        return;
    }
    log(&format!("learning from '{}'…", b.env_name));
    b.learn(steps, &mut *stop, |s| log(s));
    log(&format!("stopped. {}", b.status_line(0.0)));
    save(b, log);
}

pub fn teach(b: &mut Brain, st: &store::Settings, rounds: u32, stop: Stop, log: Log) {
    let ol = ollama::Ollama::new(&st.ollama_url, &st.ollama_model);
    log(&format!("teaching up to {} rounds with {}", rounds, st.ollama_model));
    teacher::teach(b, &ol, rounds, st.lessons, st.target, stop, log);
    save(b, log);
}

/// Built-in reasoning drills: sums by counting up step by step (or answer-only, for comparison).
pub fn drill(b: &mut Brain, rounds: usize, steps: bool, stop: Stop, log: Log) {
    for r in 1..=rounds {
        let t = drills::text(steps, 400, &mut b.rng);
        let l = b.lm_train(&t, 1);
        let (tr, ho) = drills::quiz(b);
        log(&format!("drill round {}: loss {:.3} · sums right: drilled pairs {:.0}%, never-seen pairs {:.0}%", r, l, tr * 100.0, ho * 100.0));
        if stop() {
            break;
        }
    }
    save(b, log);
}

pub fn practice(b: &mut Brain, rounds: usize, stop: Stop, log: Log) {
    let (s0, r0) = b.practice_exam(200, 7);
    log(&format!("self-practice (rewards it checks itself) · before: sums {:.0}%, repeat-back {:.0}%", s0 * 100.0, r0 * 100.0));
    for r in 1..=rounds {
        let reward = b.practice(100, 8);
        let (s, p) = b.practice_exam(200, 7);
        let (tr, ho) = drills::quiz(b);
        log(&format!("round {}: mean reward {:.2} · sums {:.0}%, repeat-back {:.0}% · word sums: drilled {:.0}%, never-drilled {:.0}%",
                     r, reward, s * 100.0, p * 100.0, tr * 100.0, ho * 100.0));
        if stop() {
            break;
        }
    }
    save(b, log);
}

/// Everything the UI shows about a loaded model.
pub fn status(b: &mut Brain) -> Value {
    b.sync_env();
    b.rebalance();
    let c = &b.core;
    let env = b.env.as_ref().map(|e| json!({
        "name": b.env_name, "path": e.root.to_string_lossy(), "files": e.files.len(), "seen": e.seen,
        "scans": e.scans, "exists": e.exists,
        "surprising": e.most_surprising(6).into_iter().map(|(f, s, v)| json!({"file": f, "surprise": s, "visits": v})).collect::<Vec<_>>(),
    }));
    json!({
        "name": b.name,
        "steps": b.model.steps,
        "loss": if b.last_loss.is_finite() { json!(b.last_loss) } else { Value::Null },
        "memories": b.index.entries.len(),
        "core": {
            "params": c.params(), "active": c.active_params_per_word(), "disk": c.disk_bytes(),
            "cache": c.cached_bytes(), "hit_rate": c.hit_rate(),
            "words": c.tokens_seen(), "vocab": c.vocab_len(), "layers": c.cfg().layers, "rows": c.cfg().rows(),
        },
        "cortex": {
            "max": c.max_cols, "k": c.power.k, "learned": c.stats.learned, "skipped": c.stats.skipped,
            "questions": c.stats.questions, "woken": c.stats.woken,
            "columns": c.cols.iter().enumerate().map(|(i, col)| json!({
                "id": i, "label": col.label, "blocks": col.blocks, "words": col.sam.tokens_seen,
                "loss": if col.loss.is_finite() { json!(col.loss) } else { Value::Null }, "vocab": col.sam.vocab.len(),
            })).collect::<Vec<_>>(),
        },
        "memory": { "total": b.budget.total, "avail": b.budget.avail, "rss": b.budget.rss, "budget": b.budget.budget,
                    "using": b.used_bytes(), "fraction": b.mem.fraction },
        "env": env,
        "threads": b.threads,
    })
}

/// Model sizes offered when creating a model: (key, label, rows_log2, layers).
pub const SIZES: [(&str, &str, usize, usize); 4] = [
    ("small", "Small · 0.5 billion parameters", 20, 2),
    ("medium", "Medium · 8.7 billion parameters", 24, 2),
    ("large", "Large · 137 billion parameters", 28, 2),
    ("huge", "Huge · 2.2 trillion parameters", 32, 2),
];

/// Settings for a new model of the given size (unknown size = the settings as they are).
pub fn sized(st: &store::Settings, size: &str) -> store::Settings {
    let mut s = st.clone();
    if let Some(&(_, _, r, l)) = SIZES.iter().find(|x| x.0 == size) {
        s.memory_rows_log2 = r;
        s.memory_layers = l;
    }
    s
}

/// Deletes every model, the `ws/` folder with all default environments, the list of known
/// environments and the teacher's curriculum. Folders outside `ws/` are only forgotten, never
/// deleted. Settings are kept.
pub fn reset_all(log: Log) -> Result<(), String> {
    let gone = |p: PathBuf| -> Result<(), String> {
        match std::fs::remove_dir_all(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(format!("could not delete {}: {}", p.display(), e)),
            _ => Ok(()),
        }
    };
    gone(store::models_dir())?;
    gone(ws_dir())?;
    gone(teacher::dir())?;
    let _ = std::fs::remove_file(paths::states_dir().join("environments.cfg"));
    log("reset: all models, all ws/ environments and the curriculum were deleted (settings kept)");
    Ok(())
}

/// Blob Builders training: lessons + rewarded practice, then a quiz on trained and held-out goals.
pub fn build_train(b: &mut Brain, rounds: usize, stop: Stop, log: Log) {
    log("Blob Builders: learning to build (lessons, then practice rewarded by overlap with the target shape)");
    for r in 1..=rounds {
        let t = std::time::Instant::now();
        let (loss, reward) = b.build_round(300, 20, 6);
        let [tr, np, ns] = b.build_quiz(30);
        log(&format!("  build round {}: loss {:.3} · reward {:.2} · exact builds: trained {:.0}%, new places {:.0}%, new sizes {:.0}% (overlap {:.0}/{:.0}/{:.0}%) ({:.0}s)",
                     r, loss, reward, tr.1 * 100.0, np.1 * 100.0, ns.1 * 100.0, tr.0 * 100.0, np.0 * 100.0, ns.0 * 100.0, t.elapsed().as_secs_f64()));
        if stop() {
            break;
        }
    }
    save(b, log);
}
