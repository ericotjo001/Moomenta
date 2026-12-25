//! JSON API behind the web UI. One model is loaded at a time. Long work (learning, teaching,
//! drills, loading a model) runs as a background job that owns the model until it ends;
//! the UI polls /api/state for the log and progress, and can ask it to stop.
use crate::agent::Brain;
use crate::session::{self, Log, Stop};
use crate::web::{open_folder, Req};
use crate::{blocks, drills, store, teacher};
use appinfo::{config, paths, NAME, VERSION};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

pub struct App {
    brain: Option<Brain>,
    st: store::Settings,
    busy: Option<String>,
    log: Vec<(u64, String)>,
    next: u64,
    stop: Arc<AtomicBool>,
    info: Value,
    last_build: Option<(String, Vec<blocks::Cube>)>,
}

type Job = Box<dyn FnOnce(Option<Brain>, Stop, Log) -> Option<Brain> + Send>;

impl App {
    pub fn new(st: store::Settings) -> App {
        App { brain: None, st, busy: None, log: vec![], next: 1, stop: Arc::new(AtomicBool::new(false)), info: Value::Null, last_build: None }
    }
    fn push(&mut self, s: &str) {
        for line in s.lines() {
            self.log.push((self.next, line.to_string()));
            self.next += 1;
        }
        if self.log.len() > 600 {
            self.log.drain(..self.log.len() - 600);
        }
    }
}

fn lock(app: &Arc<Mutex<App>>) -> MutexGuard<'_, App> {
    app.lock().unwrap_or_else(|e| e.into_inner())
}

fn ok(v: Value) -> (&'static str, Value) {
    ("200 OK", v)
}
fn err(m: impl Into<String>) -> (&'static str, Value) {
    ("400 Bad Request", json!({ "error": m.into() }))
}

/// Run `job` in the background with the model taken out of the shared state.
fn start(app: &Arc<Mutex<App>>, kind: &str, need_model: bool, job: Job) -> Result<(), String> {
    let mut a = lock(app);
    if let Some(b) = &a.busy {
        return Err(format!("busy: {} — stop it first", b));
    }
    if need_model && a.brain.is_none() {
        return Err("create or load a model first".into());
    }
    let brain = a.brain.take();
    a.busy = Some(kind.to_string());
    a.stop.store(false, Ordering::Relaxed);
    let stop_flag = a.stop.clone();
    drop(a);
    let app2 = app.clone();
    std::thread::spawn(move || {
        let app3 = app2.clone();
        let mut log = move |s: &str| {
            println!("{}", s);
            lock(&app3).push(s);
        };
        let mut stop = move || stop_flag.load(Ordering::Relaxed);
        let mut b = job(brain, &mut stop, &mut log);
        let info = b.as_mut().map(session::status).unwrap_or(Value::Null);
        let mut a = lock(&app2);
        a.brain = b;
        a.info = info;
        a.busy = None;
    });
    Ok(())
}

fn field<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(|x| x.as_str()).unwrap_or("")
}

pub fn route(app: &Arc<Mutex<App>>, req: &Req) -> (&'static str, Value) {
    let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
    let n = body.get("n").and_then(|x| x.as_u64()).unwrap_or(5).clamp(1, 100_000);
    match req.path.as_str() {
        "/api/state" => ok(state(app, req.query.trim_start_matches("since=").parse().unwrap_or(0))),
        "/api/model" => {
            let (name, new) = (field(&body, "name").trim().to_string(), body.get("new").and_then(|x| x.as_bool()).unwrap_or(false));
            if !store::valid_name(&name) {
                return err("model names use letters, digits, - and _ (1–24 characters)");
            }
            if new && store::list_models().contains(&name) {
                return err(format!("a model called '{}' already exists — load it, or pick another name", name));
            }
            let st = if new { session::sized(&lock(app).st, field(&body, "size")) } else { lock(app).st.clone() };
            let job: Job = Box::new(move |old, _stop, log| {
                if let Some(mut o) = old {
                    session::save(&mut o, log);
                }
                match session::make_brain(&name, new, None, &st, log) {
                    Ok(b) => Some(b),
                    Err(e) => {
                        log(&format!("error: {}", e));
                        None
                    }
                }
            });
            to_result(start(app, "loading model", false, job))
        }
        "/api/env" => {
            let path = field(&body, "path").trim().to_string();
            let job: Job = Box::new(move |b, _s, log| {
                let mut b = b?;
                let p = if path.is_empty() { session::default_env(&b.name).to_string_lossy().into_owned() } else { path };
                session::open_env(&mut b, &p, log);
                Some(b)
            });
            to_result(start(app, "opening environment", true, job))
        }
        "/api/job" => {
            let kind = field(&body, "kind").to_string();
            let st = lock(app).st.clone();
            let job: Job = match kind.as_str() {
                "learn" => Box::new(move |b, stop, log| { let mut b = b?; session::learn(&mut b, None, stop, log); Some(b) }),
                "teach" => Box::new(move |b, stop, log| { let mut b = b?; session::teach(&mut b, &st, n as u32, stop, log); Some(b) }),
                "drills" => Box::new(move |b, stop, log| { let mut b = b?; session::drill(&mut b, n as usize, true, stop, log); Some(b) }),
                "practice" => Box::new(move |b, stop, log| { let mut b = b?; session::practice(&mut b, n as usize, stop, log); Some(b) }),
                "build" => Box::new(move |b, stop, log| { let mut b = b?; session::build_train(&mut b, n as usize, stop, log); Some(b) }),
                "quiz" => Box::new(move |b, _s, log| {
                    let mut b = b?;
                    let (t, h) = drills::quiz(&mut b);
                    log(&format!("sum quiz: drilled pairs {:.0}% right, never-seen pairs {:.0}% right", t * 100.0, h * 100.0));
                    Some(b)
                }),
                _ => return err("unknown job"),
            };
            let label = match kind.as_str() { "learn" => "learning", "teach" => "teaching", "drills" => "reasoning drills", "practice" => "self-practice", "build" => "training builders", _ => "quiz" };
            to_result(start(app, label, true, job))
        }
        "/api/reset" => {
            if field(&body, "confirm") != "DELETE" {
                return err("type DELETE to confirm");
            }
            let job: Job = Box::new(|old, _stop, log| {
                drop(old); // closes the model's files first (Windows cannot delete open files)
                if let Err(e) = session::reset_all(log) {
                    log(&format!("error: {}", e));
                }
                None
            });
            to_result(start(app, "resetting", false, job))
        }
        "/api/stop" => {
            let a = lock(app);
            a.stop.store(true, Ordering::Relaxed);
            ok(json!({ "ok": true }))
        }
        "/api/chat" => {
            let text = field(&body, "text").to_string();
            let mut a = lock(app);
            match a.brain.as_mut() {
                Some(b) if !text.trim().is_empty() => {
                    let (reply, wps) = b.chat(&text);
                    ok(json!({ "reply": reply, "wps": wps }))
                }
                Some(_) => err("say something"),
                None => err(if a.busy.is_some() { "busy — wait or press Stop" } else { "create or load a model first" }),
            }
        }
        "/api/search" => {
            let (text, mode) = (field(&body, "text").to_string(), field(&body, "mode").to_string());
            let mut a = lock(app);
            let Some(b) = a.brain.as_mut() else { return err("no model available right now") };
            let res = if mode == "imagine" { b.imagine(&text, 8) } else { b.ask(&text, 8) };
            ok(json!({ "results": res.iter().map(|(s, e)| json!({"score": s, "file": &*e.file, "offset": e.offset, "preview": e.preview})).collect::<Vec<_>>() }))
        }
        "/api/build" => {
            let goal = field(&body, "goal").trim().to_string();
            if goal.is_empty() {
                return err("give a goal, e.g. Build a tower of three at two five.");
            }
            let mut a = lock(app);
            let Some(b) = a.brain.as_mut() else { return err("no model available right now") };
            let (reply, built) = b.build(&goal, 0.05);
            let (x, z) = blocks::start_of(&goal);
            let target = blocks::parse_goal(&goal).and_then(|g| blocks::cubes(&g));
            let score = target.as_ref().map(|t| blocks::score(&built, t));
            a.last_build = Some((goal.clone(), built.clone()));
            ok(json!({ "goal": goal, "reply": reply, "cubes": built, "target": target, "score": score, "start": [x, z] }))
        }
        "/api/export" => {
            let a = lock(app);
            let Some((goal, c)) = a.last_build.clone() else { return err("build something first") };
            drop(a);
            if c.is_empty() {
                return err("the last build has no cubes");
            }
            let slug: String = goal.to_lowercase().split(|ch: char| !ch.is_ascii_alphanumeric()).filter(|w| !w.is_empty() && !matches!(*w, "build" | "a" | "of" | "at"))
                .take(5).collect::<Vec<_>>().join("-");
            let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let stem = format!("{}-{}", if slug.is_empty() { "build".into() } else { slug }, secs);
            match blocks::export_obj(&paths::root().join("exports"), &stem, &goal, &c) {
                Ok(p) => { lock(app).push(&format!("exported {} (+ .mtl) — Blender: File → Import → Wavefront (.obj)", p.display())); ok(json!({ "path": p.to_string_lossy() })) }
                Err(e) => err(e.to_string()),
            }
        }
        "/api/save" => {
            let mut a = lock(app);
            let Some(b) = a.brain.as_mut() else { return err("no model available right now") };
            let r = b.save_all();
            drop(a);
            match r { Ok(()) => { lock(app).push("saved"); ok(json!({"ok": true})) } Err(e) => err(e.to_string()) }
        }
        "/api/settings" => settings(app, &body),
        "/api/folder" => {
            let a = lock(app);
            let p = match field(&body, "which") {
                "env" => a.brain.as_ref().and_then(|b| b.env.as_ref()).map(|e| e.root.clone()).unwrap_or_else(session::ws_dir),
                "models" => store::models_dir(),
                "exports" => { let d = paths::root().join("exports"); let _ = std::fs::create_dir_all(&d); d }
                _ => session::ws_dir(),
            };
            open_folder(&p);
            ok(json!({ "path": p.to_string_lossy() }))
        }
        "/api/quit" => {
            let mut a = lock(app);
            if a.busy.is_some() {
                return err("a job is running — press Stop first");
            }
            if let Some(b) = a.brain.as_mut() {
                let _ = b.save_all();
            }
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(300));
                std::process::exit(0)
            });
            ok(json!({ "ok": true }))
        }
        _ => ("404 Not Found", json!({ "error": "unknown" })),
    }
}

fn to_result(r: Result<(), String>) -> (&'static str, Value) {
    match r { Ok(()) => ok(json!({ "ok": true })), Err(e) => err(e) }
}

fn state(app: &Arc<Mutex<App>>, since: u64) -> Value {
    let mut a = lock(app);
    if a.busy.is_none() {
        if let Some(b) = a.brain.as_mut() {
            let info = session::status(b);
            a.info = info;
        }
    }
    let p = teacher::progress();
    let st = &a.st;
    json!({
        "app": { "name": NAME, "version": VERSION, "label": config::label(), "ws": session::ws_dir().to_string_lossy(), "root": paths::root().to_string_lossy() },
        "busy": a.busy,
        "model": if a.brain.is_some() || a.busy.is_some() { a.info.clone() } else { Value::Null },
        "logs": a.log.iter().filter(|(i, _)| *i > since).map(|(i, s)| json!([i, s])).collect::<Vec<_>>(),
        "models": store::list_models(),
        "shapes": blocks::SHAPES.iter().map(|(n, s)| json!({"name": n, "sizes": s})).collect::<Vec<_>>(),
        "sizes": session::SIZES.iter().map(|(k, l, _, _)| json!({"key": k, "label": l})).collect::<Vec<_>>(),
        "envs": store::list_envs().into_iter().map(|(n, p)| json!({"name": n, "path": p})).collect::<Vec<_>>(),
        "teacher": { "round": p.round, "level": p.level + 1, "score": p.score, "weaknesses": p.weaknesses },
        "settings": { "ollama_url": st.ollama_url, "ollama_model": st.ollama_model, "lessons": st.lessons, "target": st.target,
                      "memory_fraction": st.memory_fraction, "threads": config::load(&paths::states_dir().join("settings.cfg")).get("threads").cloned().unwrap_or_else(|| "0".into()), "memory_rows_log2": st.memory_rows_log2,
                      "memory_layers": st.memory_layers, "vocab": st.vocab, "power": st.power, "columns": st.columns },
    })
}

fn settings(app: &Arc<Mutex<App>>, body: &Value) -> (&'static str, Value) {
    const KEYS: [&str; 10] = ["power", "columns", "ollama_url", "ollama_model", "lessons", "target", "memory_fraction", "threads", "memory_rows_log2", "memory_layers"];
    let f = paths::states_dir().join("settings.cfg");
    let mut c = config::load(&f);
    for k in KEYS {
        if let Some(v) = body.get(k) {
            let s = match v { Value::String(s) => s.trim().to_string(), other => other.to_string() };
            if s.is_empty() || s.contains('\n') || s.len() > 200 {
                return err(format!("bad value for {}", k));
            }
            c.insert(k.to_string(), s);
        }
    }
    if let Err(e) = config::save(&f, &c) {
        return err(e.to_string());
    }
    let st = store::settings();
    let mut a = lock(app);
    if let Some(b) = a.brain.as_mut() {
        b.core.power = crate::cortex::Power::named(&st.power);
    }
    a.st = st;
    a.push("settings saved (memory and model-size settings apply to the next model you load or create)");
    ok(json!({ "ok": true }))
}
