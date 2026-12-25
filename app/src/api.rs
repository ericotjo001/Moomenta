//! JSON API behind the web UI. One model is loaded at a time, shared (shared.rs): long work
//! (learning, teaching, drills, loading a model) runs as one background job at a time that
//! takes the model only for short steps, so chat, search and builds keep working meanwhile.
//! Jobs measured in rounds report progress and leave a resume record (store::Unfinished).
//! The UI polls /api/state for the log and progress, and can ask a job to stop.
use crate::session::{self};
use crate::shared::{Ctx, Shared};
use crate::store::Unfinished;
use crate::web::{open_folder, Req};
use crate::{blocks, jobs, store, teacher};
use appinfo::{config, paths, NAME, VERSION};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

struct Prog {
    done: f64,
    total: f64,
    /// rounds already done when this run started (a resume), for the time left
    base: f64,
    started: Instant,
}

pub struct App {
    sh: Arc<Shared>,
    st: store::Settings,
    busy: Option<String>,
    log: Vec<(u64, String)>,
    next: u64,
    stop: Arc<AtomicBool>,
    quitting: bool,
    info: Value,
    info_at: Option<Instant>,
    prog: Option<Prog>,
    last_build: Option<(String, Vec<blocks::Cube>)>,
}

type Job = Box<dyn FnOnce(&mut Ctx) + Send>;

impl App {
    pub fn new(st: store::Settings) -> App {
        App { sh: Arc::new(Shared::new(None)), st, busy: None, log: vec![], next: 1, stop: Arc::new(AtomicBool::new(false)),
              quitting: false, info: Value::Null, info_at: None, prog: None, last_build: None }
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

fn model_name(sh: &Shared) -> Option<String> {
    sh.now(|b| b.name.clone())
}

/// Run `job` in the background (one at a time). `rec` = the resume record to keep while it runs
/// (kind, rounds done, rounds asked); it is removed when the job finishes all its rounds.
fn start(app: &Arc<Mutex<App>>, kind: &str, need_model: bool, rec: Option<Unfinished>, job: Job) -> Result<(), String> {
    let mut a = lock(app);
    if let Some(b) = &a.busy {
        return Err(format!("busy: {} — stop it first", b));
    }
    let sh = a.sh.clone();
    let name = if need_model { Some(model_name(&sh).ok_or("create or load a model first")?) } else { None };
    a.busy = Some(kind.to_string());
    a.prog = rec.as_ref().map(|r| Prog { done: r.done as f64, total: r.total as f64, base: r.done as f64, started: Instant::now() });
    a.stop.store(false, Ordering::Relaxed);
    let stop_flag = a.stop.clone();
    drop(a);
    if let (Some(n), Some(r)) = (&name, &rec) {
        store::set_unfinished(n, Some(r));
    }
    let app2 = app.clone();
    std::thread::spawn(move || {
        let app3 = app2.clone();
        let app4 = app2.clone();
        let mut log = move |s: &str| {
            println!("{}", s);
            lock(&app3).push(s);
        };
        let mut prog = move |done: f64, total: f64| {
            let mut a = lock(&app4);
            let p = a.prog.get_or_insert(Prog { done, total, base: 0.0, started: Instant::now() });
            p.done = done;
            p.total = total;
        };
        // a save holds `done` rounds: that is where a resume starts
        let (name2, mut rec2) = (name.clone(), rec.clone());
        let mut mark = move |done: u64| {
            if let (Some(n), Some(r)) = (&name2, rec2.as_mut()) {
                if done > r.done {
                    r.done = done;
                    store::set_unfinished(n, Some(r));
                }
            }
        };
        let mut stop = move || stop_flag.load(Ordering::Relaxed);
        job(&mut Ctx { sh: &sh, stop: &mut stop, log: &mut log, prog: &mut prog, mark: &mut mark });
        let info = sh.now(session::status).unwrap_or(Value::Null);
        let mut a = lock(&app2);
        // finished every round, or folder learning stopped by the user → nothing to resume
        let stopped = a.stop.load(Ordering::Relaxed);
        if let (Some(n), Some(r)) = (&name, &rec) {
            if !a.quitting && (!stopped || r.kind == "learn") {
                store::set_unfinished(n, None);
            }
        }
        a.info = info;
        a.info_at = Some(Instant::now());
        a.busy = None;
        a.prog = None;
    });
    Ok(())
}

fn field<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(|x| x.as_str()).unwrap_or("")
}

/// Load (or create) a model in the background; the old one is saved first.
pub fn load_model(app: &Arc<Mutex<App>>, name: String, new: bool, st: store::Settings) -> Result<(), String> {
    let job: Job = Box::new(move |cx| {
        if let Some(mut o) = cx.sh.replace(None) {
            session::save(&mut o, cx.log);
        }
        match session::make_brain(&name, new, None, &st, cx.log) {
            Ok(b) => {
                store::set_last_model(Some(&name));
                if let Some(u) = store::unfinished(&name) {
                    cx.log(&format!("'{}' has an unfinished job: {} ({} of {} rounds) — press Resume to continue", name, u.kind, u.done, u.total));
                }
                cx.sh.replace(Some(b));
            }
            Err(e) => cx.log(&format!("error: {}", e)),
        }
    });
    start(app, "loading model", false, None, job)
}

/// At start-up: open the model that was open last time (in the background).
pub fn autoload(app: &Arc<Mutex<App>>) {
    if let Some(name) = store::last_model() {
        let st = lock(app).st.clone();
        let _ = load_model(app, name, false, st);
    }
}

/// The label shown while a job runs.
fn label(kind: &str) -> &'static str {
    match kind { "learn" => "learning", "teach" => "teaching", "drills" => "reasoning drills", "practice" => "self-practice", "build" => "training builders", "seed" => "fast start", _ => "quiz" }
}

/// Start job `kind`: `total` rounds, `from` of them already done (a resume).
fn job(app: &Arc<Mutex<App>>, kind: &str, from: usize, total: usize) -> (&'static str, Value) {
    let st = lock(app).st.clone();
    let j: Job = match kind {
        "learn" => Box::new(|cx| jobs::learn(cx, None)),
        "teach" => Box::new(move |cx| session::teach(cx, &st, from, total)),
        "drills" => Box::new(move |cx| jobs::drill(cx, from, total, true)),
        "practice" => Box::new(move |cx| jobs::practice(cx, from, total)),
        "build" => Box::new(move |cx| jobs::build_train(cx, from, total)),
        "seed" => Box::new(move |cx| jobs::seed(cx, from, total)),
        "quiz" => Box::new(|cx| {
            let (t, h) = jobs::sum_quiz(cx);
            cx.log(&format!("sum quiz: drilled pairs {:.0}% right, never-seen pairs {:.0}% right", t * 100.0, h * 100.0));
        }),
        _ => return err("unknown job"),
    };
    let rec = (kind != "quiz").then(|| Unfinished { kind: kind.into(), done: from as u64, total: if kind == "learn" { 0 } else { total as u64 } });
    to_result(start(app, label(kind), true, rec, j))
}

pub fn route(app: &Arc<Mutex<App>>, req: &Req) -> (&'static str, Value) {
    let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
    let n = body.get("n").and_then(|x| x.as_u64()).unwrap_or(5).clamp(1, 100_000);
    let sh = lock(app).sh.clone();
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
            to_result(load_model(app, name, new, st))
        }
        "/api/env" => {
            let path = field(&body, "path").trim().to_string();
            let j: Job = Box::new(move |cx| {
                let (sh, log) = (cx.sh, &mut *cx.log);
                sh.step(|b| {
                    let p = if path.is_empty() { session::default_env(&b.name).to_string_lossy().into_owned() } else { path };
                    session::open_env(b, &p, log);
                });
            });
            to_result(start(app, "opening environment", true, None, j))
        }
        "/api/job" => job(app, field(&body, "kind"), 0, n as usize),
        "/api/resume" => {
            let Some(name) = model_name(&sh) else { return err("create or load a model first") };
            let Some(u) = store::unfinished(&name) else { return err("nothing to resume") };
            job(app, &u.kind, (u.done as usize).min(u.total as usize), u.total as usize)
        }
        "/api/newchat" => {
            sh.now(|b| b.convo.clear());
            ok(json!({ "ok": true }))
        }
        "/api/forget_resume" => {
            if let Some(name) = model_name(&sh) {
                store::set_unfinished(&name, None);
            }
            ok(json!({ "ok": true }))
        }
        "/api/reset" => {
            if field(&body, "confirm") != "DELETE" {
                return err("type DELETE to confirm");
            }
            let j: Job = Box::new(|cx| {
                drop(cx.sh.replace(None)); // closes the model's files first (Windows cannot delete open files)
                store::set_last_model(None);
                if let Err(e) = session::reset_all(cx.log) {
                    cx.log(&format!("error: {}", e));
                }
            });
            to_result(start(app, "resetting", false, None, j))
        }
        "/api/stop" => {
            let a = lock(app);
            a.stop.store(true, Ordering::Relaxed);
            ok(json!({ "ok": true }))
        }
        "/api/chat" => {
            let text = field(&body, "text").to_string();
            if text.trim().is_empty() {
                return err("say something");
            }
            match sh.now(|b| b.chat(&text)) {
                Some((reply, wps)) => ok(json!({ "reply": reply, "wps": wps })),
                None => err(if lock(app).busy.is_some() { "the model is loading — one moment" } else { "choose a model first" }),
            }
        }
        "/api/search" => {
            let (text, mode) = (field(&body, "text").to_string(), field(&body, "mode").to_string());
            let res = sh.now(|b| {
                let res = if mode == "imagine" { b.imagine(&text, 8) } else { b.ask(&text, 8) };
                res.iter().map(|(s, e)| json!({"score": s, "file": &*e.file, "offset": e.offset, "preview": e.preview})).collect::<Vec<_>>()
            });
            match res { Some(r) => ok(json!({ "results": r })), None => err("choose a model first") }
        }
        "/api/build" => {
            let goal = field(&body, "goal").trim().to_string();
            if goal.is_empty() {
                return err("give a goal, e.g. Build a tower of three at two five.");
            }
            let Some((reply, built)) = sh.now(|b| b.build(&goal, 0.05)) else { return err("choose a model first") };
            let (x, z) = blocks::start_of(&goal);
            let target = blocks::parse_goal(&goal).and_then(|g| blocks::cubes(&g));
            let score = target.as_ref().map(|t| blocks::score(&built, t));
            lock(app).last_build = Some((goal.clone(), built.clone()));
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
            match sh.now(|b| b.save_all()) {
                Some(Ok(())) => { lock(app).push("saved"); ok(json!({"ok": true})) }
                Some(Err(e)) => err(e.to_string()),
                None => err("choose a model first"),
            }
        }
        "/api/settings" => settings(app, &body),
        "/api/folder" => {
            let p = match field(&body, "which") {
                "env" => sh.now(|b| b.env.as_ref().map(|e| e.root.clone())).flatten().unwrap_or_else(session::ws_dir),
                "models" => store::models_dir(),
                "exports" => { let d = paths::root().join("exports"); let _ = std::fs::create_dir_all(&d); d }
                _ => session::ws_dir(),
            };
            open_folder(&p);
            ok(json!({ "path": p.to_string_lossy() }))
        }
        "/api/quit" => {
            // a running job stops after its current step and saves; its resume record is kept
            let mut a = lock(app);
            a.quitting = true;
            a.stop.store(true, Ordering::Relaxed);
            drop(a);
            let app2 = app.clone();
            std::thread::spawn(move || {
                let t = Instant::now();
                while lock(&app2).busy.is_some() && t.elapsed() < Duration::from_secs(120) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                if let Some(Err(e)) = sh.now(|b| b.save_all()) {
                    eprintln!("save failed: {}", e);
                }
                std::thread::sleep(Duration::from_millis(300));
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
    // model info: fresh when the model is free; during a job at most every 3 s (waits one step)
    let (sh, stale) = {
        let a = lock(app);
        (a.sh.clone(), a.busy.is_none() || a.info_at.is_none_or(|t| t.elapsed() > Duration::from_secs(3)))
    };
    let fresh = match sh.try_now(session::status) {
        Ok(v) => Some(v),
        Err(()) if stale => Some(sh.now(session::status)),
        Err(()) => None,
    };
    let mut a = lock(app);
    if let Some(v) = fresh {
        a.info = v.unwrap_or(Value::Null);
        a.info_at = Some(Instant::now());
    }
    let name = a.info.get("name").and_then(|n| n.as_str()).map(String::from);
    let resume = name.as_deref().and_then(store::unfinished).filter(|_| a.busy.is_none()).map(|u| json!({"kind": u.kind, "label": label(&u.kind), "done": u.done, "total": u.total}));
    let progress = a.prog.as_ref().map(|p| {
        let el = p.started.elapsed().as_secs_f64();
        let f = if p.total > 0.0 { (p.done / p.total).clamp(0.0, 1.0) } else { 0.0 };
        let ran = p.done - p.base;
        json!({ "done": p.done, "total": p.total, "fraction": f, "elapsed": el,
                "eta": if p.total > 0.0 && ran > 0.01 * p.total { Some(el * (p.total - p.done) / ran) } else { None } })
    });
    let p = teacher::progress();
    let st = &a.st;
    json!({
        "app": { "name": NAME, "version": VERSION, "label": config::label(), "ws": session::ws_dir().to_string_lossy(), "root": paths::root().to_string_lossy() },
        "busy": a.busy,
        "progress": progress,
        "resume": resume,
        "model": a.info.clone(),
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
    let power = crate::cortex::Power::named(&st.power);
    let sh = lock(app).sh.clone();
    sh.now(|b| b.core.power = power);
    let mut a = lock(app);
    a.st = st;
    a.push("settings saved (memory and model-size settings apply to the next model you load or create)");
    ok(json!({ "ok": true }))
}
