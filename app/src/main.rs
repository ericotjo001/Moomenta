//! Moomenta — a CPU-only, self-supervised agent that learns from any folder.
//! No flags: starts a local web UI (127.0.0.1 only) and opens it in the browser.
//! With flags (see `--help`): runs headless, saves and exits.
mod agent;
mod blocks;
mod api;
mod copyhead;
mod cortex;
mod drills;
mod env;
mod features;
mod linalg;
mod memory;
mod model;
mod ollama;
mod pkm;
mod rl;
mod router;
mod rowstore;
mod sam;
mod sam_eval;
mod sam_io;
mod sam_out;
mod session;
mod store;
mod teacher;
mod train;
mod vocab;
mod web;

use appinfo::{config, NAME, VERSION};

const HELP: &str = "moomenta                      start the web interface (opens your browser)
moomenta [--model NAME] [--new] [--env FOLDER] [--learn STEPS] [--ask TEXT] [--imagine PATH]
        [--teach ROUNDS] [--chat TEXT] [--drills N [--drill-mode direct]] [--sum-quiz]
        [--practice N] [--build-train N] [--build GOAL] [--train-file F --epochs N] [--eval-file F]
  With any of these flags it runs without the web interface, saves and exits.
  A new model's environment is ws/<NAME>-env inside the Moomenta folder.";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{}", HELP);
        return;
    }
    let flag = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let st = store::settings();
    println!("{} {}  [{}]  — CPU-only learning agent", NAME, VERSION, config::label());
    let headless = ["--learn", "--ask", "--imagine", "--teach", "--chat", "--train-file", "--eval-file", "--practice", "--drills", "--build-train", "--build"]
        .iter().any(|k| flag(k).is_some())
        || args.iter().any(|a| a == "--sum-quiz");
    if !headless {
        web::serve(api::App::new(st));
        return;
    }
    let mut log = |s: &str| println!("{}", s);
    let mut never = || false;
    let name = flag("--model").unwrap_or_else(|| "brain".into());
    let mut b = match session::make_brain(&name, args.iter().any(|a| a == "--new"), flag("--env"), &st, &mut log) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1)
        }
    };
    let b = &mut b;
    let show = |r: Vec<(f32, &agent::Entry)>| {
        if r.is_empty() {
            println!("  (nothing remembered yet — let it learn first)");
        }
        for (s, e) in r {
            println!("  {:.2}  {} @{}\n        {}", s, e.file, e.offset, e.preview);
        }
    };
    if let Some(n) = flag("--learn").and_then(|s| s.parse().ok()) {
        session::learn(b, Some(n), &mut never, &mut log);
    }
    if let Some(q) = flag("--ask") {
        println!("ask: {}", q);
        show(b.ask(&q, 5));
    }
    if let Some(p) = flag("--imagine") {
        println!("imagine: {}", p);
        show(b.imagine(&p, 5));
    }
    if let Some(n) = flag("--teach").and_then(|s| s.parse().ok()) {
        session::teach(b, &st, n, &mut never, &mut log);
    }
    if let Some(f) = flag("--train-file") {
        let epochs = flag("--epochs").and_then(|e| e.parse().ok()).unwrap_or(1);
        match std::fs::read_to_string(&f) {
            Ok(t) => {
                b.learn_dialogue(&t);
                let l = b.lm_train(&t, epochs);
                println!("trained on {} ({} epochs): loss {:.3}", f, epochs, l);
                session::save(b, &mut log);
            }
            Err(e) => println!("{}: {}", f, e),
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--eval-file" {
            if let Some(t) = args.get(i + 1).and_then(|f| std::fs::read_to_string(f).ok()) {
                b.model.flush();
                let embed = rl::embedder(&b.model);
                println!("eval {}: loss {:.3} (answers {:.3})", args[i + 1], b.core.eval_text(&t, &embed), b.core.eval_answers(&t, &embed));
            }
        }
    }
    if let Some(n) = flag("--drills").and_then(|s| s.parse::<usize>().ok()) {
        session::drill(b, n, flag("--drill-mode").as_deref() != Some("direct"), &mut never, &mut log);
    }
    if args.iter().any(|a| a == "--sum-quiz") {
        let (t, h) = drills::quiz(b);
        println!("sum quiz: trained pairs {:.0}% right, never-seen pairs {:.0}% right", t * 100.0, h * 100.0);
    }
    if let Some(n) = flag("--practice").and_then(|s| s.parse::<usize>().ok()) {
        session::practice(b, n, &mut never, &mut log);
    }
    if let Some(n) = flag("--build-train").and_then(|s| s.parse::<usize>().ok()) {
        session::build_train(b, n, &mut never, &mut log);
    }
    if let Some(g) = flag("--build") {
        let (t, c) = b.build(&g, 0.05);
        let target = blocks::parse_goal(&g).and_then(|x| blocks::cubes(&x));
        println!("goal: {}
Moomenta: {}
{} cubes{}", g, t, c.len(), target.map(|t| format!(", overlap with target {:.0}%", blocks::score(&c, &t) * 100.0)).unwrap_or_default());
    }
    if let Some(m) = flag("--chat") {
        let (r, wps) = b.chat(&m);
        println!("you: {}\nMoomenta: {}   [{:.0} words/s]", m, r, wps);
    }
}
