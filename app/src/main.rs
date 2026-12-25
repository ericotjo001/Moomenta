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
mod recall;
mod router;
mod rowstore;
mod sam;
mod sam_eval;
mod sam_io;
mod sam_out;
mod seed;
mod session;
mod shared;
mod jobs;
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
    let headless = ["--learn", "--ask", "--imagine", "--teach", "--chat", "--train-file", "--eval-file", "--practice", "--drills", "--build-train", "--build", "--seed", "--seed-dump"]
        .iter().any(|k| flag(k).is_some())
        || args.iter().any(|a| a == "--sum-quiz" || a == "--recall-quiz");
    if !headless {
        web::serve(api::App::new(st));
        return;
    }
    let mut log = |s: &str| println!("{}", s);
    let name = flag("--model").unwrap_or_else(|| "brain".into());
    let mut b = match session::make_brain(&name, args.iter().any(|a| a == "--new"), flag("--env"), &st, &mut log) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1)
        }
    };
    let show = |r: Vec<(f32, &agent::Entry)>| {
        if r.is_empty() {
            println!("  (nothing remembered yet — let it learn first)");
        }
        for (s, e) in r {
            println!("  {:.2}  {} @{}\n        {}", s, e.file, e.offset, e.preview);
        }
    };
    let sh = shared::Shared::new(None);
    let run = |b: agent::Brain, f: &mut dyn FnMut(&mut shared::Ctx)| -> agent::Brain {
        sh.replace(Some(b));
        let (mut never, mut log, mut prog, mut mark) = (|| false, |s: &str| println!("{}", s), |_: f64, _: f64| {}, |_: u64| {});
        f(&mut shared::Ctx { sh: &sh, stop: &mut never, log: &mut log, prog: &mut prog, mark: &mut mark });
        sh.replace(None).expect("model")
    };
    if let Some(n) = flag("--learn").and_then(|s| s.parse().ok()) {
        b = run(b, &mut |cx| jobs::learn(cx, Some(n)));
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
        b = run(b, &mut |cx| session::teach(cx, &st, 0, n));
    }
    if let Some(f) = flag("--train-file") {
        let epochs = flag("--epochs").and_then(|e| e.parse().ok()).unwrap_or(1);
        match std::fs::read_to_string(&f) {
            Ok(t) => {
                b.learn_dialogue(&t);
                let l = if args.iter().any(|a| a == "--base") { b.lm_train_base(&t, epochs) } else { b.lm_train(&t, epochs) };
                println!("trained on {} ({} epochs): loss {:.3}", f, epochs, l);
                session::save(&mut b, &mut log);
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
        let steps = flag("--drill-mode").as_deref() != Some("direct");
        b = run(b, &mut |cx| jobs::drill(cx, 0, n, steps));
    }
    if args.iter().any(|a| a == "--sum-quiz") {
        let mut r = (0.0, 0.0);
        b = run(b, &mut |cx| r = jobs::sum_quiz(cx));
        println!("sum quiz: trained pairs {:.0}% right, never-seen pairs {:.0}% right", r.0 * 100.0, r.1 * 100.0);
    }
    if let Some(n) = flag("--seed").and_then(|s| s.parse::<usize>().ok()) {
        b = run(b, &mut |cx| jobs::seed(cx, 0, n));
    }
    if args.iter().any(|a| a == "--recall-quiz") {
        let mut r = vec![];
        b = run(b, &mut |cx| r = jobs::recall_quiz(cx));
        println!("recall quiz: {}", r.iter().map(|(g, a)| format!("gap {}: {:.0}%", g, a * 100.0)).collect::<Vec<_>>().join(" · "));
    }
    if let Some(f) = flag("--seed-dump") {
        let _ = std::fs::write(&f, seed::text(2000, &mut linalg::Rng::from_time()));
    }
    if let Some(n) = flag("--practice").and_then(|s| s.parse::<usize>().ok()) {
        b = run(b, &mut |cx| jobs::practice(cx, 0, n));
    }
    if let Some(n) = flag("--build-train").and_then(|s| s.parse::<usize>().ok()) {
        b = run(b, &mut |cx| jobs::build_train(cx, 0, n));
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
