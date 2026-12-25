//! Teacher loop: an Ollama model writes lessons → Moomenta learns them → the teacher
//! examines Moomenta and grades it → the next lessons target its weaknesses. Repeat.
//! Everything is kept in states/curriculum/ (lessons, exams, progress.cfg).
use crate::shared::Ctx;
use crate::linalg::Rng;
use crate::ollama::Ollama;
use appinfo::{config, paths};
use std::fs;
use std::path::PathBuf;

const LEVELS: [&str; 8] = [
    "greetings, yes/no, thank you, names; 3 to 6 word sentences",
    "simple present tense about everyday things; very common words",
    "short questions and answers about family, food, colors, numbers, weather, time",
    "small talk: feelings, likes and dislikes, daily routine, plans",
    "asking for and giving simple help, directions, advice; polite requests",
    "simple facts about the world and short why/how explanations",
    "past and future tense: telling what happened, what will happen",
    "longer friendly conversations that stay on topic over several turns",
];

const TOPICS: [&str; 32] = [
    "food", "animals", "school", "weather", "time and days", "family", "colors", "numbers", "the body", "home",
    "travel", "work", "feelings", "sports", "music", "nature", "shopping", "health", "friends", "games", "cooking",
    "the city", "books", "holidays", "clothes", "the sea", "computers", "helping someone", "morning routine",
    "the night sky", "pets", "the kitchen",
];

pub struct Progress {
    pub round: u32,
    pub level: usize,
    pub score: f32,
    pub weaknesses: String,
}

pub fn dir() -> PathBuf {
    paths::states_dir().join("curriculum")
}

pub fn progress() -> Progress {
    let c = config::load(&dir().join("progress.cfg"));
    let g = |k: &str| c.get(k).cloned().unwrap_or_default();
    Progress {
        round: g("round").parse().unwrap_or(0),
        level: g("level").parse().unwrap_or(0).min(LEVELS.len() - 1),
        score: g("score").parse().unwrap_or(0.0),
        weaknesses: g("weaknesses"),
    }
}

fn save_progress(p: &Progress) {
    let mut c = config::Config::new();
    c.insert("round".into(), p.round.to_string());
    c.insert("level".into(), p.level.to_string());
    c.insert("score".into(), format!("{:.2}", p.score));
    c.insert("weaknesses".into(), p.weaknesses.replace('\n', " "));
    let _ = config::save(&dir().join("progress.cfg"), &c);
}

/// Keep only "User: …" / "Bot: …" lines from the teacher's answer.
fn clean_dialogue(raw: &str) -> String {
    let mut out = String::new();
    for l in raw.lines() {
        let l = l.trim().trim_start_matches(|c: char| c == '-' || c == '*' || c == '>' || c.is_ascii_digit() || c == '.' || c == ' ');
        let l = l.replace("**", "");
        let low = l.to_ascii_lowercase();
        for (tag, name) in [("user:", "User: "), ("bot:", "Bot: ")] {
            if low.starts_with(tag) {
                let rest = l[tag.len()..].trim();
                if !rest.is_empty() {
                    out.push_str(name);
                    out.push_str(rest);
                    out.push('\n');
                }
            }
        }
    }
    out
}

fn clean_list(raw: &str, n: usize) -> Vec<String> {
    raw.lines()
        .map(|l| l.trim().trim_start_matches(|c: char| c == '-' || c == '*' || c.is_ascii_digit() || c == '.' || c == ')' || c == ' ').trim_matches('"').trim().to_string())
        .filter(|l| l.len() >= 2 && l.len() <= 200)
        .take(n)
        .collect()
}

fn lesson_prompt(level: usize, topic: &str, weak: &str, convs: usize) -> String {
    let weak = if weak.is_empty() { String::new() } else { format!("The student's teacher noted: \"{}\" Practise that.\n", weak) };
    format!(
        "You write training data for a tiny language model that is learning English from zero.\n\
         Level {}/{}: {}. Topic: {}.\n{}\
         Write {} different short conversations between a User and a helpful Bot, 2 to 4 turns each.\n\
         Use ONLY this format, one line per turn, nothing else (no titles, no markdown, no numbering):\n\
         User: ...\nBot: ...\n\
         Rules: every line under 15 words; simple, common, correct English; the Bot's reply always answers \
         the User's line directly; vary the wording.",
        level + 1, LEVELS.len(), LEVELS[level], topic, weak, convs
    )
}

/// Teaching rounds `from+1..=total` (or until `stop()` / the target score is reached).
/// The model is taken only while it learns, answers or is rewarded, never while the teacher thinks.
pub fn teach(cx: &mut Ctx, ol: &Ollama, from: usize, total: usize, lessons: usize, target: f32) {
    let mut ck = crate::jobs::Checkpoint::new(from);
    rounds(cx, ol, from, total, lessons, target, &mut ck);
    ck.finish(cx);
}

fn rounds(cx: &mut Ctx, ol: &Ollama, from: usize, total: usize, lessons: usize, target: f32, ck: &mut crate::jobs::Checkpoint) {
    let sh = cx.sh;
    if let Err(e) = ol.check() {
        cx.log(&format!("Ollama: {}", e));
        return;
    }
    let mut p = progress();
    let mut rng = Rng::from_time();
    cx.log(&format!("teacher {} · starting at round {}, level {} ({}), last score {:.1}", ol.model, p.round + 1, p.level + 1, LEVELS[p.level], p.score));
    for r in from + 1..=total {
        if cx.stop() {
            break;
        }
        p.round += 1;
        let rd = dir().join(format!("round-{:04}", p.round));
        let _ = fs::create_dir_all(&rd);
        // 1) lessons
        let mut new_text = Vec::new();
        for k in 0..lessons {
            if cx.stop() {
                break;
            }
            let topic = TOPICS[rng.below(TOPICS.len())];
            cx.log(&format!("round {} · asking the teacher for lesson {}/{} ({})…", p.round, k + 1, lessons, topic));
            match ol.generate(&lesson_prompt(p.level, topic, &p.weaknesses, 20), 0.9, false) {
                Ok(raw) => {
                    let t = clean_dialogue(&raw);
                    if t.lines().count() >= 4 {
                        let _ = fs::write(rd.join(format!("lesson-{}.txt", k + 1)), &t);
                        new_text.push(t);
                    } else {
                        cx.log("  (unusable lesson, skipped)");
                    }
                }
                Err(e) => {
                    cx.log(&format!("  teacher error: {}", e));
                    return;
                }
            }
        }
        if new_text.is_empty() {
            continue;
        }
        // 2) learn: new lessons several times, plus a replay of older ones (so it doesn't forget)
        let replay = old_lessons(&rd, lessons * 2, &mut rng);
        let t0 = std::time::Instant::now();
        let mut loss = 0.0;
        for t in &new_text {
            sh.step(|b| b.learn_dialogue(t));
            loss = crate::jobs::train_base(cx, t, 3);
        }
        for t in &replay {
            crate::jobs::train_base(cx, t, 1);
        }
        // keep the reasoning skill alive (replay of built-in drills; see EXPERIMENTS.md)
        let drill = crate::drills::text(true, 100, &mut rng);
        crate::jobs::train_base(cx, &drill, 1);
        cx.log(&format!("  learned {} new + {} old lessons in {:.1}s · loss {:.2} (perplexity {:.0}) · vocabulary {} words",
                     new_text.len(), replay.len(), t0.elapsed().as_secs_f64(), loss, loss.exp(), sh.step(|b| b.core.vocab_len()).unwrap_or(0)));
        // 3) exam
        let qs = match ol.generate(&format!("Write 6 different short things a person might say to a friendly chatbot. Level: {}. One per line, no numbering, no quotes, nothing else.", LEVELS[p.level]), 1.0, false) {
            Ok(r) => clean_list(&r, 6),
            Err(e) => { cx.log(&format!("  teacher error: {}", e)); return; }
        };
        let mut pairs = String::new();
        let mut exam = String::new();
        for (i, q) in qs.iter().enumerate() {
            let a = sh.step(|b| b.ask_once(q)).unwrap_or_default();
            pairs.push_str(&format!("{}. User: {} | Bot: {}\n", i + 1, q, a));
            exam.push_str(&format!("User: {}\nBot: {}\n", q, a));
        }
        let grade = ol.generate(&format!(
            "You grade a tiny language model that is learning basic English. Score each Bot reply 0-10 \
             (10 = fluent, correct and relevant; 5 = understandable but flawed; 0 = gibberish).\n{}\n\
             Return JSON only: {{\"scores\": [one number per reply], \"weaknesses\": \"one or two sentences: what to practise next\"}}", pairs), 0.2, true);
        let (scores, weak) = parse_grade(grade.as_deref().unwrap_or(""));
        p.score = if scores.is_empty() { 0.0 } else { scores.iter().sum::<f32>() / scores.len() as f32 };
        p.weaknesses = weak;
        let _ = fs::write(rd.join("exam.txt"), format!("{}\nscores: {:?}\naverage: {:.2}\nweaknesses: {}\n", exam, scores, p.score, p.weaknesses));
        cx.log(&format!("  exam:\n{}  score {:.1}/10 · teacher says: {}", indent(&exam), p.score, p.weaknesses));
        // 4) reward learning: the teacher grades several of Moomenta's own tries per question
        if !qs.is_empty() && !cx.stop() {
            let tries: Vec<Vec<crate::cortex::Reply>> = qs.iter().map(|q| sh.step(|b| b.candidates(q, 4)).unwrap_or_default()).collect();
            let mut list = String::new();
            let mut n = 0;
            for (q, ts) in qs.iter().zip(&tries) {
                for t in ts {
                    n += 1;
                    list.push_str(&format!("{}. User: {} | Bot: {}\n", n, q, sh.step(|b| b.core.decode(t)).unwrap_or_default()));
                }
            }
            if let Ok(g) = ol.generate(&format!(
                "Score each Bot reply 0-10 for a tiny model learning basic English (10 = fluent, correct, relevant).\n{}\n\
                 Return JSON only: {{\"scores\": [one number per reply, {} numbers], \"weaknesses\": \"\"}}", list, n), 0.2, true) {
                let (sc, _) = parse_grade(&g);
                if sc.len() == n {
                    let mut tot = 0.0;
                    for (i, (q, ts)) in qs.iter().zip(tries).enumerate() {
                        let r: Vec<f32> = sc[i * 4..i * 4 + 4].iter().map(|x| x / 10.0).collect();
                        tot += sh.step(|b| b.reward_update(q, ts, &r)).unwrap_or(0.0);
                    }
                    cx.log(&format!("  reward learning on {} graded tries · mean reward {:.2}", n, tot / qs.len() as f32));
                }
            }
        }
        if p.score >= 6.0 && p.level + 1 < LEVELS.len() {
            p.level += 1;
            cx.log(&format!("  ▲ level up → {} ({})", p.level + 1, LEVELS[p.level]));
        }
        save_progress(&p);
        ck.round(cx, r);
        cx.prog(r as f64, total as f64);
        if p.level + 1 == LEVELS.len() && p.score >= target {
            cx.log(&format!("target reached: score {:.1} at the top level", p.score));
            break;
        }
    }
}

fn indent(s: &str) -> String {
    s.lines().map(|l| format!("    {}\n", l)).collect()
}

fn parse_grade(raw: &str) -> (Vec<f32>, String) {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).unwrap_or_default();
    let scores = v["scores"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64().or_else(|| x.as_str()?.parse().ok())).map(|x| (x as f32).clamp(0.0, 10.0)).collect()).unwrap_or_default();
    (scores, v["weaknesses"].as_str().unwrap_or("").chars().take(400).collect())
}

/// Random older lessons for replay (not from the current round).
fn old_lessons(current: &PathBuf, n: usize, rng: &mut Rng) -> Vec<String> {
    let mut files = Vec::new();
    for r in fs::read_dir(dir()).into_iter().flatten().flatten() {
        if r.path() == *current || !r.path().is_dir() {
            continue;
        }
        for f in fs::read_dir(r.path()).into_iter().flatten().flatten() {
            if f.file_name().to_string_lossy().starts_with("lesson-") {
                files.push(f.path());
            }
        }
    }
    (0..n.min(files.len())).filter_map(|_| fs::read_to_string(&files[rng.below(files.len())]).ok()).collect()
}
