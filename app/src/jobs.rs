//! Long jobs (learning, drills, practice, building). Each works in short steps on the shared
//! model (see shared.rs), so chat and the other tools keep working while it runs. Jobs measured
//! in rounds save after every round and report progress, so an interrupted job can be resumed:
//! `from` is the number of rounds already done, `total` the number asked for.
use crate::linalg::Rng;
use crate::shared::{pieces, Ctx};
use crate::{blocks, drills, session};
use std::time::{Duration, Instant};

/// Train the talking core on `text` in short pieces. Returns the mean loss.
pub fn train(cx: &mut Ctx, text: &str, epochs: usize) -> f32 {
    train_on(cx, text, epochs, false)
}

/// General conversation (teacher lessons) goes into the base column, which every new column
/// starts from; specific skills (sums, builds) are routed to their own columns. See EXPERIMENTS.md.
pub fn train_base(cx: &mut Ctx, text: &str, epochs: usize) -> f32 {
    train_on(cx, text, epochs, true)
}

/// `base`: into the base column (fast start) instead of the routed one.
fn train_on(cx: &mut Ctx, text: &str, epochs: usize, base: bool) -> f32 {
    let (mut tot, mut n) = (0.0, 0);
    for p in pieces(text, 1) {
        if cx.stop() {
            break;
        }
        if let Some(l) = cx.sh.step(|b| if base { b.lm_train_base(&p, epochs) } else { b.lm_train(&p, epochs) }) {
            tot += l;
            n += 1;
        }
    }
    tot / n.max(1) as f32
}

/// Saves a round job now and then (saving a big model takes a while): at most every few
/// minutes, plus at the end. Each save tells the resume record how many rounds it holds.
pub struct Checkpoint {
    last: Instant,
    done: u64,
}

impl Checkpoint {
    pub fn new(from: usize) -> Checkpoint {
        Checkpoint { last: Instant::now(), done: from as u64 }
    }
    /// Round `r` is finished: save if the last save is old enough.
    pub fn round(&mut self, cx: &mut Ctx, r: usize) {
        self.done = r as u64;
        if self.last.elapsed() >= Duration::from_secs(240) {
            if let Some(Err(e)) = cx.sh.step(|b| b.save_all()) {
                cx.log(&format!("save failed: {}", e));
            } else {
                (cx.mark)(self.done);
            }
            self.last = Instant::now();
        }
    }
    /// The job ends (finished or stopped): save with a log line.
    pub fn finish(self, cx: &mut Ctx) {
        save(cx);
        (cx.mark)(self.done);
    }
}

pub fn save(cx: &mut Ctx) {
    let (sh, log) = (cx.sh, &mut *cx.log);
    sh.step(|b| session::save(b, log));
}

/// Learn from the environment until `total` steps are done (None = until stopped).
pub fn learn(cx: &mut Ctx, total: Option<u64>) {
    let Some((env, start)) = cx.sh.step(|b| (b.env.as_ref().map(|_| b.env_name.clone()), b.model.steps)) else { return };
    let Some(env) = env else { return cx.log("open an environment first") };
    cx.log(&format!("learning from '{}'…", env));
    let (mut tick, mut rate_t) = (Instant::now() - Duration::from_secs(10), (Instant::now(), start));
    let mut steps = start;
    while !cx.stop() && total.is_none_or(|n| steps - start < n) {
        let Some((n, s)) = cx.sh.step(|b| (b.learn_steps(4), b.model.steps)) else { return };
        steps = s;
        if n == 0 {
            std::thread::sleep(Duration::from_millis(300)); // empty / vanished folder: wait for it
        }
        if tick.elapsed() >= Duration::from_secs(2) {
            let rate = (steps - rate_t.1) as f64 / rate_t.0.elapsed().as_secs_f64().max(1e-3);
            rate_t = (Instant::now(), steps);
            if let Some(l) = cx.sh.step(|b| {
                b.rebalance();
                b.status_line(rate)
            }) {
                cx.log(&l);
            }
            cx.prog((steps - start) as f64, total.unwrap_or(0) as f64);
            tick = Instant::now();
        }
    }
    let line = cx.sh.step(|b| b.status_line(0.0)).unwrap_or_default();
    cx.log(&format!("stopped. {}", line));
    save(cx);
}

/// Sum quiz in ten short steps: (drilled pairs right, never-seen pairs right).
pub fn sum_quiz(cx: &mut Ctx) -> (f32, f32) {
    let mut acc = [0.0; 4];
    for a in 0..10 {
        cx.sh.step(|b| drills::quiz_row(b, a, &mut acc));
    }
    (acc[0] / acc[1].max(1.0), acc[2] / acc[3].max(1.0))
}

/// Built-in reasoning drills: sums by counting up step by step (or answer-only, for comparison).
pub fn drill(cx: &mut Ctx, from: usize, total: usize, steps: bool) {
    let mut ck = Checkpoint::new(from);
    let mut rng = Rng::from_time();
    for r in from + 1..=total {
        let l = train(cx, &drills::text(steps, 400, &mut rng), 1);
        if cx.stop() {
            break;
        }
        cx.prog(r as f64 - 0.3, total as f64);
        let (tr, ho) = sum_quiz(cx);
        cx.log(&format!("drill round {}/{}: loss {:.3} · sums right: drilled pairs {:.0}%, never-seen pairs {:.0}%", r, total, l, tr * 100.0, ho * 100.0));
        ck.round(cx, r);
        cx.prog(r as f64, total as f64);
        if cx.stop() {
            break;
        }
    }
    ck.finish(cx);
}

/// Exam on 200 fresh checkable tasks (fixed seed): (sums right, repeat-back right).
fn practice_exam(cx: &mut Ctx) -> (f32, f32) {
    let (mut rng, mut acc) = (Rng::new(7), [0.0; 4]);
    for _ in 0..10 {
        cx.sh.step(|b| b.practice_exam_part(&mut rng, 20, &mut acc));
    }
    (acc[0] / acc[1].max(1.0), acc[2] / acc[3].max(1.0))
}

pub fn practice(cx: &mut Ctx, from: usize, total: usize) {
    let mut ck = Checkpoint::new(from);
    if from == 0 {
        let (s0, r0) = practice_exam(cx);
        cx.log(&format!("self-practice (rewards it checks itself) · before: sums {:.0}%, repeat-back {:.0}%", s0 * 100.0, r0 * 100.0));
    }
    for r in from + 1..=total {
        let mut reward = 0.0;
        for k in 0..10 {
            if cx.stop() {
                break;
            }
            reward += cx.sh.step(|b| b.practice(10, 8)).unwrap_or(0.0) / 10.0;
            cx.prog(r as f64 - 1.0 + 0.06 * (k + 1) as f64, total as f64);
        }
        if cx.stop() {
            break;
        }
        let (s, p) = practice_exam(cx);
        let (tr, ho) = sum_quiz(cx);
        cx.log(&format!("round {}/{}: mean reward {:.2} · sums {:.0}%, repeat-back {:.0}% · word sums: drilled {:.0}%, never-drilled {:.0}%",
                        r, total, reward, s * 100.0, p * 100.0, tr * 100.0, ho * 100.0));
        ck.round(cx, r);
        cx.prog(r as f64, total as f64);
    }
    ck.finish(cx);
}

/// Build quiz on fixed goals: (overlap, exact) for trained goals, new places, new sizes.
fn build_quiz(cx: &mut Ctx, n: usize) -> [(f32, f32); 3] {
    let mut out = [(0.0, 0.0); 3];
    for (k, o) in out.iter_mut().enumerate() {
        let mut rng = Rng::new(42 + k as u64);
        for _ in 0..n.div_ceil(5) {
            cx.sh.step(|b| b.build_quiz_part(k as u8, &mut rng, 5, o));
        }
        let m = (n.div_ceil(5) * 5) as f32;
        *o = (o.0 / m, o.1 / m);
    }
    out
}

/// Blob Builders training: lessons + rewarded practice, then a quiz on trained and held-out goals.
pub fn build_train(cx: &mut Ctx, from: usize, total: usize) {
    let mut ck = Checkpoint::new(from);
    if from == 0 {
        cx.log("Blob Builders: learning to build (lessons, then practice rewarded by overlap with the target shape)");
    }
    let mut rng = Rng::from_time();
    for r in from + 1..=total {
        let t = Instant::now();
        let loss = train(cx, &blocks::lessons(300, &mut rng), 1);
        cx.prog(r as f64 - 0.6, total as f64);
        let mut reward = 0.0;
        for k in 0..20 {
            if cx.stop() {
                break;
            }
            reward += cx.sh.step(|b| b.build_task(6)).unwrap_or(0.0) / 20.0;
            cx.prog(r as f64 - 0.6 + 0.02 * (k + 1) as f64, total as f64);
        }
        if cx.stop() {
            break;
        }
        let [tr, np, ns] = build_quiz(cx, 30);
        cx.log(&format!("  build round {}/{}: loss {:.3} · reward {:.2} · exact builds: trained {:.0}%, new places {:.0}%, new sizes {:.0}% (overlap {:.0}/{:.0}/{:.0}%) ({:.0}s)",
                        r, total, loss, reward, tr.1 * 100.0, np.1 * 100.0, ns.1 * 100.0, tr.0 * 100.0, np.0 * 100.0, ns.0 * 100.0, t.elapsed().as_secs_f64()));
        ck.round(cx, r);
        cx.prog(r as f64, total as f64);
    }
    ck.finish(cx);
}

/// Fast start: rounds of built-in generated dialogues (seed.rs). After each round it reports the
/// answer loss on held-out generated dialogues (fixed seed, never trained on) and one sample reply.
pub fn seed(cx: &mut Ctx, from: usize, total: usize) {
    let mut ck = Checkpoint::new(from);
    if from == 0 {
        cx.log("fast start: built-in practice dialogues (simple world facts, stories with questions, word-game warm-up)");
    }
    let probe = crate::seed::text(150, &mut Rng::new(99_991));
    let mut rng = Rng::from_time();
    for r in from + 1..=total {
        let t = Instant::now();
        let text = crate::seed::text(1500, &mut rng);
        cx.sh.step(|b| b.learn_dialogue(&text));
        let loss = train_on(cx, &text, 1, true);
        if cx.stop() {
            break;
        }
        let (ans, hello) = cx.sh.step(|b| {
            b.model.flush();
            let ans = b.core.eval_answers(&probe, &crate::rl::embedder(&b.model));
            (ans, b.chat_with_temp("Hello! How are you today?", 0.2))
        }).unwrap_or_default();
        cx.log(&format!("fast start round {}/{}: loss {:.3} · new dialogues {:.3} · vocabulary {} · ({:.0}s) · \"Hello! How are you today?\" → {}",
                        r, total, loss, ans, cx.sh.step(|b| b.core.vocab_len()).unwrap_or(0), t.elapsed().as_secs_f64(), hello));
        ck.round(cx, r);
        cx.prog(r as f64, total as f64);
    }
    ck.finish(cx);
}

/// Memory quiz: conversations with a fact, `gap` other exchanges, then a question about the fact
/// (fixed seeds, 40 per gap). Returns (gap, share answered right) for gaps 1–40 (40 ≈ 600 words).
pub fn recall_quiz(cx: &mut Ctx) -> Vec<(usize, f32)> {
    let mut out = Vec::new();
    for gap in [1usize, 4, 8, 20, 40] {
        let mut rng = Rng::new(7_000 + gap as u64);
        let mut right = 0;
        for _ in 0..40 {
            let d = crate::seed::long_dialogue(&mut rng, gap);
            let lines: Vec<&str> = d.lines().collect();
            let (hist, qa) = lines.split_at(lines.len() - 2);
            let q = qa[0].trim_start_matches("User:").trim();
            let key = qa[1].trim_end_matches('.').rsplit(' ').next().unwrap_or("").to_lowercase();
            let history = hist.join("\n");
            let reply = cx.sh.step(|b| {
                b.model.flush();
                let (tgt, dim) = (&b.model.tgt, b.model.enc.inp);
                let embed = |s: &str| tgt.embed(&crate::features::from_bytes(s.as_bytes(), dim));
                let mut r = Rng::new(1);
                let a = b.core.answer(&history, q, &embed, &mut r, 20, 0.05);
                b.core.decode(&a)
            }).unwrap_or_default();
            if crate::vocab::tokenize(&reply).contains(&key) {
                right += 1;
            }
        }
        out.push((gap, right as f32 / 40.0));
    }
    out
}
