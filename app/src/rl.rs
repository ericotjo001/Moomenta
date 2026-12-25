//! Reward learning: Moomenta tries several replies, each gets a reward, and the core moves
//! toward the better ones (policy gradient with a group baseline: advantage = reward − mean).
//!
//! Rewards come from
//!   * self-practice — tasks whose answers Moomenta can CHECK by itself (no human, no teacher):
//!     small sums, and repeating words back. The program makes the task and checks the reply.
//!   * the teacher — Gemma grades Moomenta's own replies (teacher.rs).
use crate::agent::Brain;
use crate::linalg::Rng;

pub const NUM: [&str; 19] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen"];
const WORDS: [&str; 24] = ["apple", "red", "dog", "happy", "blue", "tree", "sun", "water", "cat", "book", "green", "house", "bird", "music", "rain", "milk", "small", "big", "fish", "moon", "car", "bread", "hot", "cold"];

/// A task with an answer the program can verify.
pub struct Task {
    pub question: String,
    pub kind: u8, // 0 = sum, 1 = repeat
    pub answer: Vec<String>,
}

pub fn make_task(rng: &mut Rng) -> Task {
    if rng.f32() < 0.5 {
        let (a, b) = (rng.below(10), rng.below(10));
        let q = if rng.f32() < 0.75 { format!("What is {} plus {}?", NUM[a], NUM[b]) } else { format!("What is {} plus {}?", a, b) };
        Task { question: q, kind: 0, answer: vec![NUM[a + b].to_string(), (a + b).to_string()] }
    } else {
        let n = 1 + rng.below(3);
        let w: Vec<String> = (0..n).map(|_| WORDS[rng.below(WORDS.len())].to_string()).collect();
        Task { question: format!("Say {}.", w.join(" ")), kind: 1, answer: w }
    }
}

/// Reward in [0, 1].
pub fn check(t: &Task, reply: &str) -> f32 {
    let words: Vec<String> = crate::vocab::tokenize(reply).into_iter().filter(|w| w.chars().all(char::is_alphanumeric)).collect();
    if words.is_empty() {
        return 0.0;
    }
    let short = if words.len() <= 8 { 1.0 } else { 0.7 };
    match t.kind {
        // the LAST number is the answer (reasoning steps before it are allowed)
        0 => match crate::drills::final_number(reply) {
            Some(n) if t.answer.contains(&NUM[n.min(18)].to_string()) => 1.0,
            _ => 0.0,
        },
        _ => {
            let hit = t.answer.iter().filter(|a| words.contains(a)).count() as f32 / t.answer.len() as f32;
            let extra = words.len().saturating_sub(t.answer.len() + 2) as f32 * 0.1;
            (hit - extra).max(0.0) * short
        }
    }
}

/// JEPA embedding of a line (the core's view of "what was said").
pub fn embedder(m: &crate::model::Model) -> impl Fn(&str) -> Vec<f32> + '_ {
    let (tgt, dim) = (&m.tgt, m.enc.inp);
    move |s: &str| tgt.embed(&crate::features::from_bytes(s.as_bytes(), dim))
}

impl Brain {
    /// Sample `k` replies to a question (exploration at temperature 0.8).
    pub fn candidates(&mut self, q: &str, k: usize) -> Vec<crate::cortex::Reply> {
        let mut rng = Rng::new(self.rng.next_u64());
        self.model.flush();
        let embed = embedder(&self.model);
        self.core.propose(q, &embed, &mut rng, 48, 0.8, k)
    }

    /// Learn from rewards for replies to one question. Returns the mean reward.
    pub fn reward_update(&mut self, q: &str, replies: Vec<crate::cortex::Reply>, rewards: &[f32]) -> f32 {
        let mean = rewards.iter().sum::<f32>() / rewards.len().max(1) as f32;
        let sd = (rewards.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / rewards.len().max(1) as f32).sqrt();
        if sd > 1e-6 {
            // learn mostly from what worked (successes pulled up strongly, failures pushed down
            // only a little): pushing hard on failures wrecked the shared procedure (EXPERIMENTS.md)
            let adv: Vec<(crate::cortex::Reply, f32)> = replies
                .into_iter()
                .zip(rewards)
                .map(|(r, &x)| {
                    let a = (x - mean) / (sd + 0.1);
                    (r, if a > 0.0 { 0.5 * a } else { 0.05 * a })
                })
                .collect();
            let threads = self.threads;
            self.model.flush();
            let embed = embedder(&self.model);
            self.core.reinforce(q, &adv, &embed, threads);
        }
        mean
    }

    /// Self-practice on checkable tasks. Returns the average reward.
    pub fn practice(&mut self, tasks: usize, k: usize) -> f32 {
        let mut tot = 0.0;
        for _ in 0..tasks {
            let t = make_task(&mut self.rng);
            let reps = self.candidates(&t.question, k);
            let rewards: Vec<f32> = reps.iter().map(|r| check(&t, &self.core.decode(r))).collect();
            tot += self.reward_update(&t.question, reps, &rewards);
        }
        tot / tasks.max(1) as f32
    }

    /// Exam on fresh checkable tasks, greedy-ish replies, no learning. Returns accuracy in [0, 1].
    pub fn practice_exam(&mut self, n: usize, seed: u64) -> (f32, f32) {
        let mut rng = Rng::new(seed);
        let (mut sums, mut reps, mut ns, mut nr) = (0.0, 0.0, 0, 0);
        for _ in 0..n {
            let t = make_task(&mut rng);
            let r = self.chat_with_temp(&t.question, 0.3);
            let ok = (check(&t, &r) >= 0.99) as u8 as f32;
            if t.kind == 0 { sums += ok; ns += 1 } else { reps += ok; nr += 1 }
        }
        (sums / ns.max(1) as f32, reps / nr.max(1) as f32)
    }

    pub fn chat_with_temp(&mut self, q: &str, temp: f32) -> String {
        let mut rng = Rng::new(self.rng.next_u64());
        self.model.flush();
        let embed = embedder(&self.model);
        let r = self.core.answer(q, &embed, &mut rng, 48, temp);
        self.core.decode(&r)
    }
}
