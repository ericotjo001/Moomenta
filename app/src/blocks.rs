//! Blob Builders: Moomenta learns to build small 3D block shapes on a 10×10 ground grid.
//!
//! A goal is a sentence ("Build a tower of three at two five."). Moomenta answers with what a
//! builder blob does, starting on the ground at the goal's place: moves (east/west = x,
//! north/south = z, up/down = height) and "put" (place a cube), each cube counted:
//!   Bot: one put up, two put up, three put. done.
//! Moves are relative, so a shape is the same procedure anywhere (absolute coordinates were
//! memorised per place and did not carry over: EXPERIMENTS.md); the count lets it stop at the
//! asked size, like the step-by-step sums.
//! The program knows every shape, so a build can be CHECKED: reward = overlap with the target
//! (intersection / union). Held out of training: 25% of places, and three (shape, size) pairs.
//! Builds export to Wavefront OBJ + MTL (Blender: File → Import → Wavefront .obj).
use crate::agent::Brain;
use crate::linalg::Rng;
use crate::rl::{embedder, NUM};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const GRID: usize = 10;
pub type Cube = [usize; 3];

/// (name, sizes allowed)
pub const SHAPES: [(&str, &[usize]); 7] = [
    ("tower", &[2, 3, 4, 5]),
    ("wall", &[2, 3, 4]),
    ("floor", &[2, 3]),
    ("stairs", &[2, 3, 4]),
    ("bridge", &[2, 3, 4]),
    ("pyramid", &[3]),
    ("ring", &[3]),
];

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Goal {
    pub shape: usize,
    pub size: usize,
    pub x: usize,
    pub z: usize,
}

/// Cubes of a goal in building order (bottom layer first), or None if it leaves the grid.
pub fn cubes(g: &Goal) -> Option<Vec<Cube>> {
    let (n, x, z) = (g.size, g.x, g.z);
    let mut v: Vec<Cube> = Vec::new();
    match SHAPES[g.shape].0 {
        "tower" => (0..n).for_each(|y| v.push([x, y, z])),
        "wall" => (0..2).for_each(|y| (0..n).for_each(|i| v.push([x + i, y, z]))),
        "floor" => (0..n).for_each(|j| (0..n).for_each(|i| v.push([x + i, 0, z + j]))),
        "stairs" => {
            for y in 0..n {
                (y..n).for_each(|i| v.push([x + i, y, z]));
            }
        }
        "bridge" => {
            for y in 0..2 {
                v.push([x, y, z]);
                v.push([x + n, y, z]);
            }
            (0..=n).for_each(|i| v.push([x + i, 2, z]));
        }
        "pyramid" => {
            (0..3).for_each(|j| (0..3).for_each(|i| v.push([x + i, 0, z + j])));
            v.push([x + 1, 1, z + 1]);
        }
        "ring" => (0..3).for_each(|j| (0..3).filter(|&i| i != 1 || j != 1).for_each(|i| v.push([x + i, 0, z + j]))),
        _ => return None,
    }
    v.iter().all(|c| c[0] < GRID && c[2] < GRID).then_some(v)
}

pub fn goal_text(g: &Goal) -> String {
    format!("Build a {} of {} at {} {}.", SHAPES[g.shape].0, NUM[g.size], NUM[g.x], NUM[g.z])
}

const MOVES: [(&str, [i32; 3]); 6] = [("east", [1, 0, 0]), ("west", [-1, 0, 0]), ("up", [0, 1, 0]), ("down", [0, -1, 0]), ("north", [0, 0, 1]), ("south", [0, 0, -1])];

/// The blob's procedure for building `c` in order, starting at (x, 0, z).
pub fn build_text(c: &[Cube], x: usize, z: usize) -> String {
    let mut cur = [x as i32, 0, z as i32];
    let mut steps = Vec::new();
    for (i, q) in c.iter().enumerate() {
        let mut w: Vec<&str> = vec![NUM[i + 1]];
        for (axis, plus, minus) in [(0, "east", "west"), (2, "north", "south"), (1, "up", "down")] {
            while cur[axis] != q[axis] as i32 {
                let up = cur[axis] < q[axis] as i32;
                w.push(if up { plus } else { minus });
                cur[axis] += if up { 1 } else { -1 };
            }
        }
        w.push("put");
        steps.push(w);
    }
    // moves are written after "put" (move toward the next cube), so each step reads
    // "<count> put <moves>": the count sits right before the decision to stop
    let mut out = Vec::new();
    for (i, w) in steps.iter().enumerate() {
        let mut t = vec![w[0], "put"];
        if let Some(next) = steps.get(i + 1) {
            t.extend(next[1..next.len() - 1].iter());
        }
        out.push(t.join(" "));
    }
    let lead: Vec<&str> = steps.first().map(|w| w[1..w.len() - 1].to_vec()).unwrap_or_default();
    let head = if lead.is_empty() { String::new() } else { format!("{}, ", lead.join(" ")) };
    format!("{}{}. done.", head, out.join(", "))
}

/// Places held out of training.
pub fn held_place(x: usize, z: usize) -> bool {
    (x * 3 + z * 7).is_multiple_of(4)
}

/// Sizes held out of training (asked only in the test).
pub fn held_size(shape: usize, size: usize) -> bool {
    matches!((SHAPES[shape].0, size), ("tower", 5) | ("wall", 4) | ("bridge", 4))
}

fn num(w: &str) -> Option<usize> {
    NUM.iter().position(|n| *n == w).or_else(|| w.parse().ok())
}

/// Reads a goal sentence: a shape word, then size and place ("tower of four at two five").
pub fn parse_goal(text: &str) -> Option<Goal> {
    let words = crate::vocab::tokenize(text);
    let si = words.iter().position(|w| SHAPES.iter().any(|s| s.0 == w || format!("{}s", s.0) == *w))?;
    let shape = SHAPES.iter().position(|s| s.0 == words[si] || format!("{}s", s.0) == words[si])?;
    let ns: Vec<usize> = words[si..].iter().filter_map(|w| num(w)).collect();
    let g = match ns.len() {
        0 => return None,
        2 => Goal { shape, size: SHAPES[shape].1[0], x: ns[0], z: ns[1] },
        _ => Goal { shape, size: ns[0], x: *ns.get(1)?, z: *ns.get(2)? },
    };
    (SHAPES[shape].1.contains(&g.size) && cubes(&g).is_some()).then_some(g)
}

/// Cubes the blob places following a reply, starting at (x, 0, z); stops at "done".
pub fn parse_build(reply: &str, x: usize, z: usize) -> Vec<Cube> {
    let mut cur = [x as i32, 0, z as i32];
    let mut out: Vec<Cube> = Vec::new();
    for w in crate::vocab::tokenize(reply) {
        if w == "done" {
            break;
        }
        if w == "put" {
            if cur.iter().all(|&v| (0..GRID as i32).contains(&v)) {
                let c = [cur[0] as usize, cur[1] as usize, cur[2] as usize];
                if !out.contains(&c) {
                    out.push(c);
                }
            }
        } else if let Some((_, d)) = MOVES.iter().find(|m| m.0 == w) {
            for k in 0..3 {
                cur[k] = (cur[k] + d[k]).clamp(-1, GRID as i32);
            }
        }
    }
    out
}

/// Where the blob starts for a goal sentence: its place, else the last two numbers, else the middle.
pub fn start_of(goal: &str) -> (usize, usize) {
    if let Some(g) = parse_goal(goal) {
        return (g.x, g.z);
    }
    let ns: Vec<usize> = crate::vocab::tokenize(goal).iter().filter_map(|w| num(w)).filter(|&n| n < GRID).collect();
    match ns.len() {
        0 | 1 => (GRID / 2 - 1, GRID / 2 - 1),
        k => (ns[k - 2], ns[k - 1]),
    }
}

/// Intersection over union of two cube sets, in [0, 1].
pub fn score(built: &[Cube], target: &[Cube]) -> f32 {
    let a: HashSet<Cube> = built.iter().copied().collect();
    let b: HashSet<Cube> = target.iter().copied().collect();
    let u = a.union(&b).count();
    if u == 0 { 0.0 } else { a.intersection(&b).count() as f32 / u as f32 }
}

/// kind 0 = trained, 1 = new place (trained shape and size), 2 = new size (any place).
pub fn random_goal(rng: &mut Rng, kind: u8) -> Goal {
    loop {
        let shape = rng.below(SHAPES.len());
        let sizes = SHAPES[shape].1;
        let g = Goal { shape, size: sizes[rng.below(sizes.len())], x: rng.below(GRID), z: rng.below(GRID) };
        let (hp, hs) = (held_place(g.x, g.z), held_size(g.shape, g.size));
        let ok = match kind { 0 => !hp && !hs, 1 => hp && !hs, _ => hs };
        if ok && cubes(&g).is_some() {
            return g;
        }
    }
}

pub fn target_text(g: &Goal) -> String {
    build_text(&cubes(g).unwrap(), g.x, g.z)
}

/// Lesson text: trained goals with their procedures.
pub fn lessons(n: usize, rng: &mut Rng) -> String {
    let mut s = String::new();
    for _ in 0..n {
        let g = random_goal(rng, 0);
        s.push_str(&format!("User: {}\nBot: {}\n", goal_text(&g), target_text(&g)));
    }
    s
}

const MAX_WORDS: usize = 110;

impl Brain {
    /// Moomenta's own build for a goal sentence (no help from the program).
    pub fn build(&mut self, goal: &str, temp: f32) -> (String, Vec<Cube>) {
        let mut rng = Rng::new(self.rng.next_u64());
        self.model.flush();
        let embed = embedder(&self.model);
        let r = self.core.answer(goal, &embed, &mut rng, MAX_WORDS, temp);
        let text = self.core.decode(&r);
        let (x, z) = start_of(goal);
        let c = parse_build(&text, x, z);
        (text, c)
    }

    /// One round: learn the lessons, then practise with checked rewards. Returns mean reward.
    pub fn build_round(&mut self, lessons_n: usize, tasks: usize, tries: usize) -> (f32, f32) {
        let t = lessons(lessons_n, &mut self.rng);
        let loss = self.lm_train(&t, 1);
        let mut tot = 0.0;
        for _ in 0..tasks {
            let g = random_goal(&mut self.rng, 0);
            let target = cubes(&g).unwrap();
            let q = goal_text(&g);
            let mut rng = Rng::new(self.rng.next_u64());
            self.model.flush();
            let reps: Vec<crate::cortex::Reply> = {
                let embed = embedder(&self.model);
                self.core.propose(&q, &embed, &mut rng, MAX_WORDS, 0.8, tries)
            };
            let rewards: Vec<f32> = reps.iter().map(|r| score(&parse_build(&self.core.decode(r), g.x, g.z), &target)).collect();
            tot += self.reward_update(&q, reps, &rewards);
        }
        (loss, tot / tasks.max(1) as f32)
    }

    /// Test on fixed goals: (mean overlap, exact share) for trained goals, new places, new sizes.
    pub fn build_quiz(&mut self, n: usize) -> [(f32, f32); 3] {
        let mut out = [(0.0, 0.0); 3];
        for k in 0..3u8 {
            let mut rng = Rng::new(42 + k as u64);
            let k = k as usize;
            for _ in 0..n {
                let g = random_goal(&mut rng, k as u8);
                let (_, c) = self.build(&goal_text(&g), 0.05);
                let s = score(&c, &cubes(&g).unwrap());
                out[k].0 += s / n as f32;
                out[k].1 += (s >= 0.999) as u8 as f32 / n as f32;
            }
        }
        out
    }
}

/// Blob colours (each blob places every third cube); also the OBJ materials.
pub const BLOB_COLORS: [[f32; 3]; 3] = [[0.30, 0.42, 0.95], [0.96, 0.55, 0.20], [0.25, 0.75, 0.45]];

/// Writes `<dir>/<stem>.obj` + `.mtl`: one material per blob colour, faces hidden between
/// touching cubes are left out, Y is up (Blender's OBJ importer turns it to Z-up).
pub fn export_obj(dir: &Path, stem: &str, goal: &str, cubes: &[Cube]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let set: HashSet<Cube> = cubes.iter().copied().collect();
    let mut mtl = String::from("# Moomenta Blob Builders\n");
    for (i, c) in BLOB_COLORS.iter().enumerate() {
        mtl.push_str(&format!("newmtl blob{}\nKd {:.3} {:.3} {:.3}\nKa 0 0 0\nKs 0.1 0.1 0.1\nNs 20\nd 1\nillum 2\n\n", i, c[0], c[1], c[2]));
    }
    let mut obj = format!("# Moomenta Blob Builders — {}\n# {} cubes, 1 unit each, Y up\nmtllib {}.mtl\no {}\n", goal.replace('\n', " "), cubes.len(), stem, stem);
    obj.push_str("vn 1 0 0\nvn -1 0 0\nvn 0 1 0\nvn 0 -1 0\nvn 0 0 1\nvn 0 0 -1\n");
    // faces: (normal index, neighbour offset, 4 corners counter-clockwise seen from outside)
    const F: [(usize, [i32; 3], [[u8; 3]; 4]); 6] = [
        (1, [1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        (2, [-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]),
        (3, [0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]),
        (4, [0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
        (5, [0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        (6, [0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
    ];
    let mut nv = 0;
    for blob in 0..BLOB_COLORS.len() {
        let mut body = String::new();
        for c in cubes.iter().skip(blob).step_by(BLOB_COLORS.len()) {
            for (n, off, corners) in F {
                let nb = [c[0] as i32 + off[0], c[1] as i32 + off[1], c[2] as i32 + off[2]];
                if nb.iter().all(|&v| v >= 0) && set.contains(&[nb[0] as usize, nb[1] as usize, nb[2] as usize]) {
                    continue;
                }
                for k in corners {
                    body.push_str(&format!("v {} {} {}\n", c[0] + k[0] as usize, c[1] + k[1] as usize, c[2] + k[2] as usize));
                }
                body.push_str(&format!("f {}//{} {}//{} {}//{} {}//{}\n", nv + 1, n, nv + 2, n, nv + 3, n, nv + 4, n));
                nv += 4;
            }
        }
        if !body.is_empty() {
            obj.push_str(&format!("usemtl blob{}\n{}", blob, body));
        }
    }
    let p = dir.join(format!("{}.obj", stem));
    std::fs::write(&p, obj)?;
    std::fs::write(dir.join(format!("{}.mtl", stem)), mtl)?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut rng = Rng::new(1);
        for i in 0..300 {
            let g = random_goal(&mut rng, (i % 3) as u8);
            let c = cubes(&g).unwrap();
            assert_eq!(parse_goal(&goal_text(&g)), Some(g));
            let t = target_text(&g);
            assert_eq!(parse_build(&t, g.x, g.z), c, "{}", t);
            assert!((score(&c, &c) - 1.0).abs() < 1e-6);
        }
        assert_eq!(parse_goal("build two towers"), None);
        assert!(parse_goal("a ring at 4 4").is_some());
        let g = parse_goal("Build a tower of three at two five.").unwrap();
        assert_eq!(target_text(&g), "one put up, two put up, three put. done.");
        println!("{}", target_text(&parse_goal("Build a floor of three at one one.").unwrap()));
        println!("{}", target_text(&parse_goal("Build a bridge of three at one one.").unwrap()));
    }
}
