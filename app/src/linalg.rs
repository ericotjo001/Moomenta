//! Small CPU vector / matrix helpers (row-major f32) and a tiny RNG.
//! Written so the compiler auto-vectorizes the inner loops (SIMD on any CPU).

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// y += a * x
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// out = W x + b   (W: out.len() rows × cols)
pub fn matvec(w: &[f32], cols: usize, x: &[f32], b: &[f32], out: &mut [f32]) {
    for (r, o) in out.iter_mut().enumerate() {
        *o = b[r] + dot(&w[r * cols..(r + 1) * cols], x);
    }
}

/// dx += Wᵀ dy
pub fn matvec_t_acc(w: &[f32], cols: usize, dy: &[f32], dx: &mut [f32]) {
    for (r, &d) in dy.iter().enumerate() {
        if d != 0.0 {
            axpy(dx, d, &w[r * cols..(r + 1) * cols]);
        }
    }
}

/// G += dy ⊗ x
pub fn outer_acc(g: &mut [f32], cols: usize, dy: &[f32], x: &[f32]) {
    for (r, &d) in dy.iter().enumerate() {
        if d != 0.0 {
            axpy(&mut g[r * cols..(r + 1) * cols], d, x);
        }
    }
}

pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

pub fn normalized(a: &[f32]) -> Vec<f32> {
    let n = norm(a).max(1e-8);
    a.iter().map(|v| v / n).collect()
}

/// xorshift64* — fast, deterministic, no crates.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn from_time() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7);
        Rng::new(t ^ (std::process::id() as u64) << 32)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [0, 1)
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next_u64() % n as u64) as usize }
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}
