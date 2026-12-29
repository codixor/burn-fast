//! Opt-in wall-clock profile of the fast CPU ops (calling thread, inclusive times). Off by default: one relaxed
//! atomic load per op. On `wasm32` with the `web` feature, timing uses `performance.now()`.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const NAMES: [&str; 13] = [
    "gemm_small",
    "gemm_mid",
    "gemm_large",
    "swoosh",
    "sigmoid",
    "softmax",
    "bias_norm",
    "bypass",
    "copy_in",
    "copy_out",
    "forward",
    "bmm",
    "unary",
];
pub const GEMM_SMALL: usize = 0;
pub const SWOOSH: usize = 3;
pub const SIGMOID: usize = 4;
pub const SOFTMAX: usize = 5;
pub const BIAS_NORM: usize = 6;
pub const BYPASS: usize = 7;
pub const COPY_IN: usize = 8;
pub const COPY_OUT: usize = 9;
pub const FORWARD: usize = 10;
pub const BMM: usize = 11;
pub const UNARY: usize = 12;
const N: usize = NAMES.len();

static ON: AtomicBool = AtomicBool::new(false);
#[allow(clippy::declare_interior_mutable_const)]
const Z: AtomicU64 = AtomicU64::new(0);
static NS: [AtomicU64; N] = [Z; N];
static CALLS: [AtomicU64; N] = [Z; N];
static PAR: [AtomicU64; N] = [Z; N];
static REGIONS: AtomicU64 = AtomicU64::new(0);

#[cfg(all(feature = "web", target_family = "wasm"))]
mod clock {
    #[wasm_bindgen::prelude::wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = performance)]
        fn now() -> f64;
    }
    pub fn ns() -> u64 {
        (now() * 1e6) as u64
    }
}
#[cfg(not(all(feature = "web", target_family = "wasm")))]
mod clock {
    pub fn ns() -> u64 {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}
pub fn reset() {
    for i in 0..N {
        NS[i].store(0, Ordering::Relaxed);
        CALLS[i].store(0, Ordering::Relaxed);
        PAR[i].store(0, Ordering::Relaxed);
    }
    REGIONS.store(0, Ordering::Relaxed);
}

/// Count one rayon parallel region started by the fast ops (not the gemm crate's own).
#[inline]
pub fn region() {
    if on() {
        REGIONS.fetch_add(1, Ordering::Relaxed);
    }
}

pub struct Scope(usize, u64);
impl Drop for Scope {
    fn drop(&mut self) {
        NS[self.0].fetch_add(clock::ns().saturating_sub(self.1), Ordering::Relaxed);
        CALLS[self.0].fetch_add(1, Ordering::Relaxed);
    }
}
#[inline]
pub fn scope(i: usize) -> Option<Scope> {
    on().then(|| Scope(i, clock::ns()))
}
/// Gemm bucket by multiply-adds: < 2^18, < 2^21, larger.
#[inline]
pub fn gemm(m: usize, n: usize, k: usize) -> Option<Scope> {
    let f = m.saturating_mul(n).saturating_mul(k);
    scope(GEMM_SMALL + (f >= 1 << 18) as usize + (f >= 1 << 21) as usize)
}
/// Count a call of category `i` that took the parallel path.
#[inline]
pub fn par(i: usize) {
    if on() {
        PAR[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// `{"name": [ms, calls, parallel_calls], ...}`
pub fn json() -> String {
    let rows: Vec<String> = (0..N)
        .map(|i| {
            let ms = NS[i].load(Ordering::Relaxed) as f64 / 1e6;
            format!(
                "\"{}\":[{:.3},{},{}]",
                NAMES[i],
                ms,
                CALLS[i].load(Ordering::Relaxed),
                PAR[i].load(Ordering::Relaxed)
            )
        })
        .collect();
    format!("{{{},\"regions\":{}}}", rows.join(","), REGIONS.load(Ordering::Relaxed))
}

/// Pool overhead: average us per empty `rayon::join` and per `par_chunks_mut` over `len` f32 split into one chunk
/// per thread with a trivial body (same shape as `map_inplace`), next to the same body run serially.
pub fn pool_bench(iters: usize, len: usize) -> String {
    use rayon::prelude::*;
    let t = rayon::current_num_threads().max(1);
    let mut v = vec![1f32; len];
    let t0 = clock::ns();
    for _ in 0..iters {
        rayon::join(|| std::hint::black_box(0), || std::hint::black_box(1));
    }
    let join = (clock::ns() - t0) as f64 / 1e3 / iters.max(1) as f64;
    let ch = len.div_ceil(t).next_multiple_of(16).max(16);
    let t0 = clock::ns();
    for _ in 0..iters {
        v.par_chunks_mut(ch).for_each(|c| c.iter_mut().for_each(|x| *x = *x * 1.0001 + 0.5));
    }
    let par = (clock::ns() - t0) as f64 / 1e3 / iters.max(1) as f64;
    let t0 = clock::ns();
    for _ in 0..iters {
        v.iter_mut().for_each(|x| *x = *x * 1.0001 + 0.5);
        std::hint::black_box(&mut v);
    }
    let ser = (clock::ns() - t0) as f64 / 1e3 / iters.max(1) as f64;
    format!("{{\"threads\":{t},\"len\":{len},\"join_us\":{join:.2},\"par_chunks_us\":{par:.2},\"serial_us\":{ser:.2}}}")
}
