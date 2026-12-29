//! Int8 x int8 -> int32 GEMM for Linears with packed weights (int4 ZQ4 / int8 Burnpack) and batched matmuls,
//! using AVX-512 VNNI (`vpdpbusd`) or AVX2 (`pmaddwd`) on `x86_64`, ARMv8.2 `sdot` on `aarch64`, and a portable
//! reference kernel elsewhere. Selected by `BURN_FAST_GEMM=sdot` (see [`crate::fast::Ctx::set_gemm`]) and tunable
//! via `BURN_FAST_QGEMM` (`auto|avx512-vnni|vnni|avx2|sdot|ref`).
//!
//! `y = x W + b`, `x: (m x k)` f32, `W: (k x n)` given by a [`Source`]. Each weight column gets one symmetric int8
//! scale (`ws[j] = max_k |W[k,j]| / 127`, computed once per weight: [`col_scales`]) and is packed into
//! `[n_panel][k/4][NR][4]`. Each activation row gets one scale (`xs[r] = max_k |x[r,k]| / 127`) and is packed as
//! `[m_panel][k/4][MR][4]`. The 8x12 micro-kernel accumulates exact `i32` sums over `k` and the epilogue writes
//! `y = acc * (xs[r] * ws[j]) + b[j]`.
//!
//! Error against the f32 product with the same (dequantized) weights, per output (`x = xs qx + ex, |ex| <= xs/2`;
//! `W = ws qw + ew, |ew| <= ws/2`):
//! `|dy[r,j]| <= sum_k (|x[r,k]| ws[j]/2 + |W[k,j]| xs[r]/2 + xs[r] ws[j]/4)` (+ f32 rounding).
//! See [`error_bound`].
use std::cell::RefCell;

pub const MR: usize = 8;
pub const NR: usize = 12;

/// `m` panels / `n` panels per parallel task (`BURN_FAST_QG_TASK=mp,np` overrides).
fn task_tiles() -> (usize, usize) {
    static T: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("BURN_FAST_QG_TASK")
            .ok()
            .and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            })
            .filter(|&(a, b): &(usize, usize)| a > 0 && b > 0)
            .unwrap_or((4, 8))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Sdot,
    Ref,
}

fn selected_kernel() -> Kernel {
    static K: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        let env = std::env::var("BURN_FAST_QGEMM").ok();
        let pref = env.as_deref().map(|v| v.trim().to_ascii_lowercase());
        #[cfg(target_arch = "x86_64")]
        {
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
            let has_vnni = has_avx2
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni");
            match pref.as_deref() {
                Some("ref") => Kernel::Ref,
                Some("avx2") => {
                    if has_avx2 {
                        Kernel::Avx2
                    } else {
                        Kernel::Ref
                    }
                }
                _ => {
                    if has_vnni {
                        Kernel::Avx512Vnni
                    } else if has_avx2 {
                        Kernel::Avx2
                    } else {
                        Kernel::Ref
                    }
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let has_sdot = std::arch::is_aarch64_feature_detected!("dotprod");
            match pref.as_deref() {
                Some("ref") => Kernel::Ref,
                _ => {
                    if has_sdot {
                        Kernel::Sdot
                    } else {
                        Kernel::Ref
                    }
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = pref;
            Kernel::Ref
        }
    })
}

/// Active INT8 micro-kernel selected for this process (`"avx512-vnni"`, `"avx2"`, `"sdot"`, or `"ref"`).
/// Honors `BURN_FAST_QGEMM` (`auto|avx512-vnni|vnni|avx2|sdot|ref`).
pub fn kernel_kind() -> &'static str {
    match selected_kernel() {
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512Vnni => "avx512-vnni",
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => "avx2",
        #[cfg(target_arch = "aarch64")]
        Kernel::Sdot => "sdot",
        Kernel::Ref => "ref",
    }
}

/// Hardware INT8 GEMM kernel capability on this CPU (aarch64 `FEAT_DotProd` or x86_64 `avx2`).
/// Remains `true` on capable CPUs even when `BURN_FAST_QGEMM=ref` is set for A/B testing.
pub fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
    }
    #[cfg(target_arch = "x86_64")]
    {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    false
}

/// A `(k x n)` weight that can expand consecutive rows to f32.
pub trait Source: Sync {
    fn k(&self) -> usize;
    fn n(&self) -> usize;
    /// Rows `k0..k0 + out.len() / n` into `out` (row-major).
    fn rows(&self, k0: usize, out: &mut [f32]);
}

#[cfg(feature = "burn")]
impl Source for crate::pack::PackedQ4 {
    fn k(&self) -> usize {
        self.dims[0]
    }
    fn n(&self) -> usize {
        self.dims[1]
    }
    fn rows(&self, k0: usize, out: &mut [f32]) {
        self.dequantize_range(k0 * self.dims[1], out);
    }
}

#[cfg(feature = "burn")]
impl Source for crate::pack8::PackedQ8 {
    fn k(&self) -> usize {
        self.dims[0]
    }
    fn n(&self) -> usize {
        self.dims[1]
    }
    fn rows(&self, k0: usize, out: &mut [f32]) {
        self.dequantize_range(k0 * self.dims[1], out);
    }
}

/// A dense f32 weight (tests, benchmarks).
pub struct Dense<'a> {
    pub w: &'a [f32],
    pub k: usize,
    pub n: usize,
}

impl Source for Dense<'_> {
    fn k(&self) -> usize {
        self.k
    }
    fn n(&self) -> usize {
        self.n
    }
    fn rows(&self, k0: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.w[k0 * self.n..k0 * self.n + out.len()]);
    }
}

/// `W` with row `k` multiplied by `c[k]` (per-channel smoothing: `x W = (x / c) (c W)`).
pub struct Scaled<'a, S: Source + ?Sized> {
    pub s: &'a S,
    pub c: &'a [f32],
}

impl<S: Source + ?Sized> Source for Scaled<'_, S> {
    fn k(&self) -> usize {
        self.s.k()
    }
    fn n(&self) -> usize {
        self.s.n()
    }
    fn rows(&self, k0: usize, out: &mut [f32]) {
        let n = self.s.n();
        self.s.rows(k0, out);
        for (row, &c) in out.chunks_exact_mut(n).zip(&self.c[k0..]) {
            for v in row {
                *v *= c;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
// SAFETY: Callers partition disjoint index ranges across worker tasks so no two
// threads access overlapping elements through the same `SendPtr`.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: Same disjoint-partitioning invariant as `Send`.
unsafe impl<T: Sync> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

thread_local! {
    static ALLOW_PAR: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Scopes whether parallel Rayon loops inside `qgemm` may dispatch onto Rayon for the current thread.
pub(crate) fn with_parallel<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            ALLOW_PAR.with(|c| c.set(self.0));
        }
    }
    let prev = ALLOW_PAR.with(|c| c.replace(enabled));
    let _reset = Reset(prev);
    f()
}

#[cfg(not(target_family = "wasm"))]
fn par_enabled() -> bool {
    ALLOW_PAR.with(|c| c.get()) && rayon::current_num_threads() > 1
}

fn par_for(n: usize, f: impl Fn(usize) + Sync + Send) {
    #[cfg(not(target_family = "wasm"))]
    if par_enabled() && n > 1 {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(f);
        return;
    }
    (0..n).for_each(f);
}

#[cfg(not(target_family = "wasm"))]
fn merge_max(mut a: Vec<f32>, b: Vec<f32>) -> Vec<f32> {
    if a.is_empty() {
        return b;
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.max(y);
    }
    a
}

/// Rows of `W` expanded per task while scanning it.
const ROWS_PER_TASK: usize = 64;

/// Per-weight data computed once: column int8 scales and row `max |W|` (for smoothing).
pub struct Prep {
    /// Column int8 scales ([`col_scales`]).
    pub ws: Vec<f32>,
    /// Row maxima `max_j |W[k,j]|` (for [`smooth_factors`]).
    pub wrow: Vec<f32>,
}

impl Prep {
    /// One lock-free parallel pass over `W`.
    pub fn new<S: Source + ?Sized>(s: &S) -> Self {
        let (k, n) = (s.k(), s.n());
        if k == 0 || n == 0 {
            return Prep { ws: vec![0f32; n], wrow: vec![0f32; k] };
        }
        let mut wrow = vec![0f32; k];
        #[cfg(not(target_family = "wasm"))]
        let col_max = if par_enabled() && k > PACK_ROWS {
            use rayon::prelude::*;
            wrow.par_chunks_mut(PACK_ROWS)
                .enumerate()
                .fold(
                    || (vec![0f32; n], Vec::<f32>::new()),
                    |(mut acc, mut buf), (t, wrow_chunk)| {
                        let k0 = t * PACK_ROWS;
                        let kk = wrow_chunk.len();
                        buf.resize(kk.checked_mul(n).expect("qgemm Prep buffer overflow"), 0.0);
                        s.rows(k0, &mut buf);
                        for (dst, row) in wrow_chunk.iter_mut().zip(buf.chunks_exact(n)) {
                            *dst = abs_max(row, None);
                            for (a, &v) in acc.iter_mut().zip(row) {
                                *a = a.max(v.abs());
                            }
                        }
                        (acc, buf)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(|| vec![0f32; n], merge_max)
        } else {
            let mut acc = vec![0f32; n];
            let mut buf = Vec::new();
            for (t, wrow_chunk) in wrow.chunks_mut(PACK_ROWS).enumerate() {
                let k0 = t * PACK_ROWS;
                let kk = wrow_chunk.len();
                buf.resize(kk.checked_mul(n).expect("qgemm Prep buffer overflow"), 0.0);
                s.rows(k0, &mut buf);
                for (dst, row) in wrow_chunk.iter_mut().zip(buf.chunks_exact(n)) {
                    *dst = abs_max(row, None);
                    for (a, &v) in acc.iter_mut().zip(row) {
                        *a = a.max(v.abs());
                    }
                }
            }
            acc
        };
        #[cfg(target_family = "wasm")]
        let col_max = {
            let mut acc = vec![0f32; n];
            let mut buf = Vec::new();
            for (t, wrow_chunk) in wrow.chunks_mut(PACK_ROWS).enumerate() {
                let k0 = t * PACK_ROWS;
                let kk = wrow_chunk.len();
                buf.resize(kk.checked_mul(n).expect("qgemm Prep buffer overflow"), 0.0);
                s.rows(k0, &mut buf);
                for (dst, row) in wrow_chunk.iter_mut().zip(buf.chunks_exact(n)) {
                    *dst = abs_max(row, None);
                    for (a, &v) in acc.iter_mut().zip(row) {
                        *a = a.max(v.abs());
                    }
                }
            }
            acc
        };
        Prep { ws: col_max.iter().map(|&a| a / 127.0).collect(), wrow }
    }

    /// Heap bytes held.
    pub fn size(&self) -> usize {
        4 * (self.ws.len() + self.wrow.len())
    }
}

/// Per-channel smoothing factors (SmoothQuant, computed per call from activations):
/// `c[k] = max_r |x[r,k]|^alpha / max_j |W[k,j]|^(1 - alpha)` (`1.0` where either is `0`).
pub fn smooth_factors(x: &[f32], m: usize, k: usize, wrow: &[f32], alpha: f32) -> Vec<f32> {
    if m == 0 || k == 0 {
        return vec![1.0; k];
    }
    let mk = m.checked_mul(k).expect("smooth_factors: m * k overflow");
    assert!(x.len() >= mk, "smooth_factors: x slice too short");
    assert!(wrow.len() >= k, "smooth_factors: wrow slice too short");
    #[cfg(not(target_family = "wasm"))]
    let cm = if par_enabled() && m > 64 {
        use rayon::prelude::*;
        const ROWS_PER: usize = 64;
        x[..mk]
            .par_chunks(ROWS_PER * k)
            .fold(
                || vec![0f32; k],
                |mut acc, chunk| {
                    for row in chunk.chunks_exact(k) {
                        for (a, &v) in acc.iter_mut().zip(row) {
                            *a = a.max(v.abs());
                        }
                    }
                    acc
                },
            )
            .reduce(|| vec![0f32; k], merge_max)
    } else {
        let mut acc = vec![0f32; k];
        for row in x[..mk].chunks_exact(k) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a = a.max(v.abs());
            }
        }
        acc
    };
    #[cfg(target_family = "wasm")]
    let cm = {
        let mut acc = vec![0f32; k];
        for row in x[..mk].chunks_exact(k) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a = a.max(v.abs());
            }
        }
        acc
    };
    cm.iter()
        .zip(wrow)
        .map(|(&a, &w)| if a > 0.0 && w > 0.0 { (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-6, 1e6) } else { 1.0 })
        .collect()
}

/// Expands all rows of `s` into `out` (`k x n`) and returns its column int8 scales (as [`col_scales`]).
fn scaled_rows_and_scales<S: Source + ?Sized>(s: &S, out: &mut [f32]) -> Vec<f32> {
    let (k, n) = (s.k(), s.n());
    if k == 0 || n == 0 {
        return vec![0f32; n];
    }
    let kn = k.checked_mul(n).expect("scaled_rows_and_scales: k * n overflow");
    assert!(out.len() >= kn, "scaled_rows_and_scales: out slice too short");
    #[cfg(not(target_family = "wasm"))]
    let col_max = if par_enabled() && k > PACK_ROWS {
        use rayon::prelude::*;
        out[..kn]
            .par_chunks_mut(PACK_ROWS * n)
            .enumerate()
            .fold(
                || vec![0f32; n],
                |mut acc, (t, rows)| {
                    let k0 = t * PACK_ROWS;
                    s.rows(k0, rows);
                    for row in rows.chunks_exact(n) {
                        for (a, &v) in acc.iter_mut().zip(row) {
                            *a = a.max(v.abs());
                        }
                    }
                    acc
                },
            )
            .reduce(|| vec![0f32; n], merge_max)
    } else {
        s.rows(0, &mut out[..kn]);
        let mut acc = vec![0f32; n];
        for row in out[..kn].chunks_exact(n) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a = a.max(v.abs());
            }
        }
        acc
    };
    #[cfg(target_family = "wasm")]
    let col_max = {
        s.rows(0, &mut out[..kn]);
        let mut acc = vec![0f32; n];
        for row in out[..kn].chunks_exact(n) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a = a.max(v.abs());
            }
        }
        acc
    };
    col_max.iter().map(|&a| a / 127.0).collect()
}

/// Per-column int8 scales of `W`: `ws[j] = max_k |W[k,j]| / 127` (`0` for an all-zero column).
pub fn col_scales<S: Source + ?Sized>(s: &S) -> Vec<f32> {
    let (k, n) = (s.k(), s.n());
    if k == 0 || n == 0 {
        return vec![0f32; n];
    }
    let tasks = k.div_ceil(ROWS_PER_TASK);
    #[cfg(not(target_family = "wasm"))]
    let col_max = if par_enabled() && tasks > 1 {
        use rayon::prelude::*;
        (0..tasks)
            .into_par_iter()
            .fold(
                || (vec![0f32; n], Vec::<f32>::new()),
                |(mut acc, mut buf), t| {
                    let k0 = t * ROWS_PER_TASK;
                    let kk = ROWS_PER_TASK.min(k - k0);
                    buf.resize(kk.checked_mul(n).expect("col_scales: buffer overflow"), 0.0);
                    s.rows(k0, &mut buf);
                    for row in buf.chunks_exact(n) {
                        for (a, &v) in acc.iter_mut().zip(row) {
                            *a = a.max(v.abs());
                        }
                    }
                    (acc, buf)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(|| vec![0f32; n], merge_max)
    } else {
        let mut acc = vec![0f32; n];
        let mut buf = Vec::new();
        for t in 0..tasks {
            let k0 = t * ROWS_PER_TASK;
            let kk = ROWS_PER_TASK.min(k - k0);
            buf.resize(kk.checked_mul(n).expect("col_scales: buffer overflow"), 0.0);
            s.rows(k0, &mut buf);
            for row in buf.chunks_exact(n) {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a = a.max(v.abs());
                }
            }
        }
        acc
    };
    #[cfg(target_family = "wasm")]
    let col_max = {
        let mut acc = vec![0f32; n];
        let mut buf = Vec::new();
        for t in 0..tasks {
            let k0 = t * ROWS_PER_TASK;
            let kk = ROWS_PER_TASK.min(k - k0);
            buf.resize(kk.checked_mul(n).expect("col_scales: buffer overflow"), 0.0);
            s.rows(k0, &mut buf);
            for row in buf.chunks_exact(n) {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a = a.max(v.abs());
                }
            }
        }
        acc
    };
    col_max.iter().map(|&a| a / 127.0).collect()
}

#[inline(always)]
fn q8(v: f32) -> i8 {
    // Round half away from zero; `|v| <= 127` (plus rounding slack) by construction.
    v.round().clamp(-127.0, 127.0) as i8
}

/// Exact half-away-from-zero `f32 -> i32` rounding for values already clamped to `[-127.0, 127.0]`.
/// Bit-exact with scalar `v.round() as i32` for every `f32` in `[-127.0, 127.0]`.
///
/// # Safety
/// CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round_away_i32_avx2(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let sign = _mm256_and_ps(v, _mm256_set1_ps(-0.0));
    let half = _mm256_or_ps(sign, _mm256_set1_ps(f32::from_bits(0x3eff_ffff)));
    _mm256_cvttps_epi32(_mm256_add_ps(v, half))
}

/// Exact half-away-from-zero `f32 -> i32` rounding (4-wide SSE2) for values already clamped to `[-127.0, 127.0]`.
/// Bit-exact with scalar `v.round() as i32` for every `f32` in `[-127.0, 127.0]`.
///
/// # Safety
/// SSE2 is guaranteed on `x86_64`; inputs must be finite and clamped within `[-127.0, 127.0]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn round_away_i32_sse(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: SSE/SSE2 are baseline on x86_64; caller ensures `v` is finite and clamped in `[-127.0, 127.0]`.
    unsafe {
        let sign = _mm_and_ps(v, _mm_set1_ps(-0.0));
        let half = _mm_or_ps(sign, _mm_set1_ps(f32::from_bits(0x3eff_ffff)));
        _mm_cvttps_epi32(_mm_add_ps(v, half))
    }
}

/// 4 rows x 12 columns (row stride `ld`) scaled per column, rounded bit-exact with [`q8`], and transposed into
/// column-major 48 bytes (`col c`'s 4 rows at `c * 4..c * 4 + 4`).
///
/// # Safety
/// - CPU must support `avx2`.
/// - For each row `t in 0..4`, `src.add(t * ld)` must be readable for `NR` (12) `f32`s.
/// - `inv` must be readable for `NR` (12) `f32`s.
/// - `out` must be writable for `NR * 4` (48) `i8` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quant_4x12_avx2(src: *const f32, ld: usize, inv: *const f32, out: *mut i8) {
    use std::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    );
    // First 8 columns via AVX2 (two parallel 4x4 byte transposes in one `vpshufb`).
    // SAFETY: Caller guarantees `src + t * ld` (for `t < 4`) and `inv` are readable for 12 floats,
    // and `out` is writable for 48 bytes.
    unsafe {
        let lo = _mm256_set1_ps(-127.0);
        let hi = _mm256_set1_ps(127.0);
        let iv8 = _mm256_loadu_ps(inv);
        let q_row8 = |t: usize| -> __m256i {
            let x = _mm256_mul_ps(_mm256_loadu_ps(src.add(t * ld)), iv8);
            round_away_i32_avx2(_mm256_min_ps(hi, _mm256_max_ps(lo, x)))
        };
        let p01 = _mm256_packs_epi32(q_row8(0), q_row8(1));
        let p23 = _mm256_packs_epi32(q_row8(2), q_row8(3));
        let b8 = _mm256_shuffle_epi8(_mm256_packs_epi16(p01, p23), shuf);
        _mm256_storeu_si256(out.cast::<__m256i>(), b8);

        // Remaining 4 columns (`8..12`) via 128-bit SSE/SSSE3 (guaranteed under `avx2`).
        let lo4 = _mm_set1_ps(-127.0);
        let hi4 = _mm_set1_ps(127.0);
        let iv4 = _mm_loadu_ps(inv.add(8));
        let q_row4 = |t: usize| -> __m128i {
            let x = _mm_mul_ps(_mm_loadu_ps(src.add(t * ld + 8)), iv4);
            round_away_i32_sse(_mm_min_ps(hi4, _mm_max_ps(lo4, x)))
        };
        let s01 = _mm_packs_epi32(q_row4(0), q_row4(1));
        let s23 = _mm_packs_epi32(q_row4(2), q_row4(3));
        let b4 = _mm_shuffle_epi8(_mm_packs_epi16(s01, s23), _mm256_castsi256_si128(shuf));
        _mm_storeu_si128(out.add(32).cast::<__m128i>(), b4);
    }
}

/// Rows of `W` per task while packing it (multiple of 4: whole `k4` groups).
const PACK_ROWS: usize = 16;

/// Packed int8 `B`: `[n_panel][k4][NR][4]`, zero-padded (`k` to a multiple of 4, `n` to a multiple of `NR`).
pub fn pack_b<S: Source + ?Sized>(s: &S, ws: &[f32], out: &mut Vec<i8>) {
    let (k, n) = (s.k(), s.n());
    assert!(ws.len() >= n, "pack_b: ws length");
    let (k4, np) = (k.div_ceil(4), n.div_ceil(NR));
    out.clear();
    if k == 0 || n == 0 {
        return;
    }
    let total = np.checked_mul(k4).and_then(|v| v.checked_mul(NR * 4)).expect("pack_b: buffer size overflow");
    out.resize(total, 0);
    let inv: Vec<f32> = ws[..n].iter().map(|&w| if w > 0.0 { 1.0 / w } else { 0.0 }).collect();
    let dst = SendPtr(out.as_mut_ptr());
    par_for(k.div_ceil(PACK_ROWS), |t| {
        let k0 = t * PACK_ROWS;
        let kk = PACK_ROWS.min(k - k0);
        ROWBUF.with(|b| {
            let mut own = Vec::new();
            let mut guard = b.try_borrow_mut();
            let buf = match guard.as_deref_mut() {
                Ok(v) => v,
                Err(_) => &mut own,
            };
            // Rows of the last `k4` group past `k` must be zero.
            let len = kk.next_multiple_of(4).checked_mul(n).expect("pack_b: row buffer overflow");
            buf.clear();
            buf.resize(len, 0.0);
            s.rows(k0, &mut buf[..kk * n]);
            for (gi, rows4) in buf.chunks_exact(4 * n).enumerate() {
                // SAFETY: Group `g = k0 / 4 + gi` belongs exclusively to this task (disjoint row ranges).
                unsafe { pack_group(rows4, n, &inv, dst.get(), k0 / 4 + gi, k4, np) };
            }
        });
    });
}

/// Quantizes 4 rows of `W` (`rows4`: `4 x n` f32) into group `g` of every panel of packed `B` at `dst`.
///
/// # Safety
/// - `rows4.len() >= 4 * n` and `inv.len() >= n`.
/// - `dst` must point to a writable allocation of at least `np * k4 * NR * 4` bytes with
///   `np == n.div_ceil(NR)` and `g < k4`, and no other thread may access group `g`.
unsafe fn pack_group(rows4: &[f32], n: usize, inv: &[f32], dst: *mut i8, g: usize, k4: usize, np: usize) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    };
    for p in 0..np {
        let j0 = p * NR;
        let w = NR.min(n - j0);
        // SAFETY: `(p, g)` lies inside the `np x k4` panel grid of `dst`.
        let base = unsafe { dst.add((p * k4 + g) * NR * 4) };
        #[cfg(target_arch = "aarch64")]
        if w == NR {
            for c4 in 0..NR / 4 {
                let j = j0 + c4 * 4;
                // SAFETY: Columns `j..j+4 < n` in each of 4 rows; 16 bytes inside `(p, g)` block.
                unsafe { quant_4x4_neon(rows4.as_ptr().add(j), n, inv.as_ptr().add(j), base.add(c4 * 16)) };
            }
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if w == NR && has_avx2 {
            // SAFETY: `avx2` verified at runtime; `j0 + 12 <= n` in all 4 rows and `inv`; 48 bytes at `base`.
            unsafe { quant_4x12_avx2(rows4.as_ptr().add(j0), n, inv.as_ptr().add(j0), base) };
            continue;
        }
        for c in 0..w {
            for t in 0..4 {
                // SAFETY: `c < NR`, `t < 4`: inside the `(p, g)` block.
                unsafe { *base.add(c * 4 + t) = q8(rows4[t * n + j0 + c] * inv[j0 + c]) };
            }
        }
    }
}

/// 4 rows x 4 columns (row stride `ld`) scaled per column, rounded like [`q8`], stored column-major as 16 bytes
/// (column `c`'s 4 rows at `c*4..c*4+4`).
///
/// # Safety
/// - For each row `r in 0..4`, `src.add(r * ld)` must be readable for 4 `f32`s.
/// - `inv` must be readable for 4 `f32`s.
/// - `out` must be writable for 16 `i8` bytes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn quant_4x4_neon(src: *const f32, ld: usize, inv: *const f32, out: *mut i8) {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `src`, `inv`, and `out` satisfy all `# Safety` bounds.
    unsafe {
        let iv = vld1q_f32(inv);
        let (lo, hi) = (vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
        let q = |r: usize| vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(r * ld)), iv), lo), hi);
        let (r0, r1, r2, r3) = (q(0), q(1), q(2), q(3));
        let (t0, t1) = (vtrn1q_f32(r0, r1), vtrn2q_f32(r0, r1));
        let (t2, t3) = (vtrn1q_f32(r2, r3), vtrn2q_f32(r2, r3));
        let f = |a: float32x4_t| vreinterpretq_f64_f32(a);
        let c0 = vreinterpretq_f32_f64(vtrn1q_f64(f(t0), f(t2)));
        let c1 = vreinterpretq_f32_f64(vtrn1q_f64(f(t1), f(t3)));
        let c2 = vreinterpretq_f32_f64(vtrn2q_f64(f(t0), f(t2)));
        let c3 = vreinterpretq_f32_f64(vtrn2q_f64(f(t1), f(t3)));
        vst1q_s8(out, narrow4(c0, c1, c2, c3));
    }
}

/// Four `f32x4` (already within `+-127`) -> 16 int8, rounded half away from zero.
///
/// # Safety
/// Must be called on `aarch64` with NEON (baseline).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn narrow4(
    a: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
    c: std::arch::aarch64::float32x4_t,
    d: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::int8x16_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let ab = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(a)), vqmovn_s32(vcvtaq_s32_f32(b)));
        let cd = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(c)), vqmovn_s32(vcvtaq_s32_f32(d)));
        vcombine_s8(vqmovn_s16(ab), vqmovn_s16(cd))
    }
}

/// Pure AVX-512F `max |v[i] * c[i]|` (`c = 1` when `None`). Zero `avx512dq` instructions.
///
/// # Safety
/// CPU must support `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn abs_max_avx512(v: &[f32], c: Option<&[f32]>) -> f32 {
    use std::arch::x86_64::*;
    let sign = _mm512_set1_epi32(i32::MIN);
    let abs512 = |x: __m512| _mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(x)));
    let hmax512 = |x: __m512| -> f32 {
        let lo = _mm512_castps512_ps256(x);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)));
        let m8 = _mm256_max_ps(lo, hi);
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2)))
    };

    if let Some(c) = c {
        let n = v.len().min(c.len());
        let mut mv = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= v.len().min(c.len())`.
            let prod = unsafe { _mm512_mul_ps(_mm512_loadu_ps(v.as_ptr().add(i)), _mm512_loadu_ps(c.as_ptr().add(i))) };
            mv = _mm512_max_ps(mv, abs512(prod));
            i += 16;
        }
        let mut m = hmax512(mv);
        for (&a, &b) in v[i..n].iter().zip(&c[i..n]) {
            m = m.max((a * b).abs());
        }
        return m;
    }

    let n = v.len();
    let (mut m0, mut m1, mut m2, mut m3) =
        (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
    let mut i = 0;
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n == v.len()`.
        unsafe {
            let p = v.as_ptr().add(i);
            m0 = _mm512_max_ps(m0, abs512(_mm512_loadu_ps(p)));
            m1 = _mm512_max_ps(m1, abs512(_mm512_loadu_ps(p.add(16))));
            m2 = _mm512_max_ps(m2, abs512(_mm512_loadu_ps(p.add(32))));
            m3 = _mm512_max_ps(m3, abs512(_mm512_loadu_ps(p.add(48))));
        }
        i += 64;
    }
    let mut mv = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == v.len()`.
        mv = _mm512_max_ps(mv, abs512(unsafe { _mm512_loadu_ps(v.as_ptr().add(i)) }));
        i += 16;
    }
    let mut m = hmax512(mv);
    for &x in &v[i..] {
        m = m.max(x.abs());
    }
    m
}

/// AVX2 `max |v[i] * c[i]|` (`c = 1` when `None`).
///
/// # Safety
/// CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn abs_max_avx2(v: &[f32], c: Option<&[f32]>) -> f32 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let hmax256 = |x: __m256| -> f32 {
        let m4 = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2)))
    };

    if let Some(c) = c {
        let n = v.len().min(c.len());
        let mut mv = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= v.len().min(c.len())`.
            let prod = unsafe { _mm256_mul_ps(_mm256_loadu_ps(v.as_ptr().add(i)), _mm256_loadu_ps(c.as_ptr().add(i))) };
            mv = _mm256_max_ps(mv, _mm256_andnot_ps(sign, prod));
            i += 8;
        }
        let mut m = hmax256(mv);
        for (&a, &b) in v[i..n].iter().zip(&c[i..n]) {
            m = m.max((a * b).abs());
        }
        return m;
    }

    let n = v.len();
    let (mut m0, mut m1, mut m2, mut m3) =
        (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == v.len()`.
        unsafe {
            let p = v.as_ptr().add(i);
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign, _mm256_loadu_ps(p)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(8))));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(16))));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(24))));
        }
        i += 32;
    }
    let mut mv = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n == v.len()`.
        mv = _mm256_max_ps(mv, _mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(v.as_ptr().add(i)) }));
        i += 8;
    }
    let mut m = hmax256(mv);
    for &x in &v[i..] {
        m = m.max(x.abs());
    }
    m
}

/// `max |v[i] * c[i]|` (`c = 1` when `None`).
fn abs_max(v: &[f32], c: Option<&[f32]>) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        static CAPS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        let (has_avx512f, has_avx2) = *CAPS.get_or_init(|| {
            (std::arch::is_x86_feature_detected!("avx512f"), std::arch::is_x86_feature_detected!("avx2"))
        });
        if has_avx512f {
            // SAFETY: `avx512f` detected at runtime.
            return unsafe { abs_max_avx512(v, c) };
        }
        if has_avx2 {
            // SAFETY: `avx2` detected at runtime.
            return unsafe { abs_max_avx2(v, c) };
        }
    }
    if let Some(c) = c {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let ((va, ra), (ca, rc)) = (v.as_chunks::<4>(), c.as_chunks::<4>());
            // SAFETY: Each chunk holds 4 readable `f32`s.
            let mut m = unsafe {
                let mut m = vdupq_n_f32(0.0);
                for (a, b) in va.iter().zip(ca) {
                    m = vmaxq_f32(m, vabsq_f32(vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))));
                }
                vmaxvq_f32(m)
            };
            for (a, b) in ra.iter().zip(rc) {
                m = m.max((a * b).abs());
            }
            return m;
        }
        #[cfg(not(target_arch = "aarch64"))]
        return v.iter().zip(c).fold(0f32, |a, (x, y)| a.max((x * y).abs()));
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let (chunks, rest) = v.as_chunks::<16>();
        // SAFETY: Each chunk holds 16 readable `f32`s.
        let mut m = unsafe {
            let mut m = [vdupq_n_f32(0.0); 4];
            for c in chunks {
                let p = c.as_ptr();
                for (i, mi) in m.iter_mut().enumerate() {
                    *mi = vmaxq_f32(*mi, vabsq_f32(vld1q_f32(p.add(4 * i))));
                }
            }
            vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])))
        };
        for x in rest {
            m = m.max(x.abs());
        }
        m
    }
    #[cfg(not(target_arch = "aarch64"))]
    v.iter().fold(0f32, |a, x| a.max(x.abs()))
}

/// AVX2 activation panel quantizer for one full `MR = 8` panel when `k` is a multiple of 4.
/// Pairs rows `(0, 4)`, `(1, 5)`, `(2, 6)`, `(3, 7)` so in-lane `packs_epi32` + `packs_epi16` produces exact
/// `[r0, r1, r2, r3, r4, r5, r6, r7]` order in a single 32-byte store with zero cross-lane permutes.
///
/// # Safety
/// - CPU must support `avx2`.
/// - `x` must hold at least `(p * MR + MR) * k` floats, with `k == k4 * 4`.
/// - If `cinv` is `Some(c)`, `c.len() >= k`.
/// - `base` must be writable for `k4 * MR * 4` (`k4 * 32`) `i8` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_a_avx2(
    x: &[f32],
    p: usize,
    k: usize,
    k4: usize,
    cinv: Option<&[f32]>,
    inv: &[f32; MR],
    base: *mut i8,
) {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-127.0);
    let hi = _mm256_set1_ps(127.0);
    let iv = [
        _mm256_setr_ps(inv[0], inv[0], inv[0], inv[0], inv[4], inv[4], inv[4], inv[4]),
        _mm256_setr_ps(inv[1], inv[1], inv[1], inv[1], inv[5], inv[5], inv[5], inv[5]),
        _mm256_setr_ps(inv[2], inv[2], inv[2], inv[2], inv[6], inv[6], inv[6], inv[6]),
        _mm256_setr_ps(inv[3], inv[3], inv[3], inv[3], inv[7], inv[7], inv[7], inv[7]),
    ];
    // SAFETY: Caller guarantees `(p * MR + MR) * k <= x.len()`, `k == 4 * k4`, `cinv` length `>= k`, and `base` writable for `32 * k4` bytes.
    unsafe {
        let rp: [*const f32; MR] = std::array::from_fn(|r| x.as_ptr().add((p * MR + r) * k));
        match cinv {
            None => {
                for g in 0..k4 {
                    let qpair = |r: usize| -> __m256i {
                        let a_lo = _mm_loadu_ps(rp[r].add(4 * g));
                        let a_hi = _mm_loadu_ps(rp[r + 4].add(4 * g));
                        let v = _mm256_mul_ps(_mm256_set_m128(a_hi, a_lo), iv[r]);
                        round_away_i32_avx2(_mm256_min_ps(hi, _mm256_max_ps(lo, v)))
                    };
                    let p0 = _mm256_packs_epi32(qpair(0), qpair(1));
                    let p1 = _mm256_packs_epi32(qpair(2), qpair(3));
                    _mm256_storeu_si256(base.add(g * 32).cast::<__m256i>(), _mm256_packs_epi16(p0, p1));
                }
            }
            Some(c) => {
                for g in 0..k4 {
                    let c128 = _mm_loadu_ps(c.as_ptr().add(4 * g));
                    let cv = _mm256_set_m128(c128, c128);
                    let qpair = |r: usize| -> __m256i {
                        let a_lo = _mm_loadu_ps(rp[r].add(4 * g));
                        let a_hi = _mm_loadu_ps(rp[r + 4].add(4 * g));
                        let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_set_m128(a_hi, a_lo), cv), iv[r]);
                        round_away_i32_avx2(_mm256_min_ps(hi, _mm256_max_ps(lo, v)))
                    };
                    let p0 = _mm256_packs_epi32(qpair(0), qpair(1));
                    let p1 = _mm256_packs_epi32(qpair(2), qpair(3));
                    _mm256_storeu_si256(base.add(g * 32).cast::<__m256i>(), _mm256_packs_epi16(p0, p1));
                }
            }
        }
    }
}

/// Packed int8 `A`: `[m_panel][k4][MR][4]` (zero-padded), one scale per row in `xs`. With `cinv`, activations are
/// quantized as `x[r,k] * cinv[k]` (per-channel smoothing, see [`smooth_factors`]).
pub fn quantize_a(x: &[f32], m: usize, k: usize, cinv: Option<&[f32]>, out: &mut Vec<i8>, xs: &mut Vec<f32>) {
    let (k4, mp) = (k.div_ceil(4), m.div_ceil(MR));
    let a_len = mp.checked_mul(k4).and_then(|v| v.checked_mul(MR * 4)).expect("quantize_a: buffer size overflow");
    out.clear();
    out.resize(a_len, 0);
    xs.clear();
    xs.resize(m, 0.0);
    quantize_a_raw(x, m, k, cinv, SendPtr(out.as_mut_ptr()), SendPtr(xs.as_mut_ptr()));
}

/// [`quantize_a`] into caller-sized buffers: `dst` holds `m.div_ceil(MR) * k.div_ceil(4) * MR * 4` zeroed bytes,
/// `sp` holds `m` floats.
fn quantize_a_raw(x: &[f32], m: usize, k: usize, cinv: Option<&[f32]>, dst: SendPtr<i8>, sp: SendPtr<f32>) {
    assert_eq!(x.len(), m.checked_mul(k).expect("quantize_a_raw: m*k overflow"), "quantize_a_raw: x length");
    if let Some(c) = cinv {
        assert_eq!(c.len(), k, "quantize_a_raw: cinv length");
    }
    if m == 0 || k == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    };
    let (k4, mp) = (k.div_ceil(4), m.div_ceil(MR));
    let per = 2usize;
    par_for(mp.div_ceil(per), |t| {
        let (dst, sp) = (dst.get(), sp.get());
        for p in t * per..((t + 1) * per).min(mp) {
            let h = MR.min(m - p * MR);
            let mut inv = [0f32; MR];
            for (r, iv) in inv.iter_mut().enumerate().take(h) {
                let amax = abs_max(&x[(p * MR + r) * k..(p * MR + r + 1) * k], cinv);
                let (s, i) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (0.0, 0.0) };
                // SAFETY: Row `p * MR + r < m` is written exclusively by this task.
                unsafe { *sp.add(p * MR + r) = s };
                *iv = i;
            }
            // SAFETY: Panel `p`'s bytes belong exclusively to this task.
            let base = unsafe { dst.add(p * k4 * MR * 4) };
            #[cfg(target_arch = "aarch64")]
            if h == MR && k.is_multiple_of(4) {
                use std::arch::aarch64::*;
                // SAFETY: Rows `p*MR..p*MR+8 < m`, 4 floats at `4*g < k`; 32 bytes per group inside panel `p`.
                unsafe {
                    let (lo, hi) = (vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
                    let rp: [*const f32; MR] = std::array::from_fn(|r| x.as_ptr().add((p * MR + r) * k));
                    match cinv {
                        None => {
                            for g in 0..k4 {
                                let q = |r: usize| {
                                    vminq_f32(vmaxq_f32(vmulq_n_f32(vld1q_f32(rp[r].add(4 * g)), inv[r]), lo), hi)
                                };
                                vst1q_s8(base.add(g * 32), narrow4(q(0), q(1), q(2), q(3)));
                                vst1q_s8(base.add(g * 32 + 16), narrow4(q(4), q(5), q(6), q(7)));
                            }
                        }
                        Some(c) => {
                            for g in 0..k4 {
                                let cv = vld1q_f32(c.as_ptr().add(4 * g));
                                let q = |r: usize| {
                                    vminq_f32(
                                        vmaxq_f32(vmulq_n_f32(vmulq_f32(vld1q_f32(rp[r].add(4 * g)), cv), inv[r]), lo),
                                        hi,
                                    )
                                };
                                vst1q_s8(base.add(g * 32), narrow4(q(0), q(1), q(2), q(3)));
                                vst1q_s8(base.add(g * 32 + 16), narrow4(q(4), q(5), q(6), q(7)));
                            }
                        }
                    }
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if h == MR && k.is_multiple_of(4) && has_avx2 {
                // SAFETY: `avx2` verified at runtime; `h == MR`, `k == 4 * k4`, `base` holds panel `p`.
                unsafe { quantize_a_avx2(x, p, k, k4, cinv, &inv, base) };
                continue;
            }
            for r in 0..h {
                let row = &x[(p * MR + r) * k..(p * MR + r + 1) * k];
                for (kk, &v) in row.iter().enumerate() {
                    let v = cinv.map_or(v, |c| v * c[kk]);
                    // SAFETY: Inside panel `p` (`kk < k <= 4 * k4`, `r < MR`).
                    unsafe { *base.add((kk / 4) * MR * 4 + r * 4 + kk % 4) = q8(v * inv[r]) };
                }
            }
        }
    });
}

/// Int32 tile (`MR x NR`, row-major) -> `y` rows (`h x w` valid): `y = acc * xs[r] * ws[j] + b[j]`.
///
/// # Safety
/// For every `r in 0..h`, `y.add(r * ldy)` must be writable for `w` `f32` elements with no aliasing across rows
/// or threads; `xs.len() >= h`, `ws.len() >= w`, `w <= NR`, `h <= MR`, and `bias` (if `Some`) has length `>= w`.
#[inline(always)]
unsafe fn epilogue(
    acc: &[i32; MR * NR],
    xs: &[f32],
    ws: &[f32],
    bias: Option<&[f32]>,
    y: *mut f32,
    ldy: usize,
    h: usize,
    w: usize,
) {
    for r in 0..h {
        let s = xs[r];
        // SAFETY: Caller upholds tile origin, row stride, and non-aliasing invariants.
        let yr = unsafe { std::slice::from_raw_parts_mut(y.add(r * ldy), w) };
        let ar = &acc[r * NR..r * NR + w];
        match bias {
            Some(b) => {
                for j in 0..w {
                    yr[j] = ar[j] as f32 * (s * ws[j]) + b[j];
                }
            }
            None => {
                for j in 0..w {
                    yr[j] = ar[j] as f32 * (s * ws[j]);
                }
            }
        }
    }
}

/// 8x12 `sdot` micro-kernel (`MR=8`, `NR=12`, `k4` groups of 4 along `k`).
///
/// # Safety
/// - CPU must support `dotprod`.
/// - `a` must be readable for `k4 * MR * 4` bytes and `b` for `k4 * NR * 4` bytes.
/// - `k4` must be `< 32_768` to prevent `i32` overflow on worst-case `i8::MIN` inputs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn kernel_8x12_sdot(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; MR * NR]) {
    use std::arch::aarch64::*;
    // SAFETY: Caller upholds feature, buffer bounds, and `k4 < 32_768` invariants.
    unsafe {
        let z = vdupq_n_s32(0);
        let (mut c00, mut c01, mut c02, mut c10, mut c11, mut c12) = (z, z, z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c30, mut c31, mut c32) = (z, z, z, z, z, z);
        let (mut c40, mut c41, mut c42, mut c50, mut c51, mut c52) = (z, z, z, z, z, z);
        let (mut c60, mut c61, mut c62, mut c70, mut c71, mut c72) = (z, z, z, z, z, z);
        let (mut pa, mut pb) = (a, b);
        for _ in 0..k4 {
            let a0 = vld1q_s8(pa);
            let a1 = vld1q_s8(pa.add(16));
            let b0 = vld1q_s8(pb);
            let b1 = vld1q_s8(pb.add(16));
            let b2 = vld1q_s8(pb.add(32));
            c00 = vdotq_laneq_s32::<0>(c00, b0, a0);
            c01 = vdotq_laneq_s32::<0>(c01, b1, a0);
            c02 = vdotq_laneq_s32::<0>(c02, b2, a0);
            c10 = vdotq_laneq_s32::<1>(c10, b0, a0);
            c11 = vdotq_laneq_s32::<1>(c11, b1, a0);
            c12 = vdotq_laneq_s32::<1>(c12, b2, a0);
            c20 = vdotq_laneq_s32::<2>(c20, b0, a0);
            c21 = vdotq_laneq_s32::<2>(c21, b1, a0);
            c22 = vdotq_laneq_s32::<2>(c22, b2, a0);
            c30 = vdotq_laneq_s32::<3>(c30, b0, a0);
            c31 = vdotq_laneq_s32::<3>(c31, b1, a0);
            c32 = vdotq_laneq_s32::<3>(c32, b2, a0);
            c40 = vdotq_laneq_s32::<0>(c40, b0, a1);
            c41 = vdotq_laneq_s32::<0>(c41, b1, a1);
            c42 = vdotq_laneq_s32::<0>(c42, b2, a1);
            c50 = vdotq_laneq_s32::<1>(c50, b0, a1);
            c51 = vdotq_laneq_s32::<1>(c51, b1, a1);
            c52 = vdotq_laneq_s32::<1>(c52, b2, a1);
            c60 = vdotq_laneq_s32::<2>(c60, b0, a1);
            c61 = vdotq_laneq_s32::<2>(c61, b1, a1);
            c62 = vdotq_laneq_s32::<2>(c62, b2, a1);
            c70 = vdotq_laneq_s32::<3>(c70, b0, a1);
            c71 = vdotq_laneq_s32::<3>(c71, b1, a1);
            c72 = vdotq_laneq_s32::<3>(c72, b2, a1);
            pa = pa.add(MR * 4);
            pb = pb.add(NR * 4);
        }
        let o = out.as_mut_ptr();
        macro_rules! st {
            ($r:expr, $x0:ident, $x1:ident, $x2:ident) => {
                vst1q_s32(o.add($r * NR), $x0);
                vst1q_s32(o.add($r * NR + 4), $x1);
                vst1q_s32(o.add($r * NR + 8), $x2);
            };
        }
        st!(0, c00, c01, c02);
        st!(1, c10, c11, c12);
        st!(2, c20, c21, c22);
        st!(3, c30, c31, c32);
        st!(4, c40, c41, c42);
        st!(5, c50, c51, c52);
        st!(6, c60, c61, c62);
        st!(7, c70, c71, c72);
    }
}

/// Single-row (`m=1`) `sdot` GEMV kernel for one panel (`NR=12` output columns).
///
/// # Safety
/// - CPU must support `dotprod`.
/// - `a` must be readable for `k4 * MR * 4` bytes (row 0's 4 bytes per group are used).
/// - `b` must be readable for `k4 * NR * 4` bytes.
/// - `k4` must be `< 32_768`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn kernel_1x12_sdot(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; NR]) {
    use std::arch::aarch64::*;
    // SAFETY: Caller upholds feature, buffer bounds, and `k4 < 32_768` invariants.
    unsafe {
        let z = vdupq_n_s32(0);
        let (mut c0, mut c1, mut c2) = (z, z, z);
        let (mut pa, mut pb) = (a, b);
        for _ in 0..k4 {
            let a0 = vld1q_s8(pa);
            let b0 = vld1q_s8(pb);
            let b1 = vld1q_s8(pb.add(16));
            let b2 = vld1q_s8(pb.add(32));
            c0 = vdotq_laneq_s32::<0>(c0, b0, a0);
            c1 = vdotq_laneq_s32::<0>(c1, b1, a0);
            c2 = vdotq_laneq_s32::<0>(c2, b2, a0);
            pa = pa.add(MR * 4);
            pb = pb.add(NR * 4);
        }
        let o = out.as_mut_ptr();
        vst1q_s32(o, c0);
        vst1q_s32(o.add(4), c1);
        vst1q_s32(o.add(8), c2);
    }
}

/// Exact signed `i8 x i8 -> i32` AVX-512 VNNI micro-kernel for one `MR x NR` tile (`k4` groups of 4 along `k`).
/// Single pass over all 8 rows in ZMM registers via `u = a ^ 0x80` (`u = a + 128` in `0..=255`), masked 48-byte
/// `b` load (`0x0FFF`), `_mm512_dpbusd_epi32`, and exact `acc - (sum_b << 7)` bias correction.
///
/// # Safety
/// - CPU must support `avx512f`, `avx512bw`, `avx512vl`, and `avx512vnni`.
/// - `a` must be readable for `k4 * MR * 4` bytes.
/// - `b` must be readable for `k4 * NR * 4` bytes.
/// - `k4` must be `< 16_384` so the intermediate unsigned-x-signed `dpbusd` sum (`>= -130_560 * k4`) never
///   overflows `i32` even for adversarial `a = 127` (`u = 255`), `b = -128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_8x12_avx512_vnni(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; MR * NR]) {
    use std::arch::x86_64::*;
    debug_assert!(k4 < 16_384);
    const MASK12: __mmask16 = 0x0FFF;
    const SIGN_FLIP: i32 = 0x8080_8080_u32 as i32;
    // SAFETY: Caller upholds target feature, buffer length, and `k4 < 16_384` invariants.
    // Masked loads (`0x0FFF`) touch only 48 bytes (`NR * 4`) per group of `b`; masked stores (`0x0FFF`) write
    // only 12 `i32`s per row of `out`.
    unsafe {
        let z = _mm512_setzero_si512();
        let ones = _mm512_set1_epi8(1);
        let mut sum_b = z;
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
        let (mut pa, mut pb) = (a, b);
        for _ in 0..k4 {
            let bv = _mm512_maskz_loadu_epi32(MASK12, pb.cast::<i32>());
            sum_b = _mm512_dpbusd_epi32(sum_b, ones, bv);
            let u0 = _mm512_set1_epi32((pa as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u1 = _mm512_set1_epi32((pa.add(4) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u2 = _mm512_set1_epi32((pa.add(8) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u3 = _mm512_set1_epi32((pa.add(12) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u4 = _mm512_set1_epi32((pa.add(16) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u5 = _mm512_set1_epi32((pa.add(20) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u6 = _mm512_set1_epi32((pa.add(24) as *const i32).read_unaligned() ^ SIGN_FLIP);
            let u7 = _mm512_set1_epi32((pa.add(28) as *const i32).read_unaligned() ^ SIGN_FLIP);
            c0 = _mm512_dpbusd_epi32(c0, u0, bv);
            c1 = _mm512_dpbusd_epi32(c1, u1, bv);
            c2 = _mm512_dpbusd_epi32(c2, u2, bv);
            c3 = _mm512_dpbusd_epi32(c3, u3, bv);
            c4 = _mm512_dpbusd_epi32(c4, u4, bv);
            c5 = _mm512_dpbusd_epi32(c5, u5, bv);
            c6 = _mm512_dpbusd_epi32(c6, u6, bv);
            c7 = _mm512_dpbusd_epi32(c7, u7, bv);
            pa = pa.add(MR * 4);
            pb = pb.add(NR * 4);
        }
        let corr = _mm512_slli_epi32::<7>(sum_b);
        let o = out.as_mut_ptr();
        _mm512_mask_storeu_epi32(o, MASK12, _mm512_sub_epi32(c0, corr));
        _mm512_mask_storeu_epi32(o.add(NR), MASK12, _mm512_sub_epi32(c1, corr));
        _mm512_mask_storeu_epi32(o.add(2 * NR), MASK12, _mm512_sub_epi32(c2, corr));
        _mm512_mask_storeu_epi32(o.add(3 * NR), MASK12, _mm512_sub_epi32(c3, corr));
        _mm512_mask_storeu_epi32(o.add(4 * NR), MASK12, _mm512_sub_epi32(c4, corr));
        _mm512_mask_storeu_epi32(o.add(5 * NR), MASK12, _mm512_sub_epi32(c5, corr));
        _mm512_mask_storeu_epi32(o.add(6 * NR), MASK12, _mm512_sub_epi32(c6, corr));
        _mm512_mask_storeu_epi32(o.add(7 * NR), MASK12, _mm512_sub_epi32(c7, corr));
    }
}

/// Single-row (`m=1`) exact signed `i8 x i8 -> i32` AVX-512 VNNI GEMV kernel for one panel (`NR=12` columns).
///
/// # Safety
/// - CPU must support `avx512f`, `avx512bw`, `avx512vl`, and `avx512vnni`.
/// - `a` must be readable for `k4 * MR * 4` bytes.
/// - `b` must be readable for `k4 * NR * 4` bytes.
/// - `k4` must be `< 16_384` (prevents intermediate `i32` overflow on worst-case `a = 127, b = -128`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_1x12_avx512_vnni(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; NR]) {
    use std::arch::x86_64::*;
    debug_assert!(k4 < 16_384);
    const MASK12: __mmask16 = 0x0FFF;
    const SIGN_FLIP: i32 = 0x8080_8080_u32 as i32;
    // SAFETY: Caller upholds target feature, buffer length, and `k4 < 16_384` invariants.
    unsafe {
        let mut c0 = _mm512_setzero_si512();
        let mut sum_b = _mm512_setzero_si512();
        let ones = _mm512_set1_epi8(1);
        let (mut pa, mut pb) = (a, b);
        for _ in 0..k4 {
            let bv = _mm512_maskz_loadu_epi32(MASK12, pb.cast::<i32>());
            sum_b = _mm512_dpbusd_epi32(sum_b, ones, bv);
            let u0 = _mm512_set1_epi32((pa as *const i32).read_unaligned() ^ SIGN_FLIP);
            c0 = _mm512_dpbusd_epi32(c0, u0, bv);
            pa = pa.add(MR * 4);
            pb = pb.add(NR * 4);
        }
        let corr = _mm512_slli_epi32::<7>(sum_b);
        _mm512_mask_storeu_epi32(out.as_mut_ptr(), MASK12, _mm512_sub_epi32(c0, corr));
    }
}

/// Exact signed `i8 x i8 -> i32` AVX2 kernel for one `MR x NR` tile (`k4` groups of 4 along `k`).
/// Processes 2 rows per pass (6 YMM accumulators) and uses `cvtepi8_epi16` + `madd_epi16` so every `i8` value
/// in `-128..=127` is exact without saturation.
///
/// # Safety
/// - CPU must support `avx2`.
/// - `a` must be readable for `k4 * MR * 4` bytes.
/// - `b` must be readable for `k4 * NR * 4` bytes.
/// - `k4` must be `< 32_768` so final `i32` sums (`<= 65_536 * k4`) never overflow even for `-128 * -128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_8x12_avx2(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; MR * NR]) {
    use std::arch::x86_64::*;
    debug_assert!(k4 < 32_768);
    // SAFETY: Caller upholds target feature, buffer length, and `k4 < 32_768` invariants.
    unsafe {
        let store_row = |dst: *mut i32, c0: __m256i, c1: __m256i, c2: __m256i| {
            let h01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(c0, c1));
            _mm256_storeu_si256(dst as *mut __m256i, h01);
            let h2 = _mm_hadd_epi32(_mm256_castsi256_si128(c2), _mm256_extracti128_si256::<1>(c2));
            _mm_storeu_si128(dst.add(8) as *mut __m128i, h2);
        };
        let o = out.as_mut_ptr();
        let mut r0 = 0usize;
        while r0 < MR {
            let z = _mm256_setzero_si256();
            let (mut c00, mut c01, mut c02) = (z, z, z);
            let (mut c10, mut c11, mut c12) = (z, z, z);
            let (mut pa, mut pb) = (a.add(r0 * 4), b);
            for _ in 0..k4 {
                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb as *const __m128i));
                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(16) as *const __m128i));
                let b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(32) as *const __m128i));
                let av0 = _mm256_cvtepi8_epi16(_mm_set1_epi32((pa as *const i32).read_unaligned()));
                c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(b0, av0));
                c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(b1, av0));
                c02 = _mm256_add_epi32(c02, _mm256_madd_epi16(b2, av0));
                let av1 = _mm256_cvtepi8_epi16(_mm_set1_epi32((pa.add(4) as *const i32).read_unaligned()));
                c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(b0, av1));
                c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(b1, av1));
                c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(b2, av1));
                pa = pa.add(MR * 4);
                pb = pb.add(NR * 4);
            }
            store_row(o.add(r0 * NR), c00, c01, c02);
            store_row(o.add((r0 + 1) * NR), c10, c11, c12);
            r0 += 2;
        }
    }
}

/// Single-row (`m=1`) exact signed `i8 x i8 -> i32` AVX2 GEMV kernel for one panel (`NR=12` columns).
///
/// # Safety
/// - CPU must support `avx2`.
/// - `a` must be readable for `k4 * MR * 4` bytes (row 0 read as unaligned `i32` per group).
/// - `b` must be readable for `k4 * NR * 4` bytes.
/// - `k4` must be `< 32_768`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_1x12_avx2(k4: usize, a: *const i8, b: *const i8, out: &mut [i32; NR]) {
    use std::arch::x86_64::*;
    debug_assert!(k4 < 32_768);
    // SAFETY: Caller upholds target feature, buffer length, and `k4 < 32_768` invariants.
    unsafe {
        let mut c0 = _mm256_setzero_si256();
        let mut c1 = _mm256_setzero_si256();
        let mut c2 = _mm256_setzero_si256();
        let (mut pa, mut pb) = (a, b);
        for _ in 0..k4 {
            let aw = (pa as *const i32).read_unaligned();
            let av = _mm256_cvtepi8_epi16(_mm_set1_epi32(aw));
            let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb as *const __m128i));
            let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(16) as *const __m128i));
            let b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(32) as *const __m128i));
            c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(b0, av));
            c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(b1, av));
            c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(b2, av));
            pa = pa.add(MR * 4);
            pb = pb.add(NR * 4);
        }
        let o = out.as_mut_ptr();
        let h01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(c0, c1));
        _mm256_storeu_si256(o as *mut __m256i, h01);
        let h2 = _mm_hadd_epi32(_mm256_castsi256_si128(c2), _mm256_extracti128_si256::<1>(c2));
        _mm_storeu_si128(o.add(8) as *mut __m128i, h2);
    }
}

/// Portable single-row (`m=1`) kernel matching `kernel_1x12_sdot` / `kernel_1x12_avx2` / `kernel_1x12_avx512_vnni`.
/// Accumulates in `i64` to remain overflow-safe even when `k4 >= 32_768`.
fn kernel_1x12_ref(k4: usize, a: &[i8], b: &[i8], out: &mut [i32; NR]) {
    let mut acc = [0i64; NR];
    for g in 0..k4 {
        let ao = g * MR * 4;
        let bo = g * NR * 4;
        let a0 = a[ao] as i64;
        let a1 = a[ao + 1] as i64;
        let a2 = a[ao + 2] as i64;
        let a3 = a[ao + 3] as i64;
        for c in 0..NR {
            let bc = bo + c * 4;
            acc[c] += a0 * b[bc] as i64 + a1 * b[bc + 1] as i64 + a2 * b[bc + 2] as i64 + a3 * b[bc + 3] as i64;
        }
    }
    for (o, &s) in out.iter_mut().zip(&acc) {
        *o = s as i32;
    }
}

/// Portable 8x12 kernel with the exact same integer result (tests, fallback for large `k4` or `BURN_FAST_QGEMM=ref`).
/// Accumulates in `i64` to remain overflow-safe even when `k4 >= 32_768`.
fn kernel_8x12_ref(k4: usize, a: &[i8], b: &[i8], out: &mut [i32; MR * NR]) {
    let mut acc = [0i64; MR * NR];
    for g in 0..k4 {
        for r in 0..MR {
            let ao = g * MR * 4 + r * 4;
            let a0 = a[ao] as i64;
            let a1 = a[ao + 1] as i64;
            let a2 = a[ao + 2] as i64;
            let a3 = a[ao + 3] as i64;
            for c in 0..NR {
                let bc = g * NR * 4 + c * 4;
                acc[r * NR + c] +=
                    a0 * b[bc] as i64 + a1 * b[bc + 1] as i64 + a2 * b[bc + 2] as i64 + a3 * b[bc + 3] as i64;
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(&acc) {
        *o = s as i32;
    }
}

#[inline(always)]
fn dispatch_1x12(k4: usize, ap: &[i8], bp: &[i8], acc: &mut [i32; NR], use_fast: bool) {
    if !use_fast {
        kernel_1x12_ref(k4, ap, bp, acc);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if selected_kernel() == Kernel::Sdot && k4 < 32_768 {
        // SAFETY: `Kernel::Sdot` verified `dotprod`; `ap`/`bp` hold `k4 * MR * 4` / `k4 * NR * 4` bytes; `k4 < 32_768`.
        unsafe { kernel_1x12_sdot(k4, ap.as_ptr(), bp.as_ptr(), acc) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match selected_kernel() {
        Kernel::Avx512Vnni if k4 < 16_384 => {
            // SAFETY: `Kernel::Avx512Vnni` verified `avx512{f,bw,vl,vnni}`; `ap`/`bp` sized for `k4`; `k4 < 16_384`.
            unsafe { kernel_1x12_avx512_vnni(k4, ap.as_ptr(), bp.as_ptr(), acc) };
            return;
        }
        Kernel::Avx512Vnni | Kernel::Avx2 if k4 < 32_768 => {
            // SAFETY: `avx2` verified; `ap`/`bp` sized for `k4`; `k4 < 32_768`.
            unsafe { kernel_1x12_avx2(k4, ap.as_ptr(), bp.as_ptr(), acc) };
            return;
        }
        _ => {}
    }
    kernel_1x12_ref(k4, ap, bp, acc);
}

#[inline(always)]
fn dispatch_8x12(k4: usize, ap: &[i8], bp: &[i8], acc: &mut [i32; MR * NR], use_fast: bool) {
    if !use_fast {
        kernel_8x12_ref(k4, ap, bp, acc);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if selected_kernel() == Kernel::Sdot && k4 < 32_768 {
        // SAFETY: `Kernel::Sdot` verified `dotprod`; `ap`/`bp` hold `k4 * MR * 4` / `k4 * NR * 4` bytes; `k4 < 32_768`.
        unsafe { kernel_8x12_sdot(k4, ap.as_ptr(), bp.as_ptr(), acc) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match selected_kernel() {
        Kernel::Avx512Vnni if k4 < 16_384 => {
            // SAFETY: `Kernel::Avx512Vnni` verified `avx512{f,bw,vl,vnni}`; `ap`/`bp` sized for `k4`; `k4 < 16_384`.
            unsafe { kernel_8x12_avx512_vnni(k4, ap.as_ptr(), bp.as_ptr(), acc) };
            return;
        }
        Kernel::Avx512Vnni | Kernel::Avx2 if k4 < 32_768 => {
            // SAFETY: `avx2` verified; `ap`/`bp` sized for `k4`; `k4 < 32_768`.
            unsafe { kernel_8x12_avx2(k4, ap.as_ptr(), bp.as_ptr(), acc) };
            return;
        }
        _ => {}
    }
    kernel_8x12_ref(k4, ap, bp, acc);
}

/// `y (m x n, row-major) = dequant(A) dequant(B) + bias` from packed operands ([`quantize_a`], [`pack_b`]).
/// `use_sdot` must only be true when [`available`].
pub fn gemm_packed(
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    xs: &[f32],
    b: &[i8],
    ws: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    use_sdot: bool,
) {
    let mn = m.checked_mul(n).expect("gemm_packed: m*n overflow");
    assert!(y.len() >= mn && xs.len() >= m && ws.len() >= n);
    assert!(bias.is_none_or(|b| b.len() >= n), "gemm_packed: bias length");
    assert!(!use_sdot || available(), "qgemm: hardware INT8 kernel not available on this CPU");
    if m == 0 || n == 0 {
        return;
    }
    let (k4, mp, np) = (k.div_ceil(4), m.div_ceil(MR), n.div_ceil(NR));
    let a_need = mp.checked_mul(k4).and_then(|v| v.checked_mul(MR * 4)).expect("gemm_packed: a size overflow");
    let b_need = np.checked_mul(k4).and_then(|v| v.checked_mul(NR * 4)).expect("gemm_packed: b size overflow");
    assert!(a.len() >= a_need && b.len() >= b_need);
    if m == 1 {
        let xs0 = xs[0];
        let ap = &a[..k4 * MR * 4];
        let panel_bytes = k4 * NR * 4;
        let run_strip = |p0: usize, y_strip: &mut [f32]| {
            let mut acc1 = [0i32; NR];
            for (dp, yc) in y_strip.chunks_mut(NR).enumerate() {
                let p = p0 + dp;
                let bp = &b[p * panel_bytes..(p + 1) * panel_bytes];
                let j0 = p * NR;
                let w = yc.len();
                dispatch_1x12(k4, ap, bp, &mut acc1, use_sdot);
                match bias {
                    Some(bv) => {
                        for j in 0..w {
                            yc[j] = acc1[j] as f32 * (xs0 * ws[j0 + j]) + bv[j0 + j];
                        }
                    }
                    None => {
                        for j in 0..w {
                            yc[j] = acc1[j] as f32 * (xs0 * ws[j0 + j]);
                        }
                    }
                }
            }
        };
        #[cfg(not(target_family = "wasm"))]
        {
            let (_, task_np) = task_tiles();
            if par_enabled() && n.saturating_mul(k) >= 65_536 && np > task_np {
                use rayon::prelude::*;
                let chunk_cols = task_np.checked_mul(NR).expect("gemm_packed: chunk_cols overflow");
                y[..n]
                    .par_chunks_mut(chunk_cols)
                    .enumerate()
                    .for_each(|(ti, y_strip)| run_strip(ti * task_np, y_strip));
                return;
            }
        }
        run_strip(0, &mut y[..n]);
        return;
    }
    let (task_mp, task_np) = task_tiles();
    let (tm, tn) = (mp.div_ceil(task_mp), np.div_ceil(task_np));
    let yp = SendPtr(y.as_mut_ptr());
    par_for(tm * tn, |t| {
        let (ti, tj) = (t % tm, t / tm);
        let mut acc = [0i32; MR * NR];
        let mut tile = [0f32; MR * NR];
        for p in tj * task_np..((tj + 1) * task_np).min(np) {
            let bp = &b[p * k4 * NR * 4..(p + 1) * k4 * NR * 4];
            let j0 = p * NR;
            let w = NR.min(n - j0);
            for q in ti * task_mp..((ti + 1) * task_mp).min(mp) {
                let ap = &a[q * k4 * MR * 4..(q + 1) * k4 * MR * 4];
                dispatch_8x12(k4, ap, bp, &mut acc, use_sdot);
                let r0 = q * MR;
                let h = MR.min(m - r0);
                let bias = bias.map(|b| &b[j0..j0 + w]);
                if w == NR {
                    // SAFETY: Rows `r0..r0+h`, cols `j0..j0+NR` lie inside `y`; tasks write disjoint tiles.
                    unsafe {
                        epilogue(&acc, &xs[r0..r0 + h], &ws[j0..j0 + w], bias, yp.get().add(r0 * n + j0), n, h, w);
                    }
                } else {
                    // SAFETY: `tile` is a private `MR * NR` stack array, `h <= MR`, `w <= NR`.
                    unsafe { epilogue(&acc, &xs[r0..r0 + h], &ws[j0..j0 + w], bias, tile.as_mut_ptr(), NR, h, w) };
                    for r in 0..h {
                        // SAFETY: Rows `r0+r`, cols `j0..j0+w` lie inside `y`; disjoint across tasks.
                        unsafe {
                            std::ptr::copy_nonoverlapping(tile.as_ptr().add(r * NR), yp.get().add((r0 + r) * n + j0), w)
                        };
                    }
                }
            }
        }
    });
}

thread_local! {
    /// The smoothed weight `c W` (`k x n` f32) of the smoothing path, reused across calls on this thread.
    static WSCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Weight rows expanded to f32 by one [`pack_b`] task (`PACK_ROWS x n`), reused across calls.
    static ROWBUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Per-call scratch of the calling thread: `(packed A, row scales, packed B)`.
    static SCRATCH: RefCell<(Vec<i8>, Vec<f32>, Vec<i8>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// `y (m x n) = x (m x k) W + bias` through the int8 path; `prep` from [`Prep::new`] of the same weight. With
/// `smooth = Some(alpha)`, activation channels are smoothed first ([`smooth_factors`]).
pub fn linear<S: Source + ?Sized>(
    x: &[f32],
    m: usize,
    s: &S,
    prep: &Prep,
    smooth: Option<f32>,
    bias: Option<&[f32]>,
    y: &mut [f32],
    use_sdot: bool,
) {
    let (k, n) = (s.k(), s.n());
    let mk = m.checked_mul(k).expect("qgemm::linear: m*k overflow");
    let mn = m.checked_mul(n).expect("qgemm::linear: m*n overflow");
    let kn = k.checked_mul(n).expect("qgemm::linear: k*n overflow");
    assert_eq!(x.len(), mk, "qgemm::linear: x length");
    assert!(y.len() >= mn, "qgemm::linear: y length");
    let mut run = |sc: &mut (Vec<i8>, Vec<f32>, Vec<i8>)| {
        let (qa, xs, qb) = sc;
        match smooth {
            None => {
                pack_b(s, &prep.ws, qb);
                quantize_a(x, m, k, None, qa, xs);
                gemm_packed(m, n, k, qa, xs, qb, &prep.ws, bias, y, use_sdot);
            }
            Some(alpha) => {
                let c = smooth_factors(x, m, k, &prep.wrow, alpha);
                let cinv: Vec<f32> = c.iter().map(|v| 1.0 / v).collect();
                WSCRATCH.with(|wb| {
                    let mut own = Vec::new();
                    let mut guard = wb.try_borrow_mut();
                    let wsc = match guard.as_deref_mut() {
                        Ok(v) => v,
                        Err(_) => &mut own,
                    };
                    wsc.resize(kn, 0.0);
                    let ws = scaled_rows_and_scales(&Scaled { s, c: &c }, wsc);
                    pack_b(&Dense { w: &wsc[..kn], k, n }, &ws, qb);
                    quantize_a(x, m, k, Some(&cinv), qa, xs);
                    gemm_packed(m, n, k, qa, xs, qb, &ws, bias, y, use_sdot);
                });
            }
        }
    };
    SCRATCH.with(|c| match c.try_borrow_mut() {
        Ok(mut sc) => run(&mut sc),
        Err(_) => run(&mut (Vec::new(), Vec::new(), Vec::new())),
    });
}

/// A weight quantized to int8 and packed once ([`pack_b`] layout), kept resident (`BURN_FAST_W8`, see
/// [`crate::fast::Ctx::set_w8`]). `per_tensor` uses one symmetric scale `max |W| / 127`; otherwise one scale per
/// output column ([`col_scales`]). Activations stay dynamic `i8`, one scale per row ([`quantize_a`]).
pub struct Static {
    pub qb: Vec<i8>,
    pub ws: Vec<f32>,
    pub k: usize,
    pub n: usize,
    /// Static smoothing ([`Static::smoothed`]): activations are quantized as `x[r,k] * cinv[k]`.
    pub cinv: Option<Vec<f32>>,
}

impl Static {
    pub fn new<S: Source + ?Sized>(s: &S, per_tensor: bool) -> Self {
        let (k, n) = (s.k(), s.n());
        let mut ws = col_scales(s);
        if per_tensor {
            let m = ws.iter().fold(0f32, |a, &v| a.max(v));
            ws.iter_mut().for_each(|v| *v = m);
        }
        let mut qb = Vec::new();
        pack_b(s, &ws, &mut qb);
        qb.shrink_to_fit();
        Static { qb, ws, k, n, cinv: None }
    }

    /// Builds a packed static weight directly from the transpose of a rank-2 [`crate::pack8::PackedQ8`]
    /// tensor (`p.dims = [n, k]`) without allocating an intermediate f32 copy or transposed matrix.
    ///
    /// Parallelizes across disjoint `NR`-column panels via Rayon on native targets while producing bit-identical
    /// `qb` and `ws` to transposing `p.to_vec()` into `[k, n]` and calling `Static::new(&Dense { ... }, false)`.
    #[cfg(feature = "burn")]
    pub fn from_transposed_q8(p: &crate::pack8::PackedQ8) -> Self {
        assert_eq!(p.dims.len(), 2, "Static::from_transposed_q8: expected rank-2 PackedQ8");
        let (n, k) = (p.dims[0], p.dims[1]);
        if k == 0 || n == 0 {
            return Static { qb: Vec::new(), ws: vec![0f32; n], k, n, cinv: None };
        }
        let (k4, np) = (k.div_ceil(4), n.div_ceil(NR));
        let panel_bytes = k4.checked_mul(NR * 4).expect("Static::from_transposed_q8: panel size overflow");
        let qb_len = np.checked_mul(panel_bytes).expect("Static::from_transposed_q8: buffer size overflow");
        let mut ws = vec![0f32; n];
        let mut qb = vec![0i8; qb_len];

        let fill_panel = |panel: usize, ws_panel: &mut [f32], qb_panel: &mut [i8], row: &mut [f32]| {
            let j0 = panel * NR;
            for (col, ws_slot) in ws_panel.iter_mut().enumerate() {
                let v = j0 + col;
                p.dequantize_range(v * k, row);
                assert!(row.iter().all(|x| x.is_finite()), "Static::from_transposed_q8: non-finite weight");
                let amax = abs_max(row, None);
                let sc = amax / 127.0;
                *ws_slot = sc;
                if sc > 0.0 {
                    let inv = 1.0 / sc;
                    if inv.is_finite() {
                        let cbase = col * 4;
                        for (e, &val) in row.iter().enumerate() {
                            qb_panel[cbase + (e / 4) * NR * 4 + (e % 4)] = q8(val * inv);
                        }
                    }
                }
            }
        };

        #[cfg(not(target_family = "wasm"))]
        if par_enabled() && np > 1 && n.saturating_mul(k) >= 16_384 {
            use rayon::prelude::*;
            ws.par_chunks_mut(NR)
                .zip(qb.par_chunks_exact_mut(panel_bytes))
                .enumerate()
                .for_each_init(|| vec![0f32; k], |row, (panel, (ws_p, qb_p))| fill_panel(panel, ws_p, qb_p, row));
            qb.shrink_to_fit();
            return Static { qb, ws, k, n, cinv: None };
        }

        let mut row = vec![0f32; k];
        for (panel, (ws_p, qb_p)) in ws.chunks_mut(NR).zip(qb.chunks_exact_mut(panel_bytes)).enumerate() {
            fill_panel(panel, ws_p, qb_p, &mut row);
        }
        qb.shrink_to_fit();
        Static { qb, ws, k, n, cinv: None }
    }

    /// Builds a pre-packed [`Static`] weight directly from a row-major `k x n` signed int8 matrix `q`
    /// and per-column scales `ws` (`n`) without dequantizing or re-quantizing.
    ///
    /// Packs `q[k, n]` into `[n_panel][k4][NR][4]` (zero-padded to multiples of 4 along `k` and [`NR`]
    /// along `n`) and keeps `ws` verbatim.
    pub fn from_row_major_i8(q: &[i8], ws: Vec<f32>, k: usize, n: usize) -> Self {
        assert!(k > 0 && n > 0, "Static::from_row_major_i8: k and n must be non-zero");
        assert_eq!(Some(q.len()), k.checked_mul(n), "Static::from_row_major_i8: q length mismatch or k*n overflow");
        assert_eq!(ws.len(), n, "Static::from_row_major_i8: ws length mismatch");
        let (k4, np) = (k.div_ceil(4), n.div_ceil(NR));
        assert!(
            np.checked_mul(k4).and_then(|v| v.checked_mul(NR * 4)).is_some(),
            "Static::from_row_major_i8: packed buffer size overflow"
        );
        let mut qb = vec![0i8; np * k4 * NR * 4];
        for p in 0..np {
            let j0 = p * NR;
            let w = NR.min(n - j0);
            let pbase = p * k4 * NR * 4;
            for g in 0..k4 {
                let k0 = g * 4;
                let kh = 4.min(k - k0);
                let gbase = pbase + g * NR * 4;
                for t in 0..kh {
                    let row = &q[(k0 + t) * n + j0..(k0 + t) * n + j0 + w];
                    for (c, &val) in row.iter().enumerate() {
                        qb[gbase + c * 4 + t] = val;
                    }
                }
            }
        }
        qb.shrink_to_fit();
        Static { qb, ws, k, n, cinv: None }
    }

    /// Per-column static weight with fixed (calibrated) smoothing factors `c` (`k`).
    pub fn smoothed<S: Source + ?Sized>(s: &S, c: &[f32]) -> Self {
        assert_eq!(c.len(), s.k(), "Static::smoothed: smoothing factor length mismatch");
        let mut st = Self::new(&Scaled { s, c }, false);
        st.cinv = Some(c.iter().map(|v| 1.0 / v).collect());
        st
    }

    /// Fixed smoothing factors from calibrated activation channel maxima `amax` and row maxima of `W` ([`Prep::wrow`]).
    pub fn factors(amax: &[f32], wrow: &[f32], alpha: f32) -> Vec<f32> {
        amax.iter()
            .zip(wrow)
            .map(
                |(&a, &w)| {
                    if a > 0.0 && w > 0.0 { (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-6, 1e6) } else { 1.0 }
                },
            )
            .collect()
    }

    /// Heap bytes held.
    pub fn size(&self) -> usize {
        self.qb.len() + 4 * self.ws.len()
    }
}

/// `y (m x n) = x (m x k) W + bias` with a pre-packed int8 weight ([`Static`]).
pub fn linear_static(x: &[f32], m: usize, w: &Static, bias: Option<&[f32]>, y: &mut [f32], use_sdot: bool) {
    let mk = m.checked_mul(w.k).expect("qgemm::linear_static: m*k overflow");
    let mn = m.checked_mul(w.n).expect("qgemm::linear_static: m*n overflow");
    assert_eq!(x.len(), mk, "qgemm::linear_static: x length");
    assert!(y.len() >= mn, "qgemm::linear_static: y length");
    let mut run = |sc: &mut (Vec<i8>, Vec<f32>, Vec<i8>)| {
        let (qa, xs, _) = sc;
        quantize_a(x, m, w.k, w.cinv.as_deref(), qa, xs);
        gemm_packed(m, w.n, w.k, qa, xs, &w.qb, &w.ws, bias, y, use_sdot);
    };
    SCRATCH.with(|c| match c.try_borrow_mut() {
        Ok(mut sc) => run(&mut sc),
        Err(_) => run(&mut (Vec::new(), Vec::new(), Vec::new())),
    });
}

/// Like [`linear_static`], but runs strictly on the calling thread without Rayon dispatch.
pub fn linear_static_serial(x: &[f32], m: usize, w: &Static, bias: Option<&[f32]>, y: &mut [f32], use_sdot: bool) {
    with_parallel(false, || linear_static(x, m, w, bias, y, use_sdot));
}

/// Per-column int8 scales of a dense row-major `(k x n)` matrix (serial; attention operands are small).
fn dense_col_scales(b: &[f32], k: usize, n: usize, out: &mut Vec<f32>) {
    out.clear();
    out.resize(n, 0.0);
    for row in b[..k * n].chunks_exact(n) {
        for (a, &v) in out.iter_mut().zip(row) {
            *a = a.max(v.abs());
        }
    }
    out.iter_mut().for_each(|a| *a /= 127.0);
}

/// Per-call scratch of [`bmm`]: `(packed A, row scales, packed B, column scales)`.
type BmmScratch = (Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>);

/// Packs a dense row-major `(k x n)` matrix like [`pack_b`] on the calling thread.
///
/// # Safety
/// - `b.len() >= k * n`, `ws.len() >= n`.
/// - `dst` must be writable for `n.div_ceil(NR) * k.div_ceil(4) * NR * 4` bytes with exclusive access.
unsafe fn pack_dense_serial(b: &[f32], k: usize, n: usize, ws: &mut [f32], dst: *mut i8) {
    let (k4, np) = (k.div_ceil(4), n.div_ceil(NR));
    let mut sc = Vec::new();
    dense_col_scales(b, k, n, &mut sc);
    ws.copy_from_slice(&sc);
    let inv: Vec<f32> = sc.iter().map(|&w| if w > 0.0 { 1.0 / w } else { 0.0 }).collect();
    let full = k / 4;
    for g in 0..full {
        // SAFETY: Caller guarantees `dst` holds the full `(np x k4)` block with exclusive access.
        unsafe { pack_group(&b[4 * g * n..4 * (g + 1) * n], n, &inv, dst, g, k4, np) };
    }
    if !k.is_multiple_of(4) {
        let mut rows4 = vec![0f32; 4 * n];
        rows4[..(k % 4) * n].copy_from_slice(&b[4 * full * n..k * n]);
        // SAFETY: Same invariants for the final zero-padded group.
        unsafe { pack_group(&rows4, n, &inv, dst, full, k4, np) };
    }
}

thread_local! {
    static BSCRATCH: RefCell<BmmScratch> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Batched matmul through the int8 path: `c[i] (m x n) = a[i] (m x k) b[i] (k x n)`, all row-major, `batch`
/// products; `a_shared` / `b_shared` broadcast a single matrix over the batch.
#[allow(clippy::too_many_arguments)]
pub fn bmm(
    a: &[f32],
    b: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a_shared: bool,
    b_shared: bool,
    c: &mut [f32],
    use_sdot: bool,
) {
    let mn = m.checked_mul(n).expect("qgemm::bmm: m*n overflow");
    let bmn = batch.checked_mul(mn).expect("qgemm::bmm: batch*m*n overflow");
    let mk = m.checked_mul(k).expect("qgemm::bmm: m*k overflow");
    let kn = k.checked_mul(n).expect("qgemm::bmm: k*n overflow");
    let a_need = if a_shared { mk } else { batch.checked_mul(mk).expect("qgemm::bmm: batch*m*k overflow") };
    let b_need = if b_shared { kn } else { batch.checked_mul(kn).expect("qgemm::bmm: batch*k*n overflow") };
    assert!(c.len() >= bmn, "qgemm::bmm: c length");
    assert!(a.len() >= a_need && b.len() >= b_need, "qgemm::bmm: operand lengths");
    if m == 0 || n == 0 || batch == 0 {
        return;
    }
    let mut run = |sc: &mut BmmScratch| {
        let (qa, xs, qb, ws) = sc;
        if b_shared {
            dense_col_scales(b, k, n, ws);
            pack_b(&Dense { w: &b[..kn], k, n }, ws, qb);
            if a_shared {
                quantize_a(&a[..mk], m, k, None, qa, xs);
                gemm_packed(m, n, k, qa, xs, qb, ws, None, &mut c[..mn], use_sdot);
                let (first, rest) = c[..bmn].split_at_mut(mn);
                rest.chunks_exact_mut(mn).for_each(|o| o.copy_from_slice(first));
            } else {
                let bm = batch.checked_mul(m).expect("qgemm::bmm: batch*m overflow");
                quantize_a(&a[..a_need], bm, k, None, qa, xs);
                gemm_packed(bm, n, k, qa, xs, qb, ws, None, &mut c[..bmn], use_sdot);
            }
            return;
        }
        let (k4, np) = (k.div_ceil(4), n.div_ceil(NR));
        let a_panel =
            m.div_ceil(MR).checked_mul(k4).and_then(|v| v.checked_mul(MR * 4)).expect("qgemm::bmm: a_panel overflow");
        let na = if a_shared { 1 } else { batch };
        let qa_len = na.checked_mul(a_panel).expect("qgemm::bmm: qa buffer overflow");
        let xs_len = na.checked_mul(m).expect("qgemm::bmm: xs buffer overflow");
        qa.clear();
        qa.resize(qa_len, 0);
        xs.clear();
        xs.resize(xs_len, 0.0);
        let (qap, xsp) = (SendPtr(qa.as_mut_ptr()), SendPtr(xs.as_mut_ptr()));
        par_for(na, |i| {
            // SAFETY: Batch `i` owns `qa[i*a_panel..(i+1)*a_panel]` and `xs[i*m..(i+1)*m]`.
            let (d, sp) = unsafe { (SendPtr(qap.get().add(i * a_panel)), SendPtr(xsp.get().add(i * m))) };
            quantize_a_raw(&a[i * mk..(i + 1) * mk], m, k, None, d, sp);
        });
        let bsz = np.checked_mul(k4).and_then(|v| v.checked_mul(NR * 4)).expect("qgemm::bmm: bsz overflow");
        let qb_len = batch.checked_mul(bsz).expect("qgemm::bmm: qb buffer overflow");
        let ws_len = batch.checked_mul(n).expect("qgemm::bmm: ws buffer overflow");
        qb.clear();
        qb.resize(qb_len, 0);
        ws.clear();
        ws.resize(ws_len, 0.0);
        let (qbp, wsp) = (SendPtr(qb.as_mut_ptr()), SendPtr(ws.as_mut_ptr()));
        par_for(batch, |i| {
            // SAFETY: Batch `i` owns bytes `i*bsz..(i+1)*bsz` of `qb` and floats `i*n..(i+1)*n` of `ws`.
            unsafe {
                let dst = qbp.get().add(i * bsz);
                let wsi = std::slice::from_raw_parts_mut(wsp.get().add(i * n), n);
                pack_dense_serial(&b[i * kn..(i + 1) * kn], k, n, wsi, dst);
            }
        });
        let cp = SendPtr(c.as_mut_ptr());
        let (qa, xs, qb, ws) = (&*qa, &*xs, &*qb, &*ws);
        par_for(batch, |i| {
            let (ao, xo) = if a_shared { (0, 0) } else { (i * a_panel, i * m) };
            // SAFETY: Product `i` writes exclusively to `c[i*mn..(i+1)*mn]`.
            let ci = unsafe { std::slice::from_raw_parts_mut(cp.get().add(i * mn), mn) };
            gemm_packed(
                m,
                n,
                k,
                &qa[ao..],
                &xs[xo..xo + m],
                &qb[i * bsz..(i + 1) * bsz],
                &ws[i * n..(i + 1) * n],
                None,
                ci,
                use_sdot,
            );
        });
    };
    BSCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut sc) => run(&mut sc),
        Err(_) => run(&mut (Vec::new(), Vec::new(), Vec::new(), Vec::new())),
    });
}

/// The per-output bound from the module doc, for `x (m x k)` and the dequantized weight `w (k x n)`.
pub fn error_bound(x: &[f32], m: usize, w: &[f32], k: usize, n: usize, ws: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for r in 0..m {
        let row = &x[r * k..(r + 1) * k];
        let xs = row.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
        for j in 0..n {
            let mut e = 0f64;
            for kk in 0..k {
                e += row[kk].abs() as f64 * ws[j] as f64 / 2.0
                    + w[kk * n + j].abs() as f64 * xs as f64 / 2.0
                    + xs as f64 * ws[j] as f64 / 4.0;
            }
            out[r * n + j] = e as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn reference(x: &[f32], m: usize, w: &[f32], k: usize, n: usize, b: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0f32; m * n];
        for r in 0..m {
            for j in 0..n {
                let mut s = 0f64;
                for kk in 0..k {
                    s += x[r * k + kk] as f64 * w[kk * n + j] as f64;
                }
                y[r * n + j] = s as f32 + b.map_or(0.0, |b| b[j]);
            }
        }
        y
    }

    fn check<S: Source>(s: &S, x: &[f32], m: usize, bias: Option<&[f32]>, sdot: bool) -> (f32, f32) {
        check_s(s, x, m, bias, sdot, None)
    }

    fn check_s<S: Source>(
        s: &S,
        x: &[f32],
        m: usize,
        bias: Option<&[f32]>,
        sdot: bool,
        smooth: Option<f32>,
    ) -> (f32, f32) {
        let (k, n) = (s.k(), s.n());
        let mut w = vec![0f32; k * n];
        s.rows(0, &mut w);
        let prep = Prep::new(s);
        let mut y = vec![f32::NAN; m * n];
        linear(x, m, s, &prep, smooth, bias, &mut y, sdot);
        let want = reference(x, m, &w, k, n, bias);
        let bound = match smooth {
            None => error_bound(x, m, &w, k, n, &prep.ws),
            Some(a) => {
                let c = smooth_factors(x, m, k, &prep.wrow, a);
                let xq: Vec<f32> =
                    x.chunks_exact(k).flat_map(|r| r.iter().zip(&c).map(|(v, c)| v * (1.0 / c))).collect();
                let sw = Scaled { s, c: &c };
                let mut wq = vec![0f32; k * n];
                sw.rows(0, &mut wq);
                error_bound(&xq, m, &wq, k, n, &col_scales(&sw))
            }
        };
        let ymax = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let (mut emax, mut e2, mut y2) = (0f32, 0f64, 0f64);
        for i in 0..m * n {
            let e = (y[i] - want[i]).abs();
            assert!(
                e <= bound[i] * 1.0001 + 1e-5 * ymax,
                "out {i}: |{} - {}| = {e} > bound {}",
                y[i],
                want[i],
                bound[i]
            );
            emax = emax.max(e);
            e2 += (e as f64).powi(2);
            y2 += (want[i] as f64).powi(2);
        }
        (emax / ymax, (e2 / y2).sqrt() as f32)
    }

    #[cfg(feature = "burn")]
    #[derive(burn::module::Module, Debug)]
    struct One {
        l: burn::nn::Linear,
    }

    #[cfg(feature = "burn")]
    fn q4_weight(k: usize, n: usize, dev: &burn::tensor::Device) -> crate::pack::PackedQ4 {
        use burn::nn::LinearConfig;
        let one = One { l: LinearConfig::new(k, n).init(dev) };
        let (bytes, ..) = crate::pack::write(&one, 16, false).unwrap();
        let src = bytes::Bytes::from(bytes);
        let mut m = One { l: LinearConfig::new(k, n).init(dev) };
        crate::pack::apply_packed(&mut m, &src).unwrap().remove("l").expect("packed int4 weight")
    }

    #[cfg(feature = "burn")]
    fn q8_weight(w: &[f32], k: usize, n: usize, dev: &burn::tensor::Device) -> crate::pack8::PackedQ8 {
        use burn::nn::{Linear, LinearConfig};
        use burn::tensor::{Tensor, TensorData};
        use burn_store::{BurnpackStore, ModuleSnapshot};
        let mut l: Linear = LinearConfig::new(k, n).init(dev);
        l.weight = burn::module::Param::from_tensor(Tensor::<2>::from_data(TensorData::new(w.to_vec(), [k, n]), dev));
        let (one, ..) = crate::quant::compress(One { l }, 16, 8, false, true);
        let mut store = BurnpackStore::from_bytes(None);
        one.save_into(&mut store).unwrap();
        let bytes = store.get_bytes().unwrap();
        let src = bytes::Bytes::copy_from_slice(&bytes);
        let mut q = crate::pack8::packed_tensors(&src).unwrap();
        q.remove("l.weight").expect("packed int8 weight")
    }

    #[test]
    fn kernel_kind_is_valid() {
        let k = kernel_kind();
        assert!(matches!(k, "avx512-vnni" | "avx2" | "sdot" | "ref"), "unexpected kernel_kind {k:?}");
    }

    #[test]
    fn microkernel_parity_adversarial_and_k4_boundaries() {
        // Test adversarial i8::MIN (-128) and i8::MAX (127), random values, and exact k4 = 16_383 / 16_384 boundaries.
        let mut seed = 0xdead_beef_1234_5678u64;
        for &k4 in &[1usize, 2, 17, 64, 16_383, 16_384] {
            let mut a = vec![0i8; k4 * MR * 4];
            let mut b = vec![0i8; k4 * NR * 4];
            if k4 >= 16_383 {
                // Adversarial worst case for VNNI unsigned*signed intermediate sum: a = 127 (u = 255), b = -128.
                a.fill(i8::MAX);
                b.fill(i8::MIN);
                // Put i8::MIN * i8::MIN in lane 0 of row 0 to check signed saturation too.
                for g in 0..k4 {
                    a[g * MR * 4] = i8::MIN;
                }
            } else {
                for (i, v) in a.iter_mut().enumerate() {
                    *v = match i % 7 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => (lcg(&mut seed) * 127.0) as i8,
                    };
                }
                for (i, v) in b.iter_mut().enumerate() {
                    *v = match i % 5 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => (lcg(&mut seed) * 127.0) as i8,
                    };
                }
            }
            let mut ref8 = [0i32; MR * NR];
            let mut ref1 = [0i32; NR];
            kernel_8x12_ref(k4, &a, &b, &mut ref8);
            kernel_1x12_ref(k4, &a, &b, &mut ref1);
            assert_eq!(&ref8[..NR], &ref1[..], "ref 1x12 vs 8x12 row 0 mismatch k4={k4}");

            // Verify dispatched path matches ref at every k4 (including k4=16_383 VNNI and k4=16_384 fallback).
            let mut got8 = [0i32; MR * NR];
            let mut got1 = [0i32; NR];
            dispatch_8x12(k4, &a, &b, &mut got8, available());
            dispatch_1x12(k4, &a, &b, &mut got1, available());
            assert_eq!(got8, ref8, "dispatch 8x12 mismatch k4={k4}");
            assert_eq!(got1, ref1, "dispatch 1x12 mismatch k4={k4}");

            #[cfg(target_arch = "aarch64")]
            if available() {
                let mut sd8 = [0i32; MR * NR];
                let mut sd1 = [0i32; NR];
                // SAFETY: `dotprod` detected; buffers sized for `k4`; `k4 <= 16_384 < 32_768`.
                unsafe {
                    kernel_8x12_sdot(k4, a.as_ptr(), b.as_ptr(), &mut sd8);
                    kernel_1x12_sdot(k4, a.as_ptr(), b.as_ptr(), &mut sd1);
                }
                assert_eq!(sd8, ref8, "sdot 8x12 mismatch k4={k4}");
                assert_eq!(sd1, ref1, "sdot 1x12 mismatch k4={k4}");
            }

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut avx8 = [0i32; MR * NR];
                    let mut avx1 = [0i32; NR];
                    // SAFETY: `avx2` detected; buffers sized for `k4`; `k4 <= 16_384 < 32_768`.
                    unsafe {
                        kernel_8x12_avx2(k4, a.as_ptr(), b.as_ptr(), &mut avx8);
                        kernel_1x12_avx2(k4, a.as_ptr(), b.as_ptr(), &mut avx1);
                    }
                    assert_eq!(avx8, ref8, "avx2 8x12 mismatch k4={k4}");
                    assert_eq!(avx1, ref1, "avx2 1x12 mismatch k4={k4}");
                }
                if k4 < 16_384
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
                {
                    let mut vn8 = [0i32; MR * NR];
                    let mut vn1 = [0i32; NR];
                    // SAFETY: AVX-512 VNNI features detected; buffers sized for `k4 < 16_384`.
                    unsafe {
                        kernel_8x12_avx512_vnni(k4, a.as_ptr(), b.as_ptr(), &mut vn8);
                        kernel_1x12_avx512_vnni(k4, a.as_ptr(), b.as_ptr(), &mut vn1);
                    }
                    assert_eq!(vn8, ref8, "avx512-vnni 8x12 mismatch k4={k4}");
                    assert_eq!(vn1, ref1, "avx512-vnni 1x12 mismatch k4={k4}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn round_away_i32_x86_exact_on_all_half_integers_and_neighbors() {
        use std::arch::x86_64::*;
        let mut vals = vec![0.0f32, -0.0, 127.0, -127.0];
        for n in -127i32..=127 {
            let f = n as f32;
            vals.push(f);
            if n < 127 {
                let h = f + 0.5;
                vals.push(h.next_down());
                vals.push(h);
                vals.push(h.next_up());
            }
            if n > -127 {
                let h = f - 0.5;
                vals.push(h.next_down());
                vals.push(h);
                vals.push(h.next_up());
            }
        }
        while !vals.len().is_multiple_of(8) {
            vals.push(0.0);
        }
        // SSE2 path (always available on x86_64)
        for chunk in vals.chunks_exact(4) {
            let mut out = [0i32; 4];
            // SAFETY: SSE2 baseline; `chunk` has 4 floats, `out` has 4 i32s.
            unsafe {
                let v = _mm_loadu_ps(chunk.as_ptr());
                _mm_storeu_si128(out.as_mut_ptr().cast(), round_away_i32_sse(v));
            }
            for (&x, &got) in chunk.iter().zip(&out) {
                assert_eq!(got, q8(x) as i32, "sse round_away mismatch for {x:?} (bits {:#010x})", x.to_bits());
            }
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            for chunk in vals.chunks_exact(8) {
                let mut out = [0i32; 8];
                // SAFETY: `avx2` detected; `chunk` has 8 floats, `out` has 8 i32s.
                unsafe {
                    let v = _mm256_loadu_ps(chunk.as_ptr());
                    _mm256_storeu_si256(out.as_mut_ptr().cast(), round_away_i32_avx2(v));
                }
                for (&x, &got) in chunk.iter().zip(&out) {
                    assert_eq!(got, q8(x) as i32, "avx2 round_away mismatch for {x:?} (bits {:#010x})", x.to_bits());
                }
            }
        }
    }

    #[test]
    fn simd_abs_max_quantize_a_and_pack_b_match_scalar_bit_exact() {
        let mut seed = 0x55aa_33cc_77ee_1199u64;
        for &len in &[0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 131] {
            let v: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 5.0).collect();
            let c: Vec<f32> = (0..len).map(|_| lcg(&mut seed).abs() + 0.1).collect();
            let want_plain = v.iter().fold(0f32, |a, x| a.max(x.abs()));
            let want_scaled = v.iter().zip(&c).fold(0f32, |a, (x, y)| a.max((x * y).abs()));
            assert_eq!(abs_max(&v, None).to_bits(), want_plain.to_bits(), "abs_max None len={len}");
            assert_eq!(abs_max(&v, Some(&c)).to_bits(), want_scaled.to_bits(), "abs_max Some len={len}");
        }

        // Quantize A bit-exact vs scalar reference.
        let (m, k) = (16usize, 28usize);
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 3.0).collect();
        let cinv: Vec<f32> = (0..k).map(|_| lcg(&mut seed).abs() + 0.25).collect();
        for ci in [None, Some(cinv.as_slice())] {
            let (mut qa, mut xs) = (Vec::new(), Vec::new());
            quantize_a(&x, m, k, ci, &mut qa, &mut xs);
            let k4 = k.div_ceil(4);
            for p in 0..m.div_ceil(MR) {
                for r in 0..MR.min(m - p * MR) {
                    let row = &x[(p * MR + r) * k..(p * MR + r + 1) * k];
                    let amax = match ci {
                        None => row.iter().fold(0f32, |a, v| a.max(v.abs())),
                        Some(c) => row.iter().zip(c).fold(0f32, |a, (v, cv)| a.max((v * cv).abs())),
                    };
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    assert_eq!(xs[p * MR + r].to_bits(), (amax / 127.0).to_bits());
                    for (kk, &val) in row.iter().enumerate() {
                        let v = ci.map_or(val, |c| val * c[kk]);
                        let want = q8(v * inv);
                        let got = qa[p * k4 * MR * 4 + (kk / 4) * MR * 4 + r * 4 + (kk % 4)];
                        assert_eq!(got, want, "quantize_a mismatch p={p} r={r} kk={kk}");
                    }
                }
            }
        }

        // Pack B bit-exact vs scalar reference.
        let (k, n) = (20usize, 30usize);
        let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 2.0).collect();
        let dense = Dense { w: &w, k, n };
        let ws = col_scales(&dense);
        let mut qb = Vec::new();
        pack_b(&dense, &ws, &mut qb);
        let k4 = k.div_ceil(4);
        for p in 0..n.div_ceil(NR) {
            let j0 = p * NR;
            for c in 0..NR.min(n - j0) {
                let inv = if ws[j0 + c] > 0.0 { 1.0 / ws[j0 + c] } else { 0.0 };
                for kk in 0..k {
                    let want = q8(w[kk * n + j0 + c] * inv);
                    let got = qb[(p * k4 + kk / 4) * NR * 4 + c * 4 + (kk % 4)];
                    assert_eq!(got, want, "pack_b mismatch p={p} c={c} kk={kk}");
                }
            }
        }
    }

    #[test]
    fn rayon_parallel_reductions_and_static_transpose_match_serial_bit_exact() {
        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        // Empty / zero-dimension edge cases.
        for &(m, k, n) in &[(0usize, 16usize, 16usize), (16, 0, 16), (16, 16, 0)] {
            let w_buf = vec![0f32; k * n];
            let x_buf = vec![0f32; m * k];
            let dense = Dense { w: &w_buf, k, n };
            let pr = Prep::new(&dense);
            assert_eq!(pr.ws.len(), n);
            assert_eq!(pr.wrow.len(), k);
            assert_eq!(col_scales(&dense).len(), n);
            assert_eq!(smooth_factors(&x_buf, m, k, &pr.wrow, 0.5).len(), k);
            #[cfg(feature = "burn")]
            {
                let (q8_empty, ..) = crate::pack8::PackedQ8::from_f32_parallel(&w_buf, vec![n, k], 16, false, false);
                let st = Static::from_transposed_q8(&q8_empty);
                assert_eq!((st.k, st.n), (k, n));
            }
        }

        // Large tensors crossing all parallel thresholds.
        let (m, k, n) = (320usize, 256usize, 192usize);
        let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.5).collect();
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
        let dense = Dense { w: &w, k, n };

        let pr1 = p1.install(|| Prep::new(&dense));
        let pr4 = p4.install(|| Prep::new(&dense));
        assert!(pr1.ws.iter().zip(&pr4.ws).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(pr1.wrow.iter().zip(&pr4.wrow).all(|(a, b)| a.to_bits() == b.to_bits()));

        let cs1 = p1.install(|| col_scales(&dense));
        let cs4 = p4.install(|| col_scales(&dense));
        assert!(cs1.iter().zip(&cs4).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(cs1.iter().zip(&pr1.ws).all(|(a, b)| a.to_bits() == b.to_bits()));

        let sf1 = p1.install(|| smooth_factors(&x, m, k, &pr1.wrow, 0.5));
        let sf4 = p4.install(|| smooth_factors(&x, m, k, &pr4.wrow, 0.5));
        assert!(sf1.iter().zip(&sf4).all(|(a, b)| a.to_bits() == b.to_bits()));

        #[cfg(feature = "burn")]
        {
            let (q8, ..) = crate::pack8::PackedQ8::from_f32_parallel(&w, vec![n, k], 32, false, true);
            let st1 = p1.install(|| Static::from_transposed_q8(&q8));
            let st4 = p4.install(|| Static::from_transposed_q8(&q8));
            assert_eq!(st1.qb, st4.qb);
            assert!(st1.ws.iter().zip(&st4.ws).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[cfg(feature = "burn")]
    #[test]
    fn static_from_transposed_q8_matches_dense_transpose() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let mut seed = 53u64;
        for &(n, k) in &[(29usize, 32usize), (12, 16), (37, 19)] {
            let w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed) * 0.25).collect();
            let q8 = q8_weight(&w, n, k, &dev);
            let f = q8.to_vec();
            let mut wt = vec![0f32; k * n];
            for v in 0..n {
                for e in 0..k {
                    wt[e * n + v] = f[v * k + e];
                }
            }
            let want = Static::new(&Dense { w: &wt, k, n }, false);
            let got = Static::from_transposed_q8(&q8);
            assert_eq!(got.k, want.k);
            assert_eq!(got.n, want.n);
            assert_eq!(got.ws.len(), want.ws.len());
            for (a, b) in got.ws.iter().zip(&want.ws) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(got.qb, want.qb);
        }
    }

    #[test]
    fn gemv_m1_and_serial_match_ref_kernel() {
        let mut seed = 71u64;
        for &(k, n) in &[(64usize, 48usize), (19, 13), (256, 37)] {
            let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.2).collect();
            let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed) * 1.5).collect();
            let b: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.1).collect();
            let st = Static::new(&Dense { w: &w, k, n }, false);
            let mut y_ref = vec![f32::NAN; n];
            let mut y_fast = vec![f32::NAN; n];
            linear_static_serial(&x, 1, &st, Some(&b), &mut y_ref, false);
            linear_static_serial(&x, 1, &st, Some(&b), &mut y_fast, available());
            assert_eq!(y_ref, y_fast, "m=1 {k}x{n} mismatch");
        }
    }

    #[test]
    fn int8_path_within_bound_dense_and_odd_shapes() {
        let mut seed = 7u64;
        for &(m, k, n) in &[(1usize, 4usize, 1usize), (9, 20, 13), (17, 36, 25), (33, 64, 48), (8, 12, 12), (5, 7, 3)] {
            let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.2).collect();
            let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 3.0).collect();
            let b: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let s = Dense { w: &w, k, n };
            let (_, rf) = check(&s, &x, m, Some(&b), false);
            assert!(rf < 0.02, "{m}x{k}x{n}: rel err {rf}");
            if available() {
                let (_, rf2) = check(&s, &x, m, Some(&b), true);
                assert!(rf2 < 0.02, "{m}x{k}x{n}: fast rel err {rf2}");
            }
        }
    }

    #[test]
    fn hardware_kernel_matches_portable_kernel() {
        if !available() {
            return;
        }
        let mut seed = 11u64;
        for (m, k, n) in [(37usize, 100usize, 61usize), (9, 4, 13), (16, 8, 24), (8, 3, 12)] {
            let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let s = Dense { w: &w, k, n };
            let prep = Prep::new(&s);
            for smooth in [None, Some(0.5)] {
                let (mut a, mut b) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
                linear(&x, m, &s, &prep, smooth, None, &mut a, true);
                linear(&x, m, &s, &prep, smooth, None, &mut b, false);
                assert_eq!(a, b, "m {m} k {k} n {n}");
            }
        }
    }

    #[cfg(feature = "burn")]
    #[test]
    fn smoothing_within_bound_and_helps_outlier_channels() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let mut seed = 5u64;
        let (m, k, n) = (40usize, 96usize, 36usize);
        let q = q4_weight(k, n, &dev);
        let x: Vec<f32> =
            (0..m * k).map(|i| lcg(&mut seed) * if [3, 40, 77].contains(&(i % k)) { 20.0 } else { 1.0 }).collect();
        let sdot = available();
        let (_, plain) = check_s(&q, &x, m, None, sdot, None);
        let (_, smooth) = check_s(&q, &x, m, None, sdot, Some(0.5));
        assert!(smooth < plain, "smoothing {smooth} vs plain {plain}");
    }

    #[test]
    fn static_weight_matches_per_call_and_per_tensor_within_bound() {
        let mut seed = 31u64;
        let (m, k, n) = (21usize, 68usize, 29usize);
        let w: Vec<f32> = (0..k * n).map(|i| lcg(&mut seed) * if i % n == 3 { 2.0 } else { 0.1 }).collect();
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
        let s = Dense { w: &w, k, n };
        let prep = Prep::new(&s);
        let mut want = vec![f32::NAN; m * n];
        linear(&x, m, &s, &prep, None, Some(&b), &mut want, false);
        let st = Static::new(&s, false);
        let mut y = vec![f32::NAN; m * n];
        linear_static(&x, m, &st, Some(&b), &mut y, false);
        assert_eq!(y, want);
        let pt = Static::new(&s, true);
        assert!(pt.ws.iter().all(|&v| v == pt.ws[0]));
        linear_static(&x, m, &pt, Some(&b), &mut y, false);
        let exact = reference(&x, m, &w, k, n, Some(&b));
        let bound = error_bound(&x, m, &w, k, n, &pt.ws);
        for i in 0..m * n {
            let e = (y[i] - exact[i]).abs();
            assert!(e <= bound[i] * 1.0001 + 1e-5, "out {i}: err {e} > bound {}", bound[i]);
        }
        if available() {
            let mut y3 = vec![f32::NAN; m * n];
            linear_static(&x, m, &pt, Some(&b), &mut y3, true);
            assert_eq!(y, y3);
        }
    }

    #[test]
    fn static_smoothed_matches_per_call_smoothing() {
        let mut seed = 41u64;
        let (m, k, n) = (19usize, 52usize, 27usize);
        let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.3).collect();
        let x: Vec<f32> = (0..m * k).map(|i| lcg(&mut seed) * if i % k == 5 { 15.0 } else { 1.0 }).collect();
        let s = Dense { w: &w, k, n };
        let prep = Prep::new(&s);
        let mut want = vec![f32::NAN; m * n];
        linear(&x, m, &s, &prep, Some(0.5), None, &mut want, false);
        let mut amax = vec![0f32; k];
        for row in x.chunks_exact(k) {
            for (a, v) in amax.iter_mut().zip(row) {
                *a = a.max(v.abs());
            }
        }
        let st = Static::smoothed(&s, &Static::factors(&amax, &prep.wrow, 0.5));
        let mut y = vec![f32::NAN; m * n];
        linear_static(&x, m, &st, None, &mut y, false);
        assert_eq!(y, want);
    }

    #[cfg(feature = "burn")]
    #[test]
    fn int4_and_int8_weights_within_bound() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let mut seed = 3u64;
        for &(m, k, n) in &[(24usize, 64usize, 48usize), (50, 192, 96), (13, 32, 10)] {
            let q = q4_weight(k, n, &dev);
            let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
            let (_, rf) = check(&q, &x, m, None, available());
            assert!(rf < 0.02);
        }
        let (m, k, n) = (20usize, 64usize, 32usize);
        let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.1).collect();
        let q8 = q8_weight(&w, k, n, &dev);
        let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let (_, rf) = check(&q8, &x, m, None, available());
        assert!(rf < 0.02);
    }

    #[test]
    fn bmm_within_bound_attention_shapes() {
        let mut seed = 23u64;
        let cases = [
            (3usize, 37usize, 32usize, 41usize, false, false, false),
            (4, 29, 4, 57, false, false, false),
            (2, 45, 45, 12, false, false, true),
            (3, 16, 24, 20, false, true, false),
            (3, 16, 24, 20, true, false, false),
            (2, 9, 8, 13, true, true, false),
        ];
        for &(batch, m, k, n, ash, bsh, soft) in &cases {
            let na = if ash { m * k } else { batch * m * k };
            let nb = if bsh { k * n } else { batch * k * n };
            let mut a: Vec<f32> = (0..na).map(|_| lcg(&mut seed) * 2.0).collect();
            if soft {
                for row in a.chunks_exact_mut(k) {
                    row.iter_mut().for_each(|v| *v = (*v * 4.0).exp());
                    let s: f32 = row.iter().sum();
                    row.iter_mut().for_each(|v| *v /= s);
                }
            }
            let b: Vec<f32> = (0..nb).map(|_| lcg(&mut seed)).collect();
            let mut c = vec![f32::NAN; batch * m * n];
            bmm(&a, &b, batch, m, k, n, ash, bsh, &mut c, false);
            let (mut e2, mut y2) = (0f64, 0f64);
            for i in 0..batch {
                let ai = if ash { &a[..m * k] } else { &a[i * m * k..(i + 1) * m * k] };
                let bi = if bsh { &b[..k * n] } else { &b[i * k * n..(i + 1) * k * n] };
                let want = reference(ai, m, bi, k, n, None);
                let mut ws = Vec::new();
                dense_col_scales(bi, k, n, &mut ws);
                let bound = error_bound(ai, m, bi, k, n, &ws);
                let ymax = want.iter().fold(0f32, |x, v| x.max(v.abs()));
                let ci = &c[i * m * n..(i + 1) * m * n];
                for j in 0..m * n {
                    let e = (ci[j] - want[j]).abs();
                    assert!(
                        e <= bound[j] * 1.0001 + 1e-5 * ymax,
                        "{batch}x{m}x{k}x{n} out {i}/{j}: err {e} > bound {}",
                        bound[j]
                    );
                    e2 += (e as f64).powi(2);
                    y2 += (want[j] as f64).powi(2);
                }
            }
            let rf = (e2 / y2).sqrt();
            assert!(rf < 0.02, "rel err {rf}");
            if available() {
                let mut c2 = vec![f32::NAN; batch * m * n];
                bmm(&a, &b, batch, m, k, n, ash, bsh, &mut c2, true);
                assert_eq!(c, c2);
            }
        }
    }

    #[test]
    #[should_panic(expected = "pack_b: ws length")]
    fn pack_b_rejects_short_ws() {
        let w = vec![1.0f32; 8 * 16];
        let mut out = Vec::new();
        pack_b(&Dense { w: &w, k: 8, n: 16 }, &[1.0f32; 4], &mut out);
    }

    #[test]
    fn gemm_packed_m1_parallel_matches_serial_bit_exact() {
        let mut seed = 0xfeed_face_cafe_babeu64;
        let (k, n) = (128usize, 1537usize);
        let w: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed) * 0.25).collect();
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed) * 1.5).collect();
        let bias: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.1).collect();
        let st = Static::new(&Dense { w: &w, k, n }, false);
        let (mut qa, mut xs) = (Vec::new(), Vec::new());
        quantize_a(&x, 1, k, None, &mut qa, &mut xs);

        let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for b in [None, Some(bias.as_slice())] {
            let mut y1 = vec![f32::NAN; n];
            let mut y4 = vec![f32::NAN; n];
            p1.install(|| gemm_packed(1, n, k, &qa, &xs, &st.qb, &st.ws, b, &mut y1, available()));
            p4.install(|| gemm_packed(1, n, k, &qa, &xs, &st.qb, &st.ws, b, &mut y4, available()));
            assert!(
                y1.iter().zip(&y4).all(|(a, b)| a.to_bits() == b.to_bits()),
                "m=1 parallel gemm_packed mismatch (bias={})",
                b.is_some()
            );
        }
    }

    #[test]
    fn static_from_row_major_i8_matches_static_new() {
        let mut seed = 173u64;
        for &(m, k, n) in &[(1usize, 19usize, 13usize), (7, 23, 19), (17, 64, 37)] {
            let mut q = vec![0i8; k * n];
            for v in &mut q {
                *v = (lcg(&mut seed) * 127.0).round().clamp(-127.0, 127.0) as i8;
            }
            // Pin one element per column to +/-127 so `Static::new` on dense `q * ws` recovers the exact column scale.
            for j in 0..n {
                q[(j % k) * n + j] = if j % 2 == 0 { 127 } else { -127 };
            }
            // Exact power-of-two scales guarantee `Static::new` reproduces identical `ws`, `qb`, and `linear_static` bits.
            let ws_pow2: Vec<f32> = (0..n).map(|j| f32::from_bits(((120 + (j % 8)) as u32) << 23)).collect();
            let dense_pow2: Vec<f32> = (0..k * n).map(|i| q[i] as f32 * ws_pow2[i % n]).collect();
            let x: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed) * 2.0).collect();
            let b: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 0.2).collect();

            let st_exact = Static::from_row_major_i8(&q, ws_pow2.clone(), k, n);
            let st_exact_ref = Static::new(&Dense { w: &dense_pow2, k, n }, false);
            assert_eq!(st_exact.k, k);
            assert_eq!(st_exact.n, n);
            assert!(st_exact.ws.iter().zip(&st_exact_ref.ws).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(st_exact.qb, st_exact_ref.qb, "bit-exact qb mismatch {m}x{k}x{n}");

            let mut y_exact = vec![f32::NAN; m * n];
            let mut y_exact_ref = vec![f32::NAN; m * n];
            linear_static(&x, m, &st_exact, Some(&b), &mut y_exact, false);
            linear_static(&x, m, &st_exact_ref, Some(&b), &mut y_exact_ref, false);
            assert!(
                y_exact.iter().zip(&y_exact_ref).all(|(a, b)| a.to_bits() == b.to_bits()),
                "bit-exact linear_static mismatch {m}x{k}x{n}"
            );

            // General non-power-of-two scales + hardware kernel parity.
            let ws: Vec<f32> = (0..n).map(|_| lcg(&mut seed).abs() * 0.05 + 1e-3).collect();
            let dense: Vec<f32> = (0..k * n).map(|i| q[i] as f32 * ws[i % n]).collect();
            let st_direct = Static::from_row_major_i8(&q, ws.clone(), k, n);
            let st_ref = Static::new(&Dense { w: &dense, k, n }, false);
            assert_eq!(st_direct.ws, ws);

            let mut y_direct = vec![f32::NAN; m * n];
            let mut y_ref = vec![f32::NAN; m * n];
            linear_static(&x, m, &st_direct, Some(&b), &mut y_direct, false);
            linear_static(&x, m, &st_ref, Some(&b), &mut y_ref, false);

            let ymax = y_ref.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1.0);
            for i in 0..m * n {
                let diff = (y_direct[i] - y_ref[i]).abs();
                assert!(
                    diff <= 1e-5 * ymax,
                    "{m}x{k}x{n} out {i}: direct {} vs ref {} (diff {diff:e})",
                    y_direct[i],
                    y_ref[i]
                );
            }
            if available() {
                let mut y_fast = vec![f32::NAN; m * n];
                linear_static(&x, m, &st_direct, Some(&b), &mut y_fast, true);
                assert_eq!(y_direct, y_fast, "hardware kernel mismatch on Static::from_row_major_i8 {m}x{k}x{n}");
            }
        }
    }
}
