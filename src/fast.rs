//! High-performance CPU kernels for Burn 0.22.1: cached `Linear` GEMM, batched matmul, NEON / SIMD polynomial
//! `exp` / `log` / `tanh` / `sigmoid`, `softmax`, and fused activations / normalizations (SwooshL/R, BiasNorm,
//! Bypass, GLU, exact-erf GELU, LayerNorm, layer-scale residual).
//!
//! State lives in a [`Ctx`] (typically one `static CTX: Ctx = Ctx::new(..)` per model), so independent models
//! sharing a process keep separate GEMM choices, thread caps, profile counters, and Linear weight caches.
//! [`bind_fast!`](crate::bind_fast) generates ergonomic free functions and the `FastExt` trait bound to a `Ctx`.
//!
//! GEMM backends:
//! - Apple Accelerate (`cblas_sgemm` / `cblas_sgemv`) when feature `accelerate` is enabled on Apple targets and
//!   `Defaults::accelerate` is true (`BURN_FAST_ACCEL=0` disables it).
//! - aarch64 NEON 8x12 (`BURN_FAST_GEMM=neon`).
//! - The `gemm` crate (with optional `apple-amx` or `x86-v4` features, parallel over Rayon).
//! - INT8 GEMM (`avx512-vnni`, `avx2`, or aarch64 `sdot`) with dynamic/static SmoothQuant for packed INT4/INT8
//!   Linear weights and optional INT8 attention matmuls (`BURN_FAST_GEMM=sdot`).
#![allow(clippy::excessive_precision, clippy::type_complexity)]
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Once, OnceLock, RwLock},
};

use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::{pack::PackedQ4, pack8::PackedQ8, prof, qgemm, sgemm_neon};

/// Default GEMM kind per platform: `"sdot"` on Android (INT8 dot product for packed weights, NEON 8x12 for f32),
/// `"crate"` elsewhere (Apple Accelerate still takes precedence when enabled).
pub const PLATFORM_GEMM: &str = if cfg!(target_os = "android") { "sdot" } else { "crate" };

/// Default attention-matmul precision for [`Defaults::mobile`]: `"int8"` on Android, `"f32"` elsewhere.
pub const PLATFORM_ATTN: &str = if cfg!(target_os = "android") { "int8" } else { "f32" };

/// Default static int8 weight mode for [`Defaults::mobile`]: `2` (`"col"`) on Android, `0` (`"off"`) elsewhere.
pub const PLATFORM_W8: u8 = if cfg!(target_os = "android") { 2 } else { 0 };

/// Per-context defaults for a [`Ctx`].
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    /// Enable Apple Accelerate `cblas_sgemm` / `cblas_sgemv` (requires the crate `accelerate` feature on Apple).
    pub accelerate: bool,
    /// GEMM kind when neither [`Ctx::set_gemm`] nor `BURN_FAST_GEMM` chooses one: `"sdot"`, `"neon"`, or `"crate"`.
    pub gemm: &'static str,
    /// Attention-matmul precision when neither [`Ctx::set_attn`] nor `BURN_FAST_ATTN` chooses one: `"int8"` or `"f32"`.
    pub attn: &'static str,
    /// Static int8 weight mode (`0` off, `1` onnx, `2` col, `3` colsm) unless overridden by `BURN_FAST_W8` / [`Ctx::set_w8`].
    pub w8: u8,
    /// On aarch64, evaluate Swoosh via softplus (one `exp` + one division) instead of `exp + log`;
    /// `BURN_FAST_SWOOSH=exact` disables it.
    pub swoosh_softplus: bool,
    /// Few-head f32 batched matmuls also split each product into row blocks across threads.
    pub bmm_row_split: bool,
    /// Record op timings into the global [`crate::prof`] profile (when profiling is enabled).
    pub profile: bool,
    /// Element-wise parallel loops use multiple chunks per thread (`BURN_FAST_MAP_CHUNKS`, default 8, >= 4096
    /// values each) instead of one chunk per thread.
    pub fine_chunks: bool,
}

impl Defaults {
    /// General-purpose CPU defaults: platform GEMM, f32 attention, dynamic weights (`w8 = 0`), exact Swoosh,
    /// whole-product batched matmuls, single chunk per thread.
    pub const fn cpu(accelerate: bool) -> Self {
        Defaults {
            accelerate,
            gemm: PLATFORM_GEMM,
            attn: "f32",
            w8: 0,
            swoosh_softplus: false,
            bmm_row_split: false,
            profile: false,
            fine_chunks: false,
        }
    }

    /// Mobile / streaming defaults: platform GEMM, platform attention precision, platform static-weight mode,
    /// softplus Swoosh on aarch64, row-split batched matmuls, and fine-grained work-stealing chunks.
    pub const fn mobile(accelerate: bool) -> Self {
        Defaults {
            accelerate,
            gemm: PLATFORM_GEMM,
            attn: PLATFORM_ATTN,
            w8: PLATFORM_W8,
            swoosh_softplus: true,
            bmm_row_split: true,
            profile: false,
            fine_chunks: true,
        }
    }
}

impl Default for Defaults {
    fn default() -> Self {
        Self::cpu(cfg!(all(feature = "accelerate", target_vendor = "apple")))
    }
}

const DEFAULT_SMOOTH: f32 = 0.5;
const DEFAULT_ATTN_MIN_K: usize = 8;
const DEFAULT_ATTN_MIN_N: usize = 16;

/// Per-shape attention-matmul profile key: `(batch, m, k, n, int8)`.
pub type MmShape = (usize, usize, usize, usize, bool);
/// `(rows, k, n, packed_weight)` of a profiled Linear call.
pub type LinShape = (usize, usize, usize, bool);
type MmProf = Mutex<HashMap<MmShape, (u64, u64)>>;
type LinProf = Mutex<HashMap<LinShape, (u64, u64)>>;
type CheckStats = Mutex<HashMap<(usize, usize), (u64, f64, f64, f64)>>;

/// One model's fast-path state: settings, counters, and Linear weight cache.
pub struct Ctx {
    d: Defaults,
    accel: OnceLock<bool>,
    /// sgemm calls (Linear and matmul), for tests and benchmarks.
    pub gemm_calls: AtomicUsize,
    split: AtomicBool,
    /// Row blocks per thread in the split path (`1` = one equal block per thread).
    split_blocks: AtomicUsize,
    neon: AtomicBool,
    sdot: AtomicBool,
    /// SmoothQuant alpha for the INT8 path as f32 bits (negative = off).
    smooth: AtomicU32,
    smooth_env: Once,
    gemm_override: Mutex<Option<&'static str>>,
    attn_int8: AtomicBool,
    attn_override: Mutex<Option<&'static str>>,
    attn_min_k: AtomicUsize,
    attn_min_n: AtomicUsize,
    max_threads: AtomicUsize,
    /// Time spent in [`Ctx::linear`] and [`Ctx::fmatmul`] (ns, all callers summed).
    pub linear_ns: AtomicU64,
    pub matmul_ns: AtomicU64,
    /// Part of `matmul_ns` spent converting operands/results between Burn tensors and host vectors.
    pub matmul_copy_ns: AtomicU64,
    /// Time in fused element-wise ops (ns): `0` = layer_norm, `1` = gelu, `2` = glu / scale_add_t, `3` = swoosh,
    /// `4` = softmax, `5` = bias_norm / bypass.
    pub op_ns: [AtomicU64; 6],
    linprof_on: AtomicBool,
    linprof: OnceLock<LinProf>,
    mmprof: OnceLock<MmProf>,
    sdot_check: AtomicBool,
    check: OnceLock<CheckStats>,
    w8: AtomicU8,
    w8_env: Once,
    w8_cal: AtomicBool,
    cache: OnceLock<RwLock<HashMap<u64, W>>>,
}

impl Ctx {
    pub const fn new(d: Defaults) -> Self {
        Ctx {
            d,
            accel: OnceLock::new(),
            gemm_calls: AtomicUsize::new(0),
            split: AtomicBool::new(false),
            split_blocks: AtomicUsize::new(1),
            neon: AtomicBool::new(false),
            sdot: AtomicBool::new(false),
            smooth: AtomicU32::new(DEFAULT_SMOOTH.to_bits()),
            smooth_env: Once::new(),
            gemm_override: Mutex::new(None),
            attn_int8: AtomicBool::new(false),
            attn_override: Mutex::new(None),
            attn_min_k: AtomicUsize::new(DEFAULT_ATTN_MIN_K),
            attn_min_n: AtomicUsize::new(DEFAULT_ATTN_MIN_N),
            max_threads: AtomicUsize::new(usize::MAX),
            linear_ns: AtomicU64::new(0),
            matmul_ns: AtomicU64::new(0),
            matmul_copy_ns: AtomicU64::new(0),
            op_ns: [const { AtomicU64::new(0) }; 6],
            linprof_on: AtomicBool::new(false),
            linprof: OnceLock::new(),
            mmprof: OnceLock::new(),
            sdot_check: AtomicBool::new(false),
            check: OnceLock::new(),
            w8: AtomicU8::new(d.w8),
            w8_env: Once::new(),
            w8_cal: AtomicBool::new(false),
            cache: OnceLock::new(),
        }
    }

    pub fn defaults(&self) -> Defaults {
        self.d
    }

    // ---------------- settings ----------------

    /// Whether Apple Accelerate is active for this context's sgemm.
    pub fn accel(&self) -> bool {
        *self.accel.get_or_init(|| {
            cfg!(all(feature = "accelerate", target_vendor = "apple"))
                && self.d.accelerate
                && std::env::var("BURN_FAST_ACCEL").map(|v| v != "0").unwrap_or(true)
        })
    }

    /// Name of the active GEMM backend for diagnostics and benchmarks.
    pub fn gemm_kind(&self) -> &'static str {
        if self.accel() {
            return "accelerate";
        }
        if self.sdot.load(Ordering::Relaxed) {
            #[cfg(target_arch = "aarch64")]
            return "sdot+neon8x12";
            #[cfg(not(target_arch = "aarch64"))]
            return match qgemm::kernel_kind() {
                "avx512-vnni" => "avx512-vnni+gemm",
                "avx2" => "avx2+gemm",
                _ => "ref+gemm",
            };
        }
        if self.neon.load(Ordering::Relaxed) {
            return "neon8x12";
        }
        #[cfg(all(feature = "apple-amx", target_arch = "aarch64", target_vendor = "apple"))]
        if apple_amx_supported() {
            return "gemm-crate(amx)";
        }
        #[cfg(all(feature = "x86-v4", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "gemm-crate(avx512)";
        }
        "gemm-crate"
    }

    /// Per-channel activation smoothing strength of the INT8 path (dynamic SmoothQuant, [`qgemm::smooth_factors`]):
    /// `Some(alpha)` in `(0, 1]`, or `None` when disabled. Default `0.5`; `BURN_FAST_SDOT_SMOOTH=0` turns it off.
    pub fn sdot_smooth(&self) -> Option<f32> {
        self.smooth_env.call_once(|| {
            if let Ok(v) = std::env::var("BURN_FAST_SDOT_SMOOTH") {
                let a = v.trim().parse::<f32>().ok().filter(|a| *a > 0.0 && *a <= 1.0).unwrap_or(-1.0);
                self.smooth.store(a.to_bits(), Ordering::Relaxed);
            }
        });
        Some(f32::from_bits(self.smooth.load(Ordering::Relaxed))).filter(|a| *a > 0.0)
    }

    /// Sets the INT8 smoothing alpha (`None` or outside `(0, 1]` disables it); overrides `BURN_FAST_SDOT_SMOOTH`.
    pub fn set_sdot_smooth(&self, alpha: Option<f32>) {
        self.smooth_env.call_once(|| {});
        let a = alpha.filter(|a| *a > 0.0 && *a <= 1.0).unwrap_or(-1.0);
        self.smooth.store(a.to_bits(), Ordering::Relaxed);
    }

    fn apply_gemm(&self, kind: &str) {
        let sdot = kind == "sdot" && qgemm::available();
        // Only enable NEON f32 GEMM on aarch64; on x86_64 `sgemm_neon::gemm` is a scalar fallback,
        // so keep f32 GEMMs on the SIMD `gemm` crate while allowing AVX-512 VNNI / AVX2 `qgemm` for packed Linears.
        let neon = cfg!(target_arch = "aarch64") && (kind == "neon" || kind == "sdot");
        self.neon.store(neon, Ordering::Relaxed);
        self.sdot.store(sdot, Ordering::Relaxed);
    }

    /// Selects the CPU GEMM (`"sdot"`, `"neon"`, or `"crate"`) now and for later [`Ctx::init`] calls (overrides
    /// `BURN_FAST_GEMM`). Apple Accelerate, when enabled, still takes precedence.
    pub fn set_gemm(&self, kind: &str) -> Result<(), String> {
        let k: &'static str = match kind.trim().to_ascii_lowercase().as_str() {
            "sdot" => "sdot",
            "neon" => "neon",
            "crate" | "gemm" => "crate",
            other => return Err(format!("unknown GEMM kind {other:?} (sdot|neon|crate)")),
        };
        *self.gemm_override.lock().unwrap() = Some(k);
        self.apply_gemm(k);
        Ok(())
    }

    fn apply_attn(&self, kind: &str) {
        self.attn_int8.store(kind == "int8", Ordering::Relaxed);
    }

    /// Selects attention-matmul precision (`"int8"` or `"f32"`) now and for later [`Ctx::init`] calls (overrides
    /// `BURN_FAST_ATTN`). `"int8"` takes effect only while the INT8 GEMM mode is active ([`Ctx::set_gemm`]).
    pub fn set_attn(&self, kind: &str) -> Result<(), String> {
        let k: &'static str = match kind.trim().to_ascii_lowercase().as_str() {
            "int8" | "i8" => "int8",
            "f32" | "fp32" => "f32",
            other => return Err(format!("unknown attention kind {other:?} (int8|f32)")),
        };
        *self.attn_override.lock().unwrap() = Some(k);
        self.apply_attn(k);
        Ok(())
    }

    /// `"int8"` when attention matmuls run through the int8 path, else `"f32"`.
    pub fn attn_kind(&self) -> &'static str {
        if self.attn_int8() { "int8" } else { "f32" }
    }

    fn attn_int8(&self) -> bool {
        self.sdot_mode() && self.attn_int8.load(Ordering::Relaxed)
    }

    /// Reads GEMM / attention choices (host setters -> `BURN_FAST_GEMM` / `BURN_FAST_ATTN` -> `Defaults`),
    /// `BURN_FAST_ATTN_MIN_K` / `BURN_FAST_ATTN_MIN_N`, and `BURN_FAST_GEMM_SPLIT=1`. Call before loading weights.
    pub fn init(&self) {
        let host = *self.gemm_override.lock().unwrap();
        let env = std::env::var("BURN_FAST_GEMM").ok().filter(|v| !v.trim().is_empty());
        self.apply_gemm(host.or(env.as_deref()).unwrap_or(self.d.gemm));
        let host = *self.attn_override.lock().unwrap();
        let env = std::env::var("BURN_FAST_ATTN").ok().filter(|v| !v.trim().is_empty());
        self.apply_attn(host.or(env.as_deref()).unwrap_or(self.d.attn));
        if let Some(k) = std::env::var("BURN_FAST_ATTN_MIN_K").ok().and_then(|v| v.trim().parse().ok()) {
            self.attn_min_k.store(k, Ordering::Relaxed);
        }
        if let Some(n) = std::env::var("BURN_FAST_ATTN_MIN_N").ok().and_then(|v| v.trim().parse().ok()) {
            self.attn_min_n.store(n, Ordering::Relaxed);
        }
        self.split.store(std::env::var("BURN_FAST_GEMM_SPLIT").map(|v| v == "1").unwrap_or(false), Ordering::Relaxed);
    }

    /// Sets sgemm row splitting at runtime: `blocks` row blocks per thread, `0` = off.
    pub fn set_split(&self, blocks: usize) {
        self.split.store(blocks > 0, Ordering::Relaxed);
        self.split_blocks.store(blocks.max(1), Ordering::Relaxed);
    }

    /// Caps the threads the fast ops use (`1` = serial paths).
    pub fn set_max_threads(&self, n: usize) {
        self.max_threads.store(n.max(1), Ordering::Relaxed);
    }

    fn threads(&self) -> usize {
        rayon::current_num_threads().min(self.max_threads.load(Ordering::Relaxed)).max(1)
    }

    fn neon_mode(&self) -> bool {
        !self.accel() && self.neon.load(Ordering::Relaxed)
    }

    fn sdot_mode(&self) -> bool {
        !self.accel() && self.sdot.load(Ordering::Relaxed)
    }

    // ---------------- profiles and diagnostics ----------------

    #[inline]
    fn scope(&self, i: usize) -> Option<prof::Scope> {
        if self.d.profile { prof::scope(i) } else { None }
    }

    #[inline]
    fn region(&self) {
        if self.d.profile {
            prof::region();
        }
    }

    fn linprof(&self) -> &LinProf {
        self.linprof.get_or_init(Default::default)
    }

    fn mmprof(&self) -> &MmProf {
        self.mmprof.get_or_init(Default::default)
    }

    fn check_stats(&self) -> &CheckStats {
        self.check.get_or_init(Default::default)
    }

    /// Turns the per-shape Linear / attention-matmul profile on/off and clears it.
    pub fn set_linear_profile(&self, on: bool) {
        self.linprof().lock().unwrap().clear();
        self.mmprof().lock().unwrap().clear();
        self.linprof_on.store(on, Ordering::Relaxed);
    }

    /// `(shape, calls, total_ns)`, sorted by time descending.
    pub fn linear_profile(&self) -> Vec<(LinShape, u64, u64)> {
        let mut v: Vec<_> = self.linprof().lock().unwrap().iter().map(|(k, (c, ns))| (*k, *c, *ns)).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.2));
        v
    }

    /// `(shape, calls, total_ns)`, sorted by time descending.
    pub fn matmul_profile(&self) -> Vec<(MmShape, u64, u64)> {
        let mut v: Vec<_> = self.mmprof().lock().unwrap().iter().map(|(k, (c, ns))| (*k, *c, *ns)).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.2));
        v
    }

    /// Diagnostics: every INT8 Linear is also run in f32 and the relative error is recorded per `(k, n)`.
    pub fn set_sdot_check(&self, on: bool) {
        self.check_stats().lock().unwrap().clear();
        self.sdot_check.store(on, Ordering::Relaxed);
    }

    /// `((k, n), calls, rel_frobenius_error, mean_activation_crest_factor)`.
    pub fn sdot_check(&self) -> Vec<((usize, usize), u64, f64, f64)> {
        let mut v: Vec<_> = self
            .check_stats()
            .lock()
            .unwrap()
            .iter()
            .map(|(k, (c, e2, y2, cr))| (*k, *c, (e2 / y2.max(1e-30)).sqrt(), cr / *c as f64))
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    // ---------------- static int8 weights ----------------

    fn w8_mode(&self) -> u8 {
        self.w8_env.call_once(|| {
            if let Some(v) = std::env::var("BURN_FAST_W8").ok().and_then(|v| parse_w8(&v)) {
                self.w8.store(v, Ordering::Relaxed);
            }
        });
        self.w8.load(Ordering::Relaxed)
    }

    /// Static int8 weight mode (`BURN_FAST_W8`): `"off"`, `"onnx"` (per-tensor), `"col"` (per-column), or
    /// `"colsm"` (per-column with calibrated SmoothQuant factors). Overrides `BURN_FAST_W8`.
    pub fn set_w8(&self, kind: &str) -> Result<(), String> {
        let v = parse_w8(kind).ok_or_else(|| format!("unknown W8 mode {kind:?} (off|onnx|col|colsm)"))?;
        self.w8_env.call_once(|| {});
        self.w8.store(v, Ordering::Relaxed);
        Ok(())
    }

    /// Active static int8 weight mode: `"off"`, `"onnx"`, `"col"`, or `"colsm"`.
    pub fn w8_kind(&self) -> &'static str {
        ["off", "onnx", "col", "colsm"][self.w8_mode() as usize]
    }

    /// Records per-Linear activation channel maxima on the INT8 path (calibration for `"colsm"`).
    pub fn set_w8_calibrate(&self, on: bool) {
        self.w8_cal.store(on, Ordering::Relaxed);
    }

    /// Builds static int8 copies of every packed Linear for the active mode now and returns `(linears, bytes)`.
    pub fn prepare_w8(&self) -> (usize, usize) {
        let mode = self.w8_mode();
        let ws: Vec<W> =
            self.lin_cache().read().unwrap().values().filter(|w| w.q4.is_some() || w.q8.is_some()).cloned().collect();
        if mode == 0 {
            ws.iter().for_each(|w| *w.st.write().unwrap() = None);
            return (0, 0);
        }
        let alpha = self.sdot_smooth().unwrap_or(DEFAULT_SMOOTH);
        let bytes = ws.iter().map(|w| w.static_w8(mode, alpha).size()).sum();
        (ws.len(), bytes)
    }

    // ---------------- Linear weight cache ----------------

    fn lin_cache(&self) -> &RwLock<HashMap<u64, W>> {
        self.cache.get_or_init(Default::default)
    }

    /// Bytes held by the Linear weight cache: `(f32_bytes_incl_neon_and_bias, packed_int4_bytes)`.
    pub fn cache_bytes(&self) -> (usize, usize) {
        let c = self.lin_cache().read().unwrap();
        c.values().fold((0, 0), |(f, q), w| {
            let f32s = w.w.as_ref().map_or(0, Vec::len)
                + w.b.as_ref().map_or(0, Vec::len)
                + w.packed.get().map_or(0, |p| p.data.len());
            (f + 4 * f32s, q + w.q4.as_ref().map_or(0, |p| p.size()))
        })
    }

    /// Bytes held by packed int8 Linear weights (values + block scales).
    pub fn cache_bytes_int8(&self) -> usize {
        self.lin_cache().read().unwrap().values().map(|w| w.q8.as_ref().map_or(0, |p| p.size())).sum()
    }

    /// Empties this context's Linear weight cache without affecting other contexts.
    pub fn clear_cache(&self) {
        self.lin_cache().write().unwrap().clear();
    }

    fn make_w(&self, w: Vec<f32>, b: Option<Vec<f32>>, k: usize, n: usize) -> W {
        if self.neon_mode() {
            let packed = OnceLock::new();
            let _ = packed.set(sgemm_neon::pack_b(&w, k, n, n));
            Arc::new(LinW::new(None, b, k, n, packed, None, None))
        } else {
            Arc::new(LinW::new(Some(w), b, k, n, OnceLock::new(), None, None))
        }
    }

    // ---------------- sgemm ----------------

    /// `C(m x n) = A(m x k) * B(k x n)`, all row-major and dense.
    fn sgemm_1(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], par: bool) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            c[..m * n].fill(0.0);
            return;
        }
        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        if self.accel() {
            apple::sgemm(m, n, k, a, b, c);
            return;
        }
        if self.neon.load(Ordering::Relaxed) {
            let pb = sgemm_neon::pack_b(b, k, n, n);
            sgemm_neon::gemm(a, m, &pb, c, par && self.threads() > 1);
            return;
        }
        let t = self.threads();
        let p = if par && t > 1 { gemm::Parallelism::Rayon(t) } else { gemm::Parallelism::None };
        // SAFETY: `a` holds `>= m*k`, `b` holds `>= k*n`, `c` holds `>= m*n` floats (checked by callers).
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                n as isize,
                false,
                a.as_ptr(),
                1,
                k as isize,
                b.as_ptr(),
                1,
                n as isize,
                0.0f32,
                1.0f32,
                false,
                false,
                false,
                p,
            )
        };
    }

    /// `C(m x n) = A(m x k) * B(n x k)^T`, all row-major and dense, without allocating a transposed `B`.
    fn sgemm_t_1(&self, m: usize, n: usize, k: usize, a: &[f32], bt: &[f32], c: &mut [f32], par: bool) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            c[..m * n].fill(0.0);
            return;
        }
        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        if self.accel() {
            apple::sgemm_ex(m, n, k, 1.0, a, bt, true, 0.0, c);
            return;
        }
        if self.neon.load(Ordering::Relaxed) {
            let pb = sgemm_neon::pack_b_t(bt, k, n);
            sgemm_neon::gemm(a, m, &pb, c, par && self.threads() > 1);
            return;
        }
        let t = self.threads();
        let p = if par && t > 1 { gemm::Parallelism::Rayon(t) } else { gemm::Parallelism::None };
        // SAFETY: `a` holds `>= m*k`, `bt` holds `>= n*k` (`rhs_cs = k`, `rhs_rs = 1`), `c` holds `>= m*n`.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                n as isize,
                false,
                a.as_ptr(),
                1,
                k as isize,
                bt.as_ptr(),
                k as isize,
                1,
                0.0f32,
                1.0f32,
                false,
                false,
                false,
                p,
            )
        };
    }

    /// `C(m x n) = beta * C + alpha * A(m x k) * B(k x n)`, all row-major and dense.
    fn sgemm_acc_1(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
        par: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if beta == 0.0 {
                c[..m * n].fill(0.0);
            } else {
                c[..m * n].iter_mut().for_each(|v| *v *= beta);
            }
            return;
        }
        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        if self.accel() {
            apple::sgemm_ex(m, n, k, alpha, a, b, false, beta, c);
            return;
        }
        if self.neon.load(Ordering::Relaxed) {
            let pb = sgemm_neon::pack_b(b, k, n, n);
            if beta == 0.0 && alpha == 1.0 {
                sgemm_neon::gemm(a, m, &pb, c, par && self.threads() > 1);
            } else {
                let mut tmp = vec![0f32; m * n];
                sgemm_neon::gemm(a, m, &pb, &mut tmp, par && self.threads() > 1);
                if beta == 0.0 {
                    for (dst, &prod) in c[..m * n].iter_mut().zip(&tmp) {
                        *dst = alpha * prod;
                    }
                } else {
                    for (dst, &prod) in c[..m * n].iter_mut().zip(&tmp) {
                        *dst = beta * *dst + alpha * prod;
                    }
                }
            }
            return;
        }
        let t = self.threads();
        let p = if par && t > 1 { gemm::Parallelism::Rayon(t) } else { gemm::Parallelism::None };
        // SAFETY: `a` holds `>= m*k`, `b` holds `>= k*n`, `c` holds `>= m*n`; `gemm::gemm` computes
        // `dst = dst_scale * dst + ab_scale * (lhs * rhs)`, reading `dst` only when `beta != 0.0`.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                n as isize,
                beta != 0.0,
                a.as_ptr(),
                1,
                k as isize,
                b.as_ptr(),
                1,
                n as isize,
                beta,
                alpha,
                false,
                false,
                false,
                p,
            )
        };
    }

    /// `C(m x n) = A(m x k) * B(k x n)` with this context's GEMM; rows split over Rayon with [`Ctx::set_split`].
    pub fn sgemm(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        let mk = m.checked_mul(k).expect("sgemm: m*k overflow");
        let kn = k.checked_mul(n).expect("sgemm: k*n overflow");
        let mn = m.checked_mul(n).expect("sgemm: m*n overflow");
        assert!(a.len() >= mk && b.len() >= kn && c.len() >= mn, "sgemm: operand lengths");
        if m == 0 || n == 0 {
            return;
        }
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let _p = if self.d.profile { prof::gemm(m, n, k) } else { None };
        let t = self.threads();
        if self.split.load(Ordering::Relaxed) && t > 1 && m >= 32 * t {
            use rayon::prelude::*;
            self.region();
            let rows = m.div_ceil(t * self.split_blocks.load(Ordering::Relaxed)).max(16);
            c[..mn].par_chunks_mut(rows * n).enumerate().for_each(|(i, cc)| {
                let r0 = i * rows;
                let mm = cc.len() / n;
                self.sgemm_1(mm, n, k, &a[r0 * k..(r0 + mm) * k], b, cc, false);
            });
        } else {
            self.sgemm_1(m, n, k, a, b, c, true);
        }
    }

    /// `C(m x n) = A(m x k) * B(n x k)^T` (row-major) without allocating a transposed copy of `B`.
    pub fn sgemm_t(&self, m: usize, n: usize, k: usize, a: &[f32], bt: &[f32], c: &mut [f32]) {
        let mk = m.checked_mul(k).expect("sgemm_t: m*k overflow");
        let nk = n.checked_mul(k).expect("sgemm_t: n*k overflow");
        let mn = m.checked_mul(n).expect("sgemm_t: m*n overflow");
        assert!(a.len() >= mk && bt.len() >= nk && c.len() >= mn, "sgemm_t: operand lengths");
        if m == 0 || n == 0 {
            return;
        }
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let _p = if self.d.profile { prof::gemm(m, n, k) } else { None };
        let t = self.threads();
        if self.split.load(Ordering::Relaxed) && t > 1 && m >= 32 * t {
            use rayon::prelude::*;
            self.region();
            let rows = m.div_ceil(t * self.split_blocks.load(Ordering::Relaxed)).max(16);
            c[..mn].par_chunks_mut(rows * n).enumerate().for_each(|(i, cc)| {
                let r0 = i * rows;
                let mm = cc.len() / n;
                self.sgemm_t_1(mm, n, k, &a[r0 * k..(r0 + mm) * k], bt, cc, false);
            });
        } else {
            self.sgemm_t_1(m, n, k, a, bt, c, true);
        }
    }

    /// `C(m x n) = beta * C(m x n) + alpha * A(m x k) * B(k x n)` (row-major).
    /// When `beta == 0.0`, initial contents of `c` (including `NaN`) are overwritten without reading.
    pub fn sgemm_acc(&self, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
        let mk = m.checked_mul(k).expect("sgemm_acc: m*k overflow");
        let kn = k.checked_mul(n).expect("sgemm_acc: k*n overflow");
        let mn = m.checked_mul(n).expect("sgemm_acc: m*n overflow");
        assert!(a.len() >= mk && b.len() >= kn && c.len() >= mn, "sgemm_acc: operand lengths");
        if m == 0 || n == 0 {
            return;
        }
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let _p = if self.d.profile { prof::gemm(m, n, k) } else { None };
        let t = self.threads();
        if self.split.load(Ordering::Relaxed) && t > 1 && m >= 32 * t {
            use rayon::prelude::*;
            self.region();
            let rows = m.div_ceil(t * self.split_blocks.load(Ordering::Relaxed)).max(16);
            c[..mn].par_chunks_mut(rows * n).enumerate().for_each(|(i, cc)| {
                let r0 = i * rows;
                let mm = cc.len() / n;
                self.sgemm_acc_1(mm, n, k, alpha, &a[r0 * k..(r0 + mm) * k], b, beta, cc, false);
            });
        } else {
            self.sgemm_acc_1(m, n, k, alpha, a, b, beta, c, true);
        }
    }

    // ---------------- host buffers ----------------

    #[cfg(feature = "flex")]
    fn host_gather<const D: usize>(&self, t: Tensor<D>, dims: [usize; D]) -> Result<Vec<f32>, Tensor<D>> {
        use burn::backend::flex::{Flex, FlexTensor};
        if host_copy() {
            return Err(t);
        }
        let ft: FlexTensor = t.try_into_primitive::<Flex>().expect("flex build: tensor lives on Flex");
        let n: usize = dims.iter().product();
        let lay = ft.layout();
        if ft.dtype() != DType::F32
            || n < 1 << 14
            || (ft.is_unique() && lay.is_contiguous() && lay.start_offset() == 0 && ft.bytes().len() == n * 4)
        {
            return Err(Tensor::from_primitive::<Flex>(ft));
        }
        let src: &[f32] = ft.storage::<f32>();
        let mut out: Vec<f32> = vec![0.0f32; n];
        let t = self.threads();
        if let Some((s, e)) = lay.contiguous_offsets() {
            if t > 1 {
                use rayon::prelude::*;
                let ch = n.div_ceil(t * 4).max(1 << 13);
                out.par_chunks_mut(ch).zip(src[s..e].par_chunks(ch)).for_each(|(d, s)| d.copy_from_slice(s));
            } else {
                out.copy_from_slice(&src[s..e]);
            }
            return Ok(out);
        }
        let (shape, strides, off) = (lay.shape().clone(), lay.strides().to_vec(), lay.start_offset() as isize);
        let last = dims[D - 1].max(1);
        let ls = strides[D - 1];
        let gather_chunk = |ci: usize, rows_per: usize, dst: &mut [f32]| {
            let mut row = ci * rows_per;
            for d in dst.chunks_mut(last) {
                let (mut r, mut base) = (row, off);
                for ax in (0..D - 1).rev() {
                    let sz = shape[ax];
                    base += (r % sz) as isize * strides[ax];
                    r /= sz;
                }
                if ls == 1 {
                    d.copy_from_slice(&src[base as usize..base as usize + last]);
                } else {
                    for (j, x) in d.iter_mut().enumerate() {
                        *x = src[(base + j as isize * ls) as usize];
                    }
                }
                row += 1;
            }
        };
        if t > 1 {
            use rayon::prelude::*;
            let ch = n.div_ceil(t * 4).max(1 << 13);
            let rows_per = (ch / last).max(1);
            out.par_chunks_mut(rows_per * last).enumerate().for_each(|(ci, dst)| gather_chunk(ci, rows_per, dst));
        } else {
            gather_chunk(0, n / last, &mut out);
        }
        Ok(out)
    }

    #[cfg(not(feature = "flex"))]
    fn host_gather<const D: usize>(&self, t: Tensor<D>, _dims: [usize; D]) -> Result<Vec<f32>, Tensor<D>> {
        Err(t)
    }

    fn host<const D: usize>(&self, t: Tensor<D>) -> (HostBuf, [usize; D], Device) {
        let _p = self.scope(prof::COPY_IN);
        let device = t.device();
        let dims = t.dims();
        let t = match self.host_gather(t, dims) {
            Ok(v) => return (HostBuf::Vec(v), dims, device),
            Err(t) => t,
        };
        let data = t.into_data();
        if !host_copy() && data.dtype() == DType::F32 {
            let n: usize = dims.iter().product();
            let (bytes, _, _) = data.into_parts();
            if n.checked_mul(4) == Some(bytes.len()) && (bytes.as_ptr() as usize).is_multiple_of(4) {
                return (HostBuf::Bytes(bytes), dims, device);
            }
            let v = TensorData::from_bytes(bytes, dims, DType::F32).try_into_vec::<f32>().expect("f32 tensor");
            return (HostBuf::Vec(v), dims, device);
        }
        let v = data.convert::<f32>().try_into_vec::<f32>().expect("f32 tensor");
        (HostBuf::Vec(v), dims, device)
    }

    fn dev<const D: usize>(&self, v: impl Into<HostBuf>, dims: [usize; D], device: &Device) -> Tensor<D> {
        let _p = self.scope(prof::COPY_OUT);
        match v.into() {
            HostBuf::Bytes(b) => Tensor::from_data(TensorData::from_bytes(b, dims, DType::F32), device),
            HostBuf::Vec(v) => Tensor::from_data(TensorData::new(v, dims), device),
        }
    }

    // ---------------- Linear ----------------

    /// `Linear::forward` (`y = x W + b`, `W: [d_in, d_out]`) through one GEMM; weights cached per weight `ParamId`.
    pub fn linear<const D: usize>(&self, l: &burn::nn::Linear, x: Tensor<D>) -> Tensor<D> {
        let _t = Timer::start(&self.linear_ns);
        let key = l.weight.id.val();
        let cached = self.lin_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
        let w = match cached {
            Some(w) => w,
            None => {
                let wt = l.weight.val();
                let [k, n] = wt.dims();
                let wv = wt.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 weight");
                let bv = l
                    .bias
                    .as_ref()
                    .map(|b| b.val().into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 bias"));
                let w = self.make_w(wv, bv, k, n);
                self.lin_cache().write().unwrap_or_else(|e| e.into_inner()).insert(key, w.clone());
                w
            }
        };
        let (k, n) = (w.k, w.n);
        let (xv, dims, device) = self.host(x);
        assert_eq!(dims[D - 1], k, "linear: input last dim");
        assert!(k > 0, "linear: k must be non-zero");
        let rows = xv.len() / k;
        let par = self.threads() > 1;
        let mut y = vec![0f32; rows.checked_mul(n).expect("linear: output overflow")];
        let mut biased = false;
        let packed = w.q4.is_some() || w.q8.is_some();
        if packed && self.sdot_mode() {
            qgemm::with_parallel(par, || self.linear_sdot(&w, &xv, rows, &mut y));
            biased = true;
        } else if packed {
            SCRATCH.with(|s| {
                let mut s = s.borrow_mut();
                s.resize(k * n, 0.0);
                w.dequantize_into(&mut s[..k * n]);
                if self.neon_mode() {
                    self.gemm_calls.fetch_add(1, Ordering::Relaxed);
                    let pb = sgemm_neon::pack_b(&s[..k * n], k, n, n);
                    sgemm_neon::gemm(&xv, rows, &pb, &mut y, par);
                } else {
                    self.sgemm(rows, n, k, &xv, &s[..k * n], &mut y);
                }
            });
        } else if self.neon_mode() {
            self.gemm_calls.fetch_add(1, Ordering::Relaxed);
            let pb = w.packed.get_or_init(|| sgemm_neon::pack_b(w.w.as_ref().unwrap(), k, n, n));
            sgemm_neon::gemm(&xv, rows, pb, &mut y, par);
        } else {
            self.sgemm(rows, n, k, &xv, w.w.as_ref().expect("plain weight"), &mut y);
        }
        if let Some(b) = w.b.as_ref().filter(|_| !biased) {
            for r in y.chunks_exact_mut(n) {
                for (v, bb) in r.iter_mut().zip(b) {
                    *v += *bb;
                }
            }
        }
        let mut od = dims;
        od[D - 1] = n;
        #[cfg(not(target_family = "wasm"))]
        if self.linprof_on.load(Ordering::Relaxed) {
            let ns = _t.elapsed_ns();
            let mut p = self.linprof().lock().unwrap();
            let e = p.entry((rows, k, n, packed)).or_insert((0, 0));
            e.0 += 1;
            e.1 += ns;
        }
        self.dev(y, od, &device)
    }

    fn linear_sdot(&self, w: &LinW, xv: &[f32], rows: usize, y: &mut [f32]) {
        let (k, n) = (w.k, w.n);
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let b = w.b.as_deref();
        let mode = self.w8_mode();
        if self.w8_cal.load(Ordering::Relaxed) {
            let mut a = w.amax.lock().unwrap();
            a.resize(k, 0.0);
            for row in xv.chunks_exact(k) {
                for (m, v) in a.iter_mut().zip(row) {
                    *m = m.max(v.abs());
                }
            }
        }
        match (&w.q4, &w.q8) {
            _ if mode != 0 => {
                let st = w.static_w8(mode, self.sdot_smooth().unwrap_or(DEFAULT_SMOOTH));
                qgemm::linear_static(xv, rows, &st, b, y, true);
            }
            (Some(q), _) => {
                let prep = w.ws.get_or_init(|| qgemm::Prep::new(q));
                qgemm::linear(xv, rows, q, prep, self.sdot_smooth(), b, y, true);
            }
            (None, Some(q)) => {
                let prep = w.ws.get_or_init(|| qgemm::Prep::new(q));
                qgemm::linear(xv, rows, q, prep, self.sdot_smooth(), b, y, true);
            }
            (None, None) => unreachable!("linear_sdot without a packed weight"),
        }
        if self.sdot_check.load(Ordering::Relaxed) {
            let mut w32 = vec![0f32; k * n];
            w.dequantize_into(&mut w32);
            let mut yr = vec![0f32; rows * n];
            let pb = sgemm_neon::pack_b(&w32, k, n, n);
            sgemm_neon::gemm(xv, rows, &pb, &mut yr, self.threads() > 1);
            let (mut e2, mut y2) = (0f64, 0f64);
            let bias = w.b.as_deref().unwrap_or(&[]);
            for (r, yy) in yr.chunks_exact_mut(n).zip(y.chunks_exact(n)) {
                for ((a, b), bias) in r.iter_mut().zip(yy).zip(bias.iter().chain(std::iter::repeat(&0.0))) {
                    *a += *bias;
                    e2 += ((*a - *b) as f64).powi(2);
                    y2 += (*a as f64).powi(2);
                }
            }
            let crest: f64 = xv
                .chunks_exact(k)
                .map(|r| {
                    let (mx, ss) = r.iter().fold((0f32, 0f64), |(m, s), v| (m.max(v.abs()), s + (*v as f64).powi(2)));
                    mx as f64 / (ss / k as f64).sqrt().max(1e-30)
                })
                .sum::<f64>()
                / rows as f64;
            let mut st = self.check_stats().lock().unwrap();
            let e = st.entry((k, n)).or_insert((0, 0.0, 0.0, 0.0));
            e.0 += 1;
            e.1 += e2;
            e.2 += y2;
            e.3 += crest;
        }
    }

    /// Moves every `Linear`'s weight/bias out of the Burn module into the GEMM cache and leaves a 1-element
    /// placeholder so weights are held once. `BURN_FAST_TAKE=0` leaves the module unchanged.
    pub fn take_linears<M: burn::module::Module>(&self, m: M) -> M {
        if std::env::var("BURN_FAST_TAKE").map(|v| v == "0").unwrap_or(false) {
            return m;
        }
        self.take_packed(m, &mut HashMap::new(), &mut HashMap::new())
    }

    /// [`Ctx::take_linears`], taking packed INT4 / INT8 weights from `q4` / `q8` without materializing lazy
    /// Burn parameters. Matched entries are removed; remaining entries were not `Linear` weights.
    pub fn take_packed<M: burn::module::Module>(
        &self,
        m: M,
        q4: &mut HashMap<String, PackedQ4>,
        q8: &mut HashMap<String, PackedQ8>,
    ) -> M {
        enum Pend {
            F32(u64, Vec<f32>, usize, usize),
            Q4(u64, PackedQ4),
            Q8(u64, PackedQ8),
        }
        struct Taker<'a> {
            path: Vec<(String, bool)>,
            pend: HashMap<String, (Option<Pend>, Option<Vec<f32>>)>,
            q4: &'a mut HashMap<String, PackedQ4>,
            q8: &'a mut HashMap<String, PackedQ8>,
        }
        impl burn::module::ModuleMapper for Taker<'_> {
            fn enter_module(&mut self, name: &str, ty: &str) {
                self.path.push((name.to_string(), ty == "Struct:Linear"));
            }
            fn exit_module(&mut self, _name: &str, _ty: &str) {
                self.path.pop();
            }
            fn map_float<const D: usize>(
                &mut self,
                p: burn::module::Param<Tensor<D>>,
            ) -> burn::module::Param<Tensor<D>> {
                let Some(i) = self.path.iter().rposition(|(_, lin)| *lin) else {
                    return p;
                };
                let field = self.path[i].0.clone();
                if !((D == 2 && field == "weight") || (D == 1 && field == "bias")) {
                    return p;
                }
                let key: String = self.path[..i].iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(".");
                let id = p.id;
                if D == 2
                    && let Some(q) = self.q4.get(&key)
                    && p.lazy_shape().as_slice() == q.dims.as_slice()
                    && let Some(q) = self.q4.remove(&key)
                {
                    let device = p.lazy_device();
                    drop(p);
                    self.pend.entry(key).or_insert((None, None)).0 = Some(Pend::Q4(id.val(), q));
                    return burn::module::Param::initialized(id, Tensor::<D>::zeros([1usize; D], &device));
                }
                if D == 2
                    && let Some(q) = self.q8.get(&key)
                    && p.lazy_shape().as_slice() == q.dims.as_slice()
                    && let Some(q) = self.q8.remove(&key)
                {
                    let device = p.lazy_device();
                    drop(p);
                    self.pend.entry(key).or_insert((None, None)).0 = Some(Pend::Q8(id.val(), q));
                    return burn::module::Param::initialized(id, Tensor::<D>::zeros([1usize; D], &device));
                }
                let t = p.into_value();
                let t = if matches!(t.dtype(), DType::QFloat(_)) { t.dequantize() } else { t };
                let device = t.device();
                let dims = t.dims();
                let v = t.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 param");
                let e = self.pend.entry(key).or_insert((None, None));
                if D == 2 {
                    e.0 = Some(Pend::F32(id.val(), v, dims[0], dims[1]));
                } else {
                    e.1 = Some(v);
                }
                burn::module::Param::initialized(id, Tensor::<D>::zeros([1usize; D], &device))
            }
        }
        let mut t = Taker { path: vec![], pend: HashMap::new(), q4, q8 };
        let m = m.map(&mut t);
        let mut c = self.lin_cache().write().unwrap();
        for (key, (w, b)) in t.pend {
            let w = w.unwrap_or_else(|| panic!("take_linears: bias without weight at {key}"));
            let (id, lw) = match w {
                Pend::F32(id, w, k, n) => (id, self.make_w(w, b, k, n)),
                Pend::Q4(id, q) => {
                    let (k, n) = (q.dims[0], q.dims[1]);
                    (id, Arc::new(LinW::new(None, b, k, n, OnceLock::new(), Some(q), None)))
                }
                Pend::Q8(id, q) => {
                    let (k, n) = (q.dims[0], q.dims[1]);
                    (id, Arc::new(LinW::new(None, b, k, n, OnceLock::new(), None, Some(q))))
                }
            };
            if c.insert(id, lw).is_some() {
                eprintln!("take_linears: duplicate ParamId {id}");
            }
        }
        drop(c);
        m
    }

    // ---------------- batched matmul ----------------

    /// Batched matmul through one GEMM per batch (`b` or `a` broadcast over batch); optional INT8 path when
    /// [`Ctx::set_attn`] selects `"int8"`.
    pub fn fmatmul<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        let _t = Timer::start(&self.matmul_ns);
        let _p = self.scope(prof::BMM);
        let (ad, bd) = (a.dims(), b.dims());
        let (m, k, n) = (ad[D - 2], ad[D - 1], bd[D - 1]);
        assert_eq!(bd[D - 2], k, "matmul inner dim");
        let ab: usize = ad[..D - 2].iter().product();
        let bb: usize = bd[..D - 2].iter().product();
        let same = ad[..D - 2] == bd[..D - 2];
        if !(same || bb == 1 || ab == 1) {
            return a.matmul(b);
        }
        let mut od = if ab >= bb { ad } else { bd };
        od[D - 2] = m;
        od[D - 1] = n;
        let batch = ab.max(bb);
        let ((av, _, device), (bv, _, _)) = {
            let _copy = Timer::start(&self.matmul_copy_ns);
            (self.host(a), self.host(b))
        };
        let out_len = batch.checked_mul(m).and_then(|v| v.checked_mul(n)).expect("fmatmul: output size overflow");
        let mut c = vec![0f32; out_len];
        let prof = self.linprof_on.load(Ordering::Relaxed).then(std::time::Instant::now);
        let int8 = self.attn_int8()
            && k >= self.attn_min_k.load(Ordering::Relaxed)
            && n >= self.attn_min_n.load(Ordering::Relaxed);
        if int8 {
            qgemm::with_parallel(self.threads() > 1, || {
                qgemm::bmm(&av, &bv, batch, m, k, n, ab == 1, bb == 1, &mut c, true);
            });
            if self.sdot_check.load(Ordering::Relaxed) {
                let mut r = vec![0f32; out_len];
                self.f32_bmm(&av, &bv, ab, bb, batch, m, k, n, &mut r);
                let (e2, y2) = c
                    .iter()
                    .zip(&r)
                    .fold((0f64, 0f64), |(e, y), (a, b)| (e + ((a - b) as f64).powi(2), y + (*b as f64).powi(2)));
                let mut st = self.check_stats().lock().unwrap();
                let e = st.entry((usize::MAX - k, n)).or_insert((0, 0.0, 0.0, 0.0));
                *e = (e.0 + 1, e.1 + e2, e.2 + y2, e.3 + m as f64);
            }
        } else {
            self.f32_bmm(&av, &bv, ab, bb, batch, m, k, n, &mut c);
        }
        if let Some(t0) = prof {
            let mut p = self.mmprof().lock().unwrap();
            let e = p.entry((batch, m, k, n, int8)).or_insert((0, 0));
            *e = (e.0 + 1, e.1 + t0.elapsed().as_nanos() as u64);
        }
        let _copy = Timer::start(&self.matmul_copy_ns);
        self.dev(c, od, &device)
    }

    #[allow(clippy::too_many_arguments)]
    fn f32_bmm(
        &self,
        av: &[f32],
        bv: &[f32],
        ab: usize,
        bb: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        c: &mut [f32],
    ) {
        if batch == 0 || m == 0 || n == 0 {
            return;
        }
        if bb == 1 && ab > 1 {
            self.sgemm(ab * m, n, k, av, bv, c);
            return;
        }
        let t = self.threads();
        let one = |i: usize, cc: &mut [f32]| {
            let ai = if ab == 1 { 0 } else { i };
            let bi = if bb == 1 { 0 } else { i };
            self.sgemm_1(m, n, k, &av[ai * m * k..(ai + 1) * m * k], &bv[bi * k * n..(bi + 1) * k * n], cc, false);
        };
        if self.d.bmm_row_split && t > 1 && batch > 1 && batch < 2 * t && m >= 64 {
            use rayon::prelude::*;
            self.region();
            let rb = m.div_ceil((2 * t * map_chunks()).div_ceil(batch)).max(8);
            c.par_chunks_mut(m * n).enumerate().for_each(|(i, cc)| {
                let ai = if ab == 1 { 0 } else { i };
                let bi = if bb == 1 { 0 } else { i };
                let (a_i, b_i) = (&av[ai * m * k..(ai + 1) * m * k], &bv[bi * k * n..(bi + 1) * k * n]);
                cc.par_chunks_mut(rb * n).enumerate().for_each(|(j, cr)| {
                    let rows = cr.len() / n;
                    self.sgemm_1(rows, n, k, &a_i[j * rb * k..(j * rb + rows) * k], b_i, cr, false);
                });
            });
        } else if t > 1 && batch > 1 {
            use rayon::prelude::*;
            self.region();
            c.par_chunks_mut(m * n).enumerate().for_each(|(i, cc)| one(i, cc));
        } else {
            for (i, cc) in c.chunks_mut(m * n).enumerate() {
                one(i, cc);
            }
        }
        self.gemm_calls.fetch_add(batch, Ordering::Relaxed);
    }

    // ---------------- element-wise ----------------

    /// Runs `f` over `v`, in parallel chunks when the pool has >1 thread and the tensor is large.
    fn map_inplace(&self, v: &mut [f32], f: impl Fn(&mut [f32]) + Sync + Send) {
        let t = self.threads();
        if t > 1 && v.len() >= 1 << 15 {
            use rayon::prelude::*;
            self.region();
            let ch = if self.d.fine_chunks {
                v.len().div_ceil(t * map_chunks()).max(4096).next_multiple_of(16)
            } else {
                v.len().div_ceil(t).next_multiple_of(16)
            };
            v.par_chunks_mut(ch).for_each(&f);
        } else {
            f(v);
        }
    }

    fn par_rows(&self, v: &mut [f32], n: usize, rows: impl Fn(&mut [f32]) + Sync + Send) {
        let t = self.threads();
        let nrows = v.len() / n.max(1);
        if t > 1 && v.len() >= 1 << 15 && nrows >= t {
            use rayon::prelude::*;
            self.region();
            let per = nrows.div_ceil(t);
            v.par_chunks_mut(per * n).for_each(rows);
        } else {
            rows(v);
        }
    }

    fn unary<const D: usize>(&self, t: Tensor<D>, f: fn(&mut [f32])) -> Tensor<D> {
        let _p = self.scope(prof::UNARY);
        let (mut v, d, device) = self.host(t);
        self.map_inplace(&mut v, f);
        self.dev(v, d, &device)
    }

    pub fn fexp<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        self.unary(t, exp_slice)
    }

    pub fn flog<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        self.unary(t, log_slice)
    }

    pub fn ftanh<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        self.unary(t, tanh_slice)
    }

    /// `x^2` / `x^-0.5` / `x^0.5` fast paths for constant scalar exponents.
    pub fn fpow<const D: usize, const E: usize>(&self, t: Tensor<D>, c: Tensor<E>) -> Tensor<D> {
        let cv = c.into_data().convert::<f32>().try_into_vec::<f32>().expect("pow exponent");
        assert_eq!(cv.len(), 1, "fpow: only scalar exponents are supported");
        let e = cv[0];
        let (mut v, d, device) = self.host(t);
        if e == 2.0 {
            self.map_inplace(&mut v, |s: &mut [f32]| s.iter_mut().for_each(|x| *x *= *x));
        } else if e == -0.5 {
            self.map_inplace(&mut v, |s: &mut [f32]| s.iter_mut().for_each(|x| *x = 1.0 / x.sqrt()));
        } else if e == 0.5 {
            self.map_inplace(&mut v, |s: &mut [f32]| s.iter_mut().for_each(|x| *x = x.sqrt()));
        } else if e == 1.0 {
        } else {
            self.map_inplace(&mut v, |s: &mut [f32]| s.iter_mut().for_each(|x| *x = x.powf(e)));
        }
        self.dev(v, d, &device)
    }

    /// `a + b` split across threads on Flex f32 tensors, falling back to Burn's op otherwise.
    pub fn fadd<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 0) {
            Ok(t) => t,
            Err((a, b)) => a.add(b),
        }
    }

    /// `a - b`, as [`Ctx::fadd`].
    pub fn fsub<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 1) {
            Ok(t) => t,
            Err((a, b)) => a.sub(b),
        }
    }

    /// `a * b`, as [`Ctx::fadd`].
    pub fn fmul<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 2) {
            Ok(t) => t,
            Err((a, b)) => a.mul(b),
        }
    }

    #[cfg(not(feature = "flex"))]
    fn binop_par<const D: usize>(
        &self,
        a: Tensor<D>,
        b: Tensor<D>,
        _op: u8,
    ) -> Result<Tensor<D>, (Tensor<D>, Tensor<D>)> {
        Err((a, b))
    }

    #[cfg(feature = "flex")]
    fn binop_par<const D: usize>(
        &self,
        a: Tensor<D>,
        b: Tensor<D>,
        op: u8,
    ) -> Result<Tensor<D>, (Tensor<D>, Tensor<D>)> {
        use burn::backend::flex::{Flex, FlexTensor, Layout};
        let (ad, bd) = (a.dims(), b.dims());
        let n: usize = ad.iter().product();
        if binop_serial() || n < 1 << 15 || (0..D).any(|i| bd[i] != ad[i] && bd[i] != 1) {
            return Err((a, b));
        }
        let fa: FlexTensor = a.try_into_primitive::<Flex>().expect("flex build: tensor lives on Flex");
        let fb: FlexTensor = b.try_into_primitive::<Flex>().expect("flex build: tensor lives on Flex");
        let back = |fa: FlexTensor, fb: FlexTensor| {
            Err((Tensor::from_primitive::<Flex>(fa), Tensor::from_primitive::<Flex>(fb)))
        };
        if fa.dtype() != DType::F32 || fb.dtype() != DType::F32 {
            return back(fa, fb);
        }
        let Some((bs, be)) = fb.layout().contiguous_offsets() else {
            return back(fa, fb);
        };
        let a_dense = fa.layout().contiguous_offsets() == Some((0, n));
        if !a_dense && fa.layout().contiguous_offsets().is_none() {
            return back(fa, fb);
        }
        let last = ad[D - 1].max(1);
        let b_last = if bd[D - 1] == 1 { 0usize } else { 1 };
        let mut bstr = [0usize; D];
        let mut s = 1usize;
        for i in (0..D).rev() {
            bstr[i] = if bd[i] == 1 { 0 } else { s };
            s *= bd[i];
        }
        let row_base = move |mut r: usize| -> usize {
            let mut off = 0;
            for ax in (0..D - 1).rev() {
                off += (r % ad[ax]) * bstr[ax];
                r /= ad[ax];
            }
            off
        };
        #[inline(always)]
        fn kern<const OP: u8>(d: &mut [f32], x: Option<&[f32]>, y: &[f32]) {
            #[inline(always)]
            fn f<const OP: u8>(a: f32, b: f32) -> f32 {
                match OP {
                    0 => a + b,
                    1 => a - b,
                    _ => a * b,
                }
            }
            match (x, y.len()) {
                (None, 1) => {
                    let c = y[0];
                    d.iter_mut().for_each(|d| *d = f::<OP>(*d, c))
                }
                (None, _) => d.iter_mut().zip(y).for_each(|(d, y)| *d = f::<OP>(*d, *y)),
                (Some(x), 1) => {
                    let c = y[0];
                    d.iter_mut().zip(x).for_each(|(d, x)| *d = f::<OP>(*x, c))
                }
                (Some(x), _) => d.iter_mut().zip(x).zip(y).for_each(|((d, x), y)| *d = f::<OP>(*x, *y)),
            }
        }
        let apply = move |d: &mut [f32], x: Option<&[f32]>, y: &[f32]| match op {
            0 => kern::<0>(d, x, y),
            1 => kern::<1>(d, x, y),
            _ => kern::<2>(d, x, y),
        };
        let t = self.threads();
        let rows_per = (n.div_ceil(t * map_chunks()).max(4096) / last).max(1);
        let yb = &fb.storage::<f32>()[bs..be];
        let ylen = if b_last == 1 { last } else { 1 };
        let run = |dst: &mut [f32], src: Option<&[f32]>| {
            let chunk_fn = |ci: usize, d: &mut [f32]| {
                let r0 = ci * rows_per;
                for (j, dr) in d.chunks_mut(last).enumerate() {
                    let o = row_base(r0 + j);
                    let y = &yb[o..o + ylen];
                    let k = (r0 + j) * last;
                    apply(dr, src.map(|s| &s[k..k + last]), y)
                }
            };
            if t > 1 {
                use rayon::prelude::*;
                dst.par_chunks_mut(rows_per * last).enumerate().for_each(|(ci, d)| chunk_fn(ci, d));
            } else {
                chunk_fn(0, dst);
            }
        };
        let mut fa = fa;
        if a_dense && fa.is_unique() && fa.bytes().len() == n * 4 {
            let dst = fa.try_storage_mut::<f32>().expect("unique");
            run(dst, None);
            drop(fb);
            return Ok(Tensor::from_primitive::<Flex>(fa));
        }
        let (as_, ae) = fa.layout().contiguous_offsets().expect("checked");
        let mut out: Vec<f32> = vec![0.0f32; n];
        run(&mut out, Some(&fa.storage::<f32>()[as_..ae]));
        let shape = fa.layout().shape().clone();
        drop((fa, fb));
        let t = FlexTensor::new(burn::tensor::Bytes::from_elems(out), Layout::contiguous(shape), DType::F32);
        Ok(Tensor::from_primitive::<Flex>(t))
    }

    /// Gathers a strided view into a contiguous buffer in parallel; returns `t` unchanged when already contiguous.
    pub fn contig<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        let device = t.device();
        let dims = t.dims();
        match self.host_gather(t, dims) {
            Ok(v) => self.dev(v, dims, &device),
            Err(t) => t,
        }
    }

    /// Logistic sigmoid.
    pub fn sigmoid<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        let _p = self.scope(prof::SIGMOID);
        let (mut v, d, device) = self.host(t);
        self.map_inplace(&mut v, sigmoid_slice);
        self.dev(v, d, &device)
    }

    /// Softmax along `dim` (vectorised when `dim` is the last axis).
    pub fn softmax<const D: usize>(&self, t: Tensor<D>, dim: usize) -> Tensor<D> {
        let _timer = OpTimer::start(&self.op_ns[4]);
        if dim != D - 1 {
            return burn::tensor::activation::softmax(t, dim);
        }
        let _p = self.scope(prof::SOFTMAX);
        let (mut v, d, device) = self.host(t);
        let n = d[D - 1];
        let rows = |c: &mut [f32]| {
            for r in c.chunks_exact_mut(n) {
                let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s = exp_shift_sum(r, m);
                let inv = 1.0 / s;
                r.iter_mut().for_each(|x| *x *= inv);
            }
        };
        self.par_rows(&mut v, n, rows);
        self.dev(v, d, &device)
    }

    /// Fused SwooshL/SwooshR: `w = log(one + exp(x - a))` (or `x - a` where `+inf`), `y = w - x * b - d`.
    pub fn swoosh<const D: usize>(
        &self,
        x: Tensor<D>,
        a: Tensor<1>,
        b: Tensor<1>,
        one: Tensor<1>,
        d: Tensor<1>,
    ) -> Tensor<D> {
        let _timer = OpTimer::start(&self.op_ns[3]);
        let _p = self.scope(prof::SWOOSH);
        let (a, b, one, d) = (scalar1(a), scalar1(b), scalar1(one), scalar1(d));
        let softplus = self.d.swoosh_softplus && !swoosh_exact();
        let (mut v, dims, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| swoosh_slice(s, a, b, one, d, softplus));
        self.dev(v, dims, &device)
    }

    /// Fused BiasNorm: `y = x * (mean_last((x - bias)^2))^e2 * scale` (`e1 == 2`, `e2 == -0.5`).
    pub fn bias_norm<const D: usize>(
        &self,
        x: Tensor<D>,
        bias: Tensor<1>,
        e1: Tensor<1>,
        e2: Tensor<1>,
        scale: Tensor<1>,
    ) -> Tensor<D> {
        let _timer = OpTimer::start(&self.op_ns[5]);
        let _p = self.scope(prof::BIAS_NORM);
        let (bias, e1, e2, scale) = (vec1(bias), scalar1(e1), scalar1(e2), vec1(scale));
        assert!(e1 == 2.0 && e2 == -0.5 && scale.len() == 1, "bias_norm: unexpected constants");
        let s = scale[0];
        let (mut v, dims, device) = self.host(x);
        let n = dims[D - 1];
        assert_eq!(bias.len(), n, "bias_norm: bias length");
        let rows = |c: &mut [f32]| {
            for r in c.chunks_exact_mut(n) {
                let mut acc = 0f32;
                for (xv, b) in r.iter().zip(&bias) {
                    let d = *xv - *b;
                    acc += d * d;
                }
                let m = (1.0 / (acc / n as f32).sqrt()) * s;
                r.iter_mut().for_each(|xv| *xv *= m);
            }
        };
        self.par_rows(&mut v, n, rows);
        self.dev(v, dims, &device)
    }

    /// Fused Bypass: `y = base + (x - base) * c` (`c` per channel along last axis, or scalar).
    pub fn bypass<const D: usize>(&self, base: Tensor<D>, x: Tensor<D>, c: Tensor<1>) -> Tensor<D> {
        let _timer = OpTimer::start(&self.op_ns[5]);
        let _p = self.scope(prof::BYPASS);
        let c = vec1(c);
        let (bv, dims, device) = self.host(base);
        let (mut v, xd, _) = self.host(x);
        assert_eq!(dims, xd, "bypass: shapes");
        let n = dims[D - 1];
        assert!(c.len() == n || c.len() == 1, "bypass: scale length");
        let cc: Vec<f32> = if c.len() == n { c } else { vec![c[0]; n] };
        let t = self.threads();
        let f = |(xr, br): (&mut [f32], &[f32])| {
            for ((xv, b), s) in xr.iter_mut().zip(br).zip(&cc) {
                *xv = *b + (*xv - *b) * *s;
            }
        };
        if t > 1 && v.len() >= 1 << 15 {
            use rayon::prelude::*;
            self.region();
            v.par_chunks_mut(n).zip(bv.par_chunks(n)).for_each(f);
        } else {
            v.chunks_mut(n).zip(bv.chunks(n)).for_each(f);
        }
        self.dev(v, dims, &device)
    }

    /// Fused GLU: splits the last axis into halves `a | g` and computes `y = a * sigmoid(g)`.
    pub fn glu<const D: usize>(&self, x: Tensor<D>, half: usize) -> Tensor<D> {
        let _timer = OpTimer::start(&self.op_ns[2]);
        let (v, mut dims, device) = self.host(x);
        let n = dims[D - 1];
        assert_eq!(n, 2 * half, "glu: last axis must be 2 x half");
        let rows = v.len() / n.max(1);
        let mut out = vec![0f32; rows * half];
        let f = |(o, r): (&mut [f32], &[f32])| {
            for (orow, xrow) in o.chunks_exact_mut(half).zip(r.chunks_exact(n)) {
                orow.copy_from_slice(&xrow[half..]);
                sigmoid_slice(orow);
                for (y, a) in orow.iter_mut().zip(&xrow[..half]) {
                    *y *= *a;
                }
            }
        };
        let th = self.threads();
        if th > 1 && v.len() >= 1 << 15 && rows >= th {
            use rayon::prelude::*;
            self.region();
            let per = rows.div_ceil(th);
            out.par_chunks_mut(per * half).zip(v.par_chunks(per * n)).for_each(f);
        } else {
            f((&mut out, &v));
        }
        dims[D - 1] = half;
        self.dev(out, dims, &device)
    }

    /// Fused exact-erf GELU: `y = x * (erf(x / c) + one) * half`. `BURN_FAST_UNFUSE=gelu` uses Burn's unfused ops.
    pub fn gelu<const D: usize>(&self, x: Tensor<D>, c: Tensor<1>, one: Tensor<1>, half: Tensor<1>) -> Tensor<D> {
        if unfused("gelu") {
            let u = |c: Tensor<1>| c.unsqueeze_dims::<D>(&[0isize, 1isize]);
            return x.clone().mul(x.div(u(c)).erf().add(u(one))).mul(u(half));
        }
        let _timer = OpTimer::start(&self.op_ns[1]);
        let (c, one, half) = (scalar1(c), scalar1(one), scalar1(half));
        let inv_c = 1.0 / c;
        let (mut v, dims, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            const B: usize = 256;
            let (mut e, mut tb) = ([0f32; B], [0f32; B]);
            for blk in s.chunks_mut(B) {
                let k = blk.len();
                e[..k].copy_from_slice(blk);
                erf_block(&mut e[..k], &mut tb[..k], inv_c);
                for (x, ec) in blk.iter_mut().zip(&e[..k]) {
                    let erf = if *x >= 0.0 { 1.0 - *ec } else { *ec - 1.0 };
                    *x = (*x * (erf + one)) * half;
                }
            }
        });
        self.dev(v, dims, &device)
    }

    /// Fused layer-scale residual: `res (B, C, T) + transpose(scale * y (B, T, C))` without materializing transpose.
    /// `BURN_FAST_UNFUSE=scale` uses Burn's unfused ops.
    pub fn scale_add_t(&self, res: Tensor<3>, y: Tensor<3>, scale: Tensor<1>) -> Tensor<3> {
        if unfused("scale") {
            return res.add(scale.unsqueeze_dims::<3>(&[0isize, 1isize]).mul(y).permute([0, 2, 1]));
        }
        let _timer = OpTimer::start(&self.op_ns[2]);
        let s = vec1(scale);
        let (mut r, dims, device) = self.host(res);
        let (yv, yd, _) = self.host(y);
        let [b, c, tt] = dims;
        assert_eq!(yd, [b, tt, c], "scale_add_t: shapes");
        assert_eq!(s.len(), c, "scale_add_t: scale length");
        for bi in 0..b {
            let (rb, yb) = (&mut r[bi * c * tt..(bi + 1) * c * tt], &yv[bi * c * tt..(bi + 1) * c * tt]);
            for t0 in (0..tt).step_by(16) {
                let t1 = (t0 + 16).min(tt);
                for (ci, &sc) in s.iter().enumerate() {
                    let row = &mut rb[ci * tt..ci * tt + tt];
                    for ti in t0..t1 {
                        row[ti] += sc * yb[ti * c + ci];
                    }
                }
            }
        }
        self.dev(r, dims, &device)
    }

    /// Fused LayerNorm over the last axis. `BURN_FAST_UNFUSE=ln` runs Burn's module.
    pub fn layer_norm<const D: usize>(&self, ln: &burn::nn::LayerNorm, eps: f32, x: Tensor<D>) -> Tensor<D> {
        if unfused("ln") {
            return ln.forward(x);
        }
        let _timer = OpTimer::start(&self.op_ns[0]);
        let g = vec1(ln.gamma.val());
        let bta = ln.beta.as_ref().map(|b| vec1(b.val()));
        let (mut v, dims, device) = self.host(x);
        let n = dims[D - 1];
        assert_eq!(g.len(), n, "layer_norm: gamma length");
        let rows = |c: &mut [f32]| {
            for r in c.chunks_exact_mut(n) {
                let mean = r.iter().sum::<f32>() / n as f32;
                let var = r.iter().map(|x| (*x - mean) * (*x - mean)).sum::<f32>() / n as f32;
                let inv = 1.0 / (var + eps).sqrt();
                match &bta {
                    Some(bv) => r.iter_mut().zip(&g).zip(bv).for_each(|((x, g), b)| *x = (*x - mean) * inv * *g + *b),
                    None => r.iter_mut().zip(&g).for_each(|(x, g)| *x = (*x - mean) * inv * *g),
                }
            }
        };
        self.par_rows(&mut v, n, rows);
        self.dev(v, dims, &device)
    }
}

#[cfg(all(feature = "apple-amx", target_arch = "aarch64", target_vendor = "apple"))]
fn apple_amx_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut buf = [0u8; 128];
        let mut len = buf.len();
        let name = c"machdep.cpu.brand_string";
        // SAFETY: `name` is a valid NUL-terminated C string; `buf` is writable for `len` bytes;
        // `newp` is null and `newlen` is 0 (read-only `sysctlbyname` query).
        let rc = unsafe { sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null(), 0) };
        if rc != 0 || len == 0 {
            return false;
        }
        let used = len.min(buf.len());
        let brand = std::str::from_utf8(&buf[..used]).unwrap_or("").trim_end_matches('\0');
        brand.contains("Apple M1") || brand.contains("Apple M2") || brand.contains("Apple M3")
    })
}

fn parse_w8(v: &str) -> Option<u8> {
    match v.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "0" | "call" => Some(0),
        "onnx" | "tensor" => Some(1),
        "col" | "column" => Some(2),
        "colsm" | "col-smooth" => Some(3),
        _ => None,
    }
}

fn host_copy() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var("BURN_FAST_HOST_COPY").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(feature = "flex")]
fn binop_serial() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var("BURN_FAST_BINOP").is_ok_and(|v| v.trim() == "serial"))
}

fn map_chunks() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("BURN_FAST_MAP_CHUNKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).max(1)
    })
}

fn swoosh_exact() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("BURN_FAST_SWOOSH").is_ok_and(|v| v.trim() == "exact"))
}

#[cfg(not(target_family = "wasm"))]
fn unfused(op: &str) -> bool {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(|| std::env::var("BURN_FAST_UNFUSE").unwrap_or_default()).split(',').any(|x| x == op)
}
#[cfg(target_family = "wasm")]
fn unfused(_op: &str) -> bool {
    false
}

struct Timer<'a> {
    #[cfg(not(target_family = "wasm"))]
    c: &'a AtomicU64,
    #[cfg(not(target_family = "wasm"))]
    t0: std::time::Instant,
    #[cfg(target_family = "wasm")]
    _c: std::marker::PhantomData<&'a AtomicU64>,
}

impl<'a> Timer<'a> {
    #[inline]
    #[allow(unused_variables)]
    fn start(c: &'a AtomicU64) -> Self {
        #[cfg(not(target_family = "wasm"))]
        return Timer { c, t0: std::time::Instant::now() };
        #[cfg(target_family = "wasm")]
        Timer { _c: std::marker::PhantomData }
    }

    #[cfg(not(target_family = "wasm"))]
    fn elapsed_ns(&self) -> u64 {
        self.t0.elapsed().as_nanos() as u64
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for Timer<'_> {
    fn drop(&mut self) {
        self.c.fetch_add(self.elapsed_ns(), Ordering::Relaxed);
    }
}

type OpTimer<'a> = Timer<'a>;

/// A tensor's f32 values on the host, reusing a uniquely owned contiguous Flex buffer in place when aligned.
/// `BURN_FAST_HOST_COPY=1` restores the copying path.
pub(crate) enum HostBuf {
    Bytes(burn::tensor::Bytes),
    Vec(Vec<f32>),
}

impl std::ops::Deref for HostBuf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            HostBuf::Bytes(b) => {
                if b.is_empty() {
                    return &[];
                }
                // SAFETY: Checked 4-byte aligned in `host`; length is whole f32s (`n * 4 == bytes.len()`).
                unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len() / 4) }
            }
            HostBuf::Vec(v) => v,
        }
    }
}

impl std::ops::DerefMut for HostBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        match self {
            HostBuf::Bytes(b) => {
                let m: &mut [u8] = b;
                if m.is_empty() {
                    return &mut [];
                }
                assert!((m.as_ptr() as usize).is_multiple_of(4), "HostBuf: misaligned buffer");
                // SAFETY: Alignment verified above; length is whole f32s; exclusive access from `&mut self`.
                unsafe { std::slice::from_raw_parts_mut(m.as_mut_ptr().cast::<f32>(), m.len() / 4) }
            }
            HostBuf::Vec(v) => v,
        }
    }
}

impl From<Vec<f32>> for HostBuf {
    fn from(v: Vec<f32>) -> Self {
        HostBuf::Vec(v)
    }
}

/// A cached Linear weight: f32 (plain or NEON-packed) or packed int4 / int8.
pub struct LinW {
    w: Option<Vec<f32>>,
    b: Option<Vec<f32>>,
    k: usize,
    n: usize,
    packed: OnceLock<sgemm_neon::PackedB>,
    q4: Option<PackedQ4>,
    q8: Option<PackedQ8>,
    ws: OnceLock<qgemm::Prep>,
    st: RwLock<Option<(u8, Arc<qgemm::Static>)>>,
    amax: Mutex<Vec<f32>>,
}
type W = Arc<LinW>;

impl LinW {
    fn new(
        w: Option<Vec<f32>>,
        b: Option<Vec<f32>>,
        k: usize,
        n: usize,
        packed: OnceLock<sgemm_neon::PackedB>,
        q4: Option<PackedQ4>,
        q8: Option<PackedQ8>,
    ) -> Self {
        LinW { w, b, k, n, packed, q4, q8, ws: OnceLock::new(), st: RwLock::new(None), amax: Mutex::new(Vec::new()) }
    }

    fn dequantize_into(&self, out: &mut [f32]) {
        match (&self.q4, &self.q8) {
            (Some(q), _) => q.dequantize_into(out),
            (None, Some(q)) => q.dequantize_into(out),
            (None, None) => unreachable!("dequantize_into without a packed weight"),
        }
    }

    fn static_w8(&self, mode: u8, alpha: f32) -> Arc<qgemm::Static> {
        if let Some((m, s)) = self.st.read().unwrap().as_ref()
            && *m == mode
        {
            return s.clone();
        }
        let mut g = self.st.write().unwrap();
        if let Some((m, s)) = g.as_ref()
            && *m == mode
        {
            return s.clone();
        }
        *g = None;
        fn build<S: qgemm::Source + ?Sized>(q: &S, mode: u8, amax: &[f32], alpha: f32) -> qgemm::Static {
            if mode == 3 && amax.len() == q.k() {
                let prep = qgemm::Prep::new(q);
                let c = qgemm::Static::factors(amax, &prep.wrow, alpha);
                return qgemm::Static::smoothed(q, &c);
            }
            qgemm::Static::new(q, mode == 1)
        }
        let amax = self.amax.lock().unwrap().clone();
        let s = Arc::new(match (&self.q4, &self.q8) {
            (Some(q), _) => build(q, mode, &amax, alpha),
            (None, Some(q)) => build(q, mode, &amax, alpha),
            (None, None) => unreachable!("static_w8 without a packed weight"),
        });
        *g = Some((mode, s.clone()));
        s
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
mod apple {
    use std::ffi::c_int;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            ta: c_int,
            tb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
        fn cblas_sgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            incx: c_int,
            beta: f32,
            y: *mut f32,
            incy: c_int,
        );
    }

    /// `C(m x n) = beta * C + alpha * A(m x k) * op(B)(k x n)`, row-major.
    /// Dispatches `m == 1` to `cblas_sgemv` and `m > 1` to `cblas_sgemm`.
    pub fn sgemm_ex(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        trans_b: bool,
        beta: f32,
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 {
            return;
        }
        assert!(
            m <= c_int::MAX as usize && n <= c_int::MAX as usize && k <= c_int::MAX as usize,
            "accelerate sgemm_ex: dim exceeds c_int::MAX"
        );
        let mk = m.checked_mul(k).expect("accelerate sgemm_ex: m*k overflow");
        let kn = k.checked_mul(n).expect("accelerate sgemm_ex: k*n overflow");
        let mn = m.checked_mul(n).expect("accelerate sgemm_ex: m*n overflow");
        assert!(a.len() >= mk && b.len() >= kn && c.len() >= mn, "accelerate sgemm_ex: operand lengths");
        if k == 0 {
            if beta == 0.0 {
                c[..mn].fill(0.0);
            } else {
                c[..mn].iter_mut().for_each(|v| *v *= beta);
            }
            return;
        }
        if m == 1 {
            let (trans, rows, cols, lda) = if trans_b {
                (CBLAS_NO_TRANS, n as c_int, k as c_int, k as c_int)
            } else {
                (CBLAS_TRANS, k as c_int, n as c_int, n as c_int)
            };
            // SAFETY: Bounds `a.len() >= k`, `b.len() >= k*n`, `c.len() >= n` and `<= c_int::MAX` verified above;
            // `b` is row-major `rows x cols` with leading dim `lda`; `incx == incy == 1`.
            unsafe {
                cblas_sgemv(
                    CBLAS_ROW_MAJOR,
                    trans,
                    rows,
                    cols,
                    alpha,
                    b.as_ptr(),
                    lda,
                    a.as_ptr(),
                    1,
                    beta,
                    c.as_mut_ptr(),
                    1,
                );
            }
            return;
        }
        let (tb, ldb) = if trans_b { (CBLAS_TRANS, k as c_int) } else { (CBLAS_NO_TRANS, n as c_int) };
        // SAFETY: Bounds `a.len() >= m*k`, `b.len() >= k*n`, `c.len() >= m*n` and `<= c_int::MAX` verified above;
        // row-major dense matrices with matching leading dimensions.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                tb,
                m as c_int,
                n as c_int,
                k as c_int,
                alpha,
                a.as_ptr(),
                k as c_int,
                b.as_ptr(),
                ldb,
                beta,
                c.as_mut_ptr(),
                n as c_int,
            );
        }
    }

    /// `C(m x n) = A(m x k) * B(k x n)`, row-major.
    pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        sgemm_ex(m, n, k, 1.0, a, b, false, 0.0, c);
    }
}

// ---------------- vector kernels (aarch64 NEON; `simd.rs` on x86_64 / wasm32; scalar tails) ----------------

fn scalar1(c: Tensor<1>) -> f32 {
    let v = c.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 constant");
    assert_eq!(v.len(), 1, "scalar1: scalar constant expected");
    v[0]
}

fn vec1(c: Tensor<1>) -> Vec<f32> {
    c.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 constant")
}

#[inline(always)]
pub fn exp_f(x: f32) -> f32 {
    if x > 88.722_83 {
        return f32::INFINITY;
    }
    if x < -104.0 {
        return 0.0;
    }
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = fmadd(n, -0.693_359_4, x);
    let r = fmadd(n, 2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4f32;
    p = fmadd(p, r, 1.398_199_9e-3);
    p = fmadd(p, r, 8.333_452e-3);
    p = fmadd(p, r, 4.166_579_6e-2);
    p = fmadd(p, r, 1.666_666_5e-1);
    p = fmadd(p, r, 5e-1);
    let e = fmadd(p * r, r, r) + 1.0;
    let ni = n as i32;
    let n1 = ni >> 1;
    e * f32::from_bits(((n1 + 127) as u32) << 23) * f32::from_bits(((ni - n1 + 127) as u32) << 23)
}

/// 4-lane aarch64 NEON polynomial `exp`.
///
/// # Safety
/// Must be called on `aarch64` with baseline NEON support.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let x0 = x;
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-104.0)), vdupq_n_f32(88.722_83));
        let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
        let r = vfmaq_f32(x, n, vdupq_n_f32(-0.693_359_4));
        let r = vfmaq_f32(r, n, vdupq_n_f32(2.121_944_4e-4));
        let mut p = vdupq_n_f32(1.987_569_1e-4);
        p = vfmaq_f32(vdupq_n_f32(1.398_199_9e-3), p, r);
        p = vfmaq_f32(vdupq_n_f32(8.333_452e-3), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.166_579_6e-2), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.666_666_5e-1), p, r);
        p = vfmaq_f32(vdupq_n_f32(5e-1), p, r);
        let e = vaddq_f32(vfmaq_f32(r, vmulq_f32(p, r), r), vdupq_n_f32(1.0));
        let ni = vcvtq_s32_f32(n);
        let n1 = vshrq_n_s32::<1>(ni);
        let p1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(n1, vdupq_n_s32(127))));
        let p2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vsubq_s32(ni, n1), vdupq_n_s32(127))));
        let y = vmulq_f32(vmulq_f32(e, p1), p2);
        let y = vbslq_f32(vcgtq_f32(x0, vdupq_n_f32(88.722_83)), vdupq_n_f32(f32::INFINITY), y);
        vbslq_f32(vcltq_f32(x0, vdupq_n_f32(-104.0)), vdupq_n_f32(0.0), y)
    }
}

#[inline(always)]
fn log_poly(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 126;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    if m < std::f32::consts::FRAC_1_SQRT_2 {
        e -= 1;
        m = m + m - 1.0;
    } else {
        m -= 1.0;
    }
    let ef = e as f32;
    let z = m * m;
    let mut y = 7.037_683_6e-2f32;
    y = fmadd(y, m, -1.151_461e-1);
    y = fmadd(y, m, 1.167_699_9e-1);
    y = fmadd(y, m, -1.242_014_1e-1);
    y = fmadd(y, m, 1.424_932_3e-1);
    y = fmadd(y, m, -1.666_805_8e-1);
    y = fmadd(y, m, 2.000_071_5e-1);
    y = fmadd(y, m, -2.499_999_4e-1);
    y = fmadd(y, m, 3.333_333_1e-1);
    y = y * m * z;
    y = fmadd(ef, -2.121_944_4e-4, y);
    y = fmadd(z, -0.5, y);
    m + y + ef * 0.693_359_4
}

#[inline(always)]
fn log_f(x: f32) -> f32 {
    if (f32::MIN_POSITIVE..f32::INFINITY).contains(&x) { log_poly(x) } else { x.ln() }
}

/// 4-lane aarch64 NEON Cephes `logf` for finite positive normal inputs.
///
/// # Safety
/// Must be called on `aarch64` with baseline NEON support; callers verify lanes lie in `MIN_POSITIVE..=MAX`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn log4(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let bits = vreinterpretq_u32_f32(x);
        let mut e =
            vsubq_s32(vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32::<23>(bits), vdupq_n_u32(0xff))), vdupq_n_s32(126));
        let m0 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x007f_ffff)), vdupq_n_u32(0x3f00_0000)));
        let small = vcltq_f32(m0, vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2));
        e = vsubq_s32(e, vandq_s32(vreinterpretq_s32_u32(small), vdupq_n_s32(1)));
        let m = vsubq_f32(vbslq_f32(small, vaddq_f32(m0, m0), m0), vdupq_n_f32(1.0));
        let ef = vcvtq_f32_s32(e);
        let z = vmulq_f32(m, m);
        let mut y = vdupq_n_f32(7.037_683_6e-2);
        y = vfmaq_f32(vdupq_n_f32(-1.151_461e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(1.167_699_9e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(-1.242_014_1e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(1.424_932_3e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(-1.666_805_8e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(2.000_071_5e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(-2.499_999_4e-1), y, m);
        y = vfmaq_f32(vdupq_n_f32(3.333_333_1e-1), y, m);
        y = vmulq_f32(vmulq_f32(y, m), z);
        y = vfmaq_f32(y, ef, vdupq_n_f32(-2.121_944_4e-4));
        y = vfmaq_f32(y, z, vdupq_n_f32(-0.5));
        vfmaq_f32(vaddq_f32(m, y), ef, vdupq_n_f32(0.693_359_4))
    }
}

pub fn exp_slice(v: &mut [f32]) {
    #[allow(unused_mut)]
    let mut i = crate::simd::exp(v);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        while i + 4 <= v.len() {
            let p = v.as_mut_ptr().add(i);
            vst1q_f32(p, exp4(vld1q_f32(p)));
            i += 4;
        }
    }
    for x in &mut v[i..] {
        *x = exp_f(*x);
    }
}

pub fn log_slice(v: &mut [f32]) {
    #[allow(unused_mut)]
    let mut i = crate::simd::log(v);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        let lo = vdupq_n_f32(f32::MIN_POSITIVE);
        let hi = vdupq_n_f32(f32::MAX);
        while i + 4 <= v.len() {
            let p = v.as_mut_ptr().add(i);
            let x = vld1q_f32(p);
            let ok = vandq_u32(vcgeq_f32(x, lo), vcleq_f32(x, hi));
            if vminvq_u32(ok) == u32::MAX {
                vst1q_f32(p, log4(x));
            } else {
                for j in 0..4 {
                    *p.add(j) = (*p.add(j)).ln();
                }
            }
            i += 4;
        }
    }
    for x in &mut v[i..] {
        *x = log_f(*x);
    }
}

pub fn sigmoid_slice(v: &mut [f32]) {
    #[allow(unused_mut)]
    let mut i = crate::simd::sigmoid(v);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        let one = vdupq_n_f32(1.0);
        while i + 4 <= v.len() {
            let p = v.as_mut_ptr().add(i);
            let e = exp4(vnegq_f32(vld1q_f32(p)));
            vst1q_f32(p, vdivq_f32(one, vaddq_f32(one, e)));
            i += 4;
        }
    }
    for x in v[i..].iter_mut() {
        *x = 1.0 / (1.0 + exp_f(-*x));
    }
}

pub fn tanh_slice(v: &mut [f32]) {
    #[allow(unused_mut)]
    let mut i = crate::simd::tanh(v);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        let (one, two) = (vdupq_n_f32(1.0), vdupq_n_f32(2.0));
        while i + 4 <= v.len() {
            let p = v.as_mut_ptr().add(i);
            let x = vld1q_f32(p);
            let e = exp4(vmulq_f32(two, vabsq_f32(x)));
            let t = vsubq_f32(one, vdivq_f32(two, vaddq_f32(e, one)));
            let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
            vst1q_f32(p, vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sign)));
            i += 4;
        }
    }
    for x in v[i..].iter_mut() {
        let a = x.abs();
        let t = 1.0 - 2.0 / (exp_f(2.0 * a) + 1.0);
        *x = t.copysign(*x);
    }
}

/// `v[j] = exp(v[j] - m)`; returns `sum_j v[j]`.
pub fn exp_shift_sum(v: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    let n = v.len();
    #[allow(unused_mut)]
    let (mut i, mut sum) = crate::simd::exp_shift_sum(v, m);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= n == v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        let (mv, mut acc) = (vdupq_n_f32(m), vdupq_n_f32(0.0));
        while i + 4 <= n {
            let p = v.as_mut_ptr().add(i);
            let e = exp4(vsubq_f32(vld1q_f32(p), mv));
            vst1q_f32(p, e);
            acc = vaddq_f32(acc, e);
            i += 4;
        }
        sum += vaddvq_f32(acc);
    }
    for x in &mut v[i..] {
        *x = exp_f(*x - m);
        sum += *x;
    }
    sum
}

/// 4-lane aarch64 NEON softplus Swoosh (`one == 1`).
///
/// # Safety
/// Must be called on `aarch64` with baseline NEON support.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn swoosh_softplus4(
    x: std::arch::aarch64::float32x4_t,
    a: f32,
    b: f32,
    d: f32,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let z = vsubq_f32(x, vdupq_n_f32(a));
        let u = exp4(vnegq_f32(vabsq_f32(z)));
        let s = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2.0)));
        let s2 = vmulq_f32(s, s);
        let mut p = vdupq_n_f32(2.0 / 11.0);
        p = vfmaq_f32(vdupq_n_f32(2.0 / 9.0), p, s2);
        p = vfmaq_f32(vdupq_n_f32(2.0 / 7.0), p, s2);
        p = vfmaq_f32(vdupq_n_f32(2.0 / 5.0), p, s2);
        p = vfmaq_f32(vdupq_n_f32(2.0 / 3.0), p, s2);
        p = vfmaq_f32(vdupq_n_f32(2.0), p, s2);
        let sp = vfmaq_f32(vmaxq_f32(z, vdupq_n_f32(0.0)), p, s);
        vsubq_f32(vfmsq_f32(sp, x, vdupq_n_f32(b)), vdupq_n_f32(d))
    }
}

/// Swoosh over a slice: `y = log(one + exp(x - a)) - x * b - d` (`x - a` where log overflows).
pub fn swoosh_slice(v: &mut [f32], a: f32, b: f32, one: f32, d: f32, softplus: bool) {
    #[cfg(target_arch = "aarch64")]
    if one == 1.0 && softplus {
        let mut i = 0;
        // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
        unsafe {
            use std::arch::aarch64::*;
            while i + 4 <= v.len() {
                let p = v.as_mut_ptr().add(i);
                vst1q_f32(p, swoosh_softplus4(vld1q_f32(p), a, b, d));
                i += 4;
            }
        }
        for x in v[i..].iter_mut() {
            let z = *x - a;
            *x = z.max(0.0) + (-z.abs()).exp().ln_1p() - *x * b - d;
        }
        return;
    }
    let _ = softplus;
    #[allow(unused_mut)]
    let mut i = crate::simd::swoosh(v, a, b, one, d);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `i + 4 <= v.len()` checked before every 4-lane NEON load/store.
    unsafe {
        use std::arch::aarch64::*;
        let (av, bv, onev, dv, inf) =
            (vdupq_n_f32(a), vdupq_n_f32(b), vdupq_n_f32(one), vdupq_n_f32(d), vdupq_n_f32(f32::INFINITY));
        let lo = vdupq_n_f32(f32::MIN_POSITIVE);
        let hi = vdupq_n_f32(f32::MAX);
        while i + 4 <= v.len() {
            let p = v.as_mut_ptr().add(i);
            let x = vld1q_f32(p);
            let sub = vsubq_f32(x, av);
            let mul = vmulq_f32(x, bv);
            let e = exp4(sub);
            let add = vaddq_f32(e, onev);
            let ok = vandq_u32(vcgeq_f32(add, lo), vcleq_f32(add, hi));
            let l = if vminvq_u32(ok) == u32::MAX {
                log4(add)
            } else {
                let mut t = [0f32; 4];
                vst1q_f32(t.as_mut_ptr(), add);
                for z in t.iter_mut() {
                    *z = z.ln();
                }
                vld1q_f32(t.as_ptr())
            };
            let w = vbslq_f32(vceqq_f32(l, inf), sub, l);
            vst1q_f32(p, vsubq_f32(vsubq_f32(w, mul), dv));
            i += 4;
        }
    }
    for x in v[i..].iter_mut() {
        let sub = *x - a;
        let mul = *x * b;
        let l = log_f(exp_f(sub) + one);
        let w = if l == f32::INFINITY { sub } else { l };
        *x = (w - mul) - d;
    }
}

fn erf_block(v: &mut [f32], scratch: &mut [f32], inv_c: f32) {
    for (x, t) in v.iter_mut().zip(scratch.iter_mut()) {
        let z = (*x * inv_c).abs();
        let tt = 1.0 / (1.0 + 0.5 * z);
        let p = -1.265_512_2
            + tt * (1.000_023_7
                + tt * (0.374_091_96
                    + tt * (0.096_784_18
                        + tt * (-0.186_288_06
                            + tt * (0.278_868_07
                                + tt * (-1.135_204 + tt * (1.488_515_9 + tt * (-0.822_152_2 + tt * 0.170_872_77))))))));
        *t = tt;
        *x = -z * z + p;
    }
    exp_slice(v);
    for (e, t) in v.iter_mut().zip(scratch.iter()) {
        *e *= *t;
    }
}

/// `a * b + c`: fused (`mul_add`) where FMA is in the build baseline (`aarch64`, or `x86` with `fma`), plain
/// multiply-add elsewhere.
#[inline(always)]
pub fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

/// Generates free functions (`linear`, `softmax`, `swoosh`, `init`, `take_linears`, `sgemm`, `sgemm_t`,
/// `sgemm_acc`, ...) and the `FastExt` trait in the calling module, all bound to the given [`Ctx`] static.
#[macro_export]
macro_rules! bind_fast {
    ($ctx:path) => {
        /// Tensor methods bound to this model's fast-path context.
        pub trait FastExt<const D: usize> {
            fn fmatmul(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D>;
            fn fexp(self) -> $crate::burn::tensor::Tensor<D>;
            fn flog(self) -> $crate::burn::tensor::Tensor<D>;
            fn ftanh(self) -> $crate::burn::tensor::Tensor<D>;
            fn fpow<const E: usize>(self, c: $crate::burn::tensor::Tensor<E>) -> $crate::burn::tensor::Tensor<D>;
            fn fadd(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D>;
            fn fsub(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D>;
            fn fmul(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D>;
        }

        impl<const D: usize> FastExt<D> for $crate::burn::tensor::Tensor<D> {
            fn fmatmul(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fmatmul(self, b)
            }
            fn fexp(self) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fexp(self)
            }
            fn flog(self) -> $crate::burn::tensor::Tensor<D> {
                $ctx.flog(self)
            }
            fn ftanh(self) -> $crate::burn::tensor::Tensor<D> {
                $ctx.ftanh(self)
            }
            fn fpow<const E: usize>(self, c: $crate::burn::tensor::Tensor<E>) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fpow(self, c)
            }
            fn fadd(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fadd(self, b)
            }
            fn fsub(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fsub(self, b)
            }
            fn fmul(self, b: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
                $ctx.fmul(self, b)
            }
        }

        pub fn linear<const D: usize>(
            l: &$crate::burn::nn::Linear,
            x: $crate::burn::tensor::Tensor<D>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.linear(l, x)
        }
        pub fn sigmoid<const D: usize>(t: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
            $ctx.sigmoid(t)
        }
        pub fn softmax<const D: usize>(
            t: $crate::burn::tensor::Tensor<D>,
            dim: usize,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.softmax(t, dim)
        }
        pub fn swoosh<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            a: $crate::burn::tensor::Tensor<1>,
            b: $crate::burn::tensor::Tensor<1>,
            one: $crate::burn::tensor::Tensor<1>,
            d: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.swoosh(x, a, b, one, d)
        }
        pub fn bias_norm<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            bias: $crate::burn::tensor::Tensor<1>,
            e1: $crate::burn::tensor::Tensor<1>,
            e2: $crate::burn::tensor::Tensor<1>,
            scale: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.bias_norm(x, bias, e1, e2, scale)
        }
        pub fn bypass<const D: usize>(
            base: $crate::burn::tensor::Tensor<D>,
            x: $crate::burn::tensor::Tensor<D>,
            c: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.bypass(base, x, c)
        }
        pub fn glu<const D: usize>(x: $crate::burn::tensor::Tensor<D>, half: usize) -> $crate::burn::tensor::Tensor<D> {
            $ctx.glu(x, half)
        }
        pub fn gelu<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            c: $crate::burn::tensor::Tensor<1>,
            one: $crate::burn::tensor::Tensor<1>,
            half: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.gelu(x, c, one, half)
        }
        pub fn scale_add_t(
            res: $crate::burn::tensor::Tensor<3>,
            y: $crate::burn::tensor::Tensor<3>,
            scale: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<3> {
            $ctx.scale_add_t(res, y, scale)
        }
        pub fn layer_norm<const D: usize>(
            ln: &$crate::burn::nn::LayerNorm,
            eps: f32,
            x: $crate::burn::tensor::Tensor<D>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.layer_norm(ln, eps, x)
        }
        pub fn contig<const D: usize>(t: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
            $ctx.contig(t)
        }
        pub fn take_linears<M: $crate::burn::module::Module>(m: M) -> M {
            $ctx.take_linears(m)
        }
        pub fn init() {
            $ctx.init()
        }
        pub fn gemm_kind() -> &'static str {
            $ctx.gemm_kind()
        }
        pub fn accel() -> bool {
            $ctx.accel()
        }
        pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
            $ctx.sgemm(m, n, k, a, b, c)
        }
        pub fn sgemm_t(m: usize, n: usize, k: usize, a: &[f32], bt: &[f32], c: &mut [f32]) {
            $ctx.sgemm_t(m, n, k, a, bt, c)
        }
        pub fn sgemm_acc(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
            $ctx.sgemm_acc(m, n, k, alpha, a, b, beta, c)
        }
        pub use $crate::fast::{exp_f, exp_shift_sum, exp_slice, fmadd, log_slice, sigmoid_slice, tanh_slice};
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn f32s<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut y = vec![0f64; m * n];
        for r in 0..m {
            for j in 0..n {
                y[r * n + j] = (0..k).map(|i| a[r * k + i] as f64 * b[i * n + j] as f64).sum();
            }
        }
        y
    }

    #[test]
    fn defaults_constructors_and_default_trait() {
        let d = Defaults::default();
        let cpu = Defaults::cpu(cfg!(all(feature = "accelerate", target_vendor = "apple")));
        assert_eq!(d.accelerate, cpu.accelerate);
        assert_eq!(d.gemm, cpu.gemm);
        assert_eq!(d.attn, "f32");
        assert_eq!(d.w8, 0);
        assert!(!d.swoosh_softplus);
        assert!(!d.bmm_row_split);
        assert!(!d.fine_chunks);

        let mob = Defaults::mobile(false);
        assert!(!mob.accelerate);
        assert_eq!(mob.gemm, PLATFORM_GEMM);
        assert_eq!(mob.attn, PLATFORM_ATTN);
        assert_eq!(mob.w8, PLATFORM_W8);
        assert!(mob.swoosh_softplus);
        assert!(mob.bmm_row_split);
        assert!(mob.fine_chunks);
    }

    #[test]
    fn sgemm_kinds_match_f64_reference() {
        let mut seed = 11u64;
        let shapes = [(1usize, 1usize, 1usize), (1, 64, 48), (7, 13, 5), (64, 48, 96), (33, 257, 31), (130, 512, 384)];
        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let want = reference(&a, &b, m, k, n);
            let mut abs = vec![0f64; m * n];
            for r in 0..m {
                for j in 0..n {
                    abs[r * n + j] = (0..k).map(|i| (a[r * k + i] as f64 * b[i * n + j] as f64).abs()).sum();
                }
            }
            for kind in ["crate", "neon", "accelerate"] {
                let ctx = Ctx::new(Defaults { accelerate: kind == "accelerate", ..Defaults::cpu(false) });
                if kind == "accelerate" {
                    if !ctx.accel() {
                        continue;
                    }
                } else {
                    ctx.set_gemm(kind).unwrap();
                }
                let mut c = vec![f32::NAN; m * n];
                ctx.sgemm(m, n, k, &a, &b, &mut c);
                for i in 0..m * n {
                    assert!(!c[i].is_nan(), "{kind} {m}x{k}x{n} produced NaN at {i}");
                    let bound = 2.0 * k as f64 * f32::EPSILON as f64 * abs[i] + 1e-30;
                    let e = (c[i] as f64 - want[i]).abs();
                    assert!(e <= bound, "{kind} {m}x{k}x{n} out {i}: err {e:e} > bound {bound:e}");
                }
            }
        }
    }

    #[test]
    fn sgemm_t_and_sgemm_acc_match_f64_reference() {
        let mut seed = 97u64;
        let shapes = [(1usize, 64usize, 48usize), (1, 17, 13), (9, 35, 29), (33, 64, 48)];
        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
            let mut bt = vec![0f32; n * k];
            for kk in 0..k {
                for j in 0..n {
                    bt[j * k + kk] = b[kk * n + j];
                }
            }
            let c0: Vec<f32> = (0..m * n).map(|_| lcg(&mut seed)).collect();
            let ab_ref = reference(&a, &b, m, k, n);
            let mut abs = vec![0f64; m * n];
            for r in 0..m {
                for j in 0..n {
                    abs[r * n + j] = (0..k).map(|i| (a[r * k + i] as f64 * b[i * n + j] as f64).abs()).sum();
                }
            }

            for kind in ["crate", "neon", "accelerate"] {
                let ctx = Ctx::new(Defaults { accelerate: kind == "accelerate", ..Defaults::cpu(false) });
                if kind == "accelerate" {
                    if !ctx.accel() {
                        continue;
                    }
                } else {
                    ctx.set_gemm(kind).unwrap();
                }

                // 1. sgemm_t with NaN-initialized output (including m == 1 -> cblas_sgemv NoTrans on Accelerate)
                let mut ct = vec![f32::NAN; m * n];
                ctx.sgemm_t(m, n, k, &a, &bt, &mut ct);
                for i in 0..m * n {
                    assert!(!ct[i].is_nan(), "sgemm_t {kind} {m}x{k}x{n} NaN at {i}");
                    let bound = 2.0 * k as f64 * f32::EPSILON as f64 * abs[i] + 1e-30;
                    let e = (ct[i] as f64 - ab_ref[i]).abs();
                    assert!(e <= bound, "sgemm_t {kind} {m}x{k}x{n} out {i}: err {e:e} > bound {bound:e}");
                }

                // 2. sgemm_acc with beta = 0.0 and NaN-initialized output
                let alpha = 2.25f32;
                let mut c_zero = vec![f32::NAN; m * n];
                ctx.sgemm_acc(m, n, k, alpha, &a, &b, 0.0, &mut c_zero);
                for i in 0..m * n {
                    assert!(!c_zero[i].is_nan(), "sgemm_acc(beta=0) {kind} {m}x{k}x{n} NaN at {i}");
                    let want = alpha as f64 * ab_ref[i];
                    let bound = 3.0 * k as f64 * f32::EPSILON as f64 * (alpha as f64 * abs[i]) + 1e-29;
                    let e = (c_zero[i] as f64 - want).abs();
                    assert!(e <= bound, "sgemm_acc(beta=0) {kind} {m}x{k}x{n} out {i}: err {e:e} > {bound:e}");
                }

                // 3. sgemm_acc with beta = 1.5 accumulating into initialized c0
                let beta = 1.5f32;
                let mut c_acc = c0.clone();
                ctx.sgemm_acc(m, n, k, alpha, &a, &b, beta, &mut c_acc);
                for i in 0..m * n {
                    let want = beta as f64 * c0[i] as f64 + alpha as f64 * ab_ref[i];
                    let bound = 3.0 * k as f64 * f32::EPSILON as f64 * (alpha as f64 * abs[i] + want.abs()) + 1e-6;
                    let e = (c_acc[i] as f64 - want).abs();
                    assert!(e <= bound, "sgemm_acc(beta=1.5) {kind} {m}x{k}x{n} out {i}: err {e:e} > {bound:e}");
                }
            }
        }
    }

    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    #[test]
    fn accelerate_linear_and_matmul_match_gemm_crate() {
        use burn::nn::LinearConfig;
        let acc = Ctx::new(Defaults::mobile(true));
        let plain = Ctx::new(Defaults::mobile(false));
        if !acc.accel() {
            return;
        }
        assert_eq!(acc.gemm_kind(), "accelerate");
        assert_ne!(plain.gemm_kind(), "accelerate");
        let dev = Device::default();
        let l: burn::nn::Linear = LinearConfig::new(256, 384).init(&dev);
        // m == 1 (exercises cblas_sgemv through Linear)
        let x1 = Tensor::<2>::random([1, 256], Distribution::Normal(0.0, 1.0), &dev);
        let (ya1, yp1) = (f32s(acc.linear(&l, x1.clone())), f32s(plain.linear(&l, x1)));
        let scale1 = yp1.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst1 = ya1.iter().zip(&yp1).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst1 <= 256.0 * f32::EPSILON * scale1 * 4.0, "linear m=1: worst |diff| {worst1:e}");
        // m > 1 (exercises cblas_sgemm)
        let x = Tensor::<3>::random([2, 50, 256], Distribution::Normal(0.0, 1.0), &dev);
        let (ya, yp) = (f32s(acc.linear(&l, x.clone())), f32s(plain.linear(&l, x)));
        let scale = yp.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = ya.iter().zip(&yp).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 256.0 * f32::EPSILON * scale * 4.0, "linear: worst |diff| {worst:e} (max |y| {scale})");
        let a = Tensor::<4>::random([1, 4, 70, 32], Distribution::Normal(0.0, 1.0), &dev);
        let b = Tensor::<4>::random([1, 4, 32, 70], Distribution::Normal(0.0, 1.0), &dev);
        let (ca, cp) = (f32s(acc.fmatmul(a.clone(), b.clone())), f32s(plain.fmatmul(a, b)));
        let worst = ca.iter().zip(&cp).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "matmul: worst |diff| {worst:e}");
    }

    #[cfg(all(feature = "apple-amx", target_arch = "aarch64", target_vendor = "apple"))]
    #[test]
    fn apple_amx_gemm_kind_and_sgemm_match_reference() {
        let ctx = Ctx::new(Defaults::cpu(false));
        ctx.set_gemm("crate").unwrap();
        let expected = if apple_amx_supported() { "gemm-crate(amx)" } else { "gemm-crate" };
        assert_eq!(ctx.gemm_kind(), expected);
        let mut seed = 1337u64;
        let (m, k, n) = (64usize, 128usize, 96usize);
        let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
        let want = reference(&a, &b, m, k, n);
        let mut c = vec![f32::NAN; m * n];
        ctx.sgemm(m, n, k, &a, &b, &mut c);
        for i in 0..m * n {
            assert!((c[i] as f64 - want[i]).abs() < 1e-4, "amx sgemm out {i}: {} vs {}", c[i], want[i]);
        }
    }

    #[test]
    fn contexts_are_independent() {
        use burn::nn::LinearConfig;
        let a = Ctx::new(Defaults::mobile(false));
        let b = Ctx::new(Defaults::mobile(false));
        a.set_gemm("neon").unwrap();
        b.set_gemm("crate").unwrap();
        if cfg!(target_arch = "aarch64") {
            assert_eq!(a.gemm_kind(), "neon8x12");
        }
        assert!(b.gemm_kind().starts_with("gemm-crate"), "unexpected kind {}", b.gemm_kind());
        let dev = Device::default();
        let la: burn::nn::Linear = LinearConfig::new(16, 8).init(&dev);
        let lb: burn::nn::Linear = LinearConfig::new(16, 8).init(&dev);
        let la = a.take_linears(la);
        let lb = b.take_linears(lb);
        assert!(a.cache_bytes().0 > 0 && b.cache_bytes().0 > 0);
        a.clear_cache();
        assert_eq!(a.cache_bytes().0, 0);
        assert!(b.cache_bytes().0 > 0, "clearing one context's cache must not drop another's");
        let x = Tensor::<2>::random([3, 16], Distribution::Normal(0.0, 1.0), &dev);
        assert_eq!(f32s(b.linear(&lb, x)).len(), 24);
        drop(la);
    }

    #[test]
    fn swoosh_forms() {
        for (a, b, d) in [(4.0f32, 0.08f32, 0.035f32), (1.0, 0.08, 0.313_261_7)] {
            let x: Vec<f32> = (0..20_001).map(|i| -100.0 + i as f32 * 0.01).collect();
            let mut exact = x.clone();
            swoosh_slice(&mut exact, a, b, 1.0, d, false);
            let mut unfused: Vec<f32> = x.iter().map(|v| v - a).collect();
            exp_slice(&mut unfused);
            unfused.iter_mut().for_each(|v| *v += 1.0);
            log_slice(&mut unfused);
            for ((e, u), xi) in exact.iter().zip(&unfused).zip(&x) {
                let w = if *u == f32::INFINITY { xi - a } else { *u };
                assert_eq!(e.to_bits(), ((w - xi * b) - d).to_bits(), "x {xi}");
            }
            let mut sp = x.clone();
            swoosh_slice(&mut sp, a, b, 1.0, d, true);
            let mut worst = 0f64;
            for (&xi, &yi) in x.iter().zip(&sp) {
                let z = (xi - a) as f64;
                let want = z.max(0.0) + (-z.abs()).exp().ln_1p() - (xi * b) as f64 - d as f64;
                worst = worst.max((yi as f64 - want).abs() / want.abs().max(1.0));
            }
            assert!(worst < 2e-6, "softplus a={a}: worst relative error {worst:e}");
        }
    }

    #[test]
    fn bmm_row_split_is_bitwise_equal() {
        let dev = Device::default();
        let a = Tensor::<4>::random([1, 3, 130, 24], Distribution::Normal(0.0, 1.0), &dev);
        let b = Tensor::<4>::random([1, 3, 24, 70], Distribution::Normal(0.0, 1.0), &dev);
        for kind in ["crate", "neon"] {
            let split = Ctx::new(Defaults::mobile(false));
            let whole = Ctx::new(Defaults { bmm_row_split: false, ..Defaults::mobile(false) });
            split.set_gemm(kind).unwrap();
            whole.set_gemm(kind).unwrap();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
            let (s, w) =
                pool.install(|| (f32s(split.fmatmul(a.clone(), b.clone())), f32s(whole.fmatmul(a.clone(), b.clone()))));
            assert!(s.iter().zip(&w).all(|(x, y)| x.to_bits() == y.to_bits()), "{kind}: row split changed bits");
        }
    }
}
