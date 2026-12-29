//! High-performance CPU kernels for Burn 0.22.1: cached `Linear` and `Conv2d` execution, strided/transposed
//! `sgemm*`, batched matmul, scaled dot-product attention, NEON / SIMD polynomial `exp` / `log` / `tanh` /
//! `sigmoid`, `softmax`, folded inference `BatchNorm`, and fused activations / normalizations (ReLU,
//! HardSigmoid, HardSwish, SiLU, SwooshL/R, BiasNorm, Bypass, GLU, exact-erf GELU, LayerNorm, layer-scale
//! residual).
//!
//! State lives in a [`Ctx`] (typically one `static CTX: Ctx = Ctx::new(..)` per model), so independent models
//! sharing a process keep separate GEMM choices, thread caps, profile counters, and weight caches.
//! `bind_fast!` generates ergonomic free functions and the `FastExt` trait bound to a `Ctx`.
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
#[cfg(feature = "burn")]
use std::sync::{Arc, RwLock};
use std::{
    collections::HashMap,
    sync::{Mutex, Once, OnceLock},
};

#[cfg(feature = "burn")]
use burn::tensor::{DType, Device, Tensor, TensorData};

#[cfg(feature = "burn")]
use crate::{conv2d::Conv2dW, pack::PackedQ4, pack8::PackedQ8};
use crate::{prof, qgemm, sgemm_neon};

thread_local! {
    static BYPASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct BypassGuard(bool);

impl Drop for BypassGuard {
    fn drop(&mut self) {
        let _ = BYPASS.try_with(|c| c.set(self.0));
    }
}

/// Runs `f` with the fast CPU Burn-op bypass flag set to `bypass`, restoring the prior value even
/// if `f` panics/unwinds. When bypassed, fast Burn ops delegate directly to Burn's native ops for
/// clean A/B accuracy and latency verification.
///
/// Note: bypassing is invalid on modules whose weights were replaced with 1-element placeholders
/// by `Ctx::take_linears`, `Ctx::take_linears_tracked`, `Ctx::take_packed`, or `Ctx::take_conv2ds`,
/// because Burn's native `Linear::forward` / `Conv2d::forward` would read the placeholders and
/// panic on shape mismatch.
pub fn with_bypass<R>(bypass: bool, f: impl FnOnce() -> R) -> R {
    let prev = BYPASS.with(|c| c.replace(bypass));
    let _guard = BypassGuard(prev);
    f()
}

/// Returns `true` when fast CPU Burn ops are bypassed on the current thread.
#[inline]
pub fn is_bypassed() -> bool {
    BYPASS.with(std::cell::Cell::get)
}

#[cfg(feature = "burn")]
#[inline]
fn is_cpu_host_device(device: &Device) -> bool {
    use burn::backend::{Device as BackendDevice, DispatchDeviceId};
    if device.is_autodiff() {
        return false;
    }
    let backend_id = device.as_dispatch().to_id().type_id >> 8;
    backend_id == u16::from(DispatchDeviceId::Flex) || backend_id == u16::from(DispatchDeviceId::NdArray)
}

#[cfg(all(feature = "burn", feature = "flex"))]
#[inline]
fn is_flex_device(device: &Device) -> bool {
    !device.is_autodiff() && *device == Device::flex()
}

#[cfg(feature = "burn")]
#[inline]
fn should_bypass<const D: usize>(t: &Tensor<D>) -> bool {
    is_bypassed() || !is_cpu_host_device(&t.device())
}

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

    /// Vision / OCR CNN CPU defaults: f32 GEMM (`neon` on Android, `gemm` crate elsewhere, Apple Accelerate
    /// when `accelerate = true`), f32 attention, no static int8 quantization, exact Swoosh, fine element-wise chunks.
    pub const fn ocr(accelerate: bool) -> Self {
        Defaults {
            accelerate,
            gemm: if cfg!(target_os = "android") { "neon" } else { "crate" },
            attn: "f32",
            w8: 0,
            swoosh_softplus: false,
            bmm_row_split: false,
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

/// Zero-cost opt-in per-op vision/OCR profiler (`BURN_FAST_OCR_PROF=1`).
/// When disabled (or on `wasm32`), `ocr_prof_start()` performs a single relaxed check and returns `None`.
struct OcrProf {
    ns: [AtomicU64; 9],
    calls: [AtomicU64; 9],
}

impl OcrProf {
    const NAMES: [&'static str; 9] =
        ["conv_1x1", "conv_dw", "conv_small", "conv_gen", "gelu", "relu", "hsig_hswish", "bn_ln_silu", "linear_attn"];

    const fn new() -> Self {
        Self { ns: [const { AtomicU64::new(0) }; 9], calls: [const { AtomicU64::new(0) }; 9] }
    }

    fn reset(&self) {
        for i in 0..9 {
            self.ns[i].store(0, Ordering::Relaxed);
            self.calls[i].store(0, Ordering::Relaxed);
        }
    }

    fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut total_ns = 0u64;
        let mut rows = [(0u64, 0u64); 9];
        for i in 0..9 {
            let n = self.ns[i].load(Ordering::Relaxed);
            let c = self.calls[i].load(Ordering::Relaxed);
            rows[i] = (n, c);
            total_ns = total_ns.saturating_add(n);
        }
        let mut out = String::new();
        let _ = writeln!(out, "BURN_FAST_OCR_PROF breakdown (total {:.2} ms):", total_ns as f64 / 1e6);
        for (i, &(ns, calls)) in rows.iter().enumerate() {
            if calls == 0 {
                continue;
            }
            let pct = if total_ns > 0 { (ns as f64) * 100.0 / (total_ns as f64) } else { 0.0 };
            let _ = writeln!(
                out,
                "  {:12} : {:7.2} ms  ({:5.1}%, {:4} calls)",
                Self::NAMES[i],
                ns as f64 / 1e6,
                pct,
                calls
            );
        }
        out
    }
}

#[cfg(feature = "burn")]
pub(crate) struct OcrProfToken {
    #[cfg(not(target_family = "wasm"))]
    t0: std::time::Instant,
}

#[cfg(all(feature = "burn", not(target_family = "wasm")))]
#[inline]
fn ocr_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURN_FAST_OCR_PROF").is_ok_and(|v| v.trim() == "1"))
}

/// One model's fast-path state: settings, counters, and weight caches.
pub struct Ctx {
    d: Defaults,
    accel: OnceLock<bool>,
    /// sgemm calls (Linear, Conv2d, and matmul), for tests and benchmarks.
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
    /// Time spent in `Ctx::linear` and `Ctx::fmatmul` (ns, all callers summed).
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
    #[cfg(feature = "burn")]
    cache: OnceLock<RwLock<HashMap<u64, W>>>,
    #[cfg(feature = "burn")]
    conv_cache: OnceLock<RwLock<HashMap<u64, Arc<Conv2dW>>>>,
    #[cfg(feature = "burn")]
    bias4_cache: OnceLock<RwLock<HashMap<u64, Arc<[f32]>>>>,
    #[cfg(feature = "burn")]
    bn_cache: OnceLock<RwLock<HashMap<u64, Arc<BnW>>>>,
    #[cfg(feature = "burn")]
    ln_cache: OnceLock<RwLock<HashMap<(u64, u64, u64), Arc<LnRawW>>>>,
    ocr_prof: OcrProf,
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
            #[cfg(feature = "burn")]
            cache: OnceLock::new(),
            #[cfg(feature = "burn")]
            conv_cache: OnceLock::new(),
            #[cfg(feature = "burn")]
            bias4_cache: OnceLock::new(),
            #[cfg(feature = "burn")]
            bn_cache: OnceLock::new(),
            #[cfg(feature = "burn")]
            ln_cache: OnceLock::new(),
            ocr_prof: OcrProf::new(),
        }
    }

    #[cfg(feature = "burn")]
    #[inline]
    pub(crate) fn ocr_prof_start(&self) -> Option<OcrProfToken> {
        #[cfg(not(target_family = "wasm"))]
        if ocr_prof_enabled() {
            return Some(OcrProfToken { t0: std::time::Instant::now() });
        }
        None
    }

    #[cfg(feature = "burn")]
    #[inline]
    pub(crate) fn record_ocr_prof(&self, idx: usize, t0: Option<OcrProfToken>) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(OcrProfToken { t0 }) = t0 {
            self.ocr_prof.ns[idx].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.ocr_prof.calls[idx].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(target_family = "wasm")]
        let _ = (idx, t0);
    }

    /// Reset opt-in `BURN_FAST_OCR_PROF=1` per-op timing & call counters.
    pub fn reset_ocr_prof(&self) {
        self.ocr_prof.reset();
    }

    /// Format the opt-in `BURN_FAST_OCR_PROF=1` per-op timing & call breakdown.
    pub fn ocr_prof_summary(&self) -> String {
        self.ocr_prof.summary()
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
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            1
        }
        #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
        {
            rayon::current_num_threads().min(self.max_threads.load(Ordering::Relaxed)).max(1)
        }
    }

    #[cfg(feature = "burn")]
    fn neon_mode(&self) -> bool {
        !self.accel() && self.neon.load(Ordering::Relaxed)
    }

    fn sdot_mode(&self) -> bool {
        !self.accel() && self.sdot.load(Ordering::Relaxed)
    }

    // ---------------- profiles and diagnostics ----------------

    #[cfg(feature = "burn")]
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
    #[cfg(feature = "burn")]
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

    // ---------------- weight & parameter caches ----------------

    #[cfg(feature = "burn")]
    fn lin_cache(&self) -> &RwLock<HashMap<u64, W>> {
        self.cache.get_or_init(Default::default)
    }

    #[cfg(feature = "burn")]
    fn conv2d_cache(&self) -> &RwLock<HashMap<u64, Arc<Conv2dW>>> {
        self.conv_cache.get_or_init(Default::default)
    }

    #[cfg(feature = "burn")]
    fn bias4_cache(&self) -> &RwLock<HashMap<u64, Arc<[f32]>>> {
        self.bias4_cache.get_or_init(Default::default)
    }

    #[cfg(feature = "burn")]
    fn bn_cache(&self) -> &RwLock<HashMap<u64, Arc<BnW>>> {
        self.bn_cache.get_or_init(Default::default)
    }

    #[cfg(feature = "burn")]
    fn ln_cache(&self) -> &RwLock<HashMap<(u64, u64, u64), Arc<LnRawW>>> {
        self.ln_cache.get_or_init(Default::default)
    }

    /// Bytes held by the Linear weight cache: `(f32_bytes_incl_neon_and_bias, packed_int4_bytes)`.
    #[cfg(feature = "burn")]
    pub fn cache_bytes(&self) -> (usize, usize) {
        let c = self.lin_cache().read().unwrap();
        c.values().fold((0, 0), |(f, q), w| {
            let f32s = w.w.as_ref().map_or(0, Vec::len)
                + w.b.as_ref().map_or(0, Vec::len)
                + w.packed.get().map_or(0, |p| p.data.len());
            (f + 4 * f32s, q + w.q4.as_ref().map_or(0, |p| p.size()))
        })
    }

    /// Bytes held by the Conv2d weight cache (weights + optional 1D biases).
    #[cfg(feature = "burn")]
    pub fn conv_cache_bytes(&self) -> usize {
        self.conv_cache
            .get()
            .map_or(0, |m| m.read().unwrap_or_else(|e| e.into_inner()).values().map(|w| w.bytes()).sum())
    }

    /// Bytes held by packed int8 Linear weights (values + block scales).
    #[cfg(feature = "burn")]
    pub fn cache_bytes_int8(&self) -> usize {
        self.lin_cache().read().unwrap().values().map(|w| w.q8.as_ref().map_or(0, |p| p.size())).sum()
    }

    /// Evict specific parameter IDs (returned by [`Ctx::take_linears_tracked`] / [`Ctx::take_conv2ds`] or
    /// lazily cached `BatchNorm` / `LayerNorm` / 4D bias params) from all caches in this context.
    #[cfg(feature = "burn")]
    pub fn evict_params(&self, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        if let Some(m) = self.cache.get() {
            let mut g = m.write().unwrap_or_else(|e| e.into_inner());
            for id in ids {
                g.remove(id);
            }
        }
        if let Some(m) = self.conv_cache.get() {
            let mut g = m.write().unwrap_or_else(|e| e.into_inner());
            for id in ids {
                g.remove(id);
            }
        }
        if let Some(m) = self.bias4_cache.get() {
            let mut g = m.write().unwrap_or_else(|e| e.into_inner());
            for id in ids {
                g.remove(id);
            }
        }
        if let Some(m) = self.bn_cache.get() {
            let mut g = m.write().unwrap_or_else(|e| e.into_inner());
            for id in ids {
                g.remove(id);
            }
        }
        if let Some(m) = self.ln_cache.get() {
            let id_set: std::collections::HashSet<u64> = ids.iter().copied().collect();
            let mut g = m.write().unwrap_or_else(|e| e.into_inner());
            g.retain(|&(e, ga, b), _| !id_set.contains(&e) && !id_set.contains(&ga) && !id_set.contains(&b));
        }
    }

    /// Empties all weight/parameter caches in this context without affecting other contexts.
    #[cfg(feature = "burn")]
    pub fn clear_cache(&self) {
        if let Some(m) = self.cache.get() {
            m.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(m) = self.conv_cache.get() {
            m.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(m) = self.bias4_cache.get() {
            m.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(m) = self.bn_cache.get() {
            m.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(m) = self.ln_cache.get() {
            m.write().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    #[cfg(feature = "burn")]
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
        if self.accel()
            && m <= std::ffi::c_int::MAX as usize
            && n <= std::ffi::c_int::MAX as usize
            && k <= std::ffi::c_int::MAX as usize
        {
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
        if self.accel()
            && m <= std::ffi::c_int::MAX as usize
            && n <= std::ffi::c_int::MAX as usize
            && k <= std::ffi::c_int::MAX as usize
        {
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
        if self.accel()
            && m <= std::ffi::c_int::MAX as usize
            && n <= std::ffi::c_int::MAX as usize
            && k <= std::ffi::c_int::MAX as usize
        {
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
            let rows = m.div_ceil(t.saturating_mul(self.split_blocks.load(Ordering::Relaxed))).max(16);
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
            let rows = m.div_ceil(t.saturating_mul(self.split_blocks.load(Ordering::Relaxed))).max(16);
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
            let rows = m.div_ceil(t.saturating_mul(self.split_blocks.load(Ordering::Relaxed))).max(16);
            c[..mn].par_chunks_mut(rows * n).enumerate().for_each(|(i, cc)| {
                let r0 = i * rows;
                let mm = cc.len() / n;
                self.sgemm_acc_1(mm, n, k, alpha, &a[r0 * k..(r0 + mm) * k], b, beta, cc, false);
            });
        } else {
            self.sgemm_acc_1(m, n, k, alpha, a, b, beta, c, true);
        }
    }

    /// `C(m x n) = A(m x k) * B(k x n)`, all row-major and dense, with caller-controlled parallelism.
    pub fn sgemm_nn(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], par: bool) {
        assert!(m.checked_mul(k).is_some_and(|mk| a.len() >= mk), "sgemm_nn: a length too small or m*k overflow");
        assert!(k.checked_mul(n).is_some_and(|kn| b.len() >= kn), "sgemm_nn: b length too small or k*n overflow");
        assert!(m.checked_mul(n).is_some_and(|mn| c.len() >= mn), "sgemm_nn: c length too small or m*n overflow");
        if m == 0 || n == 0 {
            return;
        }
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let _p = if self.d.profile { prof::gemm(m, n, k) } else { None };
        self.sgemm_1(m, n, k, a, b, c, par);
    }

    /// `C(m x n, row stride ldc) = A(m x k, row-major) * B(n x k, row-major)^T`.
    /// Computes directly from un-transposed `B[n, k]` with caller-controlled parallelism.
    pub fn sgemm_nt(&self, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize, par: bool) {
        if m == 0 || n == 0 {
            return;
        }
        assert!(ldc >= n, "sgemm_nt: ldc ({ldc}) < n ({n})");
        assert!(ldc <= isize::MAX as usize, "sgemm_nt: ldc exceeds isize::MAX");
        assert!(m.checked_mul(k).is_some_and(|mk| a.len() >= mk), "sgemm_nt: a length too small or m*k overflow");
        assert!(n.checked_mul(k).is_some_and(|nk| b.len() >= nk), "sgemm_nt: b length too small or n*k overflow");
        assert!(
            (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n)).is_some_and(|need| c.len() >= need),
            "sgemm_nt: c length too small or stride overflow"
        );
        let c_need = (m - 1) * ldc + n;
        if k == 0 {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(0.0);
            }
            return;
        }
        self.gemm_calls.fetch_add(1, Ordering::Relaxed);
        let _p = if self.d.profile { prof::gemm(m, n, k) } else { None };
        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        if self.accel()
            && m <= std::ffi::c_int::MAX as usize
            && n <= std::ffi::c_int::MAX as usize
            && k <= std::ffi::c_int::MAX as usize
            && ldc <= std::ffi::c_int::MAX as usize
        {
            apple::sgemm_nt(m, n, k, a, b, c, ldc);
            return;
        }
        if cfg!(target_arch = "aarch64") && self.neon.load(Ordering::Relaxed) {
            let pb = sgemm_neon::pack_b_t(&b[..n * k], k, n);
            let t = self.threads();
            if par && t > 1 && m > sgemm_neon::MR {
                let rows = m.div_ceil(t).next_multiple_of(sgemm_neon::MR);
                if rows < m {
                    use rayon::prelude::*;
                    c[..c_need].par_chunks_mut(rows * ldc).enumerate().for_each(|(i, cc)| {
                        let r0 = i * rows;
                        let mm = (m - r0).min(rows);
                        sgemm_neon::gemm_rows(&a[r0 * k..], k, 0, mm, &pb, cc, ldc);
                    });
                    return;
                }
            }
            sgemm_neon::gemm_rows(a, k, 0, m, &pb, c, ldc);
            return;
        }
        let t = self.threads();
        let p = if par && t > 1 { gemm::Parallelism::Rayon(t) } else { gemm::Parallelism::None };
        // SAFETY: `a` holds `>= m*k` floats (row-major, stride `k`), `b` holds `>= n*k` floats (row-major `n x k`,
        // read as transposed `k x n` with `rhs_cs = k` and `rhs_rs = 1`), and `c` holds `>= (m - 1) * ldc + n`
        // floats with `ldc >= n` and `ldc <= isize::MAX` (all verified above).
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                ldc as isize,
                false,
                a.as_ptr(),
                1,
                k as isize,
                b.as_ptr(),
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

    // ---------------- host buffers ----------------

    #[cfg(all(feature = "burn", feature = "flex"))]
    fn host_gather<const D: usize>(&self, t: Tensor<D>, dims: [usize; D]) -> Result<Vec<f32>, Tensor<D>> {
        use burn::backend::flex::{Flex, FlexTensor};
        if host_copy() || !is_flex_device(&t.device()) {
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

    #[cfg(all(feature = "burn", not(feature = "flex")))]
    fn host_gather<const D: usize>(&self, t: Tensor<D>, _dims: [usize; D]) -> Result<Vec<f32>, Tensor<D>> {
        Err(t)
    }

    /// Borrow read-only contiguous `f32` data of a Burn tensor with zero copies on Flex when
    /// already contiguous (even if `refcount > 1`, e.g. residual skip connections).
    #[cfg(all(feature = "burn", feature = "flex"))]
    fn with_host_ro<const D: usize, R>(&self, t: Tensor<D>, f: impl FnOnce(&[f32], [usize; D], &Device) -> R) -> R {
        use burn::backend::flex::Flex;
        let device = t.device();
        let dims = t.dims();
        if !host_copy() && is_flex_device(&device) {
            let ft = t.try_into_primitive::<Flex>().expect("flex build: tensor lives on Flex");
            if ft.dtype() == DType::F32 {
                if let Some((s, e)) = ft.layout().contiguous_offsets() {
                    let out = f(&ft.storage::<f32>()[s..e], dims, &device);
                    drop(ft);
                    return out;
                }
                let ft_c = ft.to_contiguous();
                drop(ft);
                let (s, e) = ft_c.layout().contiguous_offsets().expect("to_contiguous yields contiguous layout");
                let out = f(&ft_c.storage::<f32>()[s..e], dims, &device);
                drop(ft_c);
                return out;
            }
            let (v, _, _) = self.host(Tensor::<D>::from_primitive::<Flex>(ft));
            return f(&v, dims, &device);
        }
        let (v, _, _) = self.host(t);
        f(&v, dims, &device)
    }

    #[cfg(all(feature = "burn", not(feature = "flex")))]
    fn with_host_ro<const D: usize, R>(&self, t: Tensor<D>, f: impl FnOnce(&[f32], [usize; D], &Device) -> R) -> R {
        let (v, dims, device) = self.host(t);
        f(&v, dims, &device)
    }

    /// Wrap an owned `Vec<f32>` directly into a contiguous `FlexTensor` (zero `TensorData` bounce)
    /// when targeting Flex, falling back to [`Ctx::dev`] on other devices.
    #[cfg(all(feature = "burn", feature = "flex"))]
    fn dev_vec<const D: usize>(&self, v: Vec<f32>, dims: [usize; D], device: &Device) -> Tensor<D> {
        use burn::backend::flex::{Flex, FlexTensor, Layout};
        if is_flex_device(device) {
            let ft = FlexTensor::new(burn::tensor::Bytes::from_elems(v), Layout::contiguous(dims.into()), DType::F32);
            Tensor::from_primitive::<Flex>(ft)
        } else {
            self.dev(v, dims, device)
        }
    }

    #[cfg(all(feature = "burn", not(feature = "flex")))]
    fn dev_vec<const D: usize>(&self, v: Vec<f32>, dims: [usize; D], device: &Device) -> Tensor<D> {
        self.dev(v, dims, device)
    }

    #[cfg(feature = "burn")]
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

    #[cfg(feature = "burn")]
    fn dev<const D: usize>(&self, v: impl Into<HostBuf>, dims: [usize; D], device: &Device) -> Tensor<D> {
        let _p = self.scope(prof::COPY_OUT);
        match v.into() {
            HostBuf::Bytes(b) => Tensor::from_data(TensorData::from_bytes(b, dims, DType::F32), device),
            HostBuf::Vec(v) => Tensor::from_data(TensorData::new(v, dims), device),
        }
    }

    // ---------------- Linear ----------------

    /// `Linear::forward` (`y = x W + b`, `W: [d_in, d_out]`) through one GEMM; weights cached per weight `ParamId`.
    #[cfg(feature = "burn")]
    pub fn linear<const D: usize>(&self, l: &burn::nn::Linear, x: Tensor<D>) -> Tensor<D> {
        if should_bypass(&x) {
            return l.forward(x);
        }
        let _t = Timer::start(&self.linear_ns);
        let _ocr_t = self.ocr_prof_start();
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
            let kn = k.checked_mul(n).expect("linear: k*n overflow");
            let mut s_guard = VecScratchGuard::take(&SCRATCH);
            let s = &mut s_guard.buf;
            if s.len() < kn {
                s.resize(kn, 0.0);
            }
            w.dequantize_into(&mut s[..kn]);
            if self.neon_mode() {
                self.gemm_calls.fetch_add(1, Ordering::Relaxed);
                let pb = sgemm_neon::pack_b(&s[..kn], k, n, n);
                sgemm_neon::gemm(&xv, rows, &pb, &mut y, par);
            } else {
                self.sgemm(rows, n, k, &xv, &s[..kn], &mut y);
            }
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
        let out = self.dev(y, od, &device);
        self.record_ocr_prof(8, _ocr_t);
        out
    }

    #[cfg(feature = "burn")]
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
    #[cfg(feature = "burn")]
    pub fn take_linears<M: burn::module::Module>(&self, m: M) -> M {
        self.take_linears_tracked(m).0
    }

    /// Like [`Ctx::take_linears`], also returning the cached weight `ParamId`s so the caller can later call
    /// [`Ctx::evict_params`] on drop (RAII cache cleanup). `BURN_FAST_TAKE=0` leaves the module unchanged.
    #[cfg(feature = "burn")]
    pub fn take_linears_tracked<M: burn::module::Module>(&self, m: M) -> (M, Vec<u64>) {
        if std::env::var("BURN_FAST_TAKE").map(|v| v == "0").unwrap_or(false) {
            return (m, Vec::new());
        }
        self.take_packed_tracked(m, &mut HashMap::new(), &mut HashMap::new())
    }

    /// [`Ctx::take_linears`], taking packed INT4 / INT8 weights from `q4` / `q8` without materializing lazy
    /// Burn parameters. Matched entries are removed; remaining entries were not `Linear` weights.
    #[cfg(feature = "burn")]
    pub fn take_packed<M: burn::module::Module>(
        &self,
        m: M,
        q4: &mut HashMap<String, PackedQ4>,
        q8: &mut HashMap<String, PackedQ8>,
    ) -> M {
        self.take_packed_tracked(m, q4, q8).0
    }

    #[cfg(feature = "burn")]
    fn take_packed_tracked<M: burn::module::Module>(
        &self,
        m: M,
        q4: &mut HashMap<String, PackedQ4>,
        q8: &mut HashMap<String, PackedQ8>,
    ) -> (M, Vec<u64>) {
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
        let mut ids = Vec::with_capacity(t.pend.len());
        let mut c = self.lin_cache().write().unwrap_or_else(|e| e.into_inner());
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
            ids.push(id);
        }
        drop(c);
        (m, ids)
    }

    // ---------------- Conv2d weight cache & fast paths ----------------

    /// Moves every `Conv2d`'s weight/bias out of the Burn module into this context's `conv_cache`, replacing the
    /// Burn parameter tensors with 1-element placeholders so weights live in memory once. Returns `(m, ids)` for
    /// RAII eviction via [`Ctx::evict_params`]. `BURN_FAST_TAKE=0` leaves the module untouched.
    #[cfg(feature = "burn")]
    pub fn take_conv2ds<M: burn::module::Module>(&self, m: M) -> (M, Vec<u64>) {
        if std::env::var("BURN_FAST_TAKE").map(|v| v == "0").unwrap_or(false) {
            return (m, Vec::new());
        }
        struct ConvTaker {
            path: Vec<(String, bool)>,
            pend: HashMap<String, (Option<(u64, Vec<f32>, [usize; 4])>, Option<Vec<f32>>)>,
        }
        impl burn::module::ModuleMapper for ConvTaker {
            fn enter_module(&mut self, name: &str, ty: &str) {
                self.path.push((name.to_string(), ty == "Struct:Conv2d"));
            }
            fn exit_module(&mut self, _name: &str, _ty: &str) {
                self.path.pop();
            }
            fn map_float<const D: usize>(
                &mut self,
                p: burn::module::Param<Tensor<D>>,
            ) -> burn::module::Param<Tensor<D>> {
                let Some(i) = self.path.iter().rposition(|(_, is_conv)| *is_conv) else {
                    return p;
                };
                let field = self.path[i].0.clone();
                if !((D == 4 && field == "weight") || (D == 1 && field == "bias")) {
                    return p;
                }
                let key: String = self.path[..i].iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(".");
                let id = p.id;
                let t = p.into_value();
                let t = if matches!(t.dtype(), DType::QFloat(_)) { t.dequantize() } else { t };
                let device = t.device();
                let dims = t.dims();
                let v = t.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 conv param");
                let entry = self.pend.entry(key).or_insert((None, None));
                if D == 4 {
                    entry.0 = Some((id.val(), v, [dims[0], dims[1], dims[2], dims[3]]));
                } else {
                    entry.1 = Some(v);
                }
                burn::module::Param::initialized(id, Tensor::<D>::zeros([1usize; D], &device))
            }
        }
        let mut taker = ConvTaker { path: Vec::new(), pend: HashMap::new() };
        let m = m.map(&mut taker);
        let mut ids = Vec::with_capacity(taker.pend.len());
        let mut cache = self.conv2d_cache().write().unwrap_or_else(|e| e.into_inner());
        for (key, (w_opt, b_opt)) in taker.pend {
            let (id, wv, [c_out, c_in_g, kh, kw]) =
                w_opt.unwrap_or_else(|| panic!("take_conv2ds: bias without weight at {key}"));
            let cw = Arc::new(Conv2dW::new(c_out, c_in_g, kh, kw, wv, b_opt));
            cache.insert(id, cw);
            ids.push(id);
        }
        drop(cache);
        (m, ids)
    }

    #[cfg(feature = "burn")]
    fn cached_conv2d(&self, c: &burn::nn::conv::Conv2d) -> Arc<Conv2dW> {
        let key = c.weight.id.val();
        if let Some(w) = self.conv2d_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
            return w;
        }
        let wt = c.weight.val();
        let [c_out, c_in_g, kh, kw] = wt.dims();
        let wv = wt.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 conv weight");
        let bv =
            c.bias.as_ref().map(|b| b.val().into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 conv bias"));
        let w = Arc::new(Conv2dW::new(c_out, c_in_g, kh, kw, wv, bv));
        self.conv2d_cache().write().unwrap_or_else(|e| e.into_inner()).insert(key, w.clone());
        w
    }

    #[cfg(feature = "burn")]
    fn cached_bias4(&self, bias: &burn::module::Param<Tensor<4>>) -> Arc<[f32]> {
        let key = bias.id.val();
        if let Some(b) = self.bias4_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
            return b;
        }
        let bt = bias.val();
        let dims = bt.dims();
        assert!(dims[0] == 1 && dims[2] == 1 && dims[3] == 1, "conv2d_bias: expected [1, C, 1, 1] bias, got {dims:?}");
        let bv = bt.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 4D bias");
        let arc: Arc<[f32]> = Arc::from(bv);
        self.bias4_cache().write().unwrap_or_else(|e| e.into_inner()).insert(key, arc.clone());
        arc
    }

    /// Fast CPU `Conv2d::forward` dispatched across 1x1 pointwise, depthwise, small-channel, and L2-tiled
    /// general `k x k` kernels. Falls back to Burn on non-CPU devices or when [`with_bypass`] is active.
    #[cfg(feature = "burn")]
    pub fn conv2d(&self, c: &burn::nn::conv::Conv2d, x: Tensor<4>) -> Tensor<4> {
        if should_bypass(&x) {
            return c.forward(x);
        }
        let w = self.cached_conv2d(c);
        // `burn-nn 0.22.1`'s `Conv2d::forward` computes `PaddingConfig2d::Same` without factoring in dilation.
        // Pass `pad_dil = [1, 1]` for `Same` so output shape/values stay 100% identical to Burn's `Conv2d::forward`
        // while still running on cached weights after `take_conv2ds`.
        let pad_dil = if matches!(c.padding, burn::nn::PaddingConfig2d::Same) { [1, 1] } else { c.dilation };
        let (out, out_dims, device) = self.with_host_ro(x, |xv, [batch, c_in, in_h, in_w], device| {
            let (pad_tb, pad_lr) =
                crate::conv2d::padding_2d_pairs(&c.padding, in_h, in_w, [w.kh, w.kw], c.stride, pad_dil);
            let params = crate::conv2d::Conv2dParams {
                batch,
                c_in,
                in_h,
                in_w,
                stride: c.stride,
                dilation: c.dilation,
                groups: c.groups,
                pad_tb,
                pad_lr,
            };
            let (out, out_dims) = crate::conv2d::conv2d_host(self, xv, &w, w.bias.as_deref(), params, self.threads());
            (out, out_dims, device.clone())
        });
        self.dev_vec(out, out_dims, &device)
    }

    /// Fast CPU `Conv2d::forward(x) + bias` with an external `[1, C_out, 1, 1]` bias parameter fused into the
    /// convolution epilogue (eliminates a separate 4D broadcast add pass).
    #[cfg(feature = "burn")]
    pub fn conv2d_bias(
        &self,
        c: &burn::nn::conv::Conv2d,
        bias: &burn::module::Param<Tensor<4>>,
        x: Tensor<4>,
    ) -> Tensor<4> {
        if should_bypass(&x) {
            return c.forward(x).add(bias.val());
        }
        let w = self.cached_conv2d(c);
        let b4 = self.cached_bias4(bias);
        let combined: Option<Vec<f32>> = w.bias.as_deref().map(|b1| {
            assert_eq!(b1.len(), b4.len(), "conv2d_bias: conv bias and 4D bias channel mismatch");
            b1.iter().zip(b4.iter()).map(|(a, b)| a + b).collect()
        });
        let eff_bias: &[f32] = combined.as_deref().unwrap_or(&b4);
        let pad_dil = if matches!(c.padding, burn::nn::PaddingConfig2d::Same) { [1, 1] } else { c.dilation };
        let (out, out_dims, device) = self.with_host_ro(x, |xv, [batch, c_in, in_h, in_w], device| {
            let (pad_tb, pad_lr) =
                crate::conv2d::padding_2d_pairs(&c.padding, in_h, in_w, [w.kh, w.kw], c.stride, pad_dil);
            let params = crate::conv2d::Conv2dParams {
                batch,
                c_in,
                in_h,
                in_w,
                stride: c.stride,
                dilation: c.dilation,
                groups: c.groups,
                pad_tb,
                pad_lr,
            };
            let (out, out_dims) = crate::conv2d::conv2d_host(self, xv, &w, Some(eff_bias), params, self.threads());
            (out, out_dims, device.clone())
        });
        self.dev_vec(out, out_dims, &device)
    }

    // ---------------- BatchNorm (folded inference affine) ----------------

    /// Fast inference `BatchNorm::forward` for any `[N, C, ...]` tensor (`D >= 2`), pre-folding
    /// `scale = gamma / sqrt(running_var + eps)` and `shift = beta - running_mean * scale` per channel
    /// (cached by `bn.gamma.id.val()`) and applying `y = x * scale + shift` in-place.
    #[cfg(feature = "burn")]
    pub fn batch_norm<const D: usize>(&self, bn: &burn::nn::BatchNorm, x: Tensor<D>) -> Tensor<D> {
        if should_bypass(&x) || D < 2 || (x.device().is_autodiff() && bn.training.is_enabled()) {
            return bn.forward(x);
        }
        let _ocr_t = self.ocr_prof_start();
        let key = bn.gamma.id.val();
        let cached = self.bn_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
        let bw = match cached {
            Some(bw) => bw,
            None => {
                let gamma = vec1(bn.gamma.val());
                let beta = vec1(bn.beta.val());
                let mean = vec1(bn.running_mean.value());
                let var = vec1(bn.running_var.value());
                let c = gamma.len();
                assert!(
                    beta.len() == c && mean.len() == c && var.len() == c,
                    "batch_norm: parameter channel lengths mismatch"
                );
                let eps = bn.epsilon;
                let mut scale = Vec::with_capacity(c);
                let mut shift = Vec::with_capacity(c);
                for i in 0..c {
                    let sc = (gamma[i] as f64) / ((var[i] as f64) + eps).sqrt();
                    let sh = (beta[i] as f64) - (mean[i] as f64) * sc;
                    scale.push(sc as f32);
                    shift.push(sh as f32);
                }
                let bw = Arc::new(BnW { scale, shift });
                self.bn_cache().write().unwrap_or_else(|e| e.into_inner()).insert(key, bw.clone());
                bw
            }
        };
        let (mut v, dims, device) = self.host(x);
        let c = dims[1];
        assert_eq!(bw.scale.len(), c, "batch_norm: channel count mismatch");
        let spatial: usize = dims[2..].iter().product();
        if spatial == 0 || dims[0] == 0 || c == 0 {
            let out = self.dev(v, dims, &device);
            self.record_ocr_prof(7, _ocr_t);
            return out;
        }
        let apply_plane = |(idx, plane): (usize, &mut [f32])| {
            let ch = idx % c;
            let sc = bw.scale[ch];
            let sh = bw.shift[ch];
            for val in plane.iter_mut() {
                *val = fmadd(*val, sc, sh);
            }
        };
        let t = self.threads();
        if t > 1 && v.len() >= 1 << 15 && dims[0] * c > 1 {
            use rayon::prelude::*;
            v.par_chunks_exact_mut(spatial).enumerate().for_each(apply_plane);
        } else {
            v.chunks_exact_mut(spatial).enumerate().for_each(apply_plane);
        }
        let out = self.dev(v, dims, &device);
        self.record_ocr_prof(7, _ocr_t);
        out
    }

    // ---------------- batched matmul ----------------

    /// Batched matmul through one GEMM per batch (`b` or `a` broadcast over batch); optional INT8 path when
    /// [`Ctx::set_attn`] selects `"int8"`.
    #[cfg(feature = "burn")]
    pub fn fmatmul<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        if should_bypass(&a) || should_bypass(&b) {
            return a.matmul(b);
        }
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
        #[cfg(not(target_family = "wasm"))]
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
        #[cfg(not(target_family = "wasm"))]
        if let Some(t0) = prof {
            let mut p = self.mmprof().lock().unwrap();
            let e = p.entry((batch, m, k, n, int8)).or_insert((0, 0));
            *e = (e.0 + 1, e.1 + t0.elapsed().as_nanos() as u64);
        }
        let _copy = Timer::start(&self.matmul_copy_ns);
        self.dev(c, od, &device)
    }

    #[cfg(feature = "burn")]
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
    #[cfg(feature = "burn")]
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

    #[cfg(feature = "burn")]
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

    #[cfg(feature = "burn")]
    fn unary<const D: usize>(&self, t: Tensor<D>, f: fn(&mut [f32])) -> Tensor<D> {
        let _p = self.scope(prof::UNARY);
        let (mut v, d, device) = self.host(t);
        self.map_inplace(&mut v, f);
        self.dev(v, d, &device)
    }

    #[cfg(feature = "burn")]
    pub fn fexp<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        if should_bypass(&t) {
            return t.exp();
        }
        self.unary(t, exp_slice)
    }

    #[cfg(feature = "burn")]
    pub fn flog<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        if should_bypass(&t) {
            return t.log();
        }
        self.unary(t, log_slice)
    }

    #[cfg(feature = "burn")]
    pub fn ftanh<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        if should_bypass(&t) {
            return t.tanh();
        }
        self.unary(t, tanh_slice)
    }

    /// `x^2` / `x^-0.5` / `x^0.5` fast paths for constant scalar exponents.
    #[cfg(feature = "burn")]
    pub fn fpow<const D: usize, const E: usize>(&self, t: Tensor<D>, c: Tensor<E>) -> Tensor<D> {
        let cv = c.into_data().convert::<f32>().try_into_vec::<f32>().expect("pow exponent");
        assert_eq!(cv.len(), 1, "fpow: only scalar exponents are supported");
        let e = cv[0];
        if should_bypass(&t) {
            return t.powf_scalar(e);
        }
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
    #[cfg(feature = "burn")]
    pub fn fadd<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 0) {
            Ok(t) => t,
            Err((a, b)) => a.add(b),
        }
    }

    /// `a - b`, as [`Ctx::fadd`].
    #[cfg(feature = "burn")]
    pub fn fsub<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 1) {
            Ok(t) => t,
            Err((a, b)) => a.sub(b),
        }
    }

    /// `a * b`, as [`Ctx::fadd`].
    #[cfg(feature = "burn")]
    pub fn fmul<const D: usize>(&self, a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
        match self.binop_par(a, b, 2) {
            Ok(t) => t,
            Err((a, b)) => a.mul(b),
        }
    }

    #[cfg(all(feature = "burn", not(feature = "flex")))]
    fn binop_par<const D: usize>(
        &self,
        a: Tensor<D>,
        b: Tensor<D>,
        _op: u8,
    ) -> Result<Tensor<D>, (Tensor<D>, Tensor<D>)> {
        Err((a, b))
    }

    #[cfg(all(feature = "burn", feature = "flex"))]
    fn binop_par<const D: usize>(
        &self,
        a: Tensor<D>,
        b: Tensor<D>,
        op: u8,
    ) -> Result<Tensor<D>, (Tensor<D>, Tensor<D>)> {
        use burn::backend::flex::{Flex, FlexTensor, Layout};
        let (ad, bd) = (a.dims(), b.dims());
        let n: usize = ad.iter().product();
        if binop_serial()
            || is_bypassed()
            || !is_flex_device(&a.device())
            || !is_flex_device(&b.device())
            || n < 1 << 15
            || (0..D).any(|i| bd[i] != ad[i] && bd[i] != 1)
        {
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
    #[cfg(feature = "burn")]
    pub fn contig<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        let device = t.device();
        let dims = t.dims();
        match self.host_gather(t, dims) {
            Ok(v) => self.dev(v, dims, &device),
            Err(t) => t,
        }
    }

    /// Logistic sigmoid.
    #[cfg(feature = "burn")]
    pub fn sigmoid<const D: usize>(&self, t: Tensor<D>) -> Tensor<D> {
        if should_bypass(&t) {
            return burn::tensor::activation::sigmoid(t);
        }
        let _ocr_t = self.ocr_prof_start();
        let _p = self.scope(prof::SIGMOID);
        let (mut v, d, device) = self.host(t);
        self.map_inplace(&mut v, sigmoid_slice);
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(7, _ocr_t);
        out
    }

    /// ReLU (`max(x, 0)`) in 1 in-place pass on `HostBuf`.
    #[cfg(feature = "burn")]
    pub fn relu<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        if should_bypass(&x) {
            return burn::tensor::activation::relu(x);
        }
        let _ocr_t = self.ocr_prof_start();
        let _p = self.scope(prof::UNARY);
        let (mut v, d, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            for val in s.iter_mut() {
                *val = val.max(0.0);
            }
        });
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(5, _ocr_t);
        out
    }

    /// HardSigmoid (`clamp(alpha * x + beta, 0, 1)`) in 1 in-place pass on `HostBuf`.
    #[cfg(feature = "burn")]
    pub fn hard_sigmoid<const D: usize>(&self, x: Tensor<D>, alpha: f64, beta: f64) -> Tensor<D> {
        if should_bypass(&x) {
            return x.mul_scalar(alpha).add_scalar(beta).clamp(0.0, 1.0);
        }
        let _ocr_t = self.ocr_prof_start();
        let _p = self.scope(prof::UNARY);
        let (a, b) = (alpha as f32, beta as f32);
        let (mut v, d, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            for val in s.iter_mut() {
                *val = fmadd(*val, a, b).clamp(0.0, 1.0);
            }
        });
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(6, _ocr_t);
        out
    }

    /// HardSwish (`x * clamp(alpha * x + beta, 0, 1)`) in 1 in-place pass on `HostBuf`.
    #[cfg(feature = "burn")]
    pub fn hard_swish<const D: usize>(&self, x: Tensor<D>, alpha: f64, beta: f64) -> Tensor<D> {
        if should_bypass(&x) {
            return x.clone().mul(x.mul_scalar(alpha).add_scalar(beta).clamp(0.0, 1.0));
        }
        let _ocr_t = self.ocr_prof_start();
        let _p = self.scope(prof::UNARY);
        let (a, b) = (alpha as f32, beta as f32);
        let (mut v, d, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            for val in s.iter_mut() {
                *val *= fmadd(*val, a, b).clamp(0.0, 1.0);
            }
        });
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(6, _ocr_t);
        out
    }

    /// SiLU (`x * sigmoid(x)`) in 1 in-place pass on `HostBuf` using tiled 256-float [`sigmoid_slice`].
    #[cfg(feature = "burn")]
    pub fn silu<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        if should_bypass(&x) {
            return burn::tensor::activation::silu(x);
        }
        let _ocr_t = self.ocr_prof_start();
        let _p = self.scope(prof::SIGMOID);
        let (mut v, d, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            const B: usize = 256;
            let mut tmp = [0f32; B];
            for blk in s.chunks_mut(B) {
                let k = blk.len();
                tmp[..k].copy_from_slice(blk);
                sigmoid_slice(&mut tmp[..k]);
                for (xv, &sig) in blk.iter_mut().zip(&tmp[..k]) {
                    *xv *= sig;
                }
            }
        });
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(7, _ocr_t);
        out
    }

    /// Softmax along `dim` (vectorised when `dim` is the last axis).
    #[cfg(feature = "burn")]
    pub fn softmax<const D: usize>(&self, t: Tensor<D>, dim: usize) -> Tensor<D> {
        if should_bypass(&t) || dim != D - 1 {
            return burn::tensor::activation::softmax(t, dim);
        }
        let _ocr_t = self.ocr_prof_start();
        let _timer = OpTimer::start(&self.op_ns[4]);
        let _p = self.scope(prof::SOFTMAX);
        let (mut v, d, device) = self.host(t);
        let n = d[D - 1];
        if v.is_empty() || n == 0 {
            let out = self.dev(v, d, &device);
            self.record_ocr_prof(7, _ocr_t);
            return out;
        }
        let rows = |c: &mut [f32]| {
            for r in c.chunks_exact_mut(n) {
                let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s = exp_shift_sum(r, m);
                let inv = 1.0 / s;
                r.iter_mut().for_each(|x| *x *= inv);
            }
        };
        self.par_rows(&mut v, n, rows);
        let out = self.dev(v, d, &device);
        self.record_ocr_prof(7, _ocr_t);
        out
    }

    /// Fused SwooshL/SwooshR: `w = log(one + exp(x - a))` (or `x - a` where `+inf`), `y = w - x * b - d`.
    #[cfg(feature = "burn")]
    pub fn swoosh<const D: usize>(
        &self,
        x: Tensor<D>,
        a: Tensor<1>,
        b: Tensor<1>,
        one: Tensor<1>,
        d: Tensor<1>,
    ) -> Tensor<D> {
        if should_bypass(&x) {
            let u = |t: Tensor<1>| t.reshape([1usize; D]);
            let sub = x.clone().sub(u(a));
            let l = sub.clone().exp().add(u(one)).log();
            let w = l.clone().mask_where(l.equal_elem(f32::INFINITY), sub);
            return w.sub(x.mul(u(b))).sub(u(d));
        }
        let _timer = OpTimer::start(&self.op_ns[3]);
        let _p = self.scope(prof::SWOOSH);
        let (a, b, one, d) = (scalar1(a), scalar1(b), scalar1(one), scalar1(d));
        let softplus = self.d.swoosh_softplus && !swoosh_exact();
        let (mut v, dims, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| swoosh_slice(s, a, b, one, d, softplus));
        self.dev(v, dims, &device)
    }

    /// Fused BiasNorm: `y = x * (mean_last((x - bias)^2))^e2 * scale` (`e1 == 2`, `e2 == -0.5`).
    #[cfg(feature = "burn")]
    pub fn bias_norm<const D: usize>(
        &self,
        x: Tensor<D>,
        bias: Tensor<1>,
        e1: Tensor<1>,
        e2: Tensor<1>,
        scale: Tensor<1>,
    ) -> Tensor<D> {
        if should_bypass(&x) {
            let last = D - 1;
            let [n] = bias.dims();
            let mut b_shape = [1usize; D];
            b_shape[last] = n;
            let diff = x.clone().sub(bias.reshape(b_shape));
            let mean = diff.powf_scalar(scalar1(e1)).mean_dim(last);
            return x.mul(mean.powf_scalar(scalar1(e2))).mul(scale.reshape([1usize; D]));
        }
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
    #[cfg(feature = "burn")]
    pub fn bypass<const D: usize>(&self, base: Tensor<D>, x: Tensor<D>, c: Tensor<1>) -> Tensor<D> {
        if should_bypass(&base) || should_bypass(&x) {
            let [cn] = c.dims();
            let mut c_shape = [1usize; D];
            c_shape[D - 1] = cn;
            return base.clone().add(x.sub(base).mul(c.reshape(c_shape)));
        }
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
    #[cfg(feature = "burn")]
    pub fn glu<const D: usize>(&self, x: Tensor<D>, half: usize) -> Tensor<D> {
        if should_bypass(&x) {
            let dims = x.dims();
            assert_eq!(dims[D - 1], 2 * half, "glu: last axis must be 2 x half");
            let a = x.clone().narrow(D - 1, 0, half);
            let g = x.narrow(D - 1, half, half);
            return a.mul(burn::tensor::activation::sigmoid(g));
        }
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

    /// Fused exact-erf GELU: `y = x * (erf(x / c) + one) * half`. `BURN_FAST_UNFUSE=gelu` or [`with_bypass`]
    /// runs Burn's unfused ops (works for arbitrary rank `D`).
    #[cfg(feature = "burn")]
    pub fn gelu<const D: usize>(&self, x: Tensor<D>, c: Tensor<1>, one: Tensor<1>, half: Tensor<1>) -> Tensor<D> {
        if should_bypass(&x) || unfused("gelu") {
            let u = |c: Tensor<1>| c.reshape([1usize; D]);
            return x.clone().mul(x.div(u(c)).erf().add(u(one))).mul(u(half));
        }
        let _ocr_t = self.ocr_prof_start();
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
        let out = self.dev(v, dims, &device);
        self.record_ocr_prof(4, _ocr_t);
        out
    }

    /// Fused unscaled exact-erf GELU: `y = x * (erf(x / c) + one)` where `c ≈ sqrt(2)` and `one ≈ 1.0`
    /// (used when the `* 0.5` factor lives in a downstream submodule).
    #[cfg(feature = "burn")]
    pub fn gelu_unscaled<const D: usize>(&self, x: Tensor<D>, c: Tensor<1>, one: Tensor<1>) -> Tensor<D> {
        if should_bypass(&x) || unfused("gelu") {
            let u = |t: Tensor<1>| t.reshape([1usize; D]);
            return x.clone().mul(x.div(u(c)).erf().add(u(one)));
        }
        let _ocr_t = self.ocr_prof_start();
        let _timer = OpTimer::start(&self.op_ns[1]);
        let (c_val, one_val) = (scalar1(c), scalar1(one));
        assert!(
            c_val.is_finite()
                && c_val > 0.0
                && (c_val - std::f32::consts::SQRT_2).abs() < 1e-3
                && (one_val - 1.0).abs() < 1e-4,
            "gelu_unscaled: expected c ≈ sqrt(2) and one ≈ 1.0, got c={c_val}, one={one_val}"
        );
        let inv_c = 1.0 / c_val;
        let (mut v, dims, device) = self.host(x);
        self.map_inplace(&mut v, |s: &mut [f32]| {
            const B: usize = 256;
            let (mut e, mut tb) = ([0f32; B], [0f32; B]);
            for blk in s.chunks_mut(B) {
                let k = blk.len();
                e[..k].copy_from_slice(blk);
                erf_block(&mut e[..k], &mut tb[..k], inv_c);
                for (xv, ec) in blk.iter_mut().zip(&e[..k]) {
                    let erf = if *xv >= 0.0 { 1.0 - *ec } else { *ec - 1.0 };
                    *xv *= erf + one_val;
                }
            }
        });
        let out = self.dev(v, dims, &device);
        self.record_ocr_prof(4, _ocr_t);
        out
    }

    /// Fused layer-scale residual: `res (B, C, T) + transpose(scale * y (B, T, C))` without materializing transpose.
    /// `BURN_FAST_UNFUSE=scale` or [`with_bypass`] uses Burn's unfused ops.
    #[cfg(feature = "burn")]
    pub fn scale_add_t(&self, res: Tensor<3>, y: Tensor<3>, scale: Tensor<1>) -> Tensor<3> {
        if should_bypass(&res) || should_bypass(&y) || unfused("scale") {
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

    /// Fused LayerNorm over the last axis. `BURN_FAST_UNFUSE=ln` or [`with_bypass`] runs Burn's module.
    #[cfg(feature = "burn")]
    pub fn layer_norm<const D: usize>(&self, ln: &burn::nn::LayerNorm, eps: f32, x: Tensor<D>) -> Tensor<D> {
        if should_bypass(&x) || unfused("ln") {
            return ln.forward(x);
        }
        let _timer = OpTimer::start(&self.op_ns[0]);
        let g = vec1(ln.gamma.val());
        let bta = ln.beta.as_ref().map(|b| vec1(b.val()));
        let (mut v, dims, device) = self.host(x);
        let n = dims[D - 1];
        assert_eq!(g.len(), n, "layer_norm: gamma length");
        if v.is_empty() || n == 0 {
            return self.dev(v, dims, &device);
        }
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

    /// Fused LayerNorm over the last axis from raw ONNX-exported `Param<Tensor<1>>` `(eps, gamma, beta)`
    /// (cached by `(eps.id, gamma.id, beta.id)`). Runs in 1 in-place pass on `HostBuf`.
    #[cfg(feature = "burn")]
    pub fn layer_norm_raw<const D: usize>(
        &self,
        x: Tensor<D>,
        eps: &burn::module::Param<Tensor<1>>,
        gamma: &burn::module::Param<Tensor<1>>,
        beta: &burn::module::Param<Tensor<1>>,
    ) -> Tensor<D> {
        if should_bypass(&x) || unfused("ln") {
            let last = D - 1;
            let mean = x.clone().mean_dim(last);
            let diff = x.sub(mean);
            let var = diff.clone().powf_scalar(2.0).mean_dim(last);
            let eps_t = eps.val().reshape([1usize; D]);
            let norm = diff.div(var.add(eps_t).sqrt());
            let g_t = gamma.val();
            let [n] = g_t.dims();
            let mut g_shape = [1usize; D];
            g_shape[last] = n;
            return norm.mul(g_t.reshape(g_shape)).add(beta.val().reshape(g_shape));
        }
        let _ocr_t = self.ocr_prof_start();
        let _timer = OpTimer::start(&self.op_ns[0]);
        let key = (eps.id.val(), gamma.id.val(), beta.id.val());
        let cached = self.ln_cache().read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
        let lw = match cached {
            Some(lw) => lw,
            None => {
                let eps_v = scalar1(eps.val());
                let g = vec1(gamma.val());
                let b = vec1(beta.val());
                assert_eq!(g.len(), b.len(), "layer_norm_raw: gamma/beta length mismatch");
                let lw = Arc::new(LnRawW { eps: eps_v, gamma: g, beta: b });
                self.ln_cache().write().unwrap_or_else(|e| e.into_inner()).insert(key, lw.clone());
                lw
            }
        };
        let (mut v, dims, device) = self.host(x);
        let n = dims[D - 1];
        assert_eq!(lw.gamma.len(), n, "layer_norm_raw: gamma length mismatch");
        if v.is_empty() || n == 0 {
            let out = self.dev(v, dims, &device);
            self.record_ocr_prof(7, _ocr_t);
            return out;
        }
        let eps_v = lw.eps;
        let g = &lw.gamma;
        let bta = &lw.beta;
        let rows = |c: &mut [f32]| {
            for r in c.chunks_exact_mut(n) {
                let mean = r.iter().sum::<f32>() / n as f32;
                let var = r.iter().map(|xv| (*xv - mean) * (*xv - mean)).sum::<f32>() / n as f32;
                let inv = 1.0 / (var + eps_v).sqrt();
                for ((xv, &gv), &bv) in r.iter_mut().zip(g).zip(bta) {
                    *xv = fmadd((*xv - mean) * inv, gv, bv);
                }
            }
        };
        self.par_rows(&mut v, n, rows);
        let out = self.dev(v, dims, &device);
        self.record_ocr_prof(7, _ocr_t);
        out
    }

    /// Fast CPU scaled dot-product attention `softmax((Q @ K^T) * scale) @ V` for
    /// `q: [B, H, Tq, D]`, `k: [B, H, Tk, D]`, `v: [B, H, Tk, Dv]` -> `[B, H, Tq, Dv]`.
    /// Parallelizes across all `(b, h)` heads using [`Ctx::sgemm_nt`], [`exp_shift_sum`], and [`Ctx::sgemm_nn`].
    #[cfg(feature = "burn")]
    pub fn attention_f32(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32) -> Tensor<4> {
        if should_bypass(&q) || should_bypass(&k) || should_bypass(&v) {
            let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale);
            let weights = burn::tensor::activation::softmax(scores, 3);
            return weights.matmul(v);
        }
        let _ocr_t = self.ocr_prof_start();
        let _t = Timer::start(&self.matmul_ns);
        let _p = self.scope(prof::BMM);
        let [b, h, tq, d] = q.dims();
        let [kb, kh, tk, kd] = k.dims();
        let [vb, vh, vtk, dv] = v.dims();
        assert!(
            b == kb && b == vb && h == kh && h == vh && d == kd && tk == vtk,
            "attention_f32: shape mismatch q={:?}, k={:?}, v={:?}",
            [b, h, tq, d],
            [kb, kh, tk, kd],
            [vb, vh, vtk, dv]
        );
        let device = q.device();
        let bh = b.checked_mul(h).expect("attention_f32: B*H overflow");
        let out_len = bh.checked_mul(tq).and_then(|x| x.checked_mul(dv)).expect("attention_f32: output overflow");
        if out_len == 0 || tk == 0 {
            let res = Tensor::zeros([b, h, tq, dv], &device);
            self.record_ocr_prof(8, _ocr_t);
            return res;
        }
        let (qv, _, _) = self.host(q);
        let (kv, _, _) = self.host(k);
        let (vv, _, _) = self.host(v);
        let mut out = vec![0.0f32; out_len];
        let q_stride = tq * d;
        let k_stride = tk * d;
        let v_stride = tk * dv;
        let o_stride = tq * dv;
        let threads = self.threads();
        let par_heads = threads > 1 && bh > 1 && !self.accel();
        let inner_par = if par_heads {
            false
        } else {
            self.accel() || (threads > 1 && tq.saturating_mul(tk).saturating_mul(d) >= 64 * 1024)
        };
        let scores_need = tq.checked_mul(tk).expect("attention_f32: Tq*Tk overflow");

        let run_head = |hi: usize, o_head: &mut [f32]| {
            let q_head = &qv[hi * q_stride..(hi + 1) * q_stride];
            let k_head = &kv[hi * k_stride..(hi + 1) * k_stride];
            let v_head = &vv[hi * v_stride..(hi + 1) * v_stride];
            let mut sc_guard = VecScratchGuard::take(&ATTN_SCRATCH);
            let sc = &mut sc_guard.buf;
            if sc.len() < scores_need {
                sc.resize(scores_need, 0.0);
            }
            let scores = &mut sc[..scores_need];
            self.sgemm_nt(tq, tk, d, q_head, k_head, scores, tk, inner_par);
            for row in scores.chunks_exact_mut(tk) {
                let mut m = f32::NEG_INFINITY;
                for val in row.iter_mut() {
                    *val *= scale;
                    m = m.max(*val);
                }
                let sum = exp_shift_sum(row, m);
                let inv = 1.0 / sum;
                for val in row.iter_mut() {
                    *val *= inv;
                }
            }
            self.sgemm_nn(tq, dv, tk, scores, v_head, o_head, inner_par);
        };

        if par_heads {
            use rayon::prelude::*;
            out.par_chunks_mut(o_stride).enumerate().for_each(|(hi, oh)| run_head(hi, oh));
        } else {
            for (hi, oh) in out.chunks_mut(o_stride).enumerate() {
                run_head(hi, oh);
            }
        }
        let res = self.dev_vec(out, [b, h, tq, dv], &device);
        self.record_ocr_prof(8, _ocr_t);
        res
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

#[cfg(feature = "burn")]
fn host_copy() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var("BURN_FAST_HOST_COPY").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(all(feature = "burn", feature = "flex"))]
fn binop_serial() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var("BURN_FAST_BINOP").is_ok_and(|v| v.trim() == "serial"))
}

#[cfg(feature = "burn")]
fn map_chunks() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("BURN_FAST_MAP_CHUNKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).max(1)
    })
}

#[cfg(feature = "burn")]
fn swoosh_exact() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("BURN_FAST_SWOOSH").is_ok_and(|v| v.trim() == "exact"))
}

#[cfg(all(feature = "burn", not(target_family = "wasm")))]
fn unfused(op: &str) -> bool {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(|| std::env::var("BURN_FAST_UNFUSE").unwrap_or_default()).split(',').any(|x| x == op)
}
#[cfg(all(feature = "burn", target_family = "wasm"))]
fn unfused(_op: &str) -> bool {
    false
}

#[cfg(feature = "burn")]
struct Timer<'a> {
    #[cfg(not(target_family = "wasm"))]
    c: &'a AtomicU64,
    #[cfg(not(target_family = "wasm"))]
    t0: std::time::Instant,
    #[cfg(target_family = "wasm")]
    _c: std::marker::PhantomData<&'a AtomicU64>,
}

#[cfg(feature = "burn")]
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

#[cfg(all(feature = "burn", not(target_family = "wasm")))]
impl Drop for Timer<'_> {
    fn drop(&mut self) {
        self.c.fetch_add(self.elapsed_ns(), Ordering::Relaxed);
    }
}

#[cfg(feature = "burn")]
type OpTimer<'a> = Timer<'a>;

/// A tensor's f32 values on the host, reusing a uniquely owned contiguous Flex buffer in place when aligned.
/// `BURN_FAST_HOST_COPY=1` restores the copying path.
#[cfg(feature = "burn")]
pub(crate) enum HostBuf {
    Bytes(burn::tensor::Bytes),
    Vec(Vec<f32>),
}

#[cfg(feature = "burn")]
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

#[cfg(feature = "burn")]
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

#[cfg(feature = "burn")]
impl From<Vec<f32>> for HostBuf {
    fn from(v: Vec<f32>) -> Self {
        HostBuf::Vec(v)
    }
}

/// A cached Linear weight: f32 (plain or NEON-packed) or packed int4 / int8.
#[cfg(feature = "burn")]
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
#[cfg(feature = "burn")]
type W = Arc<LinW>;

#[cfg(feature = "burn")]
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

#[cfg(feature = "burn")]
struct BnW {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

#[cfg(feature = "burn")]
struct LnRawW {
    eps: f32,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

#[cfg(feature = "burn")]
thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static ATTN_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Work-stealing-safe RAII TLS `Vec<f32>` guard: moves the buffer out of TLS before Rayon/GEMM
/// calls (zero `BorrowMutError` on re-entrant work-stealing) and restores the larger-capacity buffer
/// back to TLS on drop/unwind.
#[cfg(feature = "burn")]
struct VecScratchGuard {
    slot: &'static std::thread::LocalKey<std::cell::RefCell<Vec<f32>>>,
    buf: Vec<f32>,
}

#[cfg(feature = "burn")]
impl VecScratchGuard {
    fn take(slot: &'static std::thread::LocalKey<std::cell::RefCell<Vec<f32>>>) -> Self {
        let buf = slot
            .try_with(|cell| cell.try_borrow_mut().ok().map(|mut b| std::mem::take(&mut *b)))
            .ok()
            .flatten()
            .unwrap_or_default();
        Self { slot, buf }
    }
}

#[cfg(feature = "burn")]
impl Drop for VecScratchGuard {
    fn drop(&mut self) {
        let mine = std::mem::take(&mut self.buf);
        let _ = self.slot.try_with(|cell| {
            if let Ok(mut b) = cell.try_borrow_mut()
                && mine.capacity() > b.capacity()
            {
                *b = mine;
            }
        });
    }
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

    /// `C(m x n, row stride ldc) = A(m x k) * B(n x k)^T`, row-major.
    /// Dispatches `m == 1` to `cblas_sgemv` and `m > 1` to `cblas_sgemm`.
    pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
        if m == 0 || n == 0 {
            return;
        }
        assert!(
            m <= c_int::MAX as usize
                && n <= c_int::MAX as usize
                && k <= c_int::MAX as usize
                && ldc <= c_int::MAX as usize,
            "accelerate sgemm_nt: dim exceeds c_int::MAX"
        );
        assert!(ldc >= n, "accelerate sgemm_nt: ldc < n");
        assert!(m.checked_mul(k).is_some_and(|mk| a.len() >= mk), "accelerate sgemm_nt: a length");
        assert!(n.checked_mul(k).is_some_and(|nk| b.len() >= nk), "accelerate sgemm_nt: b length");
        assert!(
            (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n)).is_some_and(|need| c.len() >= need),
            "accelerate sgemm_nt: c length"
        );
        if k == 0 {
            for r in 0..m {
                c[r * ldc..r * ldc + n].fill(0.0);
            }
            return;
        }
        if m == 1 {
            // SAFETY: Bounds `a.len() >= k`, `b.len() >= n*k`, `c.len() >= n` and `<= c_int::MAX` verified above;
            // `b` is row-major `n x k` with leading dim `k`, `incx == incy == 1`.
            unsafe {
                cblas_sgemv(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    n as c_int,
                    k as c_int,
                    1.0,
                    b.as_ptr(),
                    k as c_int,
                    a.as_ptr(),
                    1,
                    0.0,
                    c.as_mut_ptr(),
                    1,
                );
            }
            return;
        }
        // SAFETY: Bounds `a.len() >= m*k`, `b.len() >= n*k`, `c.len() >= (m - 1)*ldc + n` and `<= c_int::MAX` verified above.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as c_int,
                n as c_int,
                k as c_int,
                1.0,
                a.as_ptr(),
                k as c_int,
                b.as_ptr(),
                k as c_int,
                0.0,
                c.as_mut_ptr(),
                ldc as c_int,
            );
        }
    }
}

// ---------------- vector kernels (aarch64 NEON; `simd.rs` on x86_64 / wasm32; scalar tails) ----------------

#[cfg(feature = "burn")]
fn scalar1(c: Tensor<1>) -> f32 {
    let v = c.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 constant");
    assert_eq!(v.len(), 1, "scalar1: scalar constant expected");
    v[0]
}

#[cfg(feature = "burn")]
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

#[cfg(feature = "burn")]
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

/// Generates free functions (`linear`, `conv2d`, `conv2d_bias`, `batch_norm`, `relu`, `hard_sigmoid`,
/// `hard_swish`, `silu`, `softmax`, `swoosh`, `gelu`, `gelu_unscaled`, `layer_norm`, `layer_norm_raw`,
/// `attention_f32`, `init`, `take_linears`, `take_linears_tracked`, `take_conv2ds`, `evict_params`,
/// `sgemm`, `sgemm_nn`, `sgemm_nt`, `sgemm_t`, `sgemm_acc`, ...) and the `FastExt` trait in the calling
/// module, all bound to the given [`Ctx`] static.
#[cfg(feature = "burn")]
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
        pub fn layer_norm_raw<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            eps: &$crate::burn::module::Param<$crate::burn::tensor::Tensor<1>>,
            gamma: &$crate::burn::module::Param<$crate::burn::tensor::Tensor<1>>,
            beta: &$crate::burn::module::Param<$crate::burn::tensor::Tensor<1>>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.layer_norm_raw(x, eps, gamma, beta)
        }
        pub fn conv2d(
            c: &$crate::burn::nn::conv::Conv2d,
            x: $crate::burn::tensor::Tensor<4>,
        ) -> $crate::burn::tensor::Tensor<4> {
            $ctx.conv2d(c, x)
        }
        pub fn conv2d_bias(
            c: &$crate::burn::nn::conv::Conv2d,
            bias: &$crate::burn::module::Param<$crate::burn::tensor::Tensor<4>>,
            x: $crate::burn::tensor::Tensor<4>,
        ) -> $crate::burn::tensor::Tensor<4> {
            $ctx.conv2d_bias(c, bias, x)
        }
        pub fn batch_norm<const D: usize>(
            bn: &$crate::burn::nn::BatchNorm,
            x: $crate::burn::tensor::Tensor<D>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.batch_norm(bn, x)
        }
        pub fn relu<const D: usize>(x: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
            $ctx.relu(x)
        }
        pub fn hard_sigmoid<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            alpha: f64,
            beta: f64,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.hard_sigmoid(x, alpha, beta)
        }
        pub fn hard_swish<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            alpha: f64,
            beta: f64,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.hard_swish(x, alpha, beta)
        }
        pub fn silu<const D: usize>(x: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
            $ctx.silu(x)
        }
        pub fn gelu_unscaled<const D: usize>(
            x: $crate::burn::tensor::Tensor<D>,
            c: $crate::burn::tensor::Tensor<1>,
            one: $crate::burn::tensor::Tensor<1>,
        ) -> $crate::burn::tensor::Tensor<D> {
            $ctx.gelu_unscaled(x, c, one)
        }
        pub fn attention_f32(
            q: $crate::burn::tensor::Tensor<4>,
            k: $crate::burn::tensor::Tensor<4>,
            v: $crate::burn::tensor::Tensor<4>,
            scale: f32,
        ) -> $crate::burn::tensor::Tensor<4> {
            $ctx.attention_f32(q, k, v, scale)
        }
        pub fn contig<const D: usize>(t: $crate::burn::tensor::Tensor<D>) -> $crate::burn::tensor::Tensor<D> {
            $ctx.contig(t)
        }
        pub fn take_linears<M: $crate::burn::module::Module>(m: M) -> M {
            $ctx.take_linears(m)
        }
        pub fn take_linears_tracked<M: $crate::burn::module::Module>(m: M) -> (M, Vec<u64>) {
            $ctx.take_linears_tracked(m)
        }
        pub fn take_conv2ds<M: $crate::burn::module::Module>(m: M) -> (M, Vec<u64>) {
            $ctx.take_conv2ds(m)
        }
        pub fn evict_params(ids: &[u64]) {
            $ctx.evict_params(ids);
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
        pub fn reset_ocr_prof() {
            $ctx.reset_ocr_prof();
        }
        pub fn ocr_prof_summary() -> String {
            $ctx.ocr_prof_summary()
        }
        pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
            $ctx.sgemm(m, n, k, a, b, c)
        }
        pub fn sgemm_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], par: bool) {
            $ctx.sgemm_nn(m, n, k, a, b, c, par)
        }
        pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize, par: bool) {
            $ctx.sgemm_nt(m, n, k, a, b, c, ldc, par)
        }
        pub fn sgemm_t(m: usize, n: usize, k: usize, a: &[f32], bt: &[f32], c: &mut [f32]) {
            $ctx.sgemm_t(m, n, k, a, bt, c)
        }
        pub fn sgemm_acc(m: usize, n: usize, k: usize, alpha: f32, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
            $ctx.sgemm_acc(m, n, k, alpha, a, b, beta, c)
        }
        pub use $crate::fast::{
            exp_f, exp_shift_sum, exp_slice, fmadd, is_bypassed, log_slice, sigmoid_slice, tanh_slice, with_bypass,
        };
    };
}

/// Returns a default Burn execution [`Device`] for unit tests, or `None` when the crate is
/// compiled with `--no-default-features --features burn` and no Burn execution backend is enabled.
#[cfg(all(test, feature = "burn"))]
pub(crate) fn test_device() -> Option<Device> {
    #[cfg(feature = "flex")]
    {
        Some(Device::default())
    }
    #[cfg(not(feature = "flex"))]
    {
        std::panic::catch_unwind(Device::default).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "burn")]
    use burn::tensor::Distribution;

    #[cfg(feature = "burn")]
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

        let ocr = Defaults::ocr(false);
        assert!(!ocr.accelerate);
        assert_eq!(ocr.gemm, if cfg!(target_os = "android") { "neon" } else { "crate" });
        assert_eq!(ocr.attn, "f32");
        assert_eq!(ocr.w8, 0);
        assert!(!ocr.swoosh_softplus);
        assert!(!ocr.bmm_row_split);
        assert!(ocr.fine_chunks);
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

    #[cfg(all(feature = "burn", feature = "accelerate", target_vendor = "apple"))]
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
        let Some(dev) = test_device() else {
            return;
        };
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

    #[cfg(feature = "burn")]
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
        let Some(dev) = test_device() else {
            return;
        };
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

    #[cfg(feature = "burn")]
    #[test]
    fn bmm_row_split_is_bitwise_equal() {
        let Some(dev) = test_device() else {
            return;
        };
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

    #[test]
    fn sgemm_nt_and_nn_match_f64_reference() {
        let mut seed = 131u64;
        let shapes = [(7usize, 19usize, 13usize, 19usize), (7, 19, 13, 25), (1, 19, 13, 25), (65, 37, 49, 45)];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for &(m, n, k, ldc) in &shapes {
            let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let mut want = vec![0f64; m * n];
            let mut abs = vec![0f64; m * n];
            for r in 0..m {
                for j in 0..n {
                    for kk in 0..k {
                        let p = a[r * k + kk] as f64 * b[j * k + kk] as f64;
                        want[r * n + j] += p;
                        abs[r * n + j] += p.abs();
                    }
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
                for par in [false, true] {
                    // Tight output buffer of exact length (m - 1) * ldc + n with sentinel in padding.
                    let sentinel = -9876.5f32;
                    let mut c = vec![sentinel; (m - 1) * ldc + n];
                    pool.install(|| ctx.sgemm_nt(m, n, k, &a, &b, &mut c, ldc, par));
                    for r in 0..m {
                        for j in 0..n {
                            let got = c[r * ldc + j];
                            let bound = 2.0 * k as f64 * f32::EPSILON as f64 * abs[r * n + j] + 1e-30;
                            let e = (got as f64 - want[r * n + j]).abs();
                            assert!(
                                e <= bound,
                                "sgemm_nt {kind} par={par} {m}x{n}x{k} ldc={ldc} ({r},{j}): err {e:e} > bound {bound:e}"
                            );
                        }
                        if r + 1 < m {
                            for j in n..ldc {
                                assert_eq!(
                                    c[r * ldc + j].to_bits(),
                                    sentinel.to_bits(),
                                    "sgemm_nt {kind} clobbered stride padding at ({r},{j})"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Zero-dim edge cases: k == 0 zeroes active columns only; m == 0 / n == 0 are no-ops.
        let ctx = Ctx::new(Defaults::cpu(false));
        let sentinel = 42.25f32;
        let mut c = vec![sentinel; 3 * 10 + 6];
        ctx.sgemm_nt(4, 6, 0, &[], &[], &mut c, 10, false);
        for r in 0..4 {
            for j in 0..6 {
                assert_eq!(c[r * 10 + j].to_bits(), 0.0f32.to_bits());
            }
            if r < 3 {
                for j in 6..10 {
                    assert_eq!(c[r * 10 + j].to_bits(), sentinel.to_bits());
                }
            }
        }
        ctx.sgemm_nt(0, 6, 4, &[], &[], &mut [], 6, false);
        ctx.sgemm_nt(4, 0, 4, &[], &[], &mut [], 0, false);

        // sgemm_nn check with par=false and par=true
        let (m, n, k) = (9usize, 17usize, 11usize);
        let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
        let want = reference(&a, &b, m, k, n);
        for par in [false, true] {
            let mut c = vec![f32::NAN; m * n];
            ctx.sgemm_nn(m, n, k, &a, &b, &mut c, par);
            for i in 0..m * n {
                assert!((c[i] as f64 - want[i]).abs() < 1e-4, "sgemm_nn par={par} out {i}");
            }
        }
    }

    #[cfg(feature = "burn")]
    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    #[cfg(feature = "burn")]
    #[test]
    fn conv2d_all_paths_match_burn_flex() {
        use burn::module::{Param, ParamId};
        use burn::nn::PaddingConfig2d;
        use burn::nn::conv::Conv2dConfig;

        let Some(dev) = test_device() else {
            return;
        };
        let ctx = Ctx::new(Defaults::ocr(cfg!(all(feature = "accelerate", target_vendor = "apple"))));
        ctx.init();

        let check_conv = |label: &str,
                          x_dims: [usize; 4],
                          channels: [usize; 2],
                          kernel: [usize; 2],
                          stride: [usize; 2],
                          dilation: [usize; 2],
                          groups: usize,
                          padding: PaddingConfig2d,
                          with_bias: bool,
                          with_bias4: bool| {
            let conv = Conv2dConfig::new(channels, kernel)
                .with_stride(stride)
                .with_dilation(dilation)
                .with_groups(groups)
                .with_padding(padding)
                .with_bias(with_bias)
                .init(&dev);
            let x = Tensor::<4>::random(x_dims, Distribution::Normal(0.0, 0.7), &dev);
            if with_bias4 {
                let b4 = Param::initialized(
                    ParamId::new(),
                    Tensor::<4>::random([1, channels[1], 1, 1], Distribution::Normal(0.0, 0.5), &dev),
                );
                let expected = conv.forward(x.clone()).add(b4.val());
                let got = ctx.conv2d_bias(&conv, &b4, x.clone());
                assert_eq!(got.dims(), expected.dims(), "{label}: dims mismatch");
                let expected_v = f32s(expected);
                let err = max_abs_diff(&f32s(got), &expected_v);
                assert!(err < 1e-4, "{label}: max_abs_diff={err:e} >= 1e-4");
                // Bypass must match Burn bit-for-bit.
                let byp = with_bypass(true, || ctx.conv2d_bias(&conv, &b4, x));
                assert_eq!(f32s(byp), expected_v, "{label}: bypass mismatch");
                ctx.evict_params(&[b4.id.val()]);
            } else {
                let expected = conv.forward(x.clone());
                let got = ctx.conv2d(&conv, x.clone());
                assert_eq!(got.dims(), expected.dims(), "{label}: dims mismatch");
                let err = max_abs_diff(&f32s(got), &f32s(expected));
                assert!(err < 1e-4, "{label}: max_abs_diff={err:e} >= 1e-4");
            }
            ctx.evict_params(&[conv.weight.id.val()]);
        };

        // 1. 1x1 Pointwise: spatial == 1 (SE block) and spatial > 1 (B = 1 & B = 6), with/without bias & bias4.
        check_conv(
            "1x1_se_bias",
            [2, 16, 1, 1],
            [16, 8],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Valid,
            true,
            false,
        );
        check_conv(
            "1x1_se_bias4",
            [2, 16, 1, 1],
            [16, 8],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Valid,
            false,
            true,
        );
        check_conv(
            "1x1_b1_nobias",
            [1, 24, 13, 19],
            [24, 32],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Valid,
            false,
            false,
        );
        check_conv(
            "1x1_b6_bias4",
            [6, 16, 11, 17],
            [16, 20],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Valid,
            false,
            true,
        );
        check_conv(
            "1x1_b1_both_bias",
            [1, 12, 7, 9],
            [12, 16],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Valid,
            true,
            true,
        );

        // 2. Depthwise: 3x3 (stride [1,1], [2,2], [2,1]), 5x5, 1x5, 1x7.
        check_conv(
            "dw_3x3_s11",
            [2, 12, 13, 17],
            [12, 12],
            [3, 3],
            [1, 1],
            [1, 1],
            12,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        check_conv(
            "dw_3x3_s22",
            [2, 12, 15, 19],
            [12, 12],
            [3, 3],
            [2, 2],
            [1, 1],
            12,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            false,
            true,
        );
        check_conv(
            "dw_3x3_s21",
            [1, 16, 16, 23],
            [16, 16],
            [3, 3],
            [2, 1],
            [1, 1],
            16,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        check_conv(
            "dw_5x5_s11",
            [2, 8, 13, 15],
            [8, 8],
            [5, 5],
            [1, 1],
            [1, 1],
            8,
            PaddingConfig2d::Explicit(2, 2, 2, 2),
            true,
            false,
        );
        check_conv(
            "dw_1x5_s11",
            [2, 8, 9, 17],
            [8, 8],
            [1, 5],
            [1, 1],
            [1, 1],
            8,
            PaddingConfig2d::Explicit(0, 2, 0, 2),
            false,
            false,
        );
        check_conv(
            "dw_1x7_s11",
            [2, 8, 9, 21],
            [8, 8],
            [1, 7],
            [1, 1],
            [1, 1],
            8,
            PaddingConfig2d::Explicit(0, 3, 0, 3),
            true,
            false,
        );

        // 3. Small-channel RGB stem (C_in = 3, 3x3 stride [2,2] pad 1).
        check_conv(
            "stem_c3_s22",
            [2, 3, 27, 35],
            [3, 16],
            [3, 3],
            [2, 2],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        check_conv(
            "stem_c3_s11_b4",
            [1, 3, 19, 23],
            [3, 12],
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            false,
            true,
        );

        // 4. General k x k: 3x3 stride 1 & 2, grouped (groups = 2), multi-tile large spatial, and asymmetric 2x2 Same.
        check_conv(
            "gen_3x3_s11",
            [2, 12, 11, 13],
            [12, 16],
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        check_conv(
            "gen_3x3_s22",
            [2, 12, 15, 19],
            [12, 16],
            [3, 3],
            [2, 2],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            false,
            true,
        );
        check_conv(
            "gen_grouped2",
            [2, 12, 11, 13],
            [12, 16],
            [3, 3],
            [1, 1],
            [1, 1],
            2,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        // Large spatial forces multi-tile (tile_h < out_h) path cleanly.
        check_conv(
            "gen_multitile",
            [1, 32, 36, 40],
            [32, 16],
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
            false,
        );
        // Asymmetric 2x2 PaddingConfig2d::Same on both odd and even (H, W).
        check_conv(
            "gen_2x2_same_odd",
            [2, 8, 7, 9],
            [8, 12],
            [2, 2],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Same,
            true,
            false,
        );
        check_conv(
            "gen_2x2_same_even",
            [2, 8, 8, 10],
            [8, 12],
            [2, 2],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Same,
            false,
            true,
        );
        check_conv(
            "gen_2x2_same_s2",
            [1, 8, 9, 12],
            [8, 12],
            [2, 2],
            [2, 2],
            [1, 1],
            1,
            PaddingConfig2d::Same,
            true,
            false,
        );
        // Asymmetric Explicit(top=1, left=2, bottom=0, right=3) + dilated Explicit + dilated Same parity.
        check_conv(
            "gen_asym_explicit",
            [2, 6, 7, 9],
            [6, 10],
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 2, 0, 3),
            true,
            true,
        );
        check_conv(
            "gen_dil2_explicit",
            [1, 6, 9, 11],
            [6, 8],
            [3, 3],
            [1, 1],
            [2, 2],
            1,
            PaddingConfig2d::Explicit(2, 2, 2, 2),
            true,
            false,
        );
        check_conv(
            "gen_dil2_same_burn_parity",
            [1, 6, 9, 11],
            [6, 8],
            [3, 3],
            [1, 1],
            [2, 2],
            1,
            PaddingConfig2d::Same,
            true,
            false,
        );

        // Verify `conv2d::padding_2d_pairs` dilated `Same` computes effective kernel size `eff_k = d*(k-1)+1`,
        // stride == 0 guard, isize::MAX overflow guard, and matches Burn Flex `Explicit(2,2,2,2)` with `dilation=[2,2]`.
        assert_eq!(
            crate::conv2d::padding_2d_pairs(&PaddingConfig2d::Same, 8, 9, [3, 3], [1, 1], [2, 2]),
            ((2, 2), (2, 2))
        );
        assert_eq!(
            crate::conv2d::padding_2d_pairs(&PaddingConfig2d::Same, 8, 9, [3, 3], [0, 0], [1, 1]),
            ((0, 0), (0, 0))
        );
        assert_eq!(crate::conv2d::output_spatial(8, 9, [3, 3], [1, 1], [2, 2], (2, 2), (2, 2)), Some([8, 9]));
        assert_eq!(crate::conv2d::output_spatial(usize::MAX - 2, 4, [3, 3], [1, 1], [1, 1], (1, 1), (1, 1)), None);
        let c_dil_exp = Conv2dConfig::new([6, 8], [3, 3])
            .with_dilation([2, 2])
            .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
            .init(&dev);
        let x_dil = Tensor::<4>::random([1, 6, 8, 9], Distribution::Normal(0.0, 1.0), &dev);
        let exp_dil = f32s(c_dil_exp.forward(x_dil.clone()));
        let w_dil = crate::conv2d::Conv2dW::new(
            8,
            6,
            3,
            3,
            f32s(c_dil_exp.weight.val()),
            c_dil_exp.bias.as_ref().map(|b| f32s(b.val())),
        );
        let (pad_tb, pad_lr) = crate::conv2d::padding_2d_pairs(&PaddingConfig2d::Same, 8, 9, [3, 3], [1, 1], [2, 2]);
        let (got_dil, got_dims) = crate::conv2d::conv2d_host(
            &ctx,
            &f32s(x_dil),
            &w_dil,
            w_dil.bias.as_deref(),
            crate::conv2d::Conv2dParams {
                batch: 1,
                c_in: 6,
                in_h: 8,
                in_w: 9,
                stride: [1, 1],
                dilation: [2, 2],
                groups: 1,
                pad_tb,
                pad_lr,
            },
            ctx.threads(),
        );
        assert_eq!(got_dims, [1, 8, 8, 9]);
        assert!(max_abs_diff(&got_dil, &exp_dil) < 1e-4, "dilated Same conv2d_host drift");

        // 4b. Explicitly exercise CPU non-Accelerate parallel paths (`Defaults::ocr(false)`):
        //     - `conv2d_1x1` channel-split (`c_out >= 16`) & spatial-tiled (`c_out < 16`, >= 1M MACs)
        //     - `dw_plane_3x3_s2w` (odd & even widths, pad=0 & pad=1)
        //     - `conv2d_small_cin` with `stride=[2,2]` (`kw=3` & `kw=5`, row-strip split)
        //     - `conv2d_general` multi-strip parallel (`bg=1`, single-subtile & multi-subtile)
        //     - Shared skip-connection tensor (`refcount > 1`) zero-copy read borrow!
        let cpu_ctx = Ctx::new(Defaults::ocr(false));
        cpu_ctx.init();
        let check_cpu = |name: &str,
                         in_dims: [usize; 4],
                         ch: [usize; 2],
                         k: [usize; 2],
                         stride: [usize; 2],
                         groups: usize,
                         padding: PaddingConfig2d,
                         with_ext_bias: bool| {
            let conv = Conv2dConfig::new(ch, k)
                .with_stride(stride)
                .with_groups(groups)
                .with_padding(padding)
                .with_bias(true)
                .init(&dev);
            let x = Tensor::<4>::random(in_dims, Distribution::Normal(0.0, 0.7), &dev);
            // Keep an extra clone alive so FlexTensor refcount > 1 (tests zero-copy borrow).
            let x_keep_shared = x.clone();
            if with_ext_bias {
                let b4 = Param::initialized(
                    ParamId::new(),
                    Tensor::<4>::random([1, ch[1], 1, 1], Distribution::Normal(0.0, 0.4), &dev),
                );
                let expected = f32s(conv.forward(x.clone()).add(b4.val()));
                let got = f32s(cpu_ctx.conv2d_bias(&conv, &b4, x));
                let diff = max_abs_diff(&got, &expected);
                assert!(diff < 1e-4, "{name}: max_abs_diff={diff}");
                cpu_ctx.evict_params(&[conv.weight.id.val(), b4.id.val()]);
            } else {
                let expected = f32s(conv.forward(x.clone()));
                let got = f32s(cpu_ctx.conv2d(&conv, x));
                let diff = max_abs_diff(&got, &expected);
                assert!(diff < 1e-4, "{name}: max_abs_diff={diff}");
                cpu_ctx.evict_params(&[conv.weight.id.val()]);
            }
            drop(x_keep_shared);
        };

        // 1x1 channel-split (c_out=32 >= 16, MACs = 32 * 32 * 256 = 262K >= 128K).
        check_cpu("cpu_1x1_ch_split", [1, 32, 16, 16], [32, 32], [1, 1], [1, 1], 1, PaddingConfig2d::Valid, true);
        // 1x1 spatial-tiled (c_out=8 < 16, MACs = 8 * 32 * 4096 = 1.05M >= 1M).
        check_cpu("cpu_1x1_spatial_tile", [1, 32, 64, 64], [32, 8], [1, 1], [1, 1], 1, PaddingConfig2d::Valid, true);
        // dw_plane_3x3_s2w (odd & even widths, pad=1 & pad=0).
        check_cpu(
            "cpu_dw_3x3_s22_odd_p1",
            [1, 16, 19, 23],
            [16, 16],
            [3, 3],
            [2, 2],
            16,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
        );
        check_cpu(
            "cpu_dw_3x3_s22_even_p0",
            [1, 16, 16, 20],
            [16, 16],
            [3, 3],
            [2, 2],
            16,
            PaddingConfig2d::Valid,
            false,
        );
        // small_cin RGB stem s=[2,2] kw=3 (large enough to trigger row-strip splitting).
        check_cpu(
            "cpu_small_cin_s22_k3_strips",
            [1, 3, 64, 65],
            [3, 8],
            [3, 3],
            [2, 2],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
        );
        // small_cin s=[2,2] kw=5 (exercises fast_w2 general kw branch).
        check_cpu(
            "cpu_small_cin_s22_k5",
            [1, 3, 21, 25],
            [3, 6],
            [5, 5],
            [2, 2],
            1,
            PaddingConfig2d::Explicit(2, 2, 2, 2),
            false,
        );
        // conv2d_general multi-strip parallel (single subtile per strip).
        check_cpu(
            "cpu_gen_strips_single_subtile",
            [1, 16, 24, 24],
            [16, 24],
            [3, 3],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
        );
        // conv2d_general multi-strip parallel (multi-subtile per strip: col_len=144, out_w=64 -> tile_h=7 < strip_h).
        check_cpu(
            "cpu_gen_strips_multi_subtile",
            [1, 16, 48, 64],
            [16, 16],
            [3, 3],
            [1, 1],
            1,
            PaddingConfig2d::Explicit(1, 1, 1, 1),
            true,
        );

        // 5. take_conv2ds + RAII evict_params test (including dilated PaddingConfig2d::Same!).
        let conv = Conv2dConfig::new([8, 12], [3, 3]).with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).init(&dev);
        let x = Tensor::<4>::random([1, 8, 9, 11], Distribution::Normal(0.0, 1.0), &dev);
        let expected = f32s(conv.forward(x.clone()));
        let (taken, ids) = ctx.take_conv2ds(conv);
        assert_eq!(ids.len(), 1);
        assert_eq!(taken.weight.val().dims(), [1, 1, 1, 1]);
        assert!(ctx.conv_cache_bytes() > 0);
        let got = f32s(ctx.conv2d(&taken, x));
        assert!(max_abs_diff(&got, &expected) < 1e-4, "take_conv2ds drift");
        ctx.evict_params(&ids);
        assert_eq!(ctx.conv_cache_bytes(), 0);

        // Dilated PaddingConfig2d::Same (stride [1,1] and [2,2]) both BEFORE and AFTER take_conv2ds.
        for stride in [[1, 1], [2, 2]] {
            let conv_dil = Conv2dConfig::new([6, 8], [3, 3])
                .with_stride(stride)
                .with_dilation([2, 2])
                .with_padding(PaddingConfig2d::Same)
                .with_bias(true)
                .init(&dev);
            let b4 = Param::initialized(
                ParamId::new(),
                Tensor::<4>::random([1, 8, 1, 1], Distribution::Normal(0.0, 0.3), &dev),
            );
            let xd = Tensor::<4>::random([1, 6, 9, 11], Distribution::Normal(0.0, 0.7), &dev);
            let exp_c = f32s(conv_dil.forward(xd.clone()));
            let exp_cb = f32s(conv_dil.forward(xd.clone()).add(b4.val()));
            let got_before = f32s(ctx.conv2d(&conv_dil, xd.clone()));
            let got_b4_before = f32s(ctx.conv2d_bias(&conv_dil, &b4, xd.clone()));
            assert!(max_abs_diff(&got_before, &exp_c) < 1e-4, "dilated Same s={stride:?} before take");
            assert!(max_abs_diff(&got_b4_before, &exp_cb) < 1e-4, "dilated Same bias s={stride:?} before take");
            let (taken_dil, dil_ids) = ctx.take_conv2ds(conv_dil);
            assert_eq!(taken_dil.weight.val().dims(), [1, 1, 1, 1]);
            let got_after = f32s(ctx.conv2d(&taken_dil, xd.clone()));
            let got_b4_after = f32s(ctx.conv2d_bias(&taken_dil, &b4, xd));
            assert!(max_abs_diff(&got_after, &exp_c) < 1e-4, "dilated Same s={stride:?} after take_conv2ds");
            assert!(max_abs_diff(&got_b4_after, &exp_cb) < 1e-4, "dilated Same bias s={stride:?} after take_conv2ds");
            ctx.evict_params(&dil_ids);
            ctx.evict_params(&[b4.id.val()]);
        }
    }

    #[cfg(feature = "burn")]
    #[test]
    fn burn_host_path_executes_linear_conv2d_and_take() {
        use burn::nn::LinearConfig;
        use burn::nn::PaddingConfig2d;
        use burn::nn::conv::Conv2dConfig;

        let Some(dev) = test_device() else {
            return;
        };
        assert!(is_cpu_host_device(&dev), "test device must be recognized as CPU host device");
        let ctx = Ctx::new(Defaults::ocr(false));
        ctx.init();

        // Linear before & after take_linears_tracked must run through burn-fast (incrementing gemm_calls).
        let lin = LinearConfig::new(16, 12).init(&dev);
        let xl = Tensor::<2>::random([5, 16], Distribution::Normal(0.0, 1.0), &dev);
        let yl_ref = f32s(lin.forward(xl.clone()));
        let g0 = ctx.gemm_calls.load(Ordering::Relaxed);
        let yl_fast = f32s(ctx.linear(&lin, xl.clone()));
        assert!(ctx.gemm_calls.load(Ordering::Relaxed) > g0, "linear bypassed burn-fast");
        assert!(max_abs_diff(&yl_fast, &yl_ref) < 1e-4);

        let (taken_lin, lin_ids) = ctx.take_linears_tracked(lin);
        let g1 = ctx.gemm_calls.load(Ordering::Relaxed);
        let yl_taken = f32s(ctx.linear(&taken_lin, xl));
        assert!(ctx.gemm_calls.load(Ordering::Relaxed) > g1, "taken linear bypassed burn-fast");
        assert!(max_abs_diff(&yl_taken, &yl_ref) < 1e-4);
        ctx.evict_params(&lin_ids);

        // Conv2d before & after take_conv2ds must run through burn-fast (incrementing gemm_calls).
        let conv = Conv2dConfig::new([8, 12], [3, 3]).with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1)).init(&dev);
        let xc = Tensor::<4>::random([1, 8, 9, 11], Distribution::Normal(0.0, 1.0), &dev);
        let yc_ref = f32s(conv.forward(xc.clone()));
        let g2 = ctx.gemm_calls.load(Ordering::Relaxed);
        let yc_fast = f32s(ctx.conv2d(&conv, xc.clone()));
        assert!(ctx.gemm_calls.load(Ordering::Relaxed) > g2, "conv2d bypassed burn-fast");
        assert!(max_abs_diff(&yc_fast, &yc_ref) < 1e-4);

        let (taken_conv, conv_ids) = ctx.take_conv2ds(conv);
        let g3 = ctx.gemm_calls.load(Ordering::Relaxed);
        let yc_taken = f32s(ctx.conv2d(&taken_conv, xc));
        assert!(ctx.gemm_calls.load(Ordering::Relaxed) > g3, "taken conv2d bypassed burn-fast");
        assert!(max_abs_diff(&yc_taken, &yc_ref) < 1e-4);
        ctx.evict_params(&conv_ids);
    }

    #[cfg(feature = "burn")]
    #[test]
    fn ocr_fused_ops_and_bypass_match_burn_flex() {
        use burn::module::{Param, ParamId, RunningState};
        use burn::nn::{BatchNorm, BatchNormConfig, LinearConfig};

        let Some(dev) = test_device() else {
            return;
        };
        let ctx = Ctx::new(Defaults::ocr(cfg!(all(feature = "accelerate", target_vendor = "apple"))));
        ctx.init();

        // 1. BatchNorm 3D & 4D with non-trivial gamma, beta, running_mean, running_var.
        let mut bn: BatchNorm = BatchNormConfig::new(8).with_epsilon(1e-5).init(&dev);
        bn.gamma =
            Param::initialized(bn.gamma.id, Tensor::<1>::from_floats([1.2, -0.7, 0.5, 2.1, 0.9, 1.5, -1.1, 0.3], &dev));
        bn.beta =
            Param::initialized(bn.beta.id, Tensor::<1>::from_floats([-0.3, 0.4, 0.0, -1.2, 0.8, 0.1, -0.5, 0.2], &dev));
        bn.running_mean =
            RunningState::new(Tensor::<1>::from_floats([0.1, -0.2, 0.5, -0.4, 0.3, 0.0, -0.1, 0.6], &dev));
        bn.running_var = RunningState::new(Tensor::<1>::from_floats([0.5, 1.4, 0.2, 2.5, 0.8, 1.0, 0.3, 3.1], &dev));

        let x3 = Tensor::<3>::random([2, 8, 19], Distribution::Normal(0.0, 1.5), &dev);
        let y3_ref = f32s(bn.forward(x3.clone()));
        let y3_got = f32s(ctx.batch_norm(&bn, x3));
        assert!(max_abs_diff(&y3_got, &y3_ref) < 1e-5, "batch_norm 3D drift");

        let x4 = Tensor::<4>::random([2, 8, 7, 11], Distribution::Normal(0.0, 1.5), &dev);
        let y4_ref = f32s(bn.forward(x4.clone()));
        let y4_got = f32s(ctx.batch_norm(&bn, x4.clone()));
        assert!(max_abs_diff(&y4_got, &y4_ref) < 1e-5, "batch_norm 4D drift");
        ctx.evict_params(&[bn.gamma.id.val()]);

        // 2. relu, hard_sigmoid (1/6 & 0.2), hard_swish, silu.
        let xa = Tensor::<4>::random([2, 4, 7, 9], Distribution::Normal(0.0, 3.0), &dev);
        assert!(max_abs_diff(&f32s(ctx.relu(xa.clone())), &f32s(burn::tensor::activation::relu(xa.clone()))) == 0.0);
        for (alpha, beta) in [(1.0 / 6.0, 0.5), (0.2, 0.5)] {
            let hs_ref = f32s(xa.clone().mul_scalar(alpha).add_scalar(beta).clamp(0.0, 1.0));
            let hs_got = f32s(ctx.hard_sigmoid(xa.clone(), alpha, beta));
            assert!(max_abs_diff(&hs_got, &hs_ref) < 1e-6, "hard_sigmoid({alpha},{beta}) drift");

            let hsw_ref = f32s(xa.clone().mul(xa.clone().mul_scalar(alpha).add_scalar(beta).clamp(0.0, 1.0)));
            let hsw_got = f32s(ctx.hard_swish(xa.clone(), alpha, beta));
            assert!(max_abs_diff(&hsw_got, &hsw_ref) < 1e-5, "hard_swish({alpha},{beta}) drift");
        }
        let silu_ref = f32s(burn::tensor::activation::silu(xa.clone()));
        let silu_got = f32s(ctx.silu(xa.clone()));
        assert!(max_abs_diff(&silu_got, &silu_ref) < 1e-5, "silu drift");

        // 3. gelu 4D (both fast path and bypassed 4D Burn fallback) and gelu_unscaled 4D.
        let c_sqrt2 = Tensor::<1>::from_floats([std::f32::consts::SQRT_2], &dev);
        let one = Tensor::<1>::from_floats([1.0], &dev);
        let half = Tensor::<1>::from_floats([0.5], &dev);
        let g4_ref = f32s(with_bypass(true, || ctx.gelu(xa.clone(), c_sqrt2.clone(), one.clone(), half.clone())));
        let g4_got = f32s(ctx.gelu(xa.clone(), c_sqrt2.clone(), one.clone(), half));
        assert!(max_abs_diff(&g4_got, &g4_ref) < 1e-5, "gelu 4D drift");

        let gu_ref = f32s(with_bypass(true, || ctx.gelu_unscaled(xa.clone(), c_sqrt2.clone(), one.clone())));
        let gu_got = f32s(ctx.gelu_unscaled(xa, c_sqrt2, one));
        assert!(max_abs_diff(&gu_got, &gu_ref) < 1e-5, "gelu_unscaled 4D drift");

        // 4. layer_norm_raw (eps = 1e-5 & 1e-6).
        for eps_val in [1e-5f32, 1e-6f32] {
            let eps_p = Param::initialized(ParamId::new(), Tensor::<1>::from_floats([eps_val], &dev));
            let gamma_p =
                Param::initialized(ParamId::new(), Tensor::<1>::random([16], Distribution::Normal(1.0, 0.2), &dev));
            let beta_p =
                Param::initialized(ParamId::new(), Tensor::<1>::random([16], Distribution::Normal(0.0, 0.2), &dev));
            let xln = Tensor::<3>::random([2, 13, 16], Distribution::Normal(0.0, 2.0), &dev);
            let ln_ref = f32s(with_bypass(true, || ctx.layer_norm_raw(xln.clone(), &eps_p, &gamma_p, &beta_p)));
            let ln_got = f32s(ctx.layer_norm_raw(xln, &eps_p, &gamma_p, &beta_p));
            assert!(max_abs_diff(&ln_got, &ln_ref) < 1e-5, "layer_norm_raw({eps_val}) drift");
            ctx.evict_params(&[gamma_p.id.val()]);
        }

        // 5. attention_f32 ([2, 8, 25, 15] and asymmetric Tq != Tk, D != Dv).
        for ([b, h, tq, tk, d, dv], scale) in
            [([2, 8, 25, 25, 15, 15], 1.0 / (15.0f32).sqrt()), ([2, 4, 13, 19, 16, 24], 0.25)]
        {
            let q = Tensor::<4>::random([b, h, tq, d], Distribution::Normal(0.0, 0.8), &dev);
            let k = Tensor::<4>::random([b, h, tk, d], Distribution::Normal(0.0, 0.8), &dev);
            let v = Tensor::<4>::random([b, h, tk, dv], Distribution::Normal(0.0, 0.8), &dev);
            let att_ref = f32s(with_bypass(true, || ctx.attention_f32(q.clone(), k.clone(), v.clone(), scale)));
            let att_got = f32s(ctx.attention_f32(q, k, v, scale));
            assert!(max_abs_diff(&att_got, &att_ref) < 1e-4, "attention_f32 [{b},{h},{tq},{tk},{d},{dv}] drift");
        }

        // 6. with_bypass nesting + panic/unwind restoration.
        assert!(!is_bypassed());
        with_bypass(true, || {
            assert!(is_bypassed());
            with_bypass(false, || assert!(!is_bypassed()));
            assert!(is_bypassed());
        });
        assert!(!is_bypassed());
        let panicked = std::panic::catch_unwind(|| {
            with_bypass(true, || {
                assert!(is_bypassed());
                panic!("simulated panic inside bypass");
            });
        });
        assert!(panicked.is_err());
        assert!(!is_bypassed(), "with_bypass must restore flag on unwind");

        // 7. take_linears_tracked + evict_params.
        let lin = LinearConfig::new(16, 12).init(&dev);
        let xl = Tensor::<2>::random([5, 16], Distribution::Normal(0.0, 1.0), &dev);
        let yl_ref = f32s(lin.forward(xl.clone()));
        let (taken_lin, lin_ids) = ctx.take_linears_tracked(lin);
        assert_eq!(lin_ids.len(), 1);
        assert!(ctx.cache_bytes().0 > 0);
        let yl_got = f32s(ctx.linear(&taken_lin, xl));
        assert!(max_abs_diff(&yl_got, &yl_ref) < 1e-4);
        ctx.evict_params(&lin_ids);
        assert_eq!(ctx.cache_bytes().0, 0);

        // 8. Zero-dim empty tensor guards on softmax, layer_norm, layer_norm_raw, attention_f32.
        let empty3 = Tensor::<3>::zeros([0, 4, 8], &dev);
        assert_eq!(ctx.softmax(empty3.clone(), 2).dims(), [0, 4, 8]);
        let ln_mod = burn::nn::LayerNormConfig::new(8).init(&dev);
        assert_eq!(ctx.layer_norm(&ln_mod, 1e-5, empty3.clone()).dims(), [0, 4, 8]);
        let eps_p = Param::initialized(ParamId::new(), Tensor::<1>::from_floats([1e-5], &dev));
        let g_p = Param::initialized(ParamId::new(), Tensor::<1>::ones([8], &dev));
        let b_p = Param::initialized(ParamId::new(), Tensor::<1>::zeros([8], &dev));
        assert_eq!(ctx.layer_norm_raw(empty3, &eps_p, &g_p, &b_p).dims(), [0, 4, 8]);
        ctx.evict_params(&[eps_p.id.val()]);
        let q0 = Tensor::<4>::zeros([1, 2, 0, 8], &dev);
        let k0 = Tensor::<4>::zeros([1, 2, 4, 8], &dev);
        let v0 = Tensor::<4>::zeros([1, 2, 4, 8], &dev);
        assert_eq!(ctx.attention_f32(q0, k0, v0, 0.25).dims(), [1, 2, 0, 8]);

        // 9. Bypass parity for swoosh, bias_norm, bypass, glu, and scale_add_t.
        let xs = Tensor::<3>::random([2, 7, 16], Distribution::Normal(0.0, 2.0), &dev);
        let sw_a = Tensor::<1>::from_floats([1.0], &dev);
        let sw_b = Tensor::<1>::from_floats([0.08], &dev);
        let sw_one = Tensor::<1>::from_floats([1.0], &dev);
        let sw_d = Tensor::<1>::from_floats([0.313_261_7], &dev);
        let sw_ref = f32s(with_bypass(true, || {
            ctx.swoosh(xs.clone(), sw_a.clone(), sw_b.clone(), sw_one.clone(), sw_d.clone())
        }));
        let sw_got = f32s(ctx.swoosh(xs.clone(), sw_a, sw_b, sw_one, sw_d));
        assert!(max_abs_diff(&sw_got, &sw_ref) < 1e-5, "swoosh bypass drift");

        let bn_bias = Tensor::<1>::random([16], Distribution::Normal(0.0, 0.5), &dev);
        let e1 = Tensor::<1>::from_floats([2.0], &dev);
        let e2 = Tensor::<1>::from_floats([-0.5], &dev);
        let bn_scale = Tensor::<1>::from_floats([1.25], &dev);
        let bnorm_ref = f32s(with_bypass(true, || {
            ctx.bias_norm(xs.clone(), bn_bias.clone(), e1.clone(), e2.clone(), bn_scale.clone())
        }));
        let bnorm_got = f32s(ctx.bias_norm(xs.clone(), bn_bias, e1, e2, bn_scale));
        assert!(max_abs_diff(&bnorm_got, &bnorm_ref) < 1e-5, "bias_norm bypass drift");

        let base = Tensor::<3>::random([2, 7, 16], Distribution::Normal(0.0, 1.0), &dev);
        let c_vec = Tensor::<1>::random([16], Distribution::Normal(0.5, 0.2), &dev);
        let byp_ref = f32s(with_bypass(true, || ctx.bypass(base.clone(), xs.clone(), c_vec.clone())));
        let byp_got = f32s(ctx.bypass(base, xs.clone(), c_vec));
        assert!(max_abs_diff(&byp_got, &byp_ref) < 1e-5, "bypass op bypass drift");

        let glu_ref = f32s(with_bypass(true, || ctx.glu(xs.clone(), 8)));
        let glu_got = f32s(ctx.glu(xs, 8));
        assert!(max_abs_diff(&glu_got, &glu_ref) < 1e-5, "glu bypass drift");

        let res3 = Tensor::<3>::random([2, 12, 9], Distribution::Normal(0.0, 1.0), &dev);
        let y3t = Tensor::<3>::random([2, 9, 12], Distribution::Normal(0.0, 1.0), &dev);
        let sc3 = Tensor::<1>::random([12], Distribution::Normal(0.5, 0.2), &dev);
        let sat_ref = f32s(with_bypass(true, || ctx.scale_add_t(res3.clone(), y3t.clone(), sc3.clone())));
        let sat_got = f32s(ctx.scale_add_t(res3, y3t, sc3));
        assert!(max_abs_diff(&sat_got, &sat_ref) < 1e-5, "scale_add_t bypass drift");
    }
}
