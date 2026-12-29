//! High-performance CPU kernels for [Burn](https://burn.dev) 0.22.1:
//!
//! - [`fast`]: fast CPU paths with per-model state in [`fast::Ctx`] and the [`bind_fast!`] macro: cached `Linear`
//!   GEMM, batched matmul, Apple Accelerate (`cblas_sgemm` / `cblas_sgemv`) and AMX, NEON / SIMD element-wise ops,
//!   softmax, and fused activations / normalizations (SwooshL/R, BiasNorm, Bypass, GLU, GELU, LayerNorm, layer-scale
//!   residual).
//! - [`simd`]: x86_64 AVX-512F / AVX2+FMA / SSE2 and wasm32 `simd128` element-wise kernels and panel GEMV/GEMM.
//! - [`sgemm_neon`]: aarch64 NEON 8x12 f32 GEMM with parallel B-panel packing.
//! - [`qgemm`]: INT8 x INT8 -> INT32 GEMM (`avx512-vnni`, `avx2`, aarch64 `sdot`, portable `ref`) with dynamic and
//!   static SmoothQuant and lock-free Rayon reductions.
//! - [`pack`]: ZQ4 packed INT4 container with parallel Rayon block/grid packing and zero-copy [`pack::PackedQ4`].
//! - [`pack8`]: zero-copy packed INT8 Burnpack weights ([`pack8::PackedQ8`]) with parallel packing and SIMD decode.
//! - [`quant`]: parallel MSE-optimal block clipping and Burn module quantization (`Q8S` / `Q4S`).
//! - [`prof`]: opt-in per-op wall-clock profile counters.
#![allow(
    clippy::excessive_precision,
    clippy::too_many_arguments,
    clippy::result_large_err,
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::chunks_exact_to_as_chunks
)]

/// Re-exported so [`bind_fast!`] expands cleanly in downstream crates.
pub use burn;

pub mod fast;
pub mod pack;
pub mod pack8;
pub mod prof;
pub mod qgemm;
pub mod quant;
pub mod sgemm_neon;
pub mod simd;
