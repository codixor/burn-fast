//! High-performance CPU kernels for [Burn](https://burn.dev) 0.22.1 (and standalone no-Burn CPU builds via
//! `--no-default-features`):
//!
//! - [`fast`]: fast CPU paths with per-model state in [`fast::Ctx`] and the `bind_fast!` macro: cached `Linear`
//!   and `Conv2d` execution, strided/transposed `sgemm*`, batched matmul, scaled dot-product attention, Apple
//!   Accelerate (`cblas_sgemm` / `cblas_sgemv`) and AMX, NEON / SIMD element-wise ops, `softmax`, folded
//!   `BatchNorm`, and fused activations / normalizations (ReLU, HardSigmoid, HardSwish, SiLU, SwooshL/R,
//!   BiasNorm, Bypass, GLU, exact-erf GELU, LayerNorm, layer-scale residual).
//! - `conv2d` (`burn` feature): pure-safe 4-path CPU `Conv2d` kernels (1x1 pointwise, branch-free depthwise
//!   3x3/5x5/general, small-channel RGB stem, and L2-tiled parallel `im2col` + `sgemm_nn`).
//! - [`simd`]: x86_64 AVX-512F / AVX2+FMA / SSE2 and wasm32 `simd128` element-wise kernels and panel GEMV/GEMM.
//! - [`sgemm_neon`]: aarch64 NEON 8x12 f32 GEMM with parallel B-panel packing.
//! - [`qgemm`]: INT8 x INT8 -> INT32 GEMM (`avx512-vnni`, `avx2`, aarch64 `sdot`, portable `ref`) with dynamic and
//!   static SmoothQuant and lock-free Rayon reductions.
//! - [`qgemv_blk`]: block-wise quantized (`u8`/`u4`, `block = 32`) and dense row-major `f32` GEMV kernels
//!   (AVX-512 VNNI/F, AVX2+FMA, aarch64 `dotprod`/NEON, and portable scalar fallback).
//! - `pack` (`burn` feature): ZQ4 packed INT4 container with parallel Rayon block/grid packing and zero-copy
//!   `PackedQ4`.
//! - `pack8` (`burn` feature): zero-copy packed INT8 Burnpack weights (`PackedQ8`) with parallel packing and SIMD
//!   decode.
//! - `quant` (`burn` feature): parallel MSE-optimal block clipping and Burn module quantization (`Q8S` / `Q4S`).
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
#[cfg(feature = "burn")]
pub use burn;

#[cfg(feature = "burn")]
pub mod conv2d;
pub mod fast;
#[cfg(feature = "minicpm-pack")]
pub use burn_fast_minicpm_pack as minicpm_pack;
/// Backend-neutral tiered expert cache policy. No inference is performed here.
#[cfg(feature = "residency")]
pub use burn_fast_residency as residency;
#[cfg(feature = "burn")]
pub mod pack;
#[cfg(feature = "burn")]
pub mod pack8;
pub mod prof;
pub mod qgemm;
pub mod qgemv_blk;
#[cfg(feature = "burn")]
pub mod quant;
pub mod sgemm_neon;
pub mod simd;
