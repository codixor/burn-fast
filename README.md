# `burn-fast`

**[MiniCPM5 Vulkan with automatic GPU selection](crates/minicpm-burn/README.md)** · [Rust example](crates/minicpm-burn/examples/vulkan_chat.rs) · [Measured results and verification](crates/minicpm-burn/benchmarks/rx580/README.md)

The standalone `burn-fast-minicpm` crate runs MiniCPM5-15B-A2.5B Q4_K_M using a
Burn 0.22.1 backend with GPU-readable RAM and a dynamic VRAM cache. Enable `vulkan` and
run `devices` to list hardware. Use `chat auto` for native 32/64-lane
kernels or portable Vulkan on compatible discrete and integrated GPUs.
The default build stays portable and single-GPU. With the native kernels
enabled, use [`dual-plan` or `dual-chat auto`](crates/minicpm-burn/README.md#opt-in-two-gpu-split)
to preview or run a 60/40 split across two compatible Vulkan cards.
Each GPU retains its own dynamic 10% reserve. Inference stays on GPU.
The archived four-turn RX 580 runs measured 25.42 tokens/s on one card
and 22.31 tokens/s across two pinned cards with different cache policies.
All four replies matched. No model files are bundled. The root library
keeps its existing default features.

**[Optional MiniCPM5 CUDA backend](crates/minicpm-burn/benchmarks/cuda/README.md)** · [Rust example](crates/minicpm-burn/examples/cuda_chat.rs)

With `--no-default-features --features cuda`, the standalone runner uses one
UUID-pinned NVIDIA GPU, batches prompt tokens and reads selected experts from
mapped RAM when needed. It checks a 10% VRAM reserve plus 128 MiB against live
CUDA and NVML readings. CUDA execution stays opt-in. The default Vulkan
dependency tree is unchanged, including CubeCL’s existing NVML monitoring on Linux.

The [RTX 5080 benchmark](crates/minicpm-burn/benchmarks/cuda/README.md#verified-result)
measured a median **87.17 tokens/s** and **2.04 s** to ready across three
processes with 450 MiB offloaded. With the earlier 3,307.5 MiB offload, the
same binary measured **37.29 tokens/s** and **3.02 s** to ready. Each run
matched all four reference replies. The checkpoint was hashed before launch,
so the OS file cache may have been warm.

[MiniCPM5 K-block Burnpack](docs/MINICPM-PACK.md) and [optional GPU expert residency policy](docs/GPU-RESIDENCY.md) for split RAM/VRAM backends.

High-performance CPU kernels, `Conv2d` vision/OCR fast paths, quantized GEMM/GEMV, and zero-copy packed weight formats for [Burn](https://burn.dev) 0.22.1 — plus standalone no-Burn CPU builds via `--no-default-features`.

## Features & Capabilities

- **Fast CPU Ops & Per-Model Contexts (`fast`)**:
  - Cached `Linear` and `Conv2d` execution (`take_linears`, `take_linears_tracked`, `take_conv2ds`, `evict_params`),
    batched matmul (`fmatmul`), scaled dot-product attention (`attention_f32`), polynomial `exp` / `log` / `tanh` /
    `sigmoid`, `softmax`, folded inference `BatchNorm` (`batch_norm`), and fused activations / normalizations
    (`relu`, `hard_sigmoid`, `hard_swish`, `silu`, `swoosh`, `bias_norm`, `bypass`, `glu`, 4D-safe exact-erf `gelu`
    & `gelu_unscaled`, `layer_norm`, `layer_norm_raw`, `scale_add_t`).
  - Independent [`fast::Ctx`] instances per model with `bind_fast!` macro codegen, `Defaults::cpu` /
    `Defaults::mobile` / `Defaults::ocr` presets, thread-local unwind-safe A/B bypass (`with_bypass` /
    `is_bypassed`), and opt-in `BURN_FAST_OCR_PROF=1` per-op timing (`reset_ocr_prof` / `ocr_prof_summary`).
- **4-Path Pure-Safe CPU `Conv2d` (`conv2d`, `burn` feature)**:
  - 100% safe Rust (`0` `unsafe` blocks) dispatching across channel/spatial-split 1x1 pointwise (`sgemm_nn` +
    `simd::dot`), branch-free interior depthwise (`3x3` stride 1/2, `5x5` stride 1, general), small-channel RGB
    stems (`c_in <= 4`), and parallel row-strip L2-tiled `im2col` + `sgemm_nn` with fused 4D bias (`conv2d_bias`).
- **Multi-Backend f32 GEMM (`fast`, `sgemm_neon`)**:
  - **Apple Accelerate** (`accelerate` feature on Apple targets): `cblas_sgemm` (`m > 1`) and `cblas_sgemv`
    (`m == 1`), plus caller-parallel `Ctx::sgemm_nn`, strided transposed `Ctx::sgemm_nt`, zero-transpose
    `Ctx::sgemm_t`, and scaled accumulation `Ctx::sgemm_acc`.
  - **Apple AMX** (`apple-amx` feature, Apple aarch64 opt-in): `gemm/experimental-apple-amx` and `burn?/apple-amx`.
  - **x86-64-v4 / AVX-512** (`x86-v4` feature): `gemm/x86-v4` and `burn?/x86-v4`.
  - **aarch64 NEON 8x12** (`sgemm_neon`): GotoBLAS-style 8x12 FMA micro-kernel with parallel Rayon B-panel packing
    (`pack_b`, `pack_b_t`) and strided `gemm_rows`.
- **Portable Runtime-Dispatched SIMD (`simd`)**:
  - `x86_64`: pure **AVX-512F** (16 lanes, zero `avx512dq` instructions, with `>= 8`-element tail handoff to
    AVX2+FMA), **AVX2+FMA** (8 lanes), and **SSE2** (4 lanes), selected once at runtime and overridable via
    `BURN_FAST_SIMD`.
  - `aarch64`: NEON 4-lane element-wise kernels in `fast`.
  - `wasm32`: `simd128` (4 lanes when built with `-C target-feature=+simd128`) and scalar fallback.
- **INT8 x INT8 -> INT32 GEMM with SmoothQuant (`qgemm`)**:
  - Runtime-dispatched **AVX-512 VNNI** (`vpdpbusd`, single-pass 8x12 and 1x12 tiles), **AVX2** (`pmaddwd`),
    **aarch64 `FEAT_DotProd` (`sdot`)**, and portable reference kernel (`BURN_FAST_QGEMM`), plus AVX-512F/AVX2
    activation/weight quantization, direct `Static::from_row_major_i8`, and lock-free Rayon reductions.
- **Block-Quantized & Dense Row-Major GEMV (`qgemv_blk`)**:
  - Zero-Burn block-wise `u8`/`u4` (`block = 32`) quantized GEMV (`QActBlk`, `quantize_act_blk`,
    `quantize_act_blk_into`, `gemv_q8_i8`, `gemv_q4_i8`, `gemv_q8_f32`, `gemv_q4_f32`) and dense row-major
    `gemv_f32_rowmajor` using runtime-dispatched AVX-512 VNNI/F, AVX2+FMA, aarch64 `dotprod`/NEON, and bit-exact
    portable scalar fallbacks.
- **Zero-Copy Packed INT4 & INT8 Weights (`pack`, `pack8`, `quant`, `burn` feature)**:
  - **ZQ4 (`pack`)**: packed 4-bit container with parallel Rayon block/grid packing and zero-copy `PackedQ4`.
  - **Burnpack INT8 (`pack8`)**: zero-copy `PackedQ8` slices with parallel `pack_q8_blocks` /
    `PackedQ8::from_f32_parallel` and bit-exact NEON / AVX-512F / AVX2 dequantization.
  - **MSE Block Clipping (`quant`)**: parallel Rayon `clip_blocks` and Burn module quantization (`Q8S`/`Q4S`).
- **Opt-In Profiling (`prof`)**: low-overhead atomic wall-clock counters with JSON export (and `performance.now()`
  on `wasm32` with the `web` feature).

More documentation:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): modules, kernel dispatch, environment variables, threading, and
  zero-copy host/weight buffers.
- [docs/FORMATS.md](docs/FORMATS.md): ZQ4 int4 container and packed int8 Burnpack byte layouts.

## Cargo Features

| Feature | Default | Description |
| --- | --- | --- |
| `burn` | via `flex` | Enables Burn 0.22.1 integration (`conv2d`, `pack`, `pack8`, `quant`, Burn methods on `fast::Ctx`, `bind_fast!`). Disabling default features (`--no-default-features`) builds standalone CPU GEMM/SIMD/INT8/`qgemv_blk` kernels with **zero Burn dependencies**. |
| `flex` | yes | Enables `burn`, `burn/flex`, and `burn/simd`, zero-copy Flex host buffers (`with_host_ro`, `dev_vec`), and parallel `fadd`/`fsub`/`fmul`. |
| `accelerate` | no | Links Apple's Accelerate framework (`cblas_sgemm` / `cblas_sgemv`) for official AMX (M1–M3) + SME (M4+) + iOS. **Preferred on Apple Silicon**; takes precedence over `apple-amx` in `Ctx::sgemm*` when both are enabled. |
| `apple-amx` | no | Enables `gemm/experimental-apple-amx` and `burn?/apple-amx`. Activates on **Apple M1–M3 only** (falls back to NEON on M4+ SME and iOS A-series). **Apple-target-only opt-in** — do NOT enable on Linux or Android aarch64. |
| `x86-v4` | no | Enables `gemm/x86-v4` and `burn?/x86-v4` for x86-64-v4 (AVX-512) builds. |
| `web` | no | Enables `wasm-bindgen` for `performance.now()` timing in `prof` on `wasm32`. |

## Installation

Add `burn-fast` to your `Cargo.toml` (requires Rust `1.100.0+`, Edition 2024, Burn `0.22.1`):

```toml
[dependencies]
burn-fast = { git = "https://github.com/codixor/burn-fast.git", branch = "main" }

# Standalone CPU kernels without Burn (sgemm*, simd, qgemm, qgemv_blk, prof):
# burn-fast = { git = "https://github.com/codixor/burn-fast.git", branch = "main", default-features = false }

# Optional platform accelerators:
# Apple Silicon (preferred: covers M1-M3 AMX, M4+ SME, and iOS):
# burn-fast = { git = "https://github.com/codixor/burn-fast.git", branch = "main", features = ["accelerate"] }
# x86-64-v4 (AVX-512):
# burn-fast = { git = "https://github.com/codixor/burn-fast.git", branch = "main", features = ["x86-v4"] }
```

## Quick Example

```rust
use burn_fast::fast::{Ctx, Defaults};

pub static CTX: Ctx = Ctx::new(Defaults::cpu(cfg!(all(
    feature = "accelerate",
    target_vendor = "apple"
))));

burn_fast::bind_fast!(CTX);
```

## Environment Variables

| Variable | Effect |
| --- | --- |
| `BURN_FAST_GEMM` | GEMM mode (`sdot`, `neon`, `crate`) |
| `BURN_FAST_ACCEL=0` | Disable Apple Accelerate even when compiled with `accelerate` |
| `BURN_FAST_ATTN` | Attention matmul precision (`int8`, `f32`) |
| `BURN_FAST_ATTN_MIN_K`, `BURN_FAST_ATTN_MIN_N` | Minimum `k` / `n` for INT8 attention (defaults `8`, `16`) |
| `BURN_FAST_SDOT_SMOOTH` | Dynamic SmoothQuant alpha in `(0, 1]` (default `0.5`; `0` disables) |
| `BURN_FAST_W8` | Static INT8 weight mode (`off`, `onnx`, `col`, `colsm`) |
| `BURN_FAST_GEMM_SPLIT=1` | Row-split large `sgemm` calls across Rayon |
| `BURN_FAST_QG_TASK=mp,np` | INT8 GEMM task tile in panels (default `4,8`) |
| `BURN_FAST_QGEMM` | INT8 micro-kernel override (`auto`, `avx512-vnni`, `vnni`, `avx2`, `sdot`, `ref`) |
| `BURN_FAST_SIMD` | x86_64 SIMD level override (`auto`, `avx512`, `avx2`, `sse`, `sse2`, `off`, `scalar`) |
| `BURN_FAST_MAP_CHUNKS` | Chunks per thread for fine-grained element-wise loops (default `8`) |
| `BURN_FAST_TAKE=0` | Leave `Linear` and `Conv2d` weights inside Burn modules in `take_linears*` / `take_conv2ds` |
| `BURN_FAST_HOST_COPY=1` | Always copy Flex tensors to host instead of reusing uniquely owned buffers |
| `BURN_FAST_SWOOSH=exact` | Force exact `exp + log` Swoosh instead of softplus approximation |
| `BURN_FAST_UNFUSE=ln,gelu,scale` | Comma-separated list of fused ops to run via Burn's unfused ops |
| `BURN_FAST_BINOP=serial` | Run `fadd` / `fsub` / `fmul` via Burn's default ops |
| `BURN_FAST_OCR_PROF=1` | Enable opt-in per-op vision/OCR timing counters (`Ctx::ocr_prof_summary`) |

## Build & Verification

Requires Rust `1.100.0+` (Edition 2024, `resolver = "3"`):

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --all-targets --no-default-features -- -D warnings
cargo clippy --locked --all-targets --no-default-features --features burn -- -D warnings
cargo test --locked
cargo test --locked --no-default-features
cargo check --locked --target wasm32-unknown-unknown
cargo check --locked --target wasm32-unknown-unknown --no-default-features
cargo deny --locked -L error check
```

## License

The main library is dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
The Polaris shaders, dispatch port and CUDA kernel port have [separate licensing](crates/minicpm-burn/NOTICE.md).
Uses RustingStrata by Vasyl Trefilov.
