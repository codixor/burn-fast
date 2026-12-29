# `burn-fast`

High-performance CPU kernels, quantized GEMM, and zero-copy packed weight formats for [Burn](https://burn.dev) 0.22.1.

## Features & Capabilities

- **Fast CPU Ops & Per-Model Contexts (`fast`)**:
  - Cached `Linear` GEMM, batched matmul (`fmatmul`), polynomial `exp` / `log` / `tanh` / `sigmoid`, `softmax`,
    and fused activations / normalizations (`swoosh`, `bias_norm`, `bypass`, `glu`, exact-erf `gelu`, `layer_norm`,
    `scale_add_t`).
  - Independent [`fast::Ctx`] instances per model with [`bind_fast!`] macro codegen and `Defaults::cpu` /
    `Defaults::mobile` presets.
- **Multi-Backend f32 GEMM (`fast`, `sgemm_neon`)**:
  - **Apple Accelerate** (`accelerate` feature on Apple targets): `cblas_sgemm` (`m > 1`) and `cblas_sgemv`
    (`m == 1`), plus zero-transpose `Ctx::sgemm_t` and scaled accumulation `Ctx::sgemm_acc`.
  - **Apple AMX** (`apple-amx` feature, Apple aarch64 opt-in): `gemm/experimental-apple-amx` and `burn/apple-amx`.
  - **x86-64-v4 / AVX-512** (`x86-v4` feature): `gemm/x86-v4` and `burn/x86-v4`.
  - **aarch64 NEON 8x12** (`sgemm_neon`): GotoBLAS-style 8x12 FMA micro-kernel with parallel Rayon B-panel packing.
- **Portable Runtime-Dispatched SIMD (`simd`)**:
  - `x86_64`: pure **AVX-512F** (16 lanes, zero `avx512dq` instructions, with `>= 8`-element tail handoff to
    AVX2+FMA), **AVX2+FMA** (8 lanes), and **SSE2** (4 lanes), selected once at runtime and overridable via
    `BURN_FAST_SIMD`.
  - `aarch64`: NEON 4-lane element-wise kernels in `fast`.
  - `wasm32`: `simd128` (4 lanes when built with `-C target-feature=+simd128`) and scalar fallback.
- **INT8 x INT8 -> INT32 GEMM with SmoothQuant (`qgemm`)**:
  - Runtime-dispatched **AVX-512 VNNI** (`vpdpbusd`, single-pass 8x12 and 1x12 tiles), **AVX2** (`pmaddwd`),
    **aarch64 `FEAT_DotProd` (`sdot`)**, and portable reference kernel (`BURN_FAST_QGEMM`), plus AVX-512F/AVX2
    activation/weight quantization and lock-free Rayon reductions.
- **Zero-Copy Packed INT4 & INT8 Weights (`pack`, `pack8`, `quant`)**:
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
| `flex` | yes | Enables `burn/flex` and `burn/simd`, zero-copy Flex host buffers, and parallel `fadd`/`fsub`/`fmul`. |
| `accelerate` | no | Links Apple's Accelerate framework (`cblas_sgemm` / `cblas_sgemv`) for official AMX (M1–M3) + SME (M4+) + iOS. **Preferred on Apple Silicon**; takes precedence over `apple-amx` in `Ctx::sgemm*` when both are enabled. |
| `apple-amx` | no | Enables `gemm/experimental-apple-amx` and `burn/apple-amx`. Activates on **Apple M1–M3 only** (falls back to NEON on M4+ SME and iOS A-series). **Apple-target-only opt-in** — do NOT enable on Linux or Android aarch64. |
| `x86-v4` | no | Enables `gemm/x86-v4` and `burn/x86-v4` for x86-64-v4 (AVX-512) builds. |
| `web` | no | Enables `wasm-bindgen` for `performance.now()` timing in `prof` on `wasm32`. |

## Installation

Add `burn-fast` to your `Cargo.toml` (requires Rust `1.100.0+`, Edition 2024, Burn `0.22.1`):

```toml
[dependencies]
burn-fast = { git = "https://github.com/codixor/burn-fast.git", branch = "main" }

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
| `BURN_FAST_TAKE=0` | Leave Linear weights inside the Burn module in `take_linears` |
| `BURN_FAST_HOST_COPY=1` | Always copy Flex tensors to host instead of reusing uniquely owned buffers |
| `BURN_FAST_SWOOSH=exact` | Force exact `exp + log` Swoosh instead of softplus approximation |
| `BURN_FAST_UNFUSE=ln,gelu,scale` | Comma-separated list of fused ops to run via Burn's unfused ops |
| `BURN_FAST_BINOP=serial` | Run `fadd` / `fsub` / `fmul` via Burn's default ops |

## Build & Verification

Requires Rust `1.100.0+` (Edition 2024, `resolver = "3"`):

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo check --locked --target wasm32-unknown-unknown
cargo deny --locked -L error check
```

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
