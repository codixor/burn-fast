# Architecture

## Module Layout

| File | Feature | Provides |
| --- | --- | --- |
| `src/lib.rs` | always | Module exports and (`burn` feature) `pub use burn;` so `bind_fast!` expands cleanly in downstream crates |
| `src/fast.rs` | always (+ `burn`) | Per-model context `Ctx`, `Defaults::{cpu, mobile, ocr}`, GEMM dispatch (`sgemm`, `sgemm_nn`, `sgemm_nt`, `sgemm_t`, `sgemm_acc`), Apple Accelerate & AMX, `with_bypass`/`is_bypassed`, `BURN_FAST_OCR_PROF`; with `burn`: cached `Linear`/`Conv2d`/`BatchNorm`/`LayerNorm`, `take_conv2ds`/`take_linears_tracked`/`evict_params`, `attention_f32`, fused ops, `bind_fast!` |
| `src/conv2d.rs` | `burn` | 100% safe Rust 4-path CPU `Conv2d` kernels (1x1 pointwise, branch-free depthwise 3x3/5x5/general, small-channel RGB stem, L2-tiled parallel `im2col` + `sgemm_nn`) with work-stealing-safe TLS scratch |
| `src/sgemm_neon.rs` | always | f32 sgemm with an 8x12 register tile (NEON on aarch64, portable fallback elsewhere), parallel Rayon B-panel packing (`pack_b`, `pack_b_t`), and strided `gemm_rows` |
| `src/qgemm.rs` | always (+ `burn`) | INT8 x INT8 -> INT32 GEMM (`avx512-vnni`, `avx2`, aarch64 `sdot`, portable `ref`), SIMD quantization/packing, `Static::from_row_major_i8`, dynamic & static SmoothQuant, lock-free Rayon reductions |
| `src/qgemv_blk.rs` | always | Block-wise quantized (`u8`/`u4`, `block = 32`) GEMV (`QActBlk`, `quantize_act_blk*`, `gemv_q8_i8`, `gemv_q4_i8`, `gemv_q8_f32`, `gemv_q4_f32`) and dense row-major `gemv_f32_rowmajor` (AVX-512 VNNI/F, AVX2+FMA, aarch64 `dotprod`/NEON, scalar) |
| `src/simd.rs` | always | Generic `Lanes` SIMD drivers for x86_64 (pure AVX-512F / AVX2+FMA / SSE2) and wasm32 (`simd128`), plus `dot` and panel GEMV/GEMM |
| `src/pack.rs` | `burn` | ZQ4 INT4 container: parallel Rayon block/grid packers (`pack_q4_blocks`, `pack_q4_grid`), loader, zero-copy `PackedQ4` |
| `src/pack8.rs` | `burn` | Zero-copy INT8 Burnpack weights (`PackedQ8`), parallel `pack_q8_blocks` / `from_f32_parallel`, bit-exact NEON / AVX-512F / AVX2 decode |
| `src/quant.rs` | `burn` | Parallel Rayon MSE block clipping (`clip_blocks`), Burn module quantization (`Q8S` / `Q4S`), dequantize, int cast |
| `src/prof.rs` | always | Opt-in per-op wall-clock counters and JSON report (`performance.now()` on wasm32 with `web`) |

## Contexts, Caching & Bypass

Each model binds its own independent `Ctx`:

```rust
use burn_fast::fast::{Ctx, Defaults};

pub static CTX: Ctx = Ctx::new(Defaults::cpu(cfg!(all(
    feature = "accelerate",
    target_vendor = "apple"
))));
burn_fast::bind_fast!(CTX);
```

`bind_fast!` (under the `burn` feature) generates:

- `FastExt<const D: usize>` on `Tensor<D>`: `fmatmul`, `fexp`, `flog`, `ftanh`, `fpow`, `fadd`, `fsub`, `fmul`.
- Free functions forwarding to the context: `linear`, `conv2d`, `conv2d_bias`, `batch_norm`, `relu`,
  `hard_sigmoid`, `hard_swish`, `silu`, `sigmoid`, `softmax`, `swoosh`, `bias_norm`, `bypass`, `glu`, `gelu`,
  `gelu_unscaled`, `scale_add_t`, `layer_norm`, `layer_norm_raw`, `attention_f32`, `contig`, `take_linears`,
  `take_linears_tracked`, `take_conv2ds`, `evict_params`, `init`, `gemm_kind`, `accel`, `reset_ocr_prof`,
  `ocr_prof_summary`, `sgemm`, `sgemm_nn`, `sgemm_nt`, `sgemm_t`, `sgemm_acc`.
- Re-exported helpers and slice kernels: `exp_f`, `exp_shift_sum`, `exp_slice`, `fmadd`, `is_bypassed`,
  `log_slice`, `sigmoid_slice`, `tanh_slice`, `with_bypass`.

Two contexts in one process keep independent GEMM settings, thread caps, profile counters, and weight/parameter
caches (`Linear`, `Conv2d`, 4D bias, folded `BatchNorm`, raw `LayerNorm`). `take_linears_tracked` and
`take_conv2ds` return cached `ParamId` lists so callers can drop models cleanly via `Ctx::evict_params(&ids)`
(or clear all caches in one context via `Ctx::clear_cache()`).

`with_bypass(true, || ...)` sets a thread-local RAII guard (unwind-safe) that routes Burn-integrated fast ops
directly to Burn's native backend ops for A/B accuracy and latency verification. Non-CPU and autodiff devices
automatically bypass as well.

## `Defaults` Presets

| Field | `Defaults::cpu(accelerate)` | `Defaults::mobile(accelerate)` | `Defaults::ocr(accelerate)` |
| --- | --- | --- | --- |
| `gemm` | `PLATFORM_GEMM` | `PLATFORM_GEMM` | `"neon"` on Android, `"crate"` elsewhere |
| `attn` | `"f32"` | `PLATFORM_ATTN` | `"f32"` |
| `w8` | `0` (`"off"`) | `PLATFORM_W8` | `0` (`"off"`) |
| `swoosh_softplus` | `false` | `true` | `false` |
| `bmm_row_split` | `false` | `true` | `false` |
| `profile` | `false` | `false` | `false` |
| `fine_chunks` | `false` | `true` | `true` |

`Defaults::default()` calls `Defaults::cpu(cfg!(all(feature = "accelerate", target_vendor = "apple")))`.
On Android, `PLATFORM_GEMM = "sdot"`, `PLATFORM_ATTN = "int8"`, and `PLATFORM_W8 = 2` (`"col"`); on all other
targets they default to `"crate"`, `"f32"`, and `0`.

## Kernel Dispatch

### f32 GEMM

`Ctx::sgemm`, `Ctx::sgemm_nn`, `Ctx::sgemm_nt`, `Ctx::sgemm_t`, and `Ctx::sgemm_acc` select one backend per call:

1. **Apple Accelerate** (`accel() == true`): dispatches `m == 1` to `cblas_sgemv` and `m > 1` to `cblas_sgemm`,
   supporting strided transposed `B` (`sgemm_nt`), zero-transpose `sgemm_t`, and scaled accumulation `sgemm_acc`
   with zero extra allocation.
2. **NEON 8x12** (`aarch64` with `neon` or `sdot` mode): packs `B` (or `B^T` directly via `pack_b_t`) in parallel
   into 12-column panels and runs the 24-accumulator 8x12 NEON micro-kernel (`gemm` or strided `gemm_rows`).
3. **`gemm` crate**: uses `gemm::gemm` with `Parallelism::Rayon(threads)`, strided `dst_rs = ldc` and
   `rhs_cs = k, rhs_rs = 1` for `sgemm_nt`/`sgemm_t`, and native `dst_scale`/`ab_scale` for `sgemm_acc`. When
   built with `apple-amx` (on Apple M1/M2/M3) or `x86-v4` (on AVX-512F CPUs), `gemm_kind()` reports
   `"gemm-crate(amx)"` or `"gemm-crate(avx512)"`.

### 4-Path Safe CPU `Conv2d` (`conv2d`)

`Ctx::conv2d` and `Ctx::conv2d_bias` borrow contiguous Flex inputs zero-copy via `with_host_ro` (even for shared
skip-connection tensors with `refcount > 1`), wrap output buffers directly via `dev_vec`, and dispatch into
`conv2d::conv2d_host` (100% safe Rust):

1. **1x1 pointwise** (`kh == kw == 1`, `stride == [1, 1]`, `pad == 0`, `groups == 1`): `simd::dot` for `1x1`
   spatial (SE blocks), channel-split or spatial-tiled `sgemm_nn` for larger planes.
2. **Depthwise** (`groups == c_in == c_out`): analytic branch-free interior bounds with specialized unrolled
   `3x3` (stride 1 and stride 2), `5x5` (stride 1), and general fallbacks.
3. **Small-channel** (`groups == 1`, `c_in <= 4`): direct NCHW `oh`-outer accumulation without `im2col` scratch
   (ideal for RGB stems), with optional row-strip splitting.
4. **General `k x k`** (`groups >= 1`): parallel row-strip L2-tiled NCHW `im2col` (using work-stealing-safe RAII
   TLS scratch) + `sgemm_nn` directly into NCHW output layout.

Setting `BURN_FAST_OCR_PROF=1` enables low-overhead per-op counters across all 4 `Conv2d` paths, `gelu`, `relu`,
`hard_sigmoid`/`hard_swish`, `batch_norm`/`layer_norm_raw`/`silu`/`sigmoid`/`softmax`, and `linear`/`attention_f32`
(queried via `Ctx::ocr_prof_summary` / `Ctx::reset_ocr_prof`, no-op on `wasm32`).

### INT8 GEMM (`qgemm`)

`qgemm::available()` detects hardware INT8 support at runtime (`aarch64` `FEAT_DotProd` or `x86_64` `avx2`).
`qgemm::kernel_kind()` reports the active micro-kernel (`"avx512-vnni"`, `"avx2"`, `"sdot"`, or `"ref"`),
honoring `BURN_FAST_QGEMM`:

- **AVX-512 VNNI** (`avx512f,avx512bw,avx512vl,avx512vnni`): single-pass 8x12 and 1x12 ZMM micro-kernels using
  `u = a ^ 0x80`, masked 48-byte `b` loads (`0x0FFF`), `_mm512_dpbusd_epi32`, and exact `acc - (sum_b << 7)`
  correction. Dispatched strictly when `k4 < 16_384` so the intermediate unsigned-x-signed sum can never overflow
  `i32` even on adversarial `a = 127, b = -128`.
- **AVX2** (`avx2`): exact signed 8x12 and 1x12 kernels via `cvtepi8_epi16` + `madd_epi16` for `k4 < 32_768` (also
  serves as the `16_384 <= k4 < 32_768` fallback on VNNI CPUs).
- **aarch64 `sdot`** (`dotprod`): 24-accumulator 8x12 and 1x12 kernels for `k4 < 32_768`.
- **Reference** (`ref`): portable exact `i32` fallback for `k4 >= 32_768`, unsupported CPUs, or A/B testing.

`Static::from_row_major_i8` packs pre-quantized row-major `i8` weights directly without dequantize/re-quantize
overhead and has zero Burn dependency. Activation/weight quantization and scale reductions (`Prep::new`,
`smooth_factors`, `scaled_rows_and_scales`, `col_scales`, `Static::from_transposed_q8`) use lock-free Rayon
`fold`/`reduce` or disjoint panel chunks with zero `Mutex` contention and bit-exact 1-thread vs N-thread
equivalence.

### Block-Quantized & Dense GEMV (`qgemv_blk`)

Standalone zero-Burn GEMV kernels for single-token / vector decode:

- `quantize_act_blk` / `quantize_act_blk_into` quantize an `f32` activation vector symmetrically into per-block
  `i8` (`QActBlk`) with per-block scales and exact `i32` sums.
- `gemv_q8_i8` and `gemv_q4_i8` run 4-row-simultaneous block-32 dot products on AVX-512 VNNI, AVX2, or aarch64
  `dotprod` (with scalar fallback for other block sizes / CPUs), preserving exact per-block accumulation order so
  SIMD outputs are bit-for-bit identical (`to_bits() == to_bits()`) to scalar.
- `gemv_q8_f32`, `gemv_q4_f32`, and `gemv_f32_rowmajor` accelerate f32-activation GEMV on AVX-512F, AVX2+FMA,
  aarch64 NEON, and portable `simd::dot`.

### Element-Wise SIMD (`simd`)

Generic kernels over `Lanes` share identical Cephes-style polynomials, `NaN`-preserving `min`/`max`, and
`all_normal_pos()` guards across:

- `x86_64`: pure **AVX-512F** (`Avx512`, 16 lanes, zero `avx512dq` instructions, handing off `>= 8`-element tails
  to AVX2+FMA so `< 8` elements remain for scalar), **AVX2+FMA** (`Avx`, 8 lanes), and **SSE2** (`Sse`, 4 lanes).
- `wasm32`: `simd128` (`W`, 4 lanes when compiled with `-C target-feature=+simd128`).
- `aarch64`: NEON 4-lane kernels in `src/fast.rs`.

## Parallel Packing & Zero-Copy Loading

- `quant::clip_blocks`, `pack::pack_q4_blocks`, `pack::pack_q4_grid`, `pack8::pack_q8_blocks`,
  `pack8::PackedQ8::from_f32_parallel`, `qgemm::Static::from_transposed_q8`, and `sgemm_neon::pack_b` / `pack_b_t`
  all parallelize over disjoint Rayon chunks/panels and reduce floating-point statistics in deterministic block
  index order, guaranteeing 100% bit-exact equivalence between 1-thread and N-thread execution.
- `pack8` block decoding accelerates `i8 * scale -> f32` via NEON 16-wide (`aarch64`), runtime-dispatched AVX-512F
  16-wide, and AVX2 8-wide (`x86_64`), remaining bit-exact with scalar and Burn Flex `dequantize`.
- `pack::apply_packed` and `pack8::apply_packed` keep rank-2 `*.weight` tensors as zero-copy `bytes::Bytes` slices
  of memory-mapped files until evaluated. See [FORMATS.md](FORMATS.md) for byte layouts.
