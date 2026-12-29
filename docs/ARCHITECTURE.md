# Architecture

## Module Layout

| File | Provides |
| --- | --- |
| `src/lib.rs` | Module exports and `pub use burn;` so `bind_fast!` expands cleanly in downstream crates |
| `src/fast.rs` | Per-model context `Ctx`, `Defaults::{cpu, mobile}`, GEMM dispatch (`sgemm`, `sgemm_t`, `sgemm_acc`), Apple Accelerate & AMX support, cached `Linear`, batched matmul, fused ops, `bind_fast!` |
| `src/sgemm_neon.rs` | f32 sgemm with an 8x12 register tile (NEON on aarch64, portable fallback elsewhere) and parallel Rayon B-panel packing |
| `src/qgemm.rs` | INT8 x INT8 -> INT32 GEMM (`avx512-vnni`, `avx2`, aarch64 `sdot`, portable `ref`), SIMD quantization/packing, dynamic & static SmoothQuant, lock-free Rayon reductions |
| `src/simd.rs` | Generic `Lanes` SIMD drivers for x86_64 (pure AVX-512F / AVX2+FMA / SSE2) and wasm32 (`simd128`), plus panel GEMV/GEMM |
| `src/pack.rs` | ZQ4 INT4 container: parallel Rayon block/grid packers (`pack_q4_blocks`, `pack_q4_grid`), loader, zero-copy `PackedQ4` |
| `src/pack8.rs` | Zero-copy INT8 Burnpack weights (`PackedQ8`), parallel `pack_q8_blocks` / `from_f32_parallel`, bit-exact NEON / AVX-512F / AVX2 decode |
| `src/quant.rs` | Parallel Rayon MSE block clipping (`clip_blocks`), Burn module quantization (`Q8S` / `Q4S`), dequantize, int cast |
| `src/prof.rs` | Opt-in per-op wall-clock counters and JSON report (`performance.now()` on wasm32 with `web`) |

## Contexts & Binding

Each model binds its own independent [`Ctx`]:

```rust
use burn_fast::fast::{Ctx, Defaults};

pub static CTX: Ctx = Ctx::new(Defaults::cpu(cfg!(all(
    feature = "accelerate",
    target_vendor = "apple"
))));
burn_fast::bind_fast!(CTX);
```

`bind_fast!` generates:

- `FastExt<const D: usize>` on `Tensor<D>`: `fmatmul`, `fexp`, `flog`, `ftanh`, `fpow`, `fadd`, `fsub`, `fmul`.
- Free functions forwarding to the context: `linear`, `sigmoid`, `softmax`, `swoosh`, `bias_norm`, `bypass`, `glu`,
  `gelu`, `scale_add_t`, `layer_norm`, `contig`, `take_linears`, `init`, `gemm_kind`, `accel`, `sgemm`, `sgemm_t`,
  `sgemm_acc`.
- Re-exported slice kernels: `exp_f`, `exp_shift_sum`, `exp_slice`, `fmadd`, `log_slice`, `sigmoid_slice`,
  `tanh_slice`.

Two contexts in one process keep independent GEMM settings, thread caps, profile counters, and Linear weight caches.

## `Defaults` Presets

| Field | `Defaults::cpu(accelerate)` | `Defaults::mobile(accelerate)` |
| --- | --- | --- |
| `gemm` | `PLATFORM_GEMM` | `PLATFORM_GEMM` |
| `attn` | `"f32"` | `PLATFORM_ATTN` |
| `w8` | `0` (`"off"`) | `PLATFORM_W8` |
| `swoosh_softplus` | `false` | `true` |
| `bmm_row_split` | `false` | `true` |
| `profile` | `false` | `false` |
| `fine_chunks` | `false` | `true` |

`Defaults::default()` calls `Defaults::cpu(cfg!(all(feature = "accelerate", target_vendor = "apple")))`.
On Android, `PLATFORM_GEMM = "sdot"`, `PLATFORM_ATTN = "int8"`, and `PLATFORM_W8 = 2` (`"col"`); on all other
targets they default to `"crate"`, `"f32"`, and `0`.

## Kernel Dispatch

### f32 GEMM

`Ctx::sgemm`, `Ctx::sgemm_t`, and `Ctx::sgemm_acc` select one backend per call:

1. **Apple Accelerate** (`accel() == true`): dispatches `m == 1` to `cblas_sgemv` and `m > 1` to `cblas_sgemm`,
   supporting transposed `B` (`sgemm_t`) and scaled accumulation (`sgemm_acc`) with zero extra allocation.
2. **NEON 8x12** (`aarch64` with `neon` or `sdot` mode): packs `B` (or `B^T` directly via `pack_b_t`) in parallel
   into 12-column panels and runs the 24-accumulator 8x12 NEON micro-kernel.
3. **`gemm` crate**: uses `gemm::gemm` with `Parallelism::Rayon(threads)`, strided `rhs_cs = k, rhs_rs = 1` for
   `sgemm_t`, and native `dst_scale`/`ab_scale` for `sgemm_acc`. When built with `apple-amx` (on Apple M1/M2/M3)
   or `x86-v4` (on AVX-512F CPUs), `gemm_kind()` reports `"gemm-crate(amx)"` or `"gemm-crate(avx512)"`.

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

Activation/weight quantization and scale reductions (`Prep::new`, `smooth_factors`, `scaled_rows_and_scales`,
`col_scales`, `Static::from_transposed_q8`) use lock-free Rayon `fold`/`reduce` or disjoint panel chunks with zero
`Mutex` contention and bit-exact 1-thread vs N-thread equivalence.

### Element-Wise SIMD (`simd`)

Generic kernels over `Lanes` share identical Cephes-style polynomials, `NaN`-preserving `min`/`max`, and
`all_normal_pos()` guards across:

- `x86_64`: pure **AVX-512F** (`Avx512`, 16 lanes, zero `avx512dq` instructions, handing off `>= 8`-element tails
  to AVX2+FMA so `< 8` elements remain for scalar), **AVX2+FMA** (`Avx`, 8 lanes), and **SSE2** (`Sse`, 4 lanes).
- `wasm32`: `simd128` (`W`, 4 lanes when compiled with `-C target-feature=+simd128`).
- `aarch64`: NEON 4-lane kernels in `src/fast.rs`.

## Parallel Packing & Zero-Copy Loading

- `quant::clip_blocks`, `pack::pack_q4_blocks`, `pack::pack_q4_grid`, `pack8::pack_q8_blocks`,
  `pack8::PackedQ8::from_f32_parallel`, `qgemm::Static::from_transposed_q8`, and `sgemm_neon::pack_b` all
  parallelize over disjoint Rayon chunks/panels and reduce floating-point statistics in deterministic block index
  order, guaranteeing 100% bit-exact equivalence between 1-thread and N-thread execution.
- `pack8` block decoding accelerates `i8 * scale -> f32` via NEON 16-wide (`aarch64`), runtime-dispatched AVX-512F
  16-wide, and AVX2 8-wide (`x86_64`), remaining bit-exact with scalar and Burn Flex `dequantize`.
- `pack::apply_packed` and `pack8::apply_packed` keep rank-2 `*.weight` tensors as zero-copy `bytes::Bytes` slices
  of memory-mapped files until evaluated. See [FORMATS.md](FORMATS.md) for byte layouts.
