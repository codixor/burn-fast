# Weight Formats

Two packed weight formats are read and written by `burn-fast`: `src/pack.rs` (ZQ4 INT4 container) and `src/pack8.rs`
(packed INT8 tensors inside a Burnpack). Multi-byte integers and scales are little-endian unless noted.

## ZQ4 (INT4 Container)

Written by `pack::write` and `pack::write_qat` (backed by parallel `pack::pack_q4_blocks` and `pack::pack_q4_grid`),
and loaded by `pack::apply*`. Detect with `pack::is_zq4(bytes)` (`len > 8` and magic `b"ZQ4\0"`).

### File Layout

| Offset | Size | Content |
| --- | --- | --- |
| 0 | 4 | Magic `b"ZQ4\0"` |
| 4 | 4 | `u32` LE: header length `H` in bytes |
| 8 | `H` | JSON header: array of tensor entries |
| `8 + H` | rest | Concatenated tensor payloads (no alignment padding) |

### Header Entry

| Key | Type | Meaning |
| --- | --- | --- |
| `name` | string | Burn parameter path (e.g. `encoder.layers.0.linear.weight`) |
| `kind` | `"q4"`, `"q4r"`, or `"raw"` | Storage layout |
| `shape` | array of integers | Tensor dimensions |
| `block` | integer | Values per scale (`q4`, `q4r`) |
| `off` | integer | Payload-relative byte offset |
| `len` | integer | Payload byte length |
| `scale` | `"f32"` (optional) | Scales stored as f32; absent means f16 |
| `dtype` | Burn `DType` (serde) | Only for `raw` tensors |

The loader validates `off + len <= payload_len` and `len >= ceil(n / 2) + scale_bytes * n_scales`.

### `q4` (Last-Axis Blocks)

- `n` = product of `shape`. Codes come first, followed by scales.
- **Codes**: `ceil(n / 2)` bytes. Element `i` sits in byte `i / 2`: low nibble when `i` is even, high nibble when odd.
- Nibble `c` decodes to `c - 8` (`-8..=7`). Writers emit symmetric codes `-7..=7` (`c = q + 8`).
- **Scales**: `ceil(n / block)` values (`f16` 2 bytes or `f32` 4 bytes). Element `i` uses scale `i / block`.
- **Dequantized value**: `w[i] = (c[i] - 8) * scale[i / block]`.
- `pack::write` uses `block` when the last dimension is divisible by it; otherwise `block = n` (per-tensor scale).

### `q4r` (Row Blocks, Rank 2 Only)

Used for `[K, N]` weights (such as Burn `Linear` weights `[d_in, d_out]`), written by `write_qat` / `pack_q4_grid`:

- **Codes**: row-major over `[K, N]`, packed identically to `q4`.
- **Scales**: `ceil(K / block) * N` values stored row-major as `[ceil(K / block), N]`.
- Element `(k, j)` (`i = k * N + j`) uses scale `(k / block) * N + j`.

### `raw`

Raw bytes of the Burn snapshot in its native `dtype` (biases, norms, integer constants, or off-grid tensors).
`apply_shared` and `apply_packed` create zero-copy slices into shared `bytes::Bytes` whenever the payload start
address is aligned to `dtype.size()`.

## Packed INT8 in a Burnpack (`pack8`)

`pack8` reads symmetric INT8 tensors in place from Burnpack files produced by `burn-store` 0.22.1 (e.g. after
`quant::compress(.., bits = 8, ..)`), or constructs them directly in memory via `PackedQ8::from_f32_parallel`.

Accepted by `PackedQ8::from_pack`:

- `DType::QFloat` with `QuantValue::Q8S` or `Q8F` and one quantization level.
- `QuantStore::Native`, or `QuantStore::PackedU32(0)` when the last dimension is divisible by 4.
- Per-block along the last axis or per-tensor, with `F32` or `F16` native-endian scales.
- Tensor bytes residing inside the source `bytes::Bytes` buffer (zero-copy).

Tensor byte order (`burn_std::quantization::QuantizedBytes`):

1. `n` signed `i8` values in row-major order.
2. Padding to a 4-byte boundary.
3. Native-endian scales (`ceil(n / block)` values of `f32` or `f16`).

Dequantized value: `w[i] = scale[i / block] * (q[i] as i8) as f32` (bit-exact with Burn Flex's `dequantize` across
scalar, NEON 16-wide, AVX2 8-wide, and AVX-512F 16-wide decoders).
