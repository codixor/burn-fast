//! Int8 Linear weights kept packed, read in place from Burnpack bytes (e.g. a memory map).
//!
//! Burnpack layout (`burn-store` 0.22.1): `"BURN"` u32 magic, u16 version, u32 CBOR metadata length, the CBOR
//! metadata (per tensor: dtype, shape, data offsets), then a data section where every tensor starts on a
//! 256-byte boundary. A `QFloat` tensor written by `quant::compress` (Q8S, symmetric) holds: the int8 values in
//! row-major order (one byte each; a `PackedU32` store groups four per little-endian u32, which is the same byte
//! order when the last axis is a multiple of 4), padding to 4 bytes, then one native-endian scale per block
//! (per-block scheme along the last axis) or a single scale (per-tensor). Scales are f32 or f16. Value `i`
//! dequantizes to `scale[i / block] * (q[i] as i8) as f32`, bit-exact with Burn Flex's `dequantize`.
//!
//! [`PackedQ8`] keeps zero-copy slices of the source bytes so the CPU fast path expands one weight per Linear
//! call (or passes it directly into the INT8 GEMM in [`crate::qgemm`]).
use std::collections::HashMap;

use burn::module::Module;
use burn::tensor::quantization::{QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{DType, TensorData};
use burn_store::burn_pack::{Reader, Tensor as PackTensor};
use burn_store::{ModuleSnapshot, bridge};

fn pack_one_q8_block(w: &[f32], dst_vals: &mut [u8], dst_scale: &mut [u8], clip: bool, scale16: bool) -> (f64, f64) {
    let amax = w.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let energy: f64 = w.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if amax == 0.0 {
        dst_vals.fill(0);
        dst_scale.fill(0);
        return (0.0, energy);
    }
    let clipped_max = if clip {
        let (mut best_r, mut best_e) = (1f32, f64::INFINITY);
        for i in 0..=25 {
            let r = 1.0 - 0.02 * i as f32;
            let s = r * amax / 127.0;
            let e: f64 = w
                .iter()
                .map(|&x| {
                    let q = (x / s).round().clamp(-127.0, 127.0);
                    let d = (x - q * s) as f64;
                    d * d
                })
                .sum();
            if e < best_e {
                best_e = e;
                best_r = r;
            }
        }
        best_r * amax
    } else {
        amax
    };
    let raw_s = clipped_max / 127.0;
    let sf = if scale16 {
        let s16 = burn::tensor::f16::from_f32(raw_s);
        dst_scale.copy_from_slice(&s16.to_ne_bytes());
        s16.to_f32()
    } else {
        dst_scale.copy_from_slice(&raw_s.to_ne_bytes());
        raw_s
    };
    let mut err = 0f64;
    if sf > 0.0 {
        for (dst, &x) in dst_vals.iter_mut().zip(w) {
            let q = (x / sf).round().clamp(-127.0, 127.0);
            let d = (x - q * sf) as f64;
            err += d * d;
            *dst = (q as i8) as u8;
        }
    } else {
        dst_vals.fill(0);
        err = energy;
    }
    (err, energy)
}

/// Packs `w` into symmetric int8 values (`-127..=127`) and native-endian `f16`/`f32` block scales of size `blk`.
///
/// Parallelizes across disjoint blocks via Rayon on native targets without cloning `w` (even when `clip == true`),
/// folding `(sq_error, sq_energy)` in deterministic block index order so 1-thread and N-thread runs are bit-exact.
pub fn pack_q8_blocks(w: &[f32], blk: usize, clip: bool, scale16: bool) -> (Vec<u8>, Vec<u8>, f64, f64) {
    assert!(blk > 0, "pack_q8_blocks: block size must be > 0");
    let n = w.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0.0, 0.0);
    }
    let n_blocks = n.div_ceil(blk);
    let ssize = if scale16 { 2 } else { 4 };
    let mut values = vec![0u8; n];
    let mut scales = vec![0u8; n_blocks * ssize];

    #[cfg(not(target_family = "wasm"))]
    if rayon::current_num_threads() > 1 && n >= 16_384 && n_blocks >= 32 {
        use rayon::prelude::*;
        let stats: Vec<(f64, f64)> = w
            .par_chunks(blk)
            .zip(values.par_chunks_mut(blk))
            .zip(scales.par_chunks_exact_mut(ssize))
            .map(|((wb, vb), sb)| pack_one_q8_block(wb, vb, sb, clip, scale16))
            .collect();
        let (mut err, mut energy) = (0f64, 0f64);
        for (e, en) in stats {
            err += e;
            energy += en;
        }
        return (values, scales, err, energy);
    }

    let (mut err, mut energy) = (0f64, 0f64);
    for ((wb, vb), sb) in w.chunks(blk).zip(values.chunks_mut(blk)).zip(scales.chunks_exact_mut(ssize)) {
        let (e, en) = pack_one_q8_block(wb, vb, sb, clip, scale16);
        err += e;
        energy += en;
    }
    (values, scales, err, energy)
}

/// One int8 tensor kept packed: row-major i8 values and one f32/f16 scale per `block` values, sliced zero-copy out of
/// the Burnpack bytes (or constructed via [`Self::from_f32_parallel`]). [`Self::dequantize_into`] gives bit-for-bit
/// the f32 values `quant::dequantize_all` builds.
#[derive(Clone)]
pub struct PackedQ8 {
    pub dims: Vec<usize>,
    /// Values per scale (the whole tensor for a per-tensor scheme).
    pub block: usize,
    /// Scales stored as f16 (else f32).
    pub scale16: bool,
    values: bytes::Bytes,
    scales: bytes::Bytes,
}

impl PackedQ8 {
    /// Quantizes and packs an f32 tensor directly into a [`PackedQ8`] using [`pack_q8_blocks`], returning
    /// `(packed, sq_error, sq_energy)`.
    pub fn from_f32_parallel(w: &[f32], dims: Vec<usize>, block: usize, clip: bool, scale16: bool) -> (Self, f64, f64) {
        let n = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).expect("PackedQ8: dims overflow");
        assert_eq!(n, w.len(), "PackedQ8::from_f32_parallel: dims product must match w.len()");
        let last = dims.last().copied().unwrap_or(0);
        let blk = if block > 0 && last > 0 && last.is_multiple_of(block) { block } else { n.max(1) };
        let (values, scales, err, energy) = pack_q8_blocks(w, blk, clip, scale16);
        let packed = PackedQ8 {
            dims,
            block: blk,
            scale16,
            values: bytes::Bytes::from(values),
            scales: bytes::Bytes::from(scales),
        };
        (packed, err, energy)
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes held (values + scales).
    pub fn size(&self) -> usize {
        self.values.len() + self.scales.len()
    }

    /// Address range of the held bytes (tests: proves the slices point into the source).
    pub fn data_ptrs(&self) -> (usize, usize) {
        (self.values.as_ptr() as usize, self.scales.as_ptr() as usize)
    }

    /// Expands the whole tensor into `out` (`len == self.len()`); parallel over the rayon pool natively.
    pub fn dequantize_into(&self, out: &mut [f32]) {
        assert_eq!(out.len(), self.len(), "PackedQ8::dequantize_into: output length");
        decode(&self.values, &self.scales, self.scale16, self.block, out);
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut w = vec![0f32; self.len()];
        self.dequantize_into(&mut w);
        w
    }

    /// Expands values `start..start + out.len()` (row-major) into `out`, single-threaded; produces the exact same
    /// f32 values as [`Self::dequantize_into`].
    pub fn dequantize_range(&self, start: usize, out: &mut [f32]) {
        let end = start.checked_add(out.len()).expect("PackedQ8::dequantize_range: overflow");
        assert!(end <= self.len(), "PackedQ8::dequantize_range: out of range");
        let blk = self.block;
        if start.is_multiple_of(blk) {
            decode_blocks(&self.values, &self.scales, self.scale16, blk, start / blk, out);
        } else {
            for (j, o) in out.iter_mut().enumerate() {
                let i = start + j;
                *o = scale(&self.scales, self.scale16, i / blk) * (self.values[i] as i8) as f32;
            }
        }
    }

    /// The packed form of a Burnpack tensor, if it is a symmetric int8 tensor of rank >= 2 with one f32/f16 scale
    /// per tensor or per block of the last axis, and its bytes lie inside `src` (zero-copy). `None` otherwise.
    fn from_pack(src: &bytes::Bytes, dtype: DType, dims: &[usize], data: &[u8]) -> Option<Self> {
        let DType::QFloat(s) = dtype else { return None };
        if !matches!(s.value, QuantValue::Q8S | QuantValue::Q8F) || dims.len() < 2 || s.num_levels() != 1 {
            return None;
        }
        let n = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
        let last = *dims.last()?;
        match s.store {
            QuantStore::Native => {}
            // Four i8 per u32 along the last axis: plain byte order only without row padding.
            QuantStore::PackedU32(0) if last.is_multiple_of(4) => {}
            _ => return None,
        }
        let block = match s.block_size() {
            None => n,
            Some(b) => {
                let ext = b.to_dim_vec(dims.len());
                let lb = *ext.last()? as usize;
                if ext[..ext.len() - 1].iter().any(|&e| e != 1) || lb == 0 || !last.is_multiple_of(lb) {
                    return None;
                }
                lb
            }
        };
        let ssize: usize = match s.scale_dtype() {
            ScaleDtype::F32 => 4,
            ScaleDtype::F16 => 2,
            _ => return None,
        };
        if n == 0 {
            return None;
        }
        let nscale = ssize.checked_mul(n.div_ceil(block))?;
        let need = n.checked_add(nscale)?;
        if data.len() < need {
            return None;
        }
        let base = src.as_ptr() as usize;
        let at = (data.as_ptr() as usize).checked_sub(base)?;
        if at.checked_add(data.len())? > src.len() {
            return None;
        }
        Some(PackedQ8 {
            dims: dims.to_vec(),
            block,
            scale16: ssize == 2,
            values: src.slice(at..at + n),
            scales: src.slice(at + data.len() - nscale..at + data.len()),
        })
    }
}

fn scale(scales: &[u8], s16: bool, b: usize) -> f32 {
    if s16 {
        burn::tensor::f16::from_ne_bytes([scales[2 * b], scales[2 * b + 1]]).to_f32()
    } else {
        f32::from_ne_bytes([scales[4 * b], scales[4 * b + 1], scales[4 * b + 2], scales[4 * b + 3]])
    }
}

/// Decodes blocks `b0..` into `out` using pure AVX-512F 16-wide (with inline AVX2 8-wide tail),
/// hoisting the block loop inside `#[target_feature]` so `vzeroupper` / target-feature entry runs once per call.
///
/// # Safety
/// - CPU must support `avx512f` (which implies `avx2`).
/// - `values` must be readable for `b0 * blk + out.len()` bytes; `scales` must hold enough scales for
///   `b0 + out.len().div_ceil(blk)` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode_blocks_avx512(values: &[u8], scales: &[u8], s16: bool, blk: usize, b0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let v0 = b0 * blk;
    let vals = &values[v0..v0 + out.len()];
    for (bi, (ob, qb)) in out.chunks_mut(blk).zip(vals.chunks(blk)).enumerate() {
        let s = scale(scales, s16, b0 + bi);
        let sv512 = _mm512_set1_ps(s);
        let mut i = 0;
        while i + 16 <= ob.len() {
            // SAFETY: `i + 16 <= ob.len() == qb.len()`; loads 16 bytes and stores 16 f32s.
            unsafe {
                let q8 = _mm_loadu_si128(qb.as_ptr().add(i).cast::<__m128i>());
                let qf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q8));
                _mm512_storeu_ps(ob.as_mut_ptr().add(i), _mm512_mul_ps(sv512, qf));
            }
            i += 16;
        }
        if i + 8 <= ob.len() {
            let sv256 = _mm512_castps512_ps256(sv512);
            // SAFETY: `i + 8 <= ob.len() == qb.len()`; `_mm_loadl_epi64` reads 8 bytes and stores 8 f32s.
            unsafe {
                let q8 = _mm_loadl_epi64(qb.as_ptr().add(i).cast::<__m128i>());
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                _mm256_storeu_ps(ob.as_mut_ptr().add(i), _mm256_mul_ps(sv256, qf));
            }
            i += 8;
        }
        for (o, &q) in ob[i..].iter_mut().zip(&qb[i..]) {
            *o = s * (q as i8) as f32;
        }
    }
}

/// Decodes blocks `b0..` into `out` using AVX2 8-wide, hoisting the block loop inside `#[target_feature]`
/// so the `vzeroupper` / target-feature boundary is crossed once per call.
///
/// # Safety
/// - CPU must support `avx2`.
/// - `values` must be readable for `b0 * blk + out.len()` bytes; `scales` must hold enough scales for
///   `b0 + out.len().div_ceil(blk)` blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_blocks_avx2(values: &[u8], scales: &[u8], s16: bool, blk: usize, b0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let v0 = b0 * blk;
    let vals = &values[v0..v0 + out.len()];
    for (bi, (ob, qb)) in out.chunks_mut(blk).zip(vals.chunks(blk)).enumerate() {
        let s = scale(scales, s16, b0 + bi);
        let sv = _mm256_set1_ps(s);
        let mut i = 0;
        while i + 8 <= ob.len() {
            // SAFETY: `i + 8 <= ob.len() == qb.len()`; `_mm_loadl_epi64` reads 8 bytes and stores 8 f32s.
            unsafe {
                let q8 = _mm_loadl_epi64(qb.as_ptr().add(i).cast::<__m128i>());
                let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                _mm256_storeu_ps(ob.as_mut_ptr().add(i), _mm256_mul_ps(sv, qf));
            }
            i += 8;
        }
        for (o, &q) in ob[i..].iter_mut().zip(&qb[i..]) {
            *o = s * (q as i8) as f32;
        }
    }
}

/// Decodes blocks `b0..` into `out` (whole blocks, except a short last one), bit-exact with `s * (q as i8) as f32`.
fn decode_blocks(values: &[u8], scales: &[u8], s16: bool, blk: usize, b0: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        static CAPS: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
        let (has_avx512f, has_avx2) = *CAPS.get_or_init(|| {
            (std::arch::is_x86_feature_detected!("avx512f"), std::arch::is_x86_feature_detected!("avx2"))
        });
        if has_avx512f {
            // SAFETY: `avx512f` detected at runtime; slice indexing validated inside `decode_blocks_avx512`.
            unsafe { decode_blocks_avx512(values, scales, s16, blk, b0, out) };
            return;
        }
        if has_avx2 {
            // SAFETY: `avx2` detected at runtime; slice indexing validated inside `decode_blocks_avx2`.
            unsafe { decode_blocks_avx2(values, scales, s16, blk, b0, out) };
            return;
        }
    }

    let v0 = b0 * blk;
    let vals = &values[v0..v0 + out.len()];
    for (bi, (ob, qb)) in out.chunks_mut(blk).zip(vals.chunks(blk)).enumerate() {
        let s = scale(scales, s16, b0 + bi);
        #[allow(unused_mut)]
        let mut i = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON is baseline on aarch64; `i + 16 <= ob.len() == qb.len()` guarantees 16 readable bytes
            // and 16 writable `f32`s on every iteration.
            unsafe {
                let sv = vdupq_n_f32(s);
                while i + 16 <= ob.len() {
                    let q = vld1q_s8(qb.as_ptr().add(i).cast::<i8>());
                    let (h0, h1) = (vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q));
                    let p = ob.as_mut_ptr().add(i);
                    vst1q_f32(p, vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0)))));
                    vst1q_f32(p.add(4), vmulq_f32(sv, vcvtq_f32_s32(vmovl_high_s16(h0))));
                    vst1q_f32(p.add(8), vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1)))));
                    vst1q_f32(p.add(12), vmulq_f32(sv, vcvtq_f32_s32(vmovl_high_s16(h1))));
                    i += 16;
                }
            }
        }
        for (o, &q) in ob[i..].iter_mut().zip(&qb[i..]) {
            *o = s * (q as i8) as f32;
        }
    }
}

/// Int8 values + f32/f16 block scales -> f32 (`out.len()` values). Parallel natively (whole blocks per task).
fn decode(values: &[u8], scales: &[u8], s16: bool, blk: usize, out: &mut [f32]) {
    #[cfg(not(target_family = "wasm"))]
    {
        let (n, t) = (out.len(), rayon::current_num_threads());
        if t > 1 && n >= 1 << 16 && blk < n {
            use rayon::prelude::*;
            let per = (n / (4 * t)).div_ceil(blk).max(1) * blk;
            out.par_chunks_mut(per)
                .enumerate()
                .for_each(|(i, o)| decode_blocks(values, scales, s16, blk, i * per / blk, o));
            return;
        }
    }
    decode_blocks(values, scales, s16, blk, 0, out);
}

/// Splits a Burnpack into packed rank-2 int8 `*.weight` tensors (keyed by full name) and the other tensors.
fn split(src: &bytes::Bytes) -> Result<(HashMap<String, PackedQ8>, Vec<PackTensor>), String> {
    let shared = burn::tensor::Bytes::from_shared(src.clone(), burn::tensor::AllocationProperty::File);
    let tensors = Reader::from_bytes(shared).and_then(|r| r.into_tensors()).map_err(|e| format!("burnpack: {e}"))?;
    let mut keep = HashMap::new();
    let mut rest = Vec::with_capacity(tensors.len());
    for t in tensors {
        let dims: Vec<usize> = t.shape.iter().copied().collect();
        if dims.len() == 2 && t.name.ends_with(".weight") && matches!(t.dtype, DType::QFloat(_)) {
            let data = t.to_bytes().map_err(|e| format!("{}: {e}", t.name))?;
            if let Some(q) = PackedQ8::from_pack(src, t.dtype, &dims, &data) {
                if keep.contains_key(&t.name) {
                    return Err(format!("burnpack: duplicate packed tensor {}", t.name));
                }
                keep.insert(t.name.clone(), q);
                continue;
            }
        }
        rest.push(t);
    }
    Ok((keep, rest))
}

/// Packed int8 tensors of a Burnpack, keyed by name (tests and tools).
pub fn packed_tensors(src: &bytes::Bytes) -> Result<HashMap<String, PackedQ8>, String> {
    split(src).map(|(k, _)| k)
}

/// Applies `ts`; params of `m` without a tensor are an error unless `may_miss(path)`; with `all_used`, so is a
/// tensor that matches no param.
fn apply_tensors<M: Module + ModuleSnapshot>(
    m: &mut M,
    ts: Vec<PackTensor>,
    may_miss: &dyn Fn(&str) -> bool,
    all_used: bool,
) -> Result<(), String> {
    let r = m.apply(ts, None, None, false);
    let missing: Vec<_> = r.missing.iter().filter(|(p, _)| !may_miss(p)).collect();
    if all_used && !r.unused.is_empty() {
        return Err(format!(
            "burnpack apply: {} tensors match no parameter (first: {:?})",
            r.unused.len(),
            r.unused.first()
        ));
    }
    if !missing.is_empty() || !r.errors.is_empty() {
        return Err(format!(
            "burnpack apply: {} missing, {} errors (first: {:?} {:?})",
            missing.len(),
            r.errors.len(),
            missing.first(),
            r.errors.first()
        ));
    }
    Ok(())
}

/// Loads a Burnpack into `m` (whose Linear weights are lazy). Rank-2 int8 `*.weight` tensors are not applied:
/// they are returned packed, keyed by module path (name without `.weight`), and their parameters stay
/// uninitialized (never allocated). Every other tensor is applied normally. The caller must consume the packed
/// ones via [`crate::fast::Ctx::take_packed`] and hand back any non-Linear weights via [`apply_packed_rest`].
pub fn apply_packed<M: Module + ModuleSnapshot>(
    m: &mut M,
    src: &bytes::Bytes,
) -> Result<HashMap<String, PackedQ8>, String> {
    let (keep, rest) = split(src)?;
    apply_tensors(m, rest, &|p| keep.contains_key(p), false)?;
    Ok(keep.into_iter().map(|(k, v)| (k.strip_suffix(".weight").unwrap_or(&k).to_string(), v)).collect())
}

/// Expands and applies packed tensors that turned out not to be Linear weights (key = module path).
pub fn apply_packed_rest<M: Module + ModuleSnapshot>(m: &mut M, rest: HashMap<String, PackedQ8>) -> Result<(), String> {
    if rest.is_empty() {
        return Ok(());
    }
    let ts = rest
        .into_iter()
        .map(|(k, q)| bridge::from_data(TensorData::new(q.to_vec(), q.dims.clone()), format!("{k}.weight"), None))
        .collect();
    apply_tensors(m, ts, &|_| true, true)
}

/// Test helper: verifies that every packed int8 Linear weight in a `.bpk` file at `path` decodes bit-for-bit
/// identically to `load` + `quant::dequantize_all` and slices zero-copy into the source bytes.
#[doc(hidden)]
pub fn check_shipped<M: Module + ModuleSnapshot>(path: &std::path::Path, load: impl Fn(burn::tensor::Bytes) -> M) {
    let file = path.file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned());
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("skipped: {} not present", path.display());
        return;
    };
    let src = bytes::Bytes::from(bytes);
    let range = src.as_ptr() as usize..src.as_ptr() as usize + src.len();
    let (q8, rest) = split(&src).unwrap();
    let model = crate::quant::dequantize_all(load(burn::tensor::Bytes::from_bytes_vec(src.to_vec())));
    let by_name: HashMap<String, PackTensor> =
        model.collect(None, None, false).into_iter().map(|t| (t.name.clone(), t)).collect();
    let (mut values, mut packed_bytes, mut f32_rest, mut q_rest) = (0usize, 0usize, 0usize, 0usize);
    for t in &rest {
        if matches!(t.dtype, DType::QFloat(_)) {
            q_rest += t.byte_len();
        } else {
            f32_rest += t.byte_len();
        }
    }
    assert!(!q8.is_empty(), "{file}: no int8 Linear weights packed");
    for (name, q) in &q8 {
        let t = by_name.get(name).unwrap_or_else(|| panic!("{name} not in the model"));
        assert_eq!(t.dtype, DType::F32, "{name}: reference not dequantized");
        let want = bridge::to_data(t).unwrap().try_to_vec::<f32>().unwrap();
        let (v, s) = q.data_ptrs();
        assert!(range.contains(&v) && range.contains(&s), "{name}: must point into the source bytes");
        assert!(q.to_vec().iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: differs");
        values += q.len();
        packed_bytes += q.size();
    }
    let largest = q8.values().map(|q| q.len()).max().unwrap_or(0);
    eprintln!(
        "{file} {:.2} MB: {} packed int8 rank-2 weights, {:.2} M values ({:.2} MB packed vs {:.2} MB as f32); largest {} values \
         (scratch {:.2} MB); blocks {:?}; other int8 tensors {:.2} MB; other f32 tensors {:.2} MB",
        src.len() as f64 / 1048576.0,
        q8.len(),
        values as f64 / 1e6,
        packed_bytes as f64 / 1048576.0,
        4.0 * values as f64 / 1048576.0,
        largest,
        4.0 * largest as f64 / 1048576.0,
        q8.values().map(|q| q.block).collect::<std::collections::BTreeSet<_>>(),
        q_rest as f64 / 1048576.0,
        f32_rest as f64 / 1048576.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{Linear, LinearConfig};
    use burn::tensor::Device;
    use burn_store::BurnpackStore;

    #[derive(burn::module::Module, Debug)]
    struct Inner {
        b: Linear,
    }

    #[derive(burn::module::Module, Debug)]
    struct Net {
        a: Linear,
        inner: Inner,
        odd: Linear,
        emb: burn::nn::Embedding,
    }

    fn lazy_linear(i: usize, o: usize, dev: &Device) -> Linear {
        let l: Linear = LinearConfig::new(i, o).init(dev);
        let weight = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            |_, _| panic!("packed Linear weight was materialized"),
            dev.clone(),
            false,
            [i, o].into(),
        );
        Linear { weight, bias: l.bias }
    }

    fn net(dev: &Device, lazy: bool) -> Net {
        let lin = |i, o| {
            if lazy { lazy_linear(i, o, dev) } else { LinearConfig::new(i, o).init(dev) }
        };
        Net {
            a: lin(64, 48),
            inner: Inner { b: lin(256, 512) },
            odd: lin(3, 5),
            emb: burn::nn::EmbeddingConfig::new(10, 32).init(dev),
        }
    }

    fn q8_bpk(dev: &Device, scale16: bool) -> Vec<u8> {
        let (m, nq, ..) = crate::quant::compress(net(dev, false), 32, 8, false, scale16);
        assert_eq!(nq, 4);
        let mut store = BurnpackStore::from_bytes(None);
        m.save_into(&mut store).unwrap();
        store.get_bytes().unwrap().to_vec()
    }

    fn f32s<const D: usize>(t: burn::tensor::Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn pack_q8_blocks_and_from_f32_parallel_match_serial_bit_exact() {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            if (seed & 0x3f) == 0 { u * 10.0 } else { u }
        };
        let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for &(rows, cols, blk, clip, scale16) in &[
            (512usize, 64usize, 32usize, false, false),
            (512, 64, 32, true, false),
            (512, 64, 32, false, true),
            (512, 64, 32, true, true),
            (513, 47, 16, true, false),
        ] {
            let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            let b1 = p1.install(|| pack_q8_blocks(&w, blk, clip, scale16));
            let b4 = p4.install(|| pack_q8_blocks(&w, blk, clip, scale16));
            assert_eq!(b1.0, b4.0, "values mismatch");
            assert_eq!(b1.1, b4.1, "scales mismatch");
            assert_eq!(b1.2.to_bits(), b4.2.to_bits(), "err mismatch");
            assert_eq!(b1.3.to_bits(), b4.3.to_bits(), "energy mismatch");

            let (q1, e1, en1) = p1.install(|| PackedQ8::from_f32_parallel(&w, vec![rows, cols], blk, clip, scale16));
            let (q4, e4, en4) = p4.install(|| PackedQ8::from_f32_parallel(&w, vec![rows, cols], blk, clip, scale16));
            assert_eq!(e1.to_bits(), e4.to_bits());
            assert_eq!(en1.to_bits(), en4.to_bits());
            assert!(bits_eq(&q1.to_vec(), &q4.to_vec()));
            // Verify SIMD decode matches exact scalar formula bit-for-bit across full and tail blocks.
            let decoded = q4.to_vec();
            let mut scalar = vec![0f32; w.len()];
            for i in 0..w.len() {
                scalar[i] = scale(&q4.scales, q4.scale16, i / q4.block) * (q4.values[i] as i8) as f32;
            }
            assert!(bits_eq(&decoded, &scalar), "SIMD decode differs from scalar formula");
        }
    }

    #[test]
    fn packed_decode_is_bit_identical_to_dequantize_all_and_zero_copy() {
        for scale16 in [false, true] {
            decode_case(scale16);
        }
    }

    fn decode_case(scale16: bool) {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let bytes = q8_bpk(&dev, scale16);
        let mut full = net(&dev, false);
        full.load_from(&mut BurnpackStore::from_bytes(Some(burn::tensor::Bytes::from_bytes_vec(bytes.clone()))))
            .unwrap();
        let full = crate::quant::dequantize_all(full);
        let src = bytes::Bytes::from(bytes);
        let range = src.as_ptr() as usize..src.as_ptr() as usize + src.len();
        let q8 = packed_tensors(&src).unwrap();
        let mut keys: Vec<_> = q8.keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, ["a.weight", "emb.weight", "inner.b.weight", "odd.weight"]);
        assert_eq!(q8["odd.weight"].block, 15, "odd last axis -> per-tensor scale");
        assert_eq!(q8["inner.b.weight"].block, 32);
        assert_eq!(q8["inner.b.weight"].scale16, scale16);
        assert!(!q8["odd.weight"].scale16, "per-tensor scale is f32");
        for (k, want) in [
            ("a.weight", f32s(full.a.weight.val())),
            ("inner.b.weight", f32s(full.inner.b.weight.val())),
            ("odd.weight", f32s(full.odd.weight.val())),
            ("emb.weight", f32s(full.emb.weight.val())),
        ] {
            let q = &q8[k];
            let (v, s) = q.data_ptrs();
            assert!(range.contains(&v) && range.contains(&s), "{k}: must point into the source bytes");
            assert!(bits_eq(&q.to_vec(), &want), "{k}: differs");
        }
    }

    #[test]
    fn packed_linears_give_bit_identical_outputs_without_materializing() {
        for scale16 in [false, true] {
            linear_case(scale16);
        }
    }

    fn linear_case(scale16: bool) {
        let t = crate::fast::Ctx::new(crate::fast::Defaults::mobile(false));
        use burn::tensor::{Distribution, Tensor};
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let bytes = q8_bpk(&dev, scale16);
        let mut full = net(&dev, false);
        full.load_from(&mut BurnpackStore::from_bytes(Some(burn::tensor::Bytes::from_bytes_vec(bytes.clone()))))
            .unwrap();
        let full = t.take_linears(crate::quant::dequantize_all(full));
        let src = bytes::Bytes::from(bytes);
        let mut m = net(&dev, true);
        let mut q8 = apply_packed(&mut m, &src).unwrap();
        let m = t.take_packed(m, &mut HashMap::new(), &mut q8);
        let mut m = crate::quant::dequantize_all(m);
        assert_eq!(q8.keys().collect::<Vec<_>>(), ["emb"], "only the Embedding is left over");
        apply_packed_rest(&mut m, q8).unwrap();
        assert_eq!(f32s(m.emb.weight.val()), f32s(full.emb.weight.val()));
        for (l_full, l_packed, i) in [(&full.a, &m.a, 64), (&full.inner.b, &m.inner.b, 256), (&full.odd, &m.odd, 3)] {
            let x = Tensor::<3>::random([2, 7, i], Distribution::Normal(0.0, 1.0), &dev);
            let y = |l: &Linear| f32s(t.linear(l, x.clone()));
            assert!(bits_eq(&y(l_packed), &y(l_full)), "Linear {i} (scale16 {scale16}): packed output differs");
        }
        let int8 = t.cache_bytes_int8();
        assert!(int8 >= 64 * 48 + 256 * 512 + 15, "int8 cache {int8} B");
    }

    #[test]
    fn cpu_ctx_runs_packed_int8_linears_on_qgemm() {
        use burn::tensor::{Distribution, Tensor};
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        for scale16 in [false, true] {
            let bytes = q8_bpk(&dev, scale16);
            let src = bytes::Bytes::from(bytes);
            let load = |ctx: &crate::fast::Ctx| {
                let mut m = net(&dev, true);
                let mut q8 = apply_packed(&mut m, &src).unwrap();
                let m = ctx.take_packed(m, &mut HashMap::new(), &mut q8);
                let mut m = crate::quant::dequantize_all(m);
                apply_packed_rest(&mut m, q8).unwrap();
                m
            };
            let f32_ctx = crate::fast::Ctx::new(crate::fast::Defaults::cpu(false));
            f32_ctx.set_gemm("crate").unwrap();
            let sdot_ctx = crate::fast::Ctx::new(crate::fast::Defaults::cpu(false));
            sdot_ctx.set_gemm("sdot").unwrap();
            let on = crate::qgemm::available();
            if cfg!(target_arch = "aarch64") {
                assert_eq!(sdot_ctx.gemm_kind(), if on { "sdot+neon8x12" } else { "neon8x12" });
            }
            assert_eq!(sdot_ctx.attn_kind(), "f32");
            assert_eq!(sdot_ctx.w8_kind(), "off");
            let (mf, ms) = (load(&f32_ctx), load(&sdot_ctx));
            for smooth in [Some(0.5f32), None] {
                sdot_ctx.set_sdot_smooth(smooth);
                for (lf, ls, i) in [(&mf.a, &ms.a, 64), (&mf.inner.b, &ms.inner.b, 256), (&mf.odd, &ms.odd, 3)] {
                    let x = Tensor::<3>::random([2, 9, i], Distribution::Normal(0.0, 1.0), &dev);
                    let (yf, ys) = (f32s(f32_ctx.linear(lf, x.clone())), f32s(sdot_ctx.linear(ls, x)));
                    let (e2, y2) = yf
                        .iter()
                        .zip(&ys)
                        .fold((0f64, 0f64), |(e, y), (a, b)| (e + ((a - b) as f64).powi(2), y + (*a as f64).powi(2)));
                    let rf = (e2 / y2.max(1e-30)).sqrt();
                    assert!(rf < 0.02, "Linear {i}: rel fro {rf:.3e}");
                    if !on {
                        assert!(bits_eq(&yf, &ys), "fallback must be the f32 path");
                    } else if i > 3 {
                        assert!(!bits_eq(&yf, &ys), "Linear {i}: qgemm path not taken");
                    }
                }
            }
        }
    }

    #[test]
    fn unknown_tensor_in_rest_is_an_error() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let src = bytes::Bytes::from(q8_bpk(&dev, true));
        let mut m = net(&dev, false);
        let mut q8 = apply_packed(&mut m, &src).unwrap();
        let q = q8.remove("a").unwrap();
        q8.insert("nope".into(), q);
        assert!(apply_packed_rest(&mut m, q8).is_err());
    }
}
