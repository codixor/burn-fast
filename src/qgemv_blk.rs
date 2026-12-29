//! Block-wise quantized GEMV kernels (`block = 32`, 8-bit and 4-bit) and dense row-major `f32` GEMV.
//!
//! All `*_i8` kernels keep the exact per-block accumulation order
//! `tot += s[o * nblk + j] * act.s[j] * (dot as f32 - zp * act.sum[j] as f32)` over `j in 0..nblk`,
//! guaranteeing bit-for-bit identical (`to_bits() == to_bits()`) outputs between SIMD
//! (x86_64 AVX-512 VNNI / AVX2, aarch64 `dotprod`) and the portable scalar reference.
//!
//! All SIMD paths with optional CPU extensions are guarded by cached [`std::sync::OnceLock`]
//! runtime feature detection.

/// One activation vector quantized symmetrically per block of `block` elements (`[-127, 127]`).
///
/// Invariants (maintained by [`quantize_act_blk`] / [`quantize_act_blk_into`]):
/// - `q.len() == nblk * block` (zero-padded past `k` in any partial tail block)
/// - `s.len() == nblk`
/// - `sum.len() == nblk`, where `sum[j] == q[j*block..(j+1)*block].iter().map(|&v| v as i32).sum()`
/// - `k == x.len()`
#[derive(Clone, Debug, Default)]
pub struct QActBlk {
    q: Vec<i8>,
    s: Vec<f32>,
    sum: Vec<i32>,
    k: usize,
    block: usize,
    nblk: usize,
}

impl QActBlk {
    /// Allocate an empty reusable [`QActBlk`] buffer for [`quantize_act_blk_into`].
    #[must_use]
    pub const fn new() -> Self {
        Self { q: Vec::new(), s: Vec::new(), sum: Vec::new(), k: 0, block: 0, nblk: 0 }
    }

    /// Logical unpadded activation length (`x.len()`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.k
    }

    /// Returns `true` when the quantized activation vector is empty (`len() == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.k == 0
    }

    /// Quantized int8 activations (`len == nblk * block`, zero-padded tail).
    #[must_use]
    pub fn q(&self) -> &[i8] {
        &self.q
    }

    /// Per-block f32 quantization scales (`len == nblk`).
    #[must_use]
    pub fn s(&self) -> &[f32] {
        &self.s
    }

    /// Exact `i32` per-block sums of `q` (`len == nblk`).
    #[must_use]
    pub fn sum(&self) -> &[i32] {
        &self.sum
    }

    /// Quantization block size.
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block
    }

    /// Number of blocks (`x.len().div_ceil(block)`).
    #[must_use]
    pub const fn nblk(&self) -> usize {
        self.nblk
    }
}

/// Quantizes `x` into a reusable [`QActBlk`] buffer without reallocating when capacity is sufficient.
pub fn quantize_act_blk_into(x: &[f32], block: usize, dst: &mut QActBlk) {
    assert!(block > 0, "quantize_act_blk: block must be non-zero");
    assert!(block <= (i32::MAX / 128) as usize, "quantize_act_blk: block ({block}) exceeds maximum safe i32 sum bound");
    let nblk = x.len().div_ceil(block);
    let q_len = nblk.checked_mul(block).expect("quantize_act_blk: nblk*block overflow");
    dst.q.clear();
    dst.q.resize(q_len, 0);
    dst.s.resize(nblk, 0.0);
    dst.sum.resize(nblk, 0);
    dst.k = x.len();
    dst.block = block;
    dst.nblk = nblk;
    for j in 0..nblk {
        let k0 = j * block;
        let k1 = (k0 + block).min(x.len());
        let xb = &x[k0..k1];
        let m = xb.iter().fold(0f32, |acc, &v| acc.max(v.abs()));
        let sc = if m > 0.0 { m / 127.0 } else { 1.0 };
        let inv = 1.0 / sc;
        let mut t = 0i32;
        for (d, &v) in dst.q[k0..k1].iter_mut().zip(xb) {
            let r = (v * inv).round().clamp(-127.0, 127.0) as i32;
            *d = r as i8;
            t += r;
        }
        dst.s[j] = sc;
        dst.sum[j] = t;
    }
}

/// Quantizes `x` into per-block symmetric int8 activations (`[-127, 127]`), computing per-block
/// scale `m / 127.0` (or `1.0` when `m == 0.0`) and exact `i32` element sum.
pub fn quantize_act_blk(x: &[f32], block: usize) -> QActBlk {
    let mut dst = QActBlk::new();
    quantize_act_blk_into(x, block, &mut dst);
    dst
}

// --------------------------------------------------------------------------- runtime feature cache

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_neon() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_dotprod() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_vnni_vl() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512f() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avx512f")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
}

// --------------------------------------------------------------------------- chunk driver & scalar

fn for_each_row_chunk(out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = out.len();
    if n == 0 {
        return;
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let threads = rayon::current_num_threads();
        if threads > 1 {
            let chunk = n.div_ceil(threads * 4).next_multiple_of(4).clamp(16, 64);
            if n > chunk.max(32) {
                use rayon::prelude::*;
                out.par_chunks_mut(chunk).enumerate().for_each(|(ci, ys)| f(ci * chunk, ys));
                return;
            }
        }
    }
    for (ci, ys) in out.chunks_mut(64).enumerate() {
        f(ci * 64, ys);
    }
}

/// Exact unsigned `u8` x signed `i8` -> `i64` dot product over `q.len() == x.len()`.
/// Accumulates in `i64` so arbitrary large `block` sizes cannot overflow, while converting identically
/// to `f32` for `block == 32` (`|sum| <= 1_044_480 < 2^24`).
#[inline]
fn dot_u8i8_scalar(q: &[u8], x: &[i8]) -> i64 {
    let mut sum = 0i64;
    for (&qv, &xv) in q.iter().zip(x) {
        sum += qv as i64 * xv as i64;
    }
    sum
}

/// Exact 4-bit packed (low nibble first) `u4` x signed `i8` -> `i64` dot product over `kn` elements.
#[inline]
fn dot_u4i8_scalar(q: &[u8], x: &[i8], kn: usize) -> i64 {
    let mut sum = 0i64;
    let pairs = kn / 2;
    for i in 0..pairs {
        let byte = q[i];
        sum += (byte & 0x0f) as i64 * x[2 * i] as i64;
        sum += (byte >> 4) as i64 * x[2 * i + 1] as i64;
    }
    if !kn.is_multiple_of(2) {
        sum += (q[pairs] & 0x0f) as i64 * x[2 * pairs] as i64;
    }
    sum
}

#[inline]
fn dot_u8f32_scalar(q: &[u8], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (qc, xc) = (q.chunks_exact(8), x.chunks_exact(8));
    let (qr, xr) = (qc.remainder(), xc.remainder());
    for (qb, xb) in qc.zip(xc) {
        for t in 0..8 {
            acc[t] += qb[t] as f32 * xb[t];
        }
    }
    for (&qv, &xv) in qr.iter().zip(xr) {
        acc[0] += qv as f32 * xv;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

#[inline]
fn dot_u4f32_scalar(q: &[u8], x: &[f32], kn: usize) -> f32 {
    let mut acc = [0f32; 8];
    let full = kn / 8;
    for i in 0..full {
        let bb = &q[i * 4..i * 4 + 4];
        let xx = &x[i * 8..i * 8 + 8];
        for t in 0..4 {
            acc[2 * t] += (bb[t] & 0x0f) as f32 * xx[2 * t];
            acc[2 * t + 1] += (bb[t] >> 4) as f32 * xx[2 * t + 1];
        }
    }
    for i in full * 8..kn {
        let byte = q[i / 2];
        let nib = if i.is_multiple_of(2) { byte & 0x0f } else { byte >> 4 };
        acc[0] += nib as f32 * x[i];
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

#[inline]
fn validate_q_common(
    name: &str,
    b_len: usize,
    s_len: usize,
    z: Option<&[f32]>,
    k: usize,
    n: usize,
    block: usize,
    blob: usize,
    out_len: usize,
) -> usize {
    assert!(block > 0, "{name}: block must be non-zero");
    let nblk = k.div_ceil(block);
    assert!(n.checked_mul(nblk).is_some(), "{name}: n*nblk overflow");
    let n_nblk = n * nblk;
    assert_eq!(Some(b_len), n_nblk.checked_mul(blob), "{name}: b length mismatch or overflow");
    assert_eq!(s_len, n_nblk, "{name}: s length mismatch");
    if let Some(zp) = z {
        assert_eq!(zp.len(), n_nblk, "{name}: z length mismatch");
    }
    assert_eq!(out_len, n, "{name}: out length mismatch");
    nblk
}

#[inline]
fn validate_act(name: &str, act: &QActBlk, k: usize, block: usize, nblk: usize) {
    assert_eq!(act.k, k, "{name}: act length mismatch");
    assert_eq!(act.block, block, "{name}: act.block mismatch");
    assert_eq!(act.nblk, nblk, "{name}: act.nblk mismatch");
    assert_eq!(Some(act.q.len()), nblk.checked_mul(block), "{name}: act.q length mismatch or overflow");
    assert_eq!(act.s.len(), nblk, "{name}: act.s length mismatch");
    assert_eq!(act.sum.len(), nblk, "{name}: act.sum length mismatch");
}

#[inline]
fn zp_at(z: Option<&[f32]>, idx: usize, sym_zp: f32) -> f32 {
    match z {
        None => sym_zp,
        Some(zv) => zv[idx],
    }
}

// --------------------------------------------------------------------------- scalar chunk kernels

fn chunk_q8_i8_scalar(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    block: usize,
    nblk: usize,
    act: &QActBlk,
    o0: usize,
    ys: &mut [f32],
) {
    let row_b = nblk * block;
    let mut r = 0;
    while r + 4 <= ys.len() {
        let o = o0 + r;
        let b0 = &b[o * row_b..(o + 1) * row_b];
        let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
        let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
        let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
        let s0 = &s[o * nblk..(o + 1) * nblk];
        let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
        let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
        let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
        let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let xq = &act.q[k0..k0 + kn];
            let d0 = dot_u8i8_scalar(&b0[k0..k0 + kn], xq);
            let d1 = dot_u8i8_scalar(&b1[k0..k0 + kn], xq);
            let d2 = dot_u8i8_scalar(&b2[k0..k0 + kn], xq);
            let d3 = dot_u8i8_scalar(&b3[k0..k0 + kn], xq);
            let act_s = act.s[j];
            let act_sum_f = act.sum[j] as f32;
            let zp0 = zp_at(z, o * nblk + j, 128.0);
            let zp1 = zp_at(z, (o + 1) * nblk + j, 128.0);
            let zp2 = zp_at(z, (o + 2) * nblk + j, 128.0);
            let zp3 = zp_at(z, (o + 3) * nblk + j, 128.0);
            t0 += s0[j] * act_s * (d0 as f32 - zp0 * act_sum_f);
            t1 += s1[j] * act_s * (d1 as f32 - zp1 * act_sum_f);
            t2 += s2[j] * act_s * (d2 as f32 - zp2 * act_sum_f);
            t3 += s3[j] * act_s * (d3 as f32 - zp3 * act_sum_f);
        }
        ys[r] = t0;
        ys[r + 1] = t1;
        ys[r + 2] = t2;
        ys[r + 3] = t3;
        r += 4;
    }
    while r < ys.len() {
        let o = o0 + r;
        let br = &b[o * row_b..(o + 1) * row_b];
        let sr = &s[o * nblk..(o + 1) * nblk];
        let mut tot = 0f32;
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let d = dot_u8i8_scalar(&br[k0..k0 + kn], &act.q[k0..k0 + kn]);
            let zp = zp_at(z, o * nblk + j, 128.0);
            tot += sr[j] * act.s[j] * (d as f32 - zp * act.sum[j] as f32);
        }
        ys[r] = tot;
        r += 1;
    }
}

fn chunk_q4_i8_scalar(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    block: usize,
    nblk: usize,
    act: &QActBlk,
    o0: usize,
    ys: &mut [f32],
) {
    let blob = block / 2;
    let row_b = nblk * blob;
    let mut r = 0;
    while r + 4 <= ys.len() {
        let o = o0 + r;
        let b0 = &b[o * row_b..(o + 1) * row_b];
        let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
        let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
        let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
        let s0 = &s[o * nblk..(o + 1) * nblk];
        let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
        let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
        let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
        let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let xq = &act.q[k0..k0 + kn];
            let bo = j * blob;
            let d0 = dot_u4i8_scalar(&b0[bo..bo + blob], xq, kn);
            let d1 = dot_u4i8_scalar(&b1[bo..bo + blob], xq, kn);
            let d2 = dot_u4i8_scalar(&b2[bo..bo + blob], xq, kn);
            let d3 = dot_u4i8_scalar(&b3[bo..bo + blob], xq, kn);
            let act_s = act.s[j];
            let act_sum_f = act.sum[j] as f32;
            let zp0 = zp_at(z, o * nblk + j, 8.0);
            let zp1 = zp_at(z, (o + 1) * nblk + j, 8.0);
            let zp2 = zp_at(z, (o + 2) * nblk + j, 8.0);
            let zp3 = zp_at(z, (o + 3) * nblk + j, 8.0);
            t0 += s0[j] * act_s * (d0 as f32 - zp0 * act_sum_f);
            t1 += s1[j] * act_s * (d1 as f32 - zp1 * act_sum_f);
            t2 += s2[j] * act_s * (d2 as f32 - zp2 * act_sum_f);
            t3 += s3[j] * act_s * (d3 as f32 - zp3 * act_sum_f);
        }
        ys[r] = t0;
        ys[r + 1] = t1;
        ys[r + 2] = t2;
        ys[r + 3] = t3;
        r += 4;
    }
    while r < ys.len() {
        let o = o0 + r;
        let br = &b[o * row_b..(o + 1) * row_b];
        let sr = &s[o * nblk..(o + 1) * nblk];
        let mut tot = 0f32;
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let bo = j * blob;
            let d = dot_u4i8_scalar(&br[bo..bo + blob], &act.q[k0..k0 + kn], kn);
            let zp = zp_at(z, o * nblk + j, 8.0);
            tot += sr[j] * act.s[j] * (d as f32 - zp * act.sum[j] as f32);
        }
        ys[r] = tot;
        r += 1;
    }
}

fn chunk_q8_f32_scalar(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    block: usize,
    nblk: usize,
    x: &[f32],
    xs: &[f32],
    o0: usize,
    ys: &mut [f32],
) {
    let row_b = nblk * block;
    let mut r = 0;
    while r + 4 <= ys.len() {
        let o = o0 + r;
        let b0 = &b[o * row_b..(o + 1) * row_b];
        let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
        let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
        let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
        let s0 = &s[o * nblk..(o + 1) * nblk];
        let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
        let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
        let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
        let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let xb = &x[k0..k0 + kn];
            let d0 = dot_u8f32_scalar(&b0[k0..k0 + kn], xb);
            let d1 = dot_u8f32_scalar(&b1[k0..k0 + kn], xb);
            let d2 = dot_u8f32_scalar(&b2[k0..k0 + kn], xb);
            let d3 = dot_u8f32_scalar(&b3[k0..k0 + kn], xb);
            let xsj = xs[j];
            t0 += s0[j] * (d0 - zp_at(z, o * nblk + j, 128.0) * xsj);
            t1 += s1[j] * (d1 - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
            t2 += s2[j] * (d2 - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
            t3 += s3[j] * (d3 - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
        }
        ys[r] = t0;
        ys[r + 1] = t1;
        ys[r + 2] = t2;
        ys[r + 3] = t3;
        r += 4;
    }
    while r < ys.len() {
        let o = o0 + r;
        let br = &b[o * row_b..(o + 1) * row_b];
        let sr = &s[o * nblk..(o + 1) * nblk];
        let mut tot = 0f32;
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let d = dot_u8f32_scalar(&br[k0..k0 + kn], &x[k0..k0 + kn]);
            tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
        }
        ys[r] = tot;
        r += 1;
    }
}

fn chunk_q4_f32_scalar(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    block: usize,
    nblk: usize,
    x: &[f32],
    xs: &[f32],
    o0: usize,
    ys: &mut [f32],
) {
    let blob = block / 2;
    let row_b = nblk * blob;
    let mut r = 0;
    while r + 4 <= ys.len() {
        let o = o0 + r;
        let b0 = &b[o * row_b..(o + 1) * row_b];
        let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
        let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
        let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
        let s0 = &s[o * nblk..(o + 1) * nblk];
        let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
        let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
        let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
        let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let xb = &x[k0..k0 + kn];
            let bo = j * blob;
            let d0 = dot_u4f32_scalar(&b0[bo..bo + blob], xb, kn);
            let d1 = dot_u4f32_scalar(&b1[bo..bo + blob], xb, kn);
            let d2 = dot_u4f32_scalar(&b2[bo..bo + blob], xb, kn);
            let d3 = dot_u4f32_scalar(&b3[bo..bo + blob], xb, kn);
            let xsj = xs[j];
            t0 += s0[j] * (d0 - zp_at(z, o * nblk + j, 8.0) * xsj);
            t1 += s1[j] * (d1 - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
            t2 += s2[j] * (d2 - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
            t3 += s3[j] * (d3 - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
        }
        ys[r] = t0;
        ys[r + 1] = t1;
        ys[r + 2] = t2;
        ys[r + 3] = t3;
        r += 4;
    }
    while r < ys.len() {
        let o = o0 + r;
        let br = &b[o * row_b..(o + 1) * row_b];
        let sr = &s[o * nblk..(o + 1) * nblk];
        let mut tot = 0f32;
        for j in 0..nblk {
            let k0 = j * block;
            let kn = (k - k0).min(block);
            let bo = j * blob;
            let d = dot_u4f32_scalar(&br[bo..bo + blob], &x[k0..k0 + kn], kn);
            tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
        }
        ys[r] = tot;
        r += 1;
    }
}

// --------------------------------------------------------------------------- aarch64 NEON / dotprod

#[cfg(target_arch = "aarch64")]
mod aarch64_impl {
    use super::{QActBlk, dot_u4f32_scalar, dot_u4i8_scalar, dot_u8f32_scalar, dot_u8i8_scalar, zp_at};
    use std::arch::aarch64::*;

    /// 4-row-simultaneous block-32 `u8 x i8` GEMV using ARMv8.2 `dotprod` (`vdotq_s32`).
    ///
    /// # Safety
    /// - CPU must support `dotprod`.
    /// - `b.len() >= (o0 + ys.len()) * nblk * 32`, `s.len() >= (o0 + ys.len()) * nblk`,
    ///   `z.is_none_or(|zv| zv.len() >= (o0 + ys.len()) * nblk)`,
    ///   `act.q.len() >= nblk * 32`, `act.s.len() >= nblk`, `act.sum.len() >= nblk`,
    ///   and `nblk == k.div_ceil(32)`.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn chunk_q8_i8_blk32_dotprod(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let x80 = vdupq_n_u8(0x80);
        let zero = vdupq_n_s32(0);

        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);

            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `j < full_blks <= nblk`, so `off + 32 <= nblk * 32` is in-bounds for
                // `act.q` and all four rows `b0..b3`.
                let (x0, x1, q00, q01, q10, q11, q20, q21, q30, q31) = unsafe {
                    let xp = act.q.as_ptr().add(off);
                    let p0 = b0.as_ptr().add(off);
                    let p1 = b1.as_ptr().add(off);
                    let p2 = b2.as_ptr().add(off);
                    let p3 = b3.as_ptr().add(off);
                    (
                        vld1q_s8(xp),
                        vld1q_s8(xp.add(16)),
                        vld1q_u8(p0),
                        vld1q_u8(p0.add(16)),
                        vld1q_u8(p1),
                        vld1q_u8(p1.add(16)),
                        vld1q_u8(p2),
                        vld1q_u8(p2.add(16)),
                        vld1q_u8(p3),
                        vld1q_u8(p3.add(16)),
                    )
                };
                let a0 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(veorq_u8(q00, x80)), x0),
                    vreinterpretq_s8_u8(veorq_u8(q01, x80)),
                    x1,
                );
                let a1 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(veorq_u8(q10, x80)), x0),
                    vreinterpretq_s8_u8(veorq_u8(q11, x80)),
                    x1,
                );
                let a2 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(veorq_u8(q20, x80)), x0),
                    vreinterpretq_s8_u8(veorq_u8(q21, x80)),
                    x1,
                );
                let a3 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(veorq_u8(q30, x80)), x0),
                    vreinterpretq_s8_u8(veorq_u8(q31, x80)),
                    x1,
                );
                let ds4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let ds0 = vgetq_lane_s32::<0>(ds4);
                let ds1 = vgetq_lane_s32::<1>(ds4);
                let ds2 = vgetq_lane_s32::<2>(ds4);
                let ds3 = vgetq_lane_s32::<3>(ds4);

                let act_s = act.s[j];
                match z {
                    None => {
                        t0 += s0[j] * act_s * (ds0 as f32);
                        t1 += s1[j] * act_s * (ds1 as f32);
                        t2 += s2[j] * act_s * (ds2 as f32);
                        t3 += s3[j] * act_s * (ds3 as f32);
                    }
                    Some(zv) => {
                        let act_sum = act.sum[j];
                        let act_sum_f = act_sum as f32;
                        let shift = act_sum << 7;
                        t0 += s0[j] * act_s * ((ds0 + shift) as f32 - zv[o * nblk + j] * act_sum_f);
                        t1 += s1[j] * act_s * ((ds1 + shift) as f32 - zv[(o + 1) * nblk + j] * act_sum_f);
                        t2 += s2[j] * act_s * ((ds2 + shift) as f32 - zv[(o + 2) * nblk + j] * act_sum_f);
                        t3 += s3[j] * act_s * ((ds3 + shift) as f32 - zv[(o + 3) * nblk + j] * act_sum_f);
                    }
                }
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xq = &act.q[off..off + tail_kn];
                let d0 = dot_u8i8_scalar(&b0[off..off + tail_kn], xq);
                let d1 = dot_u8i8_scalar(&b1[off..off + tail_kn], xq);
                let d2 = dot_u8i8_scalar(&b2[off..off + tail_kn], xq);
                let d3 = dot_u8i8_scalar(&b3[off..off + tail_kn], xq);
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 128.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 128.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 128.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 128.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= nblk * 32` is in-bounds for `act.q` and `br`.
                let (x0, x1, q0, q1) = unsafe {
                    let xp = act.q.as_ptr().add(off);
                    let qp = br.as_ptr().add(off);
                    (vld1q_s8(xp), vld1q_s8(xp.add(16)), vld1q_u8(qp), vld1q_u8(qp.add(16)))
                };
                let acc = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(veorq_u8(q0, x80)), x0),
                    vreinterpretq_s8_u8(veorq_u8(q1, x80)),
                    x1,
                );
                let ds = vaddvq_s32(acc);
                let act_s = act.s[j];
                match z {
                    None => tot += sr[j] * act_s * (ds as f32),
                    Some(zv) => {
                        let act_sum = act.sum[j];
                        tot += sr[j] * act_s * ((ds + (act_sum << 7)) as f32 - zv[o * nblk + j] * act_sum as f32);
                    }
                }
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8i8_scalar(&br[off..off + tail_kn], &act.q[off..off + tail_kn]);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 128.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous block-32 `u4 x i8` GEMV using ARMv8.2 `dotprod` (`vdotq_s32`).
    ///
    /// # Safety
    /// - CPU must support `dotprod`.
    /// - `b.len() >= (o0 + ys.len()) * nblk * 16`, `s.len() >= (o0 + ys.len()) * nblk`,
    ///   `z.is_none_or(|zv| zv.len() >= (o0 + ys.len()) * nblk)`,
    ///   `act.q.len() >= nblk * 32`, `act.s.len() >= nblk`, `act.sum.len() >= nblk`,
    ///   and `nblk == k.div_ceil(32)`.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn chunk_q4_i8_blk32_dotprod(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let mask = vdupq_n_u8(0x0f);
        let zero = vdupq_n_s32(0);

        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);

            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `j < full_blks <= nblk`, so `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x0, x1, r0, r1, r2, r3) = unsafe {
                    let xp = act.q.as_ptr().add(xoff);
                    (
                        vld1q_s8(xp),
                        vld1q_s8(xp.add(16)),
                        vld1q_u8(b0.as_ptr().add(boff)),
                        vld1q_u8(b1.as_ptr().add(boff)),
                        vld1q_u8(b2.as_ptr().add(boff)),
                        vld1q_u8(b3.as_ptr().add(boff)),
                    )
                };
                // Deinterleave `x` once for all 4 rows so low/high nibbles dot without per-row zips.
                let x_even = vuzp1q_s8(x0, x1);
                let x_odd = vuzp2q_s8(x0, x1);
                let a0 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r0, mask)), x_even),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0)),
                    x_odd,
                );
                let a1 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r1, mask)), x_even),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1)),
                    x_odd,
                );
                let a2 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r2, mask)), x_even),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(r2)),
                    x_odd,
                );
                let a3 = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r3, mask)), x_even),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(r3)),
                    x_odd,
                );
                let d4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let d0 = vgetq_lane_s32::<0>(d4);
                let d1 = vgetq_lane_s32::<1>(d4);
                let d2 = vgetq_lane_s32::<2>(d4);
                let d3 = vgetq_lane_s32::<3>(d4);

                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xq = &act.q[xoff..xoff + tail_kn];
                let d0 = dot_u4i8_scalar(&b0[boff..boff + 16], xq, tail_kn);
                let d1 = dot_u4i8_scalar(&b1[boff..boff + 16], xq, tail_kn);
                let d2 = dot_u4i8_scalar(&b2[boff..boff + 16], xq, tail_kn);
                let d3 = dot_u4i8_scalar(&b3[boff..boff + 16], xq, tail_kn);
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `j < full_blks <= nblk`, so `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x0, x1, raw) = unsafe {
                    let xp = act.q.as_ptr().add(xoff);
                    (vld1q_s8(xp), vld1q_s8(xp.add(16)), vld1q_u8(br.as_ptr().add(boff)))
                };
                let x_even = vuzp1q_s8(x0, x1);
                let x_odd = vuzp2q_s8(x0, x1);
                let acc = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(raw, mask)), x_even),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)),
                    x_odd,
                );
                let d = vaddvq_s32(acc);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4i8_scalar(&br[boff..boff + 16], &act.q[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn dot_u8_32_neon(ql: uint8x16_t, qh: uint8x16_t, xv: &[float32x4_t; 8]) -> f32 {
        let ql_lo = vmovl_u8(vget_low_u8(ql));
        let ql_hi = vmovl_high_u8(ql);
        let qh_lo = vmovl_u8(vget_low_u8(qh));
        let qh_hi = vmovl_high_u8(qh);
        let mut a0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(ql_lo))), xv[0]);
        let mut a1 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(ql_lo)), xv[1]);
        a0 = vfmaq_f32(a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(ql_hi))), xv[2]);
        a1 = vfmaq_f32(a1, vcvtq_f32_u32(vmovl_high_u16(ql_hi)), xv[3]);
        a0 = vfmaq_f32(a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qh_lo))), xv[4]);
        a1 = vfmaq_f32(a1, vcvtq_f32_u32(vmovl_high_u16(qh_lo)), xv[5]);
        a0 = vfmaq_f32(a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qh_hi))), xv[6]);
        a1 = vfmaq_f32(a1, vcvtq_f32_u32(vmovl_high_u16(qh_hi)), xv[7]);
        vaddvq_f32(vaddq_f32(a0, a1))
    }

    /// 4-row-simultaneous block-32 `u8 x f32` GEMV using ARM64 NEON.
    ///
    /// # Safety
    /// - CPU must support `neon`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "neon")]
    pub unsafe fn chunk_q8_f32_blk32_neon(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `j < full_blks`, so `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let (xv, q00, q01, q10, q11, q20, q21, q30, q31) = unsafe {
                    let xp = x.as_ptr().add(off);
                    let xv = [
                        vld1q_f32(xp),
                        vld1q_f32(xp.add(4)),
                        vld1q_f32(xp.add(8)),
                        vld1q_f32(xp.add(12)),
                        vld1q_f32(xp.add(16)),
                        vld1q_f32(xp.add(20)),
                        vld1q_f32(xp.add(24)),
                        vld1q_f32(xp.add(28)),
                    ];
                    let p0 = b0.as_ptr().add(off);
                    let p1 = b1.as_ptr().add(off);
                    let p2 = b2.as_ptr().add(off);
                    let p3 = b3.as_ptr().add(off);
                    (
                        xv,
                        vld1q_u8(p0),
                        vld1q_u8(p0.add(16)),
                        vld1q_u8(p1),
                        vld1q_u8(p1.add(16)),
                        vld1q_u8(p2),
                        vld1q_u8(p2.add(16)),
                        vld1q_u8(p3),
                        vld1q_u8(p3.add(16)),
                    )
                };
                let xsj = xs[j];
                t0 += s0[j] * (dot_u8_32_neon(q00, q01, &xv) - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 += s1[j] * (dot_u8_32_neon(q10, q11, &xv) - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 += s2[j] * (dot_u8_32_neon(q20, q21, &xv) - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 += s3[j] * (dot_u8_32_neon(q30, q31, &xv) - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xb = &x[off..off + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u8f32_scalar(&b0[off..off + tail_kn], xb) - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 +=
                    s1[j] * (dot_u8f32_scalar(&b1[off..off + tail_kn], xb) - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 +=
                    s2[j] * (dot_u8f32_scalar(&b2[off..off + tail_kn], xb) - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 +=
                    s3[j] * (dot_u8f32_scalar(&b3[off..off + tail_kn], xb) - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let (xv, ql, qh) = unsafe {
                    let xp = x.as_ptr().add(off);
                    let qp = br.as_ptr().add(off);
                    (
                        [
                            vld1q_f32(xp),
                            vld1q_f32(xp.add(4)),
                            vld1q_f32(xp.add(8)),
                            vld1q_f32(xp.add(12)),
                            vld1q_f32(xp.add(16)),
                            vld1q_f32(xp.add(20)),
                            vld1q_f32(xp.add(24)),
                            vld1q_f32(xp.add(28)),
                        ],
                        vld1q_u8(qp),
                        vld1q_u8(qp.add(16)),
                    )
                };
                tot += sr[j] * (dot_u8_32_neon(ql, qh, &xv) - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8f32_scalar(&br[off..off + tail_kn], &x[off..off + tail_kn]);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous block-32 `u4 x f32` GEMV using ARM64 NEON.
    ///
    /// # Safety
    /// - CPU must support `neon`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "neon")]
    pub unsafe fn chunk_q4_f32_blk32_neon(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let mask = vdupq_n_u8(0x0f);
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `j < full_blks`, so `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (xe, xo, r0, r1, r2, r3) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    let (v0, v1) = (vld1q_f32(xp), vld1q_f32(xp.add(4)));
                    let (v2, v3) = (vld1q_f32(xp.add(8)), vld1q_f32(xp.add(12)));
                    let (v4, v5) = (vld1q_f32(xp.add(16)), vld1q_f32(xp.add(20)));
                    let (v6, v7) = (vld1q_f32(xp.add(24)), vld1q_f32(xp.add(28)));
                    let xe = [vuzp1q_f32(v0, v1), vuzp1q_f32(v2, v3), vuzp1q_f32(v4, v5), vuzp1q_f32(v6, v7)];
                    let xo = [vuzp2q_f32(v0, v1), vuzp2q_f32(v2, v3), vuzp2q_f32(v4, v5), vuzp2q_f32(v6, v7)];
                    (
                        xe,
                        xo,
                        vld1q_u8(b0.as_ptr().add(boff)),
                        vld1q_u8(b1.as_ptr().add(boff)),
                        vld1q_u8(b2.as_ptr().add(boff)),
                        vld1q_u8(b3.as_ptr().add(boff)),
                    )
                };
                let x_eo = [xe[0], xe[1], xe[2], xe[3], xo[0], xo[1], xo[2], xo[3]];
                let xsj = xs[j];
                t0 += s0[j]
                    * (dot_u8_32_neon(vandq_u8(r0, mask), vshrq_n_u8::<4>(r0), &x_eo)
                        - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 += s1[j]
                    * (dot_u8_32_neon(vandq_u8(r1, mask), vshrq_n_u8::<4>(r1), &x_eo)
                        - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 += s2[j]
                    * (dot_u8_32_neon(vandq_u8(r2, mask), vshrq_n_u8::<4>(r2), &x_eo)
                        - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 += s3[j]
                    * (dot_u8_32_neon(vandq_u8(r3, mask), vshrq_n_u8::<4>(r3), &x_eo)
                        - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xb = &x[xoff..xoff + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u4f32_scalar(&b0[boff..boff + 16], xb, tail_kn) - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 += s1[j]
                    * (dot_u4f32_scalar(&b1[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 += s2[j]
                    * (dot_u4f32_scalar(&b2[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 += s3[j]
                    * (dot_u4f32_scalar(&b3[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (x_eo, raw) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    let (v0, v1) = (vld1q_f32(xp), vld1q_f32(xp.add(4)));
                    let (v2, v3) = (vld1q_f32(xp.add(8)), vld1q_f32(xp.add(12)));
                    let (v4, v5) = (vld1q_f32(xp.add(16)), vld1q_f32(xp.add(20)));
                    let (v6, v7) = (vld1q_f32(xp.add(24)), vld1q_f32(xp.add(28)));
                    (
                        [
                            vuzp1q_f32(v0, v1),
                            vuzp1q_f32(v2, v3),
                            vuzp1q_f32(v4, v5),
                            vuzp1q_f32(v6, v7),
                            vuzp2q_f32(v0, v1),
                            vuzp2q_f32(v2, v3),
                            vuzp2q_f32(v4, v5),
                            vuzp2q_f32(v6, v7),
                        ],
                        vld1q_u8(br.as_ptr().add(boff)),
                    )
                };
                let d = dot_u8_32_neon(vandq_u8(raw, mask), vshrq_n_u8::<4>(raw), &x_eo);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4f32_scalar(&br[boff..boff + 16], &x[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous dense f32 GEMV using ARM64 NEON.
    ///
    /// # Safety
    /// - CPU must support `neon`.
    /// - `w.len() >= (o0 + ys.len()) * k` and `x.len() >= k`.
    #[target_feature(enable = "neon")]
    pub unsafe fn chunk_f32_neon(w: &[f32], x: &[f32], k: usize, o0: usize, ys: &mut [f32]) {
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let w0 = &w[o * k..(o + 1) * k];
            let w1 = &w[(o + 1) * k..(o + 2) * k];
            let w2 = &w[(o + 2) * k..(o + 3) * k];
            let w3 = &w[(o + 3) * k..(o + 4) * k];
            let z = vdupq_n_f32(0.0);
            let (mut a00, mut a01) = (z, z);
            let (mut a10, mut a11) = (z, z);
            let (mut a20, mut a21) = (z, z);
            let (mut a30, mut a31) = (z, z);
            let mut i = 0;
            while i + 8 <= k {
                // SAFETY: `i + 8 <= k`, in-bounds for `x` and `w0..w3`.
                unsafe {
                    let xp = x.as_ptr().add(i);
                    let xv0 = vld1q_f32(xp);
                    let xv1 = vld1q_f32(xp.add(4));
                    a00 = vfmaq_f32(a00, vld1q_f32(w0.as_ptr().add(i)), xv0);
                    a01 = vfmaq_f32(a01, vld1q_f32(w0.as_ptr().add(i + 4)), xv1);
                    a10 = vfmaq_f32(a10, vld1q_f32(w1.as_ptr().add(i)), xv0);
                    a11 = vfmaq_f32(a11, vld1q_f32(w1.as_ptr().add(i + 4)), xv1);
                    a20 = vfmaq_f32(a20, vld1q_f32(w2.as_ptr().add(i)), xv0);
                    a21 = vfmaq_f32(a21, vld1q_f32(w2.as_ptr().add(i + 4)), xv1);
                    a30 = vfmaq_f32(a30, vld1q_f32(w3.as_ptr().add(i)), xv0);
                    a31 = vfmaq_f32(a31, vld1q_f32(w3.as_ptr().add(i + 4)), xv1);
                }
                i += 8;
            }
            if i + 4 <= k {
                // SAFETY: `i + 4 <= k`, in-bounds for `x` and `w0..w3`.
                unsafe {
                    let xv0 = vld1q_f32(x.as_ptr().add(i));
                    a00 = vfmaq_f32(a00, vld1q_f32(w0.as_ptr().add(i)), xv0);
                    a10 = vfmaq_f32(a10, vld1q_f32(w1.as_ptr().add(i)), xv0);
                    a20 = vfmaq_f32(a20, vld1q_f32(w2.as_ptr().add(i)), xv0);
                    a30 = vfmaq_f32(a30, vld1q_f32(w3.as_ptr().add(i)), xv0);
                }
                i += 4;
            }
            let mut s0 = vaddvq_f32(vaddq_f32(a00, a01));
            let mut s1 = vaddvq_f32(vaddq_f32(a10, a11));
            let mut s2 = vaddvq_f32(vaddq_f32(a20, a21));
            let mut s3 = vaddvq_f32(vaddq_f32(a30, a31));
            while i < k {
                let xv = x[i];
                s0 += w0[i] * xv;
                s1 += w1[i] * xv;
                s2 += w2[i] * xv;
                s3 += w3[i] * xv;
                i += 1;
            }
            ys[r] = s0;
            ys[r + 1] = s1;
            ys[r + 2] = s2;
            ys[r + 3] = s3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let wr = &w[o * k..(o + 1) * k];
            let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut i = 0;
            while i + 8 <= k {
                // SAFETY: `i + 8 <= k`, in-bounds for `x` and `wr`.
                unsafe {
                    a0 = vfmaq_f32(a0, vld1q_f32(wr.as_ptr().add(i)), vld1q_f32(x.as_ptr().add(i)));
                    a1 = vfmaq_f32(a1, vld1q_f32(wr.as_ptr().add(i + 4)), vld1q_f32(x.as_ptr().add(i + 4)));
                }
                i += 8;
            }
            if i + 4 <= k {
                // SAFETY: `i + 4 <= k`, in-bounds for `x` and `wr`.
                unsafe {
                    a0 = vfmaq_f32(a0, vld1q_f32(wr.as_ptr().add(i)), vld1q_f32(x.as_ptr().add(i)));
                }
                i += 4;
            }
            let mut sum = vaddvq_f32(vaddq_f32(a0, a1));
            while i < k {
                sum += wr[i] * x[i];
                i += 1;
            }
            ys[r] = sum;
            r += 1;
        }
    }
}

// --------------------------------------------------------------------------- x86_64 AVX-512 / AVX2

#[cfg(target_arch = "x86_64")]
mod x86_impl {
    use super::{QActBlk, dot_u4f32_scalar, dot_u4i8_scalar, dot_u8f32_scalar, dot_u8i8_scalar, zp_at};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum256_i32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0b01_00_11_10>(s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s1)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum256_f32(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(s4, s4);
        let s2 = _mm_add_ps(s4, shuf);
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
        _mm_cvtss_f32(s1)
    }

    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    #[inline]
    fn pair256_to_512(lo: __m256i, hi: __m256i) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum4x8_i32(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> (i32, i32, i32, i32) {
        let h01 = _mm256_hadd_epi32(v0, v1);
        let h23 = _mm256_hadd_epi32(v2, v3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256::<1>(h0123));
        (_mm_extract_epi32::<0>(s4), _mm_extract_epi32::<1>(s4), _mm_extract_epi32::<2>(s4), _mm_extract_epi32::<3>(s4))
    }

    /// 4-row-simultaneous block-32 `u8 x i8` GEMV using 512-bit AVX-512 VNNI (`_mm512_dpbusd_epi32`).
    /// Packs two rows `[q0|q1]` and `[q2|q3]` against `[xv|xv]` per ZMM op while preserving exact
    /// per-block scalar accumulation order.
    ///
    /// # Safety
    /// - CPU must support `avx512f`, `avx512vnni`, `avx512vl`, and `avx2`.
    /// - `b`, `s`, `z`, `act` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx512f,avx512vnni,avx512vl,avx2")]
    pub unsafe fn chunk_q8_i8_blk32_vnni(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let zero512 = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `j < full_blks <= nblk`, so `off + 32 <= nblk * 32` is in-bounds.
                let (xv, q0, q1, q2, q3) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(off) as *const __m256i),
                        _mm256_loadu_si256(b0.as_ptr().add(off) as *const __m256i),
                        _mm256_loadu_si256(b1.as_ptr().add(off) as *const __m256i),
                        _mm256_loadu_si256(b2.as_ptr().add(off) as *const __m256i),
                        _mm256_loadu_si256(b3.as_ptr().add(off) as *const __m256i),
                    )
                };
                let xv512 = pair256_to_512(xv, xv);
                let p01 = _mm512_dpbusd_epi32(zero512, pair256_to_512(q0, q1), xv512);
                let p23 = _mm512_dpbusd_epi32(zero512, pair256_to_512(q2, q3), xv512);
                let (d0, d1, d2, d3) = hsum4x8_i32(
                    _mm512_castsi512_si256(p01),
                    _mm512_extracti64x4_epi64::<1>(p01),
                    _mm512_castsi512_si256(p23),
                    _mm512_extracti64x4_epi64::<1>(p23),
                );
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 128.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 128.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 128.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 128.0) * act_sum_f);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xq = &act.q[off..off + tail_kn];
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j]
                    * act_s
                    * (dot_u8i8_scalar(&b0[off..off + tail_kn], xq) as f32 - zp_at(z, o * nblk + j, 128.0) * act_sum_f);
                t1 += s1[j]
                    * act_s
                    * (dot_u8i8_scalar(&b1[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 1) * nblk + j, 128.0) * act_sum_f);
                t2 += s2[j]
                    * act_s
                    * (dot_u8i8_scalar(&b2[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 2) * nblk + j, 128.0) * act_sum_f);
                t3 += s3[j]
                    * act_s
                    * (dot_u8i8_scalar(&b3[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 3) * nblk + j, 128.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= nblk * 32` is in-bounds for `act.q` and `br`.
                let (xv, qv) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(off) as *const __m256i),
                        _mm256_loadu_si256(br.as_ptr().add(off) as *const __m256i),
                    )
                };
                let d = hsum256_i32(_mm256_dpbusd_epi32(zero256, qv, xv));
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 128.0) * act.sum[j] as f32);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8i8_scalar(&br[off..off + tail_kn], &act.q[off..off + tail_kn]);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 128.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous block-32 `u8 x i8` GEMV using exact AVX2 widening (`cvtepi8_epi16` + `madd_epi16`).
    ///
    /// # Safety
    /// - CPU must support `avx2`.
    /// - `b`, `s`, `z`, `act` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn chunk_q8_i8_blk32_avx2(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let sign_flip = _mm_set1_epi8(i8::MIN);
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `j < full_blks <= nblk`, so `off + 32 <= nblk * 32` is in-bounds.
                let (xl, xh, q0l, q0h, q1l, q1h, q2l, q2h, q3l, q3h) = unsafe {
                    let xp = act.q.as_ptr().add(off);
                    let p0 = b0.as_ptr().add(off);
                    let p1 = b1.as_ptr().add(off);
                    let p2 = b2.as_ptr().add(off);
                    let p3 = b3.as_ptr().add(off);
                    (
                        _mm_loadu_si128(xp as *const __m128i),
                        _mm_loadu_si128(xp.add(16) as *const __m128i),
                        _mm_loadu_si128(p0 as *const __m128i),
                        _mm_loadu_si128(p0.add(16) as *const __m128i),
                        _mm_loadu_si128(p1 as *const __m128i),
                        _mm_loadu_si128(p1.add(16) as *const __m128i),
                        _mm_loadu_si128(p2 as *const __m128i),
                        _mm_loadu_si128(p2.add(16) as *const __m128i),
                        _mm_loadu_si128(p3 as *const __m128i),
                        _mm_loadu_si128(p3.add(16) as *const __m128i),
                    )
                };
                let x_lo = _mm256_cvtepi8_epi16(xl);
                let x_hi = _mm256_cvtepi8_epi16(xh);
                let ds0 = hsum256_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q0l, sign_flip)), x_lo),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q0h, sign_flip)), x_hi),
                ));
                let ds1 = hsum256_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q1l, sign_flip)), x_lo),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q1h, sign_flip)), x_hi),
                ));
                let ds2 = hsum256_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q2l, sign_flip)), x_lo),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q2h, sign_flip)), x_hi),
                ));
                let ds3 = hsum256_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q3l, sign_flip)), x_lo),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(q3h, sign_flip)), x_hi),
                ));
                let act_s = act.s[j];
                match z {
                    None => {
                        t0 += s0[j] * act_s * (ds0 as f32);
                        t1 += s1[j] * act_s * (ds1 as f32);
                        t2 += s2[j] * act_s * (ds2 as f32);
                        t3 += s3[j] * act_s * (ds3 as f32);
                    }
                    Some(zv) => {
                        let act_sum = act.sum[j];
                        let act_sum_f = act_sum as f32;
                        let shift = act_sum << 7;
                        t0 += s0[j] * act_s * ((ds0 + shift) as f32 - zv[o * nblk + j] * act_sum_f);
                        t1 += s1[j] * act_s * ((ds1 + shift) as f32 - zv[(o + 1) * nblk + j] * act_sum_f);
                        t2 += s2[j] * act_s * ((ds2 + shift) as f32 - zv[(o + 2) * nblk + j] * act_sum_f);
                        t3 += s3[j] * act_s * ((ds3 + shift) as f32 - zv[(o + 3) * nblk + j] * act_sum_f);
                    }
                }
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xq = &act.q[off..off + tail_kn];
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j]
                    * act_s
                    * (dot_u8i8_scalar(&b0[off..off + tail_kn], xq) as f32 - zp_at(z, o * nblk + j, 128.0) * act_sum_f);
                t1 += s1[j]
                    * act_s
                    * (dot_u8i8_scalar(&b1[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 1) * nblk + j, 128.0) * act_sum_f);
                t2 += s2[j]
                    * act_s
                    * (dot_u8i8_scalar(&b2[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 2) * nblk + j, 128.0) * act_sum_f);
                t3 += s3[j]
                    * act_s
                    * (dot_u8i8_scalar(&b3[off..off + tail_kn], xq) as f32
                        - zp_at(z, (o + 3) * nblk + j, 128.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= nblk * 32` is in-bounds for `act.q` and `br`.
                let (xl, xh, ql, qh) = unsafe {
                    let xp = act.q.as_ptr().add(off);
                    let qp = br.as_ptr().add(off);
                    (
                        _mm_loadu_si128(xp as *const __m128i),
                        _mm_loadu_si128(xp.add(16) as *const __m128i),
                        _mm_loadu_si128(qp as *const __m128i),
                        _mm_loadu_si128(qp.add(16) as *const __m128i),
                    )
                };
                let ds = hsum256_i32(_mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(ql, sign_flip)), _mm256_cvtepi8_epi16(xl)),
                    _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_xor_si128(qh, sign_flip)), _mm256_cvtepi8_epi16(xh)),
                ));
                let act_s = act.s[j];
                match z {
                    None => tot += sr[j] * act_s * (ds as f32),
                    Some(zv) => {
                        let act_sum = act.sum[j];
                        tot += sr[j] * act_s * ((ds + (act_sum << 7)) as f32 - zv[o * nblk + j] * act_sum as f32);
                    }
                }
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8i8_scalar(&br[off..off + tail_kn], &act.q[off..off + tail_kn]);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 128.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn deinterleave_i8_32(x: __m256i, shuf: __m256i) -> __m256i {
        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(x, shuf))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn unpack_u4_32_eo(raw: __m128i, mask128: __m128i) -> __m256i {
        let lo = _mm_and_si128(raw, mask128);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask128);
        _mm256_set_m128i(hi, lo)
    }

    /// 4-row-simultaneous block-32 `u4 x i8` GEMV using 512-bit AVX-512 VNNI (`_mm512_dpbusd_epi32`).
    ///
    /// # Safety
    /// - CPU must support `avx512f`, `avx512vnni`, `avx512vl`, and `avx2`.
    /// - `b`, `s`, `z`, `act` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx512f,avx512vnni,avx512vl,avx2")]
    pub unsafe fn chunk_q4_i8_blk32_vnni(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let zero512 = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let mask128 = _mm_set1_epi8(0x0f);
        let shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        );
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `j < full_blks <= nblk`, so `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x_raw, r0, r1, r2, r3) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(xoff) as *const __m256i),
                        _mm_loadu_si128(b0.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b1.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b2.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b3.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let x_eo = deinterleave_i8_32(x_raw, shuf);
                let x_eo512 = pair256_to_512(x_eo, x_eo);
                let q01 = pair256_to_512(unpack_u4_32_eo(r0, mask128), unpack_u4_32_eo(r1, mask128));
                let q23 = pair256_to_512(unpack_u4_32_eo(r2, mask128), unpack_u4_32_eo(r3, mask128));
                let p01 = _mm512_dpbusd_epi32(zero512, q01, x_eo512);
                let p23 = _mm512_dpbusd_epi32(zero512, q23, x_eo512);
                let (d0, d1, d2, d3) = hsum4x8_i32(
                    _mm512_castsi512_si256(p01),
                    _mm512_extracti64x4_epi64::<1>(p01),
                    _mm512_castsi512_si256(p23),
                    _mm512_extracti64x4_epi64::<1>(p23),
                );
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xq = &act.q[xoff..xoff + tail_kn];
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j]
                    * act_s
                    * (dot_u4i8_scalar(&b0[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j]
                    * act_s
                    * (dot_u4i8_scalar(&b1[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j]
                    * act_s
                    * (dot_u4i8_scalar(&b2[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j]
                    * act_s
                    * (dot_u4i8_scalar(&b3[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x_raw, raw) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(xoff) as *const __m256i),
                        _mm_loadu_si128(br.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let x_eo = deinterleave_i8_32(x_raw, shuf);
                let d = hsum256_i32(_mm256_dpbusd_epi32(zero256, unpack_u4_32_eo(raw, mask128), x_eo));
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4i8_scalar(&br[boff..boff + 16], &act.q[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous block-32 `u4 x i8` GEMV using AVX2 (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`).
    /// Zero saturation: max pair product is `2 * 15 * 128 = 3840 << 32767`.
    ///
    /// # Safety
    /// - CPU must support `avx2`.
    /// - `b`, `s`, `z`, `act` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn chunk_q4_i8_blk32_avx2(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        act: &QActBlk,
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let ones16 = _mm256_set1_epi16(1);
        let mask128 = _mm_set1_epi8(0x0f);
        let shuf = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        );
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `j < full_blks <= nblk`, so `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x_raw, r0, r1, r2, r3) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(xoff) as *const __m256i),
                        _mm_loadu_si128(b0.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b1.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b2.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b3.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let x_eo = deinterleave_i8_32(x_raw, shuf);
                let d0 =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u4_32_eo(r0, mask128), x_eo), ones16));
                let d1 =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u4_32_eo(r1, mask128), x_eo), ones16));
                let d2 =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u4_32_eo(r2, mask128), x_eo), ones16));
                let d3 =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u4_32_eo(r3, mask128), x_eo), ones16));
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j] * act_s * (d0 as f32 - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j] * act_s * (d1 as f32 - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j] * act_s * (d2 as f32 - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j] * act_s * (d3 as f32 - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xq = &act.q[xoff..xoff + tail_kn];
                let act_s = act.s[j];
                let act_sum_f = act.sum[j] as f32;
                t0 += s0[j]
                    * act_s
                    * (dot_u4i8_scalar(&b0[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, o * nblk + j, 8.0) * act_sum_f);
                t1 += s1[j]
                    * act_s
                    * (dot_u4i8_scalar(&b1[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 1) * nblk + j, 8.0) * act_sum_f);
                t2 += s2[j]
                    * act_s
                    * (dot_u4i8_scalar(&b2[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 2) * nblk + j, 8.0) * act_sum_f);
                t3 += s3[j]
                    * act_s
                    * (dot_u4i8_scalar(&b3[boff..boff + 16], xq, tail_kn) as f32
                        - zp_at(z, (o + 3) * nblk + j, 8.0) * act_sum_f);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= act.q.len()` and `boff + 16 <= row_b`.
                let (x_raw, raw) = unsafe {
                    (
                        _mm256_loadu_si256(act.q.as_ptr().add(xoff) as *const __m256i),
                        _mm_loadu_si128(br.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let x_eo = deinterleave_i8_32(x_raw, shuf);
                let d =
                    hsum256_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u4_32_eo(raw, mask128), x_eo), ones16));
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4i8_scalar(&br[boff..boff + 16], &act.q[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * act.s[j] * (d as f32 - zp_at(z, o * nblk + j, 8.0) * act.sum[j] as f32);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous block-32 `u8 x f32` GEMV using AVX-512F.
    ///
    /// # Safety
    /// - CPU must support `avx512f`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn chunk_q8_f32_blk32_avx512f(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let (x0, x1, q00, q01, q10, q11, q20, q21, q30, q31) = unsafe {
                    let xp = x.as_ptr().add(off);
                    let p0 = b0.as_ptr().add(off);
                    let p1 = b1.as_ptr().add(off);
                    let p2 = b2.as_ptr().add(off);
                    let p3 = b3.as_ptr().add(off);
                    (
                        _mm512_loadu_ps(xp),
                        _mm512_loadu_ps(xp.add(16)),
                        _mm_loadu_si128(p0 as *const __m128i),
                        _mm_loadu_si128(p0.add(16) as *const __m128i),
                        _mm_loadu_si128(p1 as *const __m128i),
                        _mm_loadu_si128(p1.add(16) as *const __m128i),
                        _mm_loadu_si128(p2 as *const __m128i),
                        _mm_loadu_si128(p2.add(16) as *const __m128i),
                        _mm_loadu_si128(p3 as *const __m128i),
                        _mm_loadu_si128(p3.add(16) as *const __m128i),
                    )
                };
                let d0 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q01)),
                    x1,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q00)), x0),
                ));
                let d1 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q11)),
                    x1,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q10)), x0),
                ));
                let d2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q21)),
                    x1,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q20)), x0),
                ));
                let d3 = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q31)),
                    x1,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q30)), x0),
                ));
                let xsj = xs[j];
                t0 += s0[j] * (d0 - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 += s1[j] * (d1 - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 += s2[j] * (d2 - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 += s3[j] * (d3 - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xb = &x[off..off + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u8f32_scalar(&b0[off..off + tail_kn], xb) - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 +=
                    s1[j] * (dot_u8f32_scalar(&b1[off..off + tail_kn], xb) - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 +=
                    s2[j] * (dot_u8f32_scalar(&b2[off..off + tail_kn], xb) - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 +=
                    s3[j] * (dot_u8f32_scalar(&b3[off..off + tail_kn], xb) - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let (x0, x1, q0, q1) = unsafe {
                    let xp = x.as_ptr().add(off);
                    let qp = br.as_ptr().add(off);
                    (
                        _mm512_loadu_ps(xp),
                        _mm512_loadu_ps(xp.add(16)),
                        _mm_loadu_si128(qp as *const __m128i),
                        _mm_loadu_si128(qp.add(16) as *const __m128i),
                    )
                };
                let d = _mm512_reduce_add_ps(_mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q1)),
                    x1,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q0)), x0),
                ));
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8f32_scalar(&br[off..off + tail_kn], &x[off..off + tail_kn]);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// # Safety
    /// - CPU must support `avx2` and `fma`.
    /// - `p` must be readable for 32 bytes.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot_u8_32_avx2(p: *const u8, x0: __m256, x1: __m256, x2: __m256, x3: __m256) -> f32 {
        // SAFETY: caller guarantees `p..p+32` is readable.
        let (q0, q1, q2, q3) = unsafe {
            (
                _mm_loadl_epi64(p as *const __m128i),
                _mm_loadl_epi64(p.add(8) as *const __m128i),
                _mm_loadl_epi64(p.add(16) as *const __m128i),
                _mm_loadl_epi64(p.add(24) as *const __m128i),
            )
        };
        let a0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2)),
            x2,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), x0),
        );
        let a1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3)),
            x3,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), x1),
        );
        hsum256_f32(_mm256_add_ps(a0, a1))
    }

    /// 4-row-simultaneous block-32 `u8 x f32` GEMV using AVX2 + FMA.
    ///
    /// # Safety
    /// - CPU must support `avx2` and `fma`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn chunk_q8_f32_blk32_avx2(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 32;
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let (x0, x1, x2, x3) = unsafe {
                    let xp = x.as_ptr().add(off);
                    (
                        _mm256_loadu_ps(xp),
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_loadu_ps(xp.add(16)),
                        _mm256_loadu_ps(xp.add(24)),
                    )
                };
                // SAFETY: `off + 32 <= row_b` for each row slice `b0..b3`.
                let (d0, d1, d2, d3) = unsafe {
                    (
                        dot_u8_32_avx2(b0.as_ptr().add(off), x0, x1, x2, x3),
                        dot_u8_32_avx2(b1.as_ptr().add(off), x0, x1, x2, x3),
                        dot_u8_32_avx2(b2.as_ptr().add(off), x0, x1, x2, x3),
                        dot_u8_32_avx2(b3.as_ptr().add(off), x0, x1, x2, x3),
                    )
                };
                let xsj = xs[j];
                t0 += s0[j] * (d0 - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 += s1[j] * (d1 - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 += s2[j] * (d2 - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 += s3[j] * (d3 - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let xb = &x[off..off + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u8f32_scalar(&b0[off..off + tail_kn], xb) - zp_at(z, o * nblk + j, 128.0) * xsj);
                t1 +=
                    s1[j] * (dot_u8f32_scalar(&b1[off..off + tail_kn], xb) - zp_at(z, (o + 1) * nblk + j, 128.0) * xsj);
                t2 +=
                    s2[j] * (dot_u8f32_scalar(&b2[off..off + tail_kn], xb) - zp_at(z, (o + 2) * nblk + j, 128.0) * xsj);
                t3 +=
                    s3[j] * (dot_u8f32_scalar(&b3[off..off + tail_kn], xb) - zp_at(z, (o + 3) * nblk + j, 128.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let off = j * 32;
                // SAFETY: `off + 32 <= k == x.len()` and `off + 32 <= row_b`.
                let d = unsafe {
                    let xp = x.as_ptr().add(off);
                    dot_u8_32_avx2(
                        br.as_ptr().add(off),
                        _mm256_loadu_ps(xp),
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_loadu_ps(xp.add(16)),
                        _mm256_loadu_ps(xp.add(24)),
                    )
                };
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let off = j * 32;
                let d = dot_u8f32_scalar(&br[off..off + tail_kn], &x[off..off + tail_kn]);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 128.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn dot_u4_32_avx512f(raw: __m128i, mask128: __m128i, xe: __m512, xo: __m512) -> f32 {
        let lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask128)));
        let hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask128)));
        _mm512_reduce_add_ps(_mm512_fmadd_ps(hi, xo, _mm512_mul_ps(lo, xe)))
    }

    /// 4-row-simultaneous block-32 `u4 x f32` GEMV using AVX-512F.
    ///
    /// # Safety
    /// - CPU must support `avx512f`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn chunk_q4_f32_blk32_avx512f(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let mask128 = _mm_set1_epi8(0x0f);
        let idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (x0, x1, r0, r1, r2, r3) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    (
                        _mm512_loadu_ps(xp),
                        _mm512_loadu_ps(xp.add(16)),
                        _mm_loadu_si128(b0.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b1.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b2.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b3.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let xe = _mm512_permutex2var_ps(x0, idx_even, x1);
                let xo = _mm512_permutex2var_ps(x0, idx_odd, x1);
                let xsj = xs[j];
                t0 += s0[j] * (dot_u4_32_avx512f(r0, mask128, xe, xo) - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 += s1[j] * (dot_u4_32_avx512f(r1, mask128, xe, xo) - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 += s2[j] * (dot_u4_32_avx512f(r2, mask128, xe, xo) - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 += s3[j] * (dot_u4_32_avx512f(r3, mask128, xe, xo) - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xb = &x[xoff..xoff + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u4f32_scalar(&b0[boff..boff + 16], xb, tail_kn) - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 += s1[j]
                    * (dot_u4f32_scalar(&b1[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 += s2[j]
                    * (dot_u4f32_scalar(&b2[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 += s3[j]
                    * (dot_u4f32_scalar(&b3[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (x0, x1, raw) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    (
                        _mm512_loadu_ps(xp),
                        _mm512_loadu_ps(xp.add(16)),
                        _mm_loadu_si128(br.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let xe = _mm512_permutex2var_ps(x0, idx_even, x1);
                let xo = _mm512_permutex2var_ps(x0, idx_odd, x1);
                let lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask128)));
                let hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask128)));
                let d = _mm512_reduce_add_ps(_mm512_fmadd_ps(hi, xo, _mm512_mul_ps(lo, xe)));
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4f32_scalar(&br[boff..boff + 16], &x[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn deinterleave_f32_avx2(a: __m256, b: __m256) -> (__m256, __m256) {
        let e = _mm256_shuffle_ps::<0b10_00_10_00>(a, b);
        let o = _mm256_shuffle_ps::<0b11_01_11_01>(a, b);
        (
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(e))),
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(o))),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot_u4_32_avx2(raw: __m128i, mask128: __m128i, xe0: __m256, xe1: __m256, xo0: __m256, xo1: __m256) -> f32 {
        let lo = _mm_and_si128(raw, mask128);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask128);
        let a0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
            xe1,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), xe0),
        );
        let a1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
            xo1,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), xo0),
        );
        hsum256_f32(_mm256_add_ps(a0, a1))
    }

    /// 4-row-simultaneous block-32 `u4 x f32` GEMV using AVX2 + FMA.
    ///
    /// # Safety
    /// - CPU must support `avx2` and `fma`.
    /// - `b`, `s`, `z`, `x`, `xs` satisfy the validated lengths for `nblk == k.div_ceil(32)` and `o0 + ys.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn chunk_q4_f32_blk32_avx2(
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        nblk: usize,
        x: &[f32],
        xs: &[f32],
        o0: usize,
        ys: &mut [f32],
    ) {
        let full_blks = k / 32;
        let tail_kn = k % 32;
        let row_b = nblk * 16;
        let mask128 = _mm_set1_epi8(0x0f);
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let b0 = &b[o * row_b..(o + 1) * row_b];
            let b1 = &b[(o + 1) * row_b..(o + 2) * row_b];
            let b2 = &b[(o + 2) * row_b..(o + 3) * row_b];
            let b3 = &b[(o + 3) * row_b..(o + 4) * row_b];
            let s0 = &s[o * nblk..(o + 1) * nblk];
            let s1 = &s[(o + 1) * nblk..(o + 2) * nblk];
            let s2 = &s[(o + 2) * nblk..(o + 3) * nblk];
            let s3 = &s[(o + 3) * nblk..(o + 4) * nblk];
            let (mut t0, mut t1, mut t2, mut t3) = (0f32, 0f32, 0f32, 0f32);
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (v0, v1, v2, v3, r0, r1, r2, r3) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    (
                        _mm256_loadu_ps(xp),
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_loadu_ps(xp.add(16)),
                        _mm256_loadu_ps(xp.add(24)),
                        _mm_loadu_si128(b0.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b1.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b2.as_ptr().add(boff) as *const __m128i),
                        _mm_loadu_si128(b3.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let (xe0, xo0) = deinterleave_f32_avx2(v0, v1);
                let (xe1, xo1) = deinterleave_f32_avx2(v2, v3);
                let xsj = xs[j];
                t0 += s0[j] * (dot_u4_32_avx2(r0, mask128, xe0, xe1, xo0, xo1) - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 +=
                    s1[j] * (dot_u4_32_avx2(r1, mask128, xe0, xe1, xo0, xo1) - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 +=
                    s2[j] * (dot_u4_32_avx2(r2, mask128, xe0, xe1, xo0, xo1) - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 +=
                    s3[j] * (dot_u4_32_avx2(r3, mask128, xe0, xe1, xo0, xo1) - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let xb = &x[xoff..xoff + tail_kn];
                let xsj = xs[j];
                t0 += s0[j] * (dot_u4f32_scalar(&b0[boff..boff + 16], xb, tail_kn) - zp_at(z, o * nblk + j, 8.0) * xsj);
                t1 += s1[j]
                    * (dot_u4f32_scalar(&b1[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 1) * nblk + j, 8.0) * xsj);
                t2 += s2[j]
                    * (dot_u4f32_scalar(&b2[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 2) * nblk + j, 8.0) * xsj);
                t3 += s3[j]
                    * (dot_u4f32_scalar(&b3[boff..boff + 16], xb, tail_kn) - zp_at(z, (o + 3) * nblk + j, 8.0) * xsj);
            }
            ys[r] = t0;
            ys[r + 1] = t1;
            ys[r + 2] = t2;
            ys[r + 3] = t3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let br = &b[o * row_b..(o + 1) * row_b];
            let sr = &s[o * nblk..(o + 1) * nblk];
            let mut tot = 0f32;
            for j in 0..full_blks {
                let xoff = j * 32;
                let boff = j * 16;
                // SAFETY: `xoff + 32 <= k == x.len()` and `boff + 16 <= row_b`.
                let (v0, v1, v2, v3, raw) = unsafe {
                    let xp = x.as_ptr().add(xoff);
                    (
                        _mm256_loadu_ps(xp),
                        _mm256_loadu_ps(xp.add(8)),
                        _mm256_loadu_ps(xp.add(16)),
                        _mm256_loadu_ps(xp.add(24)),
                        _mm_loadu_si128(br.as_ptr().add(boff) as *const __m128i),
                    )
                };
                let (xe0, xo0) = deinterleave_f32_avx2(v0, v1);
                let (xe1, xo1) = deinterleave_f32_avx2(v2, v3);
                tot += sr[j] * (dot_u4_32_avx2(raw, mask128, xe0, xe1, xo0, xo1) - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            if tail_kn > 0 {
                let j = full_blks;
                let xoff = j * 32;
                let boff = j * 16;
                let d = dot_u4f32_scalar(&br[boff..boff + 16], &x[xoff..xoff + tail_kn], tail_kn);
                tot += sr[j] * (d - zp_at(z, o * nblk + j, 8.0) * xs[j]);
            }
            ys[r] = tot;
            r += 1;
        }
    }

    /// 4-row-simultaneous dense f32 GEMV using AVX-512F.
    ///
    /// # Safety
    /// - CPU must support `avx512f`.
    /// - `w.len() >= (o0 + ys.len()) * k` and `x.len() >= k`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn chunk_f32_avx512f(w: &[f32], x: &[f32], k: usize, o0: usize, ys: &mut [f32]) {
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let w0 = &w[o * k..(o + 1) * k];
            let w1 = &w[(o + 1) * k..(o + 2) * k];
            let w2 = &w[(o + 2) * k..(o + 3) * k];
            let w3 = &w[(o + 3) * k..(o + 4) * k];
            let (mut a0, mut a1, mut a2, mut a3) =
                (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
            let mut i = 0;
            while i + 16 <= k {
                // SAFETY: `i + 16 <= k`, in-bounds for `x` and `w0..w3`.
                unsafe {
                    let xv = _mm512_loadu_ps(x.as_ptr().add(i));
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0.as_ptr().add(i)), xv, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1.as_ptr().add(i)), xv, a1);
                    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2.as_ptr().add(i)), xv, a2);
                    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3.as_ptr().add(i)), xv, a3);
                }
                i += 16;
            }
            let (mut s0, mut s1, mut s2, mut s3) = (
                _mm512_reduce_add_ps(a0),
                _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2),
                _mm512_reduce_add_ps(a3),
            );
            while i < k {
                let xv = x[i];
                s0 += w0[i] * xv;
                s1 += w1[i] * xv;
                s2 += w2[i] * xv;
                s3 += w3[i] * xv;
                i += 1;
            }
            ys[r] = s0;
            ys[r + 1] = s1;
            ys[r + 2] = s2;
            ys[r + 3] = s3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let wr = &w[o * k..(o + 1) * k];
            let mut acc = _mm512_setzero_ps();
            let mut i = 0;
            while i + 16 <= k {
                // SAFETY: `i + 16 <= k`, in-bounds for `x` and `wr`.
                unsafe {
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(wr.as_ptr().add(i)), _mm512_loadu_ps(x.as_ptr().add(i)), acc);
                }
                i += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            while i < k {
                sum += wr[i] * x[i];
                i += 1;
            }
            ys[r] = sum;
            r += 1;
        }
    }

    /// 4-row-simultaneous dense f32 GEMV using AVX2 + FMA.
    ///
    /// # Safety
    /// - CPU must support `avx2` and `fma`.
    /// - `w.len() >= (o0 + ys.len()) * k` and `x.len() >= k`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn chunk_f32_avx2(w: &[f32], x: &[f32], k: usize, o0: usize, ys: &mut [f32]) {
        let mut r = 0;
        while r + 4 <= ys.len() {
            let o = o0 + r;
            let w0 = &w[o * k..(o + 1) * k];
            let w1 = &w[(o + 1) * k..(o + 2) * k];
            let w2 = &w[(o + 2) * k..(o + 3) * k];
            let w3 = &w[(o + 3) * k..(o + 4) * k];
            let (mut a0, mut a1, mut a2, mut a3) =
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            let mut i = 0;
            while i + 8 <= k {
                // SAFETY: `i + 8 <= k`, in-bounds for `x` and `w0..w3`.
                unsafe {
                    let xv = _mm256_loadu_ps(x.as_ptr().add(i));
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.as_ptr().add(i)), xv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.as_ptr().add(i)), xv, a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.as_ptr().add(i)), xv, a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.as_ptr().add(i)), xv, a3);
                }
                i += 8;
            }
            let (mut s0, mut s1, mut s2, mut s3) = (hsum256_f32(a0), hsum256_f32(a1), hsum256_f32(a2), hsum256_f32(a3));
            while i < k {
                let xv = x[i];
                s0 += w0[i] * xv;
                s1 += w1[i] * xv;
                s2 += w2[i] * xv;
                s3 += w3[i] * xv;
                i += 1;
            }
            ys[r] = s0;
            ys[r + 1] = s1;
            ys[r + 2] = s2;
            ys[r + 3] = s3;
            r += 4;
        }
        while r < ys.len() {
            let o = o0 + r;
            let wr = &w[o * k..(o + 1) * k];
            let mut acc = _mm256_setzero_ps();
            let mut i = 0;
            while i + 8 <= k {
                // SAFETY: `i + 8 <= k`, in-bounds for `x` and `wr`.
                unsafe {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr.as_ptr().add(i)), _mm256_loadu_ps(x.as_ptr().add(i)), acc);
                }
                i += 8;
            }
            let mut sum = hsum256_f32(acc);
            while i < k {
                sum += wr[i] * x[i];
                i += 1;
            }
            ys[r] = sum;
            r += 1;
        }
    }
}

#[inline]
fn dot_f32_portable(a: &[f32], b: &[f32]) -> f32 {
    let (i, mut sum) = crate::simd::dot(a, b);
    for (&av, &bv) in a[i..].iter().zip(&b[i..]) {
        sum += av * bv;
    }
    sum
}

fn chunk_f32_simd_dot(w: &[f32], x: &[f32], k: usize, o0: usize, ys: &mut [f32]) {
    let mut r = 0;
    while r + 4 <= ys.len() {
        let o = o0 + r;
        ys[r] = dot_f32_portable(&w[o * k..(o + 1) * k], x);
        ys[r + 1] = dot_f32_portable(&w[(o + 1) * k..(o + 2) * k], x);
        ys[r + 2] = dot_f32_portable(&w[(o + 2) * k..(o + 3) * k], x);
        ys[r + 3] = dot_f32_portable(&w[(o + 3) * k..(o + 4) * k], x);
        r += 4;
    }
    while r < ys.len() {
        let o = o0 + r;
        ys[r] = dot_f32_portable(&w[o * k..(o + 1) * k], x);
        r += 1;
    }
}

// --------------------------------------------------------------------------- public entry points

/// Block-wise 8-bit quantized weight (`u8`) x per-block int8 activation (`QActBlk`) GEMV.
///
/// Layout: `b` is `[n, nblk, block]` row-major `u8`, `s` is `[n, nblk]` `f32`, optional `z` is
/// `[n, nblk]` `f32` (`None` = symmetric zero point `128.0`), `out` is `[n]` `f32`.
///
/// Accumulates in the exact order `tot += s[o*nblk+j] * act.s[j] * (dot as f32 - zp * act.sum[j] as f32)`
/// over `j in 0..nblk`, producing bit-identical output across SIMD and scalar backends.
pub fn gemv_q8_i8(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    n: usize,
    block: usize,
    act: &QActBlk,
    out: &mut [f32],
) {
    let nblk = validate_q_common("gemv_q8_i8", b.len(), s.len(), z, k, n, block, block, out.len());
    validate_act("gemv_q8_i8", act, k, block, nblk);
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if block == 32 {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::x86_allows_avx512() && has_avx512_vnni_vl() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx512_vnni_vl()` verified `avx512f+avx512vnni+avx512vl+avx2`; lengths validated above.
                    unsafe { x86_impl::chunk_q8_i8_blk32_vnni(b, s, z, k, nblk, act, o0, ys) };
                });
                return;
            }
            if crate::simd::x86_allows_avx2() && has_avx2() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx2()` verified `avx2`; all lengths validated above.
                    unsafe { x86_impl::chunk_q8_i8_blk32_avx2(b, s, z, k, nblk, act, o0, ys) };
                });
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if has_dotprod() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_dotprod()` verified `dotprod`; all lengths validated above.
                unsafe { aarch64_impl::chunk_q8_i8_blk32_dotprod(b, s, z, k, nblk, act, o0, ys) };
            });
            return;
        }
    }
    for_each_row_chunk(out, |o0, ys| chunk_q8_i8_scalar(b, s, z, k, block, nblk, act, o0, ys));
}

/// Block-wise 4-bit quantized weight (low nibble first) x per-block int8 activation (`QActBlk`) GEMV.
///
/// Layout: `b` is `[n, nblk, block/2]` row-major packed nibbles, `s` is `[n, nblk]` `f32`, optional
/// `z` is `[n, nblk]` `f32` (`None` = symmetric zero point `8.0`), `out` is `[n]` `f32`.
///
/// Accumulates in the exact order `tot += s[o*nblk+j] * act.s[j] * (dot as f32 - zp * act.sum[j] as f32)`
/// over `j in 0..nblk`, producing bit-identical output across SIMD and scalar backends.
pub fn gemv_q4_i8(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    n: usize,
    block: usize,
    act: &QActBlk,
    out: &mut [f32],
) {
    assert!(block > 0 && block.is_multiple_of(2), "gemv_q4_i8: block must be non-zero and even");
    let nblk = validate_q_common("gemv_q4_i8", b.len(), s.len(), z, k, n, block, block / 2, out.len());
    validate_act("gemv_q4_i8", act, k, block, nblk);
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if block == 32 {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::x86_allows_avx512() && has_avx512_vnni_vl() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx512_vnni_vl()` verified `avx512f+avx512vnni+avx512vl+avx2`; lengths validated above.
                    unsafe { x86_impl::chunk_q4_i8_blk32_vnni(b, s, z, k, nblk, act, o0, ys) };
                });
                return;
            }
            if crate::simd::x86_allows_avx2() && has_avx2() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx2()` verified `avx2`; all lengths validated above.
                    unsafe { x86_impl::chunk_q4_i8_blk32_avx2(b, s, z, k, nblk, act, o0, ys) };
                });
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if has_dotprod() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_dotprod()` verified `dotprod`; all lengths validated above.
                unsafe { aarch64_impl::chunk_q4_i8_blk32_dotprod(b, s, z, k, nblk, act, o0, ys) };
            });
            return;
        }
    }
    for_each_row_chunk(out, |o0, ys| chunk_q4_i8_scalar(b, s, z, k, block, nblk, act, o0, ys));
}

/// Block-wise 8-bit quantized weight (`u8`) x `f32` activation GEMV.
///
/// Precomputes per-block `xs[j] = sum(x[j*block..])` once (on stack for `nblk <= 256`), then runs
/// 4-row-simultaneous SIMD (`avx512f` / `avx2+fma` / `neon` / scalar fallback) computing
/// `tot += s[o*nblk+j] * (dot - zp * xs[j])`.
pub fn gemv_q8_f32(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    n: usize,
    block: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let nblk = validate_q_common("gemv_q8_f32", b.len(), s.len(), z, k, n, block, block, out.len());
    assert_eq!(x.len(), k, "gemv_q8_f32: x length mismatch");
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    const STACK_BLKS: usize = 256;
    let mut stack_xs = [0.0f32; STACK_BLKS];
    let mut heap_xs = Vec::new();
    let xs_mut: &mut [f32] = if nblk <= STACK_BLKS {
        &mut stack_xs[..nblk]
    } else {
        heap_xs.resize(nblk, 0.0);
        &mut heap_xs
    };
    for (j, slot) in xs_mut.iter_mut().enumerate() {
        *slot = x[j * block..((j + 1) * block).min(k)].iter().sum();
    }
    let xs: &[f32] = xs_mut;
    if block == 32 {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::x86_allows_avx512() && has_avx512f() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx512f()` verified `avx512f`; all slice lengths validated above.
                    unsafe { x86_impl::chunk_q8_f32_blk32_avx512f(b, s, z, k, nblk, x, xs, o0, ys) };
                });
                return;
            }
            if crate::simd::x86_allows_avx2() && has_avx2_fma() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx2_fma()` verified `avx2+fma`; all slice lengths validated above.
                    unsafe { x86_impl::chunk_q8_f32_blk32_avx2(b, s, z, k, nblk, x, xs, o0, ys) };
                });
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if has_neon() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_neon()` verified `neon`; all slice lengths validated above.
                unsafe { aarch64_impl::chunk_q8_f32_blk32_neon(b, s, z, k, nblk, x, xs, o0, ys) };
            });
            return;
        }
    }
    for_each_row_chunk(out, |o0, ys| chunk_q8_f32_scalar(b, s, z, k, block, nblk, x, xs, o0, ys));
}

/// Block-wise 4-bit quantized weight (low nibble first) x `f32` activation GEMV.
///
/// Precomputes per-block `xs[j] = sum(x[j*block..])` once (on stack for `nblk <= 256`), then runs
/// 4-row-simultaneous SIMD (`avx512f` / `avx2+fma` / `neon` / scalar fallback) computing
/// `tot += s[o*nblk+j] * (dot - zp * xs[j])`.
pub fn gemv_q4_f32(
    b: &[u8],
    s: &[f32],
    z: Option<&[f32]>,
    k: usize,
    n: usize,
    block: usize,
    x: &[f32],
    out: &mut [f32],
) {
    assert!(block > 0 && block.is_multiple_of(2), "gemv_q4_f32: block must be non-zero and even");
    let nblk = validate_q_common("gemv_q4_f32", b.len(), s.len(), z, k, n, block, block / 2, out.len());
    assert_eq!(x.len(), k, "gemv_q4_f32: x length mismatch");
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    const STACK_BLKS: usize = 256;
    let mut stack_xs = [0.0f32; STACK_BLKS];
    let mut heap_xs = Vec::new();
    let xs_mut: &mut [f32] = if nblk <= STACK_BLKS {
        &mut stack_xs[..nblk]
    } else {
        heap_xs.resize(nblk, 0.0);
        &mut heap_xs
    };
    for (j, slot) in xs_mut.iter_mut().enumerate() {
        *slot = x[j * block..((j + 1) * block).min(k)].iter().sum();
    }
    let xs: &[f32] = xs_mut;
    if block == 32 {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::x86_allows_avx512() && has_avx512f() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx512f()` verified `avx512f`; all slice lengths validated above.
                    unsafe { x86_impl::chunk_q4_f32_blk32_avx512f(b, s, z, k, nblk, x, xs, o0, ys) };
                });
                return;
            }
            if crate::simd::x86_allows_avx2() && has_avx2_fma() {
                for_each_row_chunk(out, |o0, ys| {
                    // SAFETY: `has_avx2_fma()` verified `avx2+fma`; all slice lengths validated above.
                    unsafe { x86_impl::chunk_q4_f32_blk32_avx2(b, s, z, k, nblk, x, xs, o0, ys) };
                });
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if has_neon() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_neon()` verified `neon`; all slice lengths validated above.
                unsafe { aarch64_impl::chunk_q4_f32_blk32_neon(b, s, z, k, nblk, x, xs, o0, ys) };
            });
            return;
        }
    }
    for_each_row_chunk(out, |o0, ys| chunk_q4_f32_scalar(b, s, z, k, block, nblk, x, xs, o0, ys));
}

/// 4-row-simultaneous Rayon-parallel dense row-major `f32` GEMV: `out[n] = w[n, k] * x[k]`.
pub fn gemv_f32_rowmajor(w: &[f32], x: &[f32], k: usize, n: usize, out: &mut [f32]) {
    assert_eq!(Some(w.len()), n.checked_mul(k), "gemv_f32_rowmajor: w length mismatch or n*k overflow");
    assert_eq!(x.len(), k, "gemv_f32_rowmajor: x length mismatch");
    assert_eq!(out.len(), n, "gemv_f32_rowmajor: out length mismatch");
    if n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::x86_allows_avx512() && has_avx512f() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_avx512f()` verified `avx512f`; `w`, `x`, `out` lengths validated above.
                unsafe { x86_impl::chunk_f32_avx512f(w, x, k, o0, ys) };
            });
            return;
        }
        if crate::simd::x86_allows_avx2() && has_avx2_fma() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_avx2_fma()` verified `avx2+fma`; `w`, `x`, `out` lengths validated above.
                unsafe { x86_impl::chunk_f32_avx2(w, x, k, o0, ys) };
            });
            return;
        }
        for_each_row_chunk(out, |o0, ys| chunk_f32_simd_dot(w, x, k, o0, ys));
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            for_each_row_chunk(out, |o0, ys| {
                // SAFETY: `has_neon()` verified `neon`; `w`, `x`, `out` lengths validated above.
                unsafe { aarch64_impl::chunk_f32_neon(w, x, k, o0, ys) };
            });
            return;
        }
        for_each_row_chunk(out, |o0, ys| chunk_f32_simd_dot(w, x, k, o0, ys));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        for_each_row_chunk(out, |o0, ys| chunk_f32_simd_dot(w, x, k, o0, ys));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    fn next_f32(seed: &mut u64) -> f32 {
        ((next_u64(seed) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Pure scalar reference for block-wise quantized GEMV (`bits == 8` or `bits == 4`).
    fn ref_q_i8(
        bits: usize,
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        n: usize,
        block: usize,
        act: &QActBlk,
    ) -> Vec<f32> {
        let nblk = k.div_ceil(block);
        let blob = block * bits / 8;
        let sym_zp = (1u32 << (bits - 1)) as f32;
        let mut out = vec![0f32; n];
        for o in 0..n {
            let mut tot = 0f32;
            for j in 0..nblk {
                let src = &b[(o * nblk + j) * blob..(o * nblk + j + 1) * blob];
                let k0 = j * block;
                let kn = (k - k0).min(block);
                let mut dot = 0i32;
                if bits == 8 {
                    for t in 0..kn {
                        dot += src[t] as i32 * act.q[k0 + t] as i32;
                    }
                } else {
                    for t in 0..kn {
                        let byte = src[t / 2];
                        let nib = if t.is_multiple_of(2) { byte & 0x0f } else { byte >> 4 };
                        dot += nib as i32 * act.q[k0 + t] as i32;
                    }
                }
                let zp = z.map_or(sym_zp, |zv| zv[o * nblk + j]);
                tot += s[o * nblk + j] * act.s[j] * (dot as f32 - zp * act.sum[j] as f32);
            }
            out[o] = tot;
        }
        out
    }

    /// High-precision f64 reference for `bits == 8` or `bits == 4` against f32 activations.
    fn ref_q_f64(
        bits: usize,
        b: &[u8],
        s: &[f32],
        z: Option<&[f32]>,
        k: usize,
        n: usize,
        block: usize,
        x: &[f32],
    ) -> Vec<f64> {
        let nblk = k.div_ceil(block);
        let blob = block * bits / 8;
        let sym_zp = (1u32 << (bits - 1)) as f64;
        let mut out = vec![0f64; n];
        for o in 0..n {
            let mut tot = 0f64;
            for j in 0..nblk {
                let src = &b[(o * nblk + j) * blob..(o * nblk + j + 1) * blob];
                let k0 = j * block;
                let kn = (k - k0).min(block);
                let sc = s[o * nblk + j] as f64;
                let zp = z.map_or(sym_zp, |zv| zv[o * nblk + j] as f64);
                for t in 0..kn {
                    let q = if bits == 8 {
                        src[t] as f64
                    } else {
                        let byte = src[t / 2];
                        (if t.is_multiple_of(2) { byte & 0x0f } else { byte >> 4 }) as f64
                    };
                    tot += (q - zp) * sc * x[k0 + t] as f64;
                }
            }
            out[o] = tot;
        }
        out
    }

    #[test]
    fn gemv_q8_i8_bit_exact_against_scalar() {
        let mut seed = 0x51a7_2026u64;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let ks = [32usize, 64, 96, 100, 1024];
        let ns = [1usize, 3, 4, 17, 67, 130];
        for &k in &ks {
            let x: Vec<f32> = (0..k).map(|_| next_f32(&mut seed) * 3.5).collect();
            let act = quantize_act_blk(&x, 32);
            let nblk = k.div_ceil(32);
            for &n in &ns {
                let b: Vec<u8> = (0..n * nblk * 32).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
                let s: Vec<f32> = (0..n * nblk).map(|_| next_f32(&mut seed) * 0.05).collect();
                // Asymmetric zero points including fractional HQQ float values!
                let z_asym: Vec<f32> = (0..n * nblk).map(|_| 120.0 + (next_f32(&mut seed) + 1.0) * 8.37).collect();
                for z in [None, Some(z_asym.as_slice())] {
                    let want = ref_q_i8(8, &b, &s, z, k, n, 32, &act);
                    let mut got = vec![f32::NAN; n];
                    pool.install(|| gemv_q8_i8(&b, &s, z, k, n, 32, &act, &mut got));
                    for o in 0..n {
                        assert_eq!(
                            got[o].to_bits(),
                            want[o].to_bits(),
                            "q8_i8 bit mismatch k={k} n={n} asym={} row={o}: got={} want={}",
                            z.is_some(),
                            got[o],
                            want[o]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemv_q4_i8_bit_exact_against_scalar() {
        let mut seed = 0x4b17_2026u64;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let ks = [32usize, 64, 96, 100, 1024];
        let ns = [1usize, 3, 4, 17, 67, 130];
        for &k in &ks {
            let x: Vec<f32> = (0..k).map(|_| next_f32(&mut seed) * 4.0).collect();
            let act = quantize_act_blk(&x, 32);
            let nblk = k.div_ceil(32);
            for &n in &ns {
                let b: Vec<u8> = (0..n * nblk * 16).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
                let s: Vec<f32> = (0..n * nblk).map(|_| next_f32(&mut seed) * 0.1).collect();
                let z_asym: Vec<f32> = (0..n * nblk).map(|_| 6.0 + (next_f32(&mut seed) + 1.0) * 2.13).collect();
                for z in [None, Some(z_asym.as_slice())] {
                    let want = ref_q_i8(4, &b, &s, z, k, n, 32, &act);
                    let mut got = vec![f32::NAN; n];
                    pool.install(|| gemv_q4_i8(&b, &s, z, k, n, 32, &act, &mut got));
                    for o in 0..n {
                        assert_eq!(
                            got[o].to_bits(),
                            want[o].to_bits(),
                            "q4_i8 bit mismatch k={k} n={n} asym={} row={o}: got={} want={}",
                            z.is_some(),
                            got[o],
                            want[o]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gemv_q8_and_q4_i8_extreme_boundaries_and_non32_block() {
        // Extreme boundary values: q in {0, 128, 255} (and nibbles {0, 8, 15}), x in {-127, 0, 127}, plus i8::MIN (-128).
        let k = 96usize;
        let n = 13usize;
        let nblk = k / 32;
        let q_vals = [0u8, 128, 255];
        let x_vals = [-127i8, 0, 127, -128];
        let mut xq = vec![0i8; k];
        for (i, v) in xq.iter_mut().enumerate() {
            *v = x_vals[i % x_vals.len()];
        }
        let s_act = vec![0.125f32; nblk];
        let sum_act: Vec<i32> = (0..nblk).map(|j| xq[j * 32..(j + 1) * 32].iter().map(|&v| v as i32).sum()).collect();
        let act = QActBlk { q: xq, s: s_act, sum: sum_act, k, block: 32, nblk };

        let b8: Vec<u8> = (0..n * k).map(|i| q_vals[i % q_vals.len()]).collect();
        let sw = vec![0.25f32; n * nblk];
        let z8 = vec![127.75f32; n * nblk];
        for z in [None, Some(z8.as_slice())] {
            let want = ref_q_i8(8, &b8, &sw, z, k, n, 32, &act);
            let mut got = vec![f32::NAN; n];
            gemv_q8_i8(&b8, &sw, z, k, n, 32, &act, &mut got);
            for o in 0..n {
                assert_eq!(got[o].to_bits(), want[o].to_bits(), "extreme q8 row {o}");
            }
        }

        // Packed 4-bit boundary pairs: (0,0)=0x00, (15,15)=0xff, (0,15)=0xf0, (15,0)=0x0f, (8,8)=0x88
        let q4_bytes = [0x00u8, 0xff, 0xf0, 0x0f, 0x88];
        let b4: Vec<u8> = (0..n * nblk * 16).map(|i| q4_bytes[i % q4_bytes.len()]).collect();
        let z4 = vec![7.625f32; n * nblk];
        for z in [None, Some(z4.as_slice())] {
            let want = ref_q_i8(4, &b4, &sw, z, k, n, 32, &act);
            let mut got = vec![f32::NAN; n];
            gemv_q4_i8(&b4, &sw, z, k, n, 32, &act, &mut got);
            for o in 0..n {
                assert_eq!(got[o].to_bits(), want[o].to_bits(), "extreme q4 row {o}");
            }
        }

        // Non-32 block size fallback (block = 16) + odd k = 37 (partial tail block)
        let x: Vec<f32> = (0..37)
            .map(|i| {
                if i % 3 == 0 {
                    -127.0
                } else if i % 3 == 1 {
                    0.0
                } else {
                    127.0
                }
            })
            .collect();
        let act16 = quantize_act_blk(&x, 16);
        let nblk16 = 37usize.div_ceil(16);
        let b8_16: Vec<u8> = (0..5 * nblk16 * 16).map(|i| q_vals[i % 3]).collect();
        let s16 = vec![0.5f32; 5 * nblk16];
        let want16 = ref_q_i8(8, &b8_16, &s16, None, 37, 5, 16, &act16);
        let mut got16 = vec![f32::NAN; 5];
        gemv_q8_i8(&b8_16, &s16, None, 37, 5, 16, &act16, &mut got16);
        for o in 0..5 {
            assert_eq!(got16[o].to_bits(), want16[o].to_bits(), "block=16 q8 row {o}");
        }

        // Zero-dim edge cases
        let act0 = quantize_act_blk(&[], 32);
        let mut out0 = vec![1.0f32; 4];
        gemv_q8_i8(&[], &[], None, 0, 4, 32, &act0, &mut out0);
        assert_eq!(out0, vec![0.0; 4]);
        gemv_q4_i8(&[], &[], None, 0, 4, 32, &act0, &mut out0);
        assert_eq!(out0, vec![0.0; 4]);

        // Reusable `quantize_act_blk_into` matches `quantize_act_blk` across changing sizes without panicking.
        let mut reusable = QActBlk::new();
        assert!(reusable.is_empty());
        assert_eq!(reusable.len(), 0);
        for &len in &[100usize, 32, 0, 129, 64] {
            let v: Vec<f32> = (0..len).map(|i| ((i as f32 * 0.37).sin()) * 3.0).collect();
            let fresh = quantize_act_blk(&v, 32);
            quantize_act_blk_into(&v, 32, &mut reusable);
            assert_eq!(reusable.len(), len);
            assert_eq!(reusable.is_empty(), len == 0);
            assert_eq!(reusable.block(), fresh.block());
            assert_eq!(reusable.nblk(), fresh.nblk());
            assert_eq!(reusable.q(), fresh.q());
            assert_eq!(reusable.s(), fresh.s());
            assert_eq!(reusable.sum(), fresh.sum());
        }
    }

    #[test]
    #[should_panic(expected = "act length mismatch")]
    fn gemv_q8_i8_rejects_mismatched_partial_tail_length() {
        let act = quantize_act_blk(&[1.0f32; 33], 32);
        let b = vec![128u8; 2 * 2 * 32];
        let s = vec![1.0f32; 2 * 2];
        let mut out = vec![0.0f32; 2];
        // Both k=33 and k=34 have nblk=2, so `act.k == k` must catch the mismatch.
        gemv_q8_i8(&b, &s, None, 34, 2, 32, &act, &mut out);
    }

    #[test]
    fn large_block_i64_dot_and_heap_xs_fallback() {
        // Large block (> 65536) where i32 accumulation of 255 * 127 would overflow i32 (~66,300 * 32385 > 2^31).
        let big_k = 70_000usize;
        let q = vec![255u8; big_k];
        let xq = vec![127i8; big_k];
        assert_eq!(dot_u8i8_scalar(&q, &xq), 70_000i64 * 255 * 127);

        // Exercise heap `xs` fallback (`nblk = 270 > 256` -> `k = 8640`) in `gemv_q8_f32` and `gemv_q4_f32`.
        let mut seed = 0x9988_7766u64;
        let (k, n) = (270 * 32usize, 2usize);
        let nblk = k / 32;
        let x: Vec<f32> = (0..k).map(|_| next_f32(&mut seed)).collect();
        let s: Vec<f32> = (0..n * nblk).map(|_| next_f32(&mut seed).abs() * 0.02 + 1e-4).collect();
        let b8: Vec<u8> = (0..n * k).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
        let b4: Vec<u8> = (0..n * nblk * 16).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
        let want8 = ref_q_f64(8, &b8, &s, None, k, n, 32, &x);
        let want4 = ref_q_f64(4, &b4, &s, None, k, n, 32, &x);
        let (mut got8, mut got4) = (vec![f32::NAN; n], vec![f32::NAN; n]);
        gemv_q8_f32(&b8, &s, None, k, n, 32, &x, &mut got8);
        gemv_q4_f32(&b4, &s, None, k, n, 32, &x, &mut got4);
        let sc8 = want8.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1.0);
        let sc4 = want4.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1.0);
        for o in 0..n {
            assert!((got8[o] as f64 - want8[o]).abs() / sc8 < 1e-5, "heap xs q8 row {o}");
            assert!((got4[o] as f64 - want4[o]).abs() / sc4 < 1e-5, "heap xs q4 row {o}");
        }
    }

    #[test]
    fn gemv_q8_q4_f32_and_dense_match_f64_reference() {
        let mut seed = 0xf32_2026u64;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for &(k, n) in &[(32usize, 1usize), (100, 17), (128, 67), (259, 130)] {
            let x: Vec<f32> = (0..k).map(|_| next_f32(&mut seed) * 2.0).collect();
            let nblk = k.div_ceil(32);
            let s: Vec<f32> = (0..n * nblk).map(|_| next_f32(&mut seed).abs() * 0.05 + 1e-4).collect();

            // q8_f32
            let b8: Vec<u8> = (0..n * nblk * 32).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
            let z8: Vec<f32> = (0..n * nblk).map(|_| 124.0 + next_f32(&mut seed) * 4.0).collect();
            for z in [None, Some(z8.as_slice())] {
                let want = ref_q_f64(8, &b8, &s, z, k, n, 32, &x);
                let mut got = vec![f32::NAN; n];
                pool.install(|| gemv_q8_f32(&b8, &s, z, k, n, 32, &x, &mut got));
                let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1.0);
                for o in 0..n {
                    let rel = (got[o] as f64 - want[o]).abs() / scale;
                    assert!(rel < 1e-5, "q8_f32 k={k} n={n} asym={} row={o}: rel={rel:e}", z.is_some());
                }
            }

            // q4_f32
            let b4: Vec<u8> = (0..n * nblk * 16).map(|_| (next_u64(&mut seed) >> 56) as u8).collect();
            let z4: Vec<f32> = (0..n * nblk).map(|_| 7.5 + next_f32(&mut seed) * 1.5).collect();
            for z in [None, Some(z4.as_slice())] {
                let want = ref_q_f64(4, &b4, &s, z, k, n, 32, &x);
                let mut got = vec![f32::NAN; n];
                pool.install(|| gemv_q4_f32(&b4, &s, z, k, n, 32, &x, &mut got));
                let scale = want.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1.0);
                for o in 0..n {
                    let rel = (got[o] as f64 - want[o]).abs() / scale;
                    assert!(rel < 1e-5, "q4_f32 k={k} n={n} asym={} row={o}: rel={rel:e}", z.is_some());
                }
            }

            // dense f32 row-major (both primary SIMD dispatch and portable `simd::dot` chunk path)
            let w: Vec<f32> = (0..n * k).map(|_| next_f32(&mut seed)).collect();
            let mut want_dense = vec![0f64; n];
            for o in 0..n {
                want_dense[o] = (0..k).map(|i| w[o * k + i] as f64 * x[i] as f64).sum();
            }
            let scale = want_dense.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1.0);
            let mut got_dense = vec![f32::NAN; n];
            pool.install(|| gemv_f32_rowmajor(&w, &x, k, n, &mut got_dense));
            let mut got_port = vec![f32::NAN; n];
            chunk_f32_simd_dot(&w, &x, k, 0, &mut got_port);
            for o in 0..n {
                let rel1 = (got_dense[o] as f64 - want_dense[o]).abs() / scale;
                let rel2 = (got_port[o] as f64 - want_dense[o]).abs() / scale;
                assert!(rel1 < 1e-5, "f32_rowmajor k={k} n={n} row={o}: rel={rel1:e}");
                assert!(rel2 < 1e-5, "f32_rowmajor_portable k={k} n={n} row={o}: rel={rel2:e}");
            }
        }
    }
}
