//! ZQ4: packed int4 weight container for any Burn module (pure Rust, Burn 0.22.1).
//!
//! Burn's flex backend keeps Q4S values one per byte in a Burnpack, so an int4 `.bpk` is no smaller than int8.
//! This container stores every float parameter of rank >= 2 as two 4-bit codes per byte plus one f16 scale per
//! block of `block` values along the contiguous last axis (per tensor when the axis does not divide). Every
//! other parameter (biases, norms, int constants) is stored raw. [`apply`] rebuilds f32 weights in RAM (about
//! 8x the file). [`apply_packed`] instead keeps the Linear weights packed ([`PackedQ4`], zero-copy slices of the
//! file bytes, e.g. a memory map); the CPU fast path expands one weight per call (`fast::Ctx::linear`).
//!
//! Quantization: symmetric, codes `-7..=7`, `scale = clipped max |w| / 7`, rounded to f16; with `clip` each
//! block's range is the MSE-optimal fraction (`0.50..=1.00`) of its max |w| (see [`crate::quant::clip_blocks`]).
//! File: `b"ZQ4\0" | u32 LE header length | JSON header (array of entries) | payload`.
use burn::module::Module;
use burn::tensor::{Bytes, DType, TensorData, f16};
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{ModuleSnapshot, bridge};
use serde_json::{Value, json};

const MAGIC: &[u8; 4] = b"ZQ4\0";

pub fn is_zq4(bytes: &[u8]) -> bool {
    bytes.len() > 8 && &bytes[..4] == MAGIC
}

fn pack_one_q4_block(b: &[f32], ob: &[f32], dst_codes: &mut [u8], dst_scale: &mut [u8]) -> (f64, f64) {
    let amax = b.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let s = f16::from_f32(amax / 7.0);
    let sf = s.to_f32();
    dst_scale.copy_from_slice(&s.to_bits().to_le_bytes());
    let (mut err, mut energy) = (0f64, 0f64);
    for (pair_idx, (bp, op)) in b.chunks(2).zip(ob.chunks(2)).enumerate() {
        let q0 = if sf > 0.0 { (bp[0] / sf).round().clamp(-7.0, 7.0) } else { 0.0 };
        let d0 = (op[0] - q0 * sf) as f64;
        err += d0 * d0;
        energy += (op[0] as f64) * (op[0] as f64);
        let mut byte = (q0 as i32 + 8) as u8 & 0x0f;
        if bp.len() == 2 {
            let q1 = if sf > 0.0 { (bp[1] / sf).round().clamp(-7.0, 7.0) } else { 0.0 };
            let d1 = (op[1] - q1 * sf) as f64;
            err += d1 * d1;
            energy += (op[1] as f64) * (op[1] as f64);
            byte |= ((q1 as i32 + 8) as u8 & 0x0f) << 4;
        }
        dst_codes[pair_idx] = byte;
    }
    (err, energy)
}

/// Packs `w` into symmetric int4 nibble codes and little-endian `f16` block scales of size `blk`, measuring
/// squared quantization error and energy against `orig`.
///
/// Parallelizes across disjoint even-aligned blocks via Rayon on native targets when `blk` is even,
/// `w.len() >= 16_384`, and at least 32 blocks are present, folding `(err, energy)` in deterministic block index
/// order so 1-thread and N-thread runs are 100% bit-exact.
pub fn pack_q4_blocks(w: &[f32], orig: &[f32], blk: usize) -> (Vec<u8>, Vec<u8>, f64, f64) {
    assert_eq!(w.len(), orig.len(), "pack_q4_blocks: w and orig lengths must match");
    assert!(blk > 0, "pack_q4_blocks: block size must be > 0");
    let n = w.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0.0, 0.0);
    }
    let n_blocks = n.div_ceil(blk);
    let mut codes = vec![0u8; n.div_ceil(2)];
    let mut scales = vec![0u8; n_blocks * 2];

    if blk.is_multiple_of(2) {
        let code_blk = blk / 2;
        #[cfg(not(target_family = "wasm"))]
        if rayon::current_num_threads() > 1 && n >= 16_384 && n_blocks >= 32 {
            use rayon::prelude::*;
            let stats: Vec<(f64, f64)> = w
                .par_chunks(blk)
                .zip(orig.par_chunks(blk))
                .zip(codes.par_chunks_mut(code_blk))
                .zip(scales.par_chunks_exact_mut(2))
                .map(|(((b, ob), cb), sb)| pack_one_q4_block(b, ob, cb, sb))
                .collect();
            let (mut err, mut energy) = (0f64, 0f64);
            for (e, en) in stats {
                err += e;
                energy += en;
            }
            return (codes, scales, err, energy);
        }
        let (mut err, mut energy) = (0f64, 0f64);
        for (((b, ob), cb), sb) in
            w.chunks(blk).zip(orig.chunks(blk)).zip(codes.chunks_mut(code_blk)).zip(scales.chunks_exact_mut(2))
        {
            let (e, en) = pack_one_q4_block(b, ob, cb, sb);
            err += e;
            energy += en;
        }
        return (codes, scales, err, energy);
    }

    // Odd block size: nibble boundaries alternate across blocks, so pack serially in exact block order.
    let (mut err, mut energy) = (0f64, 0f64);
    for (bi, ((b, ob), sb)) in w.chunks(blk).zip(orig.chunks(blk)).zip(scales.chunks_exact_mut(2)).enumerate() {
        let amax = b.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let s = f16::from_f32(amax / 7.0);
        let sf = s.to_f32();
        sb.copy_from_slice(&s.to_bits().to_le_bytes());
        let (mut b_err, mut b_energy) = (0f64, 0f64);
        for (j, (&x, &ox)) in b.iter().zip(ob).enumerate() {
            let q = if sf > 0.0 { (x / sf).round().clamp(-7.0, 7.0) } else { 0.0 };
            let i = bi * blk + j;
            let d = (ox - q * sf) as f64;
            b_err += d * d;
            b_energy += (ox as f64) * (ox as f64);
            let c = (q as i32 + 8) as u8 & 0x0f;
            codes[i / 2] |= if i.is_multiple_of(2) { c } else { c << 4 };
        }
        err += b_err;
        energy += b_energy;
    }
    (codes, scales, err, energy)
}

/// Packs `m`. Returns `(file_bytes, weight_snr_db, int4_tensor_count, raw_tensor_count)`.
pub fn write<M: Module + ModuleSnapshot>(
    m: &M,
    block: usize,
    clip: bool,
) -> Result<(Vec<u8>, f64, usize, usize), String> {
    let mut header = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    let (mut err, mut energy, mut nq, mut nr) = (0f64, 0f64, 0usize, 0usize);
    for t in m.collect(None, None, false) {
        let (name, dtype, shape) = (t.name.clone(), t.dtype, t.shape.clone());
        let dims: Vec<usize> = shape.iter().copied().collect();
        let off = payload.len();
        if dtype == DType::F32 && dims.len() >= 2 {
            let data = bridge::to_data(&t).map_err(|e| format!("{name}: {e:?}"))?;
            let mut w = data.try_to_vec::<f32>().map_err(|e| format!("{name}: {e:?}"))?;
            let last = *dims.last().unwrap();
            let blk = if block > 0 && last.is_multiple_of(block) { block } else { w.len().max(1) };
            let (codes, scales, te, ten) = if clip {
                let orig = w.clone();
                crate::quant::clip_blocks(&mut w, blk, 7.0);
                pack_q4_blocks(&w, &orig, blk)
            } else {
                pack_q4_blocks(&w, &w, blk)
            };
            err += te;
            energy += ten;
            payload.extend_from_slice(&codes);
            payload.extend_from_slice(&scales);
            header.push(json!({"name": name, "kind": "q4", "shape": dims, "block": blk, "off": off, "len": payload.len() - off}));
            nq += 1;
        } else {
            let bytes = t.to_bytes().map_err(|e| format!("{name}: {e:?}"))?;
            payload.extend_from_slice(&bytes);
            header.push(json!({"name": name, "kind": "raw", "dtype": dtype, "shape": dims, "off": off, "len": payload.len() - off}));
            nr += 1;
        }
    }
    let h = serde_json::to_vec(&Value::Array(header)).map_err(|e| e.to_string())?;
    let hlen = u32::try_from(h.len()).map_err(|_| "ZQ4 header exceeds u32::MAX".to_string())?;
    let mut out = Vec::with_capacity(8 + h.len() + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&payload);
    let snr = if err > 0.0 { 10.0 * (energy / err).log10() } else { f64::INFINITY };
    Ok((out, snr, nq, nr))
}

fn encode_scales(amax: &[f32], s32: bool) -> (Vec<f32>, Vec<u8>) {
    let mut sc = Vec::with_capacity(amax.len());
    let mut sb = Vec::with_capacity(amax.len() * if s32 { 4 } else { 2 });
    for &a in amax {
        if s32 {
            let s = a / 7.0;
            sc.push(s);
            sb.extend_from_slice(&s.to_le_bytes());
        } else {
            let s16 = f16::from_f32(a / 7.0);
            sc.push(s16.to_f32());
            sb.extend_from_slice(&s16.to_bits().to_le_bytes());
        }
    }
    (sc, sb)
}

/// Codes and scales of `w` on a symmetric int4 QAT grid: when `rows` is true, blocks of `blk` along axis 0 of a
/// rank-2 `[K, N]` tensor (`"q4r"`); otherwise blocks of `blk` along the last axis (`"q4"`). Scale is
/// `absmax(block) / 7` (idempotent on the trained grid). Returns `(codes, scale_bytes, max |deq - w| / max |w|)`.
///
/// Parallelizes across disjoint blocks / row-block strips via Rayon on native targets while preserving bit-exact
/// outputs and deterministic `f32::max` error reduction between 1-thread and N-thread runs.
pub fn pack_q4_grid(w: &[f32], dims: &[usize], blk: usize, rows: bool, s32: bool) -> (Vec<u8>, Vec<u8>, f32) {
    assert!(blk > 0, "pack_q4_grid: block size must be > 0");
    let n = w.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let mut codes = vec![0u8; n.div_ceil(2)];

    if !rows {
        #[cfg(not(target_family = "wasm"))]
        let par = {
            let nsb = n.div_ceil(blk);
            rayon::current_num_threads() > 1 && n >= 16_384 && nsb >= 32
        };
        #[cfg(target_family = "wasm")]
        let par = false;

        let amax: Vec<f32> = if par {
            #[cfg(not(target_family = "wasm"))]
            {
                use rayon::prelude::*;
                w.par_chunks(blk).map(|b| b.iter().fold(0f32, |m, &x| m.max(x.abs()))).collect()
            }
            #[cfg(target_family = "wasm")]
            unreachable!()
        } else {
            w.chunks(blk).map(|b| b.iter().fold(0f32, |m, &x| m.max(x.abs()))).collect()
        };
        let wmax = amax.iter().fold(0f32, |m, &a| m.max(a)).max(1e-30);
        let (sc, sb) = encode_scales(&amax, s32);

        if blk.is_multiple_of(2) {
            let code_blk = blk / 2;
            let encode_blk = |b: &[f32], s: f32, dst: &mut [u8]| -> f32 {
                let mut err = 0f32;
                for (pair_idx, bp) in b.chunks(2).enumerate() {
                    let q0 = if s > 0.0 { (bp[0] / s).round().clamp(-7.0, 7.0) } else { 0.0 };
                    err = err.max((q0 * s - bp[0]).abs() / wmax);
                    let mut byte = (q0 as i32 + 8) as u8 & 0x0f;
                    if bp.len() == 2 {
                        let q1 = if s > 0.0 { (bp[1] / s).round().clamp(-7.0, 7.0) } else { 0.0 };
                        err = err.max((q1 * s - bp[1]).abs() / wmax);
                        byte |= ((q1 as i32 + 8) as u8 & 0x0f) << 4;
                    }
                    dst[pair_idx] = byte;
                }
                err
            };
            let errs: Vec<f32> = if par {
                #[cfg(not(target_family = "wasm"))]
                {
                    use rayon::prelude::*;
                    w.par_chunks(blk)
                        .zip(sc.par_iter())
                        .zip(codes.par_chunks_mut(code_blk))
                        .map(|((b, &s), dst)| encode_blk(b, s, dst))
                        .collect()
                }
                #[cfg(target_family = "wasm")]
                unreachable!()
            } else {
                w.chunks(blk)
                    .zip(sc.iter())
                    .zip(codes.chunks_mut(code_blk))
                    .map(|((b, &s), dst)| encode_blk(b, s, dst))
                    .collect()
            };
            let err = errs.into_iter().fold(0f32, f32::max);
            return (codes, sb, err);
        }

        let mut err = 0f32;
        for (i, &x) in w.iter().enumerate() {
            let s = sc[i / blk];
            let q = if s > 0.0 { (x / s).round().clamp(-7.0, 7.0) } else { 0.0 };
            err = err.max((q * s - x).abs() / wmax);
            let c = (q as i32 + 8) as u8 & 0x0f;
            codes[i / 2] |= if i.is_multiple_of(2) { c } else { c << 4 };
        }
        return (codes, sb, err);
    }

    // Row-block layout ("q4r"): rank-2 [K, N], one scale per (k / blk, col).
    assert_eq!(dims.len(), 2, "pack_q4_grid: row-block int4 needs a rank-2 tensor");
    let (kk, cols) = (dims[0], dims[1]);
    assert_eq!(kk.checked_mul(cols), Some(n), "pack_q4_grid: dims product must match w.len()");
    let n_rblocks = kk.div_ceil(blk);
    let nsb = n_rblocks * cols;
    let strip_elems = blk.checked_mul(cols).expect("pack_q4_grid: strip overflow");
    #[cfg(not(target_family = "wasm"))]
    let par = rayon::current_num_threads() > 1 && n >= 16_384 && n_rblocks > 1;
    #[cfg(target_family = "wasm")]
    let par = false;

    let mut amax = vec![0f32; nsb];
    let compute_strip_amax = |(dst_amax, w_strip): (&mut [f32], &[f32])| {
        for row in w_strip.chunks_exact(cols) {
            for (m, &x) in dst_amax.iter_mut().zip(row) {
                *m = m.max(x.abs());
            }
        }
    };
    if par {
        #[cfg(not(target_family = "wasm"))]
        {
            use rayon::prelude::*;
            amax.par_chunks_exact_mut(cols).zip(w.par_chunks(strip_elems)).for_each(compute_strip_amax);
        }
    } else {
        amax.chunks_exact_mut(cols).zip(w.chunks(strip_elems)).for_each(compute_strip_amax);
    }
    let wmax = amax.iter().fold(0f32, |m, &a| m.max(a)).max(1e-30);
    let (sc, sb) = encode_scales(&amax, s32);

    if strip_elems.is_multiple_of(2) {
        let strip_bytes = strip_elems / 2;
        let encode_strip = |w_strip: &[f32], sc_strip: &[f32], dst_codes: &mut [u8]| -> f32 {
            let mut err = 0f32;
            let mut col = 0usize;
            for (pair_idx, wp) in w_strip.chunks(2).enumerate() {
                let s0 = sc_strip[col];
                let q0 = if s0 > 0.0 { (wp[0] / s0).round().clamp(-7.0, 7.0) } else { 0.0 };
                err = err.max((q0 * s0 - wp[0]).abs() / wmax);
                let mut byte = (q0 as i32 + 8) as u8 & 0x0f;
                col += 1;
                if col == cols {
                    col = 0;
                }
                if wp.len() == 2 {
                    let s1 = sc_strip[col];
                    let q1 = if s1 > 0.0 { (wp[1] / s1).round().clamp(-7.0, 7.0) } else { 0.0 };
                    err = err.max((q1 * s1 - wp[1]).abs() / wmax);
                    byte |= ((q1 as i32 + 8) as u8 & 0x0f) << 4;
                    col += 1;
                    if col == cols {
                        col = 0;
                    }
                }
                dst_codes[pair_idx] = byte;
            }
            err
        };
        let errs: Vec<f32> = if par {
            #[cfg(not(target_family = "wasm"))]
            {
                use rayon::prelude::*;
                w.par_chunks(strip_elems)
                    .zip(sc.par_chunks_exact(cols))
                    .zip(codes.par_chunks_mut(strip_bytes))
                    .map(|((ws, ss), cs)| encode_strip(ws, ss, cs))
                    .collect()
            }
            #[cfg(target_family = "wasm")]
            unreachable!()
        } else {
            w.chunks(strip_elems)
                .zip(sc.chunks_exact(cols))
                .zip(codes.chunks_mut(strip_bytes))
                .map(|((ws, ss), cs)| encode_strip(ws, ss, cs))
                .collect()
        };
        let err = errs.into_iter().fold(0f32, f32::max);
        return (codes, sb, err);
    }

    // Both `blk` and `cols` odd: nibble boundaries cross strip edges, so pack serially.
    let mut err = 0f32;
    for (i, &x) in w.iter().enumerate() {
        let s = sc[(i / cols / blk) * cols + i % cols];
        let q = if s > 0.0 { (x / s).round().clamp(-7.0, 7.0) } else { 0.0 };
        err = err.max((q * s - x).abs() / wmax);
        let c = (q as i32 + 8) as u8 & 0x0f;
        codes[i / 2] |= if i.is_multiple_of(2) { c } else { c << 4 };
    }
    (codes, sb, err)
}

/// Packs a module whose weights already sit on a QAT int4 grid (symmetric codes `-7..=7`, `absmax/7` scale per 32
/// values; Linear `[K, N]` blocked along `K`, Conv / Embedding along the last axis). Each float tensor of rank >= 2
/// is stored in the first layout that reproduces it within `tol` (relative to its max |w|): row blocks (rank 2),
/// then last-axis blocks; anything off-grid stays raw f32. `s32`: f32 scales (exact) instead of f16.
/// Returns `(file_bytes, [row_block, last_axis, raw_float] counts, max_regrid_error)`.
pub fn write_qat<M: Module + ModuleSnapshot>(m: &M, s32: bool, tol: f32) -> Result<(Vec<u8>, [usize; 3], f32), String> {
    const BLK: usize = 32;
    let mut header = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    let (mut cnt, mut worst) = ([0usize; 3], 0f32);
    for t in m.collect(None, None, false) {
        let (name, dtype, shape) = (t.name.clone(), t.dtype, t.shape.clone());
        let dims: Vec<usize> = shape.iter().copied().collect();
        let off = payload.len();
        let mut done = false;
        if dtype == DType::F32 && dims.len() >= 2 {
            let w = bridge::to_data(&t)
                .map_err(|e| format!("{name}: {e:?}"))?
                .try_to_vec::<f32>()
                .map_err(|e| format!("{name}: {e:?}"))?;
            let last = *dims.last().unwrap();
            let mut cands = Vec::new();
            if dims.len() == 2 {
                cands.push((true, BLK));
            }
            if last.is_multiple_of(BLK) {
                cands.push((false, BLK));
            } else if last < BLK && last > 0 {
                cands.push((false, last));
            }
            for (rows, blk) in cands {
                let (codes, sb, err) = pack_q4_grid(&w, &dims, blk, rows, s32);
                if err <= tol {
                    payload.extend_from_slice(&codes);
                    payload.extend_from_slice(&sb);
                    let mut h = json!({"name": name, "kind": if rows { "q4r" } else { "q4" }, "shape": dims, "block": blk,
                        "off": off, "len": payload.len() - off});
                    if s32 {
                        h["scale"] = json!("f32");
                    }
                    header.push(h);
                    cnt[if rows { 0 } else { 1 }] += 1;
                    worst = worst.max(err);
                    done = true;
                    break;
                }
            }
        }
        if !done {
            let bytes = t.to_bytes().map_err(|e| format!("{name}: {e:?}"))?;
            payload.extend_from_slice(&bytes);
            header.push(json!({"name": name, "kind": "raw", "dtype": dtype, "shape": dims, "off": off, "len": payload.len() - off}));
            if dtype == DType::F32 && dims.len() >= 2 {
                cnt[2] += 1;
            }
        }
    }
    let h = serde_json::to_vec(&Value::Array(header)).map_err(|e| e.to_string())?;
    let hlen = u32::try_from(h.len()).map_err(|_| "ZQ4 header exceeds u32::MAX".to_string())?;
    let mut out = Vec::with_capacity(8 + h.len() + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&payload);
    Ok((out, cnt, worst))
}

/// One tensor of a ZQ4 file: `off`/`len` index the payload (after the header).
struct Entry {
    name: String,
    dims: Vec<usize>,
    /// `Some(block)` for packed int4, `None` for raw bytes of `dtype`.
    block: Option<usize>,
    /// Int4 layout, see [`Fmt`].
    fmt: Fmt,
    dtype: Option<DType>,
    off: usize,
    len: usize,
}

/// Parses the header; returns the entries and the payload's start offset in `bytes`.
fn entries(bytes: &[u8]) -> Result<(Vec<Entry>, usize), String> {
    if !is_zq4(bytes) {
        return Err("not a ZQ4 file".into());
    }
    let hl = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let hdr_end = 8usize.checked_add(hl).ok_or("ZQ4 header length overflow")?;
    let hdr = bytes.get(8..hdr_end).ok_or("ZQ4 header out of range")?;
    let header: Vec<Value> = serde_json::from_slice(hdr).map_err(|e| e.to_string())?;
    let payload = bytes.len() - hdr_end;
    let mut out = Vec::with_capacity(header.len());
    for e in &header {
        let name = e["name"].as_str().ok_or("name")?.to_string();
        let dims: Vec<usize> = serde_json::from_value(e["shape"].clone()).map_err(|e| e.to_string())?;
        let off = usize::try_from(e["off"].as_u64().ok_or("off")?).map_err(|_| format!("{name}: off overflow"))?;
        let len = usize::try_from(e["len"].as_u64().ok_or("len")?).map_err(|_| format!("{name}: len overflow"))?;
        if off.checked_add(len).is_none_or(|end| end > payload) {
            return Err(format!("{name}: payload out of range"));
        }
        let (block, fmt, dtype) = if e["kind"] == "q4" || e["kind"] == "q4r" {
            let blk =
                usize::try_from(e["block"].as_u64().ok_or("block")?).map_err(|_| format!("{name}: block overflow"))?;
            if blk == 0 {
                return Err(format!("{name}: zero int4 block size"));
            }
            let rows = e["kind"] == "q4r";
            if rows && dims.len() != 2 {
                return Err(format!("{name}: row-block int4 needs a rank-2 tensor"));
            }
            let fmt = Fmt { cols: if rows { dims[1] } else { 0 }, s32: e["scale"] == "f32" };
            let n: usize = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or("dims overflow")?;
            let n_scales = fmt.n_scales(&dims, blk).ok_or_else(|| format!("{name}: scale count overflow"))?;
            let scale_bytes =
                fmt.scale_bytes().checked_mul(n_scales).ok_or_else(|| format!("{name}: scale overflow"))?;
            let need =
                n.div_ceil(2).checked_add(scale_bytes).ok_or_else(|| format!("{name}: payload size overflow"))?;
            if len < need {
                return Err(format!("{name}: truncated int4 payload"));
            }
            (Some(blk), fmt, None)
        } else {
            (None, Fmt::default(), Some(serde_json::from_value(e["dtype"].clone()).map_err(|e| e.to_string())?))
        };
        out.push(Entry { name, dims, block, fmt, dtype, off, len });
    }
    Ok((out, hdr_end))
}

/// One int4 tensor kept packed: two codes per byte (low nibble first) and one f16/f32 scale per `block` values,
/// sliced zero-copy out of the ZQ4 bytes (a memory map stays file-backed). [`Self::dequantize_into`] gives
/// exactly the f32 values [`apply`] builds.
#[derive(Clone)]
pub struct PackedQ4 {
    pub dims: Vec<usize>,
    pub block: usize,
    fmt: Fmt,
    codes: bytes::Bytes,
    scales: bytes::Bytes,
}

/// Int4 layout. Default (`cols == 0`, f16): one scale per `block` consecutive values along the last axis.
/// `cols > 0` (`"q4r"`, rank-2 `[K, N]`, e.g. a Burn Linear weight): one scale per `block` rows of each column,
/// scales stored `[ceil(K / block), N]` row-major. `s32`: f32 scales instead of f16.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Fmt {
    cols: usize,
    s32: bool,
}

impl Fmt {
    fn scale_bytes(self) -> usize {
        if self.s32 { 4 } else { 2 }
    }
    fn n_scales(self, dims: &[usize], blk: usize) -> Option<usize> {
        if blk == 0 {
            return None;
        }
        if self.cols > 0 {
            dims.first()?.div_ceil(blk).checked_mul(*dims.get(1)?)
        } else {
            dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).map(|n| n.div_ceil(blk))
        }
    }
    /// The original ZQ4 layout (fast decoders below).
    fn plain(self) -> bool {
        self.cols == 0 && !self.s32
    }
}

fn scale_at(scales: &[u8], s32: bool, b: usize) -> f32 {
    if s32 {
        f32::from_le_bytes([scales[4 * b], scales[4 * b + 1], scales[4 * b + 2], scales[4 * b + 3]])
    } else {
        f16::from_bits(u16::from_le_bytes([scales[2 * b], scales[2 * b + 1]])).to_f32()
    }
}

/// Any layout: values `start..start + out.len()` (row-major over `dims`).
fn decode_any(codes: &[u8], scales: &[u8], fmt: Fmt, blk: usize, start: usize, out: &mut [f32]) {
    if fmt.plain() && start.is_multiple_of(blk) && blk.is_multiple_of(2) {
        decode_blocks(codes, scales, blk, start / blk, out);
        return;
    }
    if fmt.cols == 0 {
        for (j, o) in out.iter_mut().enumerate() {
            let i = start + j;
            let c = if i.is_multiple_of(2) { codes[i / 2] & 0x0f } else { codes[i / 2] >> 4 };
            *o = LUT[c as usize] * scale_at(scales, fmt.s32, i / blk);
        }
        return;
    }
    // Row blocks: walk row segments; one scale per column, shared by `blk` consecutive rows.
    let n = fmt.cols;
    let mut j = 0;
    while j < out.len() {
        let i = start + j;
        let (k, c0) = (i / n, i % n);
        let seg = (n - c0).min(out.len() - j);
        let sb = (k / blk) * n + c0;
        let o = &mut out[j..j + seg];
        #[cfg(target_arch = "aarch64")]
        if fmt.s32 && i.is_multiple_of(2) && seg.is_multiple_of(4) {
            use std::arch::aarch64::*;
            let cb = &codes[i / 2..i / 2 + seg / 2];
            let sv = &scales[4 * sb..4 * (sb + seg)];
            for (o4, (c2, s4)) in o.chunks_exact_mut(4).zip(cb.chunks_exact(2).zip(sv.chunks_exact(16))) {
                let v = [
                    (c2[0] & 0x0f) as i32 - 8,
                    (c2[0] >> 4) as i32 - 8,
                    (c2[1] & 0x0f) as i32 - 8,
                    (c2[1] >> 4) as i32 - 8,
                ];
                // SAFETY: `v` has 4 i32s, `s4` has 16 bytes loaded via 1-byte-aligned `vld1q_u8` and
                // reinterpreted as 4 little-endian f32s, and `o4` has 4 writable f32s.
                unsafe {
                    let q4 = vcvtq_f32_s32(vld1q_s32(v.as_ptr()));
                    let s = vreinterpretq_f32_u8(vld1q_u8(s4.as_ptr()));
                    vst1q_f32(o4.as_mut_ptr(), vmulq_f32(q4, s));
                }
            }
            j += seg;
            continue;
        }
        for (t, ov) in o.iter_mut().enumerate() {
            let ii = i + t;
            let c = if ii.is_multiple_of(2) { codes[ii / 2] & 0x0f } else { codes[ii / 2] >> 4 };
            *ov = LUT[c as usize] * scale_at(scales, fmt.s32, sb + t);
        }
        j += seg;
    }
}

/// Code -> value before scaling (`codes` are `q + 8`).
const LUT: [f32; 16] = [-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

impl PackedQ4 {
    fn new(src: &bytes::Bytes, payload: usize, e: &Entry, block: usize) -> Self {
        let n: usize = e.dims.iter().product();
        let start = payload + e.off;
        let nc = n.div_ceil(2);
        let sl = e.fmt.scale_bytes() * e.fmt.n_scales(&e.dims, block).expect("validated in entries");
        PackedQ4 {
            dims: e.dims.clone(),
            block,
            fmt: e.fmt,
            codes: src.slice(start..start + nc),
            scales: src.slice(start + nc..start + nc + sl),
        }
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes held (codes + scales).
    pub fn size(&self) -> usize {
        self.codes.len() + self.scales.len()
    }

    /// Expands the whole tensor into `out` (`len == self.len()`); parallel over the rayon pool natively.
    pub fn dequantize_into(&self, out: &mut [f32]) {
        assert_eq!(out.len(), self.len(), "PackedQ4::dequantize_into: output length");
        if !self.fmt.plain() {
            #[cfg(not(target_family = "wasm"))]
            {
                let per = self.dims.last().copied().unwrap_or(1).max(1).saturating_mul(64);
                if rayon::current_num_threads() > 1 && out.len() >= (1 << 16) && out.len() > per {
                    use rayon::prelude::*;
                    out.par_chunks_mut(per)
                        .enumerate()
                        .for_each(|(i, o)| decode_any(&self.codes, &self.scales, self.fmt, self.block, i * per, o));
                    return;
                }
            }
            decode_any(&self.codes, &self.scales, self.fmt, self.block, 0, out);
            return;
        }
        decode(&self.codes, &self.scales, self.block, out);
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut w = vec![0f32; self.len()];
        self.dequantize_into(&mut w);
        w
    }

    /// Expands values `start..start + out.len()` (row-major) into `out`, single-threaded; produces the exact same
    /// f32 values as [`Self::dequantize_into`].
    pub fn dequantize_range(&self, start: usize, out: &mut [f32]) {
        let end = start.checked_add(out.len()).expect("PackedQ4::dequantize_range: overflow");
        assert!(end <= self.len(), "PackedQ4::dequantize_range: out of range");
        let blk = self.block;
        if !self.fmt.plain() {
            decode_any(&self.codes, &self.scales, self.fmt, blk, start, out);
            return;
        }
        if start.is_multiple_of(blk) && blk.is_multiple_of(2) {
            decode_blocks(&self.codes, &self.scales, blk, start / blk, out);
        } else {
            for (j, o) in out.iter_mut().enumerate() {
                let i = start + j;
                let c = if i.is_multiple_of(2) { self.codes[i / 2] & 0x0f } else { self.codes[i / 2] >> 4 };
                *o = LUT[c as usize] * scale(&self.scales, i / blk);
            }
        }
    }
}

fn scale(scales: &[u8], b: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([scales[2 * b], scales[2 * b + 1]])).to_f32()
}

/// Decodes blocks `b0..` into `out` (whole blocks, except a short last one).
fn decode_blocks(codes: &[u8], scales: &[u8], blk: usize, b0: usize, out: &mut [f32]) {
    if blk.is_multiple_of(2) {
        // Every block starts on a byte boundary: one scale, then `blk / 2` bytes of two codes.
        for (bi, ob) in out.chunks_mut(blk).enumerate() {
            let b = b0 + bi;
            let s = scale(scales, b);
            let c0 = b * blk / 2;
            let nb = ob.len().div_ceil(2);
            #[cfg(target_arch = "aarch64")]
            if ob.len().is_multiple_of(16) {
                // 16 codes (8 bytes) per step: `(code - 8) * s`, bit-exact with the LUT path.
                use std::arch::aarch64::*;
                for (o16, c8) in ob.as_chunks_mut::<16>().0.iter_mut().zip(codes[c0..c0 + nb].as_chunks::<8>().0) {
                    // SAFETY: `c8` has 8 readable bytes, `o16` has 16 writable floats.
                    unsafe {
                        let v = vld1_u8(c8.as_ptr());
                        let (lo, hi) = (vand_u8(v, vdup_n_u8(0x0f)), vshr_n_u8::<4>(v));
                        let q = vsubq_s8(
                            vreinterpretq_s8_u8(vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi))),
                            vdupq_n_s8(8),
                        );
                        let (h0, h1) = (vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q));
                        let p = o16.as_mut_ptr();
                        let f = |x: int32x4_t| vmulq_n_f32(vcvtq_f32_s32(x), s);
                        vst1q_f32(p, f(vmovl_s16(vget_low_s16(h0))));
                        vst1q_f32(p.add(4), f(vmovl_high_s16(h0)));
                        vst1q_f32(p.add(8), f(vmovl_s16(vget_low_s16(h1))));
                        vst1q_f32(p.add(12), f(vmovl_high_s16(h1)));
                    }
                }
                continue;
            }
            for (pair, &c) in ob.chunks_mut(2).zip(&codes[c0..c0 + nb]) {
                pair[0] = LUT[(c & 0x0f) as usize] * s;
                if let Some(h) = pair.get_mut(1) {
                    *h = LUT[(c >> 4) as usize] * s;
                }
            }
        }
    } else {
        for (j, o) in out.iter_mut().enumerate() {
            let i = b0 * blk + j;
            let c = if i.is_multiple_of(2) { codes[i / 2] & 0x0f } else { codes[i / 2] >> 4 };
            *o = LUT[c as usize] * scale(scales, i / blk);
        }
    }
}

/// Int4 codes + f16 block scales -> f32 (`out.len()` values). Parallel over the rayon pool natively.
fn decode(codes: &[u8], scales: &[u8], blk: usize, out: &mut [f32]) {
    #[cfg(not(target_family = "wasm"))]
    {
        let n = out.len();
        let t = rayon::current_num_threads();
        if t > 1 && n >= 1 << 16 {
            use rayon::prelude::*;
            let per = (n / (4 * t)).div_ceil(blk).max(1) * blk;
            out.par_chunks_mut(per).enumerate().for_each(|(i, o)| decode_blocks(codes, scales, blk, i * per / blk, o));
            return;
        }
    }
    decode_blocks(codes, scales, blk, 0, out);
}

/// For f16 GPU builds (`half`), converts f32 tensors to f16 on the CPU one tensor at a time so peak host/device
/// memory stays bounded on memory-constrained mobile devices.
fn gpu_half(d: TensorData, half: bool) -> TensorData {
    if half && d.dtype() == DType::F32 { d.convert::<burn::tensor::f16>() } else { d }
}

/// The ZQ4 bytes: borrowed (raw tensors are copied) or a shared owner such as a memory map (raw tensors are
/// zero-copy slices when aligned).
#[derive(Clone, Copy)]
enum Src<'a> {
    Slice(&'a [u8]),
    Shared(&'a bytes::Bytes),
}

impl std::ops::Deref for Src<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Src::Slice(s) => s,
            Src::Shared(b) => b,
        }
    }
}

/// Burn tensors for `es` (int4 decoded to f32, or to f16 with `half`; raw tensors as slices of a shared `src`,
/// else copied).
fn tensors(src: Src, payload: usize, es: &[&Entry], half: bool) -> Vec<PackTensor> {
    es.iter()
        .map(|e| {
            let start = payload + e.off;
            match (e.block, e.dtype) {
                (Some(blk), _) => {
                    let n: usize = e.dims.iter().product();
                    let (codes, scales) = src[start..start + e.len].split_at(n.div_ceil(2));
                    let mut w = vec![0f32; n];
                    if e.fmt.plain() {
                        decode(codes, scales, blk, &mut w);
                    } else {
                        decode_any(codes, scales, e.fmt, blk, 0, &mut w);
                    }
                    bridge::from_data(gpu_half(TensorData::new(w, e.dims.clone()), half), e.name.clone(), None)
                }
                (None, Some(DType::F32) | None) if half => {
                    let raw = Bytes::from_bytes_vec(src[start..start + e.len].to_vec());
                    let d = TensorData::from_bytes(raw, e.dims.clone(), DType::F32);
                    bridge::from_data(gpu_half(d, half), e.name.clone(), None)
                }
                (None, dtype) => {
                    let dtype = dtype.unwrap_or(DType::F32);
                    let aligned = (src.as_ptr() as usize + start).is_multiple_of(dtype.size().max(1));
                    let raw = match src {
                        Src::Shared(b) if aligned => {
                            Bytes::from_shared(b.slice(start..start + e.len), burn::tensor::AllocationProperty::File)
                        }
                        _ => Bytes::from_bytes_vec(src[start..start + e.len].to_vec()),
                    };
                    PackTensor::new(e.name.clone(), dtype, e.dims.clone(), None, raw)
                }
            }
        })
        .collect()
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
            "ZQ4 apply: {} tensors match no parameter (first: {:?})",
            r.unused.len(),
            r.unused.first()
        ));
    }
    if !missing.is_empty() || !r.errors.is_empty() {
        return Err(format!(
            "ZQ4 apply: {} missing, {} errors (first: {:?} {:?})",
            missing.len(),
            r.errors.len(),
            missing.first(),
            r.errors.first()
        ));
    }
    Ok(())
}

/// Loads a ZQ4 file into `m`: int4 tensors become f32, raw tensors keep their dtype.
pub fn apply<M: Module + ModuleSnapshot>(m: &mut M, bytes: &[u8]) -> Result<(), String> {
    apply_with(m, bytes, false)
}

/// [`apply`]; with `half` (f16 GPU builds) every f32 tensor is converted to f16 on the CPU, one at a time.
pub fn apply_with<M: Module + ModuleSnapshot>(m: &mut M, bytes: &[u8], half: bool) -> Result<(), String> {
    let (es, payload) = entries(bytes)?;
    apply_tensors(m, tensors(Src::Slice(bytes), payload, &es.iter().collect::<Vec<_>>(), half), &|_| false, false)
}

/// [`apply_with`] from shared bytes (e.g. a memory map): raw tensors reference `src` when aligned; int4 tensors
/// are expanded as in [`apply`].
pub fn apply_shared<M: Module + ModuleSnapshot>(m: &mut M, src: &bytes::Bytes, half: bool) -> Result<(), String> {
    let (es, payload) = entries(src)?;
    apply_tensors(m, tensors(Src::Shared(src), payload, &es.iter().collect::<Vec<_>>(), half), &|_| false, false)
}

/// Like [`apply`], but rank-2 int4 `*.weight` tensors (Linear weights) stay packed and are returned keyed by
/// module path (name without `.weight`), leaving their parameters uninitialized in `m`.
pub fn apply_packed<M: Module + ModuleSnapshot>(
    m: &mut M,
    src: &bytes::Bytes,
) -> Result<std::collections::HashMap<String, PackedQ4>, String> {
    apply_packed_with(m, src, false)
}

/// [`apply_packed`] with the f16 conversion of [`apply_with`].
pub fn apply_packed_with<M: Module + ModuleSnapshot>(
    m: &mut M,
    src: &bytes::Bytes,
    half: bool,
) -> Result<std::collections::HashMap<String, PackedQ4>, String> {
    let (es, payload) = entries(src)?;
    let packed = |e: &Entry| e.block.is_some() && e.dims.len() == 2 && e.name.ends_with(".weight");
    let rest: Vec<&Entry> = es.iter().filter(|e| !packed(e)).collect();
    let mut keep = std::collections::HashMap::new();
    for e in es.iter().filter(|e| packed(e)) {
        if keep.insert(e.name.clone(), PackedQ4::new(src, payload, e, e.block.unwrap_or(1))).is_some() {
            return Err(format!("ZQ4 apply_packed: duplicate packed weight {:?}", e.name));
        }
    }
    apply_tensors(m, tensors(Src::Shared(src), payload, &rest, half), &|p| keep.contains_key(p), false)?;
    Ok(keep.into_iter().map(|(k, v)| (k.strip_suffix(".weight").unwrap_or(&k).to_string(), v)).collect())
}

/// Expands and applies packed tensors that turned out not to be Linear weights (key = module path).
pub fn apply_packed_rest<M: Module + ModuleSnapshot>(
    m: &mut M,
    rest: std::collections::HashMap<String, PackedQ4>,
) -> Result<(), String> {
    if rest.is_empty() {
        return Ok(());
    }
    let ts = rest
        .into_iter()
        .map(|(k, q)| bridge::from_data(TensorData::new(q.to_vec(), q.dims.clone()), format!("{k}.weight"), None))
        .collect();
    apply_tensors(m, ts, &|_| true, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{Linear, LinearConfig};
    use burn::tensor::Device;

    fn weights(m: &Linear) -> Vec<f32> {
        m.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn pack_q4_blocks_parallel_matches_serial_bit_exact() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for &(n, blk, clip) in &[
            (32_768usize, 32usize, false),
            (32_768, 32, true),
            (32_773, 32, false),
            (32_773, 32, true),
            (16_400, 16, true),
        ] {
            let orig: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let mut w = orig.clone();
            if clip {
                crate::quant::clip_blocks(&mut w, blk, 7.0);
            }
            let r1 = p1.install(|| pack_q4_blocks(&w, &orig, blk));
            let r4 = p4.install(|| pack_q4_blocks(&w, &orig, blk));
            assert_eq!(r1.0, r4.0, "codes mismatch n={n} blk={blk} clip={clip}");
            assert_eq!(r1.1, r4.1, "scales mismatch n={n} blk={blk} clip={clip}");
            assert_eq!(r1.2.to_bits(), r4.2.to_bits(), "err mismatch n={n} blk={blk} clip={clip}");
            assert_eq!(r1.3.to_bits(), r4.3.to_bits(), "energy mismatch n={n} blk={blk} clip={clip}");
        }
    }

    #[test]
    fn pack_q4_grid_parallel_matches_serial_bit_exact() {
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let cases: &[(&[usize], usize, bool, bool)] = &[
            (&[512, 64], 32, false, false),
            (&[512, 64], 32, false, true),
            (&[512, 65], 32, false, false),
            (&[512, 64], 32, true, false),
            (&[512, 64], 32, true, true),
            (&[513, 65], 32, true, false),
            (&[513, 65], 32, true, true),
        ];
        for &(dims, blk, rows, s32) in cases {
            let n: usize = dims.iter().product();
            let w: Vec<f32> = (0..n).map(|_| lcg(&mut seed)).collect();
            let r1 = p1.install(|| pack_q4_grid(&w, dims, blk, rows, s32));
            let r4 = p4.install(|| pack_q4_grid(&w, dims, blk, rows, s32));
            assert_eq!(r1.0, r4.0, "codes mismatch dims={dims:?} rows={rows} s32={s32}");
            assert_eq!(r1.1, r4.1, "scales mismatch dims={dims:?} rows={rows} s32={s32}");
            assert_eq!(r1.2.to_bits(), r4.2.to_bits(), "err mismatch dims={dims:?} rows={rows} s32={s32}");
        }
    }

    /// The parallel block decode reproduces the packed weights within one int4 step of each block.
    #[test]
    fn zq4_round_trip_within_one_step() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let src: Linear = LinearConfig::new(96, 40).init(&dev);
        let (bytes, snr, nq, _) = write(&src, 32, false).unwrap();
        assert!(nq >= 1 && snr > 15.0, "snr {snr}");
        let mut dst: Linear = LinearConfig::new(96, 40).init(&dev);
        apply(&mut dst, &bytes).unwrap();
        let (a, b) = (weights(&src), weights(&dst));
        let blk = if 40usize.is_multiple_of(32) { 32 } else { a.len() };
        for (blk_a, blk_b) in a.chunks(blk).zip(b.chunks(blk)) {
            let step = blk_a.iter().fold(0f32, |m, x| m.max(x.abs())) / 7.0;
            for (x, y) in blk_a.iter().zip(blk_b) {
                assert!((x - y).abs() <= step * 0.51 + 1e-3, "{x} vs {y} (step {step})");
            }
        }
    }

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
        let lin = |i, o| if lazy { lazy_linear(i, o, dev) } else { LinearConfig::new(i, o).init(dev) };
        Net {
            a: lin(64, 48),
            inner: Inner { b: lin(256, 512) },
            odd: lin(3, 5),
            emb: burn::nn::EmbeddingConfig::new(10, 32).init(dev),
        }
    }

    struct Owner(Vec<u8>);
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    #[test]
    fn packed_entries_are_zero_copy_slices_and_decode_like_apply() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let (bytes, ..) = write(&net(&dev, false), 16, false).unwrap();
        let owner = Owner(bytes.clone());
        let range = owner.0.as_ptr_range();
        let range = range.start as usize..range.end as usize;
        let src = bytes::Bytes::from_owner(owner);
        let mut m = net(&dev, true);
        let q4 = apply_packed(&mut m, &src).unwrap();
        let mut keys: Vec<_> = q4.keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, ["a", "emb", "inner.b", "odd"]);
        assert_eq!(q4["odd"].block, 15, "odd last axis -> one per-tensor block");
        let mut full = net(&dev, false);
        apply(&mut full, &bytes).unwrap();
        let want = |l: &Linear| weights(l);
        for (k, l) in [("a", &full.a), ("inner.b", &full.inner.b), ("odd", &full.odd)] {
            let q = &q4[k];
            assert!(
                range.contains(&(q.codes.as_ptr() as usize)) && range.contains(&(q.scales.as_ptr() as usize)),
                "{k}: packed codes/scales must point into the source bytes"
            );
            assert_eq!(q.to_vec(), want(l), "{k}: packed decode differs from apply()");
        }
    }

    #[test]
    fn packed_linears_give_bit_identical_outputs_without_materializing() {
        use burn::tensor::{Distribution, Tensor};
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let (bytes, ..) = write(&net(&dev, false), 16, false).unwrap();
        let mut full = net(&dev, false);
        apply(&mut full, &bytes).unwrap();
        static T: crate::fast::Ctx = crate::fast::Ctx::new(crate::fast::Defaults::mobile(false));
        let full = T.take_linears(full);
        let src = bytes::Bytes::from(bytes);
        let mut m = net(&dev, true);
        let mut q4 = apply_packed(&mut m, &src).unwrap();
        let mut m = T.take_packed(m, &mut q4, &mut std::collections::HashMap::new());
        assert_eq!(q4.keys().collect::<Vec<_>>(), ["emb"], "only the Embedding is left over");
        apply_packed_rest(&mut m, q4).unwrap();
        let ev = |e: &burn::nn::Embedding| e.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        assert_eq!(ev(&m.emb), ev(&full.emb));
        for (l_full, l_packed, i) in [(&full.a, &m.a, 64), (&full.inner.b, &m.inner.b, 256), (&full.odd, &m.odd, 3)] {
            let x = Tensor::<3>::random([2, 7, i], Distribution::Normal(0.0, 1.0), &dev);
            let y = |l: &Linear| T.linear(l, x.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert_eq!(y(l_packed), y(l_full), "Linear {i}: packed output differs");
        }
        let (_, int4) = T.cache_bytes();
        assert!(int4 >= (64 * 48 + 256 * 512 + 15) / 2, "int4 cache {int4} B");
    }

    #[test]
    fn shared_raw_tensors_are_zero_copy_and_equal_to_apply() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let (bytes, ..) = write(&net(&dev, false), 16, false).unwrap();
        let (mut views, mut raw) = (0, 0);
        for pad in 0..4 {
            let mut v = vec![0u8; pad];
            v.extend_from_slice(&bytes);
            let owner = Owner(v);
            let range = owner.0.as_ptr_range();
            let range = range.start as usize..range.end as usize;
            let src = bytes::Bytes::from_owner(owner).slice(pad..);
            let (es, payload) = entries(&src).unwrap();
            let es: Vec<&Entry> = es.iter().collect();
            let shared = tensors(Src::Shared(&src), payload, &es, false);
            let borrowed = tensors(Src::Slice(&src), payload, &es, false);
            for (e, (s, t)) in es.iter().zip(shared.into_iter().zip(borrowed)) {
                let (_, dtype, _, _, b) = s.into_parts().unwrap();
                let (_, _, _, _, c) = t.into_parts().unwrap();
                assert!(!range.contains(&(c.as_ptr() as usize)), "borrowed source must be copied");
                assert_eq!(&b[..], &c[..], "same bytes either way");
                if e.block.is_none() && !b.is_empty() {
                    let inside = range.contains(&(b.as_ptr() as usize));
                    let aligned = (src.as_ptr() as usize + payload + e.off).is_multiple_of(dtype.size());
                    assert_eq!(inside, aligned, "{}: zero-copy exactly when aligned", e.name);
                    raw += 1;
                    views += inside as usize;
                }
            }
            let (mut a, mut b) = (net(&dev, false), net(&dev, false));
            apply(&mut a, &bytes).unwrap();
            apply_shared(&mut b, &src, false).unwrap();
            let ev =
                |e: &burn::nn::Embedding| e.weight.val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert_eq!(ev(&a.emb), ev(&b.emb));
            for (x, y) in [(&a.a, &b.a), (&a.inner.b, &b.inner.b), (&a.odd, &b.odd)] {
                assert_eq!(weights(x), weights(y));
                let bias = |l: &Linear| {
                    l.bias.as_ref().unwrap().val().into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
                };
                assert_eq!(bias(x), bias(y), "pad {pad}");
            }
        }
        assert!(views > 0 && views < raw, "zero-copy views {views} of {raw} raw tensors");
    }

    #[test]
    fn unknown_tensor_in_rest_is_an_error() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let (bytes, ..) = write(&net(&dev, false), 16, false).unwrap();
        let src = bytes::Bytes::from(bytes);
        let mut m = net(&dev, false);
        let mut q4 = apply_packed(&mut m, &src).unwrap();
        let q = q4.remove("a").unwrap();
        q4.insert("nope".into(), q);
        assert!(apply_packed_rest(&mut m, q4).is_err());
    }

    #[test]
    #[ignore = "timing only; run in release"]
    fn dequant_throughput() {
        let (k, n, blk) = (512usize, 1920usize, 16usize);
        let codes: Vec<u8> = (0..k * n / 2).map(|i| (i * 37 % 251) as u8).collect();
        let scales: Vec<u8> =
            (0..k * n / blk).flat_map(|i| f16::from_f32(0.01 + i as f32 * 1e-6).to_bits().to_le_bytes()).collect();
        let mut out = vec![0f32; k * n];
        for (label, threads) in [("1 thread", 1usize), ("pool", rayon::current_num_threads())] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                decode(&codes, &scales, blk, &mut out);
                let t = std::time::Instant::now();
                let reps = 200;
                for _ in 0..reps {
                    decode(&codes, &scales, blk, &mut out);
                }
                let s = t.elapsed().as_secs_f64() / reps as f64;
                eprintln!(
                    "{label} ({threads}): {:.1} us per 512x1920 weight, {:.2} G values/s",
                    s * 1e6,
                    (k * n) as f64 / s / 1e9
                );
            });
        }
        std::hint::black_box(&out);
    }

    #[test]
    fn block_decode_matches_lut_formula() {
        for &(blk, n) in &[(16usize, 16usize * 37), (32, 32 * 5), (48, 48 * 3 + 16), (6, 60)] {
            let codes: Vec<u8> = (0..n.div_ceil(2)).map(|i| (i * 73 % 256) as u8).collect();
            let scales: Vec<u8> = (0..n.div_ceil(blk))
                .flat_map(|i| f16::from_f32(0.013 * (i as f32 + 1.0)).to_bits().to_le_bytes())
                .collect();
            let mut out = vec![0f32; n];
            decode_blocks(&codes, &scales, blk, 0, &mut out);
            for (i, o) in out.iter().enumerate() {
                let c = if i.is_multiple_of(2) { codes[i / 2] & 0x0f } else { codes[i / 2] >> 4 };
                assert_eq!(o.to_bits(), (LUT[c as usize] * scale(&scales, i / blk)).to_bits(), "blk {blk} i {i}");
            }
        }
    }

    #[test]
    fn truncated_payload_is_an_error() {
        let Some(dev) = crate::fast::test_device() else {
            return;
        };
        let src: Linear = LinearConfig::new(64, 8).init(&dev);
        let (bytes, ..) = write(&src, 32, false).unwrap();
        let mut dst: Linear = LinearConfig::new(64, 8).init(&dev);
        assert!(apply(&mut dst, &bytes[..bytes.len() - 40]).is_err());
    }

    #[test]
    fn entries_rejects_crafted_overflow_and_zero_block() {
        let build = |header: Value| {
            let h = serde_json::to_vec(&header).unwrap();
            let mut buf = Vec::with_capacity(8 + h.len() + 64);
            buf.extend_from_slice(MAGIC);
            buf.extend_from_slice(&(h.len() as u32).to_le_bytes());
            buf.extend_from_slice(&h);
            buf.extend_from_slice(&[0u8; 64]);
            buf
        };
        let huge_q4 = build(json!([{
            "name": "w.weight",
            "kind": "q4",
            "shape": [1_000_000_000_000u64, 1_000_000_000_000u64],
            "block": 32,
            "off": 0,
            "len": 64
        }]));
        assert!(entries(&huge_q4).is_err(), "q4 dims overflow must return Err");

        let huge_q4r = build(json!([{
            "name": "w.weight",
            "kind": "q4r",
            "shape": [1_000_000_000_000u64, 1_000_000_000_000u64],
            "block": 32,
            "off": 0,
            "len": 64
        }]));
        assert!(entries(&huge_q4r).is_err(), "q4r dims/scales overflow must return Err");

        let zero_blk = build(json!([{
            "name": "w.weight",
            "kind": "q4",
            "shape": [4, 4],
            "block": 0,
            "off": 0,
            "len": 64
        }]));
        assert!(entries(&zero_blk).is_err(), "zero block size must return Err");
    }
}
