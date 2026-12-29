//! Pure-safe CPU `Conv2d` fast paths for Burn Flex tensors (100% safe Rust).
//!
//! Dispatches 2D convolutions across 4 specialized paths (all with optional fused bias):
//! 1. **1x1 pointwise** (`kh == 1, kw == 1, stride == [1, 1], pad == 0, groups == 1`):
//!    `simd::dot` for `1x1` spatial (SE blocks), `Ctx::sgemm_nn` for `spatial > 1`.
//! 2. **Depthwise** (`groups == c_in == c_out`): parallel over `(b, c)` with analytic interior
//!    bounds (zero branch in interior), `oh`-outer cache-hot iteration, and specialized unrolled
//!    `3x3` / `5x5` kernels + general fallback.
//! 3. **Small-channel** (`groups == 1 && c_in <= 4`): direct NCHW `oh`-outer accumulation without
//!    `im2col` scratch (ideal for RGB `[B, 3, H, W]` stem convs).
//! 4. **General `k x k`** (`groups >= 1`): row-tiled NCHW `im2col` with thread-local reusable
//!    scratch buffers + `Ctx::sgemm_nn` directly into NCHW output layout (zero NHWC transpose,
//!    zero channel-scatter writeback; `copy_from_slice` scanlines when `stride_w == 1 && dil_w == 1`).

use std::cell::RefCell;
use std::sync::Arc;

use burn::nn::PaddingConfig2d;
use rayon::prelude::*;

use crate::fast::Ctx;

/// Cached `Conv2d` weights and optional bias (`[C_out, C_in / groups, kh, kw]`).
#[derive(Clone)]
pub struct Conv2dW {
    /// Number of output channels (`C_out`).
    pub c_out: usize,
    /// Input channels per group (`C_in / groups`).
    pub c_in_g: usize,
    /// Kernel height.
    pub kh: usize,
    /// Kernel width.
    pub kw: usize,
    /// Contiguous row-major `[c_out, c_in_g, kh, kw]` weights (also `[c_out, c_in_g * kh * kw]`
    /// directly usable by NCHW `im2col` + `sgemm_nn` with zero transposition).
    pub w_nchw: Arc<[f32]>,
    /// Optional 1D bias `[c_out]` taken from `Conv2d.bias`.
    pub bias: Option<Arc<[f32]>>,
}

impl Conv2dW {
    /// Construct a cached `Conv2dW` from raw row-major NCHW weights and optional 1D bias.
    pub fn new(c_out: usize, c_in_g: usize, kh: usize, kw: usize, w_nchw: Vec<f32>, bias: Option<Vec<f32>>) -> Self {
        let expected = c_out
            .checked_mul(c_in_g)
            .and_then(|v| v.checked_mul(kh))
            .and_then(|v| v.checked_mul(kw))
            .expect("Conv2dW: weight dimensions overflow");
        assert_eq!(w_nchw.len(), expected, "Conv2dW: weight length mismatch");
        if let Some(ref b) = bias {
            assert_eq!(b.len(), c_out, "Conv2dW: bias length mismatch");
        }
        Self { c_out, c_in_g, kh, kw, w_nchw: Arc::from(w_nchw), bias: bias.map(Arc::from) }
    }

    /// Resident byte footprint of weights + optional bias.
    pub fn bytes(&self) -> usize {
        (self.w_nchw.len() + self.bias.as_ref().map_or(0, |b| b.len())) * 4
    }
}

/// Exact asymmetric `"same"` padding calculation (`(pad_start, pad_end)`), factoring in `dilation`
/// via effective kernel size `eff_k = dilation * (kernel_size - 1) + 1`.
/// For odd total padding, the extra pixel goes to `pad_end` (bottom / right), matching ONNX/Burn.
#[inline]
fn calculate_same_padding(kernel_size: usize, stride: usize, dilation: usize, size_in: usize) -> (usize, usize) {
    if stride == 0 || kernel_size == 0 || dilation == 0 {
        return (0, 0);
    }
    let eff_k = dilation.saturating_mul(kernel_size.saturating_sub(1)).saturating_add(1);
    let size_out = size_in.div_ceil(stride);
    let total_padding = if size_out > 0 {
        let needed = (size_out - 1).saturating_mul(stride).saturating_add(eff_k);
        needed.saturating_sub(size_in)
    } else {
        0
    };
    let pad_start = total_padding / 2;
    let pad_end = total_padding - pad_start;
    (pad_start, pad_end)
}

/// Compute `((top, bottom), (left, right))` padding pairs for `burn_nn::PaddingConfig2d`.
#[inline]
pub fn padding_2d_pairs(
    padding: &PaddingConfig2d,
    in_h: usize,
    in_w: usize,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
) -> ((usize, usize), (usize, usize)) {
    match *padding {
        PaddingConfig2d::Valid => ((0, 0), (0, 0)),
        PaddingConfig2d::Same => (
            calculate_same_padding(kernel_size[0], stride[0], dilation[0], in_h),
            calculate_same_padding(kernel_size[1], stride[1], dilation[1], in_w),
        ),
        PaddingConfig2d::Explicit(top, left, bottom, right) => ((top, bottom), (left, right)),
    }
}

/// Compute output `[out_h, out_w]` for a 2D convolution; returns `None` if kernel exceeds padded input
/// or if padded spatial dimensions exceed `isize::MAX`.
#[inline]
pub fn output_spatial(
    in_h: usize,
    in_w: usize,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    pad_tb: (usize, usize),
    pad_lr: (usize, usize),
) -> Option<[usize; 2]> {
    if kernel_size[0] == 0
        || kernel_size[1] == 0
        || stride[0] == 0
        || stride[1] == 0
        || dilation[0] == 0
        || dilation[1] == 0
    {
        return None;
    }
    let eff_kh = dilation[0].checked_mul(kernel_size[0] - 1)?.checked_add(1)?;
    let eff_kw = dilation[1].checked_mul(kernel_size[1] - 1)?.checked_add(1)?;
    let padded_h = in_h.checked_add(pad_tb.0)?.checked_add(pad_tb.1)?;
    let padded_w = in_w.checked_add(pad_lr.0)?.checked_add(pad_lr.1)?;
    if padded_h > isize::MAX as usize || padded_w > isize::MAX as usize {
        return None;
    }
    let out_h = padded_h.checked_sub(eff_kh)? / stride[0] + 1;
    let out_w = padded_w.checked_sub(eff_kw)? / stride[1] + 1;
    Some([out_h, out_w])
}

/// Add optional per-channel bias `[c_out]` into NCHW buffer `[c_out, spatial]`.
#[inline]
fn add_bias_nchw(y_batch: &mut [f32], c_out: usize, spatial: usize, bias: Option<&[f32]>) {
    let Some(b) = bias else {
        return;
    };
    debug_assert_eq!(b.len(), c_out);
    for (plane, &bv) in y_batch.chunks_exact_mut(spatial).zip(b) {
        if bv != 0.0 {
            for v in plane {
                *v += bv;
            }
        }
    }
}

/// Parameters for a single 2D convolution invocation on host NCHW slices.
#[derive(Clone, Copy, Debug)]
pub struct Conv2dParams {
    pub batch: usize,
    pub c_in: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub pad_tb: (usize, usize),
    pub pad_lr: (usize, usize),
}

#[derive(Default)]
struct GeneralScratch {
    col: Vec<f32>,
    res: Vec<f32>,
}

thread_local! {
    static GENERAL_SCRATCH: RefCell<GeneralScratch> = const {
        RefCell::new(GeneralScratch { col: Vec::new(), res: Vec::new() })
    };
}

/// Work-stealing-safe RAII TLS scratch guard: moves buffers out of TLS before entering Rayon/GEMM
/// calls (so re-entrant work-stealing can never hit `BorrowMutError`) and restores the larger-capacity
/// allocation back to TLS on drop/unwind.
struct GeneralScratchGuard(GeneralScratch);

impl GeneralScratchGuard {
    fn take() -> Self {
        let buf = GENERAL_SCRATCH
            .try_with(|cell| cell.try_borrow_mut().ok().map(|mut b| std::mem::take(&mut *b)))
            .ok()
            .flatten()
            .unwrap_or_default();
        Self(buf)
    }
}

impl Drop for GeneralScratchGuard {
    fn drop(&mut self) {
        let mine = std::mem::take(&mut self.0);
        let _ = GENERAL_SCRATCH.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if mine.col.capacity() > slot.col.capacity() {
                    slot.col = mine.col;
                }
                if mine.res.capacity() > slot.res.capacity() {
                    slot.res = mine.res;
                }
            }
        });
    }
}

/// Execute 2D convolution on host NCHW slice `x` (`[B, C_in, H_in, W_in]`) with cached `w` and
/// optional fused bias (`bias` overrides/combines with `w.bias` as passed by caller).
/// Returns `(out_vec, [B, C_out, out_h, out_w])`.
pub fn conv2d_host(
    ctx: &Ctx,
    x: &[f32],
    w: &Conv2dW,
    bias: Option<&[f32]>,
    p: Conv2dParams,
    threads: usize,
) -> (Vec<f32>, [usize; 4]) {
    let [out_h, out_w] = output_spatial(p.in_h, p.in_w, [w.kh, w.kw], p.stride, p.dilation, p.pad_tb, p.pad_lr)
        .expect("conv2d_host: invalid convolution spatial dimensions");
    assert!(p.groups > 0, "conv2d_host: groups must be non-zero");
    assert_eq!(
        p.c_in,
        w.c_in_g.checked_mul(p.groups).expect("conv2d_host: c_in overflow"),
        "conv2d_host: c_in mismatch"
    );
    assert_eq!(w.c_out % p.groups, 0, "conv2d_host: c_out not divisible by groups");
    let x_expected = p
        .batch
        .checked_mul(p.c_in)
        .and_then(|v| v.checked_mul(p.in_h))
        .and_then(|v| v.checked_mul(p.in_w))
        .expect("conv2d_host: input size overflow");
    assert_eq!(x.len(), x_expected, "conv2d_host: input length mismatch");
    if let Some(b) = bias {
        assert_eq!(b.len(), w.c_out, "conv2d_host: bias length mismatch");
    }

    let out_len = p
        .batch
        .checked_mul(w.c_out)
        .and_then(|v| v.checked_mul(out_h))
        .and_then(|v| v.checked_mul(out_w))
        .expect("conv2d_host: output size overflow");
    let out_dims = [p.batch, w.c_out, out_h, out_w];
    if out_len == 0 {
        return (Vec::new(), out_dims);
    }

    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    let threads = {
        let _ = threads;
        1usize
    };
    #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
    let threads = threads.clamp(1, rayon::current_num_threads().max(1));

    let mut out = vec![0.0f32; out_len];

    // Path 1: 1x1 pointwise (groups == 1, stride == [1, 1], pad == 0).
    if w.kh == 1 && w.kw == 1 && p.stride == [1, 1] && p.pad_tb == (0, 0) && p.pad_lr == (0, 0) && p.groups == 1 {
        let t0 = ctx.ocr_prof_start();
        conv2d_1x1(ctx, x, &w.w_nchw, bias, p.batch, p.c_in, w.c_out, out_h * out_w, &mut out, threads);
        ctx.record_ocr_prof(0, t0);
        return (out, out_dims);
    }

    // Path 2: Depthwise (groups == c_in == c_out, c_in_g == 1).
    if p.groups == p.c_in && p.groups == w.c_out && w.c_in_g == 1 {
        let t0 = ctx.ocr_prof_start();
        conv2d_depthwise(x, w, bias, p, out_h, out_w, &mut out, threads);
        ctx.record_ocr_prof(1, t0);
        return (out, out_dims);
    }

    // Path 3: Small-channel (groups == 1 && c_in <= 4, e.g. RGB stem [B, 3, H, W]).
    if p.groups == 1 && p.c_in <= 4 {
        let t0 = ctx.ocr_prof_start();
        conv2d_small_cin(x, w, bias, p, out_h, out_w, &mut out, threads);
        ctx.record_ocr_prof(2, t0);
        return (out, out_dims);
    }

    // Path 4: General k x k (any groups >= 1, stride, dilation, symmetric/asymmetric padding).
    let t0 = ctx.ocr_prof_start();
    conv2d_general(ctx, x, w, bias, p, out_h, out_w, &mut out, threads);
    ctx.record_ocr_prof(3, t0);
    (out, out_dims)
}

// --------------------------------------------------------------------------- Path 1: 1x1 pointwise

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let (i, mut acc) = crate::simd::dot(a, b);
    for (&av, &bv) in a[i..].iter().zip(&b[i..]) {
        acc += av * bv;
    }
    acc
}

fn conv2d_1x1(
    ctx: &Ctx,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    batch: usize,
    c_in: usize,
    c_out: usize,
    spatial: usize,
    out: &mut [f32],
    threads: usize,
) {
    if spatial == 1 {
        // SE blocks: [B, C_in, 1, 1] -> [B, C_out, 1, 1] via direct simd::dot.
        let run_batch = |b: usize, yb: &mut [f32]| {
            let xb = &x[b * c_in..(b + 1) * c_in];
            for (co, dst) in yb.iter_mut().enumerate() {
                let acc = dot_f32(&w[co * c_in..(co + 1) * c_in], xb);
                *dst = acc + bias.map_or(0.0, |bv| bv[co]);
            }
        };
        if batch > 1 && threads > 1 && batch.saturating_mul(c_out).saturating_mul(c_in) >= 32 * 1024 {
            out.par_chunks_mut(c_out).enumerate().for_each(|(b, yb)| run_batch(b, yb));
        } else {
            for (b, yb) in out.chunks_mut(c_out).enumerate() {
                run_batch(b, yb);
            }
        }
        return;
    }

    let x_stride = c_in * spatial;
    let y_stride = c_out * spatial;
    if batch > 1 && !ctx.accel() && threads > 1 {
        out.par_chunks_mut(y_stride).enumerate().for_each(|(b, yb)| {
            let xb = &x[b * x_stride..(b + 1) * x_stride];
            ctx.sgemm_nn(c_out, spatial, c_in, w, xb, yb, false);
            add_bias_nchw(yb, c_out, spatial, bias);
        });
    } else if batch == 1
        && !ctx.accel()
        && threads > 1
        && c_out.saturating_mul(c_in).saturating_mul(spatial) >= 128 * 1024
    {
        if c_out >= 16 {
            // Channel-split across output rows: zero nested Rayon barriers and cache-hot bias epilogue.
            let ch_rows = c_out.div_ceil(threads).max(4);
            out.par_chunks_mut(ch_rows * spatial).enumerate().for_each(|(ci, y_chunk)| {
                let co0 = ci * ch_rows;
                let rows = y_chunk.len() / spatial;
                let w_chunk = &w[co0 * c_in..(co0 + rows) * c_in];
                let bias_chunk = bias.map(|b| &b[co0..co0 + rows]);
                ctx.sgemm_nn(rows, spatial, c_in, w_chunk, x, y_chunk, false);
                add_bias_nchw(y_chunk, rows, spatial, bias_chunk);
            });
        } else if c_out.saturating_mul(c_in).saturating_mul(spatial) >= 1024 * 1024
            && spatial >= threads.saturating_mul(256)
        {
            // Small c_out (< 16) with very large spatial plane: split spatial tiles across threads without nested Rayon.
            let num_tiles = threads.saturating_mul(2).min(spatial).max(1);
            let tile_s = spatial.div_ceil(num_tiles);
            let actual_tiles = spatial.div_ceil(tile_s);
            let tiles: Vec<(usize, usize, Vec<f32>)> = (0..actual_tiles)
                .into_par_iter()
                .map(|ti| {
                    let s0 = ti * tile_s;
                    let len = (spatial - s0).min(tile_s);
                    let mut sc_guard = GeneralScratchGuard::take();
                    let col = &mut sc_guard.0.col;
                    let x_need = c_in.checked_mul(len).expect("conv2d_1x1: x_tile overflow");
                    if col.len() < x_need {
                        col.resize(x_need, 0.0);
                    }
                    let x_tile = &mut col[..x_need];
                    for ci in 0..c_in {
                        x_tile[ci * len..(ci + 1) * len]
                            .copy_from_slice(&x[ci * spatial + s0..ci * spatial + s0 + len]);
                    }
                    let y_need = c_out.checked_mul(len).expect("conv2d_1x1: y_tile overflow");
                    let mut y_tile = vec![0.0f32; y_need];
                    ctx.sgemm_nn(c_out, len, c_in, w, x_tile, &mut y_tile, false);
                    add_bias_nchw(&mut y_tile, c_out, len, bias);
                    (s0, len, y_tile)
                })
                .collect();
            for co in 0..c_out {
                let y_ch = &mut out[co * spatial..(co + 1) * spatial];
                for (s0, len, y_tile) in &tiles {
                    y_ch[*s0..*s0 + *len].copy_from_slice(&y_tile[co * *len..(co + 1) * *len]);
                }
            }
        } else {
            // Small c_out (< 16) moderate work: serial GEMM avoids gemm::Parallelism::Rayon thrashing.
            ctx.sgemm_nn(c_out, spatial, c_in, w, x, out, false);
            add_bias_nchw(out, c_out, spatial, bias);
        }
    } else {
        let par = ctx.accel();
        let par_bias = ctx.accel() && threads > 1 && c_out > 1 && c_out.saturating_mul(spatial) >= 65_536;
        for (b, yb) in out.chunks_mut(y_stride).enumerate() {
            let xb = &x[b * x_stride..(b + 1) * x_stride];
            ctx.sgemm_nn(c_out, spatial, c_in, w, xb, yb, par);
            if par_bias {
                if let Some(bv) = bias {
                    yb.par_chunks_exact_mut(spatial).zip(bv.par_iter()).for_each(|(plane, &bval)| {
                        if bval != 0.0 {
                            for v in plane {
                                *v += bval;
                            }
                        }
                    });
                }
            } else {
                add_bias_nchw(yb, c_out, spatial, bias);
            }
        }
    }
}

// --------------------------------------------------------------------------- Path 2: Depthwise

#[inline]
fn dw_plane_3x3_s1w(
    x_plane: &[f32],
    w_k: &[f32],
    bias_c: f32,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    stride_h: usize,
    dil_h: usize,
    pad_top: usize,
    pad_left: usize,
    y_plane: &mut [f32],
) {
    let w00 = w_k[0];
    let w01 = w_k[1];
    let w02 = w_k[2];
    let w10 = w_k[3];
    let w11 = w_k[4];
    let w12 = w_k[5];
    let w20 = w_k[6];
    let w21 = w_k[7];
    let w22 = w_k[8];

    // Analytic interior horizontal range where iw0 = ow - pad_left >= 0 and iw0 + 2 < in_w.
    let ow_in_start = pad_left.min(out_w);
    let ow_in_end =
        if in_w >= 3 { (in_w - 3).saturating_add(pad_left).saturating_add(1).min(out_w) } else { 0 }.max(ow_in_start);

    for oh in 0..out_h {
        let y_row = &mut y_plane[oh * out_w..(oh + 1) * out_w];
        let ih0 = (oh * stride_h) as isize - pad_top as isize;
        let ih1 = ih0 + dil_h as isize;
        let ih2 = ih1 + dil_h as isize;

        let r0 = if ih0 >= 0 && (ih0 as usize) < in_h {
            let i = ih0 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };
        let r1 = if ih1 >= 0 && (ih1 as usize) < in_h {
            let i = ih1 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };
        let r2 = if ih2 >= 0 && (ih2 as usize) < in_h {
            let i = ih2 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };

        // Left border (ow < ow_in_start)
        for ow in 0..ow_in_start {
            let iw0 = ow as isize - pad_left as isize;
            let mut acc = bias_c;
            if let Some(row) = r0 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w00 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w01 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w02 * row[(iw0 + 2) as usize];
                }
            }
            if let Some(row) = r1 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w10 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w11 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w12 * row[(iw0 + 2) as usize];
                }
            }
            if let Some(row) = r2 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w20 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w21 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w22 * row[(iw0 + 2) as usize];
                }
            }
            y_row[ow] = acc;
        }

        // Branch-free interior (ow_in_start..ow_in_end)
        let inner_len = ow_in_end - ow_in_start;
        if inner_len > 0 {
            let x_off = ow_in_start - pad_left;
            let dst = &mut y_row[ow_in_start..ow_in_end];
            if let (Some(row0), Some(row1), Some(row2)) = (r0, r1, r2) {
                let s0 = &row0[x_off..x_off + inner_len + 2];
                let s1 = &row1[x_off..x_off + inner_len + 2];
                let s2 = &row2[x_off..x_off + inner_len + 2];
                for i in 0..inner_len {
                    dst[i] = bias_c
                        + (w00 * s0[i] + w01 * s0[i + 1] + w02 * s0[i + 2])
                        + (w10 * s1[i] + w11 * s1[i + 1] + w12 * s1[i + 2])
                        + (w20 * s2[i] + w21 * s2[i + 1] + w22 * s2[i + 2]);
                }
            } else {
                dst.fill(bias_c);
                for (row_opt, (wa, wb, wc)) in [(r0, (w00, w01, w02)), (r1, (w10, w11, w12)), (r2, (w20, w21, w22))] {
                    if let Some(row) = row_opt {
                        let s = &row[x_off..x_off + inner_len + 2];
                        for i in 0..inner_len {
                            dst[i] += wa * s[i] + wb * s[i + 1] + wc * s[i + 2];
                        }
                    }
                }
            }
        }

        // Right border (ow_in_end..out_w)
        for ow in ow_in_end..out_w {
            let iw0 = ow as isize - pad_left as isize;
            let mut acc = bias_c;
            if let Some(row) = r0 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w00 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w01 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w02 * row[(iw0 + 2) as usize];
                }
            }
            if let Some(row) = r1 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w10 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w11 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w12 * row[(iw0 + 2) as usize];
                }
            }
            if let Some(row) = r2 {
                if iw0 >= 0 && (iw0 as usize) < in_w {
                    acc += w20 * row[iw0 as usize];
                }
                if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                    acc += w21 * row[(iw0 + 1) as usize];
                }
                if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                    acc += w22 * row[(iw0 + 2) as usize];
                }
            }
            y_row[ow] = acc;
        }
    }
}

#[inline]
fn dw_plane_5x5_s1w(
    x_plane: &[f32],
    w_k: &[f32],
    bias_c: f32,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    stride_h: usize,
    dil_h: usize,
    pad_top: usize,
    pad_left: usize,
    y_plane: &mut [f32],
) {
    let ow_in_start = pad_left.min(out_w);
    let ow_in_end =
        if in_w >= 5 { (in_w - 5).saturating_add(pad_left).saturating_add(1).min(out_w) } else { 0 }.max(ow_in_start);

    for oh in 0..out_h {
        let y_row = &mut y_plane[oh * out_w..(oh + 1) * out_w];
        y_row.fill(bias_c);
        for ky in 0..5 {
            let ih = (oh * stride_h + ky * dil_h) as isize - pad_top as isize;
            if ih < 0 || (ih as usize) >= in_h {
                continue;
            }
            let x_row = &x_plane[ih as usize * in_w..(ih as usize + 1) * in_w];
            let wk = &w_k[ky * 5..ky * 5 + 5];
            let (w0, w1, w2, w3, w4) = (wk[0], wk[1], wk[2], wk[3], wk[4]);

            for ow in 0..ow_in_start {
                let iw0 = ow as isize - pad_left as isize;
                let mut acc = 0.0f32;
                for kx in 0..5 {
                    let iw = iw0 + kx as isize;
                    if iw >= 0 && (iw as usize) < in_w {
                        acc += wk[kx] * x_row[iw as usize];
                    }
                }
                y_row[ow] += acc;
            }

            let inner_len = ow_in_end - ow_in_start;
            if inner_len > 0 {
                let x_off = ow_in_start - pad_left;
                let s = &x_row[x_off..x_off + inner_len + 4];
                let dst = &mut y_row[ow_in_start..ow_in_end];
                for i in 0..inner_len {
                    dst[i] += w0 * s[i] + w1 * s[i + 1] + w2 * s[i + 2] + w3 * s[i + 3] + w4 * s[i + 4];
                }
            }

            for ow in ow_in_end..out_w {
                let iw0 = ow as isize - pad_left as isize;
                let mut acc = 0.0f32;
                for kx in 0..5 {
                    let iw = iw0 + kx as isize;
                    if iw >= 0 && (iw as usize) < in_w {
                        acc += wk[kx] * x_row[iw as usize];
                    }
                }
                y_row[ow] += acc;
            }
        }
    }
}

#[inline]
fn dw_plane_generic(
    x_plane: &[f32],
    w_k: &[f32],
    bias_c: f32,
    kh: usize,
    kw: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    stride: [usize; 2],
    dilation: [usize; 2],
    pad_top: usize,
    pad_left: usize,
    y_plane: &mut [f32],
) {
    let fast_w = stride[1] == 1 && dilation[1] == 1;
    for oh in 0..out_h {
        let y_row = &mut y_plane[oh * out_w..(oh + 1) * out_w];
        y_row.fill(bias_c);
        for ky in 0..kh {
            let ih = (oh * stride[0] + ky * dilation[0]) as isize - pad_top as isize;
            if ih < 0 || (ih as usize) >= in_h {
                continue;
            }
            let x_row = &x_plane[ih as usize * in_w..(ih as usize + 1) * in_w];
            let w_row = &w_k[ky * kw..(ky + 1) * kw];
            if fast_w {
                for (kx, &wv) in w_row.iter().enumerate() {
                    let iw_base = kx as isize - pad_left as isize;
                    let ow0 = (-iw_base).clamp(0, out_w as isize) as usize;
                    let ow1 = (in_w as isize - iw_base).clamp(0, out_w as isize) as usize;
                    if ow0 < ow1 {
                        let x_start = (ow0 as isize + iw_base) as usize;
                        let src = &x_row[x_start..x_start + (ow1 - ow0)];
                        let dst = &mut y_row[ow0..ow1];
                        for (d, &xv) in dst.iter_mut().zip(src) {
                            *d += wv * xv;
                        }
                    }
                }
            } else {
                for (kx, &wv) in w_row.iter().enumerate() {
                    let kw_off = (kx * dilation[1]) as isize - pad_left as isize;
                    for (ow, dst) in y_row.iter_mut().enumerate() {
                        let iw = (ow * stride[1]) as isize + kw_off;
                        if iw >= 0 && (iw as usize) < in_w {
                            *dst += wv * x_row[iw as usize];
                        }
                    }
                }
            }
        }
    }
}

/// Branch-free interior 3x3 depthwise plane kernel for `stride_w == 2 && dil_w == 1`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dw_plane_3x3_s2w(
    x_plane: &[f32],
    w_k: &[f32],
    bias_c: f32,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    stride_h: usize,
    dil_h: usize,
    pad_top: usize,
    pad_left: usize,
    y_plane: &mut [f32],
) {
    let (w00, w01, w02) = (w_k[0], w_k[1], w_k[2]);
    let (w10, w11, w12) = (w_k[3], w_k[4], w_k[5]);
    let (w20, w21, w22) = (w_k[6], w_k[7], w_k[8]);

    // Analytic interior where iw0 = 2 * ow - pad_left >= 0 and iw0 + 2 < in_w.
    let ow_in_start = pad_left.div_ceil(2).min(out_w);
    let ow_in_end = if in_w >= 3 { ((in_w - 3).saturating_add(pad_left) / 2).saturating_add(1).min(out_w) } else { 0 }
        .max(ow_in_start);

    for oh in 0..out_h {
        let y_row = &mut y_plane[oh * out_w..(oh + 1) * out_w];
        let ih0 = (oh * stride_h) as isize - pad_top as isize;
        let ih1 = ih0 + dil_h as isize;
        let ih2 = ih1 + dil_h as isize;

        let r0 = if ih0 >= 0 && (ih0 as usize) < in_h {
            let i = ih0 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };
        let r1 = if ih1 >= 0 && (ih1 as usize) < in_h {
            let i = ih1 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };
        let r2 = if ih2 >= 0 && (ih2 as usize) < in_h {
            let i = ih2 as usize;
            Some(&x_plane[i * in_w..(i + 1) * in_w])
        } else {
            None
        };

        let eval_border = |ow: usize| -> f32 {
            let iw0 = (ow * 2) as isize - pad_left as isize;
            let mut acc = bias_c;
            for (row_opt, (wa, wb, wc)) in [(r0, (w00, w01, w02)), (r1, (w10, w11, w12)), (r2, (w20, w21, w22))] {
                if let Some(row) = row_opt {
                    if iw0 >= 0 && (iw0 as usize) < in_w {
                        acc += wa * row[iw0 as usize];
                    }
                    if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < in_w {
                        acc += wb * row[(iw0 + 1) as usize];
                    }
                    if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < in_w {
                        acc += wc * row[(iw0 + 2) as usize];
                    }
                }
            }
            acc
        };

        for (ow, dst) in y_row[..ow_in_start].iter_mut().enumerate() {
            *dst = eval_border(ow);
        }

        let inner_len = ow_in_end - ow_in_start;
        if inner_len > 0 {
            let x_off = ow_in_start * 2 - pad_left;
            let span = (inner_len - 1) * 2 + 3;
            let dst = &mut y_row[ow_in_start..ow_in_end];
            if let (Some(row0), Some(row1), Some(row2)) = (r0, r1, r2) {
                let s0 = &row0[x_off..x_off + span];
                let s1 = &row1[x_off..x_off + span];
                let s2 = &row2[x_off..x_off + span];
                for i in 0..inner_len {
                    let j = i * 2;
                    dst[i] = bias_c
                        + (w00 * s0[j] + w01 * s0[j + 1] + w02 * s0[j + 2])
                        + (w10 * s1[j] + w11 * s1[j + 1] + w12 * s1[j + 2])
                        + (w20 * s2[j] + w21 * s2[j + 1] + w22 * s2[j + 2]);
                }
            } else {
                dst.fill(bias_c);
                for (row_opt, (wa, wb, wc)) in [(r0, (w00, w01, w02)), (r1, (w10, w11, w12)), (r2, (w20, w21, w22))] {
                    if let Some(row) = row_opt {
                        let s = &row[x_off..x_off + span];
                        for i in 0..inner_len {
                            let j = i * 2;
                            dst[i] += wa * s[j] + wb * s[j + 1] + wc * s[j + 2];
                        }
                    }
                }
            }
        }

        for ow in ow_in_end..out_w {
            y_row[ow] = eval_border(ow);
        }
    }
}

fn conv2d_depthwise(
    x: &[f32],
    w: &Conv2dW,
    bias: Option<&[f32]>,
    p: Conv2dParams,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    threads: usize,
) {
    let c = w.c_out;
    let in_hw = p.in_h * p.in_w;
    let out_hw = out_h * out_w;
    let k_hw = w.kh * w.kw;
    let run_plane = |idx: usize, y_plane: &mut [f32]| {
        let ch = idx % c;
        let x_plane = &x[idx * in_hw..(idx + 1) * in_hw];
        let w_k = &w.w_nchw[ch * k_hw..(ch + 1) * k_hw];
        let bias_c = bias.map_or(0.0, |bv| bv[ch]);
        if w.kh == 3 && w.kw == 3 && p.stride[1] == 1 && p.dilation[1] == 1 {
            dw_plane_3x3_s1w(
                x_plane,
                w_k,
                bias_c,
                p.in_h,
                p.in_w,
                out_h,
                out_w,
                p.stride[0],
                p.dilation[0],
                p.pad_tb.0,
                p.pad_lr.0,
                y_plane,
            );
        } else if w.kh == 3 && w.kw == 3 && p.stride[1] == 2 && p.dilation[1] == 1 {
            dw_plane_3x3_s2w(
                x_plane,
                w_k,
                bias_c,
                p.in_h,
                p.in_w,
                out_h,
                out_w,
                p.stride[0],
                p.dilation[0],
                p.pad_tb.0,
                p.pad_lr.0,
                y_plane,
            );
        } else if w.kh == 5 && w.kw == 5 && p.stride[1] == 1 && p.dilation[1] == 1 {
            dw_plane_5x5_s1w(
                x_plane,
                w_k,
                bias_c,
                p.in_h,
                p.in_w,
                out_h,
                out_w,
                p.stride[0],
                p.dilation[0],
                p.pad_tb.0,
                p.pad_lr.0,
                y_plane,
            );
        } else {
            dw_plane_generic(
                x_plane, w_k, bias_c, w.kh, w.kw, p.in_h, p.in_w, out_h, out_w, p.stride, p.dilation, p.pad_tb.0,
                p.pad_lr.0, y_plane,
            );
        }
    };

    if threads > 1 && p.batch * c > 1 && out.len() >= 4096 {
        out.par_chunks_mut(out_hw).enumerate().for_each(|(idx, y_plane)| run_plane(idx, y_plane));
    } else {
        for (idx, y_plane) in out.chunks_mut(out_hw).enumerate() {
            run_plane(idx, y_plane);
        }
    }
}

// --------------------------------------------------------------------------- Path 3: Small C_in (<= 4)

fn conv2d_small_cin(
    x: &[f32],
    w: &Conv2dW,
    bias: Option<&[f32]>,
    p: Conv2dParams,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    threads: usize,
) {
    let c_in = p.c_in;
    let c_out = w.c_out;
    let in_hw = p.in_h * p.in_w;
    let out_hw = out_h * out_w;
    let k_hw = w.kh * w.kw;
    let w_co_stride = c_in * k_hw;
    let fast_w1 = p.stride[1] == 1 && p.dilation[1] == 1;
    let fast_w2_k3 = p.stride[1] == 2 && p.dilation[1] == 1 && w.kw == 3;
    let fast_w2 = p.stride[1] == 2 && p.dilation[1] == 1;
    let s2_ow_start = p.pad_lr.0.div_ceil(2).min(out_w);
    let s2_ow_end =
        if p.in_w >= 3 { ((p.in_w - 3).saturating_add(p.pad_lr.0) / 2).saturating_add(1).min(out_w) } else { 0 }
            .max(s2_ow_start);

    let eval_rows = |b: usize, co: usize, oh0: usize, y_rows: &mut [f32]| {
        let x_b = &x[b * c_in * in_hw..(b + 1) * c_in * in_hw];
        let w_co = &w.w_nchw[co * w_co_stride..(co + 1) * w_co_stride];
        let bias_co = bias.map_or(0.0, |bv| bv[co]);
        let n_rows = y_rows.len() / out_w;

        for local_oh in 0..n_rows {
            let oh = oh0 + local_oh;
            let y_row = &mut y_rows[local_oh * out_w..(local_oh + 1) * out_w];
            y_row.fill(bias_co);
            for ci in 0..c_in {
                let x_ci = &x_b[ci * in_hw..(ci + 1) * in_hw];
                let w_ci = &w_co[ci * k_hw..(ci + 1) * k_hw];
                for ky in 0..w.kh {
                    let ih = (oh * p.stride[0] + ky * p.dilation[0]) as isize - p.pad_tb.0 as isize;
                    if ih < 0 || (ih as usize) >= p.in_h {
                        continue;
                    }
                    let x_row = &x_ci[ih as usize * p.in_w..(ih as usize + 1) * p.in_w];
                    let w_row = &w_ci[ky * w.kw..(ky + 1) * w.kw];
                    if fast_w1 {
                        for (kx, &wv) in w_row.iter().enumerate() {
                            let iw_base = kx as isize - p.pad_lr.0 as isize;
                            let ow0 = (-iw_base).clamp(0, out_w as isize) as usize;
                            let ow1 = (p.in_w as isize - iw_base).clamp(0, out_w as isize) as usize;
                            if ow0 < ow1 {
                                let x_start = (ow0 as isize + iw_base) as usize;
                                let src = &x_row[x_start..x_start + (ow1 - ow0)];
                                let dst = &mut y_row[ow0..ow1];
                                for (d, &xv) in dst.iter_mut().zip(src) {
                                    *d += wv * xv;
                                }
                            }
                        }
                    } else if fast_w2_k3 {
                        let (w0, w1, w2) = (w_row[0], w_row[1], w_row[2]);
                        for (ow, dst) in y_row[..s2_ow_start].iter_mut().enumerate() {
                            let iw0 = (ow * 2) as isize - p.pad_lr.0 as isize;
                            if iw0 >= 0 && (iw0 as usize) < p.in_w {
                                *dst += w0 * x_row[iw0 as usize];
                            }
                            if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < p.in_w {
                                *dst += w1 * x_row[(iw0 + 1) as usize];
                            }
                            if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < p.in_w {
                                *dst += w2 * x_row[(iw0 + 2) as usize];
                            }
                        }
                        let inner_len = s2_ow_end - s2_ow_start;
                        if inner_len > 0 {
                            let x_off = s2_ow_start * 2 - p.pad_lr.0;
                            let span = (inner_len - 1) * 2 + 3;
                            let s = &x_row[x_off..x_off + span];
                            let dst = &mut y_row[s2_ow_start..s2_ow_end];
                            for i in 0..inner_len {
                                let j = i * 2;
                                dst[i] += w0 * s[j] + w1 * s[j + 1] + w2 * s[j + 2];
                            }
                        }
                        for (ow_off, dst) in y_row[s2_ow_end..].iter_mut().enumerate() {
                            let ow = s2_ow_end + ow_off;
                            let iw0 = (ow * 2) as isize - p.pad_lr.0 as isize;
                            if iw0 >= 0 && (iw0 as usize) < p.in_w {
                                *dst += w0 * x_row[iw0 as usize];
                            }
                            if iw0 + 1 >= 0 && ((iw0 + 1) as usize) < p.in_w {
                                *dst += w1 * x_row[(iw0 + 1) as usize];
                            }
                            if iw0 + 2 >= 0 && ((iw0 + 2) as usize) < p.in_w {
                                *dst += w2 * x_row[(iw0 + 2) as usize];
                            }
                        }
                    } else if fast_w2 {
                        for (kx, &wv) in w_row.iter().enumerate() {
                            let kw_off = kx as isize - p.pad_lr.0 as isize;
                            let ow0 = if kw_off < 0 { ((-kw_off) as usize).div_ceil(2) } else { 0 }.min(out_w);
                            let ow1 = if (p.in_w as isize) > kw_off {
                                ((p.in_w as isize - kw_off) as usize).div_ceil(2).min(out_w)
                            } else {
                                0
                            }
                            .max(ow0);
                            if ow0 < ow1 {
                                let x_start = (ow0 * 2) as isize + kw_off;
                                let mut ix = x_start as usize;
                                for dst in &mut y_row[ow0..ow1] {
                                    *dst += wv * x_row[ix];
                                    ix += 2;
                                }
                            }
                        }
                    } else {
                        for (kx, &wv) in w_row.iter().enumerate() {
                            let kw_off = (kx * p.dilation[1]) as isize - p.pad_lr.0 as isize;
                            for (ow, dst) in y_row.iter_mut().enumerate() {
                                let iw = (ow * p.stride[1]) as isize + kw_off;
                                if iw >= 0 && (iw as usize) < p.in_w {
                                    *dst += wv * x_row[iw as usize];
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    let planes = p.batch * c_out;
    let split_rows =
        threads > 1 && planes < threads.saturating_mul(4) && out_h >= threads.saturating_mul(2) && out.len() >= 16_384;
    if threads > 1 && out.len() >= 4096 && (planes > 1 || split_rows) {
        let strips_per_ch = if split_rows { threads.saturating_mul(4).div_ceil(planes).min(out_h).max(1) } else { 1 };
        let strip_h = out_h.div_ceil(strips_per_ch);
        out.par_chunks_mut(out_hw).enumerate().for_each(|(idx, y_plane)| {
            let b = idx / c_out;
            let co = idx % c_out;
            if split_rows {
                y_plane.par_chunks_mut(strip_h * out_w).enumerate().for_each(|(si, y_strip)| {
                    eval_rows(b, co, si * strip_h, y_strip);
                });
            } else {
                eval_rows(b, co, 0, y_plane);
            }
        });
    } else {
        for (idx, y_plane) in out.chunks_mut(out_hw).enumerate() {
            eval_rows(idx / c_out, idx % c_out, 0, y_plane);
        }
    }
}

// --------------------------------------------------------------------------- Path 4: General k x k

/// Pack NCHW input group `x_g` (`[c_in_g, in_h, in_w]`) for output rows `oh0..oh0 + tile_h`
/// into row-major `col[col_len, tile_len]` (`col_len = c_in_g * kh * kw`, `tile_len = tile_h * out_w`).
fn im2col_nchw_rows(
    x_g: &[f32],
    c_in_g: usize,
    in_h: usize,
    in_w: usize,
    kh: usize,
    kw: usize,
    out_w: usize,
    oh0: usize,
    tile_h: usize,
    stride: [usize; 2],
    dilation: [usize; 2],
    pad_top: usize,
    pad_left: usize,
    col: &mut [f32],
) {
    let in_hw = in_h * in_w;
    let tile_len = tile_h * out_w;
    let fast_w = stride[1] == 1 && dilation[1] == 1;
    let mut col_row = 0usize;

    for ci in 0..c_in_g {
        let x_ci = &x_g[ci * in_hw..(ci + 1) * in_hw];
        for ky in 0..kh {
            for kx in 0..kw {
                let col_dst = &mut col[col_row * tile_len..(col_row + 1) * tile_len];
                col_row += 1;
                let kw_off = (kx * dilation[1]) as isize - pad_left as isize;
                for th in 0..tile_h {
                    let oh = oh0 + th;
                    let ih = (oh * stride[0] + ky * dilation[0]) as isize - pad_top as isize;
                    let dst = &mut col_dst[th * out_w..(th + 1) * out_w];
                    if ih < 0 || (ih as usize) >= in_h {
                        dst.fill(0.0);
                        continue;
                    }
                    let x_row = &x_ci[ih as usize * in_w..(ih as usize + 1) * in_w];
                    if fast_w {
                        let ow0 = (-kw_off).clamp(0, out_w as isize) as usize;
                        let ow1 = (in_w as isize - kw_off).clamp(0, out_w as isize) as usize;
                        dst[..ow0].fill(0.0);
                        if ow0 < ow1 {
                            let x_start = (ow0 as isize + kw_off) as usize;
                            dst[ow0..ow1].copy_from_slice(&x_row[x_start..x_start + (ow1 - ow0)]);
                        }
                        dst[ow1..out_w].fill(0.0);
                    } else {
                        for (ow, d) in dst.iter_mut().enumerate() {
                            let iw = (ow * stride[1]) as isize + kw_off;
                            *d = if iw >= 0 && (iw as usize) < in_w { x_row[iw as usize] } else { 0.0 };
                        }
                    }
                }
            }
        }
    }
}

fn conv2d_general(
    ctx: &Ctx,
    x: &[f32],
    w: &Conv2dW,
    bias: Option<&[f32]>,
    p: Conv2dParams,
    out_h: usize,
    out_w: usize,
    out: &mut [f32],
    threads: usize,
) {
    let groups = p.groups;
    let c_out_g = w.c_out / groups;
    let c_in_g = w.c_in_g;
    let col_len = c_in_g * w.kh * w.kw;
    let in_hw = p.in_h * p.in_w;
    let out_hw = out_h * out_w;
    let x_g_stride = c_in_g * in_hw;
    let y_g_stride = c_out_g * out_hw;
    let w_g_stride = c_out_g * col_len;

    // Target ~256 KiB per im2col tile so col_tile stays hot in L2 cache.
    const TARGET_COL_FLOATS: usize = 64 * 1024;
    let row_floats = col_len.saturating_mul(out_w).max(1);
    let tile_h = (TARGET_COL_FLOATS / row_floats).clamp(1, out_h);

    let bg_count = p.batch * groups;
    let macs = bg_count.saturating_mul(c_out_g).saturating_mul(col_len).saturating_mul(out_hw);

    // Parallel row-strip-outer path for single batch & single group on CPU:
    // 100% parallel im2col + L2-tiled serial sgemm_nn (zero nested Rayon barriers) + in-cache bias.
    if bg_count == 1 && !ctx.accel() && threads > 1 && out_h >= 2 && macs >= 128 * 1024 {
        let num_strips = threads.saturating_mul(2).min(out_h).max(1);
        let strip_h = out_h.div_ceil(num_strips);
        let actual_strips = out_h.div_ceil(strip_h);
        let w_g = &w.w_nchw[..w_g_stride];

        let strips: Vec<(usize, usize, Vec<f32>)> = (0..actual_strips)
            .into_par_iter()
            .map(|si| {
                let oh0 = si * strip_h;
                let th = (out_h - oh0).min(strip_h);
                let strip_len = th.checked_mul(out_w).expect("conv2d_general: strip_len overflow");
                let out_need = c_out_g.checked_mul(strip_len).expect("conv2d_general: strip out overflow");
                let mut strip_out = vec![0.0f32; out_need];

                let mut sc_guard = GeneralScratchGuard::take();
                let GeneralScratch { col, res } = &mut sc_guard.0;

                if tile_h >= th {
                    let col_need = col_len.checked_mul(strip_len).expect("conv2d_general: col_need overflow");
                    if col.len() < col_need {
                        col.resize(col_need, 0.0);
                    }
                    im2col_nchw_rows(
                        x,
                        c_in_g,
                        p.in_h,
                        p.in_w,
                        w.kh,
                        w.kw,
                        out_w,
                        oh0,
                        th,
                        p.stride,
                        p.dilation,
                        p.pad_tb.0,
                        p.pad_lr.0,
                        &mut col[..col_need],
                    );
                    ctx.sgemm_nn(c_out_g, strip_len, col_len, w_g, &col[..col_need], &mut strip_out, false);
                    add_bias_nchw(&mut strip_out, c_out_g, strip_len, bias);
                } else {
                    let max_sub_len = tile_h.checked_mul(out_w).expect("conv2d_general: max_sub_len overflow");
                    let col_cap = col_len.checked_mul(max_sub_len).expect("conv2d_general: col_cap overflow");
                    let res_cap = c_out_g.checked_mul(max_sub_len).expect("conv2d_general: res_cap overflow");
                    if col.len() < col_cap {
                        col.resize(col_cap, 0.0);
                    }
                    if res.len() < res_cap {
                        res.resize(res_cap, 0.0);
                    }
                    let mut local_oh = 0;
                    while local_oh < th {
                        let sub_h = (th - local_oh).min(tile_h);
                        let sub_len = sub_h.checked_mul(out_w).expect("conv2d_general: sub_len overflow");
                        let col_slice =
                            &mut col[..col_len.checked_mul(sub_len).expect("conv2d_general: col_slice overflow")];
                        let res_slice =
                            &mut res[..c_out_g.checked_mul(sub_len).expect("conv2d_general: res_slice overflow")];
                        im2col_nchw_rows(
                            x,
                            c_in_g,
                            p.in_h,
                            p.in_w,
                            w.kh,
                            w.kw,
                            out_w,
                            oh0 + local_oh,
                            sub_h,
                            p.stride,
                            p.dilation,
                            p.pad_tb.0,
                            p.pad_lr.0,
                            col_slice,
                        );
                        ctx.sgemm_nn(c_out_g, sub_len, col_len, w_g, col_slice, res_slice, false);
                        let local_off = local_oh * out_w;
                        for co in 0..c_out_g {
                            let src = &res_slice[co * sub_len..(co + 1) * sub_len];
                            let dst = &mut strip_out[co * strip_len + local_off..co * strip_len + local_off + sub_len];
                            if let Some(bv) = bias.map(|b| b[co]).filter(|&b| b != 0.0) {
                                for (d, &s) in dst.iter_mut().zip(src) {
                                    *d = s + bv;
                                }
                            } else {
                                dst.copy_from_slice(src);
                            }
                        }
                        local_oh += sub_h;
                    }
                }
                (oh0, strip_len, strip_out)
            })
            .collect();

        out.par_chunks_mut(out_hw).enumerate().for_each(|(co, y_ch)| {
            for (oh0, strip_len, strip_out) in &strips {
                let row_off = oh0 * out_w;
                let src = &strip_out[co * strip_len..(co + 1) * strip_len];
                y_ch[row_off..row_off + strip_len].copy_from_slice(src);
            }
        });
        return;
    }

    let parallel_outer = bg_count > 1 && !ctx.accel() && threads > 1;
    let inner_par = if parallel_outer {
        false
    } else if ctx.accel() {
        true
    } else {
        threads > 1 && c_out_g.saturating_mul(col_len).saturating_mul(tile_h * out_w) >= 256 * 1024
    };

    let run_bg = |bg: usize, y_g: &mut [f32]| {
        let g = bg % groups;
        let x_g = &x[bg * x_g_stride..(bg + 1) * x_g_stride];
        let w_g = &w.w_nchw[g * w_g_stride..(g + 1) * w_g_stride];
        let bias_g = bias.map(|b| &b[g * c_out_g..(g + 1) * c_out_g]);

        let mut sc_guard = GeneralScratchGuard::take();
        let GeneralScratch { col, res } = &mut sc_guard.0;
        if tile_h == out_h {
            // Single tile covers the entire spatial plane: GEMM writes straight into `y_g`!
            let col_need = col_len.checked_mul(out_hw).expect("conv2d_general: col_need overflow");
            if col.len() < col_need {
                col.resize(col_need, 0.0);
            }
            im2col_nchw_rows(
                x_g,
                c_in_g,
                p.in_h,
                p.in_w,
                w.kh,
                w.kw,
                out_w,
                0,
                out_h,
                p.stride,
                p.dilation,
                p.pad_tb.0,
                p.pad_lr.0,
                &mut col[..col_need],
            );
            ctx.sgemm_nn(c_out_g, out_hw, col_len, w_g, &col[..col_need], y_g, inner_par);
            add_bias_nchw(y_g, c_out_g, out_hw, bias_g);
        } else {
            let max_tile_len = tile_h.checked_mul(out_w).expect("conv2d_general: max_tile_len overflow");
            let col_cap = col_len.checked_mul(max_tile_len).expect("conv2d_general: col_cap overflow");
            let res_cap = c_out_g.checked_mul(max_tile_len).expect("conv2d_general: res_cap overflow");
            if col.len() < col_cap {
                col.resize(col_cap, 0.0);
            }
            if res.len() < res_cap {
                res.resize(res_cap, 0.0);
            }
            let mut oh0 = 0;
            while oh0 < out_h {
                let th = (out_h - oh0).min(tile_h);
                let tile_len = th.checked_mul(out_w).expect("conv2d_general: tile_len overflow");
                let col_slice = &mut col[..col_len.checked_mul(tile_len).expect("conv2d_general: col_slice overflow")];
                let res_slice = &mut res[..c_out_g.checked_mul(tile_len).expect("conv2d_general: res_slice overflow")];
                im2col_nchw_rows(
                    x_g, c_in_g, p.in_h, p.in_w, w.kh, w.kw, out_w, oh0, th, p.stride, p.dilation, p.pad_tb.0,
                    p.pad_lr.0, col_slice,
                );
                ctx.sgemm_nn(c_out_g, tile_len, col_len, w_g, col_slice, res_slice, inner_par);
                let row_off = oh0 * out_w;
                for co in 0..c_out_g {
                    let src = &res_slice[co * tile_len..(co + 1) * tile_len];
                    let dst = &mut y_g[co * out_hw + row_off..co * out_hw + row_off + tile_len];
                    if let Some(bv) = bias_g.map(|b| b[co]).filter(|&b| b != 0.0) {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = s + bv;
                        }
                    } else {
                        dst.copy_from_slice(src);
                    }
                }
                oh0 += th;
            }
        }
    };

    if parallel_outer {
        out.par_chunks_mut(y_g_stride).enumerate().for_each(|(bg, y_g)| run_bg(bg, y_g));
    } else {
        for (bg, y_g) in out.chunks_mut(y_g_stride).enumerate() {
            run_bg(bg, y_g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast::{Ctx, Defaults};

    #[test]
    fn conv2d_host_handles_extreme_thread_counts_without_overflow() {
        let ctx = Ctx::new(Defaults::ocr(false));
        ctx.init();
        let (c_in, c_out, in_h, in_w) = (8usize, 12usize, 18usize, 20usize);
        let x: Vec<f32> = (0..c_in * in_h * in_w).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let w = Conv2dW::new(
            c_out,
            c_in,
            3,
            3,
            (0..c_out * c_in * 9).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect(),
            Some((0..c_out).map(|i| i as f32 * 0.02).collect()),
        );
        let p = Conv2dParams {
            batch: 1,
            c_in,
            in_h,
            in_w,
            stride: [1, 1],
            dilation: [1, 1],
            groups: 1,
            pad_tb: (1, 1),
            pad_lr: (1, 1),
        };
        let (y_ref, dims_ref) = conv2d_host(&ctx, &x, &w, w.bias.as_deref(), p, 1);
        for &threads in &[0usize, usize::MAX] {
            let (y, dims) = conv2d_host(&ctx, &x, &w, w.bias.as_deref(), p, threads);
            assert_eq!(dims, dims_ref);
            let max_diff = y.iter().zip(&y_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_diff < 1e-5, "threads={threads}: max_diff={max_diff:e}");
        }

        // Also exercise small-channel (c_in = 3) and 1x1 spatial-tile branches with threads = 0 and usize::MAX.
        let x3: Vec<f32> = (0..3 * 24 * 24).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w3 = Conv2dW::new(8, 3, 3, 3, vec![0.1; 8 * 3 * 9], None);
        let p3 = Conv2dParams {
            batch: 1,
            c_in: 3,
            in_h: 24,
            in_w: 24,
            stride: [1, 1],
            dilation: [1, 1],
            groups: 1,
            pad_tb: (1, 1),
            pad_lr: (1, 1),
        };
        let (y3_ref, d3_ref) = conv2d_host(&ctx, &x3, &w3, None, p3, 1);
        for &threads in &[0usize, usize::MAX] {
            let (y3, d3) = conv2d_host(&ctx, &x3, &w3, None, p3, threads);
            assert_eq!(d3, d3_ref);
            let max_diff = y3.iter().zip(&y3_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_diff < 1e-5, "small_cin threads={threads}: max_diff={max_diff:e}");
        }
    }
}
