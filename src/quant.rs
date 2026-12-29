//! Symmetric block quantization for any Burn module (pure Rust, Burn 0.22.1).
//!
//! Every float parameter of rank >= 2 (Linear / Conv weights) becomes symmetric int8 (`Q8S`) or int4 (`Q4S`):
//! per-block of `block` values along the last axis when it divides evenly, otherwise per-tensor.
//! Rank-1 parameters (biases, norms, scales) stay f32.
//! `clip`: before quantizing, each block is clipped to the symmetric range that minimises its squared
//! quantization error (grid search over 0.50..1.00 of the block's max |w|). Burn's MinMax calibration then
//! picks that exact range, so the stored format is unchanged (plain `Q4S`/`Q8S`), only the scales are better.
//! `scale16`: block scales stored as f16 instead of f32.
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::Tensor;
use burn::tensor::quantization::{Calibration, QuantScheme, QuantValue, ScaleDtype, compute_q_params, compute_range};

fn scheme_for<const D: usize>(block: u8, bits: u8, scale16: bool, t: &Tensor<D>) -> QuantScheme {
    let v = if bits == 4 { QuantValue::Q4S } else { QuantValue::Q8S };
    let base = QuantScheme::default().with_value(v);
    let last = t.dims()[D - 1];
    if block > 0 && last.is_multiple_of(block as usize) {
        base.per_block([block], if scale16 { ScaleDtype::F16 } else { ScaleDtype::F32 })
    } else {
        base.per_tensor(ScaleDtype::F32)
    }
}

struct Q8 {
    quantized: usize,
    kept: usize,
    block: u8,
    bits: u8,
    clip: bool,
    scale16: bool,
    /// Sum of squared weight error and of squared weights over every quantized tensor (relative error report).
    err: f64,
    energy: f64,
}

fn clip_one_block(b: &mut [f32], levels: f32) -> (f64, f64) {
    let amax = b.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let energy: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if amax == 0.0 {
        return (0.0, energy);
    }
    let (mut best_r, mut best_e) = (1f32, f64::INFINITY);
    for i in 0..=25 {
        let r = 1.0 - 0.02 * i as f32;
        let s = r * amax / levels;
        let e: f64 = b
            .iter()
            .map(|&x| {
                let q = (x / s).round().clamp(-levels, levels);
                let d = (x - q * s) as f64;
                d * d
            })
            .sum();
        if e < best_e {
            best_e = e;
            best_r = r;
        }
    }
    let c = best_r * amax;
    for x in b.iter_mut() {
        *x = x.clamp(-c, c);
    }
    (best_e, energy)
}

/// Clips each block (along the contiguous last axis; whole tensor when it does not divide) to the MSE-optimal
/// symmetric range for `levels` = max |q| (`7.0` for Q4S, `127.0` for Q8S). Returns `(sq_error, sq_energy)`.
///
/// Parallelizes across disjoint blocks via Rayon on native targets when `w.len() >= 16_384` and at least 32 blocks
/// are present, accumulating `(sq_error, sq_energy)` in deterministic block index order so 1-thread and N-thread
/// outputs are bit-identical.
pub fn clip_blocks(w: &mut [f32], block: usize, levels: f32) -> (f64, f64) {
    if w.is_empty() {
        return (0.0, 0.0);
    }
    let blk = block.max(1);
    #[cfg(not(target_family = "wasm"))]
    if rayon::current_num_threads() > 1 && w.len() >= 16_384 && w.len().div_ceil(blk) >= 32 {
        use rayon::prelude::*;
        let stats: Vec<(f64, f64)> = w.par_chunks_mut(blk).map(|b| clip_one_block(b, levels)).collect();
        let (mut err, mut energy) = (0f64, 0f64);
        for (e, en) in stats {
            err += e;
            energy += en;
        }
        return (err, energy);
    }
    let (mut err, mut energy) = (0f64, 0f64);
    for b in w.chunks_mut(blk) {
        let (e, en) = clip_one_block(b, levels);
        err += e;
        energy += en;
    }
    (err, energy)
}

impl ModuleMapper for Q8 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if D < 2 {
            self.kept += 1;
            return param;
        }
        self.quantized += 1;
        let (block, bits, clip, scale16) = (self.block, self.bits, self.clip, self.scale16);
        let (mut e, mut en) = (0f64, 0f64);
        let param = param.map(|t| {
            let t = if clip {
                let last = t.dims()[D - 1];
                let blk = if block > 0 && last.is_multiple_of(block as usize) {
                    block as usize
                } else {
                    t.shape().num_elements()
                };
                let dev = t.device();
                let shape = t.dims().to_vec();
                let data = t.into_data();
                let mut w = data.try_into_vec::<f32>().expect("f32 weights");
                let (a, b) = clip_blocks(&mut w, blk, if bits == 4 { 7.0 } else { 127.0 });
                e = a;
                en = b;
                Tensor::<D>::from_data(burn::tensor::TensorData::new(w, shape), &dev)
            } else {
                t
            };
            let s = scheme_for(block, bits, scale16, &t);
            let range = compute_range(&s, &t, &Calibration::MinMax);
            let qp = compute_q_params(&s, range);
            t.quantize(&s, qp)
        });
        self.err += e;
        self.energy += en;
        param
    }
}

/// Returns `(module, quantized_param_count, f32_param_count, relative_weight_snr_db)` (`clip` only, else `NaN`).
pub fn compress<M: Module>(m: M, block: u8, bits: u8, clip: bool, scale16: bool) -> (M, usize, usize, f64) {
    let mut q = Q8 { quantized: 0, kept: 0, block, bits, clip, scale16, err: 0.0, energy: 0.0 };
    let m = m.map(&mut q);
    let snr = if q.err > 0.0 { 10.0 * (q.energy / q.err).log10() } else { f64::NAN };
    (m, q.quantized, q.kept, snr)
}

struct Deq;
impl ModuleMapper for Deq {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        param.map(|t| if matches!(t.dtype(), burn::tensor::DType::QFloat(_)) { t.dequantize() } else { t })
    }
}

/// Expand every quantized weight back to f32 in memory (no-op on an f32 model).
#[allow(dead_code)]
pub fn dequantize_all<M: Module>(m: M) -> M {
    m.map(&mut Deq)
}

/// Casts every `Int` parameter to `dtype` (e.g. WebGPU builds where `I64` constants become `I32`).
struct IntCast(burn::tensor::DType);

impl ModuleMapper for IntCast {
    fn map_int<const D: usize>(
        &mut self,
        param: Param<Tensor<D, burn::tensor::Int>>,
    ) -> Param<Tensor<D, burn::tensor::Int>> {
        let dt = self.0;
        param.map(|t| if t.dtype() == dt { t } else { t.cast(dt) })
    }
}

/// Casts every `Int` parameter in `m` to `dtype` (e.g. WebGPU builds where `I64` constants become `I32`).
pub fn cast_ints<M: Module>(m: M, dtype: burn::tensor::DType) -> M {
    m.map(&mut IntCast(dtype))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_blocks_parallel_matches_serial_bit_exact() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            // Inject occasional outliers so clipping actually triggers.
            if (seed & 0x3f) == 0 { u * 12.0 } else { u }
        };
        for &(n, blk, levels) in &[(32_768usize, 32usize, 7.0f32), (32_781, 32, 127.0), (16_384, 16, 7.0)] {
            let src: Vec<f32> = (0..n).map(|_| next()).collect();
            let mut w1 = src.clone();
            let mut w4 = src;
            let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
            let (e1, en1) = p1.install(|| clip_blocks(&mut w1, blk, levels));
            let (e4, en4) = p4.install(|| clip_blocks(&mut w4, blk, levels));
            assert_eq!(e1.to_bits(), e4.to_bits(), "err mismatch n={n} blk={blk}");
            assert_eq!(en1.to_bits(), en4.to_bits(), "energy mismatch n={n} blk={blk}");
            assert!(
                w1.iter().zip(&w4).all(|(a, b)| a.to_bits() == b.to_bits()),
                "clipped weights mismatch n={n} blk={blk}"
            );
        }
    }
}
