//! Packed NEON sgemm (row-major `C = A * B`), GotoBLAS-style: `B` packed once into 12-column panels (cached for
//! Linear weights), `A` packed per call into 8-row panels, 8x12 FMA-by-lane micro-kernel (24 accumulators), `K`
//! blocked by `KC`. Used on aarch64 targets without Apple Accelerate (or when `BURN_FAST_ACCEL=0`).
pub const MR: usize = 8;
pub const NR: usize = 12;
const KC: usize = 256;
const MC: usize = 64;

/// `B` (`k x n`, row-major) packed as `[n_panel][k][NR]` (zero-padded).
pub struct PackedB {
    pub k: usize,
    pub n: usize,
    pub data: Vec<f32>,
}

/// Packs row-major `b` (`k x n`, row stride `ldb >= n`) into `[n_panel][k][NR]` panels.
///
/// Parallelizes across disjoint `NR`-column panels via Rayon on native targets when `k * n >= 65_536`.
pub fn pack_b(b: &[f32], k: usize, n: usize, ldb: usize) -> PackedB {
    if k == 0 || n == 0 {
        return PackedB { k, n, data: Vec::new() };
    }
    assert!(ldb >= n, "sgemm_neon::pack_b: ldb ({ldb}) < n ({n})");
    let min_b = (k - 1).checked_mul(ldb).and_then(|v| v.checked_add(n)).expect("sgemm_neon::pack_b: b size overflow");
    assert!(b.len() >= min_b, "sgemm_neon::pack_b: b slice too short");
    let np = n.div_ceil(NR);
    let panel_len = k.checked_mul(NR).expect("sgemm_neon::pack_b: k * NR overflow");
    let total = np.checked_mul(panel_len).expect("sgemm_neon::pack_b: buffer size overflow");
    let mut data = vec![0f32; total];
    let pack_panel = |(p, dst): (usize, &mut [f32])| {
        let j0 = p * NR;
        let w = NR.min(n - j0);
        for kk in 0..k {
            dst[kk * NR..kk * NR + w].copy_from_slice(&b[kk * ldb + j0..kk * ldb + j0 + w]);
        }
    };
    #[cfg(not(target_family = "wasm"))]
    if k.saturating_mul(n) >= 65_536 && np > 1 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        data.par_chunks_exact_mut(panel_len).enumerate().for_each(pack_panel);
        return PackedB { k, n, data };
    }
    data.chunks_exact_mut(panel_len).enumerate().for_each(pack_panel);
    PackedB { k, n, data }
}

/// Packs row-major transposed `bt` (`n x k`, representing `B(k x n) = bt^T`) directly into `[n_panel][k][NR]`
/// without allocating an intermediate transposed matrix.
pub fn pack_b_t(bt: &[f32], k: usize, n: usize) -> PackedB {
    if k == 0 || n == 0 {
        return PackedB { k, n, data: Vec::new() };
    }
    let nk = n.checked_mul(k).expect("sgemm_neon::pack_b_t: n * k overflow");
    assert!(bt.len() >= nk, "sgemm_neon::pack_b_t: bt slice too short");
    let np = n.div_ceil(NR);
    let panel_len = k.checked_mul(NR).expect("sgemm_neon::pack_b_t: k * NR overflow");
    let total = np.checked_mul(panel_len).expect("sgemm_neon::pack_b_t: buffer size overflow");
    let mut data = vec![0f32; total];
    let pack_panel = |(p, dst): (usize, &mut [f32])| {
        let j0 = p * NR;
        let w = NR.min(n - j0);
        for c in 0..w {
            let src = &bt[(j0 + c) * k..(j0 + c + 1) * k];
            for (kk, &val) in src.iter().enumerate() {
                dst[kk * NR + c] = val;
            }
        }
    };
    #[cfg(not(target_family = "wasm"))]
    if k.saturating_mul(n) >= 65_536 && np > 1 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        data.par_chunks_exact_mut(panel_len).enumerate().for_each(pack_panel);
        return PackedB { k, n, data };
    }
    data.chunks_exact_mut(panel_len).enumerate().for_each(pack_panel);
    PackedB { k, n, data }
}

/// Pack rows `[m0, m0+mc) x cols [k0, k0+kc)` of `A` (`lda`) into `[m_panel][kc][MR]`.
fn pack_a(a: &[f32], lda: usize, m0: usize, mc: usize, k0: usize, kc: usize, out: &mut [f32]) {
    let mp = mc.div_ceil(MR);
    for p in 0..mp {
        let r0 = p * MR;
        let h = MR.min(mc - r0);
        let dst = &mut out[p * kc * MR..(p + 1) * kc * MR];
        for r in 0..MR {
            if r < h {
                let src = &a[(m0 + r0 + r) * lda + k0..(m0 + r0 + r) * lda + k0 + kc];
                for (kk, v) in src.iter().enumerate() {
                    dst[kk * MR + r] = *v;
                }
            } else {
                for kk in 0..kc {
                    dst[kk * MR + r] = 0.0;
                }
            }
        }
    }
}

/// 8x12 aarch64 NEON FMA micro-kernel accumulating `kc` outer products into an `MR x NR` tile of `c`.
///
/// # Safety
/// - `a` must be valid for reads of `kc * MR` `f32` elements.
/// - `b` must be valid for reads of `kc * NR` `f32` elements.
/// - For every row `r in 0..MR`, `c.add(r * ldc)` must be valid for writes (and reads if `acc`) of `NR` `f32`
///   elements with no aliasing across rows (`ldc >= NR`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn kernel_8x12(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    use std::arch::aarch64::*;
    // SAFETY: Caller upholds pointer bounds and non-aliasing invariants documented in `# Safety`.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let (mut c00, mut c01, mut c02, mut c10, mut c11, mut c12) = (z, z, z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c30, mut c31, mut c32) = (z, z, z, z, z, z);
        let (mut c40, mut c41, mut c42, mut c50, mut c51, mut c52) = (z, z, z, z, z, z);
        let (mut c60, mut c61, mut c62, mut c70, mut c71, mut c72) = (z, z, z, z, z, z);
        let (mut pa, mut pb) = (a, b);
        for _ in 0..kc {
            let a0 = vld1q_f32(pa);
            let a1 = vld1q_f32(pa.add(4));
            let b0 = vld1q_f32(pb);
            let b1 = vld1q_f32(pb.add(4));
            let b2 = vld1q_f32(pb.add(8));
            c00 = vfmaq_laneq_f32::<0>(c00, b0, a0);
            c01 = vfmaq_laneq_f32::<0>(c01, b1, a0);
            c02 = vfmaq_laneq_f32::<0>(c02, b2, a0);
            c10 = vfmaq_laneq_f32::<1>(c10, b0, a0);
            c11 = vfmaq_laneq_f32::<1>(c11, b1, a0);
            c12 = vfmaq_laneq_f32::<1>(c12, b2, a0);
            c20 = vfmaq_laneq_f32::<2>(c20, b0, a0);
            c21 = vfmaq_laneq_f32::<2>(c21, b1, a0);
            c22 = vfmaq_laneq_f32::<2>(c22, b2, a0);
            c30 = vfmaq_laneq_f32::<3>(c30, b0, a0);
            c31 = vfmaq_laneq_f32::<3>(c31, b1, a0);
            c32 = vfmaq_laneq_f32::<3>(c32, b2, a0);
            c40 = vfmaq_laneq_f32::<0>(c40, b0, a1);
            c41 = vfmaq_laneq_f32::<0>(c41, b1, a1);
            c42 = vfmaq_laneq_f32::<0>(c42, b2, a1);
            c50 = vfmaq_laneq_f32::<1>(c50, b0, a1);
            c51 = vfmaq_laneq_f32::<1>(c51, b1, a1);
            c52 = vfmaq_laneq_f32::<1>(c52, b2, a1);
            c60 = vfmaq_laneq_f32::<2>(c60, b0, a1);
            c61 = vfmaq_laneq_f32::<2>(c61, b1, a1);
            c62 = vfmaq_laneq_f32::<2>(c62, b2, a1);
            c70 = vfmaq_laneq_f32::<3>(c70, b0, a1);
            c71 = vfmaq_laneq_f32::<3>(c71, b1, a1);
            c72 = vfmaq_laneq_f32::<3>(c72, b2, a1);
            pa = pa.add(MR);
            pb = pb.add(NR);
        }
        macro_rules! st {
            ($r:expr, $x0:expr, $x1:expr, $x2:expr) => {{
                let p = c.add($r * ldc);
                if acc {
                    vst1q_f32(p, vaddq_f32(vld1q_f32(p), $x0));
                    vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), $x1));
                    vst1q_f32(p.add(8), vaddq_f32(vld1q_f32(p.add(8)), $x2));
                } else {
                    vst1q_f32(p, $x0);
                    vst1q_f32(p.add(4), $x1);
                    vst1q_f32(p.add(8), $x2);
                }
            }};
        }
        st!(0, c00, c01, c02);
        st!(1, c10, c11, c12);
        st!(2, c20, c21, c22);
        st!(3, c30, c31, c32);
        st!(4, c40, c41, c42);
        st!(5, c50, c51, c52);
        st!(6, c60, c61, c62);
        st!(7, c70, c71, c72);
    }
}

/// Portable scalar 8x12 micro-kernel fallback for non-aarch64 targets.
///
/// # Safety
/// - `a` must be valid for reads of `kc * MR` `f32` elements.
/// - `b` must be valid for reads of `kc * NR` `f32` elements.
/// - For every row `r in 0..MR`, `c.add(r * ldc)` must be valid for writes (and reads if `acc`) of `NR` `f32`
///   elements with `ldc >= NR`.
#[cfg(not(target_arch = "aarch64"))]
unsafe fn kernel_8x12(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    // SAFETY: Caller upholds pointer bounds and non-aliasing invariants documented in `# Safety`.
    unsafe {
        let mut t = [[0f32; NR]; MR];
        for kk in 0..kc {
            for r in 0..MR {
                let av = *a.add(kk * MR + r);
                for j in 0..NR {
                    t[r][j] += av * *b.add(kk * NR + j);
                }
            }
        }
        for r in 0..MR {
            for j in 0..NR {
                let p = c.add(r * ldc + j);
                *p = if acc { *p + t[r][j] } else { t[r][j] };
            }
        }
    }
}

thread_local! {
    static ABUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `C` rows `[m0, m0+m)` (`c` points at row `m0`, stride `ldc`) = `A` rows `[m0, m0+m)` (`lda`) x `B` (packed).
pub fn gemm_rows(a: &[f32], lda: usize, m0: usize, m: usize, b: &PackedB, c: &mut [f32], ldc: usize) {
    let (k, n) = (b.k, b.n);
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= n, "sgemm_neon::gemm_rows: ldc ({ldc}) < n ({n})");
    let c_need =
        (m - 1).checked_mul(ldc).and_then(|v| v.checked_add(n)).expect("sgemm_neon::gemm_rows: c size overflow");
    assert!(c.len() >= c_need, "sgemm_neon::gemm_rows: c slice too short");
    if k == 0 {
        for r in 0..m {
            c[r * ldc..r * ldc + n].fill(0.0);
        }
        return;
    }
    let np = n.div_ceil(NR);
    let b_need = np.checked_mul(k).and_then(|v| v.checked_mul(NR)).expect("sgemm_neon::gemm_rows: b size overflow");
    assert!(b.data.len() >= b_need, "sgemm_neon::gemm_rows: PackedB data too short");
    assert!(lda >= k, "sgemm_neon::gemm_rows: lda ({lda}) < k ({k})");
    let a_need = m0
        .checked_add(m - 1)
        .and_then(|r| r.checked_mul(lda))
        .and_then(|v| v.checked_add(k))
        .expect("sgemm_neon::gemm_rows: a size overflow");
    assert!(a.len() >= a_need, "sgemm_neon::gemm_rows: a slice too short");
    ABUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        let need = MC.div_ceil(MR) * MR * KC;
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let mut tmp = [0f32; MR * NR];
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            let acc = k0 > 0;
            let mut mb = 0;
            while mb < m {
                let mc = MC.min(m - mb);
                pack_a(a, lda, m0 + mb, mc, k0, kc, &mut buf);
                let mp = mc.div_ceil(MR);
                for p in 0..np {
                    let j0 = p * NR;
                    let w = NR.min(n - j0);
                    let bp = b.data[p * k * NR + k0 * NR..].as_ptr();
                    for q in 0..mp {
                        let r0 = mb + q * MR;
                        let h = MR.min(m - r0);
                        let ap = buf[q * kc * MR..].as_ptr();
                        if h == MR && w == NR {
                            // SAFETY: `ap` holds `kc * MR` floats, `bp` holds `kc * NR` floats, and `r0 + MR <= m`,
                            // `j0 + NR <= n <= ldc` ensure all `MR x NR` writes stay within `c`.
                            unsafe { kernel_8x12(kc, ap, bp, c.as_mut_ptr().add(r0 * ldc + j0), ldc, acc) };
                        } else {
                            // SAFETY: `ap`/`bp` hold `kc * MR` / `kc * NR` floats; `tmp` holds `MR * NR` floats.
                            unsafe { kernel_8x12(kc, ap, bp, tmp.as_mut_ptr(), NR, false) };
                            for r in 0..h {
                                let row = &mut c[(r0 + r) * ldc + j0..(r0 + r) * ldc + j0 + w];
                                let t = &tmp[r * NR..r * NR + w];
                                if acc {
                                    row.iter_mut().zip(t).for_each(|(x, y)| *x += *y);
                                } else {
                                    row.copy_from_slice(t);
                                }
                            }
                        }
                    }
                }
                mb += mc;
            }
            k0 += kc;
        }
    });
}

/// `C (m x n) = A (m x k) x B (packed)`, rows split over the rayon pool when `par`.
pub fn gemm(a: &[f32], m: usize, b: &PackedB, c: &mut [f32], par: bool) {
    let (k, n) = (b.k, b.n);
    if m == 0 || n == 0 {
        return;
    }
    let mn = m.checked_mul(n).expect("sgemm_neon::gemm: m * n overflow");
    let mk = m.checked_mul(k).expect("sgemm_neon::gemm: m * k overflow");
    assert!(c.len() >= mn, "sgemm_neon::gemm: c slice too short");
    assert!(a.len() >= mk, "sgemm_neon::gemm: a slice too short");
    if k == 0 {
        c[..mn].fill(0.0);
        return;
    }
    #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
    let t = 1usize;
    #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
    let t = rayon::current_num_threads();
    if par && t > 1 && m >= 2 * MR * t {
        use rayon::prelude::*;
        let rows = m.div_ceil(t).next_multiple_of(MR);
        c[..mn].par_chunks_mut(rows * n).enumerate().for_each(|(i, cc)| {
            let r0 = i * rows;
            let mm = cc.len() / n;
            gemm_rows(&a[r0 * k..], k, 0, mm, b, cc, n);
        });
    } else {
        gemm_rows(a, k, 0, m, b, c, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_b_parallel_matches_serial_bit_exact() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for &(k, n) in &[(256usize, 300usize), (301, 257), (0, 16), (16, 0)] {
            let b: Vec<f32> = (0..k * n).map(|_| next()).collect();
            let p1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let p4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
            let pb1 = p1.install(|| pack_b(&b, k, n, n));
            let pb4 = p4.install(|| pack_b(&b, k, n, n));
            assert_eq!(pb1.k, pb4.k);
            assert_eq!(pb1.n, pb4.n);
            assert!(
                pb1.data.iter().zip(&pb4.data).all(|(x, y)| x.to_bits() == y.to_bits()),
                "pack_b mismatch k={k} n={n}"
            );
            // Also verify pack_b_t agrees bit-for-bit with explicit transpose + pack_b.
            let mut bt = vec![0f32; n * k];
            for kk in 0..k {
                for j in 0..n {
                    bt[j * k + kk] = b[kk * n + j];
                }
            }
            let pbt1 = p1.install(|| pack_b_t(&bt, k, n));
            let pbt4 = p4.install(|| pack_b_t(&bt, k, n));
            assert!(
                pbt1.data.iter().zip(&pb1.data).all(|(x, y)| x.to_bits() == y.to_bits()),
                "pack_b_t vs pack_b mismatch k={k} n={n}"
            );
            assert!(
                pbt4.data.iter().zip(&pbt1.data).all(|(x, y)| x.to_bits() == y.to_bits()),
                "pack_b_t parallel mismatch k={k} n={n}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "PackedB data too short")]
    fn gemm_rows_rejects_short_packed_b() {
        let a = vec![1.0f32; MR * 4];
        let b = PackedB { k: 4, n: NR, data: vec![0.0; 4] };
        let mut c = vec![0.0f32; MR * NR];
        gemm_rows(&a, 4, 0, MR, &b, &mut c, NR);
    }

    #[test]
    fn gemm_rows_strided_ldc_preserves_padding_and_matches_pack_b_t() {
        let mut seed = 97u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for &(m, n, k, ldc) in
            &[(7usize, 19usize, 23usize, 19usize), (7, 19, 23, 25), (1, 1, 1, 1), (16, 24, 37, 29), (9, 12, 5, 12)]
        {
            let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let bt: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut b = vec![0f32; k * n];
            for j in 0..n {
                for kk in 0..k {
                    b[kk * n + j] = bt[j * k + kk];
                }
            }
            let pb_ref = pack_b(&b, k, n, n);
            let pb_got = pack_b_t(&bt, k, n);
            let sentinel = -123.5f32;
            let c_len = (m - 1) * ldc + n;
            let mut c_ref = vec![sentinel; c_len];
            let mut c_got = vec![sentinel; c_len];
            gemm_rows(&a, k, 0, m, &pb_ref, &mut c_ref, ldc);
            gemm_rows(&a, k, 0, m, &pb_got, &mut c_got, ldc);
            for (i, (x, y)) in c_got.iter().zip(&c_ref).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "gemm_rows mismatch at {i} for {m}x{n}x{k} ldc={ldc}");
            }
            for r in 0..m.saturating_sub(1) {
                for j in n..ldc {
                    assert_eq!(
                        c_got[r * ldc + j].to_bits(),
                        sentinel.to_bits(),
                        "gemm_rows clobbered stride padding at ({r},{j})"
                    );
                }
            }
        }
    }
}
