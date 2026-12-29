//! Portable SIMD kernels for x86_64 (AVX-512F / AVX2+FMA / SSE2) and wasm32 (`simd128`).
//! (aarch64 NEON element-wise kernels live in [`crate::fast`].)
//!
//! Selection (Rust `cfg` + runtime detection):
//! * `x86_64`: AVX-512F (16 lanes, pure `avx512f` with `>= 8`-element tail handoff to AVX2+FMA), else AVX2+FMA
//!   (8 lanes), else SSE2 (4 lanes, always present on `x86_64`). Detected once at runtime and overridable via
//!   `BURN_FAST_SIMD` (`off|scalar`, `sse|sse2`, `avx2`, `avx512|auto`).
//! * `wasm32` with `target_feature = "simd128"`: WebAssembly SIMD (4 lanes).
//! * Any other target: returns `0` (`false` for panel ops) so callers run their native/scalar paths.
//!
//! Kernels are written once over an internal `Lanes` abstraction, matching the Cephes-style polynomials, NaN
//! propagation, and overflow / underflow edge behavior of [`crate::fast`].
#![allow(dead_code)]

trait Lanes: Copy {
    const N: usize;
    /// True on architectures with 32 architectural SIMD registers (e.g. AVX-512), false on 16-register ISAs.
    const REGS_32: bool = false;
    type Mask: Copy;

    /// Loads `Self::N` contiguous `f32` values from `p` (unaligned load).
    ///
    /// # Safety
    /// `p` must be valid for reads of `Self::N` `f32` elements.
    unsafe fn load(p: *const f32) -> Self;

    /// Stores `Self::N` contiguous `f32` values to `p` (unaligned store).
    ///
    /// # Safety
    /// `p` must be valid for writes of `Self::N` `f32` elements.
    unsafe fn store(self, p: *mut f32);

    fn splat(x: f32) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    /// Lane-wise minimum preserving `NaN` in `self` (matches scalar/NEON `exp_v(NaN)`).
    fn min(self, b: Self) -> Self;
    /// Lane-wise maximum preserving `NaN` in `self` (matches scalar/NEON `exp_v(NaN)`).
    fn max(self, b: Self) -> Self;
    /// `self * b + c` (fused where the target has FMA).
    fn fma(self, b: Self, c: Self) -> Self;
    /// Round to nearest integer (ties to even).
    fn round(self) -> Self;
    /// `self * 2^n` for integral-valued `n` in `[-150, 128]`, computed as `(self * 2^(n >> 1)) * 2^(n - (n >> 1))`
    /// so `n = 128` (where `2^128` overflows `f32`, while `e * 2^128 <= f32::MAX`) and subnormals stay exact.
    fn mul_pow2(self, n: Self) -> Self;
    /// `((bits >> 23) & 0xff) as f32`.
    fn exp_field(self) -> Self;
    /// `from_bits((bits & 0x007f_ffff) | 0x3f00_0000)`: mantissa in `[0.5, 1.0)`.
    fn mant_half(self) -> Self;
    fn lt(self, b: Self) -> Self::Mask;
    fn gt(self, b: Self) -> Self::Mask;
    fn eq(self, b: Self) -> Self::Mask;
    /// `mask ? a : b`.
    fn select(mask: Self::Mask, a: Self, b: Self) -> Self;
    fn abs(self) -> Self;
    /// `|self|` with the sign bit of `s`.
    fn copysign(self, s: Self) -> Self;
    /// Returns `true` iff every lane is a finite positive normal float (`f32::MIN_POSITIVE..=f32::MAX`, non-`NaN`).
    fn all_normal_pos(self) -> bool;
    fn hsum(self) -> f32;
    fn hmin(self) -> f32;
    fn hmax(self) -> f32;
}

const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;

#[inline(always)]
fn exp_v<L: Lanes>(x0: L) -> L {
    let x = x0.max(L::splat(-104.0)).min(L::splat(88.722_83));
    let n = x.mul(L::splat(std::f32::consts::LOG2_E)).round();
    let r = n.fma(L::splat(-LN2_HI), x);
    let r = n.fma(L::splat(-LN2_LO), r);
    let mut p = L::splat(1.987_569_1e-4);
    p = p.fma(r, L::splat(1.398_199_9e-3));
    p = p.fma(r, L::splat(8.333_452e-3));
    p = p.fma(r, L::splat(4.166_579_6e-2));
    p = p.fma(r, L::splat(1.666_666_5e-1));
    p = p.fma(r, L::splat(5e-1));
    let e = p.mul(r).fma(r, r).add(L::splat(1.0));
    let y = e.mul_pow2(n);
    let y = L::select(x0.gt(L::splat(88.722_83)), L::splat(f32::INFINITY), y);
    L::select(x0.lt(L::splat(-104.0)), L::splat(0.0), y)
}

/// Cephes `logf` for positive normal finite lanes (callers must verify `x.all_normal_pos()`).
#[inline(always)]
fn log_v<L: Lanes>(x: L) -> L {
    let e0 = x.exp_field().sub(L::splat(126.0));
    let m0 = x.mant_half();
    let small = m0.lt(L::splat(std::f32::consts::FRAC_1_SQRT_2));
    let ef = L::select(small, e0.sub(L::splat(1.0)), e0);
    let m = L::select(small, m0.add(m0), m0).sub(L::splat(1.0));
    let z = m.mul(m);
    let mut y = L::splat(7.037_683_6e-2);
    y = y.fma(m, L::splat(-1.151_461e-1));
    y = y.fma(m, L::splat(1.167_699_9e-1));
    y = y.fma(m, L::splat(-1.242_014_1e-1));
    y = y.fma(m, L::splat(1.424_932_3e-1));
    y = y.fma(m, L::splat(-1.666_805_8e-1));
    y = y.fma(m, L::splat(2.000_071_5e-1));
    y = y.fma(m, L::splat(-2.499_999_4e-1));
    y = y.fma(m, L::splat(3.333_333_1e-1));
    y = y.mul(m).mul(z);
    y = ef.fma(L::splat(LN2_LO), y);
    y = z.fma(L::splat(-0.5), y);
    ef.fma(L::splat(LN2_HI), m.add(y))
}

#[inline(always)]
fn log_checked<L: Lanes>(x: L) -> L {
    const { assert!(L::N <= 16) };
    if x.all_normal_pos() {
        log_v(x)
    } else {
        let mut t = [0f32; 16];
        // SAFETY: `const { assert!(L::N <= 16) }` guarantees `t` has space for `L::N` floats.
        unsafe {
            x.store(t.as_mut_ptr());
            for z in t[..L::N].iter_mut() {
                *z = z.ln();
            }
            L::load(t.as_ptr())
        }
    }
}

/// Generic slice drivers: process whole vectors, return the index of the first unprocessed element.
mod g {
    use super::*;

    #[inline(always)]
    pub fn exp<L: Lanes>(v: &mut [f32]) -> usize {
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                exp_v(L::load(p)).store(p);
            }
            i += L::N;
        }
        i
    }

    #[inline(always)]
    pub fn log<L: Lanes>(v: &mut [f32]) -> usize {
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                log_checked(L::load(p)).store(p);
            }
            i += L::N;
        }
        i
    }

    #[inline(always)]
    pub fn sigmoid<L: Lanes>(v: &mut [f32]) -> usize {
        let one = L::splat(1.0);
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                let e = exp_v(L::splat(0.0).sub(L::load(p)));
                one.div(one.add(e)).store(p);
            }
            i += L::N;
        }
        i
    }

    #[inline(always)]
    pub fn tanh<L: Lanes>(v: &mut [f32]) -> usize {
        let (one, two) = (L::splat(1.0), L::splat(2.0));
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                let x = L::load(p);
                let e = exp_v(two.mul(x.abs()));
                one.sub(two.div(e.add(one))).copysign(x).store(p);
            }
            i += L::N;
        }
        i
    }

    /// `v = exp(v - m)`; returns `(index_reached, partial_sum)`.
    #[inline(always)]
    pub fn exp_shift_sum<L: Lanes>(v: &mut [f32], m: f32) -> (usize, f32) {
        let mv = L::splat(m);
        let mut acc = L::splat(0.0);
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                let e = exp_v(L::load(p).sub(mv));
                e.store(p);
                acc = acc.add(e);
            }
            i += L::N;
        }
        (i, acc.hsum())
    }

    #[inline(always)]
    pub fn swoosh<L: Lanes>(v: &mut [f32], a: f32, b: f32, one: f32, d: f32) -> usize {
        let (av, bv, onev, dv, inf) = (L::splat(a), L::splat(b), L::splat(one), L::splat(d), L::splat(f32::INFINITY));
        let mut i = 0;
        while i + L::N <= v.len() {
            // SAFETY: `i + L::N <= v.len()` guarantees `p..p+L::N` is valid for reads and writes.
            unsafe {
                let p = v.as_mut_ptr().add(i);
                let x = L::load(p);
                let sub = x.sub(av);
                let mul = x.mul(bv);
                let l = log_checked(exp_v(sub).add(onev));
                let w = L::select(l.eq(inf), sub, l);
                w.sub(mul).sub(dv).store(p);
            }
            i += L::N;
        }
        i
    }

    /// `y += a * x`; returns index reached.
    #[inline(always)]
    pub fn axpy<L: Lanes>(a: f32, x: &[f32], y: &mut [f32]) -> usize {
        let n = x.len().min(y.len());
        let av = L::splat(a);
        let mut i = 0;
        while i + L::N <= n {
            // SAFETY: `i + L::N <= n <= x.len().min(y.len())` guarantees valid reads/writes.
            unsafe {
                let yp = y.as_mut_ptr().add(i);
                av.fma(L::load(x.as_ptr().add(i)), L::load(yp)).store(yp);
            }
            i += L::N;
        }
        i
    }

    /// Sum `x * y` over whole vectors (two accumulators + single-vector tail); returns `(index_reached, partial_sum)`.
    #[inline(always)]
    pub fn dot<L: Lanes>(x: &[f32], y: &[f32]) -> (usize, f32) {
        let n = x.len().min(y.len());
        let (mut a0, mut a1) = (L::splat(0.0), L::splat(0.0));
        let mut i = 0;
        // SAFETY: Every iteration checks `i + 2 * L::N <= n` or `i + L::N <= n` before loading.
        unsafe {
            while i + 2 * L::N <= n {
                let (xp, yp) = (x.as_ptr().add(i), y.as_ptr().add(i));
                a0 = L::load(xp).fma(L::load(yp), a0);
                a1 = L::load(xp.add(L::N)).fma(L::load(yp.add(L::N)), a1);
                i += 2 * L::N;
            }
            if i + L::N <= n {
                a0 = L::load(x.as_ptr().add(i)).fma(L::load(y.as_ptr().add(i)), a0);
                i += L::N;
            }
        }
        (i, a0.add(a1).hsum())
    }

    #[inline(always)]
    fn panel_gemv_nl<L: Lanes, const NL: usize>(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], y: &mut [f32]) {
        let ys = nc.checked_mul(c).expect("panel_gemv: nc * c overflow");
        let wlen = ys.checked_mul(k).expect("panel_gemv: nc * k * c overflow");
        assert!(NL * L::N == c && x.len() >= k && y.len() >= ys && w.len() >= wlen);
        // SAFETY: Bounds of `x` (`>= k`), `y` (`>= nc * c`), `w` (`>= nc * k * c`), and `NL * L::N == c` verified above.
        unsafe {
            for p in 0..nc {
                let wp = w.as_ptr().add(p * k * c);
                let o = y.as_mut_ptr().add(p * c);
                if const { NL <= 2 || L::REGS_32 } {
                    let mut a = [[L::splat(0.0); NL]; 4];
                    let k4 = k & !3;
                    let mut kk = 0;
                    while kk < k4 {
                        for u in 0..4 {
                            let xv = L::splat(*x.get_unchecked(kk + u));
                            let wr = wp.add((kk + u) * c);
                            for l in 0..NL {
                                a[u][l] = xv.fma(L::load(wr.add(l * L::N)), a[u][l]);
                            }
                        }
                        kk += 4;
                    }
                    while kk < k {
                        let xv = L::splat(*x.get_unchecked(kk));
                        let wr = wp.add(kk * c);
                        for l in 0..NL {
                            a[0][l] = xv.fma(L::load(wr.add(l * L::N)), a[0][l]);
                        }
                        kk += 1;
                    }
                    for l in 0..NL {
                        a[0][l].add(a[1][l]).add(a[2][l].add(a[3][l])).store(o.add(l * L::N));
                    }
                } else {
                    // 16-register ISAs (AVX2/SSE2) with NL in {3, 4}: 2-way unroll keeps <= 8 accumulators in registers.
                    let mut a = [[L::splat(0.0); NL]; 2];
                    let k2 = k & !1;
                    let mut kk = 0;
                    while kk < k2 {
                        for u in 0..2 {
                            let xv = L::splat(*x.get_unchecked(kk + u));
                            let wr = wp.add((kk + u) * c);
                            for l in 0..NL {
                                a[u][l] = xv.fma(L::load(wr.add(l * L::N)), a[u][l]);
                            }
                        }
                        kk += 2;
                    }
                    if kk < k {
                        let xv = L::splat(*x.get_unchecked(kk));
                        let wr = wp.add(kk * c);
                        for l in 0..NL {
                            a[0][l] = xv.fma(L::load(wr.add(l * L::N)), a[0][l]);
                        }
                    }
                    for l in 0..NL {
                        a[0][l].add(a[1][l]).store(o.add(l * L::N));
                    }
                }
            }
        }
    }

    /// Panel GEMV: `y[0..nc*c] = x * W`, `W` packed as `nc` panels of `(k x c)` where `c` is a multiple of `L::N`.
    #[inline(always)]
    pub fn panel_gemv<L: Lanes>(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], y: &mut [f32]) {
        let nl = c / L::N;
        assert!((1..=4).contains(&nl) && nl * L::N == c);
        match nl {
            1 => panel_gemv_nl::<L, 1>(w, k, nc, c, x, y),
            2 => panel_gemv_nl::<L, 2>(w, k, nc, c, x, y),
            3 => panel_gemv_nl::<L, 3>(w, k, nc, c, x, y),
            4 => panel_gemv_nl::<L, 4>(w, k, nc, c, x, y),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn panel_matmul_nl<L: Lanes, const NL: usize>(
        w: &[f32],
        k: usize,
        nc: usize,
        c: usize,
        x: &[f32],
        rows: usize,
        y: &mut [f32],
    ) {
        let ys = nc.checked_mul(c).expect("panel_matmul: nc * c overflow");
        let xlen = rows.checked_mul(k).expect("panel_matmul: rows * k overflow");
        let ylen = rows.checked_mul(ys).expect("panel_matmul: rows * nc * c overflow");
        let wlen = ys.checked_mul(k).expect("panel_matmul: nc * k * c overflow");
        assert!(NL * L::N == c && x.len() >= xlen && y.len() >= ylen && w.len() >= wlen);
        let mut r = 0;
        // SAFETY: Bounds of `x` (`>= rows * k`), `y` (`>= rows * nc * c`), `w` (`>= nc * k * c`), and `NL * L::N == c` verified above.
        unsafe {
            if const { NL <= 2 || L::REGS_32 } {
                while r + 4 <= rows {
                    for p in 0..nc {
                        let wp = w.as_ptr().add(p * k * c);
                        let mut a = [[L::splat(0.0); NL]; 4];
                        for kk in 0..k {
                            let wr = wp.add(kk * c);
                            let mut wv = [L::splat(0.0); NL];
                            for l in 0..NL {
                                wv[l] = L::load(wr.add(l * L::N));
                            }
                            for i in 0..4 {
                                let xv = L::splat(*x.get_unchecked((r + i) * k + kk));
                                for l in 0..NL {
                                    a[i][l] = xv.fma(wv[l], a[i][l]);
                                }
                            }
                        }
                        for i in 0..4 {
                            let o = y.as_mut_ptr().add((r + i) * ys + p * c);
                            for l in 0..NL {
                                a[i][l].store(o.add(l * L::N));
                            }
                        }
                    }
                    r += 4;
                }
            } else {
                // 16-register ISAs (AVX2/SSE2) with NL in {3, 4}: 2 rows x NL accs + NL wv + 1 xv <= 13 regs (no spills).
                while r + 2 <= rows {
                    for p in 0..nc {
                        let wp = w.as_ptr().add(p * k * c);
                        let mut a = [[L::splat(0.0); NL]; 2];
                        for kk in 0..k {
                            let wr = wp.add(kk * c);
                            let mut wv = [L::splat(0.0); NL];
                            for l in 0..NL {
                                wv[l] = L::load(wr.add(l * L::N));
                            }
                            for i in 0..2 {
                                let xv = L::splat(*x.get_unchecked((r + i) * k + kk));
                                for l in 0..NL {
                                    a[i][l] = xv.fma(wv[l], a[i][l]);
                                }
                            }
                        }
                        for i in 0..2 {
                            let o = y.as_mut_ptr().add((r + i) * ys + p * c);
                            for l in 0..NL {
                                a[i][l].store(o.add(l * L::N));
                            }
                        }
                    }
                    r += 2;
                }
            }
        }
        while r < rows {
            panel_gemv_nl::<L, NL>(w, k, nc, c, &x[r * k..r * k + k], &mut y[r * ys..r * ys + ys]);
            r += 1;
        }
    }

    /// Panel matmul: `Y[r] = X[r] * W` for `rows` rows (`x` stride `k`, `y` stride `nc * c`).
    #[inline(always)]
    pub fn panel_matmul<L: Lanes>(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], rows: usize, y: &mut [f32]) {
        let nl = c / L::N;
        assert!((1..=4).contains(&nl) && nl * L::N == c);
        match nl {
            1 => panel_matmul_nl::<L, 1>(w, k, nc, c, x, rows, y),
            2 => panel_matmul_nl::<L, 2>(w, k, nc, c, x, rows, y),
            3 => panel_matmul_nl::<L, 3>(w, k, nc, c, x, rows, y),
            4 => panel_matmul_nl::<L, 4>(w, k, nc, c, x, rows, y),
            _ => unreachable!(),
        }
    }
}

// ------------------------------------------------------------------ x86_64 -------------------------------
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lanes;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub enum Level {
        Off,
        Sse2,
        Avx2,
        Avx512,
    }

    #[derive(Clone, Copy)]
    pub struct Sse(__m128);
    #[derive(Clone, Copy)]
    pub struct Avx(__m256);
    #[derive(Clone, Copy)]
    pub struct Avx512(__m512);

    impl Lanes for Sse {
        const N: usize = 4;
        type Mask = __m128;

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: SSE2 baseline on x86_64; caller ensures `p` is readable for 4 `f32`s.
            unsafe { Sse(_mm_loadu_ps(p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: SSE2 baseline on x86_64; caller ensures `p` is writable for 4 `f32`s.
            unsafe { _mm_storeu_ps(p, self.0) }
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_set1_ps(x)) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_add_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_sub_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_mul_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_div_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn min(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64. `(b, self)` preserves NaN in `self`.
            unsafe { Sse(_mm_min_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn max(self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64. `(b, self)` preserves NaN in `self`.
            unsafe { Sse(_mm_max_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_add_ps(_mm_mul_ps(self.0, b.0), c.0)) }
        }
        #[inline(always)]
        fn round(self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_cvtepi32_ps(_mm_cvtps_epi32(self.0))) }
        }
        #[inline(always)]
        fn mul_pow2(self, n: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe {
                let ni = _mm_cvtps_epi32(n.0);
                let n1 = _mm_srai_epi32::<1>(ni);
                let b = _mm_set1_epi32(127);
                let p1 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(n1, b)));
                let p2 = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(_mm_sub_epi32(ni, n1), b)));
                Sse(_mm_mul_ps(_mm_mul_ps(self.0, p1), p2))
            }
        }
        #[inline(always)]
        fn exp_field(self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe {
                Sse(_mm_cvtepi32_ps(_mm_and_si128(
                    _mm_srli_epi32::<23>(_mm_castps_si128(self.0)),
                    _mm_set1_epi32(0xff),
                )))
            }
        }
        #[inline(always)]
        fn mant_half(self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe {
                let m = _mm_and_si128(_mm_castps_si128(self.0), _mm_set1_epi32(0x007f_ffff));
                Sse(_mm_castsi128_ps(_mm_or_si128(m, _mm_set1_epi32(0x3f00_0000))))
            }
        }
        #[inline(always)]
        fn lt(self, b: Self) -> Self::Mask {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { _mm_cmplt_ps(self.0, b.0) }
        }
        #[inline(always)]
        fn gt(self, b: Self) -> Self::Mask {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { _mm_cmpgt_ps(self.0, b.0) }
        }
        #[inline(always)]
        fn eq(self, b: Self) -> Self::Mask {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { _mm_cmpeq_ps(self.0, b.0) }
        }
        #[inline(always)]
        fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_or_ps(_mm_and_ps(m, a.0), _mm_andnot_ps(m, b.0))) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe { Sse(_mm_andnot_ps(_mm_set1_ps(-0.0), self.0)) }
        }
        #[inline(always)]
        fn copysign(self, s: Self) -> Self {
            // SAFETY: SSE2 is guaranteed on x86_64.
            unsafe {
                let sign = _mm_set1_ps(-0.0);
                Sse(_mm_or_ps(_mm_andnot_ps(sign, self.0), _mm_and_ps(sign, s.0)))
            }
        }
        #[inline(always)]
        fn all_normal_pos(self) -> bool {
            // SAFETY: SSE2 is guaranteed on x86_64; ordered comparisons reject NaN, subnormals, <= 0, and +inf.
            unsafe {
                let ge = _mm_cmpge_ps(self.0, _mm_set1_ps(f32::MIN_POSITIVE));
                let le = _mm_cmple_ps(self.0, _mm_set1_ps(f32::MAX));
                _mm_movemask_ps(_mm_and_ps(ge, le)) == 0b1111
            }
        }
        #[inline(always)]
        fn hsum(self) -> f32 {
            let mut t = [0f32; 4];
            // SAFETY: `t` holds 4 writable floats.
            unsafe { self.store(t.as_mut_ptr()) };
            (t[0] + t[1]) + (t[2] + t[3])
        }
        #[inline(always)]
        fn hmin(self) -> f32 {
            let mut t = [0f32; 4];
            // SAFETY: `t` holds 4 writable floats.
            unsafe { self.store(t.as_mut_ptr()) };
            t.iter().copied().fold(f32::INFINITY, f32::min)
        }
        #[inline(always)]
        fn hmax(self) -> f32 {
            let mut t = [0f32; 4];
            // SAFETY: `t` holds 4 writable floats.
            unsafe { self.store(t.as_mut_ptr()) };
            t.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        }
    }

    impl Lanes for Avx {
        const N: usize = 8;
        type Mask = __m256;

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`; caller guarantees 8 readable floats.
            unsafe { Avx(_mm256_loadu_ps(p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`; caller guarantees 8 writable floats.
            unsafe { _mm256_storeu_ps(p, self.0) }
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_set1_ps(x)) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_add_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_sub_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_mul_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_div_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn min(self, b: Self) -> Self {
            // SAFETY: Invoked only inside `avx2,fma`; `(b, self)` preserves NaN in `self`.
            unsafe { Avx(_mm256_min_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn max(self, b: Self) -> Self {
            // SAFETY: Invoked only inside `avx2,fma`; `(b, self)` preserves NaN in `self`.
            unsafe { Avx(_mm256_max_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_fmadd_ps(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn round(self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
        }
        #[inline(always)]
        fn mul_pow2(self, n: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe {
                let ni = _mm256_cvtps_epi32(n.0);
                let n1 = _mm256_srai_epi32::<1>(ni);
                let b = _mm256_set1_epi32(127);
                let p1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n1, b)));
                let p2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_sub_epi32(ni, n1), b)));
                Avx(_mm256_mul_ps(_mm256_mul_ps(self.0, p1), p2))
            }
        }
        #[inline(always)]
        fn exp_field(self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe {
                Avx(_mm256_cvtepi32_ps(_mm256_and_si256(
                    _mm256_srli_epi32::<23>(_mm256_castps_si256(self.0)),
                    _mm256_set1_epi32(0xff),
                )))
            }
        }
        #[inline(always)]
        fn mant_half(self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe {
                let m = _mm256_and_si256(_mm256_castps_si256(self.0), _mm256_set1_epi32(0x007f_ffff));
                Avx(_mm256_castsi256_ps(_mm256_or_si256(m, _mm256_set1_epi32(0x3f00_0000))))
            }
        }
        #[inline(always)]
        fn lt(self, b: Self) -> Self::Mask {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn gt(self, b: Self) -> Self::Mask {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn eq(self, b: Self) -> Self::Mask {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_blendv_ps(b.0, a.0, m)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe { Avx(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0)) }
        }
        #[inline(always)]
        fn copysign(self, s: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx2,fma")]`.
            unsafe {
                let sign = _mm256_set1_ps(-0.0);
                Avx(_mm256_or_ps(_mm256_andnot_ps(sign, self.0), _mm256_and_ps(sign, s.0)))
            }
        }
        #[inline(always)]
        fn all_normal_pos(self) -> bool {
            // SAFETY: Invoked only inside `avx2,fma`; ordered comparisons reject NaN, subnormals, <= 0, and +inf.
            unsafe {
                let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(self.0, _mm256_set1_ps(f32::MIN_POSITIVE));
                let le = _mm256_cmp_ps::<_CMP_LE_OQ>(self.0, _mm256_set1_ps(f32::MAX));
                _mm256_movemask_ps(_mm256_and_ps(ge, le)) == 0xFF
            }
        }
        #[inline(always)]
        fn hsum(self) -> f32 {
            let mut t = [0f32; 8];
            // SAFETY: `t` holds 8 writable floats; inlined inside `avx2,fma`.
            unsafe { self.store(t.as_mut_ptr()) };
            ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]))
        }
        #[inline(always)]
        fn hmin(self) -> f32 {
            let mut t = [0f32; 8];
            // SAFETY: `t` holds 8 writable floats; inlined inside `avx2,fma`.
            unsafe { self.store(t.as_mut_ptr()) };
            t.iter().copied().fold(f32::INFINITY, f32::min)
        }
        #[inline(always)]
        fn hmax(self) -> f32 {
            let mut t = [0f32; 8];
            // SAFETY: `t` holds 8 writable floats; inlined inside `avx2,fma`.
            unsafe { self.store(t.as_mut_ptr()) };
            t.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        }
    }

    /// Strict pure-AVX-512F 16-lane vector (zero `avx512dq` instructions).
    impl Lanes for Avx512 {
        const N: usize = 16;
        const REGS_32: bool = true;
        type Mask = __mmask16;

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`; caller guarantees 16 readable floats.
            unsafe { Avx512(_mm512_loadu_ps(p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`; caller guarantees 16 writable floats.
            unsafe { _mm512_storeu_ps(p, self.0) }
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_set1_ps(x)) }
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_add_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_sub_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_mul_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_div_ps(self.0, b.0)) }
        }
        #[inline(always)]
        fn min(self, b: Self) -> Self {
            // SAFETY: Invoked only inside `avx512f`; `(b, self)` preserves NaN in `self`.
            unsafe { Avx512(_mm512_min_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn max(self, b: Self) -> Self {
            // SAFETY: Invoked only inside `avx512f`; `(b, self)` preserves NaN in `self`.
            unsafe { Avx512(_mm512_max_ps(b.0, self.0)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            // SAFETY: Invoked only when inlined inside `#[target_feature(enable = "avx512f")]`.
            unsafe { Avx512(_mm512_fmadd_ps(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn round(self) -> Self {
            // SAFETY: Pure AVX-512F `VRNDSCALEPS` with M=0, nearest-even, no exceptions.
            unsafe { Avx512(_mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
        }
        #[inline(always)]
        fn mul_pow2(self, n: Self) -> Self {
            // SAFETY: Pure AVX-512F integer/float intrinsics; inlined inside `avx512f`.
            unsafe {
                let ni = _mm512_cvtps_epi32(n.0);
                let n1 = _mm512_srai_epi32::<1>(ni);
                let b = _mm512_set1_epi32(127);
                let p1 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(n1, b)));
                let p2 = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_sub_epi32(ni, n1), b)));
                Avx512(_mm512_mul_ps(_mm512_mul_ps(self.0, p1), p2))
            }
        }
        #[inline(always)]
        fn exp_field(self) -> Self {
            // SAFETY: Pure AVX-512F integer/float intrinsics; inlined inside `avx512f`.
            unsafe {
                Avx512(_mm512_cvtepi32_ps(_mm512_and_si512(
                    _mm512_srli_epi32::<23>(_mm512_castps_si512(self.0)),
                    _mm512_set1_epi32(0xff),
                )))
            }
        }
        #[inline(always)]
        fn mant_half(self) -> Self {
            // SAFETY: Pure AVX-512F integer/float intrinsics; inlined inside `avx512f`.
            unsafe {
                let m = _mm512_and_si512(_mm512_castps_si512(self.0), _mm512_set1_epi32(0x007f_ffff));
                Avx512(_mm512_castsi512_ps(_mm512_or_si512(m, _mm512_set1_epi32(0x3f00_0000))))
            }
        }
        #[inline(always)]
        fn lt(self, b: Self) -> Self::Mask {
            // SAFETY: Pure AVX-512F `_mm512_cmp_ps_mask`; inlined inside `avx512f`.
            unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn gt(self, b: Self) -> Self::Mask {
            // SAFETY: Pure AVX-512F `_mm512_cmp_ps_mask`; inlined inside `avx512f`.
            unsafe { _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn eq(self, b: Self) -> Self::Mask {
            // SAFETY: Pure AVX-512F `_mm512_cmp_ps_mask`; inlined inside `avx512f`.
            unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, b.0) }
        }
        #[inline(always)]
        fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            // SAFETY: Pure AVX-512F `_mm512_mask_blend_ps(k, src0, src1)` selects `src1` (`a`) when `k` bit is 1.
            unsafe { Avx512(_mm512_mask_blend_ps(m, b.0, a.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            // SAFETY: Pure AVX-512F integer bitwise clear of sign bit (avoids `avx512dq` `_mm512_andnot_ps`).
            unsafe {
                let sign = _mm512_set1_epi32(i32::MIN);
                Avx512(_mm512_castsi512_ps(_mm512_andnot_si512(sign, _mm512_castps_si512(self.0))))
            }
        }
        #[inline(always)]
        fn copysign(self, s: Self) -> Self {
            // SAFETY: Pure AVX-512F integer bitwise ops (avoids `avx512dq` FP bitwise ops).
            unsafe {
                let sign = _mm512_set1_epi32(i32::MIN);
                let mag = _mm512_andnot_si512(sign, _mm512_castps_si512(self.0));
                let sgn = _mm512_and_si512(sign, _mm512_castps_si512(s.0));
                Avx512(_mm512_castsi512_ps(_mm512_or_si512(mag, sgn)))
            }
        }
        #[inline(always)]
        fn all_normal_pos(self) -> bool {
            // SAFETY: Pure AVX-512F ordered mask comparisons reject NaN, subnormals, <= 0, and +inf.
            unsafe {
                let ge = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, _mm512_set1_ps(f32::MIN_POSITIVE));
                let le = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self.0, _mm512_set1_ps(f32::MAX));
                (ge & le) == 0xFFFF
            }
        }
        #[inline(always)]
        fn hsum(self) -> f32 {
            // SAFETY: Pure AVX-512F (`_mm512_extractf64x4_pd`, avoids `avx512dq`) + AVX/SSE reduction.
            unsafe {
                let lo = _mm512_castps512_ps256(self.0);
                let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(self.0)));
                let s8 = _mm256_add_ps(lo, hi);
                let s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps::<1>(s8));
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2)))
            }
        }
        #[inline(always)]
        fn hmin(self) -> f32 {
            // SAFETY: Pure AVX-512F (`_mm512_extractf64x4_pd`) + AVX/SSE reduction.
            unsafe {
                let lo = _mm512_castps512_ps256(self.0);
                let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(self.0)));
                let m8 = _mm256_min_ps(lo, hi);
                let m4 = _mm_min_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
                let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
                _mm_cvtss_f32(_mm_min_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2)))
            }
        }
        #[inline(always)]
        fn hmax(self) -> f32 {
            // SAFETY: Pure AVX-512F (`_mm512_extractf64x4_pd`) + AVX/SSE reduction.
            unsafe {
                let lo = _mm512_castps512_ps256(self.0);
                let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(self.0)));
                let m8 = _mm256_max_ps(lo, hi);
                let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
                let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2)))
            }
        }
    }

    /// Active x86_64 SIMD level (detected once at runtime; honors `BURN_FAST_SIMD`).
    pub fn level() -> Level {
        use std::sync::OnceLock;
        static L: OnceLock<Level> = OnceLock::new();
        *L.get_or_init(|| {
            let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            let has_avx512 = has_avx2 && is_x86_feature_detected!("avx512f");
            let env = std::env::var("BURN_FAST_SIMD").ok();
            match env.as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
                Some("off" | "scalar") => Level::Off,
                Some("sse" | "sse2") => Level::Sse2,
                Some("avx2") => {
                    if has_avx2 {
                        Level::Avx2
                    } else {
                        Level::Sse2
                    }
                }
                _ => {
                    if has_avx512 {
                        Level::Avx512
                    } else if has_avx2 {
                        Level::Avx2
                    } else {
                        Level::Sse2
                    }
                }
            }
        })
    }

    /// AVX2+FMA instantiations of the generic drivers.
    pub mod avx {
        use super::Avx;
        use crate::simd::g;

        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn exp(v: &mut [f32]) -> usize {
            g::exp::<Avx>(v)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn log(v: &mut [f32]) -> usize {
            g::log::<Avx>(v)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn sigmoid(v: &mut [f32]) -> usize {
            g::sigmoid::<Avx>(v)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn tanh(v: &mut [f32]) -> usize {
            g::tanh::<Avx>(v)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn exp_shift_sum(v: &mut [f32], m: f32) -> (usize, f32) {
            g::exp_shift_sum::<Avx>(v, m)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn axpy(a: f32, x: &[f32], y: &mut [f32]) -> usize {
            g::axpy::<Avx>(a, x, y)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn dot(x: &[f32], y: &[f32]) -> (usize, f32) {
            g::dot::<Avx>(x, y)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn panel_gemv(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], y: &mut [f32]) {
            g::panel_gemv::<Avx>(w, k, nc, c, x, y)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn panel_matmul(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], rows: usize, y: &mut [f32]) {
            g::panel_matmul::<Avx>(w, k, nc, c, x, rows, y)
        }
        /// # Safety
        /// CPU must support `avx2` and `fma`.
        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn swoosh(v: &mut [f32], a: f32, b: f32, one: f32, d: f32) -> usize {
            g::swoosh::<Avx>(v, a, b, one, d)
        }
    }

    /// Pure AVX-512F instantiations of the generic drivers.
    pub mod avx512 {
        use super::Avx512;
        use crate::simd::g;

        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn exp(v: &mut [f32]) -> usize {
            g::exp::<Avx512>(v)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn log(v: &mut [f32]) -> usize {
            g::log::<Avx512>(v)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn sigmoid(v: &mut [f32]) -> usize {
            g::sigmoid::<Avx512>(v)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn tanh(v: &mut [f32]) -> usize {
            g::tanh::<Avx512>(v)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn exp_shift_sum(v: &mut [f32], m: f32) -> (usize, f32) {
            g::exp_shift_sum::<Avx512>(v, m)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn axpy(a: f32, x: &[f32], y: &mut [f32]) -> usize {
            g::axpy::<Avx512>(a, x, y)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn dot(x: &[f32], y: &[f32]) -> (usize, f32) {
            g::dot::<Avx512>(x, y)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn panel_gemv(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], y: &mut [f32]) {
            g::panel_gemv::<Avx512>(w, k, nc, c, x, y)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn panel_matmul(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], rows: usize, y: &mut [f32]) {
            g::panel_matmul::<Avx512>(w, k, nc, c, x, rows, y)
        }
        /// # Safety
        /// CPU must support `avx512f`.
        #[target_feature(enable = "avx512f")]
        pub unsafe fn swoosh(v: &mut [f32], a: f32, b: f32, one: f32, d: f32) -> usize {
            g::swoosh::<Avx512>(v, a, b, one, d)
        }
    }
}

// ------------------------------------------------------------------ wasm32 simd128 -----------------------
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::Lanes;
    use std::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct W(v128);

    impl Lanes for W {
        const N: usize = 4;
        type Mask = v128;

        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: Caller guarantees `p` is valid for reads of 4 `f32` elements (16 bytes).
            unsafe { W(v128_load(p as *const v128)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: Caller guarantees `p` is valid for writes of 4 `f32` elements (16 bytes).
            unsafe { v128_store(p as *mut v128, self.0) }
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            W(f32x4_splat(x))
        }
        #[inline(always)]
        fn add(self, b: Self) -> Self {
            W(f32x4_add(self.0, b.0))
        }
        #[inline(always)]
        fn sub(self, b: Self) -> Self {
            W(f32x4_sub(self.0, b.0))
        }
        #[inline(always)]
        fn mul(self, b: Self) -> Self {
            W(f32x4_mul(self.0, b.0))
        }
        #[inline(always)]
        fn div(self, b: Self) -> Self {
            W(f32x4_div(self.0, b.0))
        }
        #[inline(always)]
        fn min(self, b: Self) -> Self {
            W(f32x4_pmin(self.0, b.0))
        }
        #[inline(always)]
        fn max(self, b: Self) -> Self {
            W(f32x4_pmax(self.0, b.0))
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            W(f32x4_add(f32x4_mul(self.0, b.0), c.0))
        }
        #[inline(always)]
        fn round(self) -> Self {
            W(f32x4_nearest(self.0))
        }
        #[inline(always)]
        fn mul_pow2(self, n: Self) -> Self {
            let ni = i32x4_trunc_sat_f32x4(n.0);
            let n1 = i32x4_shr(ni, 1);
            let b = i32x4_splat(127);
            let p1 = i32x4_shl(i32x4_add(n1, b), 23);
            let p2 = i32x4_shl(i32x4_add(i32x4_sub(ni, n1), b), 23);
            W(f32x4_mul(f32x4_mul(self.0, p1), p2))
        }
        #[inline(always)]
        fn exp_field(self) -> Self {
            W(f32x4_convert_i32x4(v128_and(u32x4_shr(self.0, 23), i32x4_splat(0xff))))
        }
        #[inline(always)]
        fn mant_half(self) -> Self {
            W(v128_or(v128_and(self.0, i32x4_splat(0x007f_ffff)), i32x4_splat(0x3f00_0000)))
        }
        #[inline(always)]
        fn lt(self, b: Self) -> Self::Mask {
            f32x4_lt(self.0, b.0)
        }
        #[inline(always)]
        fn gt(self, b: Self) -> Self::Mask {
            f32x4_gt(self.0, b.0)
        }
        #[inline(always)]
        fn eq(self, b: Self) -> Self::Mask {
            f32x4_eq(self.0, b.0)
        }
        #[inline(always)]
        fn select(m: Self::Mask, a: Self, b: Self) -> Self {
            W(v128_bitselect(a.0, b.0, m))
        }
        #[inline(always)]
        fn abs(self) -> Self {
            W(f32x4_abs(self.0))
        }
        #[inline(always)]
        fn copysign(self, s: Self) -> Self {
            let sign = f32x4_splat(-0.0);
            W(v128_or(v128_andnot(self.0, sign), v128_and(s.0, sign)))
        }
        #[inline(always)]
        fn all_normal_pos(self) -> bool {
            let ge = f32x4_ge(self.0, f32x4_splat(f32::MIN_POSITIVE));
            let le = f32x4_le(self.0, f32x4_splat(f32::MAX));
            u32x4_all_true(v128_and(ge, le))
        }
        #[inline(always)]
        fn hsum(self) -> f32 {
            (f32x4_extract_lane::<0>(self.0) + f32x4_extract_lane::<1>(self.0))
                + (f32x4_extract_lane::<2>(self.0) + f32x4_extract_lane::<3>(self.0))
        }
        #[inline(always)]
        fn hmin(self) -> f32 {
            f32x4_extract_lane::<0>(self.0)
                .min(f32x4_extract_lane::<1>(self.0))
                .min(f32x4_extract_lane::<2>(self.0))
                .min(f32x4_extract_lane::<3>(self.0))
        }
        #[inline(always)]
        fn hmax(self) -> f32 {
            f32x4_extract_lane::<0>(self.0)
                .max(f32x4_extract_lane::<1>(self.0))
                .max(f32x4_extract_lane::<2>(self.0))
                .max(f32x4_extract_lane::<3>(self.0))
        }
    }
}

// ------------------------------------------------------------------ dispatch -----------------------------
// Each returns the index of the first element it did NOT process (0 = nothing done; `fast` finishes the rest).

/// Returns `true` when `BURN_FAST_SIMD` permits AVX2-tier x86_64 kernels (i.e. not forced to `sse2` or `off`).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn x86_allows_avx2() -> bool {
    x86::level() >= x86::Level::Avx2
}

/// Returns `true` when `BURN_FAST_SIMD` permits AVX-512-tier x86_64 kernels.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn x86_allows_avx512() -> bool {
    x86::level() >= x86::Level::Avx512
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn exp(v: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::exp::<x86::Sse>(v),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::exp(v) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if v.len() >= 16 { unsafe { x86::avx512::exp(v) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if v.len() - i >= 8 { unsafe { x86::avx::exp(&mut v[i..]) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::exp::<wasm::W>(v);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn log(v: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::log::<x86::Sse>(v),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::log(v) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if v.len() >= 16 { unsafe { x86::avx512::log(v) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if v.len() - i >= 8 { unsafe { x86::avx::log(&mut v[i..]) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::log::<wasm::W>(v);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn sigmoid(v: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::sigmoid::<x86::Sse>(v),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::sigmoid(v) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if v.len() >= 16 { unsafe { x86::avx512::sigmoid(v) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if v.len() - i >= 8 { unsafe { x86::avx::sigmoid(&mut v[i..]) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::sigmoid::<wasm::W>(v);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn tanh(v: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::tanh::<x86::Sse>(v),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::tanh(v) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if v.len() >= 16 { unsafe { x86::avx512::tanh(v) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if v.len() - i >= 8 { unsafe { x86::avx::tanh(&mut v[i..]) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::tanh::<wasm::W>(v);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn exp_shift_sum(v: &mut [f32], m: f32) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => (0, 0.0),
        x86::Level::Sse2 => g::exp_shift_sum::<x86::Sse>(v, m),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::exp_shift_sum(v, m) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let (i, mut s) = if v.len() >= 16 { unsafe { x86::avx512::exp_shift_sum(v, m) } } else { (0, 0.0) };
            if v.len() - i >= 8 {
                // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
                let (j, s2) = unsafe { x86::avx::exp_shift_sum(&mut v[i..], m) };
                s += s2;
                (i + j, s)
            } else {
                (i, s)
            }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::exp_shift_sum::<wasm::W>(v, m);
    (0, 0.0)
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn swoosh(v: &mut [f32], a: f32, b: f32, one: f32, d: f32) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::swoosh::<x86::Sse>(v, a, b, one, d),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::swoosh(v, a, b, one, d) },
        x86::Level::Avx512 => {
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if v.len() >= 16 { unsafe { x86::avx512::swoosh(v, a, b, one, d) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if v.len() - i >= 8 { unsafe { x86::avx::swoosh(&mut v[i..], a, b, one, d) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::swoosh::<wasm::W>(v, a, b, one, d);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => 0,
        x86::Level::Sse2 => g::axpy::<x86::Sse>(a, x, y),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::axpy(a, x, y) },
        x86::Level::Avx512 => {
            let n = x.len().min(y.len());
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let i = if n >= 16 { unsafe { x86::avx512::axpy(a, x, y) } } else { 0 };
            // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
            i + if n - i >= 8 { unsafe { x86::avx::axpy(a, &x[i..], &mut y[i..]) } } else { 0 }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::axpy::<wasm::W>(a, x, y);
    0
}

#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn dot(x: &[f32], y: &[f32]) -> (usize, f32) {
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => (0, 0.0),
        x86::Level::Sse2 => g::dot::<x86::Sse>(x, y),
        // SAFETY: `Level::Avx2` verifies `avx2` + `fma` at runtime.
        x86::Level::Avx2 => unsafe { x86::avx::dot(x, y) },
        x86::Level::Avx512 => {
            let n = x.len().min(y.len());
            // SAFETY: `Level::Avx512` verifies `avx512f`, `avx2`, and `fma` at runtime.
            let (i, mut s) = if n >= 16 { unsafe { x86::avx512::dot(x, y) } } else { (0, 0.0) };
            if n - i >= 8 {
                // SAFETY: Same runtime-verified `avx2` + `fma` capability for the >= 8-element tail.
                let (j, s2) = unsafe { x86::avx::dot(&x[i..], &y[i..]) };
                s += s2;
                (i + j, s)
            } else {
                (i, s)
            }
        }
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return g::dot::<wasm::W>(x, y);
    (0, 0.0)
}

/// Panel GEMV; returns `false` when no matching SIMD path exists (caller runs its portable loop).
#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn panel_gemv(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], y: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = x86::level();
        if lvl == x86::Level::Off {
            return false;
        }
        if lvl == x86::Level::Avx512 && c >= 16 && c.is_multiple_of(16) && c / 16 <= 4 {
            // SAFETY: `Level::Avx512` verifies `avx512f` at runtime.
            unsafe { x86::avx512::panel_gemv(w, k, nc, c, x, y) };
            return true;
        }
        if lvl >= x86::Level::Avx2 && c >= 8 && c.is_multiple_of(8) && c / 8 <= 4 {
            // SAFETY: `lvl >= Level::Avx2` verifies `avx2` + `fma` at runtime.
            unsafe { x86::avx::panel_gemv(w, k, nc, c, x, y) };
            return true;
        }
        if c >= 4 && c.is_multiple_of(4) && c / 4 <= 4 {
            g::panel_gemv::<x86::Sse>(w, k, nc, c, x, y);
            return true;
        }
        return false;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if c >= 4 && c.is_multiple_of(4) && c / 4 <= 4 {
        g::panel_gemv::<wasm::W>(w, k, nc, c, x, y);
        return true;
    }
    false
}

/// Panel matmul; returns `false` when no matching SIMD path exists.
#[allow(unreachable_code, unused_variables)]
#[inline]
pub fn panel_matmul(w: &[f32], k: usize, nc: usize, c: usize, x: &[f32], rows: usize, y: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let lvl = x86::level();
        if lvl == x86::Level::Off {
            return false;
        }
        if lvl == x86::Level::Avx512 && c >= 16 && c.is_multiple_of(16) && c / 16 <= 4 {
            // SAFETY: `Level::Avx512` verifies `avx512f` at runtime.
            unsafe { x86::avx512::panel_matmul(w, k, nc, c, x, rows, y) };
            return true;
        }
        if lvl >= x86::Level::Avx2 && c >= 8 && c.is_multiple_of(8) && c / 8 <= 4 {
            // SAFETY: `lvl >= Level::Avx2` verifies `avx2` + `fma` at runtime.
            unsafe { x86::avx::panel_matmul(w, k, nc, c, x, rows, y) };
            return true;
        }
        if c >= 4 && c.is_multiple_of(4) && c / 4 <= 4 {
            g::panel_matmul::<x86::Sse>(w, k, nc, c, x, rows, y);
            return true;
        }
        return false;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if c >= 4 && c.is_multiple_of(4) && c / 4 <= 4 {
        g::panel_matmul::<wasm::W>(w, k, nc, c, x, rows, y);
        return true;
    }
    false
}

/// Name of the CPU kernel set in use (for logs and benchmarks).
#[allow(unreachable_code)]
pub fn kind() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    return "neon";
    #[cfg(target_arch = "x86_64")]
    return match x86::level() {
        x86::Level::Off => "scalar(off)",
        x86::Level::Sse2 => "sse2",
        x86::Level::Avx2 => "avx2+fma",
        x86::Level::Avx512 => "avx512f",
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return "wasm-simd128";
    "scalar"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1-lane scalar `Lanes` implementation for cross-checking generic SIMD drivers on every target.
    #[derive(Clone, Copy)]
    struct Scalar(f32);

    impl Lanes for Scalar {
        const N: usize = 1;
        type Mask = bool;

        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: Caller guarantees `p` is valid for reading 1 `f32`.
            unsafe { Scalar(*p) }
        }
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: Caller guarantees `p` is valid for writing 1 `f32`.
            unsafe { *p = self.0 }
        }
        fn splat(x: f32) -> Self {
            Scalar(x)
        }
        fn add(self, b: Self) -> Self {
            Scalar(self.0 + b.0)
        }
        fn sub(self, b: Self) -> Self {
            Scalar(self.0 - b.0)
        }
        fn mul(self, b: Self) -> Self {
            Scalar(self.0 * b.0)
        }
        fn div(self, b: Self) -> Self {
            Scalar(self.0 / b.0)
        }
        fn min(self, b: Self) -> Self {
            Scalar(if self.0.is_nan() { self.0 } else { self.0.min(b.0) })
        }
        fn max(self, b: Self) -> Self {
            Scalar(if self.0.is_nan() { self.0 } else { self.0.max(b.0) })
        }
        fn fma(self, b: Self, c: Self) -> Self {
            Scalar(crate::fast::fmadd(self.0, b.0, c.0))
        }
        fn round(self) -> Self {
            Scalar(self.0.round_ties_even())
        }
        fn mul_pow2(self, n: Self) -> Self {
            let ni = n.0 as i32;
            let n1 = ni >> 1;
            let p1 = f32::from_bits(((n1 + 127) as u32) << 23);
            let p2 = f32::from_bits(((ni - n1 + 127) as u32) << 23);
            Scalar((self.0 * p1) * p2)
        }
        fn exp_field(self) -> Self {
            Scalar(((self.0.to_bits() >> 23) & 0xff) as f32)
        }
        fn mant_half(self) -> Self {
            Scalar(f32::from_bits((self.0.to_bits() & 0x007f_ffff) | 0x3f00_0000))
        }
        fn lt(self, b: Self) -> Self::Mask {
            self.0 < b.0
        }
        fn gt(self, b: Self) -> Self::Mask {
            self.0 > b.0
        }
        fn eq(self, b: Self) -> Self::Mask {
            self.0 == b.0
        }
        fn select(mask: Self::Mask, a: Self, b: Self) -> Self {
            if mask { a } else { b }
        }
        fn abs(self) -> Self {
            Scalar(self.0.abs())
        }
        fn copysign(self, s: Self) -> Self {
            Scalar(self.0.copysign(s.0))
        }
        fn all_normal_pos(self) -> bool {
            self.0 >= f32::MIN_POSITIVE && self.0 <= f32::MAX
        }
        fn hsum(self) -> f32 {
            self.0
        }
        fn hmin(self) -> f32 {
            self.0
        }
        fn hmax(self) -> f32 {
            self.0
        }
    }

    fn approx_eq(a: f32, b: f32, rel_tol: f32, abs_tol: f32) -> bool {
        if a.is_nan() && b.is_nan() {
            return true;
        }
        if a.is_infinite() || b.is_infinite() {
            return a.to_bits() == b.to_bits();
        }
        (a - b).abs() <= abs_tol + rel_tol * a.abs().max(b.abs())
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn kind_is_non_empty() {
        let k = kind();
        assert!(!k.is_empty(), "simd::kind() must never be empty");
    }

    #[test]
    fn slice_ops_parity_lengths_0_to_257_and_ieee_edges() {
        let edges = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::MIN_POSITIVE * 0.5, // subnormal
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE * 0.5,
            -1.0,
            -104.0,
            -105.0,
            88.7,
            88.73,
            100.0,
            f32::MAX,
            1.0,
        ];
        // Check IEEE edge cases explicitly through both generic `Lanes` and `fast` slice entrypoints.
        {
            let mut v_exp = edges.to_vec();
            crate::fast::exp_slice(&mut v_exp);
            let mut g_exp = edges.to_vec();
            g::exp::<Scalar>(&mut g_exp);
            for (i, (&x, (&a, &b))) in edges.iter().zip(v_exp.iter().zip(&g_exp)).enumerate() {
                if x.is_nan() {
                    assert!(a.is_nan() && b.is_nan(), "exp(NaN) must stay NaN at {i}: {a} vs {b}");
                } else {
                    assert!(approx_eq(a, b, 1e-5, 1e-7), "exp edge {i} ({x}): {a} vs {b}");
                }
            }

            let mut v_log = edges.to_vec();
            crate::fast::log_slice(&mut v_log);
            let mut g_log = edges.to_vec();
            g::log::<Scalar>(&mut g_log);
            for (i, (&x, (&a, &b))) in edges.iter().zip(v_log.iter().zip(&g_log)).enumerate() {
                if x.is_nan() || x < 0.0 {
                    assert!(a.is_nan() && b.is_nan(), "log({x}) must be NaN at {i}: {a} vs {b}");
                } else if x == 0.0 {
                    assert!(a == f32::NEG_INFINITY && b == f32::NEG_INFINITY, "log(0) at {i}: {a} vs {b}");
                } else {
                    assert!(approx_eq(a, b, 1e-5, 1e-6), "log edge {i} ({x}): {a} vs {b}");
                }
            }

            let mut v_sw = edges.to_vec();
            crate::fast::swoosh_slice(&mut v_sw, 4.0, 0.08, 1.0, 0.035, false);
            let mut g_sw = edges.to_vec();
            g::swoosh::<Scalar>(&mut g_sw, 4.0, 0.08, 1.0, 0.035);
            for (i, (&x, (&a, &b))) in edges.iter().zip(v_sw.iter().zip(&g_sw)).enumerate() {
                if x.is_nan() {
                    assert!(a.is_nan() && b.is_nan(), "swoosh(NaN) must stay NaN at {i}: {a} vs {b}");
                } else if x.is_finite() {
                    assert!(approx_eq(a, b, 1e-5, 1e-5), "swoosh edge {i} ({x}): {a} vs {b}");
                }
            }
        }

        // Sweep every length 0..=257 to cover every SIMD vector width and scalar tail.
        let mut seed = 0xabcd_ef01_2345_6789u64;
        for len in 0..=257 {
            let input: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 10.0).collect();
            let pos: Vec<f32> = (0..len).map(|_| lcg(&mut seed).abs() * 50.0 + 1e-4).collect();
            let other: Vec<f32> = (0..len).map(|_| lcg(&mut seed) * 3.0).collect();

            // exp
            let (mut a, mut b) = (input.clone(), input.clone());
            crate::fast::exp_slice(&mut a);
            g::exp::<Scalar>(&mut b);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                assert!(approx_eq(x, y, 2e-6, 1e-7), "exp len={len} i={i}: {x} vs {y}");
            }

            // log
            let (mut a, mut b) = (pos.clone(), pos.clone());
            crate::fast::log_slice(&mut a);
            g::log::<Scalar>(&mut b);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                assert!(approx_eq(x, y, 2e-6, 1e-6), "log len={len} i={i}: {x} vs {y}");
            }

            // sigmoid
            let (mut a, mut b) = (input.clone(), input.clone());
            crate::fast::sigmoid_slice(&mut a);
            g::sigmoid::<Scalar>(&mut b);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                assert!(approx_eq(x, y, 2e-6, 1e-6), "sigmoid len={len} i={i}: {x} vs {y}");
            }

            // tanh
            let (mut a, mut b) = (input.clone(), input.clone());
            crate::fast::tanh_slice(&mut a);
            g::tanh::<Scalar>(&mut b);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                assert!(approx_eq(x, y, 2e-6, 1e-6), "tanh len={len} i={i}: {x} vs {y}");
            }

            // exp_shift_sum
            let m = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let (mut a, mut b) = (input.clone(), input.clone());
            let sa = if len > 0 { crate::fast::exp_shift_sum(&mut a, m) } else { 0.0 };
            let (_, sb) = if len > 0 { g::exp_shift_sum::<Scalar>(&mut b, m) } else { (0, 0.0) };
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                assert!(approx_eq(x, y, 2e-6, 1e-6), "exp_shift len={len} i={i}: {x} vs {y}");
            }
            assert!(approx_eq(sa, sb, 1e-5, 1e-5), "exp_shift_sum len={len}: {sa} vs {sb}");

            // axpy
            let mut ya = other.clone();
            let done = axpy(1.75, &input, &mut ya);
            for i in done..len {
                ya[i] += 1.75 * input[i];
            }
            let mut yb = other.clone();
            g::axpy::<Scalar>(1.75, &input, &mut yb);
            for (i, (&x, &y)) in ya.iter().zip(&yb).enumerate() {
                assert!(approx_eq(x, y, 1e-6, 1e-6), "axpy len={len} i={i}: {x} vs {y}");
            }

            // dot
            let (done, mut da) = dot(&input, &other);
            for i in done..len {
                da += input[i] * other[i];
            }
            let (_, db) = g::dot::<Scalar>(&input, &other);
            assert!(approx_eq(da, db, 1e-4, 1e-4), "dot len={len}: {da} vs {db}");
        }
    }

    #[test]
    fn panel_gemv_and_matmul_parity_across_c_widths() {
        let mut seed = 0x0102_0304_0506_0708u64;
        for &c in &[4usize, 8, 12, 16, 32] {
            let (k, nc, rows) = (19usize, 3usize, 9usize);
            let w: Vec<f32> = (0..nc * k * c).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed)).collect();

            // Reference scalar panel_gemv / panel_matmul
            let mut y_gemv_ref = vec![0f32; nc * c];
            for p in 0..nc {
                for j in 0..c {
                    let mut s = 0f64;
                    for kk in 0..k {
                        s += x[kk] as f64 * w[p * k * c + kk * c + j] as f64;
                    }
                    y_gemv_ref[p * c + j] = s as f32;
                }
            }
            let mut y_mm_ref = vec![0f32; rows * nc * c];
            for r in 0..rows {
                for p in 0..nc {
                    for j in 0..c {
                        let mut s = 0f64;
                        for kk in 0..k {
                            s += x[r * k + kk] as f64 * w[p * k * c + kk * c + j] as f64;
                        }
                        y_mm_ref[r * nc * c + p * c + j] = s as f32;
                    }
                }
            }

            let mut y_gemv = vec![f32::NAN; nc * c];
            if panel_gemv(&w, k, nc, c, &x[..k], &mut y_gemv) {
                for (i, (&got, &want)) in y_gemv.iter().zip(&y_gemv_ref).enumerate() {
                    assert!(approx_eq(got, want, 1e-5, 1e-5), "panel_gemv c={c} i={i}: {got} vs {want}");
                }
            }
            let mut y_mm = vec![f32::NAN; rows * nc * c];
            if panel_matmul(&w, k, nc, c, &x, rows, &mut y_mm) {
                for (i, (&got, &want)) in y_mm.iter().zip(&y_mm_ref).enumerate() {
                    assert!(approx_eq(got, want, 1e-5, 1e-5), "panel_matmul c={c} i={i}: {got} vs {want}");
                }
            }

            // On x86_64, also exercise each supported ISA tier explicitly for this `c`.
            #[cfg(target_arch = "x86_64")]
            {
                if c / 4 <= 4 {
                    let mut y_sse = vec![f32::NAN; nc * c];
                    g::panel_gemv::<x86::Sse>(&w, k, nc, c, &x[..k], &mut y_sse);
                    for (i, (&got, &want)) in y_sse.iter().zip(&y_gemv_ref).enumerate() {
                        assert!(approx_eq(got, want, 1e-5, 1e-5), "sse panel_gemv c={c} i={i}");
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                    && c >= 8
                    && c.is_multiple_of(8)
                    && c / 8 <= 4
                {
                    let mut y_avx = vec![f32::NAN; rows * nc * c];
                    // SAFETY: `avx2` and `fma` detected above.
                    unsafe { x86::avx::panel_matmul(&w, k, nc, c, &x, rows, &mut y_avx) };
                    for (i, (&got, &want)) in y_avx.iter().zip(&y_mm_ref).enumerate() {
                        assert!(approx_eq(got, want, 1e-5, 1e-5), "avx panel_matmul c={c} i={i}");
                    }
                }
                if std::arch::is_x86_feature_detected!("avx512f") && c >= 16 && c.is_multiple_of(16) && c / 16 <= 4 {
                    let mut y_512 = vec![f32::NAN; rows * nc * c];
                    // SAFETY: `avx512f` detected above.
                    unsafe { x86::avx512::panel_matmul(&w, k, nc, c, &x, rows, &mut y_512) };
                    for (i, (&got, &want)) in y_512.iter().zip(&y_mm_ref).enumerate() {
                        assert!(approx_eq(got, want, 1e-5, 1e-5), "avx512 panel_matmul c={c} i={i}");
                    }
                }
            }
        }
    }
}
