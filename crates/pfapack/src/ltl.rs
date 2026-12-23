//! LTL decomposition of skew-symmetric matrices (upper-triangular form).
//!
//! Port targets: `extern/Julia-mVMC/PfaPack.jl/src/ltl_decomposition.jl`
//! (`julia_dsktf2!` for Real / `julia_zsktf2!` for Complex), which in
//! turn are line-by-line ports of Wimmer PfaPack 2014-09's Fortran
//! `dsktf2.f` / `zsktf2.f` (`UPLO='U'`, `MODE='N'`).
//!
//! License: BSD-3-Clause.
//!
//! On exit the upper-triangular portion of `a` holds the LTL form. The
//! pivot vector `pivots` (length `n`, **1-based** to mirror the Fortran
//! `IPIV` convention) tells the post-decomposition routines
//! (`utu2pfa` / `utu2inv`) which row/column swaps were applied.
//!
//! Returns `Ok(())` on success or `Err(zero_pivot_row)` mirroring the
//! Fortran `INFO > 0` semantics.

#[cfg(test)]
#[path = "rank2_real_regression.rs"]
mod rank2_real_regression;

mod coupled;
pub use coupled::CoupledMinors;
pub(crate) mod ratios;
pub use ratios::{IsolatedRank2, PairedEntry};

use num_complex::Complex64;

use crate::backend::{self, BlasScalar};
use crate::mat::SqMat;
use crate::PivotIndex1Based;

// All modes except Turbo use the upstream DSKR2/ZSKR2 order. Scaled and
// Fsz both use ordinary column scaling, with different complex reciprocals.
/// Arithmetic for the complex upper factorization.
#[derive(Clone, Copy)]
pub enum FactorizationMode {
    /// PfaPack pivot quotient and ZSKR2 column order.
    C,
    /// Preserve the rounded ZSKR2 pivot used in a BackFlow acceptance test.
    Trial,
    /// Scaled reciprocal and ZSKR2 updates.
    Scaled,
    /// FSZ platform quotient and ordinary ZSCAL.
    Fsz(fn(Complex64, Complex64) -> Complex64),
    /// StructArray production arithmetic.
    Turbo,
}

/// Factor without a second equilibration when the caller already
/// prepared a [full inverse retry](crate::range::RankUpdate).
/// Use [dsktf2] for a standalone split solve.
pub fn dsktf2_unscaled(
    a: &mut SqMat<'_, f64>,
    pivots: &mut [PivotIndex1Based],
) -> Result<(), usize> {
    sktf2_unscaled::<_, false>(a, pivots, FactorizationMode::C)
}

/// Complex counterpart of [dsktf2_unscaled].
pub fn zsktf2_unscaled(
    a: &mut SqMat<'_, Complex64>,
    pivots: &mut [PivotIndex1Based],
    mode: FactorizationMode,
) -> Result<(), usize> {
    sktf2_unscaled::<_, false>(a, pivots, mode)
}

/// LTL decomposition for real skew-symmetric matrices (`dsktf2`).
///
/// Follows the authoritative C `DSKR2` operation order: the upper rank-2
/// update evaluates `(A + X*t1) - Y*t2` as in
/// `extern/mVMC-1.4.0/src/pfapack/fortran/dskr2.f` (Julia's
/// `A += (X*t1 - Y*t2)` grouping is intentionally not used).
pub fn dsktf2(a: &mut SqMat<'_, f64>, pivots: &mut [PivotIndex1Based]) -> Result<(), usize> {
    sktf2_generic::<_, false>(a, pivots, FactorizationMode::C)
}

/// Complex LTL decomposition with a scaled reciprocal and C ZSKR2 updates.
pub fn zsktf2(a: &mut SqMat<'_, Complex64>, pivots: &mut [PivotIndex1Based]) -> Result<(), usize> {
    sktf2_generic::<_, false>(a, pivots, FactorizationMode::Scaled)
}

/// FSZ ZSKTF2 with the same platform quotient as [`crate::utu2inv_complex_fsz`].
/// Use ordinary ZSCAL products and retain scaled division when the squared
/// pivot norm leaves the normal range.
pub fn zsktf2_fsz(
    a: &mut SqMat<'_, Complex64>,
    pivots: &mut [PivotIndex1Based],
    divide: fn(Complex64, Complex64) -> Complex64,
) -> Result<(), usize> {
    sktf2_generic::<_, false>(a, pivots, FactorizationMode::Fsz(divide))
}

/// Complex LTL decomposition matching Julia's StructArray/@turbo production path.
pub fn zsktf2_turbo(
    a: &mut SqMat<'_, Complex64>,
    pivots: &mut [PivotIndex1Based],
) -> Result<(), usize> {
    sktf2_generic::<_, false>(a, pivots, FactorizationMode::Turbo)
}

/// Complex LTL decomposition with PfaPack's upper pivot quotient and
/// ZSKR2 column update order.
pub fn zsktf2_c_compat(
    a: &mut SqMat<'_, Complex64>,
    pivots: &mut [PivotIndex1Based],
) -> Result<(), usize> {
    sktf2_generic::<_, false>(a, pivots, FactorizationMode::C)
}

/// Upper ZSKTF2 in Pfaffian mode (MODE=P), eliminating even columns only
/// in Fortran numbering. Its factors can supply a Pfaffian, but not utu2inv.
pub fn zsktf2_partial(
    a: &mut SqMat<'_, Complex64>,
    pivots: &mut [PivotIndex1Based],
) -> Result<(), usize> {
    assert!(
        a.n().is_multiple_of(2),
        "partial factorization requires even order"
    );
    sktf2_generic::<_, true>(a, pivots, FactorizationMode::C)
}

/// Real Pfaffian from the upper triangle using the unblocked DSKPFA('U', 'P') order.
/// The partial factors overwrite the upper triangle. Supply one pivot per row.
/// An odd order or zero paired pivot gives zero. The empty Pfaffian is one.
pub fn dskpfa_upper(a: &mut SqMat<'_, f64>, pivots: &mut [PivotIndex1Based]) -> f64 {
    skpfa_upper(a, pivots, FactorizationMode::C)
}

/// Complex counterpart of [`dskpfa_upper`] using ZSKPFA('U', 'P') order.
pub fn zskpfa_upper(a: &mut SqMat<'_, Complex64>, pivots: &mut [PivotIndex1Based]) -> Complex64 {
    skpfa_upper(a, pivots, FactorizationMode::C)
}

/// BackFlow proposal in the upper ZSKPFA order. A finite weak pivot enters
/// the acceptance ratio before the separate LU preparation (#809).
pub fn zskpfa_trial(a: &mut SqMat<'_, Complex64>, pivots: &mut [PivotIndex1Based]) -> Complex64 {
    skpfa_upper(a, pivots, FactorizationMode::Trial)
}

fn skpfa_upper<T: UpperRank2Kernel>(
    a: &mut SqMat<'_, T>,
    pivots: &mut [PivotIndex1Based],
    mode: FactorizationMode,
) -> T {
    if !a.n().is_multiple_of(2) || sktf2_generic::<_, true>(a, pivots, mode).is_err() {
        return T::pfaf_zero();
    }
    // dskpfa.f:170 and zskpfa.f:179 apply the permutation sign immediately
    // after each paired factor. Only the first row of a pair can be swapped.
    let mut pf = T::pfaf_one();
    let mut scale = crate::range::PivotScale::default();
    for i in (0..a.n()).step_by(2) {
        pf = scale.multiply(pf, a.get(i, i + 1), i + 2 == a.n());
        if pivots[i].0 as usize != i + 1 {
            pf = -pf;
        }
    }
    pf
}

fn sktf2_generic<T: UpperRank2Kernel, const PARTIAL: bool>(
    a: &mut SqMat<'_, T>,
    pivots: &mut [PivotIndex1Based],
    mode: FactorizationMode,
) -> Result<(), usize> {
    let n = a.n();
    assert_eq!(pivots.len(), n, "pivots length must equal matrix side");

    if !PARTIAL {
        if let Some((scale, scaled)) =
            crate::range::SkewScale::balance_upper::<_, false>(n, |i, j| a.get(i, j))
        {
            return sktf2_balanced(a, pivots, mode, scale, scaled);
        }
    }
    sktf2_unscaled::<T, PARTIAL>(a, pivots, mode)
}

// Keep the first diagnostic, including a zero separator between
// invertible blocks. Only replace the upper factors when their
// unscaled counterparts are representable and still solve that input.
#[cold]
fn sktf2_balanced<T: UpperRank2Kernel>(
    a: &mut SqMat<'_, T>,
    pivots: &mut [PivotIndex1Based],
    mode: FactorizationMode,
    scale: crate::range::SkewScale,
    mut scaled: Vec<T>,
) -> Result<(), usize> {
    let n = a.n();
    let status = sktf2_unscaled::<T, false>(a, pivots, mode);
    if (0..n).step_by(2).any(|i| {
        let x = a.get(i, i + 1);
        !x.finite() || x.scale_components() == [0., 0.]
    }) {
        return status;
    }
    let mut swaps = vec![PivotIndex1Based(0); n];
    let retry = sktf2_unscaled::<T, false>(&mut SqMat::new(&mut scaled, n), &mut swaps, mode);
    // A tiny unpaired entry may be exactly the separator that
    // underflowed. Keep its INFO for callers with the strict contract.
    // Callers inspecting the paired pivots can still use the factors.
    if (retry.is_ok() || retry == status)
        && (0..n)
            .step_by(2)
            .all(|i| scaled[i + n * (i + 1)].scale_components() != [0., 0.])
        && scale.restore_factors(&mut scaled, &swaps)
    {
        let lda = a.lda();
        for j in 1..n {
            a.as_mut_slice()[j * lda..][..j].copy_from_slice(&scaled[j * n..][..j]);
        }
        pivots.copy_from_slice(&swaps);
    }
    status
}

fn sktf2_unscaled<T: UpperRank2Kernel, const PARTIAL: bool>(
    a: &mut SqMat<'_, T>,
    pivots: &mut [PivotIndex1Based],
    mode: FactorizationMode,
) -> Result<(), usize> {
    let n = a.n();
    assert_eq!(pivots.len(), n, "pivots length must equal matrix side");
    let mut info: Option<usize> = None;

    // Julia: for i in 1:n; iPiv[i] = i
    for (i, pivot) in pivots.iter_mut().enumerate().take(n) {
        *pivot = PivotIndex1Based((i as u32) + 1);
    }

    if n < 2 {
        return Ok(());
    }

    // Iterate K from N down to 2 (Fortran: DO K=N, 2, -1). The Julia
    // version uses 1-based `k`; in 0-based Rust the loop runs over
    // `k0 = n-1 ..= 1` so `kk0 = k0 - 1` is the row/col to swap with kp.
    let mut k0 = n; // sentinel; we decrement at the top of the loop
    let mut pending: Option<PairedEntry> = None;
    let mut coupled = if !PARTIAL && n == 6 {
        CoupledMinors::from_upper(|i, j| a.get(i, j))
    } else {
        None
    };
    while k0 > 1 {
        k0 -= 1;
        if PARTIAL && k0.is_multiple_of(2) {
            continue;
        }
        let kk0 = k0 - 1; // Julia's kk = k - 1, 0-based

        // Pivot search: argmax_{j in 0..kk0+1} |A[j, k0]| via the
        // appropriate 1-norm. Julia uses IDAMAX / IZAMAX which return
        // the FIRST index achieving the max; we mirror that with a
        // strict `>` comparison.
        let lda = a.lda();
        let mut kp = 0usize;
        let mut colmax = 0.0;
        for (j, &x) in a.as_slice()[k0 * lda..k0 * lda + kk0 + 1]
            .iter()
            .enumerate()
        {
            let v = x.pivot_score();
            if j == 0 || v > colmax {
                colmax = v;
                kp = j;
            }
        }

        if colmax == 0.0 {
            pending = None;
            // Column is zero -- record INFO if first time, set pivot to
            // kk0 (no swap), continue the outer loop.
            if info.is_none() {
                // Fortran INFO is 1-based row index; Julia stores k-1
                // which is the 1-based kk. Translate to 1-based here.
                info = Some(kk0 + 1);
            }
            pivots[kk0] = PivotIndex1Based((kk0 as u32) + 1);
            continue;
        }

        // Swap rows/columns kk0 and kp if needed.
        if kp != kk0 {
            // Julia: for j in 1:(kp-1); A[j, kk], A[j, kp] = A[j, kp], A[j, kk]
            let data = a.as_mut_slice();
            let (ckk, ckp) = (kk0 * lda, kp * lda);
            for j in 0..kp {
                data.swap(ckk + j, ckp + j);
            }
            // Julia: for j in (kp+1):(kk-1); A[j, kk], A[kp, j] = A[kp, j], A[j, kk]
            for j in (kp + 1)..kk0 {
                data.swap(ckk + j, j * lda + kp);
            }
            // Julia: for j in k:n; A[kk, j], A[kp, j] = A[kp, j], A[kk, j]
            for j in k0..n {
                data.swap(j * lda + kk0, j * lda + kp);
            }
            // Julia: for j in kp:(kk-1); A[j, kk] = -A[j, kk]
            for v in &mut data[ckk + kp..ckk + kk0] {
                *v = -*v;
            }
            // Julia: for j in (kp+1):(kk-1); A[kp, j] = -A[kp, j]
            for j in (kp + 1)..kk0 {
                let v = &mut data[j * lda + kp];
                *v = -*v;
            }
        }

        pivots[kk0] = PivotIndex1Based((kp as u32) + 1);

        // Skew-symmetric rank-2 update of A[0..kk0, 0..kk0].
        // Julia: if k >= 3 ... (kk = k-1 >= 2, i.e. kk0 >= 1 in 0-based).
        if kk0 >= 1 {
            let pivot = a.get(kk0, k0);
            let alpha = T::ltl_alpha(pivot, mode);
            let col_k0 = k0 * lda;
            let data = a.as_mut_slice();
            // Only a reciprocal overflow affects all columns. A finite
            // reciprocal can still overflow on an individual Y entry.
            let keep = if colmax < f64::MIN_POSITIVE && !alpha.finite() {
                update_bounded_pivot(data, lda, kk0, k0, pivot, mode);
                None
            } else {
                let keep = T::update_rank2(data, lda, kk0, k0, alpha, mode, None);
                T::scale_column(&mut data[col_k0..col_k0 + kk0], alpha, mode);
                keep
            };
            if let Some(entry) = pending {
                entry.restore(kp, data, lda);
            }
            pending = keep;
            if let Some(proof) = &mut coupled {
                proof.restore(kk0, kp, pivot, data, lda);
            }
        }
    }

    match info {
        None => Ok(()),
        Some(i) => Err(i),
    }
}

// A finite pivot can have an overflowing reciprocal (#1438).
// Pivoting bounds X/p, so store those factors first and use
// (X/p) Yᵀ − Y (X/p)ᵀ without ever scaling Y by 1/p.
#[cold]
fn update_bounded_pivot<T: UpperRank2Kernel>(
    data: &mut [T],
    lda: usize,
    kk0: usize,
    k0: usize,
    pivot: T,
    mode: FactorizationMode,
) {
    let start = k0 * lda;
    let x = &mut data[start..start + kk0];
    // Isolated cancellations prove C*p + X*Y from the input. Substituting
    // X/p divides twice, and using a unit denominator loses the rounding
    // error in X/p. Only this exceptional complex path needs a copy.
    let original = (T::CHECK_ISOLATED && kk0 > 1 && !matches!(mode, FactorizationMode::Turbo))
        .then(|| x.to_vec());
    for x in x {
        *x = x.julia_div(pivot);
    }
    let _ = T::update_rank2(data, lda, kk0, k0, T::pfaf_one(), mode, original.as_deref());
}

trait UpperRank2Kernel: BlasScalar {
    const CHECK_ISOLATED: bool;
    fn pivot_score(self) -> f64;
    fn ltl_alpha(pivot: Self, mode: FactorizationMode) -> Self;
    fn update_rank2(
        data: &mut [Self],
        lda: usize,
        kk0: usize,
        k0: usize,
        alpha: Self,
        mode: FactorizationMode,
        original_x: Option<&[Self]>,
    ) -> Option<PairedEntry>;
    fn scale_column(data: &mut [Self], alpha: Self, mode: FactorizationMode);
}

impl UpperRank2Kernel for f64 {
    const CHECK_ISOLATED: bool = false;
    fn pivot_score(self) -> f64 {
        self.abs()
    }
    fn ltl_alpha(pivot: Self, _mode: FactorizationMode) -> Self {
        1.0 / pivot
    }
    fn scale_column(data: &mut [Self], alpha: Self, _mode: FactorizationMode) {
        // `dscal` multiplies every entry by `alpha` (BLAS only special-cases a zero
        // alpha); a finite nonzero alpha gives the same products from a plain loop
        // without the BLAS call overhead on these short columns.
        if alpha != 0.0 && alpha.is_finite() {
            for x in data {
                *x *= alpha;
            }
        } else {
            backend::scal_strided::<Self>(data, data.len(), alpha);
        }
    }
    fn update_rank2(
        data: &mut [Self],
        lda: usize,
        kk0: usize,
        k0: usize,
        alpha: Self,
        _mode: FactorizationMode,
        _original_x: Option<&[Self]>,
    ) -> Option<PairedEntry> {
        update_upper_rank2_f64_c_order(data, lda, kk0, k0, alpha);
        None
    }
}

// GNU Fortran lowers ONE/p in ZSKTF2 to Smith's quotient. The two
// components must be divided separately. Multiplying by a rounded
// reciprocal of the denominator can lose the cancellation in #1475.
// Keep the numerator's zero terms for a signed-zero component of p.
#[inline]
fn upper_reciprocal(p: Complex64) -> Complex64 {
    if p.re.abs() < p.im.abs() {
        let ratio = p.re / p.im;
        Complex64::new(ratio + 0., -1.) / (p.im + p.re * ratio)
    } else {
        let ratio = p.im / p.re;
        Complex64::new(1., 0. - ratio) / (p.re + p.im * ratio)
    }
}

impl UpperRank2Kernel for Complex64 {
    const CHECK_ISOLATED: bool = true;
    fn pivot_score(self) -> f64 {
        // BLAS IZAMAX uses the one-norm, keeping the first tie.
        self.re.abs() + self.im.abs()
    }
    fn ltl_alpha(pivot: Self, mode: FactorizationMode) -> Self {
        if !matches!(mode, FactorizationMode::Scaled) {
            let denom = pivot.norm_sqr();
            if denom.is_normal() {
                if matches!(mode, FactorizationMode::C | FactorizationMode::Trial) {
                    return upper_reciprocal(pivot);
                }
                if let FactorizationMode::Fsz(divide) = mode {
                    return divide(Self::ONE, pivot);
                }
                return Self::new(pivot.re / denom, -pivot.im / denom);
            }
        }
        // The pivot can be usable even if squaring it leaves the normal range.
        Self::new(1.0, 0.0).julia_div(pivot)
    }
    fn update_rank2(
        data: &mut [Self],
        lda: usize,
        kk0: usize,
        k0: usize,
        alpha: Self,
        mode: FactorizationMode,
        original_x: Option<&[Self]>,
    ) -> Option<PairedEntry> {
        if !matches!(mode, FactorizationMode::Turbo) {
            check_update_upper_rank2_args(data, lda, kk0, k0);
            let (cols, y, x) = split_update_upper_rank2_cols(data, lda, kk0, k0);
            let pivot = x[kk0];
            let (x, y) = (&x[..kk0], &y[..kk0]);
            if let Some(ratios) = IsolatedRank2::new(original_x.unwrap_or(x), y, pivot) {
                let keep = ratios.paired_entry(|i, j| cols[i + j * lda]);
                update_columns(
                    cols,
                    lda,
                    x,
                    y,
                    alpha,
                    ratios.tiny_pivot(),
                    |i, j, c, a, b| {
                        let terms = ratios.terms(i, j, c, a, b);
                        if matches!(mode, FactorizationMode::Trial) {
                            // Keep the independent skew trial's rounding whenever
                            // both updates give finite nonzero entries. Still use
                            // a proven correction to a false zero or singularity.
                            let raw = (c + a) - b;
                            let corrected = (terms.0 + terms.1) - terms.2;
                            if raw.is_finite()
                                && corrected.is_finite()
                                && raw != Self::ZERO
                                && corrected != Self::ZERO
                            {
                                return (c, a, b);
                            }
                        }
                        terms
                    },
                );
                return keep;
            } else {
                update_columns(cols, lda, x, y, alpha, false, |_, _, c, a, b| (c, a, b));
            }
            return None;
        }
        for j in 0..kk0 {
            let yj = data[j + kk0 * lda];
            let t1 = alpha * yj;
            let bounded = !t1.is_finite();
            let t1 = if bounded { yj } else { t1 };
            let t2 = alpha * data[j + k0 * lda];
            for i in 0..j {
                let x = data[i + k0 * lda];
                let x = if bounded { alpha * x } else { x };
                let y = data[i + kk0 * lda];
                let old = data[i + j * lda];
                // LoopVectorization fuses from the right-hand products through
                // the old entry; product-wise complex FMAs use a different tree.
                let re = y.im.mul_add(t2.im, old.re);
                let re = y.re.mul_add(t2.re, -re);
                let re = x.im.mul_add(t1.im, re);
                let re = x.re.mul_add(t1.re, -re);
                let im = y.im.mul_add(t2.re, -old.im);
                let im = y.re.mul_add(t2.im, im);
                let im = (-x.im).mul_add(t1.re, im);
                let im = x.re.mul_add(t1.im, -im);
                data[i + j * lda] = Self::new(re, im);
            }
            data[j + j * lda] = Self::new(0.0, 0.0);
        }
        None
    }
    fn scale_column(data: &mut [Self], alpha: Self, mode: FactorizationMode) {
        if matches!(mode, FactorizationMode::Scaled | FactorizationMode::Fsz(_)) {
            backend::scal_strided::<Self>(data, data.len(), alpha);
            return;
        }
        for value in data {
            let v = *value;
            *value = Self::new(
                alpha.re.mul_add(v.re, -alpha.im * v.im),
                alpha.re.mul_add(v.im, alpha.im * v.re),
            );
        }
    }
}

fn split_update_upper_rank2_cols<T>(
    data: &mut [T],
    lda: usize,
    kk0: usize,
    k0: usize,
) -> (&mut [T], &mut [T], &mut [T]) {
    let col_kk0 = kk0 * lda;
    let col_k0 = k0 * lda;

    let (write_cols, tail) = data.split_at_mut(col_kk0);
    let (col_kk0_data, tail) = tail.split_at_mut(lda);
    let skip_to_k0 = col_k0 - col_kk0 - lda;
    let (_, tail) = tail.split_at_mut(skip_to_k0);
    let (col_k0_data, _) = tail.split_at_mut(lda);
    (write_cols, col_kk0_data, col_k0_data)
}

#[inline]
fn check_update_upper_rank2_args<T>(data: &[T], lda: usize, kk0: usize, k0: usize) {
    let col_k0 = k0 * lda;

    debug_assert!(kk0 < k0);
    debug_assert!(k0 < lda);
    debug_assert!(col_k0 + lda <= data.len());
}

#[inline]
#[cfg(test)]
fn update_upper_rank2_f64(data: &mut [f64], lda: usize, kk0: usize, k0: usize, alpha: f64) {
    check_update_upper_rank2_args(data, lda, kk0, k0);
    let (write_cols, col_kk0_data, col_k0_data) = split_update_upper_rank2_cols(data, lda, kk0, k0);

    for (j, col_j) in write_cols.chunks_exact_mut(lda).take(kk0).enumerate() {
        let temp1 = alpha * col_kk0_data[j];
        let temp2 = alpha * col_k0_data[j];

        for i in 0..j {
            col_j[i] += col_k0_data[i] * temp1 - col_kk0_data[i] * temp2;
        }
        col_j[j] = 0.0;
    }
}

/// AVX2 form of [`update_upper_rank2_c_order_scalar`]: the same independent
/// per-element sequence `(a + x*t1) - y*t2` (separate multiplies and adds, no
/// fused multiply-add), four lanes at a time; the column tail uses masked
/// loads/stores so no element is touched twice.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn update_upper_rank2_f64_c_order_avx2(
    write_cols: &mut [f64],
    col_kk0_data: &[f64],
    col_k0_data: &[f64],
    lda: usize,
    kk0: usize,
    alpha: f64,
) {
    use core::arch::x86_64::*;
    const MASKS: [[i64; 4]; 4] = [[0; 4], [-1, 0, 0, 0], [-1, -1, 0, 0], [-1, -1, -1, 0]];
    assert!(write_cols.len() >= kk0 * lda && col_kk0_data.len() >= kk0 && col_k0_data.len() >= kk0);
    let x = col_k0_data.as_ptr();
    let y = col_kk0_data.as_ptr();
    // Rows `i..len` of one column: whole vectors, then a masked tail so no element
    // is touched twice.
    let finish = |col: *mut f64, mut i: usize, len: usize, t1: __m256d, t2: __m256d| {
        while i + 4 <= len {
            let c = _mm256_loadu_pd(col.add(i));
            let xv = _mm256_loadu_pd(x.add(i));
            let yv = _mm256_loadu_pd(y.add(i));
            let r = _mm256_sub_pd(
                _mm256_add_pd(c, _mm256_mul_pd(xv, t1)),
                _mm256_mul_pd(yv, t2),
            );
            _mm256_storeu_pd(col.add(i), r);
            i += 4;
        }
        let rem = len - i;
        if rem > 0 {
            let mask = _mm256_loadu_si256(MASKS[rem].as_ptr() as *const __m256i);
            let c = _mm256_maskload_pd(col.add(i), mask);
            let xv = _mm256_maskload_pd(x.add(i), mask);
            let yv = _mm256_maskload_pd(y.add(i), mask);
            let r = _mm256_sub_pd(
                _mm256_add_pd(c, _mm256_mul_pd(xv, t1)),
                _mm256_mul_pd(yv, t2),
            );
            _mm256_maskstore_pd(col.add(i), mask, r);
        }
    };
    let base = write_cols.as_mut_ptr();
    // Columns j and j+1 share vector loads when both are active. DSKR2
    // skips an inactive column even when a previous update left an infinite
    // x[i] or y[i] above it. Evaluating that product with zero would give NaN.
    let active = |j| col_k0_data[j] != 0.0 || col_kk0_data[j] != 0.0;
    let mut j = 0;
    while j < kk0 {
        let col_a = base.add(j * lda);
        *col_a.add(j) = 0.0;
        if !active(j) {
            j += 1;
            continue;
        }
        let (a1, a2) = (alpha * *y.add(j), alpha * *x.add(j));
        let (ta1, ta2) = (_mm256_set1_pd(a1), _mm256_set1_pd(a2));
        if j + 1 == kk0 || !active(j + 1) {
            finish(col_a, 0, j, ta1, ta2);
            j += 1;
            continue;
        }
        let col_b = base.add((j + 1) * lda);
        let (b1, b2) = (alpha * *y.add(j + 1), alpha * *x.add(j + 1));
        let (tb1, tb2) = (_mm256_set1_pd(b1), _mm256_set1_pd(b2));
        let mut i = 0;
        while i + 4 <= j {
            let xv = _mm256_loadu_pd(x.add(i));
            let yv = _mm256_loadu_pd(y.add(i));
            let ca = _mm256_loadu_pd(col_a.add(i));
            let cb = _mm256_loadu_pd(col_b.add(i));
            let ra = _mm256_sub_pd(
                _mm256_add_pd(ca, _mm256_mul_pd(xv, ta1)),
                _mm256_mul_pd(yv, ta2),
            );
            let rb = _mm256_sub_pd(
                _mm256_add_pd(cb, _mm256_mul_pd(xv, tb1)),
                _mm256_mul_pd(yv, tb2),
            );
            _mm256_storeu_pd(col_a.add(i), ra);
            _mm256_storeu_pd(col_b.add(i), rb);
            i += 4;
        }
        finish(col_a, i, j, ta1, ta2);
        finish(col_b, i, j + 1, tb1, tb2);
        *col_b.add(j + 1) = 0.0;
        j += 2;
    }
}

/// C `DSKR2` column update: first addition, then subtraction.
#[inline]
#[cfg_attr(target_arch = "x86_64", allow(unsafe_code))]
fn update_upper_rank2_f64_c_order(data: &mut [f64], lda: usize, kk0: usize, k0: usize, alpha: f64) {
    #[cfg(target_arch = "x86_64")]
    {
        // A full AVX2 vector needs four entries above the diagonal.
        // Nonfinite coefficients need the scalar zero-column check (#1435).
        if kk0 > 4 && alpha.is_finite() && std::arch::is_x86_feature_detected!("avx2") {
            check_update_upper_rank2_args(data, lda, kk0, k0);
            let (w, y, x) = split_update_upper_rank2_cols(data, lda, kk0, k0);
            // An overflowing Y coefficient needs the scalar column repair.
            // Y[0] never contributes to the strict upper triangle.
            if alpha.abs() <= 1. || y[1..kk0].iter().all(|&v| (alpha * v).is_finite()) {
                // SAFETY: AVX2 was detected at runtime; the slices cover `kk0` columns of
                // `lda` entries and the two source columns (checked by the callee).
                unsafe { update_upper_rank2_f64_c_order_avx2(w, y, x, lda, kk0, alpha) };
                return;
            }
        }
    }
    update_upper_rank2_c_order_scalar(data, lda, kk0, k0, alpha);
}

#[inline]
fn update_upper_rank2_c_order_scalar<T: UpperRank2Kernel + PartialEq>(
    data: &mut [T],
    lda: usize,
    kk0: usize,
    k0: usize,
    alpha: T,
) {
    check_update_upper_rank2_args(data, lda, kk0, k0);
    let (cols, y, x) = split_update_upper_rank2_cols(data, lda, kk0, k0);
    update_columns(
        cols,
        lda,
        &x[..kk0],
        &y[..kk0],
        alpha,
        false,
        |_, _, c, a, b| (c, a, b),
    );
}

#[inline]
fn update_columns<T: UpperRank2Kernel + PartialEq>(
    write_cols: &mut [T],
    lda: usize,
    x: &[T],
    y: &[T],
    alpha: T,
    tiny_pivot: bool,
    terms: impl Fn(usize, usize, T, T, T) -> (T, T, T),
) {
    // The first column has no strict upper entries.
    if let Some(diagonal) = write_cols.first_mut() {
        *diagonal = T::pfaf_zero();
    }
    for j in 1..x.len() {
        let col_j = &mut write_cols[j * lda..][..=j];
        col_j[j] = T::pfaf_zero();
        // DSKR2/ZSKR2 skip a zero column before forming either product.
        // In particular, zero times an overflowing reciprocal is NaN (#1435).
        if y[j] == T::pfaf_zero() && x[j] == T::pfaf_zero() {
            continue;
        }
        let temp1 = alpha * y[j];
        let temp2 = alpha * x[j];

        // Move the scale to X only for this column. Reassociating
        // finite products in a neighboring column can erase its pivot.
        if !temp1.finite() {
            for i in 0..j {
                let first = (alpha * x[i]) * y[j];
                let second = y[i] * temp2;
                let (c, add, sub) = if tiny_pivot {
                    terms(i, j, col_j[i], first, second)
                } else {
                    (col_j[i], first, second)
                };
                col_j[i] = (c + add) - sub;
            }
            continue;
        }
        for i in 0..j {
            // dskr2.f and zskr2.f round the sum before subtracting the
            // second product. Regrouping can erase a nonzero pivot (#1422).
            let (c, add, sub) = terms(i, j, col_j[i], x[i] * temp1, y[i] * temp2);
            col_j[i] = (c + add) - sub;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pfaffian::pfaffian_ltl_real;
    use crate::utu2::utu2pfa_real;
    use approx::assert_relative_eq;

    #[test]
    fn upper_pfaffian_handles_empty_odd_singular_and_permuted_inputs() {
        for (n, expected) in [(0, 1_f64), (1, 0.), (2, 0.), (3, 0.), (4, -6.)] {
            let mut real = vec![0.; n * n];
            if n == 4 {
                // Pf = -A02 A13. The first pivot interchanges rows 1 and 2.
                real[2 * n] = 2.;
                real[1 + 3 * n] = 3.;
            }
            // The caller only needs to supply the upper triangle.
            for j in 0..n {
                for i in j + 1..n {
                    real[i + n * j] = f64::NAN;
                }
            }
            let mut complex: Vec<_> = real.iter().copied().map(Complex64::from).collect();
            let mut pivots = vec![PivotIndex1Based(0); n];
            let pf = dskpfa_upper(&mut SqMat::new(&mut real, n), &mut pivots);
            let z = zskpfa_upper(&mut SqMat::new(&mut complex, n), &mut pivots);
            // The only nonzero products are small integers.
            let tol = 4. * f64::EPSILON * expected.abs();
            assert!((pf - expected).abs() <= tol);
            assert!((z - expected).norm() <= tol);
        }
    }

    #[test]
    fn finite_trial_does_not_materialize_an_overflowing_rank_two_coefficient() {
        // C mVMC 1.5.0 / Julia-mVMC #159. The two cases straddle
        // overflow of A12/A23 = 4/t. Both have A03/A23 = 1/4.
        for t in [f64::MIN_POSITIVE * 2., f64::MIN_POSITIVE] {
            let mut real = [0.; 16];
            real[4] = -2.;
            real[9] = 16.;
            real[12] = t;
            real[14] = 4. * t;
            let mut z = real.map(Complex64::from);
            let mut trial = z;
            let mut pivots = [PivotIndex1Based(0); 4];
            let pf = dskpfa_upper(&mut SqMat::new(&mut real, 4), &mut pivots);
            let zpf = zskpfa_upper(&mut SqMat::new(&mut z, 4), &mut pivots);
            let trial_pf = zskpfa_trial(&mut SqMat::new(&mut trial, 4), &mut pivots);
            // Pf = -2(4t) + 16t. Normalize before measuring the error.
            for value in [Complex64::from(pf), zpf, trial_pf] {
                assert!((value / t - 8.).norm() <= 8. * f64::EPSILON);
            }
        }
    }

    #[test]
    fn skew_trials_keep_weak_c_pivots_but_repair_false_nodes() {
        use Complex64 as Z;
        let trial = |c: Z, x: Z, y: Z, p: Z| {
            let mut a = [Z::ZERO; 16];
            a[4] = c;
            a[12] = x;
            a[9] = y;
            a[14] = p;
            zskpfa_trial(&mut SqMat::new(&mut a, 4), &mut [PivotIndex1Based(0); 4])
        };

        // The C trial in #809 rounds the reciprocal and both products
        // before cancellation. After its pivot swap the Pf has positive sign.
        let z = Z::from(3.);
        let p = 3_f64.next_up();
        let pf = trial(z, z, -z, Z::from(p));
        let expected = 2. * (p - 3.) * p;
        assert!((pf - expected).norm() <= 4. * f64::EPSILON * expected);

        // Y = (1+4i)P. The rounded product can create a spurious
        // pivot at d=0 and lose the true pivot at d=-epsilon.
        let (p, y) = (Z::new(19., 5.), Z::new(-1., 81.));
        for d in [0., -f64::EPSILON] {
            let pf = trial(Z::new(d - 1., -4.), Z::ONE, y, p);
            assert!((pf - p * d).norm() <= 4. * f64::EPSILON * (p * d).norm());
        }
    }

    #[test]
    fn complex_zskr2_preserves_a_small_pivot_after_cancellation() {
        // Upper PfaPack ZSKR2 (1.4.0 and 1.5.0), with pivot 4 and no
        // interchanges. The (0,1) update is (1 - 1) - z/4. Grouping the
        // products first would round -1 - z/4 to -1 on the real lane.
        for im in [0., 0.5 * f64::EPSILON] {
            let z = Complex64::new(f64::EPSILON, im);
            let mut plane = [Complex64::ZERO; 16];
            for (i, j, v) in [
                (0, 1, Complex64::ONE),
                (0, 2, Complex64::ONE),
                (0, 3, (-2.).into()),
                (1, 2, 2.0.into()),
                (1, 3, z),
                (2, 3, 4.0.into()),
            ] {
                plane[i + 4 * j] = v;
                plane[j + 4 * i] = -v;
            }
            for factor in [zsktf2, zsktf2_c_compat, zsktf2_partial] {
                let mut data = plane;
                let mut piv = [PivotIndex1Based(0); 4];
                let mut a = SqMat::new(&mut data, 4);
                factor(&mut a, &mut piv).unwrap();
                assert_eq!(piv.map(|p| p.0), [1, 2, 3, 4]);
                // All factors are dyadic. Bound the error on the scale
                // of the small Pfaffian itself, so a lost lane fails.
                let pf = crate::utu2pfa_complex(&a, &piv);
                assert!((pf + z).norm() <= 4. * f64::EPSILON * z.norm(), "{pf:?}");
                for j in 0..4 {
                    for i in j + 1..4 {
                        assert_eq!(data[i + 4 * j], plane[i + 4 * j]);
                    }
                }
            }
        }
    }

    #[test]
    fn isolated_unit_ratios_preserve_exact_and_nearby_zero_pivots() {
        use Complex64 as Z;
        let fsz = |a: &mut SqMat<'_, Z>, piv: &mut [PivotIndex1Based]| {
            zsktf2_fsz(a, piv, |num, den| {
                assert_eq!(num, Z::ONE);
                upper_reciprocal(den)
            })
        };
        // The two reciprocal conventions can lose different cancellations.
        for p in [
            Z::new(5., 19.),
            Z::new(1., 12.),
            Z::new(1., 15.),
            Z::new(15., 1.),
        ] {
            for u in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
                for d in [Z::ZERO, Z::from(2_f64.powi(-24)), Z::I * 2_f64.powi(-56)] {
                    // A01 <- (-1+d) + conj(u) * (u*p / p) = d.
                    let mut input = [Z::ZERO; 16];
                    input[4] = d - 1.;
                    input[12] = u.conj();
                    input[9] = u * p;
                    input[14] = p;
                    for factor in [zsktf2, zsktf2_c_compat, zsktf2_partial, fsz] {
                        let mut data = input;
                        let mut a = SqMat::new(&mut data, 4);
                        let mut piv = [PivotIndex1Based(0); 4];
                        let info = factor(&mut a, &mut piv);
                        assert_eq!(
                            info,
                            if d == Z::ZERO { Err(1) } else { Ok(()) },
                            "p={p} u={u} d={d}"
                        );
                        // A unit phase only exchanges lanes and changes signs.
                        assert!((a.get(0, 1) - d).norm() <= f64::EPSILON * d.norm());
                    }
                }
            }
        }
    }

    #[test]
    fn either_term_can_have_the_only_exact_ratio() {
        use Complex64 as Z;
        // Let p=A23, X=A[0..2,3], Y=A[0..2,2]. With X=(1,1),
        // Y=(0,p), the second product vanishes even though X1 != 0.
        // With X=(0,1), Y=(p,0) the first vanishes instead.
        for p in [Z::new(1., 12.), Z::new(12., 1.), Z::new(5., 19.)] {
            for u in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
                for scale in [1., 2., 0.5, 1.5, 3.] {
                    let h = Z::I * (scale * 2_f64.powi(-56));
                    for d in [Z::ZERO, h, -h] {
                        for (first, both) in
                            [(false, false), (true, true), (false, true), (true, false)]
                        {
                            let mut input = [Z::ZERO; 16];
                            input[4] = if first { d - scale } else { d + scale };
                            input[14] = p;
                            if first {
                                input[12] = u.conj();
                                input[9] = u * p * scale;
                                if both {
                                    input[13] = Z::ONE;
                                }
                            } else {
                                input[13] = u.conj();
                                input[8] = u * p * scale;
                                if both {
                                    input[9] = Z::ONE;
                                }
                            }
                            let factors = [zsktf2_c_compat, zsktf2, zsktf2_partial];
                            for (factor, partial) in factors.into_iter().zip([false, false, true]) {
                                let mut data = input;
                                let mut a = SqMat::new(&mut data, 4);
                                let mut piv = [PivotIndex1Based(0); 4];
                                let info = factor(&mut a, &mut piv);
                                assert_eq!(
                                    info,
                                    if d == Z::ZERO { Err(1) } else { Ok(()) },
                                    "p={p} u={u} d={d} scale={scale} first={first} both={both}"
                                );
                                // In the reversed case the full solve swaps rows
                                // 0 and 1 on the next step. Partial skips it.
                                let swapped = !first && !partial;
                                assert_eq!(piv[1].0, if swapped { 1 } else { 2 });
                                let want = if swapped { -d } else { d };
                                assert!((a.get(0, 1) - want).norm() <= f64::EPSILON * d.norm(),
                                    "p={p} u={u} d={d} scale={scale} first={first} both={both} partial={partial}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gnu_reciprocal_rounds_the_two_lanes_separately() {
        // The independent ZSKTF2 control uses p=5+19i. Its two scalar
        // divisions preserve this cancellation before any repair.
        let p = Complex64::new(5., 19.);
        let q = Complex64::new(1., 4.);
        for d in [0., 2_f64.powi(-24), -2_f64.powi(-24)] {
            let mut a = [Complex64::ZERO; 16];
            a[4] = d - q;
            a[12] = Complex64::ONE;
            a[9] = Complex64::new(-71., 39.); // (1+4i) * p
            a[14] = p;
            let mut pivots = [PivotIndex1Based(0); 4];
            let pf = zskpfa_upper(&mut SqMat::new(&mut a, 4), &mut pivots);
            let expected = p * d;
            assert!((pf - expected).norm() <= 8. * f64::EPSILON * expected.norm());
        }
    }

    #[test]
    fn reflected_pair_uses_the_swapped_pivot_sign_in_partial_order() {
        let p = Complex64::new(5., 19.);
        let q = Complex64::new(1., 4.);
        for d in [0., 2_f64.powi(-24), -2_f64.powi(-24)] {
            // A13 = pq wins the first pivot, so Pf = A01 A23 - A02 A13 = dp.
            let mut a = [Complex64::ZERO; 16];
            a[4] = p;
            a[8] = Complex64::ONE;
            a[13] = p * q;
            a[14] = q + d;
            let mut pivots = [PivotIndex1Based(0); 4];
            let pf = zskpfa_upper(&mut SqMat::new(&mut a, 4), &mut pivots);
            assert_eq!(pivots[2].0, 2);
            assert!((pf - d * p).norm() <= 8. * f64::EPSILON * (d * p).norm());
        }
    }

    #[test]
    fn isolated_products_require_an_exact_identity_in_the_ordinary_range() {
        use Complex64 as Z;
        let p = Z::new(5., 19.);
        let add = Z::new(1., -2_f64.powi(-55));
        let tiny = Z::from(f64::from_bits(1));
        for (x, y, pivot) in [
            (tiny, p, p),
            (Z::ZERO, Z::new(p.re.next_up(), p.im), p),
            (Z::ZERO, p * 2_f64.powi(-520), p * 2_f64.powi(-520)),
            (Z::ZERO, p * 2_f64.powi(510), p * 2_f64.powi(510)),
        ] {
            let (xs, ys) = ([Z::ONE, x], [p, y]);
            if let Some(repair) = IsolatedRank2::new(&xs, &ys, pivot) {
                let (_, result, _) = repair.terms(0, 1, Z::ZERO, add, tiny);
                assert!((result.im - add.im).abs() <= f64::EPSILON * add.im.abs());
            }
        }
        let (xs, ys) = ([Z::ONE, Z::ZERO], [Z::ZERO, p]);
        let repair = IsolatedRank2::new(&xs, &ys, p).unwrap();
        let (_, failed, _) = repair.terms(0, 1, Z::ZERO, Z::from(f64::NAN), Z::ZERO);
        assert!(failed.re.is_nan());
    }

    #[test]
    fn partial_factorization_skips_only_unpaired_zero_columns() {
        let mut data = [Complex64::ZERO; 36];
        let mut piv = [PivotIndex1Based(0); 6];
        let blocks = [
            Complex64::new(2., 1.),
            Complex64::I,
            Complex64::new(3., -1.),
        ];
        for (k, value) in blocks.into_iter().enumerate() {
            let i = 2 * k;
            data[i + (i + 1) * 6] = value;
            data[i + 1 + i * 6] = -value;
        }
        // Full tridiagonalization reports the gap separating two blocks.
        assert_eq!(
            zsktf2_c_compat(&mut SqMat::new(&mut data.clone(), 6), &mut piv),
            Err(4)
        );
        let mut m = SqMat::new(&mut data, 6);
        zsktf2_partial(&mut m, &mut piv).unwrap();
        let pf = crate::utu2pfa_complex(&m, &piv);
        assert!((pf - blocks.into_iter().product::<Complex64>()).norm() < 1e-14);
        // The first pair itself is now zero and must return INFO.
        data[1] = Complex64::ZERO;
        data[6] = Complex64::ZERO;
        assert_eq!(
            zsktf2_partial(&mut SqMat::new(&mut data, 6), &mut piv),
            Err(1)
        );
    }

    #[test]
    fn real_skr2_skips_zero_columns_when_the_reciprocal_overflows() {
        // Two independent pairs, also padded to an AVX2-sized update.
        // The last pivot is 2^-1030 and its reciprocal overflows, but the
        // Pfaffian is exactly 2^-30.
        for n in [4, 8] {
            let mut data = vec![0.; n * n];
            data[n] = 2_f64.powi(1000);
            for i in (2..n - 2).step_by(2) {
                data[i + (i + 1) * n] = 1.;
            }
            data[n * n - 2] = f64::MIN_POSITIVE / 256.;
            let mut a = SqMat::new(&mut data, n);
            let mut pivots = vec![PivotIndex1Based(0); n];
            sktf2_generic::<_, true>(&mut a, &mut pivots, FactorizationMode::C).unwrap();
            assert!(pivots
                .iter()
                .enumerate()
                .all(|(i, p)| p.0 as usize == i + 1));
            let pf = utu2pfa_real(&a, &pivots);
            let expected = 2_f64.powi(-30);
            assert!(
                (pf - expected).abs() <= 4. * f64::EPSILON * expected,
                "n={n}, pf={pf}"
            );
        }
    }

    #[test]
    fn real_skr2_skips_zero_columns_after_a_finite_input_overflows() {
        // The last pair changes A06 to H + H/2, outside binary64.
        // The next pair has a finite reciprocal and X[j] = Y[j] = 0
        // for j = 1..5. Its unused Y[0] must never enter A01.
        let h = 1.5 * 2_f64.powi(1023);
        let mut data = [0.; 100];
        for (i, j, x) in [
            (0, 1, 2.),
            (2, 3, 1.),
            (4, 5, 1.),
            (6, 7, 1.),
            (8, 9, 4.),
            (0, 9, 2.),
            (6, 8, h),
            (0, 6, h),
        ] {
            data[i + 10 * j] = x;
            data[j + 10 * i] = -x;
        }
        let mut a = SqMat::new(&mut data, 10);
        let mut pivots = [PivotIndex1Based(0); 10];
        sktf2_generic::<_, true>(&mut a, &mut pivots, FactorizationMode::C).unwrap();
        // Rows 1 and 7 force pairs (0,1) and (6,7). The only matching
        // has exact dyadic factors 2,1,1,1,4, with no permutation.
        let pf = utu2pfa_real(&a, &pivots);
        assert!((pf - 8.).abs() <= 4. * f64::EPSILON * 8., "{pf}");
    }

    #[test]
    fn real_skr2_skips_either_column_of_a_pair_and_the_final_column() {
        // With a finite scale, a skipped column still has to avoid Y[0] * 0.
        // Keep strict lower entries and the padding of each column untouched.
        const LD: usize = 11;
        let mut data = [3.; LD * LD];
        let x = [1., 0., 1., 0., -0., 1., 0.];
        let y = [f64::INFINITY, -0., 1., 0., 0., 2., 0.];
        data[7 * LD..][..7].copy_from_slice(&y);
        data[8 * LD..][..7].copy_from_slice(&x);
        update_upper_rank2_f64_c_order(&mut data, LD, 7, 8, 1.);
        for (j, column) in data.as_chunks::<LD>().0.iter().take(7).enumerate() {
            assert_eq!(column[j], 0.);
            assert!(column[j + 1..].iter().all(|&v| v == 3.));
            if matches!(j, 1 | 3 | 4 | 6) {
                assert!(column[..j].iter().all(|&v| v == 3.));
            } else if j > 0 {
                assert!(column[0].is_infinite() && column[0].is_sign_negative());
            }
        }
        // The active second column in the third pair must still update row 2.
        assert!((data[5 * LD + 2] - 4.).abs() <= 4. * f64::EPSILON);
    }

    #[test]
    fn complex_skr2_skips_zero_columns_when_the_reciprocal_overflows() {
        for im in [0., 1.] {
            let mut data = [Complex64::ZERO; 16];
            data[4] = 2_f64.powi(1000).into();
            data[14] = Complex64::new(1., im) * (f64::MIN_POSITIVE / 256.);
            let mut a = SqMat::new(&mut data, 4);
            let mut pivots = [PivotIndex1Based(0); 4];
            zsktf2_partial(&mut a, &mut pivots).unwrap();
            assert_eq!(pivots.map(|p| p.0), [1, 2, 3, 4]);
            // One exact dyadic product. Bound the error at the final scale.
            let pf = crate::utu2pfa_complex(&a, &pivots);
            let expected = Complex64::new(1., im) * 2_f64.powi(-30);
            assert!(
                (pf - expected).norm() <= 4. * f64::EPSILON * expected.norm(),
                "{pf}"
            );
        }
    }

    #[test]
    fn real_bounded_pivot_stores_the_ratio_and_preserves_full_status() {
        // Pf = A01*A23 - A02*A13. The separated case is the 4x4 core of
        // tmisawa/Julia-mVMC#147. Connecting A02 also forces a swap in
        // the next (unpaired) column of the full factorization.
        let large = 2_f64.powi(1000);
        let p = f64::MIN_POSITIVE / 256.;
        for (a02, expected, status, row) in [
            (0., 2_f64.powi(-30), Err(2), 1),
            (large, 2_f64.powi(-31), Ok(()), 0),
        ] {
            let mut data = [0.; 16];
            data[4] = large;
            data[8] = a02;
            data[13] = p / 2.;
            data[14] = p;
            let mut pivots = [PivotIndex1Based(0); 4];
            let mut partial = data;
            let mut a = SqMat::new(&mut partial, 4);
            let pf = dskpfa_upper(&mut a, &mut pivots);
            assert!((pf - expected).abs() <= 4. * f64::EPSILON * expected);
            assert!((a.get(1, 3) - 0.5).abs() <= f64::EPSILON);

            let mut a = SqMat::new(&mut data, 4);
            assert_eq!(dsktf2(&mut a, &mut pivots), status);
            assert!((a.get(row, 3) - 0.5).abs() <= f64::EPSILON);
            let pf = utu2pfa_real(&a, &pivots);
            assert!((pf - expected).abs() <= 4. * f64::EPSILON * expected);
        }
    }

    #[test]
    fn finite_reciprocal_with_overflowing_adjacent_column_keeps_the_pivot_ratio() {
        // alpha = 2 is unexceptional but alpha * A12 overflows. A03/A23
        // is exactly 1/2, or i/2 in the complex case. Check the two-term
        // Pfaffian A01*A23 + A03*A12 without relying on zero multipliers.
        let y = 2_f64.powi(1023);
        let mut real = [0.; 16];
        real[4] = y / 2.;
        real[9] = y;
        real[12] = 0.25;
        real[14] = 0.5;
        let mut z = real.map(Complex64::from);
        z[9].im = -y / 2.;
        z[12] = Complex64::new(0., 0.25);
        let mut pivots = [PivotIndex1Based(0); 4];
        let pf = dskpfa_upper(&mut SqMat::new(&mut real, 4), &mut pivots);
        let zpf = zskpfa_upper(&mut SqMat::new(&mut z, 4), &mut pivots);
        let tolerance = 4. * f64::EPSILON;
        assert!((pf / y - 0.5).abs() <= tolerance);
        assert!((real[12] - 0.5).abs() <= tolerance);
        assert!((zpf / y - Complex64::new(0.375, 0.25)).norm() <= tolerance);
        assert!((z[12] - Complex64::new(0., 0.5)).norm() <= tolerance);
    }

    #[test]
    fn bounded_pivot_preserves_a_singular_or_nonfinite_result() {
        // The bounded update exactly cancels A01 = A02 * (A13/A23).
        let p = f64::MIN_POSITIVE / 256.;
        let mut data = [0.; 16];
        data[4] = 2_f64.powi(1000);
        data[8] = data[4] * 2.;
        data[13] = p / 2.;
        data[14] = p;
        let mut pivots = [PivotIndex1Based(0); 4];
        let mut real = data;
        let mut z = data.map(Complex64::from);
        assert_eq!(dsktf2(&mut SqMat::new(&mut real, 4), &mut pivots), Err(1));
        assert_eq!(
            zsktf2_partial(&mut SqMat::new(&mut z, 4), &mut pivots),
            Err(1)
        );

        data[4] = f64::NAN;
        let mut z = data.map(Complex64::from);
        assert!(!dskpfa_upper(&mut SqMat::new(&mut data, 4), &mut pivots).is_finite());
        assert!(!zskpfa_upper(&mut SqMat::new(&mut z, 4), &mut pivots).is_finite());
    }

    #[test]
    fn complex_bounded_pivot_divides_without_conjugating() {
        // A13/A23 = (1-i)/(2+2i) = -i/2. The two-term expansion
        // gives Pf = (1/2 + 3i/2) * 2^-30. Allow four roundings.
        let p = f64::MIN_POSITIVE / 256.;
        let mut data = [Complex64::ZERO; 16];
        data[4] = 2_f64.powi(1000).into();
        data[8] = data[4];
        data[13] = Complex64::new(p / 2., -p / 2.);
        data[14] = Complex64::new(p, p);
        let ratio = Complex64::new(0., -0.5);
        let expected = Complex64::new(0.5, 1.5) * 2_f64.powi(-30);
        let mut pivots = [PivotIndex1Based(0); 4];
        let mut partial = data;
        let mut a = SqMat::new(&mut partial, 4);
        let pf = zskpfa_upper(&mut a, &mut pivots);
        assert!((pf - expected).norm() <= 4. * f64::EPSILON * expected.norm());
        assert!((a.get(1, 3) - ratio).norm() <= f64::EPSILON);

        // The squared norms here underflow at the first pivot and overflow
        // at the next. Both must bypass the ordinary FSZ quotient.
        let fsz = |a: &mut SqMat<'_, Complex64>, pivots: &mut [PivotIndex1Based]| {
            zsktf2_fsz(a, pivots, |_, _| panic!("unexpected platform division"))
        };
        for factor in [zsktf2_c_compat, zsktf2, zsktf2_turbo, fsz] {
            let mut full = data;
            let mut a = SqMat::new(&mut full, 4);
            factor(&mut a, &mut pivots).unwrap();
            assert!((a.get(0, 3) - ratio).norm() <= f64::EPSILON);
            let pf = crate::utu2pfa_complex(&a, &pivots);
            assert!((pf - expected).norm() <= 4. * f64::EPSILON * expected.norm());
        }
    }

    /// The paired-column AVX2 rank-2 update applies the scalar `(a + x*t1) - y*t2`
    /// to the same elements (even/odd column counts, every tail length), so the
    /// whole buffer, including the untouched lower triangle, must match bitwise.
    #[test]
    fn real_rank2_c_order_dispatch_matches_scalar_bitwise() {
        let mut seed = 0x5eed_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for kk0 in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 31, 64, 127] {
            let k0 = kk0 + 1;
            let lda = k0 + 3;
            let base: Vec<f64> = (0..lda * lda).map(|_| next()).collect();
            let alpha = 1.0 / (0.75 + next());
            let mut want = base.clone();
            update_upper_rank2_c_order_scalar(&mut want, lda, kk0, k0, alpha);
            let mut got = base.clone();
            update_upper_rank2_f64_c_order(&mut got, lda, kk0, k0, alpha);
            for (index, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "kk0={kk0} index={index}");
            }
        }
    }

    // After dsktf2, utu2pfa should reproduce the same Pfaffian as the
    // direct Parlett-Reid pass on a fresh copy. This is the
    // "end-to-end" property test the upstream package documents.
    #[test]
    fn dsktf2_then_utu2pfa_matches_parlett_reid_real() {
        let n = 6;
        let raw = [
            [0.0, 1.5, -0.7, 2.1, 0.4, -0.2],
            [-1.5, 0.0, 0.3, -0.4, 1.2, 0.9],
            [0.7, -0.3, 0.0, 1.1, -0.5, 0.1],
            [-2.1, 0.4, -1.1, 0.0, 0.8, -0.6],
            [-0.4, -1.2, 0.5, -0.8, 0.0, 0.7],
            [0.2, -0.9, -0.1, 0.6, -0.7, 0.0],
        ];
        let mut a_copy_for_pr = vec![0.0; n * n];
        let mut a_copy_for_ltl = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                a_copy_for_pr[j * n + i] = raw[i][j];
                a_copy_for_ltl[j * n + i] = raw[i][j];
            }
        }
        let pf_pr = {
            let mut m = SqMat::new(&mut a_copy_for_pr, n);
            pfaffian_ltl_real(&mut m)
        };
        let pf_utu2 = {
            let mut m = SqMat::new(&mut a_copy_for_ltl, n);
            let mut piv = vec![PivotIndex1Based(0); n];
            dsktf2(&mut m, &mut piv).expect("dsktf2 should succeed on non-singular skew matrix");
            utu2pfa_real(&m, &piv)
        };
        assert_relative_eq!(pf_pr, pf_utu2, max_relative = 1e-12);
    }

    #[test]
    fn zero_matrix_returns_info() {
        // A 4x4 all-zero matrix: every pivot column is zero, so `info`
        // should fire on the very first iteration (k = n = 4, kk = 3,
        // 1-based info = 3).
        let n = 4;
        let mut buf = vec![0.0; n * n];
        let mut m = SqMat::new(&mut buf, n);
        let mut piv = vec![PivotIndex1Based(0); n];
        let err = dsktf2(&mut m, &mut piv).unwrap_err();
        // Fortran INFO is the 1-based first zero-pivot row, which is
        // n-1 here (k = n, kk = n-1, info = kk = 3).
        assert_eq!(err, n - 1);
    }
    fn xorshift_values(len: usize, mut s: u64) -> Vec<f64> {
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e3
            })
            .collect()
    }

    #[test]
    fn rank2_c_order_dispatch_matches_scalar_reference_bitwise() {
        // Same-implementation exact check: the dispatched (possibly AVX2) update
        // must produce the same bits as the scalar C-order loop for every column
        // length remainder, with the surrounding storage untouched.
        for kk0 in 1..=37usize {
            let lda = kk0 + 3;
            let k0 = kk0 + 1;
            let a = xorshift_values(lda * lda, 17 + kk0 as u64);
            let alpha = 0.37 + kk0 as f64;
            let mut fast = a.clone();
            let mut slow = a.clone();
            update_upper_rank2_f64_c_order(&mut fast, lda, kk0, k0, alpha);
            update_upper_rank2_c_order_scalar(&mut slow, lda, kk0, k0, alpha);
            for (i, (f, s)) in fast.iter().zip(&slow).enumerate() {
                assert_eq!(f.to_bits(), s.to_bits(), "kk0={kk0} entry {i}");
            }
        }
    }

    #[test]
    fn real_scale_column_matches_plain_multiplication_bitwise() {
        let x = xorshift_values(41, 5);
        for alpha in [0.37, -2.5e-300, 3.0e300] {
            let mut got = x.clone();
            <f64 as UpperRank2Kernel>::scale_column(&mut got[..37], alpha, FactorizationMode::C);
            for (i, (g, v)) in got.iter().zip(&x).enumerate() {
                let want = if i < 37 { v * alpha } else { *v };
                assert_eq!(g.to_bits(), want.to_bits(), "alpha={alpha} entry {i}");
            }
        }
    }
}
