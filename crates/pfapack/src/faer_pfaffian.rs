//! Panelized Pfaffians with reusable caller-owned scratch.
//!
//! The sampler adapter accepts strict upper entries. Complex matrices must satisfy
//! `A[j,i] = -A[i,j]`, without conjugation. Unlike the scalar reference API,
//! odd dimensions, zero pivots and numerical failures are explicit errors.
//! Sequential execution avoids creating a competing team inside QP workers.

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::pfaffian::{
    pfaffian, pfaffian_inverse, pfaffian_inverse_scratch, pfaffian_scratch,
};
use colmat::{MatMut, MatRef, Par};
use num_complex::Complex64;

use crate::backend::BlasScalar;
use crate::range::{
    forced_pair_overflow, visit_forced_pairs, visit_singletons, InverseSupport, PivotScale,
    ScaleScalar,
};

pub use colmat::linalg::pfaffian::PfaffianError;

/// Reusable workspace for real matrices of one fixed dimension.
pub struct RealPfaffianWorkspace {
    n: usize,
    memory: MemBuffer,
}

impl RealPfaffianWorkspace {
    /// Allocate scratch once, outside the evaluation loop.
    pub fn new(n: usize) -> Self {
        Self {
            n,
            memory: MemBuffer::new(pfaffian_scratch::<f64>(n)),
        }
    }

    /// Evaluate a compact column-major matrix, leaving its input untouched.
    ///
    /// Panics if `a.len()` is not the square of the workspace dimension.
    pub fn compute(&mut self, a: &[f64]) -> Result<f64, PfaffianError> {
        assert_eq!(a.len(), self.n * self.n);
        let value = pfaffian(
            MatRef::from_column_major_slice(a, self.n, self.n),
            Par::Seq,
            MemStack::new(&mut self.memory),
        )?;
        checked_product(self.n, a, value)
    }
}

/// Reusable workspace for complex skew-symmetric matrices of one fixed dimension.
pub struct ComplexPfaffianWorkspace {
    n: usize,
    memory: MemBuffer,
}

impl ComplexPfaffianWorkspace {
    /// Allocate scratch once, outside the evaluation loop.
    pub fn new(n: usize) -> Self {
        Self {
            n,
            memory: MemBuffer::new(pfaffian_scratch::<Complex64>(n)),
        }
    }

    /// Evaluate a compact column-major matrix, leaving its input untouched.
    ///
    /// Panics if `a.len()` is not the square of the workspace dimension.
    pub fn compute(&mut self, a: &[Complex64]) -> Result<Complex64, PfaffianError> {
        assert_eq!(a.len(), self.n * self.n);
        let value = pfaffian(
            MatRef::from_column_major_slice(a, self.n, self.n),
            Par::Seq,
            MemStack::new(&mut self.memory),
        )?;
        checked_product(self.n, a, value)
    }
}

// colmat 0.36 reduces pivots in a private SIMD tree. A nonzero
// subnormal intermediate can lose significant bits before a later
// multiplication restores the range (#1462). Check only products
// certified by the sparsity pattern. A dense plane needs at most
// two reads per row to rule out such a matching, with no allocation.
fn checked_product<T: BlasScalar>(n: usize, lower: &[T], value: T) -> Result<T, PfaffianError> {
    let upper = |i: usize, j: usize| -lower[j + i * n];
    if n < 6 || visit_singletons(n, upper, |_, _, _| false) {
        return Ok(value);
    }
    // A monomial contains at most n/2 nonzero components. If even
    // repeating the smallest one cannot enter the subnormal range,
    // skip allocating and eliminating the graph of a sparse input.
    let bound = libm::scalbn(1., (i64::from(f64::MIN_EXP - 1) / (n / 2) as i64) as i32);
    let tiny = |lane: f64| lane != 0. && lane.abs() < bound;
    if !lower.chunks_exact(n).enumerate().any(|(j, col)| {
        col[j + 1..]
            .iter()
            .any(|x| x.scale_components().into_iter().any(tiny))
    }) {
        return Ok(value);
    }
    let mut minimum = 0i64;
    let mut product = T::pfaf_one();
    let mut scale = PivotScale::default();
    let complete = visit_forced_pairs(n, upper, false, |x, odd, last| {
        // Bound monomial exponents using only the forced factors.
        let mut exponent = 0;
        for lane in x.scale_components() {
            if lane != 0. {
                exponent = exponent.min(i64::from(libm::ilogb(lane)));
            }
        }
        minimum += exponent;
        product = scale.multiply(product, if odd { -x } else { x }, last);
        true
    });
    if !complete || minimum >= i64::from(f64::MIN_EXP - 1) {
        return Ok(value);
    }
    if !product.finite() || product.scale_components() == [0., 0.] {
        return Err(PfaffianError::NumericalFailure);
    }
    Ok(product)
}

// For one skew pair, |Aij (A^-1)ji| is the relative sensitivity of Pf(A)
// to that entry. After O(n) elimination steps a single term at 1/(n eps)
// can amplify rounding to order one, even when colmat returns finite values.
// Fall back to the C order in that regime (#1437). Unlike a global norm
// product, this leaves independent pairs with widely different scales alone.
fn sensitive_pair<T: ScaleScalar>(
    n: usize,
    lower: &[T],
    inverse: &[T],
    sensitivity: impl Fn(T, T) -> f64,
    mut isolated: impl FnMut(usize, usize) -> bool,
) -> bool {
    if n == 0 {
        return false;
    }
    let limit = 1.0 / (n as f64 * f64::EPSILON);
    let mut extreme = false;
    let mut large_inverse = false;
    let sensitive = lower
        .chunks_exact(n)
        .zip(inverse.chunks_exact(n))
        .enumerate()
        .any(|(j, (a, b))| {
            a[j + 1..]
                .iter()
                .zip(&b[j + 1..])
                .enumerate()
                .any(|(offset, (&x, &y))| {
                    // Reuse the strict-lower sensitivity pass. An edge
                    // divided by two pivots can reach MAX even when no
                    // single input has an extreme exponent.
                    extreme |= crate::range::extreme(x);
                    large_inverse |= y.has_top_exponent();
                    let score = sensitivity(x, y);
                    score >= limit || (score > 1. && isolated(j, j + 1 + offset))
                })
        });
    sensitive || (extreme || large_inverse) && panel_ratio_at_risk(n, lower, large_inverse)
}

// A lower panel can amplify rounding in a reciprocal even when
// |Aij Bij| is far below the order-one threshold (#1521). Only
// inspect an complex axial X whose pair can amplify a perturbation.
// Other matrices need no extra pass over the input or allocation.
#[inline]
fn isolated_cancellation(
    n: usize,
    a: &[Complex64],
    inverse: &[Complex64],
    s: usize,
    column: usize,
    off_band: &mut Option<bool>,
) -> bool {
    if n < 4 || !crate::ltl::ratios::axis(a[column + s * n]) {
        return false;
    }
    // An adjacent X can participate only if another edge leaves the
    // tridiagonal band. Check once, since every independent pair can
    // otherwise trigger a separate search on an axial chain.
    if s + 1 == column
        && !*off_band.get_or_insert_with(|| {
            a.chunks_exact(n)
                .take(n - 2)
                .enumerate()
                .any(|(i, col)| col[i + 2..].iter().any(|&v| v != Complex64::ZERO))
        })
    {
        return false;
    }
    // A permutation can move the exact ratio to either end of X.
    complex_cancellation(n, a, inverse, s, column) || complex_cancellation(n, a, inverse, column, s)
}

#[cold]
fn complex_cancellation(
    n: usize,
    a: &[Complex64],
    inverse: &[Complex64],
    s: usize,
    j: usize,
) -> bool {
    let entry = |m: &[Complex64], i: usize, j: usize| {
        if i < j {
            -m[j + i * n]
        } else {
            m[i + j * n]
        }
    };
    let x = entry(a, s, j);
    let size = |z: Complex64| z.re.abs().max(z.im.abs());
    let at_risk = |r, k| {
        let p = entry(a, k, j);
        if p == Complex64::ZERO
            || !p.is_finite()
            || (entry(a, s, k) != Complex64::ZERO && entry(a, r, j) != Complex64::ZERO)
        {
            return false;
        }
        let c = entry(a, s, r);
        let y = entry(a, r, k);
        if c == Complex64::ZERO || y == Complex64::ZERO {
            return false;
        }
        // If these are the only contributions to (AB)ss and (AB)ks,
        // B_rs = 1 / (C + X Y/P). Other couplings can make the check
        // inconclusive. Only the upper solver decides pivot status.
        let Some(d) = crate::ltl::ratios::panel_remainder(c, x, y, p) else {
            return false;
        };
        size(d) < size(c).min(size(d - c))
            && (d * entry(inverse, r, s) - 1.).norm() > 8. * f64::EPSILON
    };
    // Inspect the adjacent pivot of the upper sweep or its reversal.
    if s + 1 < j && (0..j - 1).any(|r| r != s && at_risk(r, j - 1))
        || j + 1 < s && (j + 2..n).any(|r| r != s && at_risk(r, j + 1))
    {
        return true;
    }
    // In a sparse plane the opposite pivot may be elsewhere, even
    // when X itself is adjacent. A two-neighbor row with one optional
    // attachment permits a linear search with no additional scratch.
    let mut neighbors = (0..n).filter(|&r| r != s && r != j && entry(a, s, r) != Complex64::ZERO);
    let candidates = [neighbors.next(), neighbors.next()];
    neighbors.next().is_none()
        && candidates
            .into_iter()
            .flatten()
            .any(|r| (0..n).any(|k| k != s && k != j && k != r && at_risk(r, k)))
}

// colmat retains its L factors privately. A tiny ratio to a preceding
// pivot can corrupt the inverse even when the combined result is finite
// (#1467). Leave the input untouched for the upper-order recovery.
// Opposite scales on independent pairs do not form a multiplier.
#[cold]
fn panel_ratio_at_risk<T: ScaleScalar>(n: usize, lower: &[T], large_inverse: bool) -> bool {
    let edge = |i: usize, j: usize| lower[i.max(j) + n * i.min(j)].scale_components();
    for i in 0..n {
        let mut largest = 0_f64;
        let mut smallest_complex = f64::INFINITY;
        let mut partner = 0;
        for j in 0..n {
            if i == j {
                continue;
            }
            let [re, im] = edge(i, j);
            let tiny = |v: f64| v != 0. && v.abs() < largest * f64::MIN_POSITIVE;
            if largest > 1. && (tiny(re) || tiny(im)) {
                // A forced axis pivot can have an exact subnormal
                // multiplier. With other neighbors even that multiplier
                // can lose bits in a second product (the small RHS case).
                let [x, y] = edge(i, partner);
                let lost = |v| (v * largest.recip()) * largest != v;
                if (x != 0. && y != 0.)
                    || lost(re)
                    || lost(im)
                    || (0..n).any(|k| k != i && k != partner && edge(partner, k) != [0., 0.])
                {
                    return true;
                }
            }
            let size = re.abs().max(im.abs());
            if re != 0. && im != 0. {
                smallest_complex = smallest_complex.min(size);
            }
            if size > largest {
                largest = size;
                partner = j;
            }
        }
        // A reciprocal product can round a true overflow down to MAX
        // (#1514). For upper entries w,p,t either sweep can form p/t
        // before dividing by w. Only a connected scale can amplify p.
        if large_inverse && smallest_complex.is_finite() {
            let mut scale = 1_f64;
            let mixed_factor =
                n >= 6 && lower[i.max(partner) + n * i.min(partner)].large_product_factor();
            for k in 0..n {
                if k != i && k != partner {
                    let [x, y] = edge(partner, k);
                    let size = x.abs().max(y.abs());
                    // A large complex multiplier can cancel one lane
                    // even when the other is finite. Leave independent
                    // pairs alone and recover only on a connected edge.
                    if mixed_factor && size != 0. {
                        return true;
                    }
                    if (x == 0. || y == 0.) && size > 0. {
                        scale = scale.min(size);
                    }
                }
            }
            let bound = largest / scale;
            if bound > 1. && smallest_complex < bound * f64::MIN_POSITIVE {
                return true;
            }
        }
    }
    false
}

// The provider retains paired factors and uses its triangular inverse/GEMM.
// One reusable scratch allocation covers the complete rebuild; no second
// factorization, inverse skew projection or team construction is needed.
macro_rules! inverse_workspace {
    ($name:ident, $scalar:ty, $sensitivity:expr, $isolated:expr) => {
        /// Reusable sequential colmat workspace for a Pfaffian and true inverse.
        ///
        /// Pfaffian and inverse share a panelized skew factorization.
        /// The scalar LTL routines remain the C-order reference implementation.
        pub struct $name {
            n: usize,
            memory: MemBuffer,
        }

        impl $name {
            /// Allocate all scratch for matrices of dimension `n`.
            pub fn new(n: usize) -> Self {
                Self {
                    n,
                    memory: MemBuffer::new(pfaffian_inverse_scratch::<$scalar>(n)),
                }
            }

            /// Matrix dimension accepted by this workspace.
            pub fn n(&self) -> usize {
                self.n
            }

            /// Compute Pf(A) and A^-1 from the strict lower triangle.
            /// Both buffers are compact column-major with n*n entries.
            /// The input is preserved. The output is unspecified on error.
            /// A pair sensitive to order-one roundoff or a verified
            /// isolated cancellation returns `NumericalFailure` so the
            /// sampler can recover in the C upper-triangle order.
            pub fn compute(
                &mut self,
                a: &[$scalar],
                out: &mut [$scalar],
            ) -> Result<$scalar, PfaffianError> {
                self.compute_inner::<true>(a, out)
            }

            fn compute_inner<const C_ORDER: bool>(
                &mut self,
                a: &[$scalar],
                out: &mut [$scalar],
            ) -> Result<$scalar, PfaffianError> {
                let n = self.n;
                assert_eq!(a.len(), n * n);
                assert_eq!(out.len(), n * n);
                let upper = |i: usize, j: usize| -a[j + i * n];
                if let Some((scale, balanced)) =
                    crate::range::SkewScale::balance_upper::<_, true>(n, upper)
                {
                    if let Ok(pf) = self.compute_unscaled::<C_ORDER>(&balanced, out) {
                        if let Some(value) = scale.restore(pf, out) {
                            if (!value.has_top_exponent() || !forced_pair_overflow(n, upper))
                                && scale.verify_raised_columns(upper, out)
                            {
                                return Ok(value);
                            }
                        }
                    }
                }
                self.compute_unscaled::<C_ORDER>(a, out)
            }

            fn compute_unscaled<const C_ORDER: bool>(
                &mut self,
                a: &[$scalar],
                out: &mut [$scalar],
            ) -> Result<$scalar, PfaffianError> {
                let n = self.n;
                let pf = pfaffian_inverse(
                    MatRef::from_column_major_slice(a, n, n),
                    MatMut::from_column_major_slice_mut(out, n, n),
                    Par::Seq,
                    MemStack::new(&mut self.memory),
                )?;
                let mut off_band: Option<bool> = None;
                let isolated = |i, j| C_ORDER && ($isolated)(n, a, &*out, i, j, &mut off_band);
                if sensitive_pair(n, a, out, $sensitivity, isolated) {
                    return Err(PfaffianError::NumericalFailure);
                }
                // colmat validates the inverse and reads the lower
                // triangle. Use its skew counterpart for exact zeros.
                let upper = |i: usize, j: usize| -a[j + i * n];
                if (pf.has_top_exponent() && forced_pair_overflow(n, upper))
                    || (n != 0 && !InverseSupport::restore_finite_from_upper(n, upper, out, false))
                {
                    return Err(PfaffianError::NumericalFailure);
                }
                checked_product(n, a, pf)
            }

            /// Return Pf(A) and replace A with A^-1, negated for the sampler.
            ///
            /// C uses the strict upper triangle. Expand its skew counterpart
            /// into the strict lower triangle read by colmat, without conjugation.
            /// Both scratch planes and the input have n*n column-major entries.
            /// The caller can reject the result before publication via `accept`.
            /// Failure leaves the complete input intact for C-order recovery.
            pub fn rebuild_upper<const NEGATIVE_INVERSE: bool>(
                &mut self,
                plane: &mut [$scalar],
                lower: &mut [$scalar],
                inverse: &mut [$scalar],
                accept: impl FnOnce($scalar) -> bool,
            ) -> Result<$scalar, PfaffianError> {
                let n = self.n;
                assert_eq!(plane.len(), n * n);
                assert_eq!(lower.len(), n * n);
                // Read four source columns in parallel so that both the input
                // streams and each four-entry destination run are contiguous.
                let mut first = 0;
                while first + 4 <= n {
                    let src = &plane[first * n..(first + 4) * n];
                    let (a, rest) = src.split_at(n);
                    let (b, rest) = rest.split_at(n);
                    let (c, d) = rest.split_at(n);
                    for col in 0..first {
                        let offset = first + col * n;
                        lower[offset..offset + 4]
                            .copy_from_slice(&[-a[col], -b[col], -c[col], -d[col]]);
                    }
                    for row in first..first + 4 {
                        for col in first..row {
                            lower[row + col * n] = -plane[col + row * n];
                        }
                    }
                    first += 4;
                }
                for row in first..n {
                    for col in 0..row {
                        lower[row + col * n] = -plane[col + row * n];
                    }
                }
                let pf = self.compute(lower, inverse)?;
                if !accept(pf) {
                    return Err(PfaffianError::NumericalFailure);
                }
                for (dst, &src) in plane.iter_mut().zip(inverse.iter()) {
                    *dst = if NEGATIVE_INVERSE { -src } else { src };
                }
                Ok(pf)
            }
        }

        // Scratch is not mathematical state. Cloning allocates fresh scratch;
        // comparison and debugging describe only its configured dimension.
        impl Clone for $name {
            fn clone(&self) -> Self {
                Self::new(self.n)
            }
        }
        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                self.n == other.n
            }
        }
        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("n", &self.n)
                    .finish_non_exhaustive()
            }
        }
    };
}

inverse_workspace!(
    RealPfaffianInverseWorkspace,
    f64,
    |x: f64, y: f64| (x * y).abs(),
    |_, _, _, _, _, _| false
);
inverse_workspace!(
    ComplexPfaffianInverseWorkspace,
    Complex64,
    |x: Complex64, y: Complex64| {
        // |x| <= sqrt(2) max(|Re x|, |Im x|). Scale after multiplying since
        // either individual modulus may exceed f64::MAX even on a unit pair.
        let scale = |z: Complex64| z.re.abs().max(z.im.abs());
        2.0 * (scale(x) * scale(y))
    },
    isolated_cancellation
);

impl ComplexPfaffianInverseWorkspace {
    /// Match the opt-in Turbo arithmetic. Its upper factorization does
    /// not use the exact isolated ratios, so keep the panel result when
    /// only that alternative would justify a retry.
    pub fn compute_for_turbo(
        &mut self,
        a: &[Complex64],
        out: &mut [Complex64],
    ) -> Result<Complex64, PfaffianError> {
        self.compute_inner::<false>(a, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbo_keeps_the_lower_panel_when_c_order_retries() {
        use num_complex::Complex64 as Z;
        let n = 64;
        let mut lower = vec![Z::ZERO; n * n];
        for j in 0..n {
            lower[j * n..=j * n + j].fill(Z::new(f64::NAN, f64::NAN));
        }
        for j in (4..n).step_by(2) {
            lower[j + 1 + j * n] = -Z::ONE;
        }
        let mut work = ComplexPfaffianInverseWorkspace::new(n);
        let mut inv = vec![Z::ZERO; n * n];
        let d = -2_f64.powi(-24);
        let p = Z::new(5., 19.);
        lower[3 + 2 * n] = -p;
        lower[3] = -Z::ONE;
        for s in [1., 2.] {
            lower[1] = Z::from(s - d);
            lower[2 + n] = -s * p;
            // With h=-d/s, the original lower panel rounds 1/(1+h)
            // to 1-h+h². Preserve its documented h² term (#1475).
            let panel = work.compute_for_turbo(&lower, &mut inv).unwrap();
            let bound = 8. * f64::EPSILON + (d / s).powi(2);
            assert!((panel - p * d).norm() <= bound * (p * d).norm());
            assert!((inv[n] * d + 1.).norm() <= bound);
            assert!((panel * inv[n] + p).norm() <= 8. * f64::EPSILON * p.norm());
        }

        // A shrinking local sum alone is insufficient. The positive
        // real neighbor already meets the cofactor bound in colmat.
        lower[1] = Z::from(1. + d);
        lower[2 + n] = -p;
        let pf = work.compute(&lower, &mut inv).unwrap();
        assert!((pf + p * d).norm() <= 8. * f64::EPSILON * (p * d).norm());
        assert!((inv[n] * d - 1.).norm() <= 8. * f64::EPSILON);

        let q = Z::new(1., 4.);
        lower[1] = q - d;
        lower[2 + n] = -Z::new(-71., 39.);
        assert!(work.compute_for_turbo(&lower, &mut inv).is_ok());
        assert!(matches!(
            work.compute(&lower, &mut inv),
            Err(PfaffianError::NumericalFailure)
        ));
        // No exact quotient after one lane moves by one representable step.
        lower[2 + n].re = 71_f64.next_up();
        assert!(work.compute(&lower, &mut inv).is_ok());
    }

    #[test]
    fn real_and_complex_inverse_residuals_across_panel_boundaries() {
        for n in [0, 2, 4, 24, 26, 64] {
            let mut a = vec![Complex64::default(); n * n];
            for j in 0..n {
                for i in 0..j {
                    let re = if i % 2 == 0 && j == i + 1 {
                        8.0
                    } else {
                        ((i * 17 + j * 31) % 23) as f64 / 23.0 - 0.5
                    };
                    let value = Complex64::new(re, ((i * 11 + j * 7) % 19) as f64 / 38.0);
                    a[i + j * n] = value;
                    a[j + i * n] = -value;
                }
            }
            let real: Vec<_> = a.iter().map(|z| z.re).collect();
            let mut inv = vec![Complex64::default(); n * n];
            let mut inv_real = vec![0.0; n * n];
            let mut complex_ws = ComplexPfaffianInverseWorkspace::new(n);
            let mut real_ws = RealPfaffianInverseWorkspace::new(n);
            let mut scalar = a.clone();
            let mut scalar_real = real.clone();
            let expected = crate::pfaffian_ltl_complex(&mut crate::SqMat::new(&mut scalar, n));
            let expected_real =
                crate::pfaffian_ltl_real(&mut crate::SqMat::new(&mut scalar_real, n));
            for _ in 0..2 {
                let pf = complex_ws.compute(&a, &mut inv).unwrap();
                let pf_real = real_ws.compute(&real, &mut inv_real).unwrap();
                assert!((pf - expected).norm() <= 1e-12 * expected.norm().max(1.0));
                assert!((pf_real - expected_real).abs() <= 1e-12 * expected_real.abs().max(1.0));
                for j in 0..n {
                    for i in 0..n {
                        let mut residual = -Complex64::new(f64::from(i == j), 0.0);
                        let mut residual_real = -f64::from(i == j);
                        for k in 0..n {
                            residual += a[i + k * n] * inv[k + j * n];
                            residual_real += real[i + k * n] * inv_real[k + j * n];
                        }
                        // Bounded, block-diagonally dominant inputs; 64-term dots.
                        assert!(residual.norm() <= 1e-12, "n={n} ({i},{j}) {residual}");
                        assert!(
                            residual_real.abs() <= 1e-12,
                            "n={n} ({i},{j}) {residual_real}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_errors_do_not_conflate_underflow_nonfinite_and_singular() {
        let mut out = [0.0; 16];
        let mut ws = RealPfaffianInverseWorkspace::new(4);
        assert!(matches!(
            ws.compute(&[0.0; 16], &mut out),
            Err(PfaffianError::ZeroPivot { .. })
        ));
        let mut a = [0.0; 16];
        a[1] = -1e-200;
        a[4] = 1e-200;
        a[11] = -1e-200;
        a[14] = 1e-200;
        assert_eq!(
            ws.compute(&a, &mut out),
            Err(PfaffianError::NumericalFailure)
        );
        let mut tiny = RealPfaffianInverseWorkspace::new(2);
        assert_eq!(
            tiny.compute(&[0.0, -1e-320, 1e-320, 0.0], &mut [0.0; 4]),
            Err(PfaffianError::NonFiniteInverse)
        );
        a[1] = f64::NAN;
        assert_eq!(
            ws.compute(&a, &mut out),
            Err(PfaffianError::NumericalFailure)
        );
    }

    #[test]
    fn boundary_and_failure_contracts() {
        assert_eq!(RealPfaffianWorkspace::new(0).compute(&[]), Ok(1.0));
        assert_eq!(
            RealPfaffianWorkspace::new(3).compute(&[0.0; 9]),
            Err(PfaffianError::OddDimension)
        );
        assert!(matches!(
            RealPfaffianWorkspace::new(4).compute(&[0.0; 16]),
            Err(PfaffianError::ZeroPivot { .. })
        ));
        assert_eq!(
            RealPfaffianWorkspace::new(2).compute(&[0.0, f64::NAN, 1.0, 0.0]),
            Err(PfaffianError::NumericalFailure)
        );
        // The upper triangle is not read by the provider.
        assert_eq!(
            RealPfaffianWorkspace::new(2).compute(&[0.0, -2.0, f64::NAN, 0.0]),
            Ok(2.0)
        );
    }

    #[test]
    fn complex_plain_transpose_sign_and_workspace_reuse() {
        let z = Complex64::new(0.0, 0.0);
        let [a, b, c, d, e, f] = [
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(2.0, -1.0),
            Complex64::new(0.25, 3.0),
            Complex64::new(4.0, 2.0),
            Complex64::new(-1.0, 1.0),
        ];
        let input = [z, -a, -b, -c, a, z, -d, -e, b, d, z, -f, c, e, f, z];
        // Independent 4x4 combinatorial formula.
        let expected = a * f - b * e + c * d;
        let mut ws = ComplexPfaffianWorkspace::new(4);
        for _ in 0..2 {
            let value = ws.compute(&input).unwrap();
            assert!((value - expected).norm() <= 1e-13 * expected.norm().max(1.0));
        }
    }

    #[test]
    fn panel_updates_match_scalar_reference() {
        // n=64 exercises more than one panel. Bounded integer generation is
        // independent of RNG libraries; diagonal 2x2 blocks improve conditioning.
        let n = 64;
        let mut input = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..j {
                let value = if i % 2 == 0 && j == i + 1 {
                    8.0
                } else {
                    ((i * 17 + j * 31) % 23) as f64 / 23.0 - 0.5
                };
                input[i + j * n] = value;
                input[j + i * n] = -value;
            }
        }
        let mut reference = input.clone();
        let expected = crate::pfaffian_ltl_real(&mut crate::SqMat::new(&mut reference, n));
        let value = RealPfaffianWorkspace::new(n).compute(&input).unwrap();
        // Different panel summation order over 32 elimination steps.
        assert!((value - expected).abs() <= 1e-12 * expected.abs());
    }

    #[test]
    fn upper_rebuild_pivots_without_conjugating_and_preserves_failed_input() {
        // Pairing (0,2) and (1,3) forces a pivot and one permutation sign.
        // The imaginary parts distinguish skew from Hermitian completion.
        for n in [4, 6] {
            let mut real_ws = RealPfaffianInverseWorkspace::new(n);
            let mut complex_ws = ComplexPfaffianInverseWorkspace::new(n);
            let mut real_lower = vec![f64::NAN; n * n];
            let mut real_inv = real_lower.clone();
            let mut lower = vec![Complex64::new(f64::NAN, 1.0); n * n];
            let mut inv = lower.clone();
            let mut input = vec![Complex64::ZERO; n * n];
            for j in 0..n {
                for i in j..n {
                    input[i + j * n] = Complex64::new(11.0 + i as f64, -3.0);
                }
            }
            let edges = [
                (0, 2, Complex64::new(2., 1.)),
                (1, 3, Complex64::new(3., -1.)),
                (4, 5, Complex64::new(-4., 2.)),
            ];
            let mut expected = -Complex64::ONE;
            let mut expected_real = -1.;
            for &(i, j, value) in &edges[..n / 2] {
                input[i + j * n] = value;
                expected *= value;
                expected_real *= value.re;
            }
            let mut real: Vec<_> = input.iter().map(|z| z.re).collect();
            let mut complex = input.clone();
            let pf = real_ws
                .rebuild_upper::<true>(&mut real, &mut real_lower, &mut real_inv, |_| true)
                .unwrap();
            let zpf = complex_ws
                .rebuild_upper::<true>(&mut complex, &mut lower, &mut inv, |_| true)
                .unwrap();
            // At most three independent complex pivots and reciprocals.
            assert!((pf - expected_real).abs() <= 1e-14 * expected_real.abs());
            assert!((zpf - expected).norm() <= 1e-14 * expected.norm());
            for &(i, j, value) in &edges[..n / 2] {
                assert!((real[i + j * n] * value.re - 1.).abs() < 1e-14);
                assert!((complex[i + j * n] * value - Complex64::ONE).norm() < 1e-14);
            }
            for bad in [0., f64::INFINITY] {
                input[2 * n] = Complex64::new(bad, 0.);
                let original: Vec<_> = input.iter().map(|z| z.re).collect();
                real.copy_from_slice(&original);
                complex.copy_from_slice(&input);
                assert!(real_ws
                    .rebuild_upper::<true>(&mut real, &mut real_lower, &mut real_inv, |_| true)
                    .is_err());
                assert!(complex_ws
                    .rebuild_upper::<true>(&mut complex, &mut lower, &mut inv, |_| true)
                    .is_err());
                assert_eq!(real, original);
                assert_eq!(complex, input);
            }
        }
    }

    #[test]
    fn upper_triangle_gives_pf_and_negated_inverse() {
        // U defined by its strict upper triangle; the lower half holds unrelated values that
        // must be ignored. Lower-mode on the full skew U is the independent reference.
        for n in [2, 4, 6, 26] {
            let (mut skew, mut upper) = (vec![0.0; n * n], vec![0.0; n * n]);
            for j in 0..n {
                for i in 0..j {
                    let value = if i % 2 == 0 && j == i + 1 {
                        8.0
                    } else {
                        ((i * 17 + j * 31) % 23) as f64 / 23.0 - 0.5
                    };
                    skew[i + j * n] = value;
                    skew[j + i * n] = -value;
                    upper[i + j * n] = value;
                    upper[j + i * n] = 1.0e3 + (i + j) as f64;
                }
            }
            let mut ws = RealPfaffianInverseWorkspace::new(n);
            let (mut inv, mut inv_upper) = (vec![0.0; n * n], vec![0.0; n * n]);
            let pf = ws.compute(&skew, &mut inv).unwrap();
            let pf_upper = ws
                .rebuild_upper::<true>(&mut upper, &mut skew, &mut inv_upper, |_| true)
                .unwrap();
            // Both inputs describe the same skew matrix.
            assert!((pf_upper - pf).abs() <= 1e-13 * pf.abs(), "n={n}");
            for (u, l) in upper.iter().zip(&inv) {
                assert!((u + l).abs() <= 1e-12 * l.abs().max(1.0), "n={n}");
            }
        }
    }
}
