//! Binary diagonal scaling for a failed skew factorization.
//!
//! A full rank-two update may need an entry larger than the output type
//! even when both Pf(A) and A⁻¹ are representable. Try this transformation
//! only after a numerical failure. Successful ordinary solves keep their
//! original pivot order and rounding.

use num_complex::Complex64;

/// Scalars supported by the skew range retry.
pub trait ScaleScalar:
    Copy + Default + std::ops::Neg<Output = Self> + std::ops::Mul<f64, Output = Self>
{
    /// Real and imaginary components, with a zero imaginary part for real matrices.
    #[doc(hidden)]
    fn scale_components(self) -> [f64; 2];

    /// A component of a finite result lies in the largest binary exponent.
    /// This only selects candidates for an exact check, never rejects one.
    #[inline]
    fn has_top_exponent(self) -> bool {
        let [re, im] = self.scale_components();
        re.abs() > f64::MAX / 2. || im.abs() > f64::MAX / 2.
    }
}

impl ScaleScalar for f64 {
    fn scale_components(self) -> [f64; 2] {
        [self, 0.]
    }
}

impl ScaleScalar for Complex64 {
    fn scale_components(self) -> [f64; 2] {
        [self.re, self.im]
    }
}

/// Prove overflow of a near-limit Pfaffian using only forced pairs.
///
/// A row with one nonzero fixes its partner in every perfect matching.
/// If eliminating such pairs exhausts the matrix, the Pfaffian is their
/// product up to sign. For purely real or imaginary pairs the sum of the
/// binary exponents gives an exact lower bound on one component. Never
/// infer overflow from a rounded result alone. A false result is inconclusive.
///
/// Use on a [top-exponent](ScaleScalar::has_top_exponent) or nonfinite
/// result only. The accessor reads
/// strict upper entries `(i,j)` with `i < j`, ignoring sign.
#[cold]
pub fn forced_pair_overflow<T: ScaleScalar>(n: usize, upper: impl Fn(usize, usize) -> T) -> bool {
    let edge = |i: usize, j: usize| upper(i.min(j), i.max(j)).scale_components();
    let mut degree = vec![0usize; n];
    let mut large = false;
    for j in 0..n {
        for i in 0..j {
            let [re, im] = edge(i, j);
            if !re.is_finite() || !im.is_finite() {
                return false;
            }
            if re != 0. || im != 0. {
                degree[i] += 1;
                degree[j] += 1;
                large |= re.abs().max(im.abs()) >= f64::MAX / 4.;
            }
        }
    }
    if !large || !n.is_multiple_of(2) {
        return false;
    }
    let mut exponent = 0i64;
    for _ in 0..n / 2 {
        let Some(i) = degree.iter().position(|&d| d == 1) else {
            return false;
        };
        let Some(j) = (0..n).find(|&j| i != j && degree[j] != 0 && edge(i, j) != [0., 0.]) else {
            return false;
        };
        let [re, im] = edge(i, j);
        let x = re.abs().max(im.abs());
        if (re != 0. && im != 0.) || !x.is_normal() {
            return false;
        }
        exponent += (x.to_bits() >> 52) as i64 - 1023;
        degree[i] = 0;
        degree[j] = 0;
        // i had no other neighbor. Remove the edges incident to j.
        for (k, d) in degree.iter_mut().enumerate() {
            if *d > 0 && edge(j, k) != [0., 0.] {
                *d -= 1;
            }
        }
    }
    exponent >= 1024
}

// A single nonzero Aij forces row j of the inverse to vanish off i.
fn inverse_support<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
) -> Option<Vec<Option<usize>>> {
    let mut only_column = vec![None; n];
    for i in 0..n {
        let mut neighbors =
            (0..n).filter(|&j| i != j && upper(i.min(j), i.max(j)).scale_components() != [0., 0.]);
        let j = neighbors.next()?;
        if neighbors.next().is_none() {
            if only_column[j].is_some() {
                // Two rows supported on the same single column are dependent.
                return None;
            }
            only_column[j] = Some(i);
        }
    }
    Some(only_column)
}

fn clear_forced_zeros<T: ScaleScalar>(only_column: &[Option<usize>], inv: &mut [T]) -> bool {
    if !inv
        .iter()
        .all(|x| x.scale_components().into_iter().all(f64::is_finite))
    {
        return false;
    }
    let n = only_column.len();
    for (i, &allowed) in only_column.iter().enumerate() {
        let Some(k) = allowed else { continue };
        // If row k has only Aki, (AB)kj = Aki Bij = 0 for j ≠ k.
        // Skew symmetry forces the transposed zero too. Even a tiny
        // roundoff here can yield an enormous residual (#1451).
        for j in 0..n {
            if j != k {
                inv[i + j * n] = T::default();
                inv[j + i * n] = T::default();
            }
        }
    }
    true
}

/// Restore exact zeros in a finite, compact column-major inverse for
/// a [top-exponent](ScaleScalar::has_top_exponent) Pfaffian. Skip the
/// correction unless the strict upper input contains a large component.
/// Return false for malformed shapes, nonfinite input or failed correction.
#[cold]
pub fn restore_forced_zeros<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
    inverse: &mut [T],
) -> bool {
    if n < 2 || !n.is_multiple_of(2) || n.checked_mul(n).is_none_or(|len| len > inverse.len()) {
        return false;
    }
    let mut large = false;
    for j in 0..n {
        for i in 0..j {
            let [re, im] = upper(i, j).scale_components();
            if !re.is_finite() || !im.is_finite() {
                return false;
            }
            large |= re.abs().max(im.abs()) >= f64::MAX / 4.;
        }
    }
    let inverse = &mut inverse[..n * n];
    if !large {
        return inverse
            .iter()
            .all(|x| x.scale_components().into_iter().all(f64::is_finite));
    }
    inverse_support(n, upper).is_some_and(|only| clear_forced_zeros(&only, inverse))
}

/// Per-row factors of a diagonal congruence C = D A D.
///
/// Only rows with a large strict upper entry are halved. A uniform matrix
/// rescaling could overflow a large inverse entry on unrelated rows.
pub struct SkewScale {
    factors: Vec<f64>,
    only_column: Vec<Option<usize>>,
}

impl SkewScale {
    /// Inspect the strict upper triangle of a compact column-major matrix.
    /// Skip malformed or nonfinite input, empty or dependent singleton
    /// rows, and entries well below the range of overflow in a rank-two sum.
    #[cold]
    pub fn from_upper<T: ScaleScalar>(a: &[T], n: usize) -> Option<Self> {
        if n < 2 || !n.is_multiple_of(2) {
            return None;
        }
        let a = a.get(..n.checked_mul(n)?)?;
        let mut factors = None;
        for (j, col) in a.chunks_exact(n).enumerate() {
            for (i, &x) in col[..j].iter().enumerate() {
                let [re, im] = x.scale_components();
                if !re.is_finite() || !im.is_finite() {
                    return None;
                }
                // Each large entry gets at least one bit of headroom.
                // Halve its row only: shrinking both endpoints can
                // unnecessarily push inverse components below range.
                if re.abs().max(im.abs()) >= f64::MAX / 4. {
                    let d = factors.get_or_insert_with(|| vec![1.; n]);
                    d[i] = 0.5;
                }
            }
        }
        let factors = factors?;
        let only_column = inverse_support(n, |i, j| a[i + j * n])?;
        Some(Self {
            factors,
            only_column,
        })
    }

    /// Form both triangles of C from the strict upper entries of A.
    /// Discard the work buffer on failure, including if a binary shift
    /// would discard significant bits of an input component.
    #[cold]
    pub fn apply_upper<T: ScaleScalar>(&self, a: &mut [T]) -> bool {
        let n = self.factors.len();
        if a.len() < n * n {
            return false;
        }
        for (j, &dj) in self.factors.iter().enumerate() {
            a[j + n * j] = T::default();
            for (i, &di) in self.factors[..j].iter().enumerate() {
                let x = a[i + n * j];
                let factor = di * dj;
                let y = x * factor;
                // Exact reversibility of a power-of-two shift, including
                // subnormal inputs. No approximate comparison suffices.
                if !y.scale_components().into_iter().all(f64::is_finite)
                    || (y * (1. / factor)).scale_components() != x.scale_components()
                {
                    return false;
                }
                a[i + n * j] = y;
                a[j + n * i] = -y;
            }
        }
        true
    }

    /// Restore Pf(A) = Pf(C) / det(D) even if the inverse overflowed.
    /// Reject a zero or nonfinite result.
    #[cold]
    pub fn restore_pfaffian<T: ScaleScalar>(&self, mut pf: T) -> Option<T> {
        // Accumulate on the value so 1/det(D) need not itself fit.
        for &d in &self.factors {
            if d < 1. {
                pf = pf * 2.;
            }
        }
        let parts = pf.scale_components();
        if parts == [0., 0.] || !parts.into_iter().all(f64::is_finite) {
            return None;
        }
        Some(pf)
    }

    /// Restore Pf(A) = Pf(C) / det(D) and A⁻¹ = D C⁻¹ D in place.
    /// An inverse carrying the sampler's minus sign keeps that sign.
    /// Restore exact structural zeros before the range check. Discard
    /// the work buffer on failure. Reject a zero or nonfinite Pfaffian,
    /// a nonfinite inverse or loss of any other nonzero component.
    #[cold]
    pub fn restore<T: ScaleScalar>(&self, pf: T, inv: &mut [T]) -> Option<T> {
        let n = self.factors.len();
        let inv = inv.get_mut(..n * n)?;
        let pf = self.restore_pfaffian(pf)?;
        if !clear_forced_zeros(&self.only_column, inv) {
            return None;
        }
        for (col, &dj) in inv.chunks_exact_mut(n).zip(&self.factors) {
            for (x, &di) in col.iter_mut().zip(&self.factors) {
                let before = x.scale_components();
                let y = *x * (di * dj);
                let after = y.scale_components();
                if before
                    .into_iter()
                    .zip(after)
                    .any(|(a, b)| !b.is_finite() || (a != 0. && b == 0.))
                {
                    return None;
                }
                *x = y;
            }
        }
        Some(pf)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        forced_pair_overflow, restore_forced_zeros, Complex64 as C, ScaleScalar, SkewScale,
    };

    #[test]
    fn only_reject_provable_overflow_of_a_forced_product() {
        let limit = 2f64.powi(1022);
        let overflow = |x, y, z| {
            forced_pair_overflow(4, |i, j| match (i, j) {
                (0, 1) => x,
                (0, 2) => C::new(f64::MAX, 0.),
                (1, 3) => z,
                (2, 3) => y,
                _ => C::ZERO,
            })
        };
        for phase in [C::ONE, -C::ONE, C::I, -C::I] {
            assert!((phase * f64::MAX).has_top_exponent());
            assert!(overflow(phase * limit, C::I * 4., C::ZERO));
            assert!(!overflow(phase * limit.next_down(), C::I * 4., C::ZERO));
            // The competing matching can cancel the apparently large term.
            assert!(!overflow(phase * limit, C::I * 4., phase * C::I));
        }
        assert!(!overflow(C::new(limit, limit), C::I * 4., C::ZERO));
        assert!(!overflow(C::new(limit, 0.), C::ZERO, C::ZERO));
    }

    #[test]
    fn upper_input_only_and_unrelated_rows_keep_their_range() {
        let h = f64::MAX / 2.;
        let mut a = [f64::NAN; 17];
        for (i, j, x) in [
            (0, 1, h),
            (0, 2, 4.),
            (1, 2, 0.),
            (0, 3, 0.),
            (1, 3, 0.),
            (2, 3, 1.),
        ] {
            a[i + j * 4] = x;
        }
        let scale = SkewScale::from_upper(&a, 4).unwrap();
        assert!(scale.apply_upper(&mut a));
        assert!((a[4] / h - 0.5).abs() <= f64::EPSILON);
        assert!((a[8] - 2.).abs() <= f64::EPSILON);
        assert!((a[2] + 2.).abs() <= f64::EPSILON);
        assert!((a[14] - 1.).abs() <= f64::EPSILON);
        a[14] = h;
        let pf = scale.restore(0.5, &mut a).unwrap();
        assert!((pf - 1.).abs() <= f64::EPSILON);
        assert!((a[14] / h - 1.).abs() <= f64::EPSILON);
        assert!(a[16].is_nan());
    }

    #[test]
    fn a_forced_zero_never_hides_nonfinite_output_or_dependent_rows() {
        let mut a = [0.; 16];
        a[4] = f64::MAX;
        a[8] = f64::MAX;
        a[12] = 1.;
        // Rows 1, 2 and 3 all have only column 0.
        assert!(SkewScale::from_upper(&a, 4).is_none());
        a[14] = 4.;
        let scale = SkewScale::from_upper(&a, 4).unwrap();
        let mut b = [0.; 16];
        b[8] = f64::INFINITY;
        assert!(scale.restore(1., &mut b).is_none());
        assert!((scale.restore_pfaffian(1.).unwrap() - 2.).abs() <= 2. * f64::EPSILON);
        assert!(!restore_forced_zeros(4, |i, j| a[i + j * 4], &mut b));
        b[8] = f64::EPSILON;
        assert!(restore_forced_zeros(4, |i, j| a[i + j * 4], &mut b));
        assert!(b[8] == 0.);
        b[8] = f64::from_bits(1);
        b[2] = -b[8];
        assert!(scale.restore(1., &mut b).is_some());
        assert!(b[8] == 0. && b[2] == 0.);
    }

    #[test]
    fn reject_loss_of_either_component_and_unrepresentable_results() {
        let tiny = f64::from_bits(1);
        let mut a = [C::ZERO; 4];
        assert!(SkewScale::from_upper(&a, 2).is_none());
        a[2] = C::new(f64::MAX, f64::INFINITY);
        assert!(SkewScale::from_upper(&a, 2).is_none());
        a[2].im = tiny;
        let scale = SkewScale::from_upper(&a, 2).unwrap();
        assert!(!scale.apply_upper(&mut a));
        a[2].im = 5. * tiny;
        assert!(!scale.apply_upper(&mut a));
        a[2].im = 2. * tiny;
        assert!(scale.apply_upper(&mut a));
        assert!(scale.restore(C::ONE, &mut a).is_none());
        a.fill(C::ZERO);
        assert!(scale.restore(C::new(0., f64::MAX), &mut a).is_none());
        assert!(scale.restore(C::ZERO, &mut a).is_none());
        a[1].im = f64::NAN;
        assert!(scale.restore(C::ONE, &mut a).is_none());
    }
}
