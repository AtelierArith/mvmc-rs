//! Exact inverse zeros and binary scaling for skew factorizations.
//!
//! A full rank-two update may need an entry larger than the output type
//! even when both Pf(A) and A⁻¹ are representable. The growth retry
//! follows a numerical failure. A tiny panel multiplier can instead
//! leave a finite but inaccurate result. Balance only extreme rows
//! at risk and keep ordinary solves in their original arithmetic order.

use num_complex::Complex64;

mod balance;
mod cofactor;
mod neighbors;
mod product;
mod separator;
mod tridiagonal;
pub use balance::BridgeScale;
use neighbors::NeighborSupport;
pub(crate) use product::PivotScale;
pub use product::{recover_tridiagonal_product, PivotProducts};
#[cfg(feature = "faer-backend")]
pub(crate) use tridiagonal::extreme;
pub(crate) use tridiagonal::{repair_step, tiny_factor};
pub use tridiagonal::{repair_tridiagonal_row, RankUpdate};

/// Scalars supported by the skew range retry.
pub trait ScaleScalar:
    Copy + Default + std::ops::Neg<Output = Self> + std::ops::Mul<f64, Output = Self>
{
    /// Real and imaginary components, with a zero imaginary part for real matrices.
    #[doc(hidden)]
    fn scale_components(self) -> [f64; 2];

    /// Restore a scalar from independently scaled components.
    #[doc(hidden)]
    fn from_parts(re: f64, im: f64) -> Self;

    /// Clear a forced zero, preserving either sign of any already-zero component.
    #[doc(hidden)]
    fn clear_roundoff(&mut self);

    /// Only a small, finite, nonzero pivot can amplify a lost product.
    #[inline]
    fn can_amplify(self) -> bool {
        let [x, y] = self.scale_components();
        x.abs() < 1. && y.abs() < 1. && (x != 0. || y != 0.)
    }

    /// Division by a signed real or imaginary unit can only permute
    /// components and their signs. It cannot recover an overflow.
    #[inline]
    fn is_axis_unit(self) -> bool {
        let [x, y] = self.scale_components();
        (x.abs() == 1. && y == 0.) || (x == 0. && y.abs() == 1.)
    }

    /// A component of a finite result lies in the largest binary exponent.
    /// This only selects candidates for an exact check, never rejects one.
    #[inline]
    fn has_top_exponent(self) -> bool {
        let [re, im] = self.scale_components();
        re.abs() > f64::MAX / 2. || im.abs() > f64::MAX / 2.
    }

    /// Two mixed factors below 2^511 cannot produce a real term at
    /// the overflow boundary, or a sum in the largest binary exponent.
    #[inline]
    fn large_product_factor(self) -> bool {
        const LARGE: f64 = f64::from_bits((1023 + 511) << 52);
        let [re, im] = self.scale_components();
        (re.abs() >= LARGE || im.abs() >= LARGE) && re != 0. && im != 0.
    }
}

impl ScaleScalar for f64 {
    #[inline]
    fn scale_components(self) -> [f64; 2] {
        [self, 0.]
    }

    #[inline]
    fn from_parts(re: f64, _: f64) -> Self {
        re
    }

    #[inline]
    fn clear_roundoff(&mut self) {
        if *self != 0. {
            *self = 0.;
        }
    }
}

impl ScaleScalar for Complex64 {
    #[inline]
    fn scale_components(self) -> [f64; 2] {
        [self.re, self.im]
    }

    #[inline]
    fn from_parts(re: f64, im: f64) -> Self {
        Self::new(re, im)
    }

    #[inline]
    fn clear_roundoff(&mut self) {
        self.re.clear_roundoff();
        self.im.clear_roundoff();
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
    let mut exponent = 0i64;
    visit_forced_pairs(n, upper, true, |value, _, _| {
        let [re, im] = value.scale_components();
        let x = re.abs().max(im.abs());
        if (re != 0. && im != 0.) || !x.is_normal() {
            return false;
        }
        exponent += (x.to_bits() >> 52) as i64 - 1023;
        true
    }) && exponent >= 1024
}

// A successful visit proves that the matching is unique. Supply each
// strict upper entry, its permutation parity, and whether it ends the
// product. An unfinished visit proves nothing about the Pfaffian.
#[cold]
pub(crate) fn visit_forced_pairs<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
    require_large: bool,
    mut visit: impl FnMut(T, bool, bool) -> bool,
) -> bool {
    visit_forced_edges(n, upper, require_large, |x, odd, last, _, _| {
        visit(x, odd, last)
    })
}

fn visit_forced_edges<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
    require_large: bool,
    mut visit: impl FnMut(T, bool, bool, usize, usize) -> bool,
) -> bool {
    let edge = |i: usize, j: usize| upper(i.min(j), i.max(j));
    let mut degree = vec![0usize; n];
    let mut large = false;
    for j in 0..n {
        for i in 0..j {
            let [re, im] = edge(i, j).scale_components();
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
    if (require_large && !large) || !n.is_multiple_of(2) {
        return false;
    }
    for k in 0..n / 2 {
        let Some(i) = degree.iter().position(|&d| d == 1) else {
            return false;
        };
        let Some(j) =
            (0..n).find(|&j| i != j && degree[j] != 0 && edge(i, j).scale_components() != [0., 0.])
        else {
            return false;
        };
        // Bring the two endpoints together in the remaining order.
        let crossings = degree[i.min(j) + 1..i.max(j)]
            .iter()
            .filter(|&&d| d != 0)
            .count();
        if !visit(edge(i, j), crossings % 2 != 0, k + 1 == n / 2, i, j) {
            return false;
        }
        degree[i] = 0;
        degree[j] = 0;
        // i had no other neighbor. Remove the edges incident to j.
        for (k, d) in degree.iter_mut().enumerate() {
            if *d > 0 && edge(j, k).scale_components() != [0., 0.] {
                *d -= 1;
            }
        }
    }
    true
}

// Stop at the second nonzero. A dense plane takes at most 2n upper reads.
#[inline]
pub(crate) fn visit_singletons<T: ScaleScalar>(
    n: usize,
    mut upper: impl FnMut(usize, usize) -> T,
    mut visit: impl FnMut(usize, usize, [f64; 2]) -> bool,
) -> bool {
    if n < 2 || !n.is_multiple_of(2) || n.checked_mul(n).is_none() {
        return false;
    }
    // Reuse each adjacent edge as the next row's first candidate.
    // Only the endpoints of a dense matrix or chain need more reads.
    let mut left = [0., 0.];
    'rows: for i in 0..n {
        let mut edge = left;
        let mut first = if left != [0., 0.] { i - 1 } else { n };
        left = if i + 1 < n {
            upper(i, i + 1).scale_components()
        } else {
            [0., 0.]
        };
        if left != [0., 0.] {
            if first != n {
                continue;
            }
            first = i + 1;
            edge = left;
        }
        for j in 0..i.saturating_sub(1) {
            let value = upper(j, i).scale_components();
            if value != [0., 0.] {
                if first != n {
                    continue 'rows;
                }
                first = j;
                edge = value;
            }
        }
        for j in i + 2..n {
            let value = upper(i, j).scale_components();
            if value != [0., 0.] {
                if first != n {
                    continue 'rows;
                }
                first = j;
                edge = value;
            }
        }
        if first == n || !visit(first, i, edge) {
            return false;
        }
    }
    true
}

// (AB)ii = 1 forces B[first,i] = 1/A[i,first]. A rounded norm can
// make colmat report MAX on a true overflow (#1458). Delay rejection
// until publishing the inverse so a scaled retry can still recover Pf(A).
#[inline]
fn reciprocal_overflows([re, im]: [f64; 2]) -> bool {
    re.is_subnormal()
        && im.is_subnormal()
        && !crate::julia_complex::reciprocal(Complex64::new(re, im)).is_finite()
}

#[inline]
fn restore_row<T: ScaleScalar>(inverse: &mut [T], n: usize, i: usize, k: usize) {
    // If row k has only Aki, (AB)kj = Aki Bij = 0 for j ≠ k.
    // Skew symmetry forces the transposed zero too. Even a tiny
    // roundoff here can yield an enormous residual (#1454).
    for j in 0..n {
        if j != k {
            inverse[i + j * n].clear_roundoff();
            inverse[j + i * n].clear_roundoff();
        }
    }
}

/// Exact inverse zeros and signed units implied by a skew matrix.
///
/// Capture the strict upper pattern before an in-place solve. Apply the
/// constraints only after the solver's own failure and finite-result checks.
pub struct InverseSupport {
    n: usize,
    overflow: bool,
    // An empty vector means no off-diagonal corrections. Otherwise n marks free rows.
    only_column: Vec<usize>,
    links: Option<Box<crate::ltl::CoupledMinors>>,
    neighbors: NeighborSupport,
}

impl InverseSupport {
    /// Read at most two neighbors per row on dense inputs. A sparse
    /// complex cancellation may also need exact two-neighbor constraints.
    /// Return None for malformed dimensions, an empty row,
    /// or two singleton rows supported on the same column. The solver
    /// remains responsible for checking input finiteness and diagnosing
    /// singularity.
    #[inline]
    pub fn from_upper<T: ScaleScalar>(n: usize, upper: impl Fn(usize, usize) -> T) -> Option<Self> {
        let mut only_column = Vec::new();
        let mut overflow = false;
        let neighbors = NeighborSupport::visit(n, &upper, |j, i, edge| {
            overflow |= reciprocal_overflows(edge);
            if n == 2 {
                return true;
            }
            if only_column.is_empty() {
                only_column.resize(n, n);
            }
            if only_column[j] != n {
                return false;
            }
            only_column[j] = i;
            true
        })?;
        let links = if n == 6 && only_column.get(5).is_some_and(|&i| i < 6) {
            crate::ltl::CoupledMinors::from_upper(upper).map(Box::new)
        } else {
            None
        };
        Some(Self {
            links,
            n,
            overflow: overflow || neighbors.overflow,
            only_column,
            neighbors,
        })
    }

    /// Return an exact Pfaffian if a forced minor proves that the
    /// inverse overflows. A rounded zero pivot cannot prove singularity.
    pub fn overflowing_inverse_pfaffian(&self) -> Option<Complex64> {
        self.neighbors.overflow_pf
    }

    /// Restore both triangles of a compact column-major inverse whose
    /// components the caller has **already** checked for finiteness.
    /// Return false for a short destination or an overflowing forced
    /// reciprocal with two subnormal components. Either sign of the
    /// inverse is supported and trailing padding is untouched.
    #[inline]
    pub fn restore_finite<T: ScaleScalar>(&self, inverse: &mut [T]) -> bool {
        self.restore_signed(inverse, None)
    }

    /// Apply the original input's constraints to the sampler's -A⁻¹.
    pub fn restore_sampler_inverse<T: ScaleScalar>(&self, inverse: &mut [T]) -> bool {
        self.restore_signed(inverse, Some(true))
    }

    fn restore_signed<T: ScaleScalar>(&self, inverse: &mut [T], negative: Option<bool>) -> bool {
        let n = self.n;
        if self.overflow || inverse.len() < n * n {
            return false;
        }
        if n == 2 {
            inverse[0].clear_roundoff();
            inverse[3].clear_roundoff();
        }
        for (i, &k) in self.only_column.iter().enumerate() {
            if k != n {
                restore_row(inverse, n, i, k);
            }
        }
        self.neighbors.restore(n, inverse, negative);
        if let (Some(negative), Some(links)) = (negative, &self.links) {
            links.restore_links(inverse, negative);
        }
        true
    }

    /// Validate the inverse before removing any structural zeros.
    pub fn restore<T: ScaleScalar>(&self, inverse: &mut [T]) -> bool {
        let Some(plane) = inverse.get_mut(..self.n * self.n) else {
            return false;
        };
        plane
            .iter()
            .all(|x| x.scale_components().into_iter().all(f64::is_finite))
            && self.restore_finite(plane)
    }

    /// Apply the constraints of an available strict upper input after
    /// checking every inverse component for finiteness in the solver.
    /// Discard the work buffer on failure.
    #[inline]
    pub fn restore_finite_from_upper<T: ScaleScalar>(
        n: usize,
        upper: impl Fn(usize, usize) -> T,
        inverse: &mut [T],
        negative: bool,
    ) -> bool {
        if n == 6 || n > u128::BITS as usize {
            return Self::from_upper(n, upper)
                .is_some_and(|s| s.restore_signed(inverse, Some(negative)));
        }
        if inverse.len() < n * n {
            return false;
        }
        // Mark dependent singleton columns in one machine-independent
        // bitset. No storage for the individual rows is needed here.
        let mut seen = 0u128;
        let neighbors = NeighborSupport::visit(n, upper, |j, i, edge| {
            let bit = 1u128 << j;
            if seen & bit != 0 || reciprocal_overflows(edge) {
                return false;
            }
            seen |= bit;
            restore_row(inverse, n, j, i);
            true
        });
        if let Some(proof) = neighbors.filter(|s| !s.overflow) {
            proof.restore(n, inverse, Some(negative));
            true
        } else {
            false
        }
    }
}

/// Restore exact zeros of a successful solve using its original strict
/// upper triangle. Reject a nonfinite inverse before changing either half.
/// Discard the work buffer on failure.
pub fn restore_forced_zeros<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
    inverse: &mut [T],
) -> bool {
    let Some(plane) = n.checked_mul(n).and_then(|len| inverse.get_mut(..len)) else {
        return false;
    };
    plane
        .iter()
        .all(|x| x.scale_components().into_iter().all(f64::is_finite))
        && InverseSupport::restore_finite_from_upper(n, upper, plane, false)
}

// A power-of-two shift must be exactly reversible even for
// subnormal inputs and when only one complex component is tiny.
fn exact_shift<T: ScaleScalar>(x: T, factor: f64) -> Option<T> {
    let y = x * factor;
    (y.scale_components().into_iter().all(f64::is_finite)
        && (y * (1. / factor)).scale_components() == x.scale_components())
    .then_some(y)
}

/// Per-row factors of a diagonal congruence C = D A D.
///
/// The overflow retry halves only rows with a large strict upper entry.
/// A separate balanced solve can also raise tiny rows before elimination.
pub struct SkewScale {
    balanced: bool,
    factors: Vec<f64>,
    support: InverseSupport,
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
        let mut support = InverseSupport::from_upper(n, |i, j| a[i + j * n])?;
        support.neighbors.retain_unscaled_units(&factors);
        Some(Self {
            balanced: false,
            factors,
            support,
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
                let Some(y) = exact_shift(a[i + n * j], di * dj) else {
                    return false;
                };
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
        // Balanced scales have det(D) = 1. For overflow recovery
        // accumulate on the value so 1/det(D) need not itself fit.
        if !self.balanced {
            for &d in &self.factors {
                if d < 1. {
                    pf = pf * 2.;
                }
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
    /// or a nonfinite inverse. Overflow recovery must preserve every
    /// other nonzero lane. A balanced solve can round an unrepresentable
    /// final component to signed zero after recovering its dependents.
    #[cold]
    pub fn restore<T: ScaleScalar>(&self, pf: T, inv: &mut [T]) -> Option<T> {
        self.restore_checked(pf, inv, None, None)
    }

    #[cold]
    fn restore_checked<T: ScaleScalar>(
        &self,
        pf: T,
        inv: &mut [T],
        original: Option<&[T]>,
        path: Option<&cofactor::SparsePath>,
    ) -> Option<T> {
        let n = self.factors.len();
        let inv = inv.get_mut(..n * n)?;
        let pf = self.restore_pfaffian(pf)?;
        if !self.support.restore(inv) {
            return None;
        }
        for (j, (col, &dj)) in inv.chunks_exact_mut(n).zip(&self.factors).enumerate() {
            for (i, (x, &di)) in col.iter_mut().zip(&self.factors).enumerate() {
                let before = x.scale_components();
                // A unique large shift can make D[i]² overflow.
                // An exactly zero skew diagonal needs no rescaling.
                if i == j && before == [0., 0.] {
                    continue;
                }
                let factor = di * dj;
                let y = *x * factor;
                let after = y.scale_components();
                if before
                    .into_iter()
                    .zip(after)
                    .any(|(a, b)| !b.is_finite() || (!self.balanced && a != 0. && b == 0.))
                {
                    return None;
                }
                if let Some(previous) = original {
                    // A representable inverse entry can itself become
                    // subnormal or zero in C⁻¹. If the first solve's
                    // nonzero lane rounds to that value in C⁻¹, the
                    // retry may have lost information.
                    let old = previous[i + n * j].scale_components();
                    for lane in 0..2 {
                        let amplified = factor > 1.
                            && before[lane].abs() < f64::MIN_POSITIVE
                            && old[lane] != after[lane]
                            && old[lane] / factor == before[lane];
                        // A changed pivot order can also erase an
                        // intermediate product between two untouched
                        // rows. Keep a nonzero lane corroborated by
                        // the other triangle in the original solve unless
                        // the input proves it must round to zero.
                        let unscaled = di == 1.
                            && dj == 1.
                            && after[lane] == 0.
                            && old[lane] != 0.
                            && old[lane] == -previous[j + n * i].scale_components()[lane];
                        if (amplified || unscaled)
                            && (after != [0.; 2]
                                || !path.is_some_and(|proof| proof.rounds_to_zero(i, j)))
                        {
                            return None;
                        }
                    }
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
        forced_pair_overflow, restore_forced_zeros, Complex64 as C, InverseSupport, ScaleScalar,
        SkewScale,
    };

    #[test]
    fn dense_support_stops_after_two_entries_per_row_without_allocating() {
        for n in [2, 4, 128] {
            let reads = std::cell::Cell::new(0);
            let support = InverseSupport::from_upper(n, |i, j| {
                assert!(i < j && j < n);
                reads.set(reads.get() + 1);
                C::new(0., f64::from_bits(1))
            })
            .unwrap();
            assert!(reads.get() <= 2 * n);
            assert_eq!(support.only_column.capacity(), 0);
        }
    }

    #[test]
    fn ordinary_complex_support_needs_no_third_neighbor_scan() {
        let n = 64;
        for chain in [false, true] {
            let reads = std::cell::Cell::new(0);
            let support = InverseSupport::from_upper(n, |i, j| {
                reads.set(reads.get() + 1);
                if i + 1 == j {
                    C::ONE
                } else if chain {
                    C::ZERO
                } else {
                    C::new(5., 19.)
                }
            });
            assert!(support.is_some());
            assert!(reads.get() <= if chain { 3 * n } else { 2 * n });
        }
        // A tridiagonal chain can contain both complex and axial
        // entries. One extra diagonal scan rules out a hidden quartet.
        let reads = std::cell::Cell::new(0);
        let support = InverseSupport::from_upper(n, |i, j| {
            reads.set(reads.get() + 1);
            if i + 1 != j {
                C::ZERO
            } else if i % 2 == 0 {
                C::ONE
            } else {
                C::new(5., 19.)
            }
        });
        assert!(support.is_some());
        assert!(reads.get() <= 4 * n);
    }

    #[test]
    fn even_a_subnormal_third_neighbor_invalidates_the_zero_minor() {
        let tiny = f64::from_bits(1);
        for third in [0., tiny] {
            // B12 = -A03/Pf. Even when A03 is nonzero, the attached
            // tail still triggers inspection of all the candidates.
            let upper = |i, j| match (i, j) {
                (0, 3) => C::from(third),
                (0, 1) => C::new(5., 19.),
                _ if j < 4 || j == i + 1 => C::ONE,
                _ => C::ZERO,
            };
            let mut a = [C::new(-0., tiny); 36];
            let mut b = a;
            assert!(InverseSupport::from_upper(6, upper)
                .unwrap()
                .restore(&mut a));
            assert!(restore_forced_zeros(6, upper, &mut b));
            for inv in [a, b] {
                for index in [8, 13] {
                    assert!(inv[index].re.is_sign_negative());
                    assert_eq!(inv[index].im, third);
                }
            }
        }
    }

    #[test]
    fn a_full_first_superdiagonal_can_hide_a_zero_minor() {
        let tiny = f64::from_bits(1);
        for third in [0., tiny] {
            // The first superdiagonal supplies two neighbors for row 1
            // without visiting A13. B02 is zero precisely when A13 is.
            let upper = |i, j| match (i, j) {
                (1, 3) => C::from(third),
                (0, 1) => C::new(5., 19.),
                _ => C::ONE,
            };
            let mut a = [C::new(-0., tiny); 16];
            let mut b = a;
            assert!(InverseSupport::from_upper(4, upper)
                .unwrap()
                .restore(&mut a));
            assert!(restore_forced_zeros(4, upper, &mut b));
            for inv in [a, b] {
                for index in [2, 8] {
                    assert!(inv[index].re.is_sign_negative());
                    assert_eq!(inv[index].im, third);
                }
            }
        }
    }

    #[test]
    fn a_unit_in_one_triangle_needs_a_proof_in_the_current_scale() {
        // A01 and A23 are forced pairs. The correct B32 has magnitude
        // 1/A23. Supply only one correct triangle and test both sampler signs.
        for sign in [-1., 1.] {
            for (edge, d) in [(1., 1.), (1_f64.next_up(), 1.), (1., 2.)] {
                let upper = |i, j| match (i, j) {
                    (2, 3) => C::from(edge),
                    (4, 5) => C::new(5., 19.),
                    (3, 5) => C::ONE,
                    _ if j == i + 1 => C::ONE,
                    _ => C::ZERO,
                };
                let mut shifts = vec![1.; 6];
                shifts[2] = d;
                let (scale, _) = SkewScale::balanced(shifts, upper).unwrap();
                let mut inv = [C::ZERO; 36];
                inv[2 + 3 * 6] = C::from(-sign);
                let expected = C::from(sign / (edge * d));
                if !expected.is_axis_unit() {
                    inv[3 + 2 * 6] = expected;
                }
                assert!(scale.support.restore(&mut inv));
                // Both branches preserve an existing value by a copy/sign flip.
                assert_eq!(inv[3 + 2 * 6], expected);
            }
        }
    }

    #[test]
    fn zero_certificates_propagate_along_chains_across_word_boundaries() {
        let n = 130;
        let p = C::new(5., 19.);
        let q = C::new(1., 4.);
        let upper = |i, j| match (i, j) {
            (126, 127) => p,
            (127, 129) => p * q,
            (128, 129) => q + 2_f64.powi(-24),
            _ if j == i + 1 || (i, j) == (126, 128) => C::ONE,
            _ => C::ZERO,
        };
        // B[1,129] = 0. Each even interior row equates two odd
        // neighbors in this column. The even ones remain nonzero.
        let tiny = C::from(f64::from_bits(1));
        let mut inv = vec![tiny; n * n];
        assert!(restore_forced_zeros(n, upper, &mut inv));
        for i in 0..126 {
            let want = if i % 2 == 1 { C::ZERO } else { tiny };
            assert_eq!(inv[i + 129 * n], want);
            assert_eq!(inv[129 + i * n], want);
        }
    }

    #[test]
    fn a_chain_reads_each_adjacent_edge_once_and_only_scans_the_endpoints() {
        let n = 32;
        let reads = std::cell::Cell::new(0);
        let adjacent = std::cell::Cell::new(0);
        let support = InverseSupport::from_upper(n, |i, j| {
            assert!(i < j && j < n);
            reads.set(reads.get() + 1);
            if j == i + 1 {
                adjacent.set(adjacent.get() + 1);
                1.
            } else {
                0.
            }
        })
        .unwrap();
        assert_eq!(adjacent.get(), n - 1);
        assert!(reads.get() < 3 * n);
        assert_eq!(support.only_column[1], 0);
        assert_eq!(support.only_column[n - 2], n - 1);
    }

    #[test]
    fn preserve_existing_signed_zeros_and_reject_empty_or_dependent_support() {
        assert!(InverseSupport::from_upper(0, |_, _| 0.).is_none());
        let mut tiny = [-0., -1., 1., -0.];
        let support = InverseSupport::from_upper(2, |_, _| 1.).unwrap();
        assert!(support.restore_finite(&mut tiny));
        assert!(restore_forced_zeros(2, |_, _| 1., &mut tiny));
        assert!(tiny[0].is_sign_negative() && tiny[3].is_sign_negative());
        for n in [4, 128, 130] {
            let mut inverse = vec![C::new(-0., -0.); n * n];
            let paired = |i: usize, j| C::from(f64::from(i.is_multiple_of(2) && j == i + 1));
            assert!(restore_forced_zeros(n, paired, &mut inverse));
            assert!(inverse
                .iter()
                .all(|x| x.re.is_sign_negative() && x.im.is_sign_negative()));
            let dependent = |i, _| C::from(f64::from(i == 0));
            assert!(!restore_forced_zeros(n, dependent, &mut inverse));
        }
    }

    #[test]
    fn clear_only_the_nonzero_component_of_a_forced_complex_zero() {
        let upper = |i, j| C::from(f64::from(matches!((i, j), (0, 1) | (2, 3))));
        let mut inverse = [C::ZERO; 16];
        inverse[6] = C::new(-0., f64::EPSILON);
        inverse[9] = C::new(-f64::EPSILON, -0.);
        let mut saved = inverse;
        assert!(restore_forced_zeros(4, upper, &mut inverse));
        assert!(InverseSupport::from_upper(4, upper)
            .unwrap()
            .restore(&mut saved));
        for plane in [inverse, saved] {
            assert!(plane[6] == C::ZERO && plane[9] == C::ZERO);
            assert!(plane[6].re.is_sign_negative() && plane[6].im.is_sign_positive());
            assert!(plane[9].re.is_sign_positive() && plane[9].im.is_sign_negative());
        }
    }

    #[test]
    fn overflow_of_a_singleton_reciprocal_rejects_only_the_inverse() {
        let x = f64::MIN_POSITIVE / 4.;
        let z = C::new(x, x * 2_f64.powi(-27));
        // Separate tiny and near-limit blocks. A rank-two retry
        // can still recover Pf(A) when 1/z itself rounds to infinity.
        let mut a = [C::ZERO; 16];
        a[4] = z;
        a[14] = C::from(2_f64.powi(1023));
        let scale = SkewScale::from_upper(&a, 4).unwrap();
        let pf = z * (a[14].re / 2.);
        let expected = C::new(0.5, 2_f64.powi(-28));
        assert!((scale.restore_pfaffian(pf).unwrap() - expected).norm() <= f64::EPSILON);
        let mut finite = [C::ONE; 16];
        assert!(scale.restore(pf, &mut finite).is_none());
        assert!(!restore_forced_zeros(4, |i, j| a[i + j * 4], &mut finite));
        // The second neighbors remove the singleton proof. But the two
        // rows now share a pair of columns. Pf = -1/2 + i*2^-28, so
        // Re(B01) = 2^1024/(1 + 2^-54) still rounds to infinity.
        a[8] = C::ONE;
        a[13] = C::ONE;
        assert!(!restore_forced_zeros(4, |i, j| a[i + j * 4], &mut finite));
        // Increasing just one neighbor makes Pf = -3/2 + i*2^-28.
        // The same tiny entry and support now give a finite inverse.
        a[13] = C::from(2.);
        assert!(restore_forced_zeros(4, |i, j| a[i + j * 4], &mut finite));
    }

    #[test]
    fn direct_support_keeps_a_tiny_second_neighbor_and_checks_before_writing() {
        // A01 = A23 = 1, A12 = t implies B03 = -t, while B12 = B21 = 0.
        let t = C::new(0., 2f64.powi(-500));
        let upper = |i, j| match (i, j) {
            (0, 1) | (2, 3) => C::ONE,
            (1, 2) => t,
            _ => C::ZERO,
        };
        let mut inv = [C::ZERO; 17];
        inv[12] = -t;
        inv[3] = t;
        inv[9] = t;
        inv[6] = C::new(f64::NAN, 0.);
        inv[16] = inv[6];
        assert!(!restore_forced_zeros(4, upper, &mut inv));
        assert!(inv[6].re.is_nan() && inv[9] == t);
        inv[6] = -t;
        assert!(restore_forced_zeros(4, upper, &mut inv));
        assert!(inv[6] == C::ZERO && inv[9] == C::ZERO);
        assert!(inv[12] == -t && inv[3] == t && inv[16].re.is_nan());
    }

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
