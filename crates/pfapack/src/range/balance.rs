//! Binary equilibration for a tiny row next to a large pivot (#1515).
//!
//! An entry of the rank-two update can be subnormal even when its
//! quotient by the next pivot, and the corresponding cofactor, are
//! normal. Scaling the row through elimination avoids that first loss.

use super::{exact_shift, InverseSupport, ScaleScalar, SkewScale};
use crate::PivotIndex1Based;

pub(super) const LIFT: usize = 320;

#[inline]
fn magnitude<T: ScaleScalar>(x: T) -> f64 {
    let [re, im] = x.scale_components();
    re.abs().max(im.abs())
}

// Another part of the same plane can need the #1467 elimination
// order. An edge at least 2^-511 cannot be part of a uniformly
// tiny row, but dividing it by a separate peak can still round it.
// Scaling a different row can then hide this risk from the solver
// or lose an inverse entry before the scale is restored.
fn competing_pivot<T: ScaleScalar>(
    rows: &[(f64, usize)],
    upper: &impl Fn(usize, usize) -> T,
) -> bool {
    let small = f64::MIN_POSITIVE.sqrt();
    rows.iter().enumerate().any(|(i, &(peak, degree))| {
        degree > 1
            && peak > small.recip()
            && (0..rows.len()).any(|j| {
                if i == j {
                    return false;
                }
                let v = upper(i.min(j), i.max(j));
                magnitude(v) < peak
                    && v.scale_components()
                        .into_iter()
                        .any(|x| (small..peak * f64::MIN_POSITIVE).contains(&x.abs()))
            })
    })
}

/// A reversible change to a tiny link on either side of an isolated
/// quartet. Alternating reciprocal scales on each unit chain preserve
/// all its edges and det(D) = 1. Their squares can overflow, so apply
/// the congruence only to the blocks it changes.
pub struct BridgeScale {
    n: usize,
    split: [usize; 2],
    undo: [f64; 2],
}

impl BridgeScale {
    /// Lift weak links before they can round to false separators.
    #[inline]
    pub fn lift<T: ScaleScalar>(n: usize, a: &mut [T]) -> Option<Self> {
        if n < 6 || !n.is_multiple_of(2) || a.len() < n.checked_mul(n)? {
            return None;
        }
        // At least one outside pair is a unit. A quartet with one
        // missing edge must have a non-adjacent entry in its first row.
        if !a[n].is_axis_unit() && !a[n * n - 2].is_axis_unit() {
            return None;
        }
        let start = (0..=n - 4).step_by(2).find(|&i| {
            let k = i + (i + 2) * n;
            magnitude(a[k]) != 0. || magnitude(a[k + n]) != 0.
        })?;
        let split = [start, start + 4];
        let links = split.map(|j| {
            if j == 0 || j == n {
                0.
            } else {
                magnitude(a[j - 1 + j * n])
            }
        });
        if !links.into_iter().any(|x| x > 0. && x < 1.) {
            return None;
        }
        let factors = Self::factors(n, |i, j| a[i + n * j], start, links)?;
        // Each exact power of two lifts a finite link to at most one.
        for (j, up) in split.into_iter().zip(factors) {
            if up > 1. {
                let k = j - 1 + j * n;
                a[k] = a[k] * up;
                a[k + 1 - n] = -a[k];
            }
        }
        Some(Self {
            n,
            split,
            undo: factors.map(f64::recip),
        })
    }

    /// For a single link, the diagonal inverse blocks are independent
    /// of that link and both cross blocks are linear in it. Apply the
    /// relation at each cut, including both factors between the chains.
    pub fn restore(self, inverse: &mut [impl ScaleScalar]) {
        let n = self.n;
        for (cut, undo) in self.split.into_iter().zip(self.undo) {
            if undo == 1. {
                continue;
            }
            for j in cut..n {
                for i in 0..cut {
                    for k in [i + j * n, j + i * n] {
                        inverse[k] = inverse[k] * undo;
                    }
                }
            }
        }
    }

    #[cold]
    fn factors<T: ScaleScalar>(
        n: usize,
        upper: impl Fn(usize, usize) -> T,
        start: usize,
        links: [f64; 2],
    ) -> Option<[f64; 2]> {
        let end = start + 4;
        let (quartet, pf) =
            super::cofactor::quartet(&upper, [start, start + 1, start + 2, start + 3])?;
        let peak = quartet.into_iter().map(magnitude).fold(0., f64::max);
        // Both a product by a tiny entry and division by a large
        // pivot can lose a link which is normal in the input.
        let at_risk = peak > f64::MIN_POSITIVE.sqrt().recip()
            || quartet.into_iter().any(super::tiny_factor)
            || links.into_iter().any(super::tiny_factor);
        if !at_risk || !quartet.iter().any(|v| v.im != 0. && v.re != 0.) {
            return None;
        }
        for j in 1..n {
            for i in 0..j {
                if i >= start && j < end {
                    continue;
                }
                let v = upper(i, j);
                if j > i + 1 && v.scale_components() != [0.; 2]
                    || j == i + 1 && j != start && j != end && !v.is_axis_unit()
                    || !v.scale_components().into_iter().all(f64::is_finite)
                {
                    return None;
                }
            }
        }
        let [a, b, c, d, e, f] = quartet;
        // If c is the first pivot, keep the link below both candidates'
        // maximum for the next (unpaired) pivot q. The two-step
        // cancellation leaves a connection ±link*d/q to the chain
        // (or ±link if q = ±d), whichever first pivot was chosen.
        // If d is absent, also stay below any competing Pf(Q)/p.
        let floor = if magnitude(d) > 0. {
            if c.l1_norm() >= e.l1_norm().max(f.l1_norm()) {
                magnitude(a).max(magnitude(b)).min(1.)
            } else {
                1.
            }
        } else {
            let min = quartet
                .into_iter()
                .map(magnitude)
                .filter(|&x| x > 0.)
                .fold(1., f64::min);
            if magnitude(pf) == 0. {
                min
            } else {
                min.min(magnitude(pf) / peak)
            }
        };
        // Each trailing unit pair is forced before the first quartet
        // pivot. Its attachment has no competing pivot.
        let factors = std::array::from_fn(|i| {
            let link = links[i];
            let floor = if i == 0 { floor } else { 1. };
            if link == 0. || floor == 0. {
                return 1.;
            }
            // A left attachment divided by a huge unpaired pivot
            // can stay subnormal even after a six-bit safety margin.
            // With a nonzero residual and no pivot competition, an
            // exact binary link can reach one without amplifying B.
            let unit = i == 0
                && magnitude(pf) != 0.
                && magnitude(d) != 0.
                && magnitude(a).max(magnitude(b)) > f64::MIN_POSITIVE.recip() / 64.
                && crate::ltl::ratios::binary_axis(super::cofactor::edge(&upper, start - 1, start));
            let target = if unit { 0 } else { libm::ilogb(floor) - 6 };
            let shift = (target - libm::ilogb(link)).clamp(0, f64::MAX_EXP - 1);
            libm::scalbn(1., shift)
        });
        (factors != [1.; 2]).then_some(factors)
    }
}

impl SkewScale {
    /// Return C = D A D and its scale only for a small, non-isolated
    /// row and a large row. Read the authoritative strict
    /// upper triangle through `upper`. Ordinary dense matrices and
    /// chains need just n/2 reads and no allocation.
    #[inline]
    pub(crate) fn balance_upper<T: ScaleScalar, const INVERSE: bool>(
        n: usize,
        upper: impl Fn(usize, usize) -> T,
    ) -> Option<(Self, Vec<T>)> {
        // The first update in a 4-by-4 solve already produces
        // the last paired pivot. It has no later update to protect.
        if n < 6 || !n.is_multiple_of(2) || n.checked_mul(n).is_none() {
            return None;
        }
        let small = f64::MIN_POSITIVE.sqrt();
        // Each pair rules out two rows. Even a zero in this position
        // need not mean a disconnected row after a permutation.
        for i in (0..n).step_by(2) {
            let [re, im] = upper(i, i + 1).scale_components();
            if re.abs() < small
                && im.abs() < small
                && (tiny_row(n, i, &upper) || tiny_row(n, i + 1, &upper))
            {
                return Self::balance_extreme(n, upper, INVERSE);
            }
        }
        None
    }

    #[cold]
    fn balance_extreme<T: ScaleScalar>(
        n: usize,
        upper: impl Fn(usize, usize) -> T,
        inverse: bool,
    ) -> Option<(Self, Vec<T>)> {
        let mut rows = vec![(0_f64, 0usize); n];
        for j in 1..n {
            for i in 0..j {
                let x = upper(i, j);
                if !x.scale_components().into_iter().all(f64::is_finite) {
                    return None;
                }
                let size = magnitude(x);
                if size > 0. {
                    for k in [i, j] {
                        rows[k].0 = rows[k].0.max(size);
                        rows[k].1 += 1;
                    }
                }
            }
        }
        // A complete solve can instead reverse the matrix or fall
        // back to the upper order. Separate U and T factors must
        // always be returned in the caller's order.
        if inverse && competing_pivot(&rows, &upper) {
            return None;
        }
        // Lift a uniformly tiny row and its non-large neighbors.
        // Initially shrink just the large rows adjacent to that set.
        let large = libm::scalbn(1., f64::MAX_EXP / 4);
        let tiny = |i: usize| rows[i].0 < f64::MIN_POSITIVE.sqrt() && rows[i].1 >= 2;
        let adjacent = |i: usize, j: usize| i != j && magnitude(upper(i.min(j), i.max(j))) != 0.;
        let mut low: Vec<_> = (0..n)
            .map(|i| tiny(i) || rows[i].0 < large && (0..n).any(|j| tiny(j) && adjacent(i, j)))
            .collect();
        let mut high: Vec<_> = (0..n)
            .map(|i| rows[i].0 >= large && (0..n).any(|j| low[j] && adjacent(i, j)))
            .collect();
        let mut up = low.iter().filter(|&&yes| yes).count();
        let mut down = high.iter().filter(|&&yes| yes).count();
        if down == 0 {
            return None;
        }
        // If fewer rows shrink, a tiny edge between the two sets
        // would shrink as well. A 2^-900 pivot shifted by -160
        // already overflows on inversion. Share the shift with
        // the opposite end of each adjacent large edge, one hop only.
        if down < up {
            let first = high.clone();
            for i in 0..n {
                if !high[i]
                    && rows[i].0 >= large
                    && (0..n).any(|j| first[j] && magnitude(upper(i.min(j), i.max(j))) >= large)
                {
                    high[i] = true;
                    down += 1;
                }
            }
        }
        // Keep det(D) = 1 so Pf(A) and Pf(C) have the same range.
        // Lifting both ends of a 2^-575 edge by 256 bits leaves it
        // at 2^-63. If a permutation presents that column first, the
        // unit neighbor wins and can erase the cofactor. At 320 bits
        // the edge is 2^65. Even the largest low-low edge stays below
        // 2^(256+640), leaving room for the subsequent products.
        // Keep a shrunken peak above a unit neighbor. Shrinking a
        // 2^300 pivot by 320 would otherwise reverse their order.
        let cap = (0..n)
            .filter(|&i| high[i])
            .fold(LIFT, |c, i| c.min((libm::ilogb(rows[i].0) - 1) as usize));
        let mut step = cap / up.max(down);
        if step == 0 {
            return None;
        }
        // A single tiny row can absorb the whole lift without
        // changing its neighbors' inverse cofactors. With f=2^800,
        // raising row 2 as well can erase B25=−6/f in the scaled
        // inverse. Opposite 640-bit shifts would make the U factor
        // ratio 2^1280, so reserve that option for a complete solve.
        let mut seeds = (0..n).filter(|&i| tiny(i));
        let i = seeds.next()?;
        if seeds.next().is_none() {
            let full = 2 * LIFT;
            let mut peaks = (0..n)
                .filter(|&j| high[j] && libm::ilogb(rows[j].0) >= full as i32 && adjacent(i, j));
            let donor = match (peaks.next(), peaks.next()) {
                (Some(j), None) if inverse => Some(j),
                _ => None,
            };
            // For smaller peaks, raising both ends of a 2^-575
            // edge by 255 bits still leaves it below the adjacent
            // unit edge. Give the whole lift to the tiny row so
            // that the unit edge shrinks too (to 2^-255 here).
            let below_unit = libm::ilogb(rows[i].0) + ((2 * down * step) as i32) < 0;
            if donor.is_some() || (cap < LIFT && below_unit) {
                low.fill(false);
                low[i] = true;
                up = 1;
                if let Some(j) = donor {
                    high.fill(false);
                    high[j] = true;
                    down = 1;
                    step = full;
                } else {
                    step = cap.min(full / down);
                }
            }
        }
        let raise = libm::scalbn(1., (down * step) as i32);
        let shrink = libm::scalbn(1., -((up * step) as i32));
        let factors = (0..n)
            .map(|i| {
                if low[i] {
                    raise
                } else if high[i] {
                    shrink
                } else {
                    1.
                }
            })
            .collect();
        Self::balanced(factors, upper)
    }

    #[cold]
    pub(super) fn balanced<T: ScaleScalar>(
        factors: Vec<f64>,
        upper: impl Fn(usize, usize) -> T,
    ) -> Option<(Self, Vec<T>)> {
        let n = factors.len();
        let mut support = InverseSupport::from_upper(n, &upper)?;
        support.neighbors.retain_unscaled_units(&factors);
        let scale = Self {
            balanced: true,
            factors,
            support,
        };
        let mut data = vec![T::default(); n * n];
        for j in 1..n {
            for i in 0..j {
                let y = exact_shift(upper(i, j), scale.factors[i] * scale.factors[j])?;
                data[i + n * j] = y;
                data[j + n * i] = -y;
            }
        }
        Some((scale, data))
    }

    // colmat can fail in the original units, leaving no prior inverse
    // for restore_checked. Verify A B[:,j] = e_j for the raised rows
    // of D before accepting a replacement. Every amplified entry has
    // at least one raised index and colmat explicitly mirrors B.
    #[cfg(feature = "faer-backend")]
    #[cold]
    pub(crate) fn verify_raised_columns<T: ScaleScalar>(
        &self,
        upper: impl Fn(usize, usize) -> T,
        inverse: &[T],
    ) -> bool {
        let n = self.factors.len();
        self.verify_columns(upper, |i, j| inverse[i + j * n], false)
    }

    #[cold]
    pub(super) fn verify_columns<T: ScaleScalar>(
        &self,
        upper: impl Fn(usize, usize) -> T,
        inverse: impl Fn(usize, usize) -> T,
        all: bool,
    ) -> bool {
        use super::product::{align, term};

        let n = self.factors.len();
        // Per component, at most two products and two additions per
        // term. Account separately for final subnormal rounding of
        // a cofactor and for rounding within the dot product itself.
        let relative = 4. * n as f64 * f64::EPSILON;
        let quantum = f64::from_bits(1);
        for (j, &d) in self.factors.iter().enumerate() {
            if !all && d <= 1. {
                continue;
            }
            for i in 0..n {
                let delta = f64::from(i == j);
                let mut amount = [(delta, 0), (0., 0)];
                let mut residual = [(-delta, 0), (0., 0)];
                let mut rounding = (0., 0);
                for k in 0..n {
                    if i == k {
                        continue;
                    }
                    let x = if i < k { upper(i, k) } else { -upper(k, i) };
                    let [a, b] = x.scale_components();
                    if a == 0. && b == 0. {
                        continue;
                    }
                    let [u, v] = inverse(k, j).scale_components();
                    // Even an exact cancellation can involve products
                    // above MAX. Carry the exponents until comparison.
                    for (lane, x, y) in [(0, a, u), (0, -b, v), (1, a, v), (1, b, u)] {
                        if x != 0. && y != 0. {
                            let (p, e) = term(x, y, 0);
                            let r = &mut residual[lane];
                            r.0 = align(*r, (p, e), &mut r.1, false);
                            let s = &mut amount[lane];
                            s.0 = align(*s, (p.abs(), e), &mut s.1, false);
                        }
                    }
                    // A tiny row can have meaningful residuals below
                    // the smallest quantum. Carry its rounding budget
                    // in the same exponent range as the products.
                    if all {
                        for x in [a, b] {
                            rounding.0 =
                                align(rounding, term(quantum, x.abs(), 0), &mut rounding.1, false);
                        }
                    } else {
                        rounding.0 += quantum * a.abs() + quantum * b.abs() + 4. * quantum;
                    }
                }
                if !residual.into_iter().zip(amount).all(|((r, er), (s, es))| {
                    if !all {
                        return align((r.abs(), er), (-relative * s, es), &mut 0, true)
                            <= rounding.0;
                    }
                    let mut e = 0;
                    let excess = align((r.abs(), er), (-relative * s, es), &mut e, false);
                    align((excess, e), (-rounding.0, rounding.1), &mut 0, false) <= 0.
                }) {
                    return false;
                }
            }
        }
        true
    }

    // For a split solve, publish factors of A, never C. In pivot order
    // U_C = D U_A D⁻¹, T_C = D T_A D. A rounded factor would contaminate
    // later solves, so require each shift to be exactly reversible.
    #[cold]
    pub(crate) fn restore_factors<T: ScaleScalar>(
        mut self,
        data: &mut [T],
        pivots: &[PivotIndex1Based],
    ) -> bool {
        let d = &mut self.factors;
        let n = d.len();
        for (k, p) in pivots.iter().enumerate().rev() {
            d.swap(k, p.0 as usize - 1);
        }
        for j in 1..n {
            for i in 0..j {
                let factor = if i + 1 == j {
                    1. / (d[i] * d[j])
                } else {
                    d[j - 1] / d[i]
                };
                let Some(y) = exact_shift(data[i + n * j], factor) else {
                    return false;
                };
                data[i + n * j] = y;
            }
        }
        true
    }
}

#[cold]
fn tiny_row<T: ScaleScalar>(n: usize, i: usize, upper: &impl Fn(usize, usize) -> T) -> bool {
    let mut degree = 0;
    for j in 0..n {
        if i != j {
            let size = magnitude(upper(i.min(j), i.max(j)));
            if size >= f64::MIN_POSITIVE.sqrt() {
                return false;
            }
            degree += usize::from(size != 0.);
        }
    }
    degree >= 2
}

#[cfg(test)]
mod tests {
    use super::SkewScale;
    use num_complex::Complex64 as C;

    #[test]
    fn ordinary_pairs_rule_out_balancing_without_another_triangle_scan() {
        let reads = std::cell::Cell::new(0);
        assert!(SkewScale::balance_upper::<_, true>(128, |i, j| {
            assert!(i < j && j < 128);
            reads.set(reads.get() + 1);
            f64::from(j == i + 1)
        })
        .is_none());
        assert_eq!(reads.get(), 64);
    }

    #[test]
    fn balance_near_the_tiny_row_only_and_reject_loss_of_either_input_lane() {
        let h = 2_f64.powi(-575);
        let large = 2_f64.powi(500);
        let edge = |i, j| match (i, j) {
            (0, 1) | (4, 5) | (6, 7) => C::from(large),
            (1, 2) => C::ONE,
            (2, 3) => C::I * h,
            (3, 4) => C::I * (6. * h),
            (0, 5) => C::from(-0.5),
            _ => C::ZERO,
        };
        let (scale, matrix) = SkewScale::balance_upper::<_, true>(8, edge).unwrap();
        let exponents: Vec<_> = scale.factors.iter().copied().map(libm::ilogb).collect();
        assert_eq!(exponents, [0, -320, 320, 320, -320, 0, 0, 0]);
        assert_eq!(exponents.iter().sum::<i32>(), 0);
        for j in 1..8 {
            for i in 0..j {
                let d = scale.factors[i] * scale.factors[j];
                assert_eq!(matrix[i + 8 * j] * (1. / d), edge(i, j));
                assert_eq!(matrix[j + 8 * i], -matrix[i + 8 * j]);
            }
        }
        for z in [C::new(large, f64::from_bits(1)), C::new(f64::INFINITY, 0.)] {
            assert!(
                SkewScale::balance_upper::<_, true>(8, |i, j| if (i, j) == (0, 1) {
                    z
                } else {
                    edge(i, j)
                })
                .is_none()
            );
        }
    }
}
