//! Exact one-term updates shared by the scalar and tensor upper solvers.

use num_complex::Complex64 as Z;

// A product of two binary64 operands has at most 106 bits. Above
// this bound even its last bit (including a carry to the next binade)
// fits in the subnormal range, so a nonzero residual cannot round away.
const MIN_EXACT_PRODUCT: f64 = f64::MIN_POSITIVE * (1_u64 << 54) as f64;

#[inline]
fn exact_product(a: f64, b: f64, rounded: f64) -> bool {
    a == 0. || b == 0. || (rounded.abs() >= MIN_EXACT_PRODUCT && a.mul_add(b, -rounded) == 0.)
}

/// Prove an exact real or imaginary ratio from the original
/// operands. The quotient of rounded complex numbers cannot prove this
/// identity. The caller checks that the pivot's squared norm is normal.
#[inline]
fn axis_ratio(y: Z, p: Z) -> Option<Z> {
    let major = |z: Z| z.re.abs().max(z.im.abs());
    let num = major(y);
    if !num.is_normal() {
        return None;
    }
    let den = major(p);
    let scale = num / den;
    if !scale.is_normal() {
        return None;
    }
    let q = p * scale;
    let rotated = Z::new(-q.im, q.re);
    let ratio = if y == q {
        Z::from(scale)
    } else if y == -q {
        Z::from(-scale)
    } else if y == rotated {
        Z::new(0., scale)
    } else if y == -rotated {
        Z::new(0., -scale)
    } else {
        return None;
    };
    // Matching two rounded products alone is insufficient. For binary
    // shifts the inverse shift must recover both original components.
    if scale.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - 1 {
        return (scale >= 1. || q / scale == p).then_some(ratio);
    }
    (exact_product(p.re, scale, q.re) && exact_product(p.im, scale, q.im)).then_some(ratio)
}

// Diagonal equilibration can turn a unit phase into that phase
// times an exact power of two. No additional rounding is needed when
// the resulting rotation and shift keep both quotient lanes normal.
#[inline]
pub(crate) fn binary_axis(x: Z) -> bool {
    let k = if x.im == 0. {
        x.re
    } else if x.re == 0. {
        x.im
    } else {
        return false;
    };
    k.is_normal() && k.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - 1
}

#[inline]
pub(crate) fn product_in_range(q: Z, term: Z) -> bool {
    q.re == 0. || q.im == 0. || (term.re.is_normal() && term.im.is_normal())
}

// In FastTwoSum, subtracting the larger operand from the sum
// recovers the smaller one exactly when the sum did not round.
#[inline]
fn exact_sum(a: f64, b: f64, expected: f64) -> bool {
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    a + b == expected && expected - large == small
}

/// With a binary scale and a possible quarter-turn, a non-axial
/// quotient is a candidate for the isolated product if the four
/// real products *and* the two sums in p*q reproduce Y exactly. A
/// rounded complex product alone can hide a one-ulp change (#1521).
#[inline]
pub(crate) fn isolated_ratio(y: Z, p: Z, binary: bool) -> Option<Z> {
    if let Some(q) = axis_ratio(y, p) {
        return Some(q);
    }
    if !binary || y == Z::ZERO || !y.is_finite() {
        return None;
    }
    // A candidate only. The caller excludes extreme pivot norms.
    let q = y / p;
    if !q.re.is_normal() || !q.im.is_normal() {
        return None;
    }
    let [rr, ii, ri, ir] = [p.re * q.re, p.im * q.im, p.re * q.im, p.im * q.re];
    (exact_sum(rr, -ii, y.re)
        && exact_sum(ri, ir, y.im)
        && exact_product(p.re, q.re, rr)
        && exact_product(p.im, q.im, ii)
        && exact_product(p.re, q.im, ri)
        && exact_product(p.im, q.re, ir))
    .then_some(q)
}

// A signed binary scale and optional quarter turn. Prove the product
// before using it in a cancellation, including its smaller component.
fn shift(axis: Z, z: Z) -> Option<Z> {
    debug_assert!(axis == Z::ZERO || binary_axis(axis));
    let (s, w) = if axis.im == 0. {
        (axis.re, z)
    } else {
        (axis.im, Z::new(-z.im, z.re))
    };
    let r = w * s;
    (exact_product(w.re, s, r.re) && exact_product(w.im, s, r.im)).then_some(r)
}

// Accept only an exact zero or a remainder that permits another
// binary scale. A one-ulp perturbation can change the pivot status.
fn binary_remainder(a: Z, b: Z) -> Option<Z> {
    let d = a + b;
    ((d == Z::ZERO || binary_axis(d)) && exact_sum(a.re, b.re, d.re) && exact_sum(a.im, b.im, d.im))
        .then_some(d)
}

// Reversing the upper table can move the exact quotient out of Y/P.
// Factor the isolated update C + X Y/P in either orientation. Only
// the final division may round; the small numerator is already known.
#[cold]
fn reflected(c: Z, x: Z, y: Z, p: Z) -> Option<Z> {
    if !c.norm_sqr().is_normal() || !y.norm_sqr().is_normal() || !x.norm_sqr().is_normal() {
        return None;
    }
    let (numerator, denominator) = if binary_axis(x) {
        // Q = Y/C: C (P + X Q)/P.
        let q = isolated_ratio(y, c, true)?;
        let d = binary_remainder(p, shift(x, q)?)?;
        (shift(d, c)?, p)
    } else if binary_axis(c) {
        // Q = P/Y: (C Q + X)/Q.
        let q = isolated_ratio(p, y, true)?;
        if !q.norm_sqr().is_normal() {
            return None;
        }
        (binary_remainder(shift(c, q)?, x)?, q)
    } else {
        return None;
    };
    finish(numerator, denominator)
}

// Compute C P + X Y before division by P. A rounded product may lose
// the entire remainder when a scale changes by one representable step.
// Keep the product and sum errors only if their accumulation and the
// final result are both exactly representable.
#[cold]
pub(crate) fn numerator(c: Z, x: Z, y: Z, p: Z) -> Option<Z> {
    fn lane(terms: [(f64, f64); 4]) -> Option<f64> {
        let add = |a, b| {
            let (sum, error) = crate::julia_complex::two_sum(a, b);
            (error == 0.).then_some(sum)
        };
        let (mut hi, mut lo) = (0., 0.);
        for (a, b) in terms {
            if a == 0. || b == 0. {
                continue;
            }
            let v = a * b;
            if !v.is_finite() || v == 0. {
                return None;
            }
            let remainder = a.mul_add(b, -v);
            // Below the direct FMA threshold, every nonzero rounded
            // product reaches it after the same 106-bit shift. Require
            // that shift to preserve even the last residual bit.
            const UP: f64 = (1_u128 << 106) as f64;
            if v.abs() < MIN_EXACT_PRODUCT && remainder * UP != (a * UP).mul_add(b, -v * UP) {
                return None;
            }
            let (sum, error) = crate::julia_complex::two_sum(hi, v);
            hi = sum;
            lo = add(add(lo, remainder)?, error)?;
        }
        add(hi, lo)
    }
    let re = lane([(c.re, p.re), (-c.im, p.im), (x.re, y.re), (-x.im, y.im)])?;
    let im = lane([(c.re, p.im), (c.im, p.re), (x.re, y.im), (x.im, y.re)])?;
    Some(Z::new(re, im))
}

// Raise one small operand in each product by the same power of two.
// The scaled numerator is exact or unavailable. Retain the scale when
// dividing a cofactor, even if the unscaled Pfaffian rounds to zero.
#[cold]
pub(crate) fn raised_numerator(c: Z, x: Z, y: Z, p: Z) -> Option<Z> {
    let small = f64::MIN_POSITIVE.sqrt();
    let raise = |x, y| {
        let (x, y) = if size(x) <= size(y) { (x, y) } else { (y, x) };
        (x != Z::ZERO && size(x) < small && x.is_finite() && y.is_finite())
            .then(|| (x * small.recip(), y))
    };
    let (c, p) = raise(c, p)?;
    let (x, y) = raise(x, y)?;
    numerator(c, x, y, p)
}

#[inline]
fn size(z: Z) -> f64 {
    z.re.abs().max(z.im.abs())
}

#[inline]
pub(crate) fn axis(z: Z) -> bool {
    (z.re == 0. && z.im.is_normal()) || (z.im == 0. && z.re.is_normal())
}

fn finish(numerator: Z, denominator: Z) -> Option<Z> {
    if numerator == Z::ZERO {
        return Some(Z::ZERO);
    }
    if !numerator.is_finite() {
        return None;
    }
    let value = crate::julia_complex::divide(numerator, denominator);
    (value.is_finite() && value != Z::ZERO).then_some(value)
}

// An axial X and a finite nonzero P have already been checked by the panel
// caller. Keep the exact quotient tests shared with the upper update.
#[cfg(feature = "faer-backend")]
pub(crate) fn panel_remainder(c: Z, x: Z, y: Z, p: Z) -> Option<Z> {
    let ordinary = p.norm_sqr().is_normal() && [c, x, y].iter().all(|z| z.norm_sqr().is_normal());
    if binary_axis(x) && ordinary {
        if let Some(q) = isolated_ratio(y, p, true) {
            return shift(x, q).map(|term| c + term);
        }
        if let Some(d) = reflected(c, x, y, p) {
            return Some(d);
        }
    }
    let d = numerator(c, x, y, p)?;
    // A binary X can be adjacent to a perturbed quotient. Without
    // ratio evidence retain the original one-axis remainder check.
    if ordinary && binary_axis(x) && d != Z::ZERO && !binary_axis(d) {
        return None;
    }
    finish(d, p)
}

/// Corrections for a complex skew update X Yᵀ/p − Y Xᵀ/p (#1475, #1478, #1521).
///
/// Check each entry independently. If both products contribute,
/// their common rounding may be needed to cancel.
pub struct IsolatedRank2<'a> {
    x: &'a [Z],
    y: &'a [Z],
    pivot: Z,
}

/// An entry of the upper triangle recovered across two successive updates.
pub struct PairedEntry {
    pivot: usize,
    row: usize,
    col: usize,
    value: Z,
}

impl PairedEntry {
    /// Restore the entry only if the next actual pivot selected its required row.
    pub fn restore<T: crate::range::ScaleScalar>(self, pivot: usize, block: &mut [T], lda: usize) {
        if self.pivot == pivot {
            block[self.row + self.col * lda] = T::from_parts(self.value.re, self.value.im);
        }
    }
}

impl<'a> IsolatedRank2<'a> {
    /// Return a correction only for a plane with a possible isolated
    /// contribution. A finite pivot can have a non-normal squared norm.
    #[inline]
    pub fn new(x: &'a [Z], y: &'a [Z], pivot: Z) -> Option<Self> {
        if x.len() < 2
            || x.len() != y.len()
            || !(x.contains(&Z::ZERO) || y.contains(&Z::ZERO))
            || !pivot.is_finite()
            || pivot == Z::ZERO
            || x.iter().all(|v| *v == Z::ZERO)
        {
            return None;
        }
        // A tiny edge or an axial factor can require C to prove
        // cancellation. Otherwise try Y/P and P/Y here.
        let inspect_entry = !pivot.norm_sqr().is_normal()
            || axis(pivot)
            || x.iter()
                .chain(y)
                .any(|&z| axis(z) || (z != Z::ZERO && size(z) < f64::MIN_POSITIVE.sqrt()));
        y.iter()
            .any(|&v| {
                v != Z::ZERO
                    && (inspect_entry
                        || axis_ratio(v, pivot).is_some()
                        || (v.norm_sqr().is_normal() && isolated_ratio(pivot, v, true).is_some()))
            })
            .then_some(Self { x, y, pivot })
    }

    /// With the next pivot at Y[a], substituting T = C + (XYᵀ - YXᵀ)/p
    /// into T + (Y T[:,a]ᵀ - T[:,a] Yᵀ)/Y[a] cancels every X term.
    /// Keep just one surviving term from the original block. A bridge
    /// into a chain can make Y[a] the shared entry of X and Y.
    pub fn paired_entry(&self, upper: impl Fn(usize, usize) -> Z) -> Option<PairedEntry> {
        let k = self.x.len();
        if k < 3 || k.is_multiple_of(2) || !binary_axis(self.pivot) {
            return None;
        }
        use super::UpperRank2Kernel;
        let (x, y) = (self.x, self.y);
        let mut lanes = (0..k).filter(|&r| x[r] != Z::ZERO || y[r] != Z::ZERO);
        let mut rows = [lanes.next()?, lanes.next()?, lanes.next()?];
        if lanes.next().is_some()
            || rows.iter().any(|&r| !x[r].is_finite() || !y[r].is_finite())
            || !rows
                .iter()
                .any(|&r| [x[r], y[r]].iter().any(|z| z.re != 0. && z.im != 0.))
        {
            return None;
        }
        // Predict the next first maximum, checked against the real pivot
        // on restoration. A single nonzero in X can also be at a.
        let mut next = 0;
        for t in 1..3 {
            if y[rows[t]].pivot_score() > y[rows[next]].pivot_score() {
                next = t;
            }
        }
        rows.swap(2, next);
        let [i, j, a] = rows;
        let entry = |i, j| if i < j { upper(i, j) } else { -upper(j, i) };
        let (c, u, v) = (entry(i, j), entry(i, a), entry(j, a));
        let value = if u == Z::ZERO && v == Z::ZERO && c.is_finite() {
            c
        } else if c == Z::ZERO && u == Z::ZERO && binary_axis(y[i]) {
            finish(numerator(Z::ZERO, y[i], v, Z::ONE)?, y[a])?
        } else if c == Z::ZERO && v == Z::ZERO && binary_axis(y[j]) {
            finish(numerator(Z::ZERO, -y[j], u, Z::ONE)?, y[a])?
        } else {
            return None;
        };
        // The next step exchanges a with the final row before updating.
        let after = |r| if r == k - 1 { a } else { r };
        let (row, col) = (after(i), after(j));
        Some(PairedEntry {
            pivot: a,
            row: row.min(col),
            col: row.max(col),
            value: if row < col { value } else { -value },
        })
    }

    /// With an ordinary pivot and overflowing Y/p, preserve the bounded
    /// product (X/p)*Y as computed, including its rounded cancellation
    /// against C (#1444). A tiny pivot can instead lose X itself.
    pub fn tiny_pivot(&self) -> bool {
        size(self.pivot) < f64::MIN_POSITIVE.sqrt()
    }

    /// Return the three terms of the ordered update (C + add) - sub.
    /// Only a provably zero opposite product permits either correction.
    /// If cancellation is resolved exactly, use its result directly
    /// without adding the large term back into the difference.
    #[inline]
    pub fn terms(&self, i: usize, j: usize, c: Z, add: Z, sub: Z) -> (Z, Z, Z) {
        let (xi, xj) = (self.x[i], self.x[j]);
        let (yi, yj) = (self.y[i], self.y[j]);
        let (x, y, plus) = match (
            xi != Z::ZERO && yj != Z::ZERO,
            yi != Z::ZERO && xj != Z::ZERO,
        ) {
            (true, false) => (xi, yj, true),
            (false, true) => (xj, yi, false),
            _ => return (c, add, sub),
        };
        let (term, other) = if plus { (add, sub) } else { (sub, add) };
        if !term.is_finite() {
            return (c, add, sub);
        }
        let ordinary = (c + add) - sub;
        let signed_x = if plus { x } else { -x };
        // Reversing the quartet can put the small edges on the same
        // row. Prove zero before the products lose their low bits.
        let small = f64::MIN_POSITIVE.sqrt();
        if size(c) < small
            && other == Z::ZERO
            && raised_numerator(c, signed_x, y, self.pivot) == Some(Z::ZERO)
        {
            return (Z::ZERO, Z::ZERO, Z::ZERO);
        }
        let tiny = size(x) < small && self.tiny_pivot();
        let shrinking = other == Z::ZERO
            && (tiny || axis(x) || axis(c) || axis(y) || axis(self.pivot))
            && size(ordinary) < size(c).min(size(term));
        if shrinking && c.is_finite() && x.is_finite() && y.is_finite() {
            // A nonzero next pivot can survive even when its product
            // with p rounds to zero. Raising X and p together preserves
            // X/p exactly and keeps both factors below one.
            let (x, p) = if tiny {
                let up = small.recip();
                (signed_x * up, self.pivot * up)
            } else {
                (signed_x, self.pivot)
            };
            if let Some(d) = numerator(c, x, y, p).and_then(|n| finish(n, p)) {
                return if d == ordinary {
                    (c, add, sub)
                } else {
                    (d, Z::ZERO, Z::ZERO)
                };
            }
        }
        if !self.pivot.norm_sqr().is_normal() {
            return (c, add, sub);
        }
        let binary = binary_axis(x);
        let direct = isolated_ratio(y, self.pivot, binary)
            .map(|q| (x, q))
            .or_else(|| {
                if !binary_axis(y) {
                    return None;
                }
                isolated_ratio(x, self.pivot, true).map(|q| (y, q))
            });
        if let Some((scale, q)) = direct {
            let exact = scale * q;
            return if exact == term || !product_in_range(q, exact) {
                (c, add, sub)
            } else if plus {
                (c, exact, sub)
            } else {
                (c, add, exact)
            };
        }
        if shrinking {
            if let Some(value) = reflected(c, signed_x, y, self.pivot)
                .or_else(|| reflected(c, y, signed_x, self.pivot))
                .filter(|v| *v != ordinary)
            {
                return (value, Z::ZERO, Z::ZERO);
            }
        }
        (c, add, sub)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_entry_requires_the_next_pivot_and_both_structural_zeros() {
        let x = [Z::ZERO, Z::new(5., 19.), -Z::ONE];
        let y = [Z::ONE, Z::ZERO, Z::new(0.125, -0.5)];
        let rank = IsolatedRank2::new(&x, &y, Z::ONE).unwrap();
        let tiny = Z::from(f64::from_bits(1));
        for edge in [(0, 1), (0, 2)] {
            assert!(rank
                .paired_entry(|i, j| if (i, j) == edge { tiny } else { Z::ZERO })
                .is_none());
        }
        let entry = || {
            rank.paired_entry(|i, j| if (i, j) == (1, 2) { tiny } else { Z::ZERO })
                .unwrap()
        };
        let mut block = [Z::ONE; 4];
        entry().restore(2, &mut block, 2);
        assert_eq!(block, [Z::ONE; 4]);
        entry().restore(0, &mut block, 2);
        assert_eq!(block, [Z::ONE, Z::ONE, -tiny, Z::ONE]);
    }

    #[test]
    fn product_errors_are_retained_only_for_an_exact_numerator() {
        let p = Z::new(5., 19.);
        let q = Z::new(1., 4.);
        let one = Z::ONE;
        for g in [1_f64.next_down(), 1_f64.next_up()] {
            let want = p * q * (1. - g);
            let got = numerator(p, Z::from(-g), p * q, q).unwrap();
            assert!((got - want).norm() <= f64::EPSILON * want.norm());
        }
        // Neither a sub-ulp addend nor a possibly underflowed FMA
        // residual proves the final sum fits in a single component.
        for x in [2_f64.powi(-70), MIN_EXACT_PRODUCT / 2.] {
            assert!(numerator(one, Z::from(x), one, one).is_none());
        }
        let min = Z::from(f64::MIN_POSITIVE);
        assert!(numerator(min, Z::ZERO, Z::ZERO, one).is_some());
        // A rounded product of MIN and the predecessor of 1 hides
        // half a subnormal quantum. Only the shifted FMA can see it.
        assert!(numerator(min, Z::ZERO, Z::ZERO, Z::from(1_f64.next_down())).is_none());
        assert!(numerator(one, Z::from(f64::MAX), Z::from(2.), one).is_none());
    }

    #[test]
    fn reflected_ratios_preserve_only_a_proven_remainder() {
        let p = Z::new(5., 19.);
        let q = Z::new(1., 4.);
        let y = Z::new(-71., 39.);
        let d = Z::from(2_f64.powi(-24));
        // Neither Y/pivot nor X/pivot is dyadic in the reflected
        // subtraction. The reciprocal ratio pivot/Y is exact.
        assert_eq!(reflected(Z::ONE, -q, p, y), Some(Z::ZERO));
        assert_eq!(reflected(p, Z::ONE, y, -q), Some(Z::ZERO));
        for re in [y.re.next_down(), y.re.next_up()] {
            let changed = Z::new(re, y.im);
            assert!(reflected(Z::ONE, -q, p, changed).is_none());
            assert!(reflected(p, Z::ONE, changed, -q).is_none());
        }
        // The exact expression is outside this correction if the
        // remainder needs more than one significand bit.
        assert!(reflected(p, Z::ONE, y, d * 3. - q).is_none());
        for s in [2_f64.powi(510), 2_f64.powi(-520)] {
            assert!(reflected(p * s, Z::ONE * s, y, d - q).is_none());
            assert!(reflected(Z::ONE * s, -q - d, p * s, y).is_none());
        }
    }

    #[test]
    fn reconstructing_a_rounded_lane_does_not_prove_an_exact_ratio() {
        // 1.5 * (1 + 2^-52) rounds up by half an ulp. The major lane
        // still gives a ratio of 1.5 and both rounded products match.
        let p = Z::new(2., 1_f64.next_up());
        assert!(axis_ratio(p * 1.5, p).is_none());
        // The smaller lane would lose a bit in the downward shift.
        let p = Z::new(2., f64::from_bits(1));
        assert!(axis_ratio(p * 0.5, p).is_none());
        assert!(axis_ratio(Z::new(3., 1.5), Z::new(2., 1.)).is_some());
    }

    #[test]
    fn binary_rotation_must_preserve_both_lanes() {
        let q = Z::new(1., 4.);
        for k in [2f64.powi(320), 2f64.powi(-320), 1.] {
            for z in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
                assert!(binary_axis(z * k));
                assert!(product_in_range(q, z * k * q));
                assert!(!binary_axis(z * k.next_up()));
                assert!(!binary_axis(z * k.next_down()));
            }
        }
        assert!(!binary_axis(Z::ZERO));
        assert!(!binary_axis(Z::new(1., f64::from_bits(1))));
        assert!(!binary_axis(Z::from(f64::INFINITY)));
        assert!(!product_in_range(q, Z::new(1., f64::from_bits(1))));
        assert!(!product_in_range(q, Z::new(f64::INFINITY, 1.)));
    }

    #[test]
    fn complex_ratio_requires_exact_products_and_sums_and_a_binary_multiplier() {
        let p = Z::new(5., 19.);
        let y = Z::new(-71., 39.);
        assert!(isolated_ratio(y, p, true).is_some());
        assert!(isolated_ratio(y, p, false).is_none());
        for re in [y.re.next_down(), y.re.next_up()] {
            assert!(isolated_ratio(Z::new(re, y.im), p, true).is_none());
        }

        // The first reconstruction loses the low bit of 1.5 * next_up(1).
        // The second has exact products but both final sums round to 1.
        for (p, q) in [
            (Z::new(2., 1_f64.next_up()), Z::new(1., 1.5)),
            (Z::new(1., 2_f64.powi(-80)), Z::new(1., 1.)),
        ] {
            assert!(isolated_ratio(p * q, p, true).is_none());
        }
    }
}
