//! Carry tiny products through the tridiagonal solve and avoid a
//! rounded rank-two update before that solve (#1467).

use super::{
    product::{align, term},
    ScaleScalar, SkewScale,
};

// For a component product to underflow, one nonzero factor must be
// smaller than sqrt(MIN_POSITIVE) = 2^-511. Structural zeros are common.
#[inline]
pub(crate) fn tiny_factor<T: ScaleScalar>(x: T) -> bool {
    let small = |v: f64| (v != 0.) & (v.abs() < f64::MIN_POSITIVE.sqrt());
    let [a, b] = x.scale_components();
    small(a) | small(b)
}

// A single real term of a complex product can round before a division
// even when the other component is large. Carry powers of two through
// the product and then the addition, retaining that operation order.
fn repaired_lane(
    rhs: f64,
    numerator: f64,
    (x, y): (f64, f64),
    (u, v): (f64, f64),
) -> Option<(f64, i64)> {
    let tiny = |a: f64, b: f64| a != 0. && b != 0. && (a * b).abs() < f64::MIN_POSITIVE;
    if numerator.abs() >= f64::MIN_POSITIVE || !(tiny(x, y) || tiny(u, v)) {
        return None;
    }
    let mut exp = 0;
    let product = align(term(x, y, 0), term(u, v, 0), &mut exp, false);
    let sum = align(term(rhs, 1., 0), (product, exp), &mut exp, false);
    // Exact subnormal products need no correction.
    (libm::scalbn(numerator, -exp as i32) != sum).then_some((sum, exp))
}

// Existing calls have already computed (rhs + previous*edge) / pivot.
// Change only a lane affected by a tiny product and a small divisor.
pub(crate) fn repair_step<T: ScaleScalar>(
    rhs: T,
    previous: T,
    edge: T,
    pivot: T,
    numerator: T,
    result: &mut T,
) -> bool {
    let [x, y] = pivot.scale_components();
    let [nr, ni] = numerator.scale_components();
    if !pivot.can_amplify() || !nr.is_finite() || !ni.is_finite() {
        return false;
    }
    let [a, b] = previous.scale_components();
    let [c, d] = edge.scale_components();
    let [u, v] = rhs.scale_components();
    let re = repaired_lane(u, nr, (a, c), (-b, d));
    let im = repaired_lane(v, ni, (a, d), (b, c));
    if re.is_none() && im.is_none() {
        return false;
    }
    let mut norm_exp = 0;
    let norm = align(term(x, x, 0), term(y, y, 0), &mut norm_exp, false);
    let component = |s: f64, t: f64, original| {
        if (s == 0. || re.is_none()) && (t == 0. || im.is_none()) {
            return original;
        }
        let (r, er) = re.unwrap_or((nr, 0));
        let (i, ei) = im.unwrap_or((ni, 0));
        let mut exp = 0;
        let sum = align(term(r, s, er), term(i, t, ei), &mut exp, false);
        libm::scalbn(sum / norm, (exp - norm_exp) as i32)
    };
    let [r, i] = result.scale_components();
    *result = T::from_parts(component(x, y, r), component(-y, x, i));
    true
}

/// Repair a tensor row of (rhs + previous*edge) / pivot after its ordinary
/// division. All row slices have equal length. An unaffected plane keeps
/// its original values, including the signs of existing zeros.
pub fn repair_tridiagonal_row<T: ScaleScalar>(
    rhs: &[T],
    previous: &[T],
    edge: T,
    pivot: T,
    numerator: &[T],
    result: &mut [T],
) {
    assert_eq!(rhs.len(), result.len());
    assert_eq!(previous.len(), result.len());
    assert_eq!(numerator.len(), result.len());
    if !pivot.can_amplify() || !tiny_factor(edge) && !previous.iter().copied().any(tiny_factor) {
        return;
    }
    for (i, out) in result.iter_mut().enumerate() {
        repair_step(rhs[i], previous[i], edge, pivot, numerator[i], out);
    }
}

// A ratio of two components in [2^-511, 2^511] cannot be subnormal.
#[inline]
pub(crate) fn extreme<T: ScaleScalar>(x: T) -> bool {
    let small = f64::MIN_POSITIVE.sqrt();
    let outside = |v: f64| v != 0. && !(small..=small.recip()).contains(&v.abs());
    let [a, b] = x.scale_components();
    outside(a) | outside(b)
}

/// One retry of a potentially rounded upper solve.
/// A reversed solve avoids a one-sided tiny ratio (#1467). A balanced
/// solve instead carries a tiny row through the full inverse (#1515).
pub enum RankUpdate {
    /// -P A Pᵀ, where P reverses every index.
    Reverse,
    /// D A D with binary diagonal entries and det(D) = 1.
    Balance(SkewScale),
    /// Reorder a balanced plane when both directions risk a tiny multiplier.
    Reordered(Box<OrderedScale>),
}

/// One exceptional congruence, kept out of ordinary per-plane storage.
pub struct OrderedScale {
    scale: SkewScale,
    // None uses the signed reversal -P A Pᵀ, which preserves Pf(A).
    path: Option<PivotPath>,
}

struct PivotPath {
    swaps: Vec<(usize, usize)>,
    input: super::cofactor::SparsePath,
}

impl OrderedScale {
    fn restore_order<T: ScaleScalar>(&self, a: &mut [T], mut pf: T) -> Option<T> {
        let n = self.scale.factors.len();
        if a.len() != n * n {
            return None;
        }
        if let Some(path) = &self.path {
            for &(i, j) in &path.swaps {
                exchange(a, n, i, j);
                pf = -pf;
            }
        } else {
            reverse_skew(a);
        }
        Some(pf)
    }
}

impl RankUpdate {
    /// Select at most one retry. The ordinary case only scans the
    /// compact strict upper triangle once, without allocating. Keep
    /// the first solve's diagnostics until the retry also succeeds.
    pub fn prepare<T: ScaleScalar>(n: usize, a: &[T]) -> Option<(Self, Vec<T>)> {
        if n < 4 || !n.is_multiple_of(2) {
            return None;
        }
        let a = a.get(..n.checked_mul(n)?)?;
        if !a
            .chunks_exact(n)
            .enumerate()
            .any(|(j, col)| col[..j].iter().fold(false, |hit, &x| hit | extreme(x)))
        {
            return None;
        }
        if let Some((scale, matrix)) = SkewScale::balance_upper::<_, true>(n, |i, j| a[i + n * j]) {
            return Some((Self::Balance(scale), matrix));
        }
        retry_extreme(n, a)
    }

    /// Recover a false separator only if the original input rules
    /// it out. Discard the candidate inverse on failure.
    ///
    /// Check both products because the first solve returned no inverse.
    #[cold]
    pub fn restore_after_separator<T: ScaleScalar>(
        &self,
        pf: T,
        inverse: &mut [T],
        a: &[T],
        row: usize,
    ) -> Option<T> {
        let Self::Reordered(order) = self else {
            return None;
        };
        let scale = &order.scale;
        let n = scale.factors.len();
        if row == 0 || !row.is_multiple_of(2) || row >= n {
            return None;
        }
        let a = a.get(..n.checked_mul(n)?)?;
        let upper = |i, j| a[i + n * j];
        if !super::separator::refuted(n, upper, row) {
            return None;
        }
        let inverse = inverse.get_mut(..n * n)?;
        let pf = order.restore_order(inverse, pf)?;
        let value = scale.restore(pf, inverse)?;
        // For a skew A, A(-Bᵀ) = (BA)ᵀ. Read the second orientation
        // directly so an error in either triangle rejects the retry.
        (scale.verify_columns(upper, |i, j| inverse[i + j * n], true)
            && scale.verify_columns(upper, |i, j| -inverse[j + i * n], true))
        .then_some(value)
    }

    /// Restore either sign of a compact inverse to the caller's order
    /// and scale. Correct the Pfaffian sign for an odd permutation.
    /// Compare amplified subnormal lanes against the original finite
    /// solve and discard the candidate on any restoration failure.
    #[cold]
    pub fn restore<T: ScaleScalar>(&self, pf: T, inverse: &mut [T], original: &[T]) -> Option<T> {
        let original = original.get(..inverse.len())?;
        let (scale, pf, path) = match self {
            Self::Reverse => {
                reverse_skew(inverse);
                return Some(pf);
            }
            Self::Balance(scale) => (scale, pf, None),
            Self::Reordered(order) => (
                &order.scale,
                order.restore_order(inverse, pf)?,
                order.path.as_ref().map(|p| &p.input),
            ),
        };
        scale.restore_checked(pf, inverse, Some(original), path)
    }
}

// Swap both indices without allocating another matrix.
fn exchange<T>(a: &mut [T], n: usize, i: usize, j: usize) {
    for col in a.chunks_exact_mut(n) {
        col.swap(i, j);
    }
    for r in 0..n {
        a.swap(r + i * n, r + j * n);
    }
}

fn reverse_skew<T: ScaleScalar>(a: &mut [T]) {
    a.reverse();
    for x in a {
        *x = -*x;
    }
}

// One flank k touches both pivot vertices. The other risky edge p
// selects the inner vertex. When removing the outer vertex leaves a
// single path through k and the inner vertex, trace its two ends. Insert
// the outer vertex between them so upper elimination works towards the
// pivot from the p side, leaving only k in the two active pivot columns.
// A branch, disconnected component or extra link prevents this reorder.
fn pivot_path(
    n: usize,
    k: usize,
    p: usize,
    (i, j): (usize, usize),
    linked: impl Fn(usize, usize) -> bool,
) -> Option<(usize, Vec<(usize, usize)>)> {
    let (outer, inner) = match (linked(p, i), linked(p, j)) {
        (true, false) => (j, i),
        (false, true) => (i, j),
        _ => return None,
    };
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    seen[outer] = true;
    seen[inner] = true;
    let walk = |order: &mut Vec<usize>, seen: &mut [bool], mut r| loop {
        order.push(r);
        seen[r] = true;
        let mut neighbors = (0..n).filter(|&c| !seen[c] && linked(r, c));
        let Some(next) = neighbors.next() else {
            return Some(());
        };
        if neighbors.next().is_some() {
            return None;
        }
        r = next;
    };
    walk(&mut order, &mut seen, k)?;
    if order.len() < 2
        || order[1..]
            .iter()
            .any(|&v| linked(v, inner) || linked(v, outer))
    {
        return None;
    }
    order.reverse();
    order.push(outer);
    walk(&mut order, &mut seen, inner)?;
    if order.len() != n {
        return None;
    }
    // Convert the new-to-old map to swaps in restoration order.
    let mut swaps = Vec::new();
    for r in 0..n {
        while order[r] != r {
            let c = order[r];
            swaps.push((r, c));
            order.swap(r, c);
        }
    }
    Some((inner, swaps))
}

#[cold]
fn retry_extreme<T: ScaleScalar>(n: usize, a: &[T]) -> Option<(RankUpdate, Vec<T>)> {
    use super::balance::LIFT;

    let mut largest = 1.;
    let mut pair = (0, 0);
    for j in 1..n {
        for i in 0..j {
            let [x, y] = a[i + n * j].scale_components();
            let size = x.abs().max(y.abs());
            if size > largest {
                largest = size;
                pair = (i, j);
            }
        }
    }
    let (i, j) = pair;
    if i == 0 || !largest.is_finite() {
        return None;
    }
    let [x, y] = a[i + n * j].scale_components();
    if x != 0. && y != 0. {
        return None;
    }
    // For an axis pivot, a small component can enter the subnormal
    // range independently of the other lane. In the upper order,
    // X = A[..i,j] supplies the multipliers and X * (Y / pivot)
    // contributes to the update. No X means no rank-two update.
    // In the reverse order X is the tail of row i beyond column j.
    let tiny = |v: f64| v != 0. && v.abs() < largest * f64::MIN_POSITIVE;
    let edge = |r: usize, c: usize| a[r.min(c) + n * r.max(c)].scale_components();
    let risky = |k| edge(k, i).into_iter().chain(edge(k, j)).any(tiny);
    if !(0..i).any(|k| edge(k, j) != [0., 0.]) || !(0..i).any(risky) {
        return None;
    }
    if !(j + 1..n).any(|k| edge(i, k) != [0., 0.]) || !(j + 1..n).any(risky) {
        let mut reversed = vec![T::default(); n * n];
        for c in 1..n {
            for r in 0..c {
                reversed[n - 1 - c + (n - 1 - r) * n] = a[r + c * n];
            }
        }
        return Some((RankUpdate::Reverse, reversed));
    }

    // With one risky row on each side, choose the order that
    // leaves just one occupied row in X,Y. Its rank-two update
    // vanishes, but its multiplier is still needed in the solve.
    if largest < libm::scalbn(1., 2 * LIFT as i32) {
        return None;
    }
    let occupied = |k| edge(k, i) != [0.; 2] || edge(k, j) != [0.; 2];
    let flank = |mut rows: core::ops::Range<usize>| {
        let mut hits = rows.clone().filter(|&k| risky(k));
        let r = hits.next()?;
        if hits.next().is_some() {
            return None;
        }
        let single = rows.all(|k| k == r || !occupied(k));
        Some((r, single))
    };
    let (p, left) = flank(0..i)?;
    let (q, right) = flank(j + 1..n)?;
    if left == right || (i + 1..j).any(occupied) {
        return None;
    }
    let (k, axis, other, mut across) = if right {
        (q, i, j, 0..j)
    } else {
        (p, j, i, i + 1..n)
    };
    if edge(k, other) == [0.; 2] {
        return None;
    }
    let path = pivot_path(n, k, if right { p } else { q }, pair, |r, c| {
        edge(r, c) != [0.; 2]
    });
    // Without a path, an edge across the pivot could update k before
    // the pivot is reached and invalidate the single-row argument.
    if path.is_none() && across.any(|r| r != axis && edge(k, r) != [0.; 2]) {
        return None;
    }
    let axis = path.as_ref().map_or(axis, |(inner, _)| *inner);
    // Raise the outer rows and shrink the pivot. Both numerators
    // keep their original scale. Allow room for a second product:
    // even a normal quotient can lose bits after multiplication by
    // a shrunken edge, before division by the next tiny pivot.
    let cap = (libm::ilogb(largest) - 1) / 2;
    let mut d = libm::scalbn(1., (LIFT as i32).min(cap));
    // A second multiplication by a shrunken edge leaves only
    // half the gain on X/pivot. If that is insufficient, give
    // both raises to the single occupied row when it is small.
    let lost = |lift| {
        edge(k, axis)
            .into_iter()
            .any(|x| x != 0. && x.abs() < largest * f64::MIN_POSITIVE / lift)
    };
    let double = lost(d) && (0..n).all(|r| r == k || edge(k, r).into_iter().all(|x| x.abs() <= 1.));
    if double && lost(d * d) {
        // A multiplier of 2^-1800 still rounds to zero on its next
        // product after a 640-bit lift. Use the remaining headroom
        // only on this bounded row. d² <= 2^1022 and the scaled
        // pivot remains at least 2, above any unit neighbor.
        d = libm::scalbn(1., cap);
        if lost(d * d) {
            return None;
        }
    }
    let mut factors = vec![1.; n];
    factors[i] = d.recip();
    factors[j] = d.recip();
    if double {
        factors[k] = d * d;
    } else {
        factors[p] = d;
        factors[q] = d;
    }
    let (scale, mut matrix) = SkewScale::balanced(factors, |r, c| a[r + n * c])?;
    let plan = if let Some((_, swaps)) = path {
        for &(r, c) in swaps.iter().rev() {
            exchange(&mut matrix, n, r, c);
        }
        RankUpdate::Reordered(Box::new(OrderedScale {
            scale,
            path: Some(PivotPath {
                swaps,
                input: super::cofactor::SparsePath::capture(n, a),
            }),
        }))
    } else if right {
        reverse_skew(&mut matrix);
        RankUpdate::Reordered(Box::new(OrderedScale { scale, path: None }))
    } else {
        RankUpdate::Balance(scale)
    };
    Some((plan, matrix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C;

    #[test]
    fn a_complex_pivot_combines_two_rounded_lanes_before_division() {
        let h = 2_f64.powi(-275);
        let u = f64::from_bits(1);
        let x = 2_f64.powi(-800);
        let rhs = [C::from(u), C::ZERO];
        let prev = [C::from(x), C::ZERO];
        let num = [C::new(3. * u, 2. * u), C::ZERO];
        let mut out = [C::new(5., -1.) * x, C::new(-0., 0.)];
        repair_tridiagonal_row(
            &rhs,
            &prev,
            C::new(3. * h, 3. * h),
            C::new(h, h),
            &num,
            &mut out,
        );
        // Each unrounded product is 1.5 u. The RHS adds one u to the
        // real part, so (2.5 + 1.5i) u / (h + ih) = (4 - i) x.
        assert!((out[0] - C::new(4., -1.) * x).norm() <= 8. * f64::EPSILON * x);
        assert!(out[1].re.is_sign_negative() && out[1] == C::ZERO);
    }

    #[test]
    fn a_reverse_retry_needs_a_one_sided_rank_update_risk() {
        let mut a = [0.; 64];
        a[4 + 5 * 8] = 2_f64.powi(800);
        a[3 + 4 * 8] = 6. * 2_f64.powi(-275);
        assert!(RankUpdate::prepare(8, &a).is_none());
        a[5 * 8] = -0.5;
        let (plan, reversed) = RankUpdate::prepare(8, &a).unwrap();
        assert!(matches!(plan, RankUpdate::Reverse));
        assert_eq!(reversed[2 + 7 * 8], -0.5);
        a[5 + 6 * 8] = a[3 + 4 * 8];
        // A tiny Y alone leaves the reverse sweep safe.
        assert!(matches!(
            RankUpdate::prepare(8, &a),
            Some((RankUpdate::Reverse, _))
        ));
        // Neither direction has a single occupied row.
        a[4 + 6 * 8] = 1.;
        a[5 + 7 * 8] = 1.;
        assert!(RankUpdate::prepare(8, &a).is_none());
    }
}
