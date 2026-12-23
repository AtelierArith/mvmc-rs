//! Carry tiny products through the tridiagonal solve and avoid a
//! rounded rank-two update before that solve (#1467).

use super::{
    product::{align, term},
    ScaleScalar,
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

/// Supply a reversed upper triangle for a second solve only when a tiny
/// ratio in the upper factorization risks a lossy rank-two update and
/// there is no corresponding risk in the opposite order.
///
/// The returned matrix is -P A Pᵀ, with P reversing every index. For
/// even n its Pfaffian is unchanged. To restore the inverse, reverse
/// its entire column-major slice and negate every entry. Keep the first
/// solve's diagnostics on failure.
pub fn reversed_rank_update<T: ScaleScalar>(n: usize, a: &[T]) -> Option<Vec<T>> {
    if n < 4
        || !n.is_multiple_of(2)
        || !a[..n * n]
            .chunks_exact(n)
            .enumerate()
            .any(|(j, col)| col[..j].iter().fold(false, |hit, &x| hit | extreme(x)))
    {
        return None;
    }
    reverse_extreme(n, a)
}

#[cold]
fn reverse_extreme<T: ScaleScalar>(n: usize, a: &[T]) -> Option<Vec<T>> {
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
    let tiny = |v: f64| v != 0. && v.abs() < largest * f64::MIN_POSITIVE;
    let upper = |r: usize, c: usize| a[r + n * c].scale_components();
    if !(0..i).any(|k| upper(k, j) != [0., 0.])
        || !(0..i).any(|k| upper(k, i).into_iter().chain(upper(k, j)).any(tiny))
        || (j + 1..n).any(|k| upper(i, k).into_iter().chain(upper(j, k)).any(tiny))
    {
        return None;
    }
    let mut reversed = vec![T::default(); n * n];
    for c in 1..n {
        for r in 0..c {
            reversed[n - 1 - c + (n - 1 - r) * n] = a[r + c * n];
        }
    }
    Some(reversed)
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
        assert!(reversed_rank_update(8, &a).is_none());
        a[5 * 8] = -0.5;
        let reversed = reversed_rank_update(8, &a).unwrap();
        assert_eq!(reversed[2 + 7 * 8], -0.5);
        a[5 + 6 * 8] = a[3 + 4 * 8];
        assert!(reversed_rank_update(8, &a).is_none());
    }
}
