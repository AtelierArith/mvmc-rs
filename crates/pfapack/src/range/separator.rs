//! Sufficient conditions for a zero separator to have arisen from rounding.
//! Work only with the original strict upper triangle, never a rounded inverse.

use super::{
    cofactor::{inspect, lower_bound, Evidence},
    ScaleScalar,
};

// If PAPᵀ = UTUᵀ separates at k, let S be the leading k vertices and R
// the rest. Deleting the last vertex leaves an odd trailing block of T.
// Its null vector, extended by k leading zeros, keeps those zeros under
// U⁻ᵀ. The minor deleting any s in S and the last vertex is singular.
pub(super) fn refuted<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T + Copy,
    k: usize,
) -> bool {
    let last = n - 1;
    // Exclude the first pivot only if its largest component exceeds
    // the sum of both components of every competitor, for either norm.
    let size = |i| {
        let [x, y] = upper(i, last).scale_components();
        x.abs().max(y.abs())
    };
    let Some(pivot) = (0..last).max_by(|&i, &j| size(i).total_cmp(&size(j))) else {
        return false;
    };
    let largest = size(pivot);
    let unique = (0..last).all(|i| i == pivot || 2. * size(i) < largest);
    let mut possible = Vec::new();
    for m in (0..last).filter(|&m| !unique || m != pivot) {
        let pos = |i| i + usize::from(i >= m);
        if lower_bound(n - 2, |i, j| upper(pos(i), pos(j))).is_none() {
            possible.push(m);
            // Bound the checks below to k+1 choices, or six for k=2.
            if possible.len() > k + 1 + usize::from(k == 2) {
                return false;
            }
        }
    }
    if possible.len() < k {
        return true;
    }

    // A genuine separator gives a block diagonal T. With A nonsingular
    // its trailing principal block must be nonsingular too, since the
    // triangular congruence restricts to R. Refute every remaining S
    // by proving A[R,R] singular.
    if lower_bound(n, upper).is_none() {
        return false;
    }
    let singular = |first, second| {
        let rest: Vec<_> = (0..n)
            .filter(|i| *i == first || *i == second || possible.binary_search(i).is_err())
            .collect();
        matches!(
            inspect(n - k, |i, j| upper(rest[i], rest[j])),
            Evidence::Zero
        )
    };
    match possible.len() - k {
        0 => singular(n, n),
        1 => possible.iter().all(|&i| singular(i, n)),
        _ => possible
            .iter()
            .enumerate()
            .all(|(p, &i)| possible[p + 1..].iter().all(|&j| singular(i, j))),
    }
}
