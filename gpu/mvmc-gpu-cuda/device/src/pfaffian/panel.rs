//! Panelized Parlett–Reid factorization, following the delayed rank-two
//! updates of Wimmer, Algorithm 923. Eliminated columns hold the pending
//! panel factors. The block needs only the caller's existing scratch.

use super::*;

/// Apply pending pairs in order while reading and writing a trailing entry once.
#[inline(always)]
unsafe fn panel_entry<T: ResidentScalar>(
    a: *const T,
    n: i32,
    r: i32,
    c: i32,
    start: i32,
    end: i32,
) -> T {
    let mut value = *a.at(r + c * n);
    for p in (start..end).step_by(2) {
        let delta =
            *a.at(r + p * n) * *a.at(c + (p + 1) * n) - *a.at(r + (p + 1) * n) * *a.at(c + p * n);
        value = value + delta;
    }
    value
}

/// With FACTOR, also produce the unit lower triangle, the n/2 paired
/// pivots and the permutation. Inspect factor_status before consuming
/// them. A finite Pfaffian can coexist with an unusable multiplier.
/// Without FACTOR the four output pointers can be null.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn resident_panel_pfaffian<T: ResidentScalar, const FACTOR: bool>(
    a: *mut T,
    n: i32,
    tau: *mut T,
    u: *mut T,
    lower: *mut T,
    diagonal: *mut T,
    permutation: *mut i32,
    factor_status: *mut i32,
) -> T {
    // ResidentScalar is either one double or two adjacent doubles.
    let product = shared!(panel_product, Complex).cast::<T>();
    let mut scale = PfScale::default();
    let mut lost = false;
    if tid() == 0 {
        *product = T::ONE;
        if FACTOR {
            *factor_status = 0;
        }
    }
    if FACTOR {
        for i in block_range(0, n) {
            *permutation.at(i) = i;
        }
        for (i, row, col) in plane_cells(n) {
            *lower.at(i) = if row == col { T::ONE } else { T::ZERO };
        }
    }
    sync();
    if n & 1 != 0 {
        return T::ZERO;
    }
    if !FACTOR {
        if let Some(exact) = product::extreme(a, n, u) {
            return exact;
        }
    }

    const PANEL: i32 = 8;
    for start in (0..n).step_by(PANEL as usize) {
        let end = min(start + PANEL, n);
        for k in (start..end).step_by(2) {
            // First materialize only the current pivot column.
            for r in block_range(k + 1, n) {
                *tau.at(r) = panel_entry(a, n, r, k, start, k);
            }
            sync();
            let pivot = resident_block_argmax(tau, k + 1, n);
            if pivot < 0 {
                if FACTOR && tid() == 0 {
                    *factor_status = if pivot == -1 { 1 } else { -1 };
                }
                sync();
                return if pivot == -1 { T::ZERO } else { T::NAN };
            }
            // Commit that column before applying the congruence permutation.
            for r in block_range(k + 1, n) {
                *a.at(r + k * n) = *tau.at(r);
            }
            sync();
            if pivot != k + 1 {
                swap_pair::<T, FACTOR>(a, n, k, pivot, lower, permutation, product);
            }
            let d = *a.at(k + 1 + k * n);
            if tid() == 0 {
                *product = (*product).pf_product(-d, &mut scale, k + 2 == n);
                if FACTOR {
                    *diagonal.at(k / 2) = d;
                }
            }
            for r in block_range(k + 2, n) {
                let entry = panel_entry(a, n, r, k + 1, start, k);
                *u.at(r) = entry;
                let pivot_entry = *a.at(r + k * n);
                let ratio = pivot_entry / d;
                *tau.at(r) = ratio;
                if FACTOR {
                    let next = entry / d;
                    // A subsequent inverse pivot can magnify a multiplier
                    // that underflowed. Even a nonzero subnormal can be
                    // badly rounded, e.g. (3 * 2^-275) / 2^800.
                    lost |= (ratio.max_component() < f64::MIN_POSITIVE && pivot_entry != T::ZERO)
                        || (next.max_component() < f64::MIN_POSITIVE && entry != T::ZERO);
                    *lower.at(r + k * n) = -next;
                    *lower.at(r + (k + 1) * n) = ratio;
                }
            }
            sync();
            for r in block_range(k + 2, n) {
                *a.at(r + k * n) = *tau.at(r);
                *a.at(r + (k + 1) * n) = *u.at(r);
            }
            sync();
        }
        // Evaluate one triangle and mirror its exact negative.
        let width = n - end;
        for (_, row, col) in plane_cells(width) {
            let r = end + row;
            let c = end + col;
            if r > c {
                let value = panel_entry(a, n, r, c, start, end);
                *a.at(r + c * n) = value;
                *a.at(c + r * n) = -value;
            }
        }
        if FACTOR && width == 0 {
            // Reuse the final panel barrier. The caller can retry from
            // the original input in a different elimination order.
            if sync_or(lost) && tid() == 0 {
                *factor_status = -1;
            }
        } else {
            sync();
        }
    }
    let value = *product;
    sync();
    value
}

/// Consume the factors in out and diagonal. On success out holds the
/// column-major inverse in original order. The old matrix is scratch.
pub(crate) unsafe fn resident_panel_inverse<T: ResidentScalar>(
    a: *mut T,
    out: *mut T,
    diagonal: *mut T,
    permutation: *const i32,
    n: i32,
) -> bool {
    panel_inverse::<T, false>(a, out, diagonal, permutation, n)
}

/// The last column of L has no strict lower entries, so it holds tau
/// through the factorization. Two vectors of n complex values suffice for
/// u, the paired pivots, permutation and status (28n+4 bytes for n>=2).
/// Use this only on the complex path, with the original A still available.
#[inline(never)]
pub(super) unsafe fn paired_inverse_direct<T: ResidentScalar>(
    a: *mut T,
    y: *mut T,
    n: i32,
    vec: *mut T,
) -> i32 {
    let tau = y.at((n - 1) * n);
    let diagonal = vec.at(n);
    let permutation = diagonal.at(n / 2).cast::<i32>();
    let status = permutation.at(n);
    resident_panel_pfaffian::<T, true>(a, n, tau, vec, y, diagonal, permutation, status);
    i32::from(*status == 0 && panel_inverse::<T, true>(a, y, diagonal, permutation, n))
}

unsafe fn panel_inverse<T: ResidentScalar, const DIRECT: bool>(
    a: *mut T,
    out: *mut T,
    diagonal: *mut T,
    permutation: *const i32,
    n: i32,
) -> bool {
    let mut bad = false;
    for i in block_range(0, n / 2) {
        if !DIRECT {
            *diagonal.at(i) = T::ONE / *diagonal.at(i);
        }
        bad |= !(*diagonal.at(i)).finite();
    }
    // Skipping products with structural zeros is valid only for finite L.
    // Recover through the reference path on a nonfinite factor.
    for i in block_range(0, n * n) {
        bad |= !(*out.at(i)).finite();
    }
    if sync_or(bad) {
        return false;
    }
    // Reuse A for B = L^-1, row-major for coalesced column accesses.
    for i in block_range(0, n * n) {
        *a.at(i) = T::ZERO;
    }
    sync();
    for row in 0..n {
        for col in block_range(0, row + 1) {
            let mut value = if row == col { T::ONE } else { T::ZERO };
            // Only skip complete warps of zeros, retaining a common k for
            // broadcast L loads and the original order of the remaining terms.
            for k in (col & !31)..row {
                value = value - *out.at(row + k * n) * *a.at(col + k * n);
            }
            *a.at(col + row * n) = value;
        }
        sync();
    }
    // B^T D^-1 B. Divide directly when rounding a reciprocal before
    // multiplication could change the overflow decision.
    for j in block_range(0, n) {
        let d = *permutation.at(j);
        *out.at(d + d * n) = T::ZERO;
    }
    for (_, row, col) in plane_cells(n) {
        if row <= col {
            continue;
        }
        let mut value = T::ZERO;
        for k in ((row & !1)..n).step_by(2) {
            let delta = *a.at(row + k * n) * *a.at(col + (k + 1) * n)
                - *a.at(row + (k + 1) * n) * *a.at(col + k * n);
            let d = *diagonal.at(k / 2);
            value = value + if DIRECT { delta / d } else { delta * d };
        }
        bad |= !value.finite();
        let r = *permutation.at(row);
        let c = *permutation.at(col);
        *out.at(r + c * n) = value;
        *out.at(c + r * n) = -value;
    }
    !sync_or(bad)
}
