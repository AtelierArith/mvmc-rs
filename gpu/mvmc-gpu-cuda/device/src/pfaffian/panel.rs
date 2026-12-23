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
#[inline(always)]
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
    factor::<T, FACTOR, true>(a, n, tau, u, lower, diagonal, permutation, factor_status)
}

#[expect(clippy::too_many_arguments)]
unsafe fn factor<T: ResidentScalar, const FACTOR: bool, const PRODUCT: bool>(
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
    // An inverse-only solve has already evaluated the Pfaffian. Keep its
    // permutation sign in the idle second slot of u without adding static
    // shared memory to the real sampler.
    let product = if PRODUCT {
        shared!(panel_product, Complex).cast::<T>()
    } else {
        u.at(1)
    };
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
            let pivot = dense::block_argmax::<T, PRODUCT>(tau, k + 1, n);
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
                if PRODUCT {
                    *product = (*product).pf_product(-d, &mut scale, k + 2 == n);
                }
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
                    // A signed unit only copies or rotates the components.
                    // For other axial pivots check both lanes before the
                    // division. A large imaginary part can hide real loss.
                    let unit = d.axial() && d.max_component() == 1.0;
                    if PRODUCT || !unit {
                        let bound = d.max_component() * f64::MIN_POSITIVE;
                        lost |= (ratio.max_component() < f64::MIN_POSITIVE
                            && pivot_entry != T::ZERO)
                            || (next.max_component() < f64::MIN_POSITIVE && entry != T::ZERO)
                            || (T::COMPLEX
                                && d.axial()
                                && (pivot_entry.nonzero_below(bound)
                                    || entry.nonzero_below(bound)));
                    }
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
/// through the factorization. The first two entries of u are unused, so
/// its first slot holds status. The second scratch vector fits n/2 paired
/// pivots and n i32 permutation indices even for real matrices.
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
    let status = vec.cast::<i32>();
    factor::<T, true, false>(a, n, tau, vec, y, diagonal, permutation, status);
    i32::from(*status == 0 && panel_inverse::<T, true>(a, y, diagonal, permutation, n))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    Unchanged,
    FromStart,
    FromEnd,
    ScaledRows,
}

/// A quotient below 2^-1022 requires a divisor above 2^511 or a
/// numerator component below 2^-511. Screen for either in an existing
/// pass and only inspect the full support on exceptional matrices.
#[inline(always)]
pub(super) fn extreme<T: PfScalar>(v: T) -> bool {
    v.max_component() >= ldexp(1.0, 511) || v.nonzero_below(ldexp(1.0, -511))
}

/// A complex solve can amplify p by two reciprocals. If each lane
/// lies in [2^-340, 2^340), even the two-term numerator of (p/t)/w
/// stays below the binary64 overflow boundary. The real solver only
/// needs the two-factor screen above.
#[inline(always)]
pub(super) fn inverse_risk<T: ResidentScalar>(value: T) -> bool {
    if T::COMPLEX {
        value.max_component() >= ldexp(1.0, 340) || value.nonzero_below(ldexp(1.0, -340))
    } else {
        extreme(value)
    }
}

/// A reciprocal followed by multiplication can give the wrong result
/// on either side of the overflow boundary (#1514). Screen only after
/// the caller finds an extreme exponent and use the original rows.
#[inline(never)]
pub(super) unsafe fn amplified<T: ResidentScalar, const BATCH: bool>(a: *const T, n: i32) -> Order {
    let mut front = false;
    let mut back = false;
    for i in block_range(0, n) {
        let mut peak = T::ZERO;
        let mut column = i;
        for j in 0..n {
            if i != j {
                let value = product::edge(a, n, i, j);
                if value.max_component() > peak.max_component() {
                    peak = value;
                    column = j;
                }
            }
        }
        // Either p/w or (p/t)/w may reach the midpoint. Bound
        // the latter with the smallest adjacent axial divisor t.
        // Two connected complex factors can lose one component of
        // the product even when the panel returns finite entries.
        // Request an upper solve only for a connected large edge.
        let mixed = BATCH && n >= 6 && !peak.axial() && peak.max_component() >= ldexp(1., 511);
        let mut scale = 1.;
        for k in 0..n {
            if k != column && k != i {
                let t = product::edge(a, n, column, k);
                if mixed && t != T::ZERO {
                    front = true;
                    break;
                }
                if t.axial() && t != T::ZERO {
                    scale = fmin(scale, t.max_component());
                }
            }
        }
        for j in 0..n {
            if j == i || column == i {
                continue;
            }
            let d = product::edge(a, n, i, j);
            if d.axial() {
                continue;
            }
            if peak.max_component() / scale >= d.max_component() * ldexp(1., 1023) {
                // Process the real scale first. The final paired solve
                // then divides the scaled edge directly by the pivot.
                front |= j > column;
                back |= j < column;
            }
        }
    }
    if sync_or(front) {
        Order::FromStart
    } else if sync_or(back) {
        Order::FromEnd
    } else {
        Order::Unchanged
    }
}

/// A large axial pivot can map one component of another edge to the
/// subnormal range before a later pivot would magnify it. Eliminate the
/// smaller edge first by factoring from the appropriate end (#1467).
#[inline(never)]
pub(super) unsafe fn direct_order<T: PfScalar>(a: *const T, n: i32) -> Order {
    let mut front = false;
    let mut back = false;
    for i in block_range(0, n) {
        let mut peak = T::ZERO;
        let mut column = i;
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = product::edge(a, n, i, j);
            if !d.finite() {
                // Keep the original failure diagnostic.
                front = true;
                back = true;
                break;
            }
            if d.max_component() > peak.max_component() {
                peak = d;
                column = j;
            }
        }
        if !peak.axial() || peak.max_component() <= 1.0 {
            continue;
        }
        let bound = peak.max_component() * ldexp(1., 2 - T::Real::MAX_EXPONENT);
        for j in 0..n {
            if j != i && product::edge(a, n, i, j).nonzero_below(bound) {
                front |= j < min(i, column);
                back |= j > max(i, column);
            }
        }
    }
    match (sync_or(front), sync_or(back)) {
        (true, false) => Order::FromStart,
        (false, true) => Order::FromEnd,
        _ => Order::Unchanged,
    }
}

/// For the reversal permutation P, the inverse of -P A P^T is -P A^-1 P^T.
/// The transformation is its own inverse and preserves the Pfaffian.
#[inline(never)]
pub(super) unsafe fn reverse<T: PfScalar>(a: *mut T, n: i32) {
    let size = n * n;
    for i in block_range(0, size / 2) {
        let j = size - 1 - i;
        (*a.at(i), *a.at(j)) = (-*a.at(j), -*a.at(i));
    }
    sync();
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
