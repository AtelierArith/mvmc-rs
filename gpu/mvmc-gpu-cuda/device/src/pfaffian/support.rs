//! Structural zeros of an inverse (#1454).
//!
//! With just one nonzero A[i,p] in row i, A[i,p] B[p,:] = e_i^T.
//! Determine this from the original input, before factorization can
//! introduce roundoff. Never infer a zero from the magnitude of B.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Support {
    Cycle,
    Dense,
    Singular,
    Constrained,
    /// The caller also retained the input for a possible range retry.
    Preserved,
    /// Reversed the pivot order and retained the original input.
    Reversed,
    /// Exact row scaling with an unchanged Pfaffian.
    Balanced,
    /// The shift indices refer to the original row order.
    BalancedReversed,
}

/// Use the first 4n + 4 ceil(n/32) bytes of idle scratch. The first
/// 2n bytes hold partners and the middle 2n may hold forced indices.
/// The first vote also covers the range guard for the full factorizer.
#[inline(always)]
pub(super) unsafe fn inspect<T: PfScalar>(
    input: impl Fn(i32, i32) -> T,
    n: i32,
    forced: *mut i16,
    scratch: *mut i16,
    large: bool,
) -> Support {
    let partner = scratch;
    let claimed = scratch.at(2 * n).cast::<i32>();
    let mut sparse = false;
    let mut bad = false;
    for i in block_range(0, (n + 31) / 32) {
        *claimed.at(i) = 0;
    }
    for i in block_range(0, n) {
        let mut p = -1;
        // Starting in the last column coalesces the first two loads for
        // dense inputs. A second nonzero is enough to rule out this row.
        for j in (0..n).rev() {
            if j == i || input(min(i, j), max(i, j)) == T::ZERO {
                continue;
            }
            if p >= 0 {
                p = -2;
                break;
            }
            p = j;
        }
        sparse |= p != -2;
        bad |= p == -1;
        *partner.at(i) = p as i16;
        *forced.at(i) = -1;
    }
    if !sync_or(large | sparse) {
        return Support::Dense;
    }
    for i in block_range(0, n) {
        let p = i32::from(*partner.at(i));
        if p < 0 {
            continue;
        }
        let bit = 1 << (p & 31);
        // Two rows with the same sole neighbor are linearly dependent.
        if atomic_or(claimed.at(p >> 5), bit) & bit != 0 {
            bad = true;
        } else {
            *forced.at(p) = i as i16;
        }
    }
    if sync_or(bad) {
        Support::Singular
    } else {
        Support::Constrained
    }
}

#[inline(always)]
pub(super) unsafe fn forced_zero(forced: *const i16, i: i32, j: i32) -> bool {
    let fi = i32::from(*forced.at(i));
    let fj = i32::from(*forced.at(j));
    (fi >= 0 && fi != j) || (fj >= 0 && fj != i)
}

/// A warp clears one row and its transpose. The smaller index owns an
/// intersection. Keep signed zeros, including in the unaffected component
/// of a complex entry.
#[inline(always)]
pub(super) unsafe fn clear_forced<T: PfScalar>(out: *mut T, n: i32, forced: *const i16) {
    let mut p = tid() >> 5;
    while p < n {
        let i = i32::from(*forced.at(p));
        if i >= 0 {
            let mut j = tid() & 31;
            while j < n {
                if j != i && !(j < p && *forced.at(j) >= 0) {
                    let x = out.at(p + j * n);
                    *x = (*x).clear_residue();
                    if j != p {
                        let y = out.at(j + p * n);
                        *y = (*y).clear_residue();
                    }
                }
                j += 32;
            }
        }
        p += block_dim() >> 5;
    }
}

/// A panel solver can still read the original upper triangle after the
/// inverse is complete. No new allocation or host-side mask is needed.
#[inline(always)]
pub(crate) unsafe fn pfinv_finish_panel<T: PfScalar>(
    input: impl Fn(i32, i32) -> T,
    out: *mut T,
    n: i32,
) -> bool {
    let scratch = dynamic_shared::<i16>();
    let forced = scratch.at(n);
    let shape = inspect(input, n, forced, scratch, false);
    if shape == Support::Constrained {
        clear_forced(out, n, forced);
    }
    shape != Support::Singular
}
