//! Dense helpers for singular projection planes (#573).
//!
//! As in Julia-mVMC 7314015, a walker with an invalid plane uses full
//! Pfaffians for proposals and observables, a rebuild inside the hop kernel,
//! and exact (n-2)-minors for derivatives. A block works in the walker's
//! global scratch and two vectors of length n. A fully valid walker keeps
//! its separate inverse update path.

use super::*;
use core::ptr::{null, null_mut};

/// Gather a skew plane, optionally omitting two electron slots (-1 keeps
/// the slot). The gathered sign and transpose match interval_resident_factor.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn resident_gather<T: ResidentScalar>(
    a: *mut T,
    rs: *const i32,
    n: i32,
    skip_a: i32,
    skip_b: i32,
    slater: *const T,
    q: i32,
    n2: i32,
) -> i32 {
    let m = n - i32::from(skip_a >= 0) - i32::from(skip_b >= 0);
    let slot = |mut i: i32| {
        i += i32::from(skip_a >= 0 && i >= skip_a);
        i += i32::from(skip_b >= 0 && i >= skip_b);
        i
    };
    let side = i64::from(n2);
    for (index, row, col) in plane_cells(m) {
        let r = i64::from(*rs.at(slot(row)));
        let c = i64::from(*rs.at(slot(col)));
        *a.at(index) = -*slater.at(c + side * (r + i64::from(q) * side));
    }
    sync();
    m
}
pub(crate) use resident_gather as rc_gather;

/// Warp reduction in the same order for both rounds of the block argmax.
#[inline(always)]
pub(super) unsafe fn warp_argmax(mut best: f64, mut index: i32) -> (f64, i32) {
    for lane in 0..5 {
        let d = 16 >> lane;
        let other = shfl_down(best, d);
        let at = shfl_down(index, d);
        if other > best || (other == best && at < index) {
            best = other;
            index = at;
        }
    }
    (best, index)
}

/// One f64 score and one i32 index for each of up to 32 warps.
/// The inverse-only paired solve uses the first 24 i32 words of values,
/// leaving the balanced row sets in the remaining storage throughout.
#[inline(always)]
pub(super) unsafe fn pivot_scratch() -> (*mut f64, *mut i32) {
    let values = shared!(pivot_values, [f64; 32]).cast::<f64>();
    let indices = shared!(pivot_indices, [i32; 32]).cast::<i32>();
    (values, indices)
}

/// First maximum over begin..end. Each block contains whole warps.
/// Return -1 on an all-zero column and -2 on a nonfinite component.
pub(crate) unsafe fn resident_block_argmax<T: ResidentScalar>(
    x: *const T,
    begin: i32,
    end: i32,
) -> i32 {
    block_argmax::<T, true>(x, begin, end)
}

pub(super) const PAIRED_WARPS: i32 = 8;

pub(super) unsafe fn block_argmax<T: ResidentScalar, const FULL: bool>(
    x: *const T,
    begin: i32,
    end: i32,
) -> i32 {
    let (values, indices) = pivot_scratch();
    let indices = if FULL {
        indices
    } else {
        values.at(PAIRED_WARPS).cast::<i32>()
    };
    let lane = tid() & 31;
    let warp = tid() >> 5;
    // Existing resident launches use at most eight warps. Larger blocks
    // still cover every row and resolve ties by the smallest index.
    let threads = if FULL {
        block_dim()
    } else {
        min(block_dim(), 32 * PAIRED_WARPS)
    };
    let warps = threads >> 5;
    let mut best = -1.0;
    let mut index = end;
    let mut nonfinite = false;
    let first = if FULL || warp < warps {
        begin + tid()
    } else {
        end
    };
    for i in strided(first, end, threads) {
        let z = *x.at(i);
        // A finite pair can have an infinite IZAMAX score. Retain its
        // score and resolve ties by index, checking components separately.
        let score = z.score();
        nonfinite |= !z.finite();
        if score > best {
            best = score;
            index = i;
        }
    }
    let (best, index) = warp_argmax(best, index);
    if lane == 0 && (FULL || warp < warps) {
        *values.at(warp) = best;
        *indices.at(warp) = index;
    }
    let nonfinite = sync_or(nonfinite);
    if warp == 0 {
        let (best, index) = if lane < warps {
            (*values.at(lane), *indices.at(lane))
        } else {
            (-1.0, end)
        };
        let (best, index) = warp_argmax(best, index);
        if lane == 0 {
            *indices = if nonfinite {
                -2
            } else if best > 0.0 {
                index
            } else {
                -1
            };
        }
    }
    sync();
    let result = *indices;
    sync();
    result
}
pub(crate) use resident_block_argmax as rc_block_argmax;

/// Skew Parlett–Reid elimination (PFAPACK pfaffian_LTL). Destroys A.
/// The two products in the rank-two update round separately to preserve
/// skew symmetry. A non-null scale requests the phase and log magnitude.
/// The stabilized path may reuse the first two eliminated columns for
/// tau and u, so these three pointers are not exclusive Rust references.
unsafe fn unblocked<T: ResidentScalar>(
    a: *mut T,
    n: i32,
    tau: *mut T,
    u: *mut T,
    log_scale: *mut f64,
) -> T {
    let product = shared!(dense_product, Complex).cast::<T>();
    let mut scale = PfScale::default();
    if tid() == 0 {
        *product = T::ONE;
        if !log_scale.is_null() {
            *log_scale = 0.0;
        }
    }
    sync();
    // A log/phase solve permits an unrepresentable magnitude and can
    // alias its vectors with A itself. Never borrow its scratch here.
    if log_scale.is_null() {
        if let Some(exact) = product::extreme(a, n, u) {
            return exact;
        }
    }
    for k in (0..n - 1).step_by(2) {
        let pivot_row = resident_block_argmax(a.at(k * n), k + 1, n);
        if pivot_row < 0 {
            return if pivot_row == -1 { T::ZERO } else { T::NAN };
        }
        if pivot_row != k + 1 {
            swap_pair::<T, false>(a, n, k, pivot_row, null_mut(), null_mut(), product);
        }
        let pivot = *a.at(k + (k + 1) * n);
        if tid() == 0 {
            *product = if log_scale.is_null() {
                (*product).pf_product(pivot, &mut scale, k + 2 == n)
            } else {
                *product * pivot.phase(log_scale)
            };
        }
        for c in block_range(k + 2, n) {
            *tau.at(c) = *a.at(k + c * n) / pivot;
            *u.at(c) = *a.at(c + (k + 1) * n);
        }
        sync();
        let width = n - k - 2;
        for (_, row, col) in plane_cells(width) {
            let r = k + 2 + row;
            let c = k + 2 + col;
            let delta = *tau.at(r) * *u.at(c) - *u.at(r) * *tau.at(c);
            *a.at(r + c * n) = *a.at(r + c * n) + delta;
        }
        sync();
    }
    let result = *product;
    sync();
    result
}

#[inline(always)]
pub(crate) unsafe fn rc_block_pfaffian_unblocked(
    a: *mut Complex,
    n: i32,
    tau: *mut Complex,
    u: *mut Complex,
    log_scale: *mut f64,
) -> Complex {
    unblocked(a, n, tau, u, log_scale)
}

/// Structured real proposal matrices favor unblocked elimination (L128
/// Opt regressed by 7% with the panel). Complex planes use panels from n=64.
/// The separate batched full inverse selects panels independently.
pub(crate) unsafe fn resident_block_pfaffian<T: ResidentScalar>(
    a: *mut T,
    n: i32,
    tau: *mut T,
    u: *mut T,
) -> T {
    let exact = if let Some((pf, _)) = leaf::solve(a, null_mut(), n) {
        Some(pf)
    } else if T::COMPLEX && n > 4 && n & 1 == 0 && *a.at(4 + 5 * n) == T::ONE {
        batched::cancelling_pfaffian(a, n)
    } else {
        None
    };
    let trial = if T::COMPLEX && n >= 64 {
        resident_panel_pfaffian::<T, false>(
            a,
            n,
            tau,
            u,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
        )
    } else {
        unblocked(a, n, tau, u, null_mut())
    };
    // Preserve the original rounding of finite weak BackFlow trials.
    // Only change a zero/nonzero decision proved by the input products.
    if let Some(value) = exact {
        if trial.finite() && trial.is_zero() != value.is_zero() {
            return value;
        }
    }
    trial
}
pub(crate) use resident_block_pfaffian as rc_block_pfaffian;

/// A rebuild may publish a certified Pfaffian. A BackFlow move used
/// its trial value for acceptance, so the inverse may only verify it.
pub(crate) enum InversePfaffian<'a, T> {
    Rebuild(&'a mut T),
    Trial(&'a T),
}

/// Gauss–Jordan inverse with partial pivoting. A is destroyed and Y
/// receives A^-1. The first n entries of col hold a snapshot for each
/// column elimination. The paired fallback can use all 2n entries.
#[inline(always)]
pub(crate) unsafe fn resident_block_inverse<T: ResidentScalar>(
    a: *mut T,
    y: *mut T,
    n: i32,
    col: *mut T,
    pf: InversePfaffian<'_, T>,
) -> i32 {
    let factor = shared!(dense_inverse_scale, Complex).cast::<T>();
    let mut tiny = false;
    let mut extreme = false;
    for (i, r, c) in plane_cells(n) {
        *y.at(i) = if r == c { T::ONE } else { T::ZERO };
        let entry = *a.at(i);
        tiny |= entry.tiny();
        extreme |= panel::inverse_risk(entry);
    }
    let mut row_scaled = false;
    if sync_or(tiny || extreme) {
        // Gauss–Jordan can form a rounded subnormal z/p, then invert it.
        // Reuse the paired solver on the original matrix for direct p/z.
        // This vote also publishes the identity to the whole block.
        let (mut order, balanced) = equilibrate::ordered::<T, true>(a, y, n);
        row_scaled = order == panel::Order::ScaledRows;
        if row_scaled && equilibrate::cycle::capture(a, n, col.cast()) {
            let trial = match pf {
                InversePfaffian::Rebuild(_) => None,
                InversePfaffian::Trial(value) => Some(*value),
            };
            if let Some(exact) = equilibrate::cycle::solve(y, n, col.cast(), trial) {
                if let InversePfaffian::Rebuild(value) = pf {
                    *value = exact;
                }
                return 1;
            }
            // A range or trial check failed. Restore the identity for Gauss–Jordan.
            for (index, r, c) in plane_cells(n) {
                *y.at(index) = if r == c { T::ONE } else { T::ZERO };
            }
            sync();
        }
        if !row_scaled && !balanced && T::COMPLEX && sync_or(tiny) {
            return panel::paired_inverse_direct(a, y, n, col);
        }
        if !row_scaled && !balanced && T::COMPLEX {
            let amplified = panel::amplified::<T, false>(a, n);
            if amplified != panel::Order::Unchanged {
                order = amplified;
            }
        }
        if !row_scaled && (balanced || order != panel::Order::Unchanged) {
            let reverse = order == panel::Order::FromEnd;
            if reverse {
                panel::reverse(a, n);
            }
            let ok = panel::paired_inverse_direct(a, y, n, col);
            if ok != 0 && reverse {
                panel::reverse(y, n);
            }
            if ok != 0 && balanced {
                equilibrate::restore_order(y, a, n);
                return i32::from(equilibrate::restore(y, n));
            }
            return ok;
        }
    }
    for k in 0..n {
        let mut p = resident_block_argmax(a.at(k * n), k, n);
        if p < 0 {
            return 0;
        }
        // For a second path around a large pivot, a chord can cancel
        // one triangle of the small inverse entry. Prefer the diagonal
        // when its scaled pivot score is one, i.e. it attains its own
        // active row maximum. Read the row before any lane can swap it.
        if row_scaled && p != k {
            let diagonal = (*a.at(k + k * n)).max_component();
            if diagonal >= f64::MIN_POSITIVE
                && (k + 1..n).all(|c| (*a.at(k + c * n)).max_component() <= diagonal)
            {
                p = k;
            }
            sync();
        }
        if p != k {
            for c in block_range(0, n) {
                swap_cell(a.at(k + c * n), a.at(p + c * n));
                swap_cell(y.at(k + c * n), y.at(p + c * n));
            }
            sync();
        }
        if tid() == 0 {
            *factor = T::ONE / *a.at(k + k * n);
        }
        sync();
        let scale = *factor;
        for c in block_range(0, n) {
            *a.at(k + c * n) = *a.at(k + c * n) * scale;
            *y.at(k + c * n) = *y.at(k + c * n) * scale;
        }
        sync();
        for r in block_range(0, n) {
            *col.at(r) = *a.at(r + k * n);
        }
        sync();
        for (i, r, c) in plane_cells(n) {
            if r != k {
                let x = *col.at(r);
                if c >= k {
                    *a.at(i) = *a.at(i) - x * *a.at(k + c * n);
                }
                *y.at(i) = *y.at(i) - x * *y.at(k + c * n);
            }
        }
        sync();
    }
    1
}
pub(crate) use resident_block_inverse as rc_block_inverse;

/// BackFlow publishes to a detached candidate with no site table.
#[inline(always)]
pub(crate) unsafe fn resident_publish_inverse<T: ResidentScalar>(
    inv: *mut T,
    y: *const T,
    n: i32,
) -> i32 {
    publish_inverse(inv, y, n, null_mut(), null(), null(), 0, 0)
}
pub(crate) use resident_publish_inverse as rc_publish_inverse;

/// Publish invM = -A^-1 by skew averaging (Julia cuda_sampling_update.jl).
/// A nonfinite Gauss–Jordan result, even on the diagonal, must leave all
/// of the old inverse untouched. Reuse the two idle column vectors for
/// support, keeping both the site table and any real repair mask intact.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
unsafe fn publish_inverse<T: ResidentScalar>(
    inv: *mut T,
    y: *const T,
    n: i32,
    vec: *mut T,
    slater: *const T,
    rs: *const i32,
    q: i32,
    n2: i32,
) -> i32 {
    let mut bad = false;
    for i in block_range(0, n * n) {
        bad |= !(*y.at(i)).finite();
    }
    if sync_or(bad) {
        return 0;
    }
    let scratch = vec.cast::<i16>();
    let forced = if vec.is_null() {
        null_mut()
    } else {
        scratch.at(n)
    };
    let shape = if !vec.is_null() && n >= 4 {
        // Same indexing as resident_gather. The sign cannot change support.
        let side = i64::from(n2);
        let input = |i: i32, j: i32| {
            let r = i64::from(*rs.at(i));
            let c = i64::from(*rs.at(j));
            *slater.at(c + side * (r + side * i64::from(q)))
        };
        support::inspect(input, n, forced, scratch, false)
    } else {
        support::Support::Dense
    };
    if shape == support::Support::Singular {
        return 0;
    }
    for (i, r, c) in plane_cells(n) {
        let mut x = (*y.at(i)).skew_inverse(*y.at(c + r * n));
        if shape == support::Support::Constrained && support::forced_zero(forced, r, c) {
            x = x.clear_residue();
        }
        *inv.at(i) = x;
    }
    sync();
    1
}

/// Rebuild each selected plane. A zero/nonfinite Pfaffian or a failed
/// pivot leaves the old inverse untouched, and disables inverse updates
/// until the full walker is valid. A skipped plane retains all its state.
#[expect(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn resident_refactor_walker<T: ResidentScalar>(
    inv: *mut T,
    pf: *mut T,
    valid: *mut i32,
    rs: *const i32,
    slater: *const T,
    n: i32,
    nqp: i32,
    n2: i32,
    fac: *mut T,
    work: *mut T,
    vec: *mut T,
    mask: *const f64,
) -> i32 {
    let mut all = 1;
    for q in 0..nqp {
        if !mask.is_null() && *mask.at(q) == 0.0 {
            continue;
        }
        resident_gather(fac, rs, n, -1, -1, slater, q, n2);
        let leaf = leaf::solve(fac, work, n);
        let isolated = if leaf.is_none() && T::COMPLEX {
            batched::sensitive_inverse(fac, work, n, vec)
        } else {
            None
        };
        let (p, mut ok, inverse) = if let Some((pf, info)) = leaf {
            (pf, i32::from(info == 0), work)
        } else if let Some((pf, valid)) = isolated {
            (pf, i32::from(valid), fac)
        } else {
            let mut p = resident_block_pfaffian(fac, n, vec, vec.at(n));
            let mut ok = i32::from(p.finite() && p.score() != 0.0);
            if ok != 0 {
                resident_gather(fac, rs, n, -1, -1, slater, q, n2);
                ok = resident_block_inverse(fac, work, n, vec, InversePfaffian::Rebuild(&mut p));
            }
            (p, ok, work)
        };
        if ok != 0 {
            ok = publish_inverse(
                inv.at(i64::from(q) * i64::from(n) * i64::from(n)),
                inverse,
                n,
                vec,
                slater,
                rs,
                q,
                n2,
            );
        }
        if tid() == 0 {
            *pf.at(q) = p;
            *valid.at(q) = ok;
        }
        all &= ok;
        sync();
    }
    sync();
    all
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn rc_refactor_walker(
    inv: *mut Complex,
    pf: *mut Complex,
    valid: *mut i32,
    rs: *const i32,
    slater: *const Complex,
    n: i32,
    nqp: i32,
    n2: i32,
    fac: *mut Complex,
    work: *mut Complex,
    vec: *mut Complex,
) -> i32 {
    resident_refactor_walker(
        inv,
        pf,
        valid,
        rs,
        slater,
        n,
        nqp,
        n2,
        fac,
        work,
        vec,
        null(),
    )
}
