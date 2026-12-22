//! Catch range loss in rank-two updates before the factors replace the
//! original right-hand sides (#1451). The exceptional path retries with
//! C = D A D using exact binary shifts, all inside the same thread block.
//! Read only the original strict upper triangle. Its transpose may be absent.

use super::*;

#[inline(always)]
pub(super) fn top_exponent<T: PfScalar>(x: T) -> bool {
    x.max_component() > f64::MAX * 0.5
}

#[inline(always)]
fn large<T: PfScalar>(x: T) -> bool {
    // Leave room for the sum of three terms without squaring an entry.
    x.max_component() >= f64::MAX * 0.25
}

#[inline(always)]
unsafe fn edge<T: Copy>(a: *const T, n: i32, i: i32, j: i32) -> T {
    *a.at(min(i, j) + max(i, j) * n)
}

/// A true Pfaffian of 2^1024 can round down to a finite value in the
/// factorization. Each vertex with a single neighbor forces a pair in
/// every perfect matching. If this exhausts the graph and all chosen
/// edges are axial, their binary exponents give a rigorous lower bound
/// on one component of the Pfaffian. Thread zero uses the space reserved
/// for the permutation, which has not been constructed yet.
#[inline(never)]
pub(super) unsafe fn forced_overflow<T: PfScalar>(a: *const T, n: i32, degree: *mut i32) -> bool {
    for i in 0..n {
        *degree.at(i) = 0;
    }
    for j in 1..n {
        for i in 0..j {
            let x = *a.at(i + j * n);
            if !x.finite() {
                return false;
            }
            if x.max_component() != 0.0 {
                *degree.at(i) += 1;
                *degree.at(j) += 1;
            }
        }
    }
    let mut exponent = 0;
    for _ in 0..n / 2 {
        let mut i = 0;
        while i < n && *degree.at(i) != 1 {
            i += 1;
        }
        if i == n {
            return false;
        }
        let mut j = 0;
        while j < n && (j == i || *degree.at(j) == 0 || edge(a, n, i, j).max_component() == 0.0) {
            j += 1;
        }
        if j == n {
            return false;
        }
        let x = edge(a, n, i, j);
        let magnitude = x.max_component();
        if !x.axial() || magnitude < f64::MIN_POSITIVE {
            return false;
        }
        // Finite positive normal. Its unbiased exponent is floor(log2 x).
        exponent += (magnitude.to_bits() >> 52) as i32 - 1023;
        *degree.at(i) = 0;
        *degree.at(j) = 0;
        for k in 0..n {
            if *degree.at(k) != 0 && edge(a, n, j, k).max_component() != 0.0 {
                *degree.at(k) -= 1;
            }
        }
    }
    exponent >= f64::MAX_EXP
}

#[inline(never)]
pub(super) unsafe fn factor_overflow<T: PfScalar>(a: *const T, n: i32) -> bool {
    let mut bad = false;
    for (index, i, j) in plane_cells(n) {
        bad |= i < j && !(*a.at(index)).finite();
    }
    sync_or(bad)
}

// One bit per diagonal factor. Halve only the first index of each large
// upper entry. Halving both ends can amplify subnormal cancellation.
#[inline(always)]
fn bit(i: i32) -> i32 {
    1 << (i & 31)
}

#[inline(always)]
unsafe fn halved(rows: *const i32, i: i32) -> bool {
    *rows.at(i >> 5) & bit(i) != 0
}

#[inline(always)]
unsafe fn multiplier<T: PfScalar>(rows: *const i32, i: i32, j: i32) -> T {
    let shift = i32::from(halved(rows, i)) + i32::from(halved(rows, j));
    T::from_real(match shift {
        0 => 1.0,
        1 => 0.5,
        _ => 0.25,
    })
}

/// With rows null, keep the existing factors and record only proven
/// zeros of the inverse. A direct solve near the overflow limit can
/// amplify roundoff at the same locations as a scaled retry.
#[inline(never)]
pub(super) unsafe fn prepare_rows<T: PfScalar>(
    a: *mut T,
    w: *const T,
    n: i32,
    rows: *mut i32,
    forced: *mut i16,
) -> bool {
    // The pivot search is done. Borrow the tridiagonal workspace until
    // the solve starts, then keep the forced indices in static memory.
    let claimed = dynamic_shared::<i32>();
    for i in block_range(0, (n + 31) / 32) {
        *claimed.at(i) = 0;
        if !rows.is_null() {
            *rows.at(i) = 0;
        }
    }
    for i in block_range(0, n) {
        *forced.at(i) = -1;
    }
    sync();
    let mut bad = false;
    for i in block_range(0, n) {
        let mut needs_shift = false;
        let mut degree = 0;
        let mut partner = 0;
        for j in 0..n {
            if i == j {
                continue;
            }
            let x = edge(w, n, i, j);
            bad |= !x.finite();
            needs_shift |= i < j && large(x);
            if x.max_component() != 0.0 {
                degree += 1;
                partner = j;
            }
        }
        bad |= degree == 0;
        if !rows.is_null() && needs_shift {
            atomic_or(rows.at(i >> 5), bit(i));
        }
        if degree == 1 {
            // A[i,p] B[p,:] = e_i^T. Two distinct rows claiming the same
            // sole neighbor prove that A is singular.
            let mask = bit(partner);
            if atomic_or(claimed.at(partner >> 5), mask) & mask != 0 {
                bad = true;
            } else {
                *forced.at(partner) = i as i16;
            }
        }
    }
    if sync_or(bad) {
        return false;
    }
    if rows.is_null() {
        return true;
    }
    for (index, i, j) in plane_cells(n) {
        if i >= j {
            continue;
        }
        let d = multiplier::<T>(rows, i, j);
        let x = *w.at(index);
        let y = x * d;
        // Require an exact round trip of both components.
        bad |= (y / d - x).max_component() != 0.0;
        *a.at(index) = y;
    }
    !sync_or(bad)
}

impl<T: PfScalar> Plane<T> {
    /// Fold the initial range check into the pivot initialization barrier.
    /// Only exceptional double-precision planes need a copy in W.
    #[inline(always)]
    pub(super) unsafe fn preserve_large<const RETRY: bool>(self) -> bool {
        if T::Real::MAX_EXPONENT != f64::MAX_EXP || RETRY {
            sync();
            return false;
        }
        let Self { a, w, n, .. } = self;
        let mut preserve = false;
        let mut j = 1 + (tid() >> 5);
        while j < n {
            let mut i = tid() & 31;
            while i < j {
                preserve |= large(*a.at(i + j * n));
                i += 32;
            }
            j += block_dim() >> 5;
        }
        if !sync_or(preserve) || n < 4 || n & 1 != 0 {
            return false;
        }
        for (index, i, j) in plane_cells(n) {
            if i < j {
                *w.at(index) = *a.at(index);
            }
        }
        sync();
        true
    }

    /// Pf(A) = Pf(C)/det(D), A^-1 = D C^-1 D. Accumulate on the
    /// Pfaffian since 1/det(D) need not fit by itself.
    #[inline(always)]
    pub(super) unsafe fn restore_scale(self, rows: *const i32, forced: *const i16, failed_pf: T) {
        sync();
        let Self {
            n, pf, status, out, ..
        } = self;
        let solved = *status == 0;
        let mut bad = false;
        if !rows.is_null() && tid() == 0 {
            let mut value = *pf;
            for i in 0..n {
                if halved(rows, i) {
                    value = value * T::from_real(2.0);
                }
            }
            *pf = value;
            bad = solved && (!value.finite() || value.max_component() == 0.0);
        }
        for (index, i, j) in plane_cells(n) {
            let x = *out.at(index);
            let fi = i32::from(*forced.at(i));
            let fj = i32::from(*forced.at(j));
            if solved && x.finite() && ((fi >= 0 && fi != j) || (fj >= 0 && fj != i)) {
                *out.at(index) = T::ZERO;
                continue;
            }
            if rows.is_null() {
                bad |= !x.finite();
            } else {
                let y = x * multiplier::<T>(rows, i, j);
                bad |= !y.finite() || x.lost_component(y);
                *out.at(index) = y;
            }
        }
        if sync_or(bad) {
            if tid() == 0 {
                *status = -1;
                if !rows.is_null() {
                    *pf = failed_pf;
                }
            }
            self.clear_inverse();
        }
    }
}

#[inline(never)]
pub(super) unsafe fn retry_growth<T: PfScalar, L: Layout<T>>(
    a: *mut T,
    w: *mut T,
    out: *mut T,
    pf: *mut T,
    status: *mut i32,
    n: i32,
    forced: *mut i16,
) {
    let rows = shared!(batch_scaled, [i32; 32]).cast::<i32>();
    let plane = Plane {
        a,
        w,
        out,
        pf,
        status,
        n,
    };
    let failed_pf = *pf;
    if !prepare_rows(a, w, n, rows, forced) {
        // Keep the original pivot or range diagnostic.
        if tid() == 0 && *status == 0 {
            *status = -1;
        }
        plane.clear_inverse();
        return;
    }
    plane.attempt::<L, true>(forced);
    plane.restore_scale(rows, forced, failed_pf);
}
