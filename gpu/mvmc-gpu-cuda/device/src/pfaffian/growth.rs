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

/// Fold both checks into the pivot initialization barrier. Only an
/// exceptional double-precision input needs a copy in W.
#[inline(never)]
pub(super) unsafe fn prepare_input<T: PfScalar>(
    a: *const T,
    w: *mut T,
    n: i32,
    forced: *mut i16,
) -> Support {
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
    let shape = support::inspect(
        |i, j| *a.at(i + j * n),
        n,
        forced,
        dynamic_shared(),
        preserve,
    );
    if shape != Support::Constrained || !sync_or(preserve) {
        return shape;
    }
    for (index, i, j) in plane_cells(n) {
        if i < j {
            *w.at(index) = *a.at(index);
        }
    }
    sync();
    Support::Preserved
}

#[inline(never)]
unsafe fn scale_upper<T: PfScalar>(a: *mut T, w: *const T, n: i32, rows: *mut i32) -> bool {
    for i in block_range(0, (n + 31) / 32) {
        *rows.at(i) = 0;
    }
    sync();
    let mut bad = false;
    for i in block_range(0, n) {
        let mut needs_shift = false;
        for j in i + 1..n {
            let x = *w.at(i + j * n);
            bad |= !x.finite();
            needs_shift |= large(x);
        }
        if needs_shift {
            atomic_or(rows.at(i >> 5), bit(i));
        }
    }
    if sync_or(bad) {
        return false;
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
        if tid() == 0 {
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
            if solved && x.finite() && support::forced_zero(forced, i, j) {
                *out.at(index) = T::ZERO;
                continue;
            }
            let y = x * multiplier::<T>(rows, i, j);
            bad |= !y.finite() || x.lost_component(y);
            *out.at(index) = y;
        }
        if sync_or(bad) {
            if tid() == 0 {
                *status = -1;
                *pf = failed_pf;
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
    if !scale_upper(a, w, n, rows) {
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
