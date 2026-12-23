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

/// Screen the range during pivot initialization, alongside the support
/// check. Only an exceptional double-precision input needs a copy in W.
#[inline(never)]
pub(super) unsafe fn prepare_input<T: PfScalar>(
    a: *mut T,
    w: *mut T,
    n: i32,
    forced: *mut i16,
    exact_ratios: bool,
) -> Support {
    let mut preserve = false;
    let mut wide = false;
    let mut j = 1 + (tid() >> 5);
    while j < n {
        let mut i = tid() & 31;
        while i < j {
            let x = *a.at(i + j * n);
            preserve |= large(x);
            wide |= if T::Real::MAX_EXPONENT == f32::MAX_EXP {
                equilibrate::tiny_edge(x) || x.max_component() >= ldexp(1., 96)
            } else {
                panel::extreme(x)
            };
            i += 32;
        }
        j += block_dim() >> 5;
    }
    let double = T::Real::MAX_EXPONENT == f64::MAX_EXP;
    let shape = if double {
        support::inspect(|i, j| *a.at(i + j * n), n, forced, dynamic_shared(), wide)
    } else {
        Support::Dense
    };
    if (double && shape != Support::Constrained) || !sync_or(wide) {
        return shape;
    }
    let growth = double && sync_or(preserve);
    let mut balanced = false;
    if !growth {
        if double && exact_ratios && isolated::binary_tail(a, n) {
            return shape;
        }
        let (order, scaled) = equilibrate::ordered::<T, false>(a, w, n);
        if order == panel::Order::ScaledRows && equilibrate::cycle::capture(a, n, w.cast()) {
            return Support::Cycle;
        }
        if order != panel::Order::FromStart {
            return if scaled { Support::Balanced } else { shape };
        }
        balanced = scaled;
    }
    for (index, i, j) in plane_cells(n) {
        if i < j {
            *w.at(index) = *a.at(index);
        }
    }
    sync();
    if growth {
        return Support::Preserved;
    }
    // The upper factorization starts at the last column. Avoid forming
    // subnormal multipliers there when the smaller edge can go first.
    // For even n, Pf(-P A P^T) = Pf(A) with P the reversal permutation.
    for (index, i, j) in plane_cells(n) {
        if i < j {
            *a.at(index) = *w.at(n - 1 - j + (n - 1 - i) * n);
        }
    }
    sync();
    if balanced {
        Support::BalancedReversed
    } else {
        Support::Reversed
    }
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
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn retry_growth<T: PfScalar, L: Layout<T>>(
    a: *mut T,
    w: *mut T,
    out: *mut T,
    pf: *mut T,
    status: *mut i32,
    n: i32,
    forced: *mut i16,
    overflow: bool,
    chain: isolated::Minor,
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
    plane.attempt::<L, true>(forced, overflow, chain);
    plane.restore_scale(rows, forced, failed_pf);
}
