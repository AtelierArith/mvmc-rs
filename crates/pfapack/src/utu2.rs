// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Port of `extern/Julia-mVMC/PfaPack.jl/src/utu2.jl`, which is itself a
// Julia port of the C++ `ltl2inv` implementations originally written
// by RuQing Xu (@xrq-phys) as part of xrq-phys/Pfaffine
// (https://github.com/xrq-phys/Pfaffine) under the Mozilla Public
// License 2.0. The Rust port preserves the upstream MPL-2.0 license
// per MPL §1.10 (Modifications). See ../../THIRD_PARTY_LICENSES.md.

//! LTL-form post-decomposition helpers.
//!
//! * [`utu2pfa_real`] / [`utu2pfa_complex`] — extract the Pfaffian from
//!   a matrix that has already been put into upper-triangular LTL form
//!   by [`crate::ltl::dsktf2`] / [`crate::ltl::zsktf2`].
//! * [`utu2inv_real`] / [`utu2inv_complex`] — compute the inverse of
//!   the same matrix.
//!
//! The eight-step inverse pipeline mirrors the upstream
//! `deps/invert.tcc:76-118` block in xrq-phys/Pfaffine:
//!
//! ```text
//! 1. M ← I
//! 2. trtri  (invert the unit upper-triangular submatrix A[0..n-1, 1..n])
//! 3. lacpy  (copy upper-triangular block A[0..n-2, 2..n] → M[0..n-2, 1..n-1])
//! 4. extract negated tridiagonal vT[i] = -A[i, i+1]
//! 5. solve the skew-tridiagonal system (sktdsmx)
//! 6. column permutation by iPiv
//! 7. A ← M^T * A  (trmm, M unit upper-triangular)
//! 8. row permutation by iPiv
//! ```
//!
//! For Phase 2 we provide BLAS-free hand-rolled `trtri` and `trmm`
//! versions limited to the unit-upper-triangular case actually used
//! here. They are O(n^3) scalar loops; at the matrix sizes mVMC feeds
//! Pfaffian (a few hundred rows at most), the cost is well below the
//! sampler's own cost.

use num_complex::Complex64;

use crate::backend::{self, BlasScalar};
use crate::mat::SqMat;
use crate::pfaffian::PfafOne;
use crate::PivotIndex1Based;

// ---------------------------------------------------------------------------
// utu2pfa
// ---------------------------------------------------------------------------

/// Extract the Pfaffian from a real upper-triangular LTL form.
pub fn utu2pfa_real(a: &SqMat<'_, f64>, pivots: &[PivotIndex1Based]) -> f64 {
    utu2pfa_generic::<f64>(a, pivots)
}

/// Extract the Pfaffian from a complex upper-triangular LTL form.
pub fn utu2pfa_complex(a: &SqMat<'_, Complex64>, pivots: &[PivotIndex1Based]) -> Complex64 {
    utu2pfa_generic::<Complex64>(a, pivots)
}

fn utu2pfa_generic<T>(a: &SqMat<'_, T>, pivots: &[PivotIndex1Based]) -> T
where
    T: Copy + core::ops::MulAssign + core::ops::Neg<Output = T> + PfafOne + BlasScalar,
{
    let n = a.n();
    if n == 0 {
        return T::pfaf_one();
    }

    let mut pf = T::pfaf_one();
    let mut scale = crate::range::PivotScale::default();
    // Julia: for i in 1:2:(n-1); pfaff *= A[i, i+1]
    let mut i = 0usize;
    while i + 1 < n {
        pf = scale.multiply(pf, a.get(i, i + 1), i + 3 >= n);
        i += 2;
    }

    // Sign from the LTL pivot permutation: each swap flips the sign.
    let mut sign_negative = false;
    for (k, p) in pivots.iter().enumerate() {
        if p.0 != (k as u32) + 1 {
            sign_negative = !sign_negative;
        }
    }
    // Julia returns T(sign) * pfaff, including complex multiplication's
    // signed-zero arithmetic. Unary negation differs on a real-axis result.
    let sign = if sign_negative {
        T::pfaf_zero() - T::pfaf_one()
    } else {
        T::pfaf_one()
    };
    sign * pf
}

// ---------------------------------------------------------------------------
// sktdsmx (internal helper for utu2inv)
// ---------------------------------------------------------------------------

/// Solve T * C = B where T is skew-tridiagonal with sub/super-diagonal
/// entries in `vt` (length n-1). `b` is the input, `c` is the output.
///
/// Matches `sktdsmx!` from `utu2.jl` line-by-line; the Julia version
/// pre-computes the inverses `inv(-vT[i+1])` etc., which we mirror so
/// the floating-point arithmetic order matches.
///
/// Index translation note: Julia uses 1-based indices throughout. The
/// forward/backward helpers below walk Julia indices verbatim and only
/// subtract 1 at the array boundary.
#[allow(clippy::needless_range_loop)]
fn forward_julia_style<T>(vt: &[T], b: &SqMat<'_, T>, c: &mut SqMat<'_, T>)
where
    T: Copy
        + core::ops::Neg<Output = T>
        + core::ops::Mul<Output = T>
        + core::ops::Sub<Output = T>
        + core::ops::Add<Output = T>
        + core::ops::Div<Output = T>
        + PfafOne
        + BlasScalar,
{
    let n = b.n();
    if n == 0 {
        return;
    }
    let b_data = b.as_slice();
    let c_data = c.as_mut_slice();

    // Julia 1-based: vT[1..n-1], B[1..n, 1..n], C[1..n, 1..n].
    //   inv_minus_vT_1 = inv(-vT[1])
    //   C[2, j] = B[1, j] * inv_minus_vT_1  for j in 1..n
    let inv_minus_vt_1 = (-vt[0]).julia_inv();
    let mut base = 0usize;
    let unrolled = n / 4 * 4;
    for _ in (0..unrolled).step_by(4) {
        c_data[base + 1] = b_data[base] * inv_minus_vt_1;
        base += n;
        c_data[base + 1] = b_data[base] * inv_minus_vt_1;
        base += n;
        c_data[base + 1] = b_data[base] * inv_minus_vt_1;
        base += n;
        c_data[base + 1] = b_data[base] * inv_minus_vt_1;
        base += n;
    }
    for _ in unrolled..n {
        c_data[base + 1] = b_data[base] * inv_minus_vt_1;
        base += n;
    }
    // Julia: i_cpp = 2; while i_cpp < n;
    //   inv_minus_vT_i_cpp_1 = inv(-vT[i_cpp+1])
    //   vT_i_cpp = vT[i_cpp]
    //   for j in 1:n;
    //     C[i_cpp + 2, j] = (B[i_cpp + 1, j] - C[i_cpp, j] * vT_i_cpp) * inv_minus_vT_i_cpp_1
    //   i_cpp += 2
    let mut i_julia = 2usize;
    while i_julia < n {
        let inv_minus_vt_ipp1 = (-vt[i_julia]).julia_inv(); // vT[i_cpp+1] (1-based) -> vt[i_cpp+1 - 1] = vt[i_julia]
        let vt_i_julia = vt[i_julia - 1]; // vT[i_cpp] (1-based) -> vt[i_cpp - 1]
        let read_row = i_julia - 1; // C[i_cpp, j] (1-based) -> c[i_julia-1, j]
        let b_row = i_julia; // B[i_cpp + 1, j] (1-based) -> b[i_julia, j]
        let write_row = i_julia + 1; // C[i_cpp + 2, j] (1-based) -> c[i_julia + 1, j]
        let mut base = 0usize;
        let unrolled = n / 4 * 4;
        for _ in (0..unrolled).step_by(4) {
            let cij = c_data[base + read_row];
            let bipij = b_data[base + b_row];
            c_data[base + write_row] = (bipij - cij * vt_i_julia) * inv_minus_vt_ipp1;
            base += n;

            let cij = c_data[base + read_row];
            let bipij = b_data[base + b_row];
            c_data[base + write_row] = (bipij - cij * vt_i_julia) * inv_minus_vt_ipp1;
            base += n;

            let cij = c_data[base + read_row];
            let bipij = b_data[base + b_row];
            c_data[base + write_row] = (bipij - cij * vt_i_julia) * inv_minus_vt_ipp1;
            base += n;

            let cij = c_data[base + read_row];
            let bipij = b_data[base + b_row];
            c_data[base + write_row] = (bipij - cij * vt_i_julia) * inv_minus_vt_ipp1;
            base += n;
        }
        for _ in unrolled..n {
            let cij = c_data[base + read_row];
            let bipij = b_data[base + b_row];
            c_data[base + write_row] = (bipij - cij * vt_i_julia) * inv_minus_vt_ipp1;
            base += n;
        }
        i_julia += 2;
    }
}

#[allow(clippy::needless_range_loop)]
fn backward_julia_style<T>(vt: &[T], b: &SqMat<'_, T>, c: &mut SqMat<'_, T>)
where
    T: Copy
        + core::ops::Mul<Output = T>
        + core::ops::Add<Output = T>
        + core::ops::Div<Output = T>
        + PfafOne
        + BlasScalar,
{
    let n = b.n();
    if n == 0 {
        return;
    }
    let b_data = b.as_slice();
    let c_data = c.as_mut_slice();

    // Julia: vT_n_1 = inv(vT[n - 1])
    //        C[n - 1, j] = B[n, j] * vT_n_1   for j in 1..n
    let inv_vt_nm1 = vt[n - 2].julia_inv(); // vT[n-1] (1-based) -> vt[n-2]
    let mut base = 0usize;
    let unrolled = n / 4 * 4;
    for _ in (0..unrolled).step_by(4) {
        c_data[base + n - 2] = b_data[base + n - 1] * inv_vt_nm1;
        base += n;
        c_data[base + n - 2] = b_data[base + n - 1] * inv_vt_nm1;
        base += n;
        c_data[base + n - 2] = b_data[base + n - 1] * inv_vt_nm1;
        base += n;
        c_data[base + n - 2] = b_data[base + n - 1] * inv_vt_nm1;
        base += n;
    }
    for _ in unrolled..n {
        c_data[base + n - 2] = b_data[base + n - 1] * inv_vt_nm1;
        base += n;
    }
    // Julia: i_cpp = n - 3; while i_cpp >= 1;
    //   inv_vT_i_cpp   = inv(vT[i_cpp])
    //   vT_i_cpp_1     = vT[i_cpp + 1]
    //   for j in 1:n;
    //     C[i_cpp, j] = (B[i_cpp + 1, j] + C[i_cpp + 2, j] * vT_i_cpp_1) * inv_vT_i_cpp
    //   i_cpp -= 2
    if n < 4 {
        return;
    }
    let mut i_julia: isize = (n as isize) - 3;
    while i_julia >= 1 {
        let i = i_julia as usize;
        let inv_vt_i = vt[i - 1].julia_inv(); // vT[i_cpp] (1-based) -> vt[i_cpp - 1]
        let vt_ip1 = vt[i]; // vT[i_cpp + 1] (1-based) -> vt[i_cpp]
        let b_row = i; // B[i_cpp + 1, j] (1-based) -> b[i_cpp, j]
        let read_row = i + 1; // C[i_cpp + 2, j] (1-based) -> c[i_cpp + 1, j]
        let write_row = i - 1; // C[i_cpp, j] (1-based) -> c[i_cpp - 1, j]
        let mut base = 0usize;
        let unrolled = n / 4 * 4;
        for _ in (0..unrolled).step_by(4) {
            let bip = b_data[base + b_row];
            let cip2 = c_data[base + read_row];
            c_data[base + write_row] = (bip + cip2 * vt_ip1) * inv_vt_i;
            base += n;

            let bip = b_data[base + b_row];
            let cip2 = c_data[base + read_row];
            c_data[base + write_row] = (bip + cip2 * vt_ip1) * inv_vt_i;
            base += n;

            let bip = b_data[base + b_row];
            let cip2 = c_data[base + read_row];
            c_data[base + write_row] = (bip + cip2 * vt_ip1) * inv_vt_i;
            base += n;

            let bip = b_data[base + b_row];
            let cip2 = c_data[base + read_row];
            c_data[base + write_row] = (bip + cip2 * vt_ip1) * inv_vt_i;
            base += n;
        }
        for _ in unrolled..n {
            let bip = b_data[base + b_row];
            let cip2 = c_data[base + read_row];
            c_data[base + write_row] = (bip + cip2 * vt_ip1) * inv_vt_i;
            base += n;
        }
        i_julia -= 2;
    }
}

// Keep the original reciprocal multiplication order outside the
// complex quotient overflow window.
pub(crate) fn solve_sktd<T>(vt: &[T], b: &SqMat<'_, T>, c: &mut SqMat<'_, T>)
where
    T: Copy
        + core::ops::Neg<Output = T>
        + core::ops::Mul<Output = T>
        + core::ops::Sub<Output = T>
        + core::ops::Add<Output = T>
        + core::ops::Div<Output = T>
        + PfafOne
        + BlasScalar,
{
    // A normal pivot next to a sufficiently large edge can reach
    // the same boundary as a subnormal pivot (#1458, #1514).
    if T::needs_range_solve(vt) {
        return solve_sktd_direct(vt, b, c, T::pivot_quotient);
    }
    forward_julia_style(vt, b, c);
    backward_julia_style(vt, b, c);
}

#[inline]
fn should_use_panel_trmmt(n: usize) -> bool {
    const PANEL: usize = 64;
    PANEL < n
}

fn fill_lower_from_upper_skew<T>(a: &mut [T], n: usize)
where
    T: Copy + core::ops::Neg<Output = T> + PfafOne + BlasScalar,
{
    // A(i, j) = -A(j, i) for i > j and a zero diagonal. Each strict-lower entry
    // depends only on its own upper mirror, so a column block is filled row by row:
    // the source upper entries of a row are adjacent in one cache line instead of
    // being read with stride `n` per column. Values are the same negations.
    const BLOCK: usize = 8;
    for j0 in (0..n).step_by(BLOCK) {
        let j1 = (j0 + BLOCK).min(n);
        for j in j0..j1 {
            a[j * n + j] = T::pfaf_zero();
        }
        for i in (j0 + 1)..n {
            for j in j0..j1.min(i) {
                a[j * n + i] = -a[i * n + j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// utu2inv (eight-step pipeline)
// ---------------------------------------------------------------------------

/// Compute the inverse of a real skew-symmetric matrix from its
/// upper-triangular LTL form (in-place on `a`), following C
/// `utu2inv`/`sktdsmx` (`ltl2inv/invert.tcc`).
///
/// The tridiagonal solve divides directly instead of multiplying by Julia's
/// reciprocal, and for `n > 64` the 64-column panel product and explicit skew
/// restoration run before the permutations independently of the BLAS backend.
pub fn utu2inv_real(
    a: &mut SqMat<'_, f64>,
    pivots: &[PivotIndex1Based],
    vt: &mut [f64],
    m_work: &mut SqMat<'_, f64>,
) {
    utu2inv_generic::<f64>(a, pivots, vt, m_work, None, true);
}

/// Compute the inverse of a complex skew-symmetric matrix from its
/// upper-triangular LTL form (in-place on `a`).
pub fn utu2inv_complex(
    a: &mut SqMat<'_, Complex64>,
    pivots: &[PivotIndex1Based],
    vt: &mut [Complex64],
    m_work: &mut SqMat<'_, Complex64>,
) {
    utu2inv_generic::<Complex64>(a, pivots, vt, m_work, None, false);
}

/// FSZ inverse with direct tridiagonal divisions and Rust triangular kernels.
/// `divide` specifies the caller's platform complex division arithmetic;
/// the ordinary PfaPack inverse keeps its separate scalar reference path.
pub fn utu2inv_complex_fsz(
    a: &mut SqMat<'_, Complex64>,
    pivots: &[PivotIndex1Based],
    vt: &mut [Complex64],
    m_work: &mut SqMat<'_, Complex64>,
    divide: fn(Complex64, Complex64) -> Complex64,
) {
    utu2inv_generic::<Complex64>(a, pivots, vt, m_work, Some(divide), false);
}

fn solve_sktd_direct<T: BlasScalar>(
    vt: &[T],
    b: &SqMat<'_, T>,
    c: &mut SqMat<'_, T>,
    divide: fn(T, T) -> T,
) {
    let n = b.n();
    for (rhs, out) in b
        .as_slice()
        .chunks_exact(n)
        .zip(c.as_mut_slice().chunks_exact_mut(n))
    {
        solve_column::<T, false>(vt, rhs, out, divide, |_, _, _, _| {});
    }
}

// On replay, keep the original solution up to the first lost product
// in each direction. Its correction must reach all subsequent rows.
fn solve_column<T: BlasScalar, const REPLAY: bool>(
    vt: &[T],
    b: &[T],
    c: &mut [T],
    divide: fn(T, T) -> T,
    mut carry: impl FnMut(usize, T, T, T),
) {
    let n = b.len();
    // Keep the preceding numerator to avoid multiplying a rounded
    // reciprocal at the overflow boundary (#1458, #1514).
    let mut numerator = b[0];
    let mut changed = !REPLAY;
    if changed {
        c[1] = divide(numerator, -vt[0]);
    } else {
        carry(1, numerator, -vt[0], c[1]);
    }
    for i in (2..n).step_by(2) {
        let previous = c[i - 1];
        let previous_num = numerator;
        let (product, exact) =
            previous.pivot_product(numerator, -vt[i - 2], vt[i - 1], b[i], -vt[i]);
        numerator = b[i] - product;
        if changed {
            c[i + 1] = exact.map_or_else(|| divide(numerator, -vt[i]), |x| -x);
        }
        if REPLAY {
            changed |= replay_step(
                b[i],
                (previous, previous_num, -vt[i - 2]),
                -vt[i - 1],
                -vt[i],
                numerator,
                &mut c[i + 1],
                divide,
            );
            carry(i + 1, numerator, -vt[i], c[i + 1]);
        }
    }
    numerator = b[n - 1];
    changed = !REPLAY;
    if changed {
        c[n - 2] = divide(numerator, vt[n - 2]);
    } else {
        carry(n - 2, numerator, vt[n - 2], c[n - 2]);
    }
    for i in (1..n - 2).rev().step_by(2) {
        let previous = c[i + 1];
        let previous_num = numerator;
        let (product, exact) = previous.pivot_product(numerator, vt[i + 1], vt[i], b[i], vt[i - 1]);
        numerator = b[i] + product;
        if changed {
            c[i - 1] = exact.unwrap_or_else(|| divide(numerator, vt[i - 1]));
        }
        if REPLAY {
            changed |= replay_step(
                b[i],
                (previous, previous_num, vt[i + 1]),
                vt[i],
                vt[i - 1],
                numerator,
                &mut c[i - 1],
                divide,
            );
            carry(i - 1, numerator, vt[i - 1], c[i - 1]);
        }
    }
}

// A quotient with both lanes below 2^-1022 and a finite divisor
// implies |numerator lane| < 2 * 2^-1022 * 2^1024 = 8.  Scaling
// by 2^1020 keeps such a lane at most MAX/2 and lifts quotients
// as small as 2^-1576 into the normal range (#1515).
const QUOTIENT_SHIFT: f64 = 0.25 / f64::MIN_POSITIVE;

fn lanes_below<T: BlasScalar>(value: T, bound: f64) -> bool {
    value
        .scale_components()
        .into_iter()
        .all(|x| x.abs() < bound)
}

/// Reevaluate a tensor row entry when a rounded quotient from the
/// previous row would be amplified by a small pivot (#1515). Supply
/// the preceding result, its numerator and divisor, and the signed
/// multiplier in `(rhs + previous * edge) / pivot`.
pub fn recover_tridiagonal_quotient<T: BlasScalar>(
    rhs: T,
    previous: (T, T, T),
    edge: T,
    pivot: T,
) -> Option<T> {
    shifted_step(rhs, previous, edge, pivot, T::julia_div)
}

// Shift the entire next equation by an exact binary factor, keeping
// the caller's division and multiplication order.
#[cold]
fn shifted_step<T: BlasScalar>(
    rhs: T,
    (previous, prev_num, prev_div): (T, T, T),
    edge: T,
    pivot: T,
    divide: fn(T, T) -> T,
) -> Option<T> {
    if !lanes_below(previous, f64::MIN_POSITIVE) || prev_num.scale_components() == [0., 0.] {
        return None;
    }
    // A large edge can restore a quotient that rounded all the way
    // to zero. For a zero RHS, multiply the original numerator first.
    if rhs.scale_components() == [0., 0.]
        && exceeds_one(edge)
        && prev_div.finite()
        && !prev_div.can_amplify()
        && prev_div.scale_components() != [0., 0.]
    {
        let product = prev_num * edge;
        if product.finite() && !lanes_below(product, f64::MIN_POSITIVE) {
            let raised = divide(product, prev_div);
            if raised.finite() {
                let next = divide(raised, pivot);
                if next.finite() {
                    return Some(next);
                }
            }
        }
    }
    if lanes_below(prev_num, 8.)
        && lanes_below(rhs, 8.)
        // A small preceding pivot may already have recovered this
        // value from a rounded numerator (#1467). Only retry a
        // quotient that the preceding pivot could have shrunk.
        && !prev_div.can_amplify()
        && pivot.can_amplify()
        && edge.scale_components() != [0., 0.]
    {
        let d = QUOTIENT_SHIFT;
        let shifted = divide(prev_num * d, prev_div);
        // A complex product of this quotient with a finite edge has
        // two terms per lane of at most MAX/4 each. Adding the scaled
        // RHS (at most MAX/2) therefore stays finite.
        if shifted
            .scale_components()
            .into_iter()
            .all(|x| x.abs() <= 0.25)
            && shifted.scale_components() != (previous * d).scale_components()
        {
            let next = divide(rhs * d + shifted * edge, pivot * d);
            return next.finite().then_some(next);
        }
    }
    None
}

#[cold]
fn replay_step<T: BlasScalar>(
    rhs: T,
    previous: (T, T, T),
    edge: T,
    pivot: T,
    numerator: T,
    result: &mut T,
    divide: fn(T, T) -> T,
) -> bool {
    if let Some(next) = shifted_step(rhs, previous, edge, pivot, divide) {
        *result = next;
        true
    } else {
        crate::range::repair_step(rhs, previous.0, edge, pivot, numerator, result)
    }
}

// A nonfinite numerator can have a representable quotient (#1444),
// and a finite product at the top exponent can lose its smaller
// component (#1514). Replay only affected entries and their dependents.
#[cold]
fn recover_sktd_column<T: BlasScalar>(vt: &[T], b: &[T], c: &mut [T]) {
    let n = c.len();
    let retry = |old: T, changed: bool, prev_num: T, rhs: T, previous: T, edge: T, pivot: T| {
        let zero_rhs = rhs.scale_components() == [0., 0.];
        // Replaying a corrected reciprocal could turn a true overflow
        // back into MAX before panel skew restoration.
        if zero_rhs && !prev_num.is_axis_unit() && (!old.finite() || old.has_top_exponent()) {
            if let Some(value) = crate::range::recover_tridiagonal_product(previous, edge, pivot) {
                return value;
            }
        }
        if !changed && (old.finite() || zero_rhs && pivot.is_axis_unit()) {
            return old;
        }
        let numerator = rhs + previous * edge;
        if numerator.finite() {
            numerator.julia_div(pivot)
        } else {
            // Divide first, preserving genuinely overflowing results.
            rhs.julia_div(pivot) + previous.julia_div(pivot) * edge
        }
    };
    let mut numerator = b[0];
    let mut changed = !c[1].finite();
    if changed {
        c[1] = b[0].julia_div(-vt[0]);
    }
    for i in (2..n).step_by(2) {
        let previous = c[i - 1];
        let (product, exact) =
            previous.pivot_product(numerator, -vt[i - 2], vt[i - 1], b[i], -vt[i]);
        let old = c[i + 1];
        if changed || !old.finite() || old.has_top_exponent() {
            let edge = -vt[i - 1];
            let value = exact.map_or_else(
                || retry(old, changed, numerator, b[i], previous, edge, -vt[i]),
                |x| -x,
            );
            c[i + 1] = value;
            changed = !old.finite() || old.scale_components() != value.scale_components();
        }
        numerator = b[i] - product;
    }
    numerator = b[n - 1];
    changed = !c[n - 2].finite();
    if changed {
        c[n - 2] = b[n - 1].julia_div(vt[n - 2]);
    }
    for i in (1..n - 2).rev().step_by(2) {
        let previous = c[i + 1];
        let (product, exact) = previous.pivot_product(numerator, vt[i + 1], vt[i], b[i], vt[i - 1]);
        let old = c[i - 1];
        if changed || !old.finite() || old.has_top_exponent() {
            let value = exact.unwrap_or_else(|| {
                retry(old, changed, numerator, b[i], previous, vt[i], vt[i - 1])
            });
            c[i - 1] = value;
            changed = !old.finite() || old.scale_components() != value.scale_components();
        }
        numerator = b[i] + product;
    }
}

fn very_large<T: BlasScalar>(x: T) -> bool {
    x.scale_components()
        .into_iter()
        .any(|x| x.abs() > f64::MIN_POSITIVE.sqrt().recip())
}

fn exceeds_one<T: BlasScalar>(x: T) -> bool {
    x.scale_components().into_iter().any(|v| v.abs() > 1.)
}

// A subnormal quotient can also lose bits before multiplication by
// M^T. Carry only the missing fraction of one subnormal quantum. Each
// scaled remainder lane is bounded by 2^-54, so even a complex product
// with MAX has finite terms and sum before undoing the shift.
#[cold]
fn quotient_remainder<T: BlasScalar>(num: T, d: T, q: T, divide: fn(T, T) -> T) -> Option<T> {
    // The large pivot may occur earlier in the recurrence. At this
    // step even a moderate divisor can shrink an already small RHS.
    if d.can_amplify()
        || num.scale_components() == [0., 0.]
        || !lanes_below(num, 8.)
        || !lanes_below(q, f64::MIN_POSITIVE)
    {
        return None;
    }
    let shift = QUOTIENT_SHIFT;
    let rem = divide(num * shift, d) - q * shift;
    let lanes = rem.scale_components();
    (lanes != [0., 0.]
        && lanes
            .into_iter()
            .all(|x| x.abs() <= f64::from_bits(1) * shift))
    .then_some(rem)
}

#[cold]
fn restore_terms<T: BlasScalar>(
    terms: &[(usize, usize, T, T)],
    m: &SqMat<'_, T>,
    a: &mut SqMat<'_, T>,
    pivots: Option<&[PivotIndex1Based]>,
) {
    let n = a.n();
    for &(k, j, q, rem) in terms {
        // Panel TRMM computes only the upper triangle, before swaps.
        // Full TRMM runs after the column swaps and before row swaps.
        let mut dst = j;
        let last = if let Some(pivots) = pivots {
            for (i, p) in pivots.iter().enumerate().take(n) {
                let q = p.0 as usize - 1;
                if dst == i {
                    dst = q;
                } else if dst == q {
                    dst = i;
                }
            }
            n
        } else {
            j
        };
        for i in k + 1..last {
            let x = m.get(k, i);
            if i == j || !exceeds_one(x) || !x.finite() {
                continue;
            }
            if very_large(x) {
                let change = (x * rem) * (1. / QUOTIENT_SHIFT);
                if change.scale_components() != [0., 0.] {
                    a.set(i, dst, a.get(i, dst) + change);
                }
            } else {
                // Even a multiplier of 6 can turn a fraction of a
                // quantum into several. If this product accounts for
                // the entire subnormal result, form it in the lifted
                // units and round just once. The lifted quotient is
                // bounded by 1/4 and each multiplier lane by 2^511.
                let old = a.get(i, dst);
                if lanes_below(old, f64::MIN_POSITIVE)
                    && old.scale_components() == (x * q).scale_components()
                {
                    let product = x * (q * QUOTIENT_SHIFT + rem);
                    let value = product * (1. / QUOTIENT_SHIFT);
                    if value.scale_components() != old.scale_components() {
                        a.set(i, dst, value);
                    }
                }
            }
        }
    }
}

#[cold]
fn replay_columns<T: BlasScalar>(
    vt: &[T],
    m: &SqMat<'_, T>,
    a: &mut SqMat<'_, T>,
    divide: fn(T, T) -> T,
    tiny_edge: bool,
) -> Vec<(usize, usize, T, T)> {
    let n = a.n();
    let mut terms = Vec::new();
    // A large divisor can leave a column with only ordinary
    // entries and a zero that should be amplified later.
    let huge = vt.iter().step_by(2).copied().any(very_large);
    for (j, (b, c)) in m
        .as_slice()
        .chunks_exact(n)
        .zip(a.as_mut_slice().chunks_exact_mut(n))
        .enumerate()
    {
        if tiny_edge || huge || c.iter().copied().any(crate::range::tiny_factor) {
            solve_column::<T, true>(vt, b, c, divide, |k, num, d, q| {
                if !huge {
                    return;
                }
                let Some(rem) = quotient_remainder(num, d, q, divide) else {
                    return;
                };
                if (k + 1..n).any(|i| i != j && exceeds_one(m.get(k, i))) {
                    terms.push((k, j, q, rem));
                }
            });
        }
    }
    terms
}

fn utu2inv_generic<T>(
    a: &mut SqMat<'_, T>,
    pivots: &[PivotIndex1Based],
    vt: &mut [T],
    m: &mut SqMat<'_, T>,
    fsz: Option<fn(T, T) -> T>,
    c_real: bool,
) where
    T: BlasScalar,
{
    let n = a.n();
    assert_eq!(m.n(), n);
    assert_eq!(vt.len(), n - 1);

    // Step 1: M <- I.
    //
    // Match the authoritative C workspace contract: every entry is reset.
    // Step 3 only copies into columns 1..n-2; the final strict-upper column
    // must also be zero before the skew-tridiagonal solve reads M.
    let m_data = m.as_mut_slice();
    m_data.fill(T::pfaf_zero());
    for i in 0..n {
        m_data[i * n + i] = T::pfaf_one();
    }

    // Step 2: trtri on the unit upper-triangular submatrix A[0..n-1, 1..n].
    // (n-1) x (n-1) submatrix in zero-based; in the upstream this is the
    // sub-block that lives in the strict upper triangle of A together
    // with implicit unit diagonal entries.
    if n > 1 {
        // The submatrix is unit upper triangular if we treat A[i, i+1]
        // (the diagonal of the submatrix) as 1. But in the upstream
        // (PfaPack.jl line 130) the call is
        //   trtri!('U', 'U', @view(A[1:n-1, 2:n]))
        // which is `LAPACK.trtri!('U' upper, 'U' unit diagonal,
        // submatrix)`. So the submatrix is *interpreted* as unit upper
        // triangular (diagonal is forced to 1); we replicate that with
        // our own implementation.
        let lda = a.lda();
        if fsz.is_some() {
            T::fsz_trtri(a.as_mut_slice(), lda, n - 1);
        } else {
            backend::trtri_uu_inplace::<T>(a.as_mut_slice(), lda, 0, 1, n - 1);
        }
    }

    // Step 3: lacpy -- copy upper-triangular block A[0..n-2, 2..n]
    //                  -> M[0..n-2, 1..n-1].
    // Julia: for j_rel in 1:n-2; for i_rel in 1:j_rel; M[i_rel, j_rel+1] = A[i_rel, j_rel+2]
    // 0-based: for jr in 0..n-2; for ir in 0..=jr; m[ir, jr+1] = a[ir, jr+2]
    if n > 2 {
        let a_data = a.as_slice();
        let m_data = m.as_mut_slice();
        for jr in 0..(n - 2) {
            let src_col = (jr + 2) * n;
            let dst_col = (jr + 1) * n;
            m_data[dst_col..=(dst_col + jr)].copy_from_slice(&a_data[src_col..=(src_col + jr)]);
        }
    }

    // Step 4: vT[i] = -A[i, i+1]  (0-based: vt[i] = -a[i, i+1] for i in 0..n-1)
    let a_data = a.as_slice();
    for i in 0..(n - 1) {
        vt[i] = -a_data[(i + 1) * n + i];
    }

    // Step 5: skew-tridiagonal solve (input M, output A).
    // Julia: sktdsmx!(n, vT, M, A)  -- B=M, C=A.
    //
    // We pass `m` by shared reference and `a` by mutable reference;
    // the helper only writes into the output (`a`).
    if let Some(divide) = fsz {
        solve_sktd_direct(vt, m, a, divide);
    } else if c_real {
        T::solve_sktd_c_real(vt, m.as_slice(), a.as_mut_slice(), n);
    } else {
        solve_sktd::<T>(vt, m, a);
    }

    // Detect a possible tiny factor after the fast solve, including
    // the AVX2 path. A rounded product can become a normal value again
    // after division, so neither finiteness nor the final range suffices.
    let mut terms = Vec::new();
    let amplified_edge = n >= 4
        && vt.iter().step_by(2).copied().any(very_large)
        && vt.iter().skip(1).step_by(2).copied().any(exceeds_one);
    if n >= 4 && (amplified_edge || vt.iter().step_by(2).any(|x| x.can_amplify())) {
        let tiny_edge = vt
            .iter()
            .skip(1)
            .step_by(2)
            .copied()
            .any(crate::range::tiny_factor);
        let tiny_entry = || {
            a.as_slice()
                .iter()
                .fold(false, |found, &x| found | crate::range::tiny_factor(x))
        };
        if amplified_edge || tiny_edge || tiny_entry() {
            let divide = fsz.unwrap_or(if c_real {
                T::julia_div
            } else {
                T::pivot_quotient
            });
            terms = replay_columns(vt, m, a, divide, tiny_edge);
        }
    }

    // Nonfinite values propagate to the end of the recurrence,
    // even through a zero edge (#1444). Check interior entries also
    // when a large complex edge could hide cancellation (#1514).
    let large_products = n >= 6
        && vt
            .iter()
            .skip(1)
            .step_by(2)
            .any(|z| z.large_product_factor());
    for (b, c) in m
        .as_slice()
        .chunks_exact(n)
        .zip(a.as_mut_slice().chunks_exact_mut(n))
    {
        if !c[0].finite()
            || !c[n - 1].finite()
            || large_products && c.iter().any(|z| z.has_top_exponent())
        {
            recover_sktd_column(vt, b, c);
        }
    }

    let panel_trmmt = should_use_panel_trmmt(n);
    if panel_trmmt {
        // Mirrors deps/invert.tcc::utu2inv: for large matrices, compute only
        // the upper-triangular part of M^T * A by 64-column panels, then
        // restore skew-symmetry before applying the pivot permutations.
        backend::trmmt_upper_lutu::<T>(m.as_slice(), a.as_mut_slice(), n);
        if !terms.is_empty() {
            restore_terms(&terms, m, a, None);
        }
        fill_lower_from_upper_skew::<T>(a.as_mut_slice(), n);
    }

    // Step 6: column permutation by iPiv (forward direction).
    // Julia: for j in 1:n; target = iPiv[j]; if target != j; swap cols.
    let a_data = a.as_mut_slice();
    for (j, pivot) in pivots.iter().enumerate().take(n) {
        let target = (pivot.0 as usize) - 1;
        if target != j {
            swap_columns(a_data, n, j, target);
        }
    }

    // Step 7: A <- M^T * A   (trmm, M unit upper-triangular)
    if !panel_trmmt {
        let n_local = a.n();
        if fsz.is_some() {
            T::fsz_trmm(m.as_slice(), a.as_mut_slice(), n_local);
        } else {
            backend::trmm_lutu::<T>(m.as_slice(), a.as_mut_slice(), n_local);
        }
        if !terms.is_empty() {
            restore_terms(&terms, m, a, Some(pivots));
        }
    }

    // Step 8: row permutation by iPiv (forward direction, sequential).
    // Each column receives the same row swaps in the same order as C's row-wise
    // `swap(n, &A(i,0), ldA, ...)` loop; columns are independent, so applying the
    // whole sequence per contiguous column moves identical values without
    // touching every column once per pivot.
    permute_rows_forward(a.as_mut_slice(), n, pivots);
}

/// Apply the forward row interchanges `i <-> pivots[i] - 1` (in increasing `i`)
/// to every column of a column-major `n`-row matrix.
fn permute_rows_forward<T>(data: &mut [T], n: usize, pivots: &[PivotIndex1Based]) {
    let pivots = &pivots[..n];
    if pivots
        .iter()
        .enumerate()
        .all(|(i, pivot)| pivot.0 as usize - 1 == i)
    {
        return;
    }
    for col in data.chunks_exact_mut(n) {
        for (i, pivot) in pivots.iter().enumerate() {
            let target = (pivot.0 as usize) - 1;
            if target != i {
                col.swap(i, target);
            }
        }
    }
}

/// Swap whole columns `x != y` of a column-major `n`-row matrix.
#[inline]
fn swap_columns<T>(data: &mut [T], n: usize, x: usize, y: usize) {
    let (lo, hi) = if x < y { (x, y) } else { (y, x) };
    let (head, tail) = data.split_at_mut(hi * n);
    head[lo * n..(lo + 1) * n].swap_with_slice(&mut tail[..n]);
}

/// Real C-order skew-tridiagonal solve (`sktdsmx` with direct divisions) over
/// column-major `b` -> `c`. Four columns advance together: the columns are
/// independent, so their serial division chains overlap. Every entry is produced by
/// the same sequence of operations as [`solve_sktd_direct`] with `x / y`.
#[cfg_attr(target_arch = "x86_64", allow(unsafe_code))]
pub(crate) fn solve_sktd_c_real_f64(vt: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    debug_assert!(n >= 2 && b.len() >= n * n && c.len() >= n * n && vt.len() >= n - 1);
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && n.is_multiple_of(2) && std::arch::is_x86_feature_detected!("avx2") {
        done = n / 8 * 8;
        assert!(b.len() >= n * n && c.len() >= n * n && vt.len() >= n - 1);
        // SAFETY: AVX2 was detected at runtime; the slices hold n columns of n
        // entries and `done <= n` columns are read from `b` and written to `c`.
        unsafe { solve_sktd_c_real_f64_avx2(vt, b, c, n, done) };
    }
    solve_sktd_c_real_f64_columns(vt, &b[done * n..n * n], &mut c[done * n..n * n], n);
}

/// Scalar body of [`solve_sktd_c_real_f64`] over the whole columns in `b`/`c`.
fn solve_sktd_c_real_f64_columns(vt: &[f64], b: &[f64], c: &mut [f64], n: usize) {
    let mut b_groups = b.chunks_exact(4 * n);
    let mut c_groups = c.chunks_exact_mut(4 * n);
    for (bg, cg) in (&mut b_groups).zip(&mut c_groups) {
        let (b0, br) = bg.split_at(n);
        let (b1, br) = br.split_at(n);
        let (b2, b3) = br.split_at(n);
        let (c0, cr) = cg.split_at_mut(n);
        let (c1, cr) = cr.split_at_mut(n);
        let (c2, c3) = cr.split_at_mut(n);
        let bs = [b0, b1, b2, b3];
        let cs = [c0, c1, c2, c3];
        let d0 = -vt[0];
        for w in 0..4 {
            cs[w][1] = bs[w][0] / d0;
        }
        for i in (2..n).step_by(2) {
            let (v, d) = (vt[i - 1], -vt[i]);
            for w in 0..4 {
                cs[w][i + 1] = (bs[w][i] - cs[w][i - 1] * v) / d;
            }
        }
        let dn = vt[n - 2];
        for w in 0..4 {
            cs[w][n - 2] = bs[w][n - 1] / dn;
        }
        for i in (1..n - 2).rev().step_by(2) {
            let (v, d) = (vt[i], vt[i - 1]);
            for w in 0..4 {
                cs[w][i - 1] = (bs[w][i] + cs[w][i + 1] * v) / d;
            }
        }
    }
    for (bc, cc) in b_groups
        .remainder()
        .chunks_exact(n)
        .zip(c_groups.into_remainder().chunks_exact_mut(n))
    {
        cc[1] = bc[0] / -vt[0];
        for i in (2..n).step_by(2) {
            cc[i + 1] = (bc[i] - cc[i - 1] * vt[i - 1]) / -vt[i];
        }
        cc[n - 2] = bc[n - 1] / vt[n - 2];
        for i in (1..n - 2).rev().step_by(2) {
            cc[i - 1] = (bc[i] + cc[i + 1] * vt[i]) / vt[i - 1];
        }
    }
}

/// AVX2 form of [`solve_sktd_c_real_f64`] for the first `cols` (a multiple of
/// eight) columns: two four-column vectors advance together. Lanes are columns, so
/// every entry sees the same IEEE subtract/add, multiply and division as the
/// scalar recurrence (no FMA, no reciprocal); vector division is correctly rounded.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn solve_sktd_c_real_f64_avx2(vt: &[f64], b: &[f64], c: &mut [f64], n: usize, cols: usize) {
    use core::arch::x86_64::*;
    debug_assert!(n >= 8 && n.is_multiple_of(2) && cols.is_multiple_of(8) && cols <= n);
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    // Row `i` of columns j..j+4 (stride n); all indices are below n*n.
    let load = |j: usize, i: usize| {
        _mm256_set_pd(
            *bp.add((j + 3) * n + i),
            *bp.add((j + 2) * n + i),
            *bp.add((j + 1) * n + i),
            *bp.add(j * n + i),
        )
    };
    let store = |j: usize, i: usize, v: __m256d| {
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), v);
        for (w, lane) in lanes.into_iter().enumerate() {
            *cp.add((j + w) * n + i) = lane;
        }
    };
    for j in (0..cols).step_by(8) {
        let d0 = _mm256_set1_pd(-vt[0]);
        let mut pa = _mm256_div_pd(load(j, 0), d0);
        let mut pb = _mm256_div_pd(load(j + 4, 0), d0);
        store(j, 1, pa);
        store(j + 4, 1, pb);
        for i in (2..n).step_by(2) {
            let v = _mm256_set1_pd(vt[i - 1]);
            let d = _mm256_set1_pd(-vt[i]);
            pa = _mm256_div_pd(_mm256_sub_pd(load(j, i), _mm256_mul_pd(pa, v)), d);
            pb = _mm256_div_pd(_mm256_sub_pd(load(j + 4, i), _mm256_mul_pd(pb, v)), d);
            store(j, i + 1, pa);
            store(j + 4, i + 1, pb);
        }
        let dn = _mm256_set1_pd(vt[n - 2]);
        pa = _mm256_div_pd(load(j, n - 1), dn);
        pb = _mm256_div_pd(load(j + 4, n - 1), dn);
        store(j, n - 2, pa);
        store(j + 4, n - 2, pb);
        for i in (1..n - 2).rev().step_by(2) {
            let v = _mm256_set1_pd(vt[i]);
            let d = _mm256_set1_pd(vt[i - 1]);
            pa = _mm256_div_pd(_mm256_add_pd(load(j, i), _mm256_mul_pd(pa, v)), d);
            pb = _mm256_div_pd(_mm256_add_pd(load(j + 4, i), _mm256_mul_pd(pb, v)), d);
            store(j, i - 1, pa);
            store(j + 4, i - 1, pb);
        }
    }
}

// trtri('U', 'U', submatrix) -- invert in place the (sz x sz) unit
// upper-triangular submatrix anchored at A[row0..row0+sz, col0..col0+sz].
//
// Local trtri_uu / trmm_left_upper_unit_transpose helpers were
// replaced by `backend::trtri_uu_inplace` and `backend::trmm_lutu`.
// See `crates/pfapack/src/backend.rs` for the two implementations

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ltl::{dsktf2, zsktf2};
    use approx::assert_relative_eq;

    fn random_skew_real(n: usize, seed: u64) -> Vec<f64> {
        // Deterministic small LCG to avoid pulling in `rand`.
        let mut s = seed.wrapping_add(0xdeadbeef);
        let mut next = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map upper 32 bits to (-1, 1).
            let bits = (s >> 32) as u32;
            (bits as f64 / u32::MAX as f64) * 2.0 - 1.0
        };
        let mut buf = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..j {
                let v = next();
                buf[j * n + i] = v;
                buf[i * n + j] = -v;
            }
        }
        buf
    }

    #[test]
    fn utu2inv_then_multiply_equals_identity_real() {
        for n in [4usize, 6, 8] {
            let orig = random_skew_real(n, 12345 + n as u64);
            let mut a = orig.clone();
            let mut m_buf = vec![0.0; n * n];
            let mut vt = vec![0.0; n - 1];
            let mut piv = vec![PivotIndex1Based(0); n];
            {
                let mut sm = SqMat::new(&mut a, n);
                dsktf2(&mut sm, &mut piv).unwrap();
            }
            // Compute the inverse into `a`.
            {
                let mut sm = SqMat::new(&mut a, n);
                let mut mm = SqMat::new(&mut m_buf, n);
                utu2inv_real(&mut sm, &piv, &mut vt, &mut mm);
            }
            // Verify orig * a == I to within tolerance.
            let mut prod = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        // Column-major access:
                        //   M[i, j] = data[j * n + i]
                        // (orig * a)[i, j] = sum_k orig[i, k] * a[k, j]
                        let orig_ik = orig[k * n + i];
                        let a_kj = a[j * n + k];
                        acc += orig_ik * a_kj;
                    }
                    prod[j * n + i] = acc;
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert_relative_eq!(prod[j * n + i], want, epsilon = 1e-9);
                }
            }
        }
    }

    #[test]
    fn utu2inv_complex_round_trip() {
        let n = 6;
        // Random complex skew matrix via the real builder + i * (independent).
        let re = random_skew_real(n, 1234);
        let im = random_skew_real(n, 5678);
        let orig: Vec<Complex64> = (0..n * n).map(|k| Complex64::new(re[k], im[k])).collect();
        let mut a = orig.clone();
        let mut m_buf = vec![Complex64::new(0.0, 0.0); n * n];
        let mut vt = vec![Complex64::new(0.0, 0.0); n - 1];
        let mut piv = vec![PivotIndex1Based(0); n];
        {
            let mut sm = SqMat::new(&mut a, n);
            zsktf2(&mut sm, &mut piv).unwrap();
        }
        {
            let mut sm = SqMat::new(&mut a, n);
            let mut mm = SqMat::new(&mut m_buf, n);
            utu2inv_complex(&mut sm, &piv, &mut vt, &mut mm);
        }
        // Check orig * a == I.
        for i in 0..n {
            for j in 0..n {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..n {
                    // Column-major: a[k, j] -> a[j * n + k]
                    acc += orig[k * n + i] * a[j * n + k];
                }
                let want = if i == j {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
                assert_relative_eq!(acc.re, want.re, epsilon = 1e-9);
                assert_relative_eq!(acc.im, want.im, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn complex_tridiagonal_recovery_propagates_across_nonzero_edges() {
        // An already tridiagonal factor with U = I isolates the solve.
        // A01*A23 = 1 in either order. The inverse has A^-1[3,0] = y
        // and A^-1[5,0] = 2y. The second entry needs the recovered first.
        let small = Complex64::new(0., f64::MIN_POSITIVE);
        let large = Complex64::new(0., -2_f64.powi(1022));
        let y = Complex64::new(8., -4.);
        let pivots = [1, 2, 3, 4, 5, 6].map(PivotIndex1Based);
        for (x, t) in [(small, large), (large, small)] {
            let mut data = [Complex64::ZERO; 36];
            let mut a = SqMat::new(&mut data, 6);
            for (i, v) in [x, y, t, 2.0.into(), Complex64::ONE]
                .into_iter()
                .enumerate()
            {
                a.set(i, i + 1, v);
            }
            utu2inv_complex(
                &mut a,
                &pivots,
                &mut [Complex64::ZERO; 5],
                &mut SqMat::new(&mut [Complex64::ZERO; 36], 6),
            );
            assert!(a.as_slice().iter().all(|z| z.is_finite()));
            // All factors are dyadic, with at most three recurrence steps.
            for (i, expected) in [(3, y), (5, 2. * y)] {
                let tol = 8. * f64::EPSILON * expected.norm();
                assert!((a.get(i, 0) - expected).norm() <= tol);
                assert!((a.get(0, i) + expected).norm() <= tol);
            }
        }
    }

    #[test]
    fn real_c_order_tridiagonal_solve_matches_direct_reference_bitwise() {
        // Four-column interleaving, remainder columns and the generic slice
        // default must reproduce the per-entry `x / y` reference exactly.
        for n in [2usize, 4, 6, 8, 10, 14, 16, 18, 20, 24, 32, 34, 128] {
            let b_buf = random_skew_real(n, 99 + n as u64);
            let vt: Vec<f64> = random_skew_real(n, 7 + n as u64)[n..2 * n - 1].to_vec();
            let mut b_ref = b_buf.clone();
            let mut want = vec![0.0; n * n];
            {
                let b = SqMat::new(&mut b_ref, n);
                let mut c = SqMat::new(&mut want, n);
                solve_sktd_direct(&vt, &b, &mut c, |x: f64, y: f64| x / y);
            }
            let mut got = vec![0.0; n * n];
            solve_sktd_c_real_f64(&vt, &b_buf, &mut got, n);
            let mut generic = vec![0.0; n * n];
            <Complex64 as BlasScalar>::solve_sktd_c_real(
                &vt.iter()
                    .map(|&x| Complex64::new(x, 0.0))
                    .collect::<Vec<_>>(),
                &b_buf
                    .iter()
                    .map(|&x| Complex64::new(x, 0.0))
                    .collect::<Vec<_>>(),
                &mut vec![Complex64::new(0.0, 0.0); n * n],
                n,
            );
            <f64 as BlasScalar>::solve_sktd_c_real(&vt, &b_buf, &mut generic, n);
            for i in 0..n * n {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "n={n} entry {i}");
                assert_eq!(generic[i].to_bits(), want[i].to_bits(), "n={n} entry {i}");
            }
        }
    }

    #[test]
    fn column_wise_row_permutation_matches_c_row_swaps() {
        // C applies `swap(n, &A(i,0), ldA, &A(iPiv[i]-1,0), ldA)` for increasing i.
        // Repeated, chained and identity pivots must move exactly the same values.
        for n in [1usize, 2, 5, 8, 17, 64] {
            let base: Vec<f64> = (0..n * n).map(|k| k as f64 - 0.5).collect();
            let pivots: Vec<PivotIndex1Based> = (0..n)
                .map(|i| {
                    let target = match i % 4 {
                        0 => (i + 3).min(n - 1),
                        1 => i,
                        2 => i / 2,
                        _ => n - 1,
                    };
                    PivotIndex1Based(target as u32 + 1)
                })
                .collect();
            let mut want = base.clone();
            for (i, pivot) in pivots.iter().enumerate() {
                let target = pivot.0 as usize - 1;
                if target != i {
                    for j in 0..n {
                        want.swap(j * n + i, j * n + target);
                    }
                }
            }
            let mut got = base.clone();
            permute_rows_forward(&mut got, n, &pivots);
            assert_eq!(got, want, "n={n}");
            let identity: Vec<PivotIndex1Based> =
                (0..n).map(|i| PivotIndex1Based(i as u32 + 1)).collect();
            let mut same = base.clone();
            permute_rows_forward(&mut same, n, &identity);
            assert_eq!(same, base, "n={n} identity");
        }
    }

    #[test]
    fn blocked_skew_lower_fill_matches_columnwise_reference() {
        for n in [1usize, 2, 7, 8, 9, 16, 23, 64] {
            let base: Vec<f64> = (0..n * n).map(|k| (k as f64).sin()).collect();
            let mut want = base.clone();
            for j in 0..n {
                want[j * n + j] = 0.0;
                for i in (j + 1)..n {
                    want[j * n + i] = -want[i * n + j];
                }
            }
            let mut got = base.clone();
            fill_lower_from_upper_skew::<f64>(&mut got, n);
            for k in 0..n * n {
                assert_eq!(got[k].to_bits(), want[k].to_bits(), "n={n} entry {k}");
            }
        }
    }
}
