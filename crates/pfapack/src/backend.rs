//! Pure Rust matrix kernels for LTL and Pfaffian calculations.
//! Only the four kernels actually invoked by `pfaffian.rs`, `ltl.rs`,
//! and `utu2.rs` are exposed:
//!
//! | kernel | upstream call | semantics |
//! |---|---|---|
//! | [`skr2_neg`] | two `BLAS.ger!` calls | `A += α (x yᵀ − y xᵀ)` |
//! | [`scal_strided`] | `BLAS.scal!` | `x ← α · x` |
//! | [`trtri_uu_inplace`] | `LAPACK.trtri!('U','U', view)` | unit-upper triangular inverse |
//! | [`trmm_lutu`] | `BLAS.trmm!('L','U','T','U', 1.0, M, A)` | `A ← Mᵀ · A` |
//!
use num_complex::Complex64;

/// Scalar types supported by the matrix kernels.
pub trait BlasScalar:
    Copy
    + core::ops::Neg<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::AddAssign
    + core::ops::MulAssign
    + core::ops::Div<Output = Self>
    + crate::pfaffian::PfafOne
    + crate::range::ScaleScalar
    + BlasKernels
{
    /// Check individual components without squaring or summing them.
    fn finite(self) -> bool;
    fn fsz_trtri(a: &mut [Self], lda: usize, n: usize) {
        trtri_uu_inplace(a, lda, 0, 1, n);
    }
    fn fsz_trmm(m: &[Self], a: &mut [Self], n: usize) {
        trmm_lutu(m, a, n);
    }
    /// C-order skew-tridiagonal solve with direct divisions over column-major slices.
    fn solve_sktd_c_real(vt: &[Self], b: &[Self], c: &mut [Self], n: usize) {
        for (bc, cc) in b[..n * n]
            .chunks_exact(n)
            .zip(c[..n * n].chunks_exact_mut(n))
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
    /// Reciprocal using the Julia scalar operation.
    fn julia_inv(self) -> Self;
    /// Division using the Julia scalar operation.
    fn julia_div(self, rhs: Self) -> Self;
    /// A rounded reciprocal can hide overflow in a subsequent complex product.
    fn needs_range_solve(_vt: &[Self]) -> bool {
        false
    }
    fn pivot_quotient(self, rhs: Self) -> Self {
        self * rhs.julia_inv()
    }
    /// Return the product with the edge. When the next RHS is zero,
    /// also return the product divided by the next pivot if that ratio
    /// needs a direct evaluation to preserve the overflow boundary.
    fn pivot_product(
        self,
        _numerator: Self,
        _pivot: Self,
        edge: Self,
        _rhs: Self,
        _next: Self,
    ) -> (Self, Option<Self>) {
        (self * edge, None)
    }
}

impl BlasScalar for f64 {
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn solve_sktd_c_real(vt: &[Self], b: &[Self], c: &mut [Self], n: usize) {
        crate::utu2::solve_sktd_c_real_f64(vt, b, c, n);
    }
    fn julia_inv(self) -> Self {
        1.0 / self
    }
    fn julia_div(self, rhs: Self) -> Self {
        self / rhs
    }
}
impl BlasScalar for Complex64 {
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn julia_inv(self) -> Self {
        crate::julia_complex::reciprocal(self)
    }
    fn julia_div(self, rhs: Self) -> Self {
        crate::julia_complex::divide(self, rhs)
    }
    fn needs_range_solve(vt: &[Self]) -> bool {
        // Either sweep may apply an axis pivot before the complex one.
        // Include the amplified edge in the bound for the direct solve.
        let mut max_edge = 0_f64;
        let mut min_axis = 1_f64;
        for (i, &z) in vt.iter().enumerate() {
            let peak = z.re.abs().max(z.im.abs());
            if i % 2 == 1 {
                max_edge = max_edge.max(peak);
            } else if peak != 0. && (z.re == 0. || z.im == 0.) {
                min_axis = min_axis.min(peak);
            }
        }
        let max_edge = max_edge / min_axis;
        vt.iter()
            .step_by(2)
            .any(|&w| crate::julia_complex::needs_range_check(w, max_edge))
    }
    fn pivot_quotient(self, rhs: Self) -> Self {
        crate::julia_complex::range_quotient(self, rhs).unwrap_or_else(|| self * rhs.julia_inv())
    }
    fn pivot_product(
        self,
        numerator: Self,
        pivot: Self,
        edge: Self,
        rhs: Self,
        next: Self,
    ) -> (Self, Option<Self>) {
        use crate::julia_complex::{binary_step, range_quotient, unit_divisor};
        let Some(w) = unit_divisor(numerator, pivot).filter(|_| self.is_finite()) else {
            return (self * edge, None);
        };
        let quotient = if rhs == Self::ZERO {
            binary_step(w, edge, next)
        } else {
            None
        };
        (
            range_quotient(edge, w).unwrap_or_else(|| self * edge),
            quotient,
        )
    }
}

// ---------------------------------------------------------------------------
// skr2_neg: A += α (x yᵀ − y xᵀ)  (skew-symmetric rank-2 update)
// ---------------------------------------------------------------------------
//
// Mirrors the Julia idiom inside both `pfaffian_ltl!` and `julia_dsktf2!`:
//
//     BLAS.ger!( α, x, y, Asub)
//     BLAS.ger!(-α, y, x, Asub)
//
// Asub is column-major, n_rows × n_cols, and lives inside a larger column-
// major buffer with leading dimension `lda`. `x` and `y` are length-n_rows
// vectors stored contiguously in their own column of that buffer (stride 1).
//
// The scalar implementation walks the dense block.

// `skr2_neg` (offset-based variant) was the original entry point but
// is currently unused: every caller has to gather `x` / `y` from
// non-unit strides, so `skr2_neg_vec` is the only call site. Drop the
// dead in-place variant to keep the surface area minimal; bring back
// from git history if a true stride-1 caller appears.

/// Variant of [`skr2_neg`] that takes `x` / `y` as separately-owned
/// contiguous slices instead of offsets into the matrix buffer.
///
/// Used by callers that have to gather `x` / `y` from non-unit strides
/// (e.g. `pfaffian_ltl_generic`, where `tau` is a row of A).
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn skr2_neg_vec<T: BlasScalar>(
    a: &mut [T],
    lda: usize,
    a_row0: usize,
    a_col0: usize,
    n: usize,
    alpha: T,
    x: &mut [T],
    y: &mut [T],
) {
    if n == 0 {
        return;
    }
    assert!(x.len() >= n && y.len() >= n, "skr2_neg_vec: x/y too short");
    T::skr2_neg_vec(a, lda, a_row0, a_col0, n, alpha, x, y);
}

/// `x ← α · x` for a contiguous strided slice (stride 1, length `n`).
pub fn scal_strided<T: BlasScalar>(x: &mut [T], n: usize, alpha: T) {
    if n == 0 {
        return;
    }
    T::scal_strided(x, n, alpha);
}

/// In-place inverse of an `n × n` unit-upper-triangular block, mirroring
/// `LAPACK.trtri!('U','U', view)`.
///
/// The block is anchored at `a[row0 + col0 * lda]` inside the column-major
/// buffer `a` (leading dimension `lda`). Only the strict upper triangle is
/// read/written; the diagonal is implicitly 1.
pub fn trtri_uu_inplace<T: BlasScalar>(
    a: &mut [T],
    lda: usize,
    row0: usize,
    col0: usize,
    n: usize,
) {
    if n < 2 {
        return;
    }
    T::trtri_uu(a, lda, row0, col0, n);
}

/// `A ← Mᵀ · A` where M is `n × n` unit upper triangular.
///
/// Both matrices are column-major with leading dimension `n`. Mirrors
/// `BLAS.trmm!('L','U','T','U', 1.0, M, A)`.
pub fn trmm_lutu<T: BlasScalar>(m: &[T], a: &mut [T], n: usize) {
    if n == 0 {
        return;
    }
    T::trmm_lutu(m, a, n);
}

/// Panel version of [`trmm_lutu`] that computes only the upper triangle
/// of `A ← Mᵀ · A` by 64-column panels.
///
/// Mirrors `deps/trmmt.tcc` for `uploab == BLIS_UPPER`; callers must
/// restore the lower triangle from skew-symmetry afterwards.
pub fn trmmt_upper_lutu<T: BlasScalar>(m: &[T], a: &mut [T], n: usize) {
    if n == 0 {
        return;
    }
    T::trmmt_upper_lutu(m, a, n);
}

// ---------------------------------------------------------------------------
// Per-scalar trait that the kernel implementations dispatch to.
// ---------------------------------------------------------------------------

#[doc(hidden)]
pub trait BlasKernels: Sized + Copy {
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn skr2_neg_vec(
        a: &mut [Self],
        lda: usize,
        a_row0: usize,
        a_col0: usize,
        n: usize,
        alpha: Self,
        x: &[Self],
        y: &[Self],
    );
    fn scal_strided(x: &mut [Self], n: usize, alpha: Self);
    fn trtri_uu(a: &mut [Self], lda: usize, row0: usize, col0: usize, n: usize);
    fn trmm_lutu(m: &[Self], a: &mut [Self], n: usize);
    fn trmmt_upper_lutu(m: &[Self], a: &mut [Self], n: usize);
}

#[inline]
fn idx(lda: usize, row: usize, col: usize) -> usize {
    col * lda + row
}

#[inline]
fn scalar_trtri_uu_impl<T>(a: &mut [T], lda: usize, row0: usize, col0: usize, n: usize)
where
    T: Copy + core::ops::Neg<Output = T> + core::ops::Mul<Output = T> + core::ops::AddAssign,
{
    if n < 2 {
        return;
    }
    for j in 1..n {
        for i in 0..j {
            let mut acc = a[idx(lda, row0 + i, col0 + j)];
            for k in (i + 1)..j {
                let x_ik = a[idx(lda, row0 + i, col0 + k)];
                let x_kj = a[idx(lda, row0 + k, col0 + j)];
                acc += x_ik * x_kj;
            }
            let pos = idx(lda, row0 + i, col0 + j);
            a[pos] = -acc;
        }
    }
}

#[inline]
fn scalar_trmm_lutu_impl<T>(m: &[T], a: &mut [T], n: usize)
where
    T: Copy + core::ops::Mul<Output = T> + core::ops::AddAssign,
{
    for i_rev in 0..n {
        let i = n - 1 - i_rev;
        for j in 0..n {
            let mut acc = a[idx(n, i, j)];
            for k in 0..i {
                acc += m[idx(n, k, i)] * a[idx(n, k, j)];
            }
            a[idx(n, i, j)] = acc;
        }
    }
}

#[inline]
fn scalar_trmmt_panel_cols<T>(n: usize) -> usize {
    const MIN_PANEL: usize = 8;
    const MAX_PANEL: usize = 64;
    const TARGET_BYTES: usize = 128 * 1024;

    let elem_size = core::mem::size_of::<T>().max(1);
    let mut panel = MAX_PANEL;
    while panel > MIN_PANEL && n.saturating_mul(panel).saturating_mul(elem_size) > TARGET_BYTES {
        panel /= 2;
    }
    panel
}

#[inline]
fn scalar_trmmt_upper_lutu_impl<T>(m: &[T], a: &mut [T], n: usize)
where
    T: Copy + core::ops::Mul<Output = T> + core::ops::AddAssign,
{
    let panel = scalar_trmmt_panel_cols::<T>(n);

    for panel_col in (0..n).step_by(panel) {
        let nloc = panel.min(n - panel_col);
        let rows = panel_col + nloc;

        for i_rev in 0..rows {
            let i = rows - 1 - i_rev;
            let m_col_i = &m[(i * n)..(i * n + i)];
            for j in panel_col..(panel_col + nloc) {
                let a_col = &mut a[(j * n)..(j * n + i + 1)];
                let (a_head, a_slot) = a_col.split_at_mut(i);
                let mut acc = a_slot[0];
                for (m_ki, a_kj) in m_col_i.iter().zip(a_head.iter()) {
                    acc += *m_ki * *a_kj;
                }
                a_slot[0] = acc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust default implementations (also serve as the reference oracle).
// ---------------------------------------------------------------------------

mod scalar_impl {
    use super::*;

    // Concrete scalar implementations for the two supported types.
    // (We can't use a blanket impl because `BlasScalar` is now a
    //  supertrait of `BlasKernels`.)
    macro_rules! scalar_impls {
        ($t:ty) => {
            impl BlasKernels for $t {
                fn skr2_neg_vec(
                    a: &mut [$t],
                    lda: usize,
                    a_row0: usize,
                    a_col0: usize,
                    n: usize,
                    alpha: $t,
                    x: &[$t],
                    y: &[$t],
                ) {
                    for j in 0..n {
                        let y_j = y[j];
                        let x_j = x[j];
                        for i in 0..n {
                            let x_i = x[i];
                            let y_i = y[i];
                            let upd = alpha * (x_i * y_j - y_i * x_j);
                            let k = idx(lda, a_row0 + i, a_col0 + j);
                            a[k] += upd;
                        }
                    }
                }

                fn scal_strided(x: &mut [$t], n: usize, alpha: $t) {
                    for v in &mut x[..n] {
                        *v *= alpha;
                    }
                }

                fn trtri_uu(a: &mut [$t], lda: usize, row0: usize, col0: usize, n: usize) {
                    // Column-by-column STRTI2 (DIAG='U') in place. Mirrors the
                    // upstream `LAPACK.trtri!('U','U', view)` behaviour.
                    scalar_trtri_uu_impl(a, lda, row0, col0, n);
                }

                fn trmm_lutu(m: &[$t], a: &mut [$t], n: usize) {
                    // A_new[i, j] = A[i, j] + sum_{k=0..i-1} M[k, i] * A[k, j].
                    // Process rows i from n-1 down to 0 so updated values don't
                    // contaminate the dependencies for smaller i (which read A[k, j]
                    // for k < i, untouched at that point).
                    scalar_trmm_lutu_impl(m, a, n);
                }

                fn trmmt_upper_lutu(m: &[$t], a: &mut [$t], n: usize) {
                    scalar_trmmt_upper_lutu_impl(m, a, n);
                }
            }
        };
    }

    scalar_impls!(f64);
    scalar_impls!(Complex64);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline]
    fn idx(lda: usize, row: usize, col: usize) -> usize {
        col * lda + row
    }

    #[inline]
    fn z(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    fn assert_complex_slices_close(got: &[Complex64], want: &[Complex64]) {
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(want.iter()).enumerate() {
            let diff = (*got - *want).norm();
            let scale = got.norm().max(want.norm()).max(1.0);
            assert!(
                diff <= 1e-12 * scale,
                "complex slice mismatch at idx {i}: got={got:?} want={want:?} diff={diff:.3e}"
            );
        }
    }

    fn reference_trtri_uu(a: &mut [Complex64], lda: usize, row0: usize, col0: usize, n: usize) {
        if n < 2 {
            return;
        }

        let mut tmp = vec![Complex64::new(0.0, 0.0); n - 1];
        for j in 1..n {
            for i in 0..j {
                tmp[i] = a[idx(lda, row0 + i, col0 + j)];
            }
            for i in 0..j {
                let mut acc = tmp[i];
                for k in (i + 1)..j {
                    acc += a[idx(lda, row0 + i, col0 + k)] * tmp[k];
                }
                a[idx(lda, row0 + i, col0 + j)] = -acc;
            }
        }
    }

    fn reference_trmm_lutu(m: &[Complex64], a: &mut [Complex64], n: usize) {
        for i_rev in 0..n {
            let i = n - 1 - i_rev;
            for j in 0..n {
                let mut acc = a[idx(n, i, j)];
                for k in 0..i {
                    acc += m[idx(n, k, i)] * a[idx(n, k, j)];
                }
                a[idx(n, i, j)] = acc;
            }
        }
    }

    #[test]
    fn complex_trtri_uu_offset_submatrix_matches_scalar_reference() {
        let lda = 7;
        let row0 = 1;
        let col0 = 2;
        let n = 4;
        let mut got: Vec<_> = (0..lda * lda)
            .map(|k| z(0.125 + 0.031 * k as f64, -0.25 + 0.017 * k as f64))
            .collect();

        for j in 0..n {
            for i in 0..n {
                let value = if i < j {
                    z(
                        0.2 + 0.13 * i as f64 + 0.19 * j as f64,
                        -0.3 + 0.07 * i as f64 - 0.11 * j as f64,
                    )
                } else {
                    z(
                        7.0 + 0.3 * i as f64 + 0.2 * j as f64,
                        -5.0 + 0.4 * i as f64 - 0.1 * j as f64,
                    )
                };
                got[idx(lda, row0 + i, col0 + j)] = value;
            }
        }

        let mut want = got.clone();
        reference_trtri_uu(&mut want, lda, row0, col0, n);

        trtri_uu_inplace::<Complex64>(&mut got, lda, row0, col0, n);

        assert_complex_slices_close(&got, &want);
    }

    #[test]
    fn complex_trmm_lutu_uses_plain_transpose_not_conjugate_transpose() {
        let n = 5;
        let mut m = vec![Complex64::new(0.0, 0.0); n * n];
        for j in 0..n {
            for i in 0..n {
                m[idx(n, i, j)] = z(
                    3.0 + 0.2 * i as f64 + 0.1 * j as f64,
                    -2.0 + 0.05 * i as f64 - 0.07 * j as f64,
                );
            }
        }
        for j in 0..n {
            for i in 0..j {
                m[idx(n, i, j)] = z(
                    0.35 + 0.09 * i as f64 + 0.14 * j as f64,
                    -0.42 + 0.08 * i as f64 - 0.06 * j as f64,
                );
            }
            m[idx(n, j, j)] = z(19.0 + j as f64, -23.0 - j as f64);
        }

        let mut got: Vec<_> = (0..n * n)
            .map(|k| z(-0.7 + 0.03 * k as f64, 0.45 - 0.04 * k as f64))
            .collect();
        let mut want = got.clone();
        reference_trmm_lutu(&m, &mut want, n);

        trmm_lutu::<Complex64>(&m, &mut got, n);

        assert_complex_slices_close(&got, &want);
    }
}
