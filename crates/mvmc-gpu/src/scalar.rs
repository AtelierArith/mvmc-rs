//! Scalar abstraction over `f64` and `Complex64` for the batched backends.

use num_complex::Complex64;
use pfapack::SqMat;
use tenferro_tensor::TypedTensorView;

use crate::cpu::PlaneWorkspace;
use crate::PlaneStatus;

pub(crate) mod private {
    use super::*;

    pub type QuotientStep<T> = fn(T, (T, T, T), T, T) -> Option<T>;

    /// Sealed implementation surface of [`PfScalar`](super::PfScalar).
    pub trait Impl:
        pfapack::range::ScaleScalar
        + Send
        + Sync
        + PartialEq
        + std::fmt::Debug
        + tenferro_tensor::TensorScalar
        + 'static
    {
        const ZERO: Self;
        const ONE: Self;
        const IS_COMPLEX: bool;
        const RECOVER_QUOTIENT: QuotientStep<Self>;
        /// Number of `f64` lanes per element (1 real, 2 complex).
        const LANES: usize;
        fn finite(self) -> bool;
        /// pfapack on one plane: `a` is overwritten by the inverse (or zeros on failure).
        fn pfapack_plane(
            a: &mut [Self],
            n: usize,
            ws: &mut PlaneWorkspace<Self>,
        ) -> (Self, PlaneStatus);
        fn re(self) -> f64;
        fn im(self) -> f64;
    }
}

use private::Impl;

/// Element type of the batched API: `f64` or `Complex64`.
pub trait PfScalar: Impl {
    /// Reinterpret as `f64` lanes (`[re]` or `[re, im]`) for device transfers.
    fn as_f64_lanes(data: &[Self]) -> &[f64];
    /// The additive identity.
    fn zero_value() -> Self;
    /// `f64` lanes per element: 1 for `f64`, 2 for `Complex64`.
    fn lanes() -> usize;
}

impl Impl for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const IS_COMPLEX: bool = false;
    const RECOVER_QUOTIENT: private::QuotientStep<Self> =
        pfapack::utu2::recover_tridiagonal_quotient;
    const LANES: usize = 1;
    fn finite(self) -> bool {
        self.is_finite()
    }
    fn pfapack_plane(a: &mut [f64], n: usize, ws: &mut PlaneWorkspace<f64>) -> (f64, PlaneStatus) {
        let info = {
            let mut sm = SqMat::new(&mut *a, n);
            pfapack::ltl::dsktf2_unscaled(&mut sm, &mut ws.pivots)
        };
        if let Err(row) = info {
            a.fill(Self::ZERO);
            return (Self::ZERO, PlaneStatus::ZeroPivot { row });
        }
        let value = {
            let sm = SqMat::new(&mut *a, n);
            pfapack::utu2pfa_real(&sm, &ws.pivots)
        };
        if !value.finite() {
            a.fill(Self::ZERO);
            return (value, PlaneStatus::NonFinite);
        }
        let mut sm = SqMat::new(&mut *a, n);
        let mut m = SqMat::new(&mut ws.m, n);
        pfapack::utu2inv_real(&mut sm, &ws.pivots, &mut ws.vt, &mut m);
        (value, PlaneStatus::Ok)
    }
    fn re(self) -> f64 {
        self
    }
    fn im(self) -> f64 {
        0.0
    }
}

impl PfScalar for f64 {
    fn zero_value() -> Self {
        0.0
    }
    fn lanes() -> usize {
        1
    }
    fn as_f64_lanes(data: &[f64]) -> &[f64] {
        data
    }
}

impl Impl for Complex64 {
    const ZERO: Self = Complex64::new(0.0, 0.0);
    const ONE: Self = Complex64::new(1.0, 0.0);
    const IS_COMPLEX: bool = true;
    const RECOVER_QUOTIENT: private::QuotientStep<Self> =
        pfapack::utu2::recover_tridiagonal_quotient;
    const LANES: usize = 2;
    fn finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn pfapack_plane(
        a: &mut [Complex64],
        n: usize,
        ws: &mut PlaneWorkspace<Complex64>,
    ) -> (Complex64, PlaneStatus) {
        let info = {
            let mut sm = SqMat::new(&mut *a, n);
            pfapack::ltl::zsktf2_unscaled(
                &mut sm,
                &mut ws.pivots,
                pfapack::ltl::FactorizationMode::Scaled,
            )
        };
        if let Err(row) = info {
            a.fill(Self::ZERO);
            return (Self::ZERO, PlaneStatus::ZeroPivot { row });
        }
        let value = {
            let sm = SqMat::new(&mut *a, n);
            pfapack::utu2pfa_complex(&sm, &ws.pivots)
        };
        if !value.finite() {
            a.fill(Self::ZERO);
            return (value, PlaneStatus::NonFinite);
        }
        let mut sm = SqMat::new(&mut *a, n);
        let mut m = SqMat::new(&mut ws.m, n);
        pfapack::utu2inv_complex(&mut sm, &ws.pivots, &mut ws.vt, &mut m);
        (value, PlaneStatus::Ok)
    }
    fn re(self) -> f64 {
        self.re
    }
    fn im(self) -> f64 {
        self.im
    }
}

impl PfScalar for Complex64 {
    fn zero_value() -> Self {
        Complex64::new(0.0, 0.0)
    }
    fn lanes() -> usize {
        2
    }
    fn as_f64_lanes(data: &[Complex64]) -> &[f64] {
        TypedTensorView::from_col_major(&[data.len()], data)
            .and_then(|z| z.as_real_view())
            .and_then(|lanes| lanes.as_slice())
            .expect("a contiguous complex host slice has two interleaved f64 lanes per entry")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_lanes_borrow_the_requested_host_range_in_interleaved_order() {
        let values = [
            Complex64::ZERO,
            Complex64::new(1., -2.),
            Complex64::new(-3., 4.),
        ];
        let input = &values[1..];
        let lanes = Complex64::as_f64_lanes(input);
        assert_eq!(lanes.as_ptr(), input.as_ptr().cast::<f64>());
        assert_eq!(lanes, &[1., -2., -3., 4.]);
        assert!(Complex64::as_f64_lanes(&[]).is_empty());
    }
}
