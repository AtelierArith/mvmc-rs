//! Linear algebra matching `ComplexUHF/matrixlapack.c`.
//!
//! tenferro uses column-major Hermitian eigendecomposition and contraction.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EighOptions, LinalgOps, Uplo};
use tenferro_tensor::{
    DotGeneralConfig, TensorDot, TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};

use crate::UhfError;

/// C `ZHEEVall` uses the upper triangle and returns ascending eigenvalues.
/// The columns of the returned vector matrix use the provider's raw gauge.
pub fn eigh_upper(
    engine: &mut CpuEngine,
    n: usize,
    a: &[Complex64],
) -> Result<(Vec<f64>, Vec<Complex64>), UhfError> {
    let matrix = TypedTensorView::from_col_major(&[n, n], a).map_err(UhfError::Eigensolve)?;
    for col in 0..n {
        let column = &a[col * n..][..=col];
        // Hermitian eigensolvers ignore the imaginary part of the diagonal.
        if !column[col].re.is_finite() || column[..col].iter().any(|z| !z.is_finite()) {
            return Err(UhfError::Eigensolve(
                tenferro_tensor::Error::invalid_argument(
                    "eigh_upper",
                    "a",
                    "nonfinite entry in the authoritative triangle",
                ),
            ));
        }
    }
    let result = matrix
        .eigh_with(&EighOptions::default().uplo(Uplo::Upper), engine)
        .map_err(UhfError::Eigensolve)?;
    let values = result
        .values
        .into_host_vec()
        .map_err(|failure| UhfError::Eigensolve(failure.into_parts().1))?;
    let vectors = result
        .vectors
        .into_host_vec()
        .map_err(|failure| UhfError::Eigensolve(failure.into_parts().1))?;
    Ok((values, vectors))
}

/// Compute `G = R * L` over the occupied orbital axis and write into `out`.
/// All three buffers use column-major storage. `R` already stores the
/// conjugated occupied eigenvectors.
pub(crate) fn green_product(
    engine: &mut CpuEngine,
    rows: usize,
    occupied: usize,
    r: &[Complex64],
    l: &[Complex64],
    out: &mut [Complex64],
) -> tenferro_tensor::Result<()> {
    let r = TypedTensorView::from_col_major(&[rows, occupied], r)?.into_tensor_read()?;
    let l = TypedTensorView::from_col_major(&[occupied, rows], l)?.into_tensor_read()?;
    let out = TypedTensorViewMut::from_col_major(&[rows, rows], out)?;
    let contract = DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [0].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    engine.dot_general_read_into(
        r,
        l,
        &contract,
        TensorWrite::from_view(TensorViewMut::C64(out)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upper_hermitian_eigensolve_preserves_singular_eigenspace() {
        // H = uu† for u = (1, i, 0). The singular, degenerate eigenspace
        // has projector I - H/2 regardless of the provider's eigenvector phases.
        let h = [
            Complex64::ONE,
            Complex64::I,
            Complex64::ZERO,
            -Complex64::I,
            Complex64::ONE,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
        ];
        let mut upper = h;
        for at in [1, 2, 5] {
            upper[at] = Complex64::new(f64::NAN, f64::NAN);
        }
        let mut engine = CpuEngine::serial();
        let (values, vectors) = eigh_upper(&mut engine, 3, &upper).unwrap();
        // The entries and eigenvalues have scale <= 2, and the nonzero
        // eigenvalue is separated from the repeated zero by a gap of 2.
        let atol = 64.0 * f64::EPSILON;
        for (actual, expected) in values.into_iter().zip([0.0, 0.0, 2.0]) {
            assert!((actual - expected).abs() < atol);
        }
        for col in 0..3 {
            for row in 0..3 {
                let projector: Complex64 = (0..2)
                    .map(|k| vectors[row + 3 * k] * vectors[col + 3 * k].conj())
                    .sum();
                let expected = Complex64::new(f64::from(row == col), 0.0) - h[row + 3 * col] / 2.0;
                assert!((projector - expected).norm() < atol);
            }
        }
        assert!(matches!(
            eigh_upper(&mut engine, 3, &upper[..8]),
            Err(UhfError::Eigensolve(_))
        ));
        upper[3].im = f64::INFINITY;
        assert!(matches!(
            eigh_upper(&mut engine, 3, &upper),
            Err(UhfError::Eigensolve(_))
        ));
    }
}
