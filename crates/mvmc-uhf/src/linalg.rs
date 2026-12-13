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
    let r = TypedTensorView::from_col_major(&[rows, occupied], r)?;
    let l = TypedTensorView::from_col_major(&[occupied, rows], l)?;
    occupied_product_into(engine, rows, r, l, 0, out)
}

fn occupied_product_into(
    engine: &mut CpuEngine,
    rows: usize,
    left: TypedTensorView<'_, Complex64>,
    right: TypedTensorView<'_, Complex64>,
    right_axis: usize,
    out: &mut [Complex64],
) -> tenferro_tensor::Result<()> {
    let out = TypedTensorViewMut::from_col_major(&[rows, rows], out)?;
    let contract = DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [right_axis].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    engine.dot_general_read_into(
        left.into_tensor_read()?,
        right.into_tensor_read()?,
        &contract,
        TensorWrite::from_view(TensorViewMut::C64(out)),
    )
}

/// C's anti-parallel orbital export uses the transpose without conjugation.
pub(crate) fn orbital_pair_product(
    engine: &mut CpuEngine,
    rows: usize,
    occupied: usize,
    left: &[Complex64],
    right: &[Complex64],
) -> tenferro_tensor::Result<Vec<Complex64>> {
    let mut out = vec![Complex64::ZERO; rows * rows];
    if occupied != 0 {
        let shape = [rows, occupied];
        let lhs = TypedTensorView::from_col_major(&shape, &left[..rows * occupied])?;
        let rhs = TypedTensorView::from_col_major(&shape, &right[..rows * occupied])?;
        occupied_product_into(engine, rows, lhs, rhs, 1, &mut out)?;
    }
    Ok(out)
}

/// The general-orbital export pairs conjugated adjacent eigenvectors.
pub(crate) fn antisymmetric_orbital_pair_product(
    engine: &mut CpuEngine,
    rows: usize,
    pairs: usize,
    vectors: &[Complex64],
) -> tenferro_tensor::Result<Vec<Complex64>> {
    let mut even = Vec::with_capacity(rows * pairs);
    let mut odd = Vec::with_capacity(rows * pairs);
    for pair in vectors[..2 * rows * pairs].chunks_exact(2 * rows) {
        let (u, v) = pair.split_at(rows);
        even.extend(u.iter().map(|z| z.conj()));
        odd.extend(v.iter().map(|z| z.conj()));
    }
    let mut out = orbital_pair_product(engine, rows, pairs, &even, &odd)?;
    // C subtracts the two products of each pair before summing. Contract the
    // even/odd columns once and subtract its transpose, preserving skew symmetry.
    for col in 0..rows {
        out[col + col * rows] = Complex64::ZERO;
        for row in 0..col {
            let upper = row + col * rows;
            let lower = col + row * rows;
            let [a, b] = [out[upper], out[lower]];
            out[upper] = a - b;
            out[lower] = b - a;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbital_products_follow_c_transpose_and_conjugation() {
        let rows = 4;
        let pairs = 2;
        let vectors: Vec<_> = (0..rows * rows)
            .map(|k| Complex64::new(k as f64 - 5.0, ((3 * k) % 7) as f64 - 2.0))
            .collect();
        let mut engine = CpuEngine::serial();
        let ap = orbital_pair_product(&mut engine, rows, pairs, &vectors, &vectors[8..]).unwrap();
        let general =
            antisymmetric_orbital_pair_product(&mut engine, rows, pairs, &vectors).unwrap();
        for j in 0..rows {
            for i in 0..rows {
                let p = i + rows * j;
                let ap_expected: Complex64 = (0..pairs)
                    .map(|k| vectors[i + rows * k] * vectors[j + rows * (k + pairs)])
                    .sum();
                let general_expected: Complex64 = (0..pairs)
                    .map(|k| {
                        let even = rows * 2 * k;
                        let odd = even + rows;
                        vectors[i + even].conj() * vectors[j + odd].conj()
                            - vectors[i + odd].conj() * vectors[j + even].conj()
                    })
                    .sum();
                // Two terms with component magnitudes below 10.
                let atol = 4096.0 * f64::EPSILON;
                assert!((ap[p] - ap_expected).norm() <= atol);
                assert!((general[p] - general_expected).norm() <= atol);
            }
        }
        let empty = antisymmetric_orbital_pair_product(&mut engine, rows, 0, &vectors).unwrap();
        assert!(empty
            .into_iter()
            .all(|z| z == Complex64::ZERO && z.re.is_sign_positive() && z.im.is_sign_positive()));
    }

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
