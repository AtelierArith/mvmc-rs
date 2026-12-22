//! Linear algebra matching `ComplexUHF/matrixlapack.c`.
//!
//! tenferro uses column-major Hermitian eigendecomposition and contraction.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Eigh, EighOptions, LinalgOps, Uplo};
use tenferro_tensor::{
    AsView, ContractionScalar, DType, DotGeneralAccumulation, DotGeneralConfig, DynRank, Engine,
    Host, StridedSliceSpec, TensorDot, TensorViewMut, TensorWrite, TypedTensor, TypedTensorView,
    TypedTensorViewMut,
};

use crate::UhfError;

/// Host tensors retain the CPU engine's pool lease until the last use.
pub type Eigenpairs = Eigh<TypedTensor<Complex64, DynRank, Host>, TypedTensor<f64, DynRank, Host>>;

/// C `ZHEEVall` uses the upper triangle and returns ascending eigenvalues.
/// The columns of the returned vector matrix use the provider's raw gauge.
pub fn eigh_upper(
    engine: &mut CpuEngine,
    n: usize,
    a: &[Complex64],
) -> Result<Eigenpairs, UhfError> {
    eigh_upper_strided(engine, n, n, a)
}

/// Diagonalize an n × n block starting at `a[0]`, with `ld` elements between columns.
pub(crate) fn eigh_upper_strided(
    engine: &mut CpuEngine,
    n: usize,
    ld: usize,
    a: &[Complex64],
) -> Result<Eigenpairs, UhfError> {
    let matrix = TypedTensorView::from_slice([n, n], [1, ld as isize], 0, a)
        .map_err(UhfError::Eigensolve)?;
    for col in 0..n {
        let column = &a[col * ld..][..=col];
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
    Ok(Eigh {
        values: result
            .values
            .into_host()
            .map_err(|e| UhfError::Eigensolve(e.into_parts().1))?,
        vectors: result
            .vectors
            .into_host()
            .map_err(|e| UhfError::Eigensolve(e.into_parts().1))?,
    })
}

/// C stores `R_SLT = conj(U)` and `L_SLT = Uᵀ`. Both operands borrow U here.
pub(crate) fn green_product(
    engine: &mut CpuEngine,
    rows: usize,
    occupied: usize,
    vectors: &[Complex64],
    out: &mut [Complex64],
) -> tenferro_tensor::Result<()> {
    let basis = TypedTensorView::from_col_major(&[rows, occupied], vectors)?;
    occupied_product_into(engine, &basis, &basis, true, out)
}

/// Mix real and imaginary components independently, as for C real coefficients.
pub(crate) fn mix_green(
    engine: &mut CpuEngine,
    mix: f64,
    previous: &[Complex64],
    current: &mut [Complex64],
) -> tenferro_tensor::Result<()> {
    let old = TypedTensorView::from_col_major(&[previous.len()], previous)?.as_real_view()?;
    let mut new = TypedTensorViewMut::from_col_major(&[current.len()], current)?;
    engine.axpby_read_into_accum(
        ContractionScalar::F64(1.0 - mix),
        old.into_tensor_read()?,
        ContractionScalar::F64(mix),
        TensorWrite::from_view(TensorViewMut::F64(new.as_real_view_mut()?)),
    )
}

fn occupied_product_into(
    engine: &mut CpuEngine,
    left: &TypedTensorView<'_, Complex64>,
    right: &TypedTensorView<'_, Complex64>,
    lhs_conj: bool,
    out: &mut [Complex64],
) -> tenferro_tensor::Result<()> {
    let rows = left.shape()[0];
    let out = TypedTensorViewMut::from_col_major(&[rows, rows], out)?;
    let contract = DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [1].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    engine.dot_general_read_into_accum(
        left.as_read(),
        right.as_read(),
        &contract,
        DotGeneralAccumulation {
            lhs_conj,
            ..DotGeneralAccumulation::overwrite(DType::C64)?
        },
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
        let lhs = TypedTensorView::from_col_major(&shape, left)?;
        let rhs = TypedTensorView::from_col_major(&shape, right)?;
        occupied_product_into(engine, &lhs, &rhs, false, &mut out)?;
    }
    Ok(out)
}

/// The general export pairs adjacent columns of `conj(R_SLT) = U`.
pub(crate) fn antisymmetric_orbital_pair_product(
    engine: &mut CpuEngine,
    rows: usize,
    pairs: usize,
    vectors: &[Complex64],
) -> tenferro_tensor::Result<Vec<Complex64>> {
    let mut out = vec![Complex64::ZERO; rows * rows];
    if pairs == 0 {
        return Ok(out);
    }
    let basis = TypedTensorView::from_col_major(&[rows, 2 * pairs], vectors)?;
    let even = basis.slice_axis_view(1, StridedSliceSpec::new(0, None, 2))?;
    let odd = basis.slice_axis_view(1, StridedSliceSpec::new(1, None, 2))?;
    occupied_product_into(engine, &even, &odd, false, &mut out)?;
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
        // The C formula below consumes R_SLT. Rust keeps U = conj(R_SLT).
        let basis: Vec<_> = vectors.iter().map(|z| z.conj()).collect();
        let general = antisymmetric_orbital_pair_product(&mut engine, rows, pairs, &basis).unwrap();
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
    fn green_conjugates_the_left_basis_and_mixes_each_lane() {
        let mut engine = CpuEngine::serial();
        // Rectangular occupied basis with complex off-diagonal products.
        let basis = [
            Complex64::I,
            Complex64::ONE,
            Complex64::new(-1.0, 2.0),
            Complex64::new(1.0, 2.0),
            -Complex64::I,
            Complex64::new(2.0, 1.0),
        ];
        let mut g = [Complex64::new(f64::NAN, f64::NAN); 9];
        green_product(&mut engine, 3, 2, &basis, &mut g).unwrap();
        let mut expected = [Complex64::ZERO; 9];
        for j in 0..3 {
            for i in 0..3 {
                let index = i + 3 * j;
                expected[index] = basis[i].conj() * basis[j] + basis[i + 3].conj() * basis[j + 3];
                // Two products of entries with magnitude below three, then a sum.
                assert!((g[index] - expected[index]).norm() <= 64.0 * f64::EPSILON);
            }
        }
        let previous = [Complex64::new(-0.25, 1.75); 9];
        mix_green(&mut engine, 0.25, &previous, &mut g).unwrap();
        for (z, value) in g.iter().zip(expected) {
            let mixed = 0.75 * previous[0] + 0.25 * value;
            assert!((*z - mixed).norm() <= 64.0 * f64::EPSILON);
        }
        // Zero times a nonfinite lane must not contaminate its finite neighbor.
        let mut z = [Complex64::new(2.0, f64::INFINITY)];
        mix_green(&mut engine, 0.0, &previous[..1], &mut z).unwrap();
        assert!((z[0].re - previous[0].re).abs() <= f64::EPSILON);
        assert!(z[0].im.is_nan());
    }

    #[test]
    fn spin_block_ignores_the_other_spin_and_checks_the_strided_upper_triangle() {
        let mut engine = CpuEngine::serial();
        let mut ham = [Complex64::new(f64::NAN, f64::NAN); 16];
        // Upper triangle of the down block is [[2, i], [_, 2]].
        ham[10] = Complex64::new(2.0, f64::NAN);
        ham[14] = Complex64::I;
        ham[15] = 2.0.into();
        let ev = eigh_upper_strided(&mut engine, 2, 4, &ham[10..]).unwrap();
        for (got, want) in ev.values.as_slice().iter().zip([1.0, 3.0]) {
            // Well-separated eigenvalues of a block with norm three.
            assert!((got - want).abs() <= 32.0 * f64::EPSILON);
        }
        ham[14] = Complex64::new(0.0, f64::NAN);
        assert!(matches!(
            eigh_upper_strided(&mut engine, 2, 4, &ham[10..]),
            Err(UhfError::Eigensolve(_))
        ));
    }

    #[test]
    fn empty_upper_block_has_no_eigenpairs() {
        let mut engine = CpuEngine::serial();
        let empty = eigh_upper(&mut engine, 0, &[]).unwrap();
        assert!(empty.values.as_slice().is_empty());
        assert!(empty.vectors.as_slice().is_empty());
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
        let result = eigh_upper(&mut engine, 3, &upper).unwrap();
        let vectors = result.vectors.as_slice();
        // The entries and eigenvalues have scale <= 2, and the nonzero
        // eigenvalue is separated from the repeated zero by a gap of 2.
        let atol = 64.0 * f64::EPSILON;
        for (actual, expected) in result.values.as_slice().iter().zip([0.0, 0.0, 2.0]) {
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
