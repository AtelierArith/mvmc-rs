//! Linear algebra matching `ComplexUHF/matrixlapack.c`.
//!
//! The C tool calls LAPACK `zheev_` (`jobz='V'`, `uplo='U'`, `lwork=4*N`) and
//! BLAS `zgemm_`. Rust uses tenferro for the product and the workspace
//! `lapack` crate for eigenpairs. The LAPACK provider is selected at link time
//! (OpenBLAS on Linux, Accelerate or Homebrew OpenBLAS on macOS).

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    DotGeneralConfig, TensorDot, TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};

use crate::UhfError;

/// `ZHEEVall`: all eigenpairs of the Hermitian matrix whose upper triangle is
/// given by the column-major `a` (`a[i + n*j] = A[i][j]`).
///
/// Returns ascending eigenvalues and column-major eigenvectors.
/// `vectors[l + n*k]` is component `l` of eigenvector `k` (the C `vec[k][l]`).
/// A non-zero LAPACK `info` is an error (C silently keeps stale zeros).
pub fn zheev_all(n: usize, a: &[Complex64]) -> Result<(Vec<f64>, Vec<Complex64>), UhfError> {
    assert_eq!(a.len(), n * n);
    let n_i = n as i32;
    let lwork = 4 * n_i;
    let mut column_major = a.to_vec();
    let mut w = vec![0.0_f64; n];
    let mut work = vec![Complex64::new(0.0, 0.0); lwork as usize];
    let mut rwork = vec![0.0_f64; lwork as usize];
    let mut info = 0_i32;
    // SAFETY: all buffers are sized as LAPACK requires (n*n, n, 4n, 4n >= 3n-2).
    unsafe {
        lapack::zheev(
            b'V',
            b'U',
            n_i,
            &mut column_major,
            n_i,
            &mut w,
            &mut work,
            lwork,
            &mut rwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(UhfError::Lapack(format!("zheev returned info={info}")));
    }
    Ok((w, column_major))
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
