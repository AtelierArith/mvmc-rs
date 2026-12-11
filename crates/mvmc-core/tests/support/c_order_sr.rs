//! C-order SR reference (issue #775): the former production `COrderSr`, kept as a test
//! reference after the SR stages moved to tenferro. It follows C mVMC 1.4.0's calls:
//!
//! * real Gram: one `DGEMM('N', 'T')` of the `[n, samples]` store with itself
//!   (`vmccal.c:714-718`);
//! * complex Gram: the sequential per-entry sample sum `sum_s O[i,s] conj(O[j,s])`;
//! * direct solve: LAPACK `dpotrf('U')` + `dpotrs('U')` (C's DPOSV contract);
//! * CG product: two `DGEMV` per component part (`stcopt_cg_impl.c`).
//!
//! The authority for computed results stays the checked-in C 1.4.0 fixtures; this reference
//! is a secondary check of stage-level operation order.
#![allow(dead_code)]

use mvmc_core::sr::tenferro::CgSamples;
use num_complex::Complex64;

/// The C-order SR stages. Holds only the reusable CG intermediate vectors.
#[derive(Debug, Default)]
pub struct COrderSr {
    y_real: Vec<f64>,
    y_imag: Vec<f64>,
}

/// Real store Gram `O O^T` with one `DGEMM('N', 'T')`, full matrix.
pub fn c_order_gram_real(store: &[f64], n: usize, samples: usize, out: &mut [f64]) {
    mvmc_core::initialize_serial_blas();
    let dim = i32::try_from(n).unwrap();
    let k = i32::try_from(samples).unwrap();
    // SAFETY: O is [n, samples] with leading dimension n; the output has n*n entries.
    unsafe {
        blas::dgemm(
            b'N',
            b'T',
            dim,
            dim,
            k,
            1.0,
            store,
            dim,
            store,
            dim,
            0.0,
            &mut out[..n * n],
            dim,
        );
    }
}

/// Complex store Gram with the sequential sample sum per entry (column-major `n x n`).
pub fn c_order_gram_complex(store: &[Complex64], n: usize, samples: usize) -> Vec<Complex64> {
    let mut gram = vec![Complex64::new(0.0, 0.0); n * n];
    for j in 0..n {
        for i in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for s in 0..samples {
                acc += store[s * n + i] * store[s * n + j].conj();
            }
            gram[i + j * n] = acc;
        }
    }
    gram
}

/// LAPACK `dpotrf('U')` + `dpotrs('U')`; `Err(())` on a positive INFO (no substitution) or a
/// nonfinite solution.
pub fn c_order_cholesky_solve(s: &mut [f64], rhs: &mut [f64], n: usize) -> Result<(), ()> {
    if n == 0 {
        return Ok(());
    }
    mvmc_core::initialize_serial_blas();
    let n_i32 = i32::try_from(n).unwrap();
    let mut info = 0;
    // SAFETY: s is n x n column-major with leading dimension n; rhs has n entries.
    unsafe { lapack::dpotrf(b'U', n_i32, s, n_i32, &mut info) };
    if info != 0 {
        return Err(());
    }
    unsafe { lapack::dpotrs(b'U', n_i32, 1, s, n_i32, rhs, n_i32, &mut info) };
    if info != 0 || rhs[..n].iter().any(|v| !v.is_finite()) {
        return Err(());
    }
    Ok(())
}

impl COrderSr {
    /// The local sampled product of [`SampledSrOperator`](mvmc_core::sr::cg::SampledSrOperator).
    pub fn cg_local_product(&mut self, m: &CgSamples<'_>, x: &[f64], z: &mut [f64]) {
        let complex = !m.imag.is_empty();
        if m.samples == 0 {
            z.fill(0.0);
            return;
        }
        self.y_real.resize(m.samples, 0.0);
        if complex {
            self.y_imag.resize(m.samples, 0.0);
        }
        mvmc_core::initialize_serial_blas();
        let rows = i32::try_from(m.components).unwrap();
        let cols = i32::try_from(m.samples).unwrap();
        // SAFETY: matrices have rows*cols entries with leading dimension rows; vectors have
        // the required lengths and never alias the matrices.
        unsafe {
            blas::dgemv(
                b'T',
                rows,
                cols,
                1.0,
                m.real,
                rows,
                x,
                1,
                0.0,
                &mut self.y_real,
                1,
            );
            if complex {
                blas::dgemv(
                    b'T',
                    rows,
                    cols,
                    1.0,
                    m.imag,
                    rows,
                    x,
                    1,
                    0.0,
                    &mut self.y_imag,
                    1,
                );
            }
            blas::dgemv(
                b'N',
                rows,
                cols,
                1.0,
                m.real,
                rows,
                &self.y_real,
                1,
                0.0,
                z,
                1,
            );
            if complex {
                blas::dgemv(
                    b'N',
                    rows,
                    cols,
                    1.0,
                    m.imag,
                    rows,
                    &self.y_imag,
                    1,
                    1.0,
                    z,
                    1,
                );
            }
        }
    }
}
