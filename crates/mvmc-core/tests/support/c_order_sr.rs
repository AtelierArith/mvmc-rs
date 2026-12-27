//! C-order SR reference (issue #775): independent scalar Rust loops used as a test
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
    for j in 0..n {
        for i in 0..n {
            out[i + j * n] = (0..samples)
                .map(|k| store[i + k * n] * store[j + k * n])
                .sum();
        }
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
    // Factor S = U^T U using only the upper triangle, followed by
    // forward and backward substitution. Keep this independent of tenferro.
    for j in 0..n {
        for i in 0..=j {
            let mut value = s[i + j * n];
            for k in 0..i {
                value -= s[k + i * n] * s[k + j * n];
            }
            s[i + j * n] = if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return Err(());
                }
                value.sqrt()
            } else {
                value / s[i + i * n]
            };
        }
    }
    for i in 0..n {
        for k in 0..i {
            rhs[i] -= s[k + i * n] * rhs[k];
        }
        rhs[i] /= s[i + i * n];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            rhs[i] -= s[i + k * n] * rhs[k];
        }
        rhs[i] /= s[i + i * n];
        if !rhs[i].is_finite() {
            return Err(());
        }
    }
    Ok(())
}

impl COrderSr {
    /// The local sampled product of [`SampledSrOperator`](mvmc_core::sr::cg::SampledSrOperator).
    pub fn cg_local_product(&mut self, m: &CgSamples<'_>, x: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        if m.components == 0 {
            return;
        }
        let (real, imag) = m.stacked.split_at(m.components * m.samples);
        for (matrix, y) in [(real, &mut self.y_real), (imag, &mut self.y_imag)] {
            if matrix.is_empty() {
                continue;
            }
            y.resize(m.samples, 0.0);
            for (col, dst) in matrix.chunks_exact(m.components).zip(y.iter_mut()) {
                // The C fixtures use the Haswell transposed GEMV reduction:
                // four independent FMA lanes, then high + low halves.
                let mut lane = [0.0; 4];
                for (i, (&a, &b)) in col.iter().zip(x).enumerate() {
                    lane[i % 4] = a.mul_add(b, lane[i % 4]);
                }
                *dst = (lane[0] + lane[2]) + (lane[1] + lane[3]);
            }
            // The non-transposed product adds groups of four columns,
            // with separate even and odd partial sums in each group.
            for (cols, weights) in matrix.chunks(4 * m.components).zip(y.chunks(4)) {
                for (i, dst) in z.iter_mut().take(m.components).enumerate() {
                    let mut lane = [0.0; 2];
                    for (k, &w) in weights.iter().enumerate() {
                        lane[k % 2] = cols[k * m.components + i].mul_add(w, lane[k % 2]);
                    }
                    *dst += lane[0] + lane[1];
                }
            }
        }
    }
}
