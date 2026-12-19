//! Small independent reference for the direct real SR tests.
use mvmc_core::ExpertModeData;

// Reapply stcopt.c and stcopt_dposv.c to the normalized moments. Keep the
// zero-based component indices from the real-to-complex expansion.
pub fn real_system(
    data: &ExpertModeData,
    oo: &[f64],
    ho: &[f64],
) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let ld = data.count_variational_parameters() + 1;
    assert!(oo[..ld * ld].iter().chain(ho).all(|v| v.is_finite()));
    let cov = |i: usize, j: usize| oo[i * ld + j] - oo[i] * oo[j];
    let max = (1..ld).map(|i| cov(i, i)).fold(0.0_f64, f64::max);
    let cut = data.modpara.dsr_opt_red_cut * max;
    let active: Vec<_> = (1..ld)
        .filter(|&i| data.optimization_flags[2 * (i - 1)] == 1 && cov(i, i) >= cut)
        .collect();
    let n = active.len();
    assert!(n > 0);
    let mut matrix = vec![0.; n * n];
    let mut rhs = vec![0.; n];
    for (row, &i) in active.iter().enumerate() {
        rhs[row] = -2.0 * data.modpara.dsr_opt_step_dt * (ho[i] - ho[0] * oo[i]);
        for (col, &j) in active.iter().enumerate() {
            matrix[row + col * n] = cov(i, j);
        }
        matrix[row + row * n] *= 1.0 + data.modpara.dsr_opt_sta_del;
    }
    let indices = active.iter().map(|&i| 2 * (i - 1)).collect();
    (indices, matrix, rhs)
}

// C DPOSV stops at the first nonpositive leading minor. Check the original
// upper triangle independently of tenferro's Cholesky using extended-precision
// Schur complements (unpivoted LDLᵀ). These systems have at most 19 unknowns.
pub fn nonpositive_minor(matrix: &[f64], n: usize) -> Option<i32> {
    use qd::Quad;
    let mut a: Vec<_> = matrix.iter().copied().map(Quad::from_f64).collect();
    for k in 0..n {
        let pivot = a[k + n * k];
        assert!(pivot.is_finite());
        if pivot <= Quad::ZERO {
            return Some((k + 1) as i32);
        }
        for j in k + 1..n {
            let scale = a[k + n * j] / pivot;
            for i in k + 1..=j {
                let update = a[k + n * i] * scale;
                a[i + n * j] -= update;
            }
        }
    }
    None
}
