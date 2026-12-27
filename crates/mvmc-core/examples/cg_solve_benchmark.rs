//! Time complete sampled solves, including operator setup inside the solver (#1402).
//! Run both revisions with the same profile, thread settings and CPU affinity.
use mvmc_core::sr::cg::{CgVariant, SampledSrOperator};
use sfmt19937::Sfmt19937Rng;
use std::{hint::black_box, time::Instant};

fn problem(n: usize, samples: usize, complex: bool) -> (SampledSrOperator, Vec<f64>) {
    let mut rng = Sfmt19937Rng::new(1402);
    let mut op = SampledSrOperator::new(n, samples, complex);
    for index in 0..op.real_samples().len() {
        let value = 2.0 * rng.genrand_real2() - 1.0;
        op.real_samples_mut()[index] = value;
        let i = index % n;
        op.mean[i] += value;
        op.diagonal[i] += value * value;
    }
    for index in 0..op.imag_samples().len() {
        let value = 2.0 * rng.genrand_real2() - 1.0;
        op.imag_samples_mut()[index] = value;
        op.diagonal[index % n] += value * value;
    }
    for (mean, diagonal) in op.mean.iter_mut().zip(&mut op.diagonal) {
        *mean /= samples as f64;
        *diagonal = *diagonal / samples as f64 - *mean * *mean;
    }
    let gradient = (0..n).map(|_| rng.genrand_real2() - 0.5).collect();
    (op, gradient)
}

fn main() {
    let shift = 0.25;
    let tolerance = 1e-9;
    // Include both sides of the short-vector cutoff as well as large products.
    for (n, samples, reps) in [
        (8, 32, 400),
        (37, 90, 100),
        (96, 192, 10),
        (127, 256, 8),
        (128, 256, 8),
        (256, 1024, 4),
        (1024, 128, 4),
    ] {
        let weight = 1.0 / samples as f64;
        for complex in [false, true] {
            let (mut op, gradient) = problem(n, samples, complex);
            for variant in [CgVariant::Plain, CgVariant::DiagScale] {
                let solve = |op: &mut SampledSrOperator| {
                    op.solve_variant(variant, &gradient, weight, shift, tolerance, 200)
                };
                let warm = solve(&mut op);
                assert!(warm.converged(), "{variant:?} status {}", warm.status);
                let mut product = vec![0.; n];
                op.apply(&mut product, &warm.solution, weight, shift);
                // The stopping threshold is (n * tolerance)^2. A diagonal
                // entry here is at most two before the shift. Allow the
                // preconditioner scale and rounding in the explicit residual.
                let residual = product
                    .iter()
                    .zip(&gradient)
                    .map(|(a, g)| (a - g).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(residual < 3.0 * n as f64 * tolerance);
                let start = Instant::now();
                for _ in 0..reps {
                    let result = black_box(solve(&mut op));
                    assert_eq!(result.status, warm.status);
                }
                let ns = start.elapsed().as_nanos() / reps;
                println!(
                    "{n}x{samples} complex={complex} {variant:?} iterations={} {ns} ns",
                    warm.iterations
                );
            }
        }
    }
}
