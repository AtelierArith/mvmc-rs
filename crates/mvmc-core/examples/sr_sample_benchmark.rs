//! Time repeated non-store SR samples at fixed physical row counts (#1417).
//! Set MVMC_RS_INNER_THREADS and MVMC_RS_INNER_THRESHOLD before launch.
use mvmc_core::observables::{calculate_oo, calculate_oo_real};
use num_complex::Complex64 as C;
use std::{hint::black_box, time::Instant};

fn time(kind: &str, n: usize, reps: usize, mut sample: impl FnMut()) {
    for _ in 0..8 {
        sample();
    }
    let start = Instant::now();
    for _ in 0..reps {
        sample();
    }
    let ns = start.elapsed().as_nanos() / reps as u128;
    println!("{kind} n={n} {ns} ns");
}

fn run(n: usize, reps: usize, complex: bool) {
    let w = 0.75;
    let total = w * (8 + reps) as f64;
    // Small dyadic operands give exactly representable products and sums.
    let close = |x: C, y: C| assert!((x - y).norm() <= f64::EPSILON * y.norm().max(1.));
    let re = |i: usize| (i % 7) as f64 / 8. - 0.375;
    if complex {
        let e = C::new(-0.5, 0.25);
        let o: Vec<_> = (0..n)
            .map(|i| C::new(re(i), (i % 13) as f64 / 16. - 0.375))
            .collect();
        let mut oo = vec![C::ZERO; n * n];
        let mut ho = vec![C::ZERO; n];
        time("complex", n, reps, || {
            calculate_oo(&mut oo, &mut ho, black_box(&o), w, e, n / 2);
        });
        close(oo[n * n - 1], total * o[n - 1] * o[n - 1].conj());
        close(ho[n - 1], total * e * o[n - 1]);
    } else {
        let e = -0.5;
        let o: Vec<_> = (0..n).map(re).collect();
        let mut oo = vec![0.; n * n];
        let mut ho = vec![0.; n];
        time("real", n, reps, || {
            calculate_oo_real(&mut oo, &mut ho, black_box(&o), w, e, n);
        });
        close(oo[n * n - 1].into(), (total * o[n - 1] * o[n - 1]).into());
        close(ho[n - 1].into(), (total * e * o[n - 1]).into());
    }
}

fn main() {
    mvmc_core::threading::install(|| {
        for (n, reps) in [
            (8, 900),
            (32, 500),
            (96, 250),
            (128, 150),
            (130, 150),
            (256, 80),
            (512, 20),
            (1024, 5),
        ] {
            run(n, reps, false);
            run(n, reps, true);
        }
    });
}
