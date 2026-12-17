//! Repeated finalization of the full stored SR Gram matrix (#1221).
use mvmc_core::observables::{finalize_oo_store, finalize_oo_store_real, StoreFinalization};
use num_complex::Complex64;
use std::{hint::black_box, time::Instant};

fn median_ns(repetitions: u128, mut product: impl FnMut()) -> u128 {
    for _ in 0..5 {
        product();
    }
    let mut times = [0; 11];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..repetitions {
            product();
        }
        *time = start.elapsed().as_nanos() / repetitions;
    }
    times.sort_unstable();
    times[5]
}

fn main() {
    for (n, samples, repetitions) in [(40, 200, 200), (256, 128, 10)] {
        let store: Vec<_> = (0..n * samples).map(|i| (i as f64).sin()).collect();
        let mut out = vec![0.; n * n];
        let options = StoreFinalization::default();
        let real = median_ns(repetitions, || {
            finalize_oo_store_real(&mut out, &store, n, samples, options);
            black_box(&out);
        });
        let complex_store: Vec<_> = store
            .iter()
            .enumerate()
            .map(|(i, &re)| Complex64::new(re, (i as f64).cos()))
            .collect();
        let mut out = vec![Complex64::ZERO; n * n];
        // The complex store uses two components per parameter.
        let complex = median_ns(repetitions, || {
            finalize_oo_store(&mut out, &complex_store, n / 2, samples, options);
            black_box(&out);
        });
        println!("{n}x{samples} real {real} ns, complex {complex} ns");
    }
}
