//! Repeated sampled SR-CG products with one cached operand (#1218).
use mvmc_core::sr::tenferro::{CgSamples, TenferroSr};
use std::{hint::black_box, time::Instant};

fn main() {
    for (components, samples, repetitions) in [(37, 90, 4000), (256, 1024, 200)] {
        let n = components * samples;
        let values: Vec<_> = (0..2 * n).map(|i| (i as f64).sin()).collect();
        let x = &values[..components];
        for complex in [false, true] {
            let op = CgSamples {
                real: &values[..n],
                imag: if complex { &values[n..] } else { &[] },
                components,
                samples,
                version: 1,
            };
            let mut z = vec![0.; components];
            let mut sr = TenferroSr::new();
            let mut product = || {
                sr.cg_local_product(&op, x, &mut z).unwrap();
                black_box(&z);
            };
            for _ in 0..20 {
                product();
            }
            let mut times = [0u128; 11];
            for time in &mut times {
                let start = Instant::now();
                for _ in 0..repetitions {
                    product();
                }
                *time = start.elapsed().as_nanos() / repetitions;
            }
            assert_eq!(sr.stats().cg_uploads, 1);
            times.sort_unstable();
            println!(
                "{components}x{samples} complex={complex} median {} ns",
                times[5]
            );
        }
    }
}
