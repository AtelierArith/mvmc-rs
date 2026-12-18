//! One warmed ordinary sampler rebuild, including Slater assembly and publication.
//! Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 with a release build.
use mvmc_core::pfaffian::{calc_m_all_complex, calc_m_all_real};
use mvmc_core::state::{InvMColMajor, SlaterElmFlat, ThreadedPfaPackWorkspace};
use num_complex::Complex64;
use std::hint::black_box;
use std::time::{Duration, Instant};
fn main() {
    println!("dtype,n,rebuild_us");
    macro_rules! bench {
        ($scalar:ty,$run:path,$make:expr,$label:literal,$min:literal) => {
            for n in [64usize, 128, 256, 512].into_iter().filter(|&n| n >= $min) {
                let sites: Vec<_> = (0..n).map(|i| ((i * 17) % n) as i64).collect();
                let mut slater = SlaterElmFlat::<$scalar>::zeros(1, n);
                let index = |i: usize| sites[i] as usize + (i / (n / 2)) * n;
                for j in 0..n {
                    for i in 0..j {
                        let re = if i % 2 == 0 && j == i + 1 {
                            8.0
                        } else {
                            ((i * 17 + j * 31) % 23) as f64 / 23.0 - 0.5
                        };
                        let v = ($make)(re, ((i * 11 + j * 7) % 19) as f64 / 38.);
                        slater.set(0, index(i), index(j), v);
                        slater.set(0, index(j), index(i), -v);
                    }
                }
                let mut inv = InvMColMajor::zeros(1, n / 2);
                let mut pf = [<$scalar>::default()];
                let pool = ThreadedPfaPackWorkspace::new(n, 1);
                let mut run = || {
                    $run(&sites, &slater, &mut inv, &mut pf, 0, 1, n, n / 2, &pool).unwrap();
                    black_box((&inv, &pf));
                };
                run();
                let start = Instant::now();
                let mut reps = 0;
                while start.elapsed() < Duration::from_millis(350) {
                    run();
                    reps += 1;
                }
                println!(
                    "{},{n},{:.3}",
                    $label,
                    start.elapsed().as_secs_f64() * 1e6 / reps as f64
                );
            }
        };
    }
    bench!(f64, calc_m_all_real, |re, _im| re, "f64", 128);
    bench!(Complex64, calc_m_all_complex, Complex64::new, "c64", 64);
}
