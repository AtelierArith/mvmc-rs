//! Time complete FSZ rebuilds on equal-width QP ranges at different offsets (#1411).
//! Set MVMC_RS_INNER_THREADS and MVMC_RS_INNER_THRESHOLD before starting the process.
use mvmc_core::pfaffian::{calc_m_all_fsz_complex, calc_m_all_fsz_real};
use mvmc_core::{SlaterMatrixData, ThreadedPfaPackWorkspace};
use num_complex::Complex64 as C;
use std::{hint::black_box, time::Instant};

fn run(n: usize, start: usize, count: usize, real: bool, reps: u128) {
    let ne = n / 2;
    let end = start + count;
    let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
    let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
    let mut matrix = SlaterMatrixData::zeros(end, ne, ne, !real);
    let pool = ThreadedPfaPackWorkspace::new(n, 1);
    // A skew tridiagonal matrix has Pfaffian equal to the product of
    // the even-indexed superdiagonal entries.
    let pivot = C::new(1., if real { 0. } else { 0.125 });
    for qp in start..end {
        for i in 0..n - 1 {
            let v = if i % 2 == 0 { pivot } else { C::new(0.125, 0.) };
            matrix.slater_elm.set(qp, i, i + 1, v);
            matrix.slater_elm.set(qp, i + 1, i, -v);
        }
    }
    let mut rebuild = || {
        if real {
            calc_m_all_fsz_real(&sites, &spins, &mut matrix, start, end, ne, ne, &pool)
        } else {
            calc_m_all_fsz_complex(
                &sites,
                &spins,
                &matrix.slater_elm,
                &mut matrix.inv_m,
                &mut matrix.pf_m,
                start,
                end,
                ne,
                ne,
                &pool,
            )
        }
        .unwrap();
        black_box(&matrix.pf_m[start..end]);
    };
    rebuild();
    let timer = Instant::now();
    for _ in 0..reps {
        rebuild();
    }
    let ns = timer.elapsed().as_nanos() / reps;
    let expected = pivot.powu(ne as u32);
    for qp in start..end {
        // Products of at most 64 complex factors close to unity.
        let bound = 32. * ne as f64 * f64::EPSILON * expected.norm();
        assert!((matrix.pf_m[qp] - expected).norm() < bound);
        if real {
            assert!((matrix.pf_m_real[qp] - expected.re).abs() < bound);
        }
    }
    println!("n={n} qp={start}..{end} real={real} {ns} ns");
}

fn main() {
    for (n, start, count, reps) in [
        (16, 0, 32, 60),
        (16, 992, 32, 20),
        (32, 240, 16, 12),
        (64, 120, 8, 8),
        (128, 15, 1, 8),
    ] {
        for real in [false, true] {
            run(n, start, count, real, reps);
        }
    }
}
