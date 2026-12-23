//! Analytic single-precision controls for the standalone rebuilds (#1523).

use super::{
    cuda_devices, pfaffian_inverse_batched, rebuild, Backend, CudaEngine, PfScalar, PlaneStatus,
};
use num_complex::Complex64 as Z;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

#[path = "pfaffian_fp32_range_tests.rs"]
mod range;

const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

// Uppers in EDGES order, first failed pivot (or -1 for a nonfinite Pf),
// and Pf = a*f - b*e + c*d. The first plane pivots on row 0 of column 3.
fn cases(lanes: usize) -> [([Z; 6], i32, Z); 5] {
    let (dense, pf, phase) = if lanes == 1 {
        (
            [2., -3., 5., 7., 1., 2.].map(Z::from),
            Z::from(42.),
            Z::from(-3.),
        )
    } else {
        (
            [
                Z::new(1., 2.),
                Z::new(-2., 1.),
                Z::new(4., -3.),
                Z::new(1., 1.),
                Z::new(-1., -1.),
                Z::new(2., 1.),
            ],
            Z::new(4., 5.),
            2. * Z::I,
        )
    };
    let nan = Z::from(f64::NAN);
    [
        (dense, 0, pf),
        ([0., 0., 0., 1., 2., 4.].map(Z::from), 1, Z::ZERO),
        ([Z::ZERO; 6], 3, Z::ZERO),
        ([f64::NAN, 0., 0., 1., 0., 1.].map(Z::from), -1, nan),
        (
            [phase, Z::ZERO, Z::ZERO, Z::ONE, Z::ZERO, Z::from(2.)],
            0,
            phase * 2.,
        ),
    ]
}

fn batch(n: usize, lanes: usize) -> Vec<f64> {
    let mut planes = vec![Z::ZERO; cases(lanes).len() * n * n];
    for (plane, (upper, _, _)) in planes.chunks_exact_mut(n * n).zip(cases(lanes)) {
        // Elimination from the far end of the chain of ones leaves the
        // leading four rows and their signed cofactors unchanged.
        for ((i, j), x) in EDGES
            .into_iter()
            .zip(upper)
            .chain((3..n - 1).map(|i| ((i, i + 1), Z::ONE)))
        {
            plane[i + j * n] = x;
            plane[j + i * n] = -x;
        }
    }
    if lanes == 1 {
        planes.into_iter().map(|x| x.re).collect()
    } else {
        Z::as_f64_lanes(&planes).to_vec()
    }
}

// The expected results come from the four-row expansion. Exercise them
// on the CPU as well so a lane or sign mistake is visible without a GPU.
#[test]
fn mixed_fp32_controls_match_the_analytic_cofactors_on_the_host() {
    fn run<T: PfScalar>(n: usize, input: &[T]) {
        let count = cases(T::lanes()).len();
        let result = pfaffian_inverse_batched(&Backend::CpuPfapack, input, n, count, 1).unwrap();
        let status: Vec<_> = result
            .status
            .into_iter()
            .map(PlaneStatus::to_code)
            .collect();
        check(
            "CPU",
            n,
            T::lanes(),
            f64::EPSILON,
            T::as_f64_lanes(&result.inv),
            T::as_f64_lanes(&result.pf),
            &status,
        );
    }
    for n in [4, 64, 128] {
        run(n, &batch(n, 1));
        run(n, crate::complex_pairs(&batch(n, 2)).unwrap());
    }
}

#[test]
#[ignore = "requires CUDA for real and complex single-precision rebuilds"]
fn mixed_fp32_planes_preserve_pivot_sign_phase_cofactors_and_traffic() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (kernel, lanes) in [("pfinv_f32", 1), ("pfinv_c32", 2)] {
        for n in [4, 64, 128] {
            let input = batch(n, lanes);
            let count = cases(lanes).len();
            let before = raw_exec_counters();
            let (inv, pf, status) = rebuild(&mut engine, kernel, &input, n, lanes);
            assert_eq!(
                raw_exec_counters() - before,
                RawExecCounters {
                    scopes: 1,
                    upload_calls: 1,
                    upload_bytes: (input.len() * 4) as u64,
                    download_calls: 3,
                    download_bytes: ((input.len() + count * lanes + count) * 4) as u64,
                    synchronizations: 4, // three full reads and the final scope wait
                }
            );
            check(kernel, n, lanes, f32::EPSILON as f64, &inv, &pf, &status);
        }
    }
}

fn check(kernel: &str, n: usize, lanes: usize, eps: f64, inv: &[f64], pf: &[f64], status: &[i32]) {
    let get = |values: &[f64], i: usize| {
        let x = &values[i * lanes..];
        Z::new(x[0], if lanes == 1 { 0. } else { x[1] })
    };
    for (q, ([a, b, c, d, e, f], info, want)) in cases(lanes).into_iter().enumerate() {
        let label = format!("{kernel} n={n} plane={q}");
        assert_eq!(status[q], info, "{label}");
        let got = get(pf, q);
        let stride = n * n * lanes;
        let plane = &inv[q * stride..(q + 1) * stride];
        if info != 0 {
            assert!(plane.iter().all(|&x| x == 0.), "{label}");
            if info == -1 {
                assert!(!got.is_finite(), "{label} Pf={got}");
            } else {
                assert_eq!(got, Z::ZERO, "{label}");
            }
            continue;
        }
        // Only the leading four rows need rounded arithmetic.
        // Allow 16 epsilons in the working precision for the update, solve and
        // products. A zero cofactor has no absolute tolerance.
        let close = |x: Z, y: Z| (x - y).norm() <= 16. * eps * y.norm();
        assert!(close(got, want), "{label} Pf={got} expected {want}");
        assert!(plane.iter().all(|x| x.is_finite()), "{label}");
        for ((i, j), z) in EDGES.into_iter().zip([-f, e, -d, -c, b, -a]) {
            for (r, s, cofactor) in [(i, j, z), (j, i, -z)] {
                let actual = get(plane, r + s * n) * want;
                assert!(
                    close(actual, cofactor),
                    "{label} ({r},{s}) {actual}/{cofactor}"
                );
            }
        }
    }
}
