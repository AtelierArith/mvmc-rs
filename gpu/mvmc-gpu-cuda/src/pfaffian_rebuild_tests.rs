use mvmc_gpu::{
    pfaffian_inverse_batched,
    testkit::{random_planes, TestScalar},
    Backend, PfScalar, PlaneStatus,
};
use num_complex::Complex64;
use tenferro_ext::raw_exec::{with_kernel_exec, with_raw_exec, Arg};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

#[path = "pfaffian_extreme_tests.rs"]
mod extreme;
#[path = "pfaffian_fp32_tests.rs"]
mod fp32;
#[path = "pfaffian_growth_tests.rs"]
mod growth;
#[path = "pfaffian_product_tests.rs"]
mod products;
#[path = "pfaffian_ratio_tests.rs"]
mod ratios;
#[path = "pfaffian_refactor_tests.rs"]
mod refactor_range;

// The PTX entry point determines both the scalar width and the stride
// of a complex element. Check the ABI before allocating a test batch.
fn rebuild_geometry(kernel: &str, n: usize, lanes: usize) -> (usize, u32, u32) {
    let (bytes, expected_lanes) = match kernel {
        "pfinv_f32" => (4, 1),
        "pfinv_c32" => (4, 2),
        "pfinv_f64" | "pfinv_reference_f64" | "pfinv_f64_wide" => (8, 1),
        "pfinv_c64" | "pfinv_reference_c64" | "pivot_probe" => (8, 2),
        // The resident probe uses fixed storage for four complex rows.
        "refactor_small" if matches!(n, 2 | 4) => (8, 2),
        _ => panic!("unexpected rebuild kernel {kernel}"),
    };
    assert_eq!(lanes, expected_lanes, "{kernel}");
    assert!((2..=super::MAX_N).contains(&n) && n.is_multiple_of(2));
    let (mut nt, shared) = super::launch_geometry(n, bytes, lanes);
    if kernel == "pfinv_f64_wide" {
        // The optimized real path has 32 warp slots independent of nt.
        assert!(n >= 128);
        nt = 1024;
    }
    (bytes, nt, shared)
}

#[test]
fn full_rebuild_geometry_keeps_panel_and_reference_within_shared_limit() {
    for (kernel, n) in [
        ("refactor_small", 2),
        ("refactor_small", 4),
        ("pivot_probe", 64),
    ] {
        assert_eq!(
            rebuild_geometry(kernel, n, 2),
            rebuild_geometry("pfinv_c64", n, 2)
        );
    }
    for n in (2..=super::MAX_N).step_by(2) {
        for (kernel, lanes) in [
            ("pfinv_f32", 1),
            ("pfinv_c32", 2),
            ("pfinv_f64", 1),
            ("pfinv_c64", 2),
            ("pfinv_reference_f64", 1),
            ("pfinv_reference_c64", 2),
        ] {
            let (bytes, nt, shared) = rebuild_geometry(kernel, n, lanes);
            assert_eq!(nt % 32, 0);
            // Include the static retry and balancing bits, singleton partners and
            // room for the existing pivot/product reduction variables.
            let reserved = (32 + 96) * 4 + 2 * super::MAX_N + 1024;
            assert!(
                shared as usize + reserved <= 48 * 1024,
                "n={n} lanes={lanes} shared={shared}"
            );
            if kernel.ends_with("32") {
                // Generic scratch holds n elements, one score and row per
                // thread, then two i32 permutations of length n.
                assert_eq!(bytes, 4);
                assert_eq!(nt as usize, n.next_power_of_two().clamp(32, 256));
                assert_eq!(shared as usize, 4 * n * lanes + 8 * nt as usize + 8 * n);
            } else if n >= 64 {
                assert!(shared as usize >= 20 * n * lanes + 4 * n);
            }
        }
        if n >= 128 {
            let (_, _, shared) = rebuild_geometry("pfinv_f64", n, 1);
            assert_eq!(rebuild_geometry("pfinv_f64_wide", n, 1), (8, 1024, shared));
        }
    }
}

fn rebuild(
    engine: &mut CudaEngine,
    kernel: &str,
    input: &[f64],
    n: usize,
    lanes: usize,
) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
    let (bytes, nt, shared) = rebuild_geometry(kernel, n, lanes);
    let stride = n * n * lanes;
    assert!(!input.is_empty() && input.len().is_multiple_of(stride));
    let count = input.len() / stride;
    with_kernel_exec(engine, "pfaffian.rebuild.probe", |exec| {
        let module = exec.module(crate::DEVICE_PTX, &[kernel])?;
        let a = if bytes == 4 {
            let values: Vec<_> = input.iter().map(|&v| v as f32).collect();
            exec.upload_f32(&values)?
        } else {
            exec.upload_f64(input)?
        };
        let alloc = |len| {
            if bytes == 4 {
                exec.alloc(len)
            } else {
                exec.alloc_f64(len)
            }
        };
        let w = alloc(input.len())?;
        let out = alloc(input.len())?;
        let pf = alloc(count * lanes)?;
        let status = exec.alloc_i32(count)?;
        // SAFETY: one block owns one complete plane of the checked element
        // width, its equally sized scratch and inverse, one Pf and one INFO.
        unsafe {
            exec.launch(
                module.function(kernel)?,
                (u32::try_from(count).unwrap(), 1, 1),
                nt,
                shared,
                &[
                    Arg::P(exec.ptr(&a)?),
                    Arg::P(exec.ptr(&w)?),
                    Arg::P(exec.ptr(&out)?),
                    Arg::P(exec.ptr(&pf)?),
                    Arg::P(exec.ptr(&status)?),
                    Arg::I(n as i32),
                ],
            )?;
        }
        let read = |buffer, len| {
            if bytes == 4 {
                let values = exec.download_f32(buffer, len)?;
                Ok(values.into_iter().map(f64::from).collect())
            } else {
                exec.download_f64(buffer, len)
            }
        };
        Ok((
            read(&out, input.len())?,
            read(&pf, count * lanes)?,
            exec.download_i32(&status, count)?,
        ))
    })
    .unwrap()
}

fn check<T: PfScalar + TestScalar>(engine: &mut CudaEngine, kernel: &str) {
    for n in [24, 26, 64, 128, 130, 256] {
        let count = 5;
        let mut input = random_planes::<T>(n, count, 731 + n as u64);
        input[4 * n * n..].fill(T::zero_value());
        let expected = pfaffian_inverse_batched(&Backend::CpuPfapack, &input, n, count, 1).unwrap();
        let lanes = T::lanes();
        let (actual, pf, status) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, lanes);
        let to_complex =
            |data: &[f64]| Complex64::new(data[0], if lanes == 2 { data[1] } else { 0.0 });
        let expected_pf = T::as_f64_lanes(&expected.pf);
        let expected_inv = T::as_f64_lanes(&expected.inv);
        let input = T::as_f64_lanes(&input);
        for plane in 0..count {
            let code = match expected.status[plane] {
                PlaneStatus::Ok => 0,
                PlaneStatus::ZeroPivot { row } => row as i32,
                PlaneStatus::NonFinite => -1,
            };
            assert_eq!(status[plane], code, "n={n} lanes={lanes} plane={plane}");
            let p = to_complex(&pf[plane * lanes..]);
            let e = to_complex(&expected_pf[plane * lanes..]);
            assert!(
                (p - e).norm() <= 1e-10 * e.norm().max(1.0),
                "n={n} plane={plane} Pf {p} vs {e}"
            );
            let base = plane * n * n * lanes;
            let entry =
                |data: &[f64], i: usize, j: usize| to_complex(&data[base + (i + j * n) * lanes..]);
            if code != 0 {
                assert!(actual[base..base + n * n * lanes].iter().all(|&x| x == 0.0));
                continue;
            }
            // f64::max in the norm checks below can discard a NaN.
            assert!(
                actual[base..base + n * n * lanes]
                    .iter()
                    .all(|x| x.is_finite()),
                "n={n} plane={plane} nonfinite inverse"
            );
            let mut norm_a = 0.0f64;
            let mut norm_inv = 0.0f64;
            let mut residual = 0.0f64;
            let mut difference = 0.0f64;
            for i in 0..n {
                norm_a = norm_a.max((0..n).map(|j| entry(input, i, j).norm()).sum());
                norm_inv = norm_inv.max((0..n).map(|j| entry(expected_inv, i, j).norm()).sum());
                let mut row = 0.0;
                for j in 0..n {
                    let mut r = -Complex64::new(f64::from(i == j), 0.0);
                    for k in 0..n {
                        r += entry(input, i, k) * entry(&actual, k, j);
                    }
                    row += r.norm();
                    difference =
                        difference.max((entry(&actual, i, j) - entry(expected_inv, i, j)).norm());
                }
                residual = residual.max(row);
            }
            // Backward residual and conditioning-scaled forward comparison
            // against independent C-order upper LTL, for n-term dot products.
            let bound = 64.0 * f64::EPSILON * n as f64;
            assert!(
                residual / (norm_a * norm_inv) <= bound,
                "n={n} plane={plane} residual={residual:e}"
            );
            assert!(
                difference <= bound * (norm_a * norm_inv).max(1.0) * norm_inv,
                "n={n} plane={plane} inverse difference={difference:e}"
            );
        }
    }
}

// Nonzero connecting edges avoid a zero separator in the full LTL path.
// Pf = a*d, inv[0,3] = -b/(a*d). Extra unit edges preserve both values.
fn tridiagonal<T: TestScalar>(n: usize, a: f64, b: T, d: f64) -> Vec<T> {
    let mut input = vec![T::zero(); n * n];
    for i in 0..n - 1 {
        let edge = match i {
            0 => T::from_pair(a, 0.),
            1 => b,
            2 => T::from_pair(d, 0.),
            _ => T::one(),
        };
        input[i + (i + 1) * n] = edge;
        input[i + 1 + i * n] = -edge;
    }
    input
}

#[test]
#[ignore = "requires CUDA; restore original input after paired inverse overflow"]
fn paired_inverse_overflow_restores_reference_input() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let n = 64;
    // The first input overflows both the paired factor -b/a and the
    // forward solve's b*(1/a). The second overflows b*(1/d) in the
    // opposite direction despite all pivots being normal.
    for (a, b, d) in [
        (1e-308, 2., 1e308),
        (2_f64.powi(1020), 1024., 2_f64.powi(-1020)),
    ] {
        let real = tridiagonal(n, a, b, d);
        let complex = tridiagonal(n, a, Complex64::new(b, 0.), d);
        for (kernel, input, lanes) in [
            ("pfinv_reference_f64", real.as_slice(), 1),
            ("pfinv_f64", real.as_slice(), 1),
            ("pfinv_reference_c64", Complex64::as_f64_lanes(&complex), 2),
            ("pfinv_c64", Complex64::as_f64_lanes(&complex), 2),
        ] {
            let (inv, pf, status) = rebuild(&mut engine, kernel, input, n, lanes);
            assert_eq!(status, [0], "{kernel} a={a}");
            assert!((pf[0] - a * d).abs() <= 1e-13, "{kernel}");
            assert!(pf[1..].iter().all(|&x| x.abs() <= 1e-13), "{kernel}");
            // Form the finite Pf first. The exact odd-column cofactors
            // repeat beyond the 4x4 prefix because every later edge is 1.
            for (k, entry) in inv.chunks_exact(lanes).enumerate() {
                let (i, j) = (k % n, k / n);
                let (r, c) = (i.min(j), i.max(j));
                let upper = if !r.is_multiple_of(2) || c.is_multiple_of(2) {
                    0.
                } else {
                    match (r, c) {
                        (0, 1) => -1. / a,
                        (0, _) => -b / (a * d),
                        (2, _) => -1. / d,
                        _ => -1.,
                    }
                };
                let expected = if i < j { upper } else { -upper };
                // Keep the original relative bound, including on the tiny
                // pair. Only subnormal rounding is allowed at zero.
                let tol = 1e-13 * expected.abs() + 8. * f64::from_bits(1);
                assert!(
                    (entry[0] - expected).abs() <= tol,
                    "{kernel} a={a} ({i},{j})"
                );
                assert!(entry[1..]
                    .iter()
                    .all(|&x| x.abs() <= 8. * f64::from_bits(1)));
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA; normal pivots can yield an unrepresentable inverse"]
fn inverse_overflow_with_finite_reciprocals_is_local_to_one_plane() {
    fn check_batch<T: TestScalar>(engine: &mut CudaEngine, kernel: &str, n: usize) {
        // Every pivot and reciprocal is normal. The common Pf is 2^-1000.
        // The inverse entry (0,3) has magnitude 2^1023 and 2^1030 respectively.
        // Exercise an overflowing imaginary component with a purely imaginary b.
        let t = 2_f64.powi(-500);
        let edge = |x| {
            if T::COMPLEX {
                T::from_pair(0., x)
            } else {
                T::from_pair(x, 0.)
            }
        };
        let mut input = tridiagonal(n, t, edge(2_f64.powi(23)), t);
        input.extend(tridiagonal(n, t, edge(2_f64.powi(30)), t));
        let lanes = T::lanes();
        let (inv, pf, status) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, lanes);
        assert_eq!(status, [0, -1], "{kernel} n={n}");
        // Unit spectator pairs add only exact products. Allow a few roundings
        // at the scale of the tiny Pf and the large but finite cofactor ratio.
        let tol = 8. * f64::EPSILON;
        for value in pf.chunks_exact(lanes) {
            assert!((value[0] / (t * t) - 1.).abs() <= tol, "{kernel} n={n}");
            assert!(value[1..].iter().all(|&x| x.abs() <= tol * (t * t)));
        }
        let (good, failed) = inv.split_at(n * n * lanes);
        assert!(good.iter().all(|x| x.is_finite()), "{kernel} n={n}");
        assert!(failed.iter().all(|&x| x == 0.), "{kernel} n={n}");
        let expected = -2_f64.powi(1023);
        let ij = 3 * n * lanes + lanes - 1;
        let ji = 3 * lanes + lanes - 1;
        assert!((good[ij] / expected - 1.).abs() <= tol, "{kernel} n={n}");
        assert!((good[ji] / expected + 1.).abs() <= tol, "{kernel} n={n}");
    }
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [4, 64, 128, 130] {
        check_batch::<f64>(&mut engine, "pfinv_f64", n);
        check_batch::<Complex64>(&mut engine, "pfinv_c64", n);
    }
}

#[test]
#[ignore = "requires CUDA; production real/complex full rebuilds against CPU and inverse identities"]
fn full_panel_rebuilds_match_cpu_and_inverse_residuals() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check::<f64>(&mut engine, "pfinv_f64");
    check::<Complex64>(&mut engine, "pfinv_c64");
}

fn analytical_batch<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    input: &[T],
    view: fn(&[f64]) -> &[T],
    check: impl FnOnce(usize, &[T], &[T], &[T], &[PlaneStatus]),
) {
    let kernel = if T::COMPLEX { "pfinv_c64" } else { "pfinv_f64" };
    let (inv, pf, st) = rebuild(engine, kernel, T::as_f64_lanes(input), n, T::lanes());
    let statuses: Vec<_> = st.into_iter().map(PlaneStatus::from_code).collect();
    check(n, input, view(&inv), view(&pf), &statuses);
}

#[test]
#[ignore = "requires CUDA"]
fn mixed_batch_preserves_bounded_pivot_ratios() {
    use mvmc_gpu::testkit::{bounded_pivot_planes, check_bounded_pivots};
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [4, 64, 128, 130] {
        analytical_batch(
            &mut engine,
            n,
            &bounded_pivot_planes(n),
            |x| x,
            check_bounded_pivots,
        );
        analytical_batch(
            &mut engine,
            n,
            &bounded_pivot_planes(n),
            |x| crate::complex_pairs(x).unwrap(),
            check_bounded_pivots,
        );
    }
}

#[test]
#[ignore = "requires CUDA; preserve finite columns when another rank-two coefficient overflows"]
fn rank_two_overflow_preserves_independent_cancellations() {
    use mvmc_gpu::testkit::{check_rank_two_overflow, rank_two_overflow_planes};
    fn check_columns<T: TestScalar>(engine: &mut CudaEngine, n: usize, view: fn(&[f64]) -> &[T]) {
        analytical_batch(
            engine,
            n,
            &rank_two_overflow_planes(n),
            view,
            |n, _, inv, pf, status| check_rank_two_overflow(n, inv, pf, status),
        );
    }
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [4, 6] {
        check_columns(&mut engine, n, |x| x);
        check_columns(&mut engine, n, |x| crate::complex_pairs(x).unwrap());
    }
}

#[test]
#[ignore = "requires CUDA; forward and reverse tridiagonal numerator overflow"]
fn mixed_batch_recovers_representable_tridiagonal_inverses() {
    use mvmc_gpu::testkit::{check_tridiagonal_inverses, tridiagonal_planes};
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [4, 64, 128, 130] {
        analytical_batch(
            &mut engine,
            n,
            &tridiagonal_planes(n),
            |x| x,
            check_tridiagonal_inverses,
        );
        analytical_batch(
            &mut engine,
            n,
            &tridiagonal_planes(n),
            |x| crate::complex_pairs(x).unwrap(),
            check_tridiagonal_inverses,
        );
    }
}

#[test]
#[ignore = "requires CUDA; full-skew C 1.5 separator recovery"]
fn full_skew_rebuild_checks_every_paired_divisor_after_a_separator() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // The n=6 case comes from C v1.5.0 test/full_skew_recovery_unit.c.
    // Larger sizes exercise the panel and optimized LTL launch paths.
    for n in [6, 64, 128, 130] {
        for (kernel, lanes) in [("pfinv_f64", 1), ("pfinv_c64", 2)] {
            let plane_len = n * n * lanes;
            let mut input = vec![0.0; 5 * plane_len];
            let mut pf_expected = Complex64::new(1.0, 0.0);
            let mut inverse_expected = vec![Complex64::new(0.0, 0.0); n * n];
            for (plane, first) in [1.5, 0.0, 1e-310, f64::NAN, 1e308].into_iter().enumerate() {
                for i in (0..n).step_by(2) {
                    let re = match i {
                        0 => first,
                        2 => 2.5,
                        4 => 3.5,
                        _ => 1.0,
                    };
                    let im = if lanes == 2 && i == 2 { 0.25 } else { 0.0 };
                    let upper = (i + (i + 1) * n) * lanes + plane * plane_len;
                    let lower = (i + 1 + i * n) * lanes + plane * plane_len;
                    input[upper] = re;
                    input[lower] = -re;
                    if lanes == 2 {
                        input[upper + 1] = im;
                        input[lower + 1] = -im;
                    }
                    if plane == 0 {
                        let value = Complex64::new(re, im);
                        pf_expected *= value;
                        inverse_expected[i + (i + 1) * n] = -value.inv();
                        inverse_expected[i + 1 + i * n] = value.inv();
                    }
                }
            }
            let (inv, pf, status) = rebuild(&mut engine, kernel, &input, n, lanes);
            assert_eq!(
                status,
                [0, n as i32 - 2, -1, n as i32 - 2, -1],
                "{kernel} n={n}"
            );
            let scalar =
                |data: &[f64]| Complex64::new(data[0], if lanes == 2 { data[1] } else { 0.0 });
            assert!(
                (scalar(&pf) - pf_expected).norm() <= 1e-13,
                "{kernel} n={n}"
            );
            for (entry, expected) in inv[..plane_len].chunks_exact(lanes).zip(inverse_expected) {
                assert!((scalar(entry) - expected).norm() <= 1e-14, "{kernel} n={n}");
            }
            assert!(pf[lanes..].iter().all(|&value| value == 0.0));
            assert!(inv[plane_len..].iter().all(|&value| value == 0.0));
        }
    }
}
