//! Device diagnostics for the invalid-plane and repair paths (#1455).
//! Pass the site permutation separately, as in the FSZ Lanczos and interval callers.
use super::growth::{check_pf, direct_case, Case};
use super::{cuda_devices, with_raw_exec, CudaEngine, TestScalar};
use mvmc_gpu::testkit::{
    check_rank_two_growth, check_small_rhs_inverse, rank_two_growth_with_x, small_nonzero_inverse,
    small_rhs_plane,
};
use num_complex::Complex64;
use tenferro_ext::raw_exec::{raw_exec_counters, Arg, RawExecCounters};

#[path = "pfaffian_isolated_tests.rs"]
mod isolated;
#[path = "pfaffian_leaf_tests.rs"]
mod leaf;

#[repr(i32)]
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Refactor,
    MaskedRepair,
    Pfaffian,
    SkipAll,
}

fn sentinel<T: TestScalar>() -> T {
    T::from_pair(-17., 13.)
}

struct ResultPlanes<T> {
    inv: Vec<T>,
    pf: Vec<T>,
    valid: Vec<i32>,
    all: i32,
}

fn probe<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    input: &[T],
    mode: Mode,
    exchange: bool,
) -> ResultPlanes<T> {
    run_probe(engine, n, input, mode, exchange, 0)
}

fn run_probe<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    input: &[T],
    mode: Mode,
    exchange: bool,
    iterations: usize,
) -> ResultPlanes<T> {
    assert!(n.is_multiple_of(2) && input.len().is_multiple_of(n * n));
    assert!(!T::COMPLEX || matches!(mode, Mode::Refactor | Mode::Pfaffian));
    let count = input.len() / (n * n);
    let walkers = if iterations == 0 { 1 } else { 64 };
    let kernel = if T::COMPLEX {
        "refactor_probe_c64"
    } else {
        "refactor_probe_f64"
    };
    with_raw_exec(engine, "pfaffian.refactor.range", |exec| {
        let module = crate::load_module(exec, &["refactor_probe_f64", "refactor_probe_c64"])?;
        let mut inv = vec![sentinel::<T>(); walkers * input.len()];
        let mut pf = vec![sentinel::<T>(); walkers * count];
        let mut valid = vec![-7i32; walkers * (count + 1)];
        let table = exec.upload_f64(T::as_f64_lanes(input))?;
        let y = exec.upload_f64(T::as_f64_lanes(&inv))?;
        let p = exec.upload_f64(T::as_f64_lanes(&pf))?;
        let flags = exec.alloc_bytes(4 * valid.len())?;
        let fac = exec.alloc_f64(walkers * n * n * T::lanes())?;
        let work = exec.alloc_f64(walkers * n * n * T::lanes())?;
        let shared = 4 * n + 8 * (2 * n * T::lanes() + count);
        // SAFETY: each walker has count full planes, one flag per plane and
        // a final aggregate flag. Even n aligns both vectors after rs.
        unsafe {
            exec.upload(exec.ptr(&flags)?, &valid)?;
            let launch = || {
                exec.launch(
                    module.function(kernel)?,
                    (walkers as u32, 1, 1),
                    128,
                    shared as u32,
                    &[
                        Arg::P(exec.ptr(&table)?),
                        Arg::P(exec.ptr(&y)?),
                        Arg::P(exec.ptr(&p)?),
                        Arg::P(exec.ptr(&flags)?),
                        Arg::P(exec.ptr(&fac)?),
                        Arg::P(exec.ptr(&work)?),
                        Arg::I(n as i32),
                        Arg::I(count as i32),
                        Arg::I(mode as i32),
                        Arg::I(i32::from(exchange)),
                    ],
                )
            };
            let mut micros = Vec::new();
            let mut traffic = RawExecCounters::default();
            for run in 0..if iterations == 0 { 1 } else { 8 } {
                if iterations != 0 {
                    exec.synchronize()?;
                }
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                for _ in 0..iterations.max(1) {
                    launch()?;
                }
                traffic = raw_exec_counters() - before;
                assert_eq!(traffic, RawExecCounters::default());
                if iterations != 0 {
                    exec.synchronize()?;
                    if run != 0 {
                        micros.push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
                    }
                }
            }
            if !micros.is_empty() {
                micros.sort_by(f64::total_cmp);
                let label = if mode == Mode::Pfaffian {
                    "block"
                } else {
                    "refactor"
                };
                eprintln!(
                    "{kernel} {label} n={n} walkers={walkers} planes={count} \
                     launches={iterations} median_us={:.2} kernel_traffic={traffic:?}",
                    micros[3]
                );
            }
            // All timed blocks receive the same inputs. Inspect walker 0.
            inv.truncate(input.len());
            pf.truncate(count);
            valid.truncate(count + 1);
            exec.download(&mut inv, exec.ptr(&y)?)?;
            exec.download(&mut pf, exec.ptr(&p)?)?;
            exec.download(&mut valid, exec.ptr(&flags)?)?;
        }
        let all = valid.pop().unwrap();
        Ok(ResultPlanes {
            inv,
            pf,
            valid,
            all,
        })
    })
    .unwrap()
}

fn measure<T: TestScalar>(engine: &mut CudaEngine) {
    for (n, iterations) in [(16, 32), (64, 8), (128, 3)] {
        let input = mvmc_gpu::testkit::random_planes::<T>(n, 2, 771 + n as u64);
        for mode in [Mode::Refactor, Mode::Pfaffian] {
            let out = run_probe(engine, n, &input, mode, false, iterations);
            assert!(out
                .pf
                .iter()
                .all(|p| p.modulus().is_finite() && *p != T::zero()));
            if mode == Mode::Refactor {
                assert_eq!(out.all, 1);
                assert_eq!(out.valid, [1, 1]);
                assert!(out.inv.iter().all(|x| x.modulus().is_finite()));
                for (a, b) in input.chunks_exact(n * n).zip(out.inv.chunks_exact(n * n)) {
                    // Check a diagonal entry of -A invM = I outside the timing loop.
                    let mut dot = T::zero();
                    let mut scale = 1.;
                    for j in 0..n {
                        let term = a[j * n] * b[j];
                        dot = dot - term;
                        scale += term.modulus();
                    }
                    assert!((dot - T::one()).modulus() <= 32. * n as f64 * f64::EPSILON * scale);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA to measure ordinary refactors and standalone Pfaffians"]
fn ordinary_refactor_traffic_and_latency() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    measure::<f64>(&mut engine);
    measure::<Complex64>(&mut engine);
}

fn check_pivot<T: TestScalar>(engine: &mut CudaEngine, phase: T) {
    let mut input = Vec::new();
    for e in [1022, 1023, 1024] {
        let z = phase * T::from_pair(f64::MIN_POSITIVE / 2_f64.powi(e - 1022), 0.);
        input.extend([T::zero(), -z, z, T::zero()]);
    }
    let out = probe(engine, 2, &input, Mode::Refactor, false);
    assert_eq!(out.valid, [1, 1, 0]);
    assert_eq!(out.all, 0);
    for (q, plane) in out.inv.as_chunks::<4>().0.iter().take(2).enumerate() {
        let z = input[4 * q + 2];
        check_pf(out.pf[q], z);
        // Scale the reciprocal into unit range. At e=1023 the two
        // finite entries have an unrepresentable difference.
        assert!((z * plane[2] - T::one()).modulus() <= 4. * f64::EPSILON);
        assert!((z * plane[1] + T::one()).modulus() <= 4. * f64::EPSILON);
    }
    assert!(out.inv[8..].iter().all(|&x| x == sentinel()));
}

#[test]
#[ignore = "requires CUDA to check skew publication before and after reciprocal overflow"]
fn publishing_a_finite_reciprocal_does_not_overflow_the_difference() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_pivot(&mut engine, 1.);
    check_pivot(&mut engine, Complex64::ONE);
    check_pivot(&mut engine, Complex64::I);
}

fn check_inverse<T: TestScalar>(n: usize, case: &Case<T>, exchange: bool, pf: T, inv: &[T]) {
    let (mut a, mut expected_pf, mut expected) = case.clone();
    if exchange {
        expected_pf = -expected_pf;
        for plane in [&mut a, &mut expected] {
            for i in 0..n {
                plane.swap(1 + n * i, 2 + n * i);
            }
            for i in 0..n {
                plane.swap(i + n, i + 2 * n);
            }
        }
    }
    check_pf(pf, expected_pf);
    // The sampler stores -A^-1.
    let actual = inv.iter().map(|&x| -x).collect::<Vec<_>>();
    check_rank_two_growth(n, &a, &actual, &expected);
}

fn check_cases<T: TestScalar>(engine: &mut CudaEngine, n: usize, phased: bool, exponents: &[i32]) {
    let mut cases = exponents
        .iter()
        .map(|&e| direct_case::<T>(n, phased, e))
        .collect::<Vec<_>>();
    cases.push(small_nonzero_inverse(n, phased));
    let input = cases
        .iter()
        .flat_map(|(a, _, _)| a.iter().copied())
        .collect::<Vec<_>>();
    for exchange in [false, true] {
        let out = probe(engine, n, &input, Mode::Refactor, exchange);
        assert_eq!(
            out.valid,
            vec![1; cases.len()],
            "n={n} exchange={exchange} pf={:?}",
            out.pf
        );
        assert_eq!(out.all, 1);
        for (q, (case, inv)) in cases.iter().zip(out.inv.chunks_exact(n * n)).enumerate() {
            check_inverse(n, case, exchange, out.pf[q], inv);
        }
    }
}

fn check_refactors(exponents: &[i32]) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128] {
        check_cases::<f64>(&mut engine, n, false, exponents);
        check_cases::<Complex64>(&mut engine, n, false, exponents);
        check_cases::<Complex64>(&mut engine, n, true, exponents);
    }
}

#[test]
#[ignore = "requires CUDA to check Gauss-Jordan publication"]
fn finite_refactors_enforce_exact_support_and_keep_tiny_cofactors() {
    check_refactors(&[1, 64]);
}

#[test]
#[ignore = "requires CUDA to check unblocked and panel product range"]
fn intermediate_product_overflow_does_not_invalidate_a_finite_refactor() {
    check_refactors(&[512, 1022]);
}

#[test]
#[ignore = "requires CUDA to check masked real interval repair"]
fn repair_mask_preserves_skipped_and_invalid_storage() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128] {
        let cases = [
            direct_case::<f64>(n, false, 64),
            small_nonzero_inverse(n, false),
        ];
        let mut input = vec![0.; 4 * n * n];
        for (plane, (a, _, _)) in input.chunks_exact_mut(n * n).step_by(2).zip(&cases) {
            plane.copy_from_slice(a);
        }
        // No gather or factorization barrier runs when the mask is empty.
        let skipped = probe(&mut engine, n, &input, Mode::SkipAll, true);
        assert_eq!(skipped.all, 1);
        assert_eq!(skipped.valid, [-7; 4]);
        assert!(skipped
            .pf
            .iter()
            .chain(&skipped.inv)
            .all(|&x| x == sentinel()));
        for mode in [Mode::MaskedRepair, Mode::Refactor] {
            let out = probe(&mut engine, n, &input, mode, true);
            let masked = mode == Mode::MaskedRepair;
            let skipped = if masked { -7 } else { 0 };
            assert_eq!(out.all, i32::from(masked));
            assert_eq!(out.valid, [1, skipped, 1, skipped]);
            for (q, inv) in out.inv.chunks_exact(n * n).enumerate() {
                if q % 2 == 0 {
                    check_inverse(n, &cases[q / 2], true, out.pf[q], inv);
                } else {
                    assert_eq!(out.pf[q], if masked { sentinel() } else { 0. });
                    assert!(inv.iter().all(|&x| x == sentinel()));
                }
            }
        }
    }
}

fn pairs<T: TestScalar>(n: usize, first: [T; 3]) -> Vec<T> {
    let mut a = vec![T::zero(); n * n];
    for i in (0..n).step_by(2) {
        let x = first.get(i / 2).copied().unwrap_or_else(T::one);
        a[i + (i + 1) * n] = x;
        a[i + 1 + i * n] = -x;
    }
    a
}

fn check_products<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    let power = |e| T::from_pair(2_f64.powi(e), 0.);
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for sign in [-1, 1] {
        let a = power(800 * sign);
        input.extend(pairs(n, [a, power(400 * sign), power(-400 * sign)]));
        expected.push(a);
    }
    if T::COMPLEX {
        // A common exponent can erase the small component before the
        // final product. Check real and imaginary lanes independently.
        let hi = 2_f64.powi(800);
        let lo = 2_f64.powi(-800);
        for z in [T::from_pair(hi, lo), T::from_pair(-lo, hi)] {
            for sign in [-1, 1] {
                input.extend(pairs(n, [z, power(400 * sign), power(-400 * sign)]));
                expected.push(z);
            }
        }
        // Both components fit even though the magnitude is infinite.
        let v = 1.5 * 2_f64.powi(1023);
        let z = T::from_pair(v, v);
        input.extend(pairs(n, [z, power(400), power(-400)]));
        expected.push(z);
        input.extend(pairs(
            n,
            [z, T::from_pair(0., 2_f64.powi(400)), power(-400)],
        ));
        expected.push(T::from_pair(-v, v));
    }
    let out = probe(engine, n, &input, Mode::Pfaffian, false);
    for (&actual, &want) in T::as_f64_lanes(&out.pf)
        .iter()
        .zip(T::as_f64_lanes(&expected))
    {
        let bound = 8. * f64::EPSILON * want.abs();
        assert!(
            (actual - want).abs() <= bound,
            "n={n} {actual:e} vs {want:e}"
        );
    }
    let limit = 2_f64.powi(1022);
    let last = f64::from_bits(limit.to_bits() - 1);
    for h in [1.5 * limit, 2. * limit] {
        let (mut edges, pf, _) = rank_two_growth_with_x::<T>(n, true, h, true, last);
        edges.extend(rank_two_growth_with_x::<T>(n, true, h, true, limit).0);
        let out = probe(engine, n, &edges, Mode::Pfaffian, false);
        check_pf(out.pf[0], pf);
        assert!(T::as_f64_lanes(&out.pf[1..2])
            .iter()
            .any(|v| !v.is_finite()));
    }
}

fn check_last_finite<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    let limit = 2_f64.powi(1022);
    // The exact product is 4x, independently of h. At h=1.25*limit
    // the rounded pivot product alone overflows just below the limit.
    let h = 1.25 * limit;
    let mut edges = Vec::new();
    let mut finite = Vec::new();
    for ulps in [2, 1, 0] {
        let x = f64::from_bits(limit.to_bits() - ulps);
        let (a, pf, _) = rank_two_growth_with_x::<T>(n, true, h, true, x);
        edges.extend(a);
        if ulps != 0 {
            finite.push(pf);
        }
    }
    for exchange in [false, true] {
        let out = probe(engine, n, &edges, Mode::Pfaffian, exchange);
        for (&got, &want) in out.pf.iter().zip(&finite) {
            check_pf(got, if exchange { -want } else { want });
        }
        assert!(T::as_f64_lanes(&out.pf[2..]).iter().any(|v| !v.is_finite()));
    }
    if n == 6 {
        // Here all three forced pairs have exponent 341. No single
        // factor reaches 2^342, yet their exact product is MAX.
        let p = 2_f64.powi(341);
        let last = f64::from_bits((2. * p).to_bits() - 1);
        let mut input = pairs(n, [p, p, last].map(|x| T::from_pair(x, 0.)));
        for (i, j, x) in [(0, 5, p), (0, 2, 1.25 * p), (2, 4, 1.25 * p)] {
            input[i + n * j] = T::from_pair(x, 0.);
            input[j + n * i] = T::from_pair(-x, 0.);
        }
        let out = probe(engine, n, &input, Mode::Pfaffian, false);
        check_pf(out.pf[0], T::from_pair(f64::MAX, 0.));
    }
}

#[test]
#[ignore = "requires CUDA to distinguish the two largest finite products from overflow"]
fn forced_pairs_preserve_the_last_finite_products() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128, 256] {
        check_last_finite::<f64>(&mut engine, n);
        check_last_finite::<Complex64>(&mut engine, n);
    }
}

#[test]
#[ignore = "requires CUDA to check direct proposal and observable Pfaffians"]
fn block_products_keep_both_components_and_reject_true_overflow() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128, 256] {
        check_products::<f64>(&mut engine, n);
        check_products::<Complex64>(&mut engine, n);
    }
}

fn check_rejections<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    let p = |e| T::from_pair(2_f64.powi(e), 0.);
    let mut input = Vec::new();
    for factors in [
        [p(800), p(400), T::one()],
        [p(-800), p(-400), T::one()],
        [T::zero(), T::one(), T::one()],
        [T::from_pair(f64::NAN, 0.), T::one(), T::one()],
        [T::from_pair(f64::from_bits(1), 0.), T::one(), T::one()],
    ] {
        input.extend(pairs(n, factors));
    }
    input.extend(small_nonzero_inverse::<T>(n, true).0);
    let out = probe(engine, n, &input, Mode::Refactor, false);
    assert_eq!(out.valid, [0, 0, 0, 0, 0, 1], "n={n} {:?}", out.pf);
    assert_eq!(out.all, 0);
    assert!(T::as_f64_lanes(&out.pf[..1]).iter().any(|v| !v.is_finite()));
    assert_eq!(out.pf[1], T::zero());
    assert_eq!(out.pf[2], T::zero());
    assert!(T::as_f64_lanes(&out.pf[3..4])
        .iter()
        .any(|v| !v.is_finite()));
    // A finite tiny Pfaffian has no finite reciprocal. The valid sibling
    // still publishes and all invalid planes keep their stale inverse.
    assert!(out.pf[4].modulus() > 0. && out.pf[4].modulus().is_finite());
    assert!(out.inv[..5 * n * n].iter().all(|&x| x == sentinel()));
    check_inverse(
        n,
        &small_nonzero_inverse(n, true),
        false,
        out.pf[5],
        &out.inv[5 * n * n..],
    );
}

#[test]
#[ignore = "requires CUDA for mixed valid, singular and range-error projections"]
fn invalid_refactors_do_not_publish_partial_inverses() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128] {
        check_rejections::<f64>(&mut engine, n);
        check_rejections::<Complex64>(&mut engine, n);
    }
}

/// A normwise residual can be tiny while one component has lost a
/// significant bit in the tridiagonal solve (#1467). Check both triangles
/// against the cofactor, including the resident solver's inverse sign.
fn check_small_rhs<T: TestScalar>(engine: &mut CudaEngine, n: usize, kernel: &str) {
    let cases = [false, true]
        .into_iter()
        .filter(|&phased| !phased || T::COMPLEX)
        .flat_map(|phased| [0, 1, -1, 2, -2].map(|q| (phased, q)))
        .flat_map(|(phased, q)| {
            [(false, false), (true, false), (true, true)]
                .map(|(reversed, reduced)| (phased, q, reversed, reduced))
        })
        .collect::<Vec<_>>();
    let input: Vec<T> = cases
        .iter()
        .flat_map(|&(phased, q, reversed, reduced)| {
            let mut a = small_rhs_plane(n, q, phased, reversed);
            if reduced {
                // Julia-mVMC #156 isolates the first rank-two update.
                // Removing these two edges leaves the cofactor unchanged.
                let start = n - 6;
                for (i, j) in [(1, 2), (2, 5)] {
                    a[start + i + n * (start + j)] = T::zero();
                    a[start + j + n * (start + i)] = T::zero();
                }
            }
            a
        })
        .collect();
    let lanes = T::lanes();
    let (inv, pf) = if kernel == "resident" {
        let result = probe(engine, n, &input, Mode::Refactor, false);
        assert_eq!(result.valid, vec![1; cases.len()]);
        assert_eq!(result.all, 1);
        (
            T::as_f64_lanes(&result.inv)
                .iter()
                .map(|x| -x)
                .collect::<Vec<_>>(),
            T::as_f64_lanes(&result.pf).to_vec(),
        )
    } else {
        let (inv, pf, status) = super::rebuild(engine, kernel, T::as_f64_lanes(&input), n, lanes);
        assert_eq!(status, vec![0; cases.len()], "{kernel} n={n}");
        (inv, pf)
    };
    let plane = n * n;
    for (k, (phased, q, reversed, reduced)) in cases.into_iter().enumerate() {
        // Pf = 2^525 (1 - q 2^-799), or exactly 2^525 in the reduced
        // case. The correction is below an ulp. Allow for rounding
        // the three complex factors separately.
        for (&x, y) in pf[k * lanes..][..lanes].iter().zip([2_f64.powi(525), 0.]) {
            assert!(
                (x - y).abs() <= 16. * f64::EPSILON * y.abs(),
                "{kernel} n={n} case={k} reduced={reduced} Pf {x:e} vs {y:e}"
            );
        }
        let a = &input[k * plane..][..plane];
        let b = &inv[k * plane * lanes..][..plane * lanes];
        check_small_rhs_inverse(a, b, n, q, phased, reversed);
    }
}

#[test]
#[ignore = "requires CUDA for batched, panel and resident skew inverses"]
fn tiny_rhs_does_not_disappear_next_to_a_large_complex_component() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128] {
        for kernel in ["pfinv_f64", "resident"] {
            check_small_rhs::<f64>(&mut engine, n, kernel);
        }
        for kernel in ["pfinv_c64", "resident"] {
            check_small_rhs::<Complex64>(&mut engine, n, kernel);
        }
        if n >= 64 {
            check_small_rhs::<f64>(&mut engine, n, "pfinv_reference_f64");
            check_small_rhs::<Complex64>(&mut engine, n, "pfinv_reference_c64");
        }
    }
    check_small_rhs::<f64>(&mut engine, 128, "pfinv_f64_wide");
}

#[path = "../../../tests/support/raised_cofactor.rs"]
mod raised;
#[path = "../../../tests/support/rank_update_range.rs"]
mod ring;

#[test]
#[ignore = "requires CUDA including the reference and paired refactor paths"]
fn tiny_rank_update_retains_the_cofactors_on_device() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 66, 128] {
        check_rank_update::<f64>(&mut engine, n);
        check_rank_update::<Complex64>(&mut engine, n);
    }
}

fn check_rank_update<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    use ring::Ring;
    let mut samples = Vec::new();
    let mut input = Vec::new();
    for phase in [Complex64::ONE, Complex64::I, Complex64::new(1., 1.)] {
        if !T::COMPLEX && phase.im != 0. {
            continue;
        }
        for (left, right, small) in [
            (501, 500, -575),
            (498, 500, -578),
            (512, 500, -519),
            (700, 500, -575),
        ]
        .into_iter()
        .chain(ring::wider(n))
        {
            for reversed in [false, true] {
                let case = Ring {
                    n,
                    left,
                    right,
                    small,
                    phase,
                    reversed,
                };
                let a = case.matrix(n == 66);
                input.extend(a.iter().map(|z| T::from_pair(z.re, z.im)));
                samples.push((case, a));
            }
        }
    }
    // A reversible D A D alone does not guarantee a representable
    // intermediate inverse. Retain single cofactors at both limits.
    let mut targets = Vec::new();
    for phase in [Complex64::ONE, Complex64::I] {
        if !T::COMPLEX && phase.im != 0. {
            continue;
        }
        raised::cases(n, phase, |a, i, j, expected| {
            input.extend(a.iter().map(|z| T::from_pair(z.re, z.im)));
            targets.push((i, j, expected));
        });
    }
    let count = samples.len() + targets.len();
    let elem = |values: &[f64], k| {
        if T::COMPLEX {
            Complex64::new(values[2 * k], values[2 * k + 1])
        } else {
            Complex64::from(values[k])
        }
    };
    let check = |inv: &[f64], pf: &[f64], sign: f64| {
        for (q, (case, a)) in samples.iter().enumerate() {
            case.check(a, elem(pf, q), |i, j| elem(inv, i + n * (j + q * n)) * sign);
        }
        for (k, &(i, j, expected)) in targets.iter().enumerate() {
            let offset = (k + samples.len()) * n * n;
            for got in [
                elem(inv, offset + i + n * j) * sign,
                -elem(inv, offset + j + n * i) * sign,
            ] {
                for (a, b) in [(got.re, expected.re), (got.im, expected.im)] {
                    assert!(
                        (a - b).abs() <= 16. * f64::EPSILON * b.abs(),
                        "n={n} sign={sign} case={k} B{i}{j}={got:?} expected {expected:?}"
                    );
                }
            }
        }
    };
    let kernels = if T::COMPLEX {
        ["pfinv_c64", "pfinv_reference_c64"]
    } else {
        ["pfinv_f64", "pfinv_reference_f64"]
    };
    let wide = (!T::COMPLEX && n >= 128).then_some("pfinv_f64_wide");
    for kernel in kernels.into_iter().chain(wide) {
        let (inv, pf, info) =
            super::rebuild(engine, kernel, T::as_f64_lanes(&input), n, T::lanes());
        assert_eq!(info, vec![0; count], "{kernel} n={n}");
        check(&inv, &pf, 1.);
    }
    let r = probe(engine, n, &input, Mode::Refactor, false);
    assert_eq!(r.valid, vec![1; count], "resident n={n}");
    assert_eq!(r.all, 1);
    check(T::as_f64_lanes(&r.inv), T::as_f64_lanes(&r.pf), -1.);
}

#[path = "pfaffian_flanked_tests.rs"]
mod flanked;
