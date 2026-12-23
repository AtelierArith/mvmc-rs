//! Finite complex pivots can overflow both the IZAMAX score and Smith's denominator.
use super::{cuda_devices, rebuild, with_raw_exec, CudaEngine, PfScalar, TestScalar};
use crate::interval::{
    InitialSlater, IntervalGeometry, IntervalHost, IntervalSampler, ResidentFailure,
    ResidentInterval, INTERVAL_KERNELS,
};
use num_complex::Complex64 as Z;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

const H: f64 = 2.0 / f64::MIN_POSITIVE; // 2^1023

// Analytic upper entries and reciprocals. Exercise both branches of Smith
// division, including a pivot whose Euclidean norm also overflows.
const FINITE: [(Z, Z); 6] = [
    (Z::new(3., 4.), Z::new(3. / 25., -4. / 25.)),
    (Z::new(H, H), Z::new(0.5 / H, -0.5 / H)),
    (
        Z::new(-1.5 * H, H),
        Z::new((-6. / 13.) / H, (-4. / 13.) / H),
    ),
    (Z::new(H, 1.5 * H), Z::new((4. / 13.) / H, (-6. / 13.) / H)),
    (
        Z::new(1.5 * H, 1.5 * H),
        Z::new((1. / 3.) / H, (-1. / 3.) / H),
    ),
    // Only the IZAMAX score overflows. The Smith denominator is 5H/3.
    (Z::new(-0.5 * H, 1.5 * H), Z::new(-0.2 / H, -0.6 / H)),
];

fn plane(z: Z) -> [Z; 4] {
    [Z::ZERO, -z, z, Z::ZERO] // column-major
}

fn check_plane(q: usize, pf: Z, inv: &[Z], resident: bool) {
    let (z, recip) = FINITE[q];
    // A handful of rounded Smith operations plus two subnormal quanta.
    // A fixed absolute tolerance at normal scale would accept a zero inverse.
    let check = |actual: Z, expected: Z| {
        for (a, e) in [(actual.re, expected.re), (actual.im, expected.im)] {
            let bound = 8. * f64::EPSILON * e.abs() + 2. * f64::from_bits(1);
            assert!(
                (a - e).abs() <= bound,
                "z={z:e} got {actual:e}, expected {expected:e}"
            );
        }
    };
    check(pf, z);
    // Resident invM = -A^-1. Standalone pfinv publishes A^-1.
    let sign = if resident { -1. } else { 1. };
    for (&a, e) in inv.iter().zip(plane(-recip * sign)) {
        check(a, e);
    }
    // Multiplication by z brings the subnormal reciprocal error back to
    // unit scale. Check both diagonal entries of A A^-1.
    for r in [inv[1], -inv[2]] {
        let residual = (z * r * sign - Z::ONE).norm();
        assert!(
            residual <= 16. * f64::EPSILON,
            "z={z:e} residual={residual:e}"
        );
    }
}

fn check_kernel(kernel: &str, refactor: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let entries = FINITE.into_iter().map(|(z, _)| z).chain([
        Z::ZERO,
        Z::new(f64::INFINITY, 1.),
        Z::new(1., f64::NEG_INFINITY),
        Z::new(f64::NAN, 1.),
        Z::new(1., f64::NAN),
    ]);
    let input: Vec<_> = entries.flat_map(plane).collect();
    let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), 2, 2);
    let (finite, failed) = status.split_at(FINITE.len());
    if refactor {
        assert_eq!(finite, [1; FINITE.len()]); // valid masks
        assert_eq!(failed, [0; 5]);
    } else {
        assert_eq!(finite, [0; FINITE.len()]);
        assert_eq!(failed, [1, -1, -1, -1, -1]);
    }
    let decode = |&[re, im]: &[f64; 2]| Z::new(re, im);
    let inv: Vec<_> = inv.as_chunks::<2>().0.iter().map(decode).collect();
    let pf: Vec<_> = pf.as_chunks::<2>().0.iter().map(decode).collect();
    assert!(pf[FINITE.len()].norm() <= 2. * f64::from_bits(1));
    assert!(pf[FINITE.len() + 1..].iter().all(|p| !p.is_finite()));
    for q in 0..FINITE.len() {
        check_plane(q, pf[q], &inv[4 * q..4 * q + 4], refactor);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn batched_complex_pivot_survives_cancellation() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let eps = f64::EPSILON;
    let entries = [Z::new(eps, 0.), Z::new(eps, eps / 2.)];
    let input: Vec<_> = entries
        .into_iter()
        .flat_map(mvmc_gpu::testkit::cancelling_plane)
        .collect();
    let (inv, pf, status) = rebuild(&mut engine, "pfinv_c64", Z::as_f64_lanes(&input), 4, 2);
    assert_eq!(status, [0, 0]);
    let inv = crate::complex_pairs(&inv).unwrap();
    let pf = crate::complex_pairs(&pf).unwrap();
    for (q, z) in entries.into_iter().enumerate() {
        // Pf = -z. Scale the inverse cofactor by z to check it at unit
        // scale, allowing eight roundings for the division and products.
        assert!((pf[q] + z).norm() <= 8. * eps * z.norm());
        assert!((inv[16 * q + 4] * z - 4.).norm() <= 8. * eps * 4.);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn batched_extreme_2x2_pivots() {
    check_kernel("pfinv_c64", false);
}

#[test]
#[ignore = "requires CUDA"]
fn sampling_refactor_extreme_2x2_pivots() {
    check_kernel("refactor_small", true);
}

#[test]
#[ignore = "requires CUDA to check the subnormal Smith denominator"]
fn subnormal_complex_reciprocals_straddle_the_overflow_boundary() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // Re(1/z) = 2^1024 / (1 + (y/x)^2). At y/x = 2^-27 this rounds
    // to infinity. Increasing y by one subnormal quantum gives MAX.
    // At y/x = 2^-26 it gives the next value below MAX, although
    // y * (y/x) = 2^-1076 rounds to zero in an unscaled division.
    let x = f64::MIN_POSITIVE / 4.;
    let edge = x * 2_f64.powi(-27);
    for rotate in [false, true] {
        let pivot = |y: f64| if rotate { Z::new(-y, x) } else { Z::new(x, y) };
        let entries = [2. * edge, edge.next_up(), edge, 0.].map(pivot);
        let input: Vec<_> = entries.into_iter().flat_map(plane).collect();
        for (kernel, ok, bad, sign) in [("refactor_small", 1, 0, -1.), ("pfinv_c64", 0, -1, 1.)] {
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), 2, 2);
            assert_eq!(status, [ok, ok, bad, bad], "{kernel} rotate={rotate}");
            let inv = crate::complex_pairs(&inv).unwrap();
            let pf = crate::complex_pairs(&pf).unwrap();
            for (q, z) in entries.into_iter().enumerate() {
                assert!((pf[q] - z).norm() <= f64::from_bits(1), "{kernel} q={q}");
                if q < 2 {
                    for reciprocal in [inv[4 * q + 1], -inv[4 * q + 2]] {
                        // Multiplication by z tests both signed components at unit scale.
                        let residual = (z * reciprocal * sign - Z::ONE).norm();
                        assert!(residual <= 8. * f64::EPSILON, "{kernel} q={q} {residual:e}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA for both sweeps of the complex tridiagonal solve"]
fn subnormal_pivot_handles_imaginary_and_mixed_numerators() {
    // The upper tridiagonal z,p,1 has Pf=z, B10=1/z and B30=p/z.
    // Reversing it moves 1/z to B32. The last two grids straddle the
    // rounding threshold derived in docs/NUMERICAL_COMPARISONS.md (#1458).
    let x = f64::MIN_POSITIVE / 4.;
    let z = Z::new(x, (x * 2_f64.powi(-27)).next_up());
    let d = 2_f64.powi(-29);
    let edge = f64::from_bits(0x3cdf_ffff_dfe0_0040);
    let w = Z::new(
        f64::from_bits(0x000d_1425_b80e_b980),
        f64::from_bits(0x0000_0f9b_ef77_2450),
    );
    let a = f64::from_bits(0x400a_284b_701d_7300);
    let b = f64::from_bits(0x3f8f_37de_ee48_4854);
    let cases = [
        (z, Z::ONE, true),
        (z, Z::I, true),
        (z, -Z::I, true),
        (z, Z::new(1., -d), true),
        (z, Z::new(d, 1.), true),
        (z, Z::new(1., d), false),
        (z, Z::new(-d, 1.), false),
        (z, Z::new(1., edge.next_down()), true),
        (z, Z::new(1., edge), false),
        (w, Z::new(a, b), true),
        (w, Z::new(a, b.next_up()), false),
    ];
    check_tridiagonal_quotients(4, &cases, 1.);
}

#[test]
#[ignore = "requires CUDA"]
fn normal_pivot_keeps_the_last_finite_amplified_quotient() {
    // For x=2^e and p=2^(e+1024), Re(p/(x+iy))/2^1024 is
    // 1/(1+(y/x)^2). At y/x=2^-27 it is just above 1-2^-54,
    // the overflow threshold. One step up in y puts it below.
    let mut cases = Vec::new();
    for e in [-1022, -1021, -996, -512, -2] {
        let x = 2_f64.powi(e);
        let p = Z::from(2_f64.powi(e + 1024));
        let mid = x * 2_f64.powi(-27);
        for phase in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            for y in [mid.next_down(), mid, mid.next_up(), mid.next_up().next_up()] {
                cases.push((Z::new(x, y) * phase, p, y > mid));
            }
        }
    }
    // B30 = (p*t)/(w*t) = p/w. For a binary scale t, either
    // rounding 1/w first or overflowing p*t/w can give a wrong status.
    for shift in [-8, -2, -1, 0, 1, 4] {
        let scale = 2_f64.powi(shift);
        let valid: Vec<_> = cases
            .iter()
            .copied()
            .filter(|&(_, p, _)| (p * scale).is_finite())
            .collect();
        for n in [4, 64] {
            check_tridiagonal_quotients(n, &valid, scale);
        }
    }
    // An axial unit is insufficient to expose rounding on the
    // opposite side. Here p/w is exactly 2^1024 in its real part,
    // and its immediate predecessor is finite.
    let x = f64::MIN_POSITIVE;
    let w = Z::new(x, x / 4.);
    let p = Z::new(17. / 4. - 2_f64.powi(-28), 2_f64.powi(-26));
    for n in [4, 64] {
        check_tridiagonal_quotients(
            n,
            &[(w, p, false), (w, Z::new(p.re.next_down(), p.im), true)],
            1.,
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn three_normal_edges_can_reach_the_overflow_boundary() {
    // All lanes lie strictly between 2^-511 and 2^511 in magnitude.
    // Looking only at p/w misses the extra amplification from 1/t.
    let x = 2_f64.powi(-340);
    let mid = x * 2_f64.powi(-27);
    let q = Z::from(2_f64.powi(684));
    let p = Z::new(17. / 4. - 2_f64.powi(-28), 2_f64.powi(-26)) * 2_f64.powi(682);
    let w = Z::new(x, x / 4.);
    for n in [4, 64] {
        check_tridiagonal_quotients(
            n,
            &[
                (Z::new(x, mid), q, false),
                (Z::new(x, mid.next_up()), q, true),
                (w, p, false),
                (w, Z::new(p.re.next_down(), p.im), true),
            ],
            2_f64.powi(-384),
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn unit_pivot_retries_a_product_with_an_overflowing_real_term() {
    // Pf = 1, B50 = z^2. At z = 2^512 (1+i/4), the first
    // multiplication overflows but both final components fit. At
    // twice the imaginary part Im(B50) reaches 2^1024 exactly.
    let h = 2_f64.powi(512);
    let z = Z::new(h, h / 4.);
    let b = Z::new(1.875 * H, H);
    // Re(p*q)/2^1024 = 1 - 2^-54 ± 2^-600. Only the
    // sign of the very small product distinguishes the two sides.
    let d = 2_f64.powi(-27);
    let y = h * 2_f64.powi(-300);
    let p = Z::new(h * (1. + d), y);
    let q = Z::new(h * (1. - d), y);
    // Dividing by 2^18 after multiplying two numbers on the scale
    // of 2^520 gives a real part -2^(1040-18)*eps^2 = -2^918.
    let a = 2_f64.powi(520);
    let rows = [
        (z, z, 1., Some(b)),
        (-Z::I * z, -Z::I * z, 1., Some(-b)),
        (Z::new(h, h / 2.), Z::new(h, h / 2.), 1., None),
        (p, q, 1., Some(Z::new(f64::MAX, 2_f64.powi(725)))),
        (p, q.conj(), 1., None),
        (
            Z::new(a, a * (1. + f64::EPSILON)),
            -Z::new(a, a * (1. - f64::EPSILON)),
            2_f64.powi(18),
            Some(Z::new(-2_f64.powi(918), -H)),
        ),
    ];
    let mut input = Vec::new();
    for (p, q, t, _) in rows {
        let mut plane = [Z::ZERO; 36];
        for (i, v) in [Z::ONE, p, Z::ONE, q, Z::from(t)].into_iter().enumerate() {
            plane[i + (i + 1) * 6] = v;
            plane[i + 1 + i * 6] = -v;
        }
        input.extend(plane);
    }
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for kernel in ["pfinv_c64", "pfinv_reference_c64"] {
        let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), 6, 2);
        let (planes, tail) = crate::complex_pairs(&inv).unwrap().as_chunks::<36>();
        assert!(tail.is_empty());
        let pf = crate::complex_pairs(&pf).unwrap();
        assert_eq!(
            (planes.len(), pf.len(), status.len()),
            (rows.len(), rows.len(), rows.len())
        );
        for (i, (_, _, t, expected)) in rows.into_iter().enumerate() {
            assert!((pf[i] - t).norm() <= 4. * f64::EPSILON * t);
            let plane = &planes[i];
            let Some(expected) = expected else {
                assert_eq!(status[i], -1, "{kernel} plane {i}");
                assert!(plane.iter().all(|&v| v == Z::ZERO));
                continue;
            };
            assert_eq!(status[i], 0, "{kernel} plane {i}");
            for got in [plane[5], -plane[30]] {
                for (v, w) in [(got.re, expected.re), (got.im, expected.im)] {
                    assert!(
                        (v - w).abs() <= 8. * f64::EPSILON * w.abs(),
                        "{kernel} {i} {got:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn paired_panel_preserves_the_smaller_product_component() {
    // The opposite order, an imaginary power-of-two pivot and a
    // connected unit tail test the panel path. With t = 4i,
    // B50 = pq/t = -2^1023 + i*2^918, even though the two products
    // that determine its imaginary part round to the same value.
    let h = 2_f64.powi(512);
    let p = Z::new(h, h * (1. + f64::EPSILON));
    let q = -Z::new(h, h * (1. - f64::EPSILON));
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [64, 128] {
        let mut a = vec![Z::ZERO; n * n];
        let edges = [Z::I * 4., q, Z::ONE, p, Z::ONE];
        for i in 0..n - 1 {
            let edge = edges.get(i).copied().unwrap_or(Z::ONE);
            a[i + (i + 1) * n] = edge;
            a[i + 1 + i * n] = -edge;
        }
        for kernel in ["pfinv_c64", "pfinv_reference_c64"] {
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&a), n, 2);
            assert_eq!(status, [0], "{kernel} n={n}");
            assert!(
                (crate::complex_pairs(&pf).unwrap()[0] - 4. * Z::I).norm() <= 32. * f64::EPSILON
            );
            let inv = crate::complex_pairs(&inv).unwrap();
            for got in [inv[5], -inv[5 * n]] {
                assert!(
                    (got.re / H + 1.).abs() <= 8. * f64::EPSILON,
                    "{kernel} n={n} {got:?}"
                );
                assert!(
                    (got.im / 2_f64.powi(918) - 1.).abs() <= 8. * f64::EPSILON,
                    "{kernel} n={n} {got:?}"
                );
            }
        }
    }
}

fn check_tridiagonal_quotients(n: usize, cases: &[(Z, Z, bool)], scale: f64) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for reverse in [false, true] {
        let mut input = vec![Z::ZERO; n * n * cases.len()];
        for (plane, (pivot, p, _)) in input.chunks_exact_mut(n * n).zip(cases.iter().copied()) {
            let mut edges = [pivot, p * scale, Z::from(scale)];
            if reverse {
                edges.reverse();
            }
            for (i, v) in edges.into_iter().enumerate() {
                plane[i + (i + 1) * n] = v;
                plane[i + 1 + i * n] = -v;
            }
            // Extra unit pairs preserve the leading inverse block.
            for i in 3..n - 1 {
                plane[i + (i + 1) * n] = Z::ONE;
                plane[i + 1 + i * n] = -Z::ONE;
            }
        }
        for (kernel, ok, bad, sign) in [
            ("pfinv_c64", 0, -1, 1.),
            ("pfinv_reference_c64", 0, -1, 1.),
            ("refactor_small", 1, 0, -1.),
        ] {
            if kernel == "refactor_small" && n != 4 {
                continue;
            }
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), n, 2);
            let inv = crate::complex_pairs(&inv).unwrap();
            let pf = crate::complex_pairs(&pf).unwrap();
            let expected: Vec<_> = cases
                .iter()
                .map(|&(_, _, finite)| if finite { ok } else { bad })
                .collect();
            assert_eq!(
                status, expected,
                "{kernel} n={n} scale={scale} reverse={reverse}"
            );
            for (q, (pivot, p, finite)) in cases.iter().copied().enumerate() {
                assert!(
                    (pf[q] - pivot * scale).norm() <= f64::from_bits(1),
                    "{kernel} q={q}"
                );
                let v = &inv[q * n * n..(q + 1) * n * n];
                if !finite {
                    if kernel != "refactor_small" {
                        assert!(v.iter().all(|z| *z == Z::ZERO));
                    }
                    continue;
                }
                let j = if reverse { 2 + 2 * n } else { 0 };
                // The relative scale covers a quotient and the product back.
                for (r, target) in [
                    (v[j + 1], Z::ONE),
                    (-v[j + n], Z::ONE),
                    (v[3], p),
                    (-v[3 * n], p),
                ] {
                    let residual = (pivot * r * sign - target).norm();
                    assert!(
                        residual <= 8. * f64::EPSILON * target.norm(),
                        "{kernel} q={q} n={n} scale={scale} reverse={reverse} residual={residual:e}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn finite_4x4_quotient_with_overflowing_smith_numerator() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let a = Z::new(1.5 * H, 1.5 * H);
    for (b, q) in [
        (Z::new(1.5 * H, 0.75 * H), Z::new(1.2, 0.4)),
        (Z::new(0.75 * H, 1.5 * H), Z::new(1.2, -0.4)),
    ] {
        // The scores tie at infinity. The first pivot b gives Pf = b and
        // A^-1[1,3] = a/b. The Smith denominator is finite (1.875 H)
        // but the real numerator overflows (2.25 H) in both branches.
        let mut input = [Z::ZERO; 16];
        for (r, c, value) in [(0, 1, b), (0, 2, a), (2, 3, Z::ONE)] {
            input[r + 4 * c] = value;
            input[c + 4 * r] = -value;
        }
        for (kernel, valid, sign) in [("refactor_small", 1, -1.), ("pfinv_c64", 0, 1.)] {
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), 4, 2);
            assert_eq!(status, [valid], "{kernel} pf={pf:?}");
            let p = Z::new(pf[0], pf[1]);
            assert!(
                ((p - b) / H).norm() <= 8. * f64::EPSILON,
                "{kernel} pf={pf:?}"
            );
            let i = 2 * (1 + 4 * 3);
            let actual = Z::new(inv[i], inv[i + 1]) * sign;
            assert!(
                (actual - q).norm() <= 16. * f64::EPSILON,
                "{kernel} {actual:?}"
            );
            assert!(((b / H) * actual - a / H).norm() <= 32. * f64::EPSILON);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn pivot_overflow_preserves_first_izamax_tie_across_warps() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let n = 64;
    let mut input = vec![Z::ZERO; 4 * n * n];
    let mut planes = input.chunks_exact_mut(n * n);
    let normal = planes.next().unwrap();
    normal[23] = Z::new(3., 4.);
    normal[34] = Z::new(7., 0.);
    let extreme = planes.next().unwrap();
    extreme[27] = Z::new(H, H);
    extreme[32] = Z::new(H, -1.5 * H);
    let invalid = planes.next().unwrap();
    invalid[13] = Z::new(H, H);
    invalid[42] = Z::new(1., f64::INFINITY);
    let (_, _, status) = rebuild(&mut engine, "pivot_probe", Z::as_f64_lanes(&input), n, 2);
    assert_eq!(status, [23, 27, -2, -1]);
}

// Identity configuration so the occupied skew planes match the input exactly.
pub(super) fn prepare<T: TestScalar>(
    engine: &mut CudaEngine,
    walkers: usize,
    n: usize,
    planes: &[T],
    weights: &[T],
) -> ResidentInterval {
    let g = IntervalGeometry {
        walkers,
        n,
        ne: n / 2,
        nsite: n / 2,
        nqp: weights.len(),
        ngutz: 0,
        nproj: 0,
    };
    assert_eq!(planes.len(), n * n * g.nqp);
    let host = IntervalHost {
        ele: &(0..walkers * n)
            .map(|i| (i % g.ne) as i32)
            .collect::<Vec<_>>(),
        inv: &[],
        pf: &[],
        slater: T::as_f64_lanes(planes),
        weights: T::as_f64_lanes(weights),
        gutz: &vec![-1; g.nsite],
        jast: &vec![-1; g.nsite * g.nsite],
        params: &[],
    };
    let sampler = IntervalSampler::prepare_for_rebuild(
        engine,
        g,
        &host,
        0,
        T::COMPLEX,
        false,
        InitialSlater::Host,
    )
    .unwrap();
    ResidentInterval::from_sampler(engine, sampler, 79).unwrap()
}

#[test]
#[ignore = "requires CUDA"]
fn resident_rebuild_extreme_2x2_pivots() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let entries = FINITE.map(|(z, _)| z).into_iter().chain([Z::ZERO]);
    let mut planes: Vec<_> = entries.flat_map(plane).collect();
    let nqp = FINITE.len() + 1;
    let mut weights = vec![Z::ZERO; nqp];
    let resident = prepare(&mut engine, 1, 2, &planes, &weights);
    with_raw_exec(&mut engine, "pfaffian.rebuild.resident_extreme", |exec| {
        let module = crate::load_module(exec, INTERVAL_KERNELS)?;
        let s = &resident.sampler;
        let mut error = [0i32];
        let mut status = vec![0i32; nqp];
        let mut valid = vec![0i32; nqp];
        let mut inv = vec![Z::ZERO; 4 * nqp];
        let mut pf = vec![Z::ZERO; nqp];
        let mut logip = [0.0f64];
        // SAFETY: one walker, nqp complex planes, interleaved FP64 tables.
        unsafe {
            exec.upload(exec.ptr(&s.rebuild)?, &[1i32])?;
        }
        // Select the two equal-component pivots in turn. Their logs are
        // finite even when the unscaled absolute value overflows.
        for (selected, scale) in [(1, 1.0f64), (4, 1.5)] {
            weights.fill(Z::ZERO);
            weights[selected] = Z::ONE;
            unsafe {
                exec.upload(exec.ptr(&s.weights)?, &weights)?;
            }
            let before = raw_exec_counters();
            resident.enqueue_rebuild(exec, &module)?;
            assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
            unsafe {
                exec.download(&mut error, exec.ptr(&resident.error)?)?;
                exec.download(&mut status, exec.ptr(&s.pfinv_st)?)?;
                exec.download(&mut valid, exec.ptr(&resident.valid)?)?;
                exec.download(&mut inv, exec.ptr(&s.inv)?)?;
                exec.download(&mut pf, exec.ptr(&s.pf)?)?;
                exec.download(&mut logip, exec.ptr(&s.logip)?)?;
            }
            assert_eq!(ResidentFailure::from_status(error[0]), None);
            assert_eq!(status, [0, 0, 0, 0, 0, 0, 1]);
            assert_eq!(valid, [1, 1, 1, 1, 1, 1, 0]);
            for q in 0..FINITE.len() {
                check_plane(q, pf[q], &inv[4 * q..4 * q + 4], true);
            }
            let expected = 1023.5 * std::f64::consts::LN_2 + scale.ln();
            assert!(
                (logip[0] - expected).abs() <= 4. * f64::EPSILON * expected,
                "selected={selected} logip={logip:?}, expected={expected}"
            );
        }
        // A genuinely nonfinite selected plane must fail the whole commit.
        planes[16..20].copy_from_slice(&plane(Z::new(f64::INFINITY, 1.)));
        unsafe {
            exec.upload(exec.ptr(&s.slater)?, &planes)?;
        }
        resident.enqueue_rebuild(exec, &module)?;
        unsafe {
            exec.download(&mut error, exec.ptr(&resident.error)?)?;
            exec.download(&mut status, exec.ptr(&s.pfinv_st)?)?;
            exec.download(&mut inv, exec.ptr(&s.inv)?)?;
            exec.download(&mut pf, exec.ptr(&s.pf)?)?;
            exec.download(&mut logip, exec.ptr(&s.logip)?)?;
        }
        assert_eq!(
            ResidentFailure::from_status(error[0]),
            Some(ResidentFailure::Rebuild)
        );
        assert_eq!(status[4], -1);
        check_plane(4, pf[4], &inv[16..20], true);
        let expected = 1023.5 * std::f64::consts::LN_2 + 1.5f64.ln();
        assert!((logip[0] - expected).abs() <= 4. * f64::EPSILON * expected);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for ordinary complex rebuild measurements"]
fn ordinary_complex_rebuild_traffic_and_latency() {
    measure_rebuild::<Z>("complex");
}

#[test]
#[ignore = "requires CUDA for ordinary real rebuild measurements"]
fn ordinary_real_rebuild_traffic_and_latency() {
    measure_rebuild::<f64>("real");
}

fn measure_rebuild<T: TestScalar>(kind: &str) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (n, iterations) in [(16, 100), (64, 40), (128, 12)] {
        let planes = super::random_planes::<T>(n, 2, 771 + n as u64);
        let resident = prepare(&mut engine, 64, n, &planes, &[T::one(), T::zero()]);
        with_raw_exec(&mut engine, "pfaffian.rebuild.measure", |exec| {
            let module = crate::load_module(exec, INTERVAL_KERNELS)?;
            // SAFETY: request all 64 walkers, then read the single sticky status.
            unsafe {
                exec.upload(exec.ptr(&resident.sampler.rebuild)?, &[1i32; 64])?;
            }
            let mut measurements = Vec::new();
            for round in 0..10 {
                exec.synchronize()?;
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                for _ in 0..iterations {
                    resident.enqueue_rebuild(exec, &module)?;
                }
                assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
                exec.synchronize()?;
                let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iterations);
                let mut error = [0i32];
                unsafe {
                    exec.download(&mut error, exec.ptr(&resident.error)?)?;
                }
                assert_eq!(error, [0]);
                if round > 0 {
                    measurements.push(us);
                }
            }
            measurements.sort_by(f64::total_cmp);
            eprintln!("{kind} rebuild n={n} median_us={:.2}", measurements[4]);
            Ok(())
        })
        .unwrap();
    }
}
