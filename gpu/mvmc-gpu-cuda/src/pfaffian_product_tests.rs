//! Range loss in a partial product and in a panel multiplier are separate
//! failures (#1464). Check Pf(A) and A A^-1 independently on the same planes.

use super::{cuda_devices, rebuild, CudaEngine, TestScalar};
use num_complex::Complex64 as C;

#[derive(Clone, Copy, Debug)]
enum Expected {
    Value(C),
    Singular(i32),
    Overflow,
    Invalid,
}

type Case = ([C; 5], Expected);

fn cases<T: TestScalar>() -> Vec<Case> {
    use Expected::*;
    let p = |e| C::from(2_f64.powi(e));
    let phases = [C::ONE, -C::ONE, C::I];
    let count = if T::COMPLEX { 3 } else { 2 };
    let mut result = Vec::new();
    let mut both = |mut edges: [C; 5], pf| {
        result.push((edges, pf));
        edges.reverse();
        result.push((edges, pf));
    };

    // Expansion along the first row forces the product of edges 0,2,4.
    // Reversing the five edges changes only the order of its factors.
    for &phase in &phases[..count] {
        for s in [-1, 1] {
            let a = phase * p(800 * s);
            let h = p(400 * s);
            for edge in [h, C::ZERO] {
                both([a, edge, h, edge, p(-400 * s)], Value(a));
            }
        }

        // At shift 274 the multiplier is exact. At 275, 3 * 2^-1075
        // rounds to two quanta. At 400, 2^-1200 rounds to zero.
        let a = phase * p(800);
        for (shift, factor) in [(274, 3.), (275, 3.), (400, 1.)] {
            let h = p(-shift);
            both([a, factor * h, h, h, p(shift)], Value(a));
        }
    }

    let phase = if T::COMPLEX { C::I } else { -C::ONE };
    for (a, h, last, expected) in [
        // Rounding a subnormal partial product also changes the final Pf.
        (3. * p(-800), -275, 275, Value(phase * 3. * p(-800))),
        (p(-800), -400, 126, Value(phase * f64::from_bits(1))),
        (p(-800), -400, 125, Value(C::ZERO)), // tie rounds to zero
        (p(800), 400, -176, Overflow),        // final magnitude 2^1024
        (C::from(f64::NAN), 0, 0, Invalid),
        (C::from(f64::INFINITY), 0, 0, Invalid),
    ] {
        let first = if a.is_finite() { phase * a } else { a };
        both([first, p(h), p(h), p(h), p(last)], expected);
    }
    for row in [1, 5] {
        let mut edges = [C::ONE; 5];
        edges[row - 1] = C::ZERO;
        result.push((edges, Singular(row as i32)));
    }
    if T::COMPLEX {
        // Multiplication by i rotates two components 1600 exponents apart.
        // At s=-1 the panel ratio h/z rounds to zero, but the exact inverse
        // still has a representable (0,3) entry needed for (A A^-1)[1,3].
        let z = C::new(2_f64.powi(800), 2_f64.powi(-800));
        for v in [z, C::I * z] {
            for s in [-1, 1] {
                let h = p(400 * s);
                result.push(([v, h, C::I * h, h, p(-400 * s)], Value(C::I * v)));
            }
        }
    }
    result
}

fn matrices<T: TestScalar>(n: usize, cases: &[Case]) -> Vec<T> {
    let mut input = vec![T::zero(); n * n * cases.len()];
    for (a, (edges, _)) in input.chunks_exact_mut(n * n).zip(cases) {
        for i in 0..n - 1 {
            let z = edges.get(i).copied().unwrap_or(C::ONE);
            let x = T::from_pair(z.re, z.im);
            a[i + (i + 1) * n] = x;
            a[i + 1 + i * n] = -x;
        }
    }
    input
}

// Each dot product has at most two nonzero terms. Scale it locally
// by those terms and one unit of I. A global condition bound would
// conceal the lost multiplier. Check AB and BA separately because
// the two triangular halves can come from different recurrences.
fn residuals<T: TestScalar>(a: &[T], b: &[f64], n: usize) -> [f64; 2] {
    let read = |i: usize, j: usize| {
        let v = &b[(i + n * j) * T::lanes()..];
        T::from_pair(v[0], if T::COMPLEX { v[1] } else { 0. })
    };
    let mut worst = [0_f64; 2];
    for j in 0..n {
        for i in 0..n {
            let mut r = [if i == j { -T::one() } else { T::zero() }; 2];
            let mut scale = [1.; 2];
            for k in [i.wrapping_sub(1), i + 1] {
                if k < n {
                    let terms = [a[i + k * n] * read(k, j), read(j, k) * a[k + i * n]];
                    for t in 0..2 {
                        r[t] = r[t] + terms[t];
                        scale[t] += terms[t].modulus();
                    }
                }
            }
            for t in 0..2 {
                assert!(
                    scale[t].is_finite() && r[t].modulus().is_finite(),
                    "({i},{j})"
                );
                worst[t] = worst[t].max(r[t].modulus() / scale[t]);
            }
        }
    }
    worst
}

fn check<T: TestScalar>(
    provider: &str,
    n: usize,
    cases: &[Case],
    input: &[T],
    inv: &[f64],
    pf: &[f64],
    status: &[i32],
) {
    let lanes = T::lanes();
    let plane = lanes * n * n;
    assert_eq!(status.len(), cases.len());
    assert_eq!(pf.len(), cases.len() * lanes);
    assert_eq!(inv.len(), cases.len() * plane);
    // Three non-unit factors and at most two nonzero terms per dot
    // product. Allow rounding of the complex products and divisions.
    let tol = 16. * f64::EPSILON;
    for (q, &(edges, expected)) in cases.iter().enumerate() {
        let tag = (provider, n, q, edges);
        let b = &inv[q * plane..][..plane];
        let code = status[q];
        match expected {
            Expected::Value(_) => assert_eq!(code, 0, "{tag:?}"),
            Expected::Singular(row) => assert_eq!(code, row, "{tag:?}"),
            Expected::Overflow => assert_eq!(code, -1, "{tag:?}"),
            Expected::Invalid => assert_ne!(code, 0, "{tag:?}"),
        }
        let Expected::Value(value) = expected else {
            assert!(b.iter().all(|&v| v == 0.), "{tag:?}");
            if code > 0 {
                assert!(pf[q * lanes..][..lanes].iter().all(|&v| v == 0.), "{tag:?}");
            }
            continue;
        };
        // A norm-wise comparison would accept the loss of the smaller
        // component. At the minimum subnormal this bound rounds to zero.
        for (&x, y) in pf[q * lanes..][..lanes].iter().zip([value.re, value.im]) {
            assert!((x - y).abs() <= tol * y.abs(), "{tag:?}: Pf {x:e} vs {y:e}");
        }
        assert!(b.iter().all(|x| x.is_finite()), "{tag:?}");
        let a = &input[q * n * n..][..n * n];
        let [ab, ba] = residuals(a, b, n);
        assert!(ab <= tol && ba <= tol, "{tag:?}: AB={ab:e} BA={ba:e}");
    }
}

#[test]
fn a_rounded_panel_ratio_can_spoil_just_one_inverse_triangle() {
    // Closed-form B03 = -A12 / (A01 A23). The two orientations
    // of the bad recurrence can corrupt either B03 or B30 alone.
    let a = 2_f64.powi(800);
    for (shift, factor, rounded, error) in [(275, 3., 4., 0.125), (400, 1., 0., 0.5)] {
        let h = 2_f64.powi(-shift);
        let mut matrix = [0.; 16];
        let mut inverse = [0.; 16];
        for (i, x) in [a, factor * h, h].into_iter().enumerate() {
            matrix[i + 4 * (i + 1)] = x;
            matrix[i + 1 + 4 * i] = -x;
        }
        for (i, j, x) in [(0, 1, -1. / a), (0, 3, -factor / a), (2, 3, -1. / h)] {
            inverse[i + 4 * j] = x;
            inverse[j + 4 * i] = -x;
        }
        let tol = 8. * f64::EPSILON;
        assert!(residuals(&matrix, &inverse, 4)
            .into_iter()
            .all(|v| v <= tol));
        inverse[3] = rounded / a;
        let [ab, ba] = residuals(&matrix, &inverse, 4);
        assert!(ab <= tol && (ba - error).abs() <= tol);
        inverse[12] = -rounded / a;
        let [ab, ba] = residuals(&matrix, &inverse, 4);
        assert!((ab - error).abs() <= tol && (ba - error).abs() <= tol);
    }
}

#[test]
#[ignore = "requires CUDA; direct, panel, wide and reference rebuild products"]
fn batched_products_and_panel_inverse_residuals() {
    fn run<T: TestScalar>(engine: &mut CudaEngine, n: usize, kernel: &str) {
        let cases = cases::<T>();
        let input = matrices::<T>(n, &cases);
        let (inv, pf, status) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, T::lanes());
        check(kernel, n, &cases, &input, &inv, &pf, &status);
    }
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128] {
        run::<f64>(&mut engine, n, "pfinv_f64");
        run::<C>(&mut engine, n, "pfinv_c64");
        if n >= 64 {
            run::<f64>(&mut engine, n, "pfinv_reference_f64");
            run::<C>(&mut engine, n, "pfinv_reference_c64");
        }
    }
    run::<f64>(&mut engine, 128, "pfinv_f64_wide");
}
