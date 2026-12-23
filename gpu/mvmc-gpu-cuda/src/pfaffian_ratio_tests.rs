//! Cancellation in a complex rank-two update of the standalone #423 solver.
use super::{cuda_devices, rebuild, CudaEngine, PfScalar};
use num_complex::Complex64 as Z;

#[path = "../../../tests/support/binary_pivot.rs"]
pub(super) mod binary_pivot;

pub(super) const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

#[test]
#[ignore = "requires CUDA"]
fn bounded_pivot_divides_the_complex_update_only_once() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for kernel in [
        "pfinv_c64",
        "pfinv_reference_c64",
        "pfinv_c32",
        "refactor_small",
    ] {
        let resident = kernel == "refactor_small";
        let (min, eps, quantum, h) = if kernel == "pfinv_c32" {
            (
                f32::MIN_POSITIVE as f64,
                f32::EPSILON as f64,
                f32::from_bits(1) as f64,
                2f64.powi(-11),
            )
        } else {
            (
                f64::MIN_POSITIVE,
                f64::EPSILON,
                f64::from_bits(1),
                2f64.powi(-24),
            )
        };
        let mut input = Vec::new();
        let mut cases = Vec::new();
        let mut add = |[a, b, c, d, e, f]: [Z; 6], want, info| {
            // -J A J moves the tiny pivot to the opposite end.
            for upper in [[a, b, c, d, e, f], [f, e, c, d, b, a]] {
                let mut matrix = [Z::ZERO; 16];
                for ((i, j), value) in EDGES.into_iter().zip(upper) {
                    matrix[i + 4 * j] = value;
                    matrix[j + 4 * i] = -value;
                }
                input.extend(matrix);
                cases.push((upper, want, info));
            }
        };
        let a = Z::from(2f64.powi(-10));
        // Both signs of the isolated update give Pf = p a d. When 1/p
        // overflows the column has already been divided by p. For d = ±1/2
        // the largest inverse entry is 4/|p|, finite at the larger pivot.
        for (p, overflow) in [(min / 8., true), (2. * min, false)] {
            let p = Z::new(0., p);
            for d in [-0.5, 0., 0.5] {
                let c = a * (1. + d);
                let info = if d == 0. {
                    1
                } else if overflow {
                    -1
                } else {
                    0
                };
                add([c, Z::ZERO, p * 0.5, -2. * a, Z::ZERO, p], p * a * d, info);
                add([c, 2. * a, Z::ZERO, Z::ZERO, p * 0.5, p], p * a * d, info);
            }
        }
        // X/p = 1/b rounds. Only the original X proves the exact zero.
        // At min/256, 1/p overflows and Pf = p d rounds to zero for
        // d = ±eps. At min/2 and min, 1/p is finite and Pf survives
        // as a subnormal. Both cases still have an overflowing inverse.
        for scale in [min / 256., min / 2., min] {
            let x = Z::from(scale);
            for b in [Z::new(5., 19.), Z::new(1., 12.)] {
                let p = b * x;
                for q in [Z::ONE, Z::new(1., 4.)] {
                    for d in [-h, -eps, 0., eps, h] {
                        let info = if d == 0. { 1 } else { -1 };
                        add([d - q, Z::ZERO, x, b * q, Z::ZERO, p], p * d, info);
                        add([d + q, b * q, Z::ZERO, Z::ZERO, x, p], p * d, info);
                    }
                }
            }
        }
        let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), 4, 2);
        let pf = crate::complex_pairs(&pf).unwrap();
        let inv = crate::complex_pairs(&inv).unwrap();
        for (q, ([a, b, c, d, e, f], want, info)) in cases.into_iter().enumerate() {
            let label = format!("{kernel} q={q}");
            let mat = &inv[16 * q..16 * (q + 1)];
            let code = if resident { i32::from(info == 0) } else { info };
            assert_eq!(status[q], code, "{label}");
            // One subnormal step for the restored Pf, plus eight roundings
            // for the solve and multiplication back to cofactor scale.
            let error = (pf[q] - want).norm();
            assert!(
                error <= quantum && (info != 1 || pf[q] == Z::ZERO),
                "{label} Pf={:?}",
                pf[q]
            );
            if info != 0 {
                // The resident solver leaves the previous inverse untouched.
                if !resident {
                    assert!(mat.iter().all(|v| *v == Z::ZERO), "{label}");
                }
                continue;
            }
            let want = if resident { -want } else { want };
            for ((i, j), cofactor) in EDGES.into_iter().zip([-f, e, -d, -c, b, -a]) {
                for v in [mat[i + 4 * j], -mat[j + 4 * i]] {
                    let error = (v * want - cofactor).norm();
                    assert!(
                        error <= 8. * eps * cofactor.norm() + quantum,
                        "{label} {i},{j}"
                    );
                }
            }
        }
    }
}

pub(super) fn ratios() -> Vec<([Z; 6], Z)> {
    let mut cases = Vec::new();
    let h = Z::new(0., 2f64.powi(-56));
    for p in [
        Z::new(5., 19.),
        Z::new(19., 5.),
        Z::new(1., 12.),
        Z::new(1., 15.),
    ] {
        for u in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            for delta in [Z::ZERO, Z::new(2f64.powi(-24), 0.), h, -h, 2. * h, -2. * h] {
                // Pf = (-1 + delta) p + conj(u) (u p) = delta p.
                cases.push((
                    [delta - 1., Z::ZERO, u.conj(), u * p, Z::ZERO, p],
                    delta * p,
                ));
            }
        }
        // In the reversed orientation A02/A23 contributes to the
        // subtraction. One zero factor suffices to isolate either term,
        // even when both entries in the updated column are nonzero.
        for scale in [0.5, 1., 1.5, 2., 3.] {
            for d in [Z::ZERO, h, -h, 2. * h, -2. * h] {
                for y in [Z::ZERO, Z::ONE] {
                    cases.push(([d + scale, p * scale, Z::ZERO, y, Z::ONE, p], d * p));
                    cases.push(([d - scale, Z::ZERO, -Z::I, Z::I * p * scale, y, p], d * p));
                }
            }
        }
        // Xi = Xj, Yi = Yj. Rounding only one term destroys their cancellation.
        cases.push(([Z::ZERO, p, Z::ONE, p, Z::ONE, p], Z::ZERO));
    }
    // Reflect the quartet as -J A J before appending the tail. This
    // preserves its Pfaffian but can move the exact ratio out of A12/p.
    let both =
        |[a, b, c, d, e, f]: [Z; 6], pf: Z| [([a, b, c, d, e, f], pf), ([f, e, c, d, b, a], pf)];
    // Only an isolated term can be replaced. Check both signs
    // of A01 + A03*(A12/p) - A13*(A02/p) with a unit phase on X.
    for (p, q) in [
        (Z::new(5., 19.), Z::new(1., 4.)),
        (Z::new(12., 1.), Z::new(1., 1.)),
    ] {
        let y = p * q;
        let h = Z::from(2f64.powi(-24));
        for x in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            for delta in [Z::ZERO, h, -h] {
                cases.extend(both([delta - x * q, Z::ZERO, x, y, Z::ZERO, p], delta * p));
                cases.extend(both([delta + x * q, y, Z::ZERO, Z::ONE, x, p], delta * p));
            }
        }
        cases.extend(both([Z::ZERO, y, Z::ONE, y, Z::ONE, p], Z::ZERO));
    }
    for p in [Z::new(5., 19.), Z::new(1., 12.)] {
        cases.extend(binary_pivot::cases(p, 320));
        cases.extend(binary_pivot::cases(p, -320));
    }
    for p in [Z::new(5., 19.), Z::new(19., 5.)] {
        for e in [64, -320] {
            cases.extend(binary_pivot::permuted_cases(p, e, false));
        }
    }
    // A neighbouring ratio is not a unit, even one ULP away.
    let p = Z::new(2., 0.);
    for y in [2f64.next_down(), 2f64.next_up()] {
        cases.push(([-Z::ONE, Z::ZERO, Z::ONE, y.into(), Z::ZERO, p], y - p));
        let q = Z::new(1., 2.);
        let z = Z::new(y, 4.);
        cases.extend(both([-q, Z::ZERO, Z::ONE, z, Z::ZERO, p], y - p));
        cases.extend(both([q, z, Z::ZERO, Z::ZERO, Z::ONE, p], p - y));
    }
    cases
}

pub(super) fn planes(n: usize, cases: &[([Z; 6], Z)]) -> Vec<Z> {
    let mut input = vec![Z::ZERO; n * n * cases.len()];
    for (plane, (upper, _)) in input.chunks_exact_mut(n * n).zip(cases) {
        let mut put = |i, j, z: Z| {
            plane[i + n * j] = z;
            plane[j + n * i] = -z;
        };
        for ((i, j), &z) in EDGES.into_iter().zip(upper) {
            put(i, j, z);
        }
        // A unit tridiagonal tail leaves Pf and the leading inverse block unchanged.
        for i in 3..n - 1 {
            put(i, i + 1, Z::ONE);
        }
    }
    input
}

#[test]
#[ignore = "requires CUDA"]
fn batched_complex_distinguishes_exact_unit_ratios_from_tiny_pivots() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let cases = ratios();
    let mut errors = 0;
    for n in [4, 6, 64, 128] {
        let input = planes(n, &cases);
        for kernel in ["pfinv_c64", "pfinv_reference_c64"] {
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), n, 2);
            let get = |a: &[f64], i| Z::new(a[2 * i], a[2 * i + 1]);
            for (q, &([a, b, c, d, e, f], want)) in cases.iter().enumerate() {
                let mat = &inv[2 * q * n * n..2 * (q + 1) * n * n];
                let got = get(&pf, q);
                // The analytic skew cofactors control the sign on both triangles.
                // Allow 16 roundings for the product and complex solve at unit scale.
                let close = |x: Z, y: Z| (x - y).norm() <= 16. * f64::EPSILON * y.norm();
                let ok = if want == Z::ZERO {
                    status[q] == 1 && got == Z::ZERO && mat.iter().all(|&x| x == 0.)
                } else {
                    status[q] == 0
                        && close(got, want)
                        && mat.iter().all(|x| x.is_finite())
                        && (4..n).step_by(2).all(|i| {
                            close(get(mat, i + (i + 1) * n), -Z::ONE)
                                && close(get(mat, i + 1 + i * n), Z::ONE)
                        })
                        && EDGES.into_iter().zip([-f, e, -d, -c, b, -a]).all(
                            |((i, j), cofactor)| {
                                close(get(mat, i + j * n) * want, cofactor)
                                    && close(get(mat, j + i * n) * want, -cofactor)
                            },
                        )
                };
                if !ok {
                    eprintln!(
                        "{kernel} n={n} q={q} status={} Pf={got:e}, want={want:e}, B01={:e}",
                        status[q],
                        get(mat, n)
                    );
                    errors += 1;
                }
            }
        }
    }
    assert_eq!(errors, 0);
}
