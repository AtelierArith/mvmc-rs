//! Cancellation in a complex rank-two update of the standalone #423 solver.
use super::{cuda_devices, rebuild, CudaEngine, PfScalar};
use num_complex::Complex64 as Z;

const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

fn ratios() -> Vec<([Z; 6], Z)> {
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
    // A neighbouring ratio is not a unit, even one ULP away.
    let p = Z::new(2., 0.);
    for y in [2f64.next_down(), 2f64.next_up()] {
        cases.push(([-Z::ONE, Z::ZERO, Z::ONE, y.into(), Z::ZERO, p], y - p));
    }
    cases
}

#[test]
#[ignore = "requires CUDA"]
fn batched_complex_distinguishes_exact_unit_ratios_from_tiny_pivots() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let cases = ratios();
    let mut errors = 0;
    for n in [4, 6, 64, 128] {
        let mut input = vec![Z::ZERO; n * n * cases.len()];
        for (plane, (upper, _)) in input.chunks_exact_mut(n * n).zip(&cases) {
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
