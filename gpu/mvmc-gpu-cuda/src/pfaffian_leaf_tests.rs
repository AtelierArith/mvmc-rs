//! A cancelling four-cycle with or without a forced pair (#1444, #1521).
use super::super::rebuild;
use super::{cuda_devices, probe, sentinel, Complex64, CudaEngine, Mode, TestScalar};

struct Case<T, const SIZE: usize> {
    a: [T; SIZE],
    inverse: [T; SIZE],
    pf: T,
    info: i32,
    retained: Option<T>,
}

fn planes<T: TestScalar, const SIZE: usize>(
    order: &[usize],
    phase: T,
    den: f64,
    entries: &[(usize, usize, f64, f64)],
) -> ([T; SIZE], [T; SIZE]) {
    let n = order.len();
    assert_eq!(n * n, SIZE);
    let mut input = [T::zero(); SIZE];
    let mut inverse = input;
    for &(i, j, edge, cofactor) in entries {
        let u = if i == 0 { phase } else { T::one() };
        let (i, j) = (order[i], order[j]);
        input[i + n * j] = u * T::from_pair(edge, 0.);
        input[j + n * i] = -input[i + n * j];
        if den != 0. {
            inverse[i + n * j] = T::from_pair(cofactor / den, 0.) / u;
            inverse[j + n * i] = -inverse[i + n * j];
        }
    }
    (input, inverse)
}

fn four<T: TestScalar>() -> Vec<Case<T, 16>> {
    let p = 23. / 128.;
    let x = 13. / 128.;
    let y = 23. * 2f64.powi(53);
    let mut cases = Vec::new();
    for e in [0, 23, 1021, 1022, 1023] {
        let big = 2f64.powi(e);
        for d in [0., 16., -16., 32.] {
            let a = -13. * 2f64.powi(53) + d;
            // Pf = a p + x y = p d. The missing A13 leaves the
            // cofactor of A13 equal to big, independent of d.
            let den = p * d;
            for (order, sign) in [
                ([0, 1, 2, 3], 1.),
                ([0, 1, 3, 2], -1.),
                ([3, 1, 2, 0], -1.),
                ([0, 3, 1, 2], 1.),
            ] {
                let ordinary = order == [0, 1, 2, 3];
                let phase = if T::COMPLEX && !ordinary {
                    T::from_pair(0., 1.)
                } else {
                    T::one()
                };
                let (input, inverse) = planes(
                    &order,
                    phase,
                    den,
                    &[
                        (0, 1, a, -p),
                        (0, 2, big, 0.),
                        (0, 3, x, -y),
                        (1, 2, y, -x),
                        (1, 3, 0., big),
                        (2, 3, p, -a),
                    ],
                );
                // The trial pivots on big and rounds to 4, while
                // rebuilding must recover the exact Pf = 23/8.
                let retained = (ordinary && e == 1023 && d == 16.)
                    .then(|| T::from_pair(big * ((a / big) * p + y * (x / big)), 0.));
                cases.push(Case {
                    a: input,
                    inverse,
                    pf: phase * T::from_pair(sign * den, 0.),
                    info: i32::from(d == 0.),
                    retained,
                });
            }
        }
    }
    cases
}

fn six<T: TestScalar>() -> Vec<Case<T, 36>> {
    let p = 23. / 128.;
    let x = 13. / 128.;
    let y = 23. * 2f64.powi(53);
    let r: f64 = x / p;
    let mut cases = Vec::new();
    for (e, f) in [
        (0, 0),
        (23, 0),
        (60, 0), // C v1.5.0 example in Julia-mVMC #160
        (57, 1000),
        (1000, 1000),
        (1019, 1000),
        (1020, 1000),
        (1021, 1000),
        (1022, 1000),
        (1023, 1000),
        (1023, 968),
    ] {
        let big = 2f64.powi(e);
        let pair = 2f64.powi(f);
        // z = x 2^60 - r y exactly for the three stored binary64 values.
        // One step in r changes z by 23. At d = z = 32, B25 vanishes.
        for (r, z) in [(r, 9.), (r.next_down(), 32.), (r.next_up(), -14.)] {
            for d in [0., 16., -16., 32.] {
                let a = -13. * 2f64.powi(53) + d;
                let den = p * d;
                // Row 2 forces (2,3), so Pf = pair * (a p + x y).
                // In ordinary order, |big| < y moves row 1 to column 3,
                // now zero. In the cyclic order the last column is the
                // hub, so a pivot on the leaf leaves column 4 empty.
                for rotate in [false, true] {
                    let order = if rotate {
                        [0, 1, 2, 5, 3, 4]
                    } else {
                        [0, 1, 2, 3, 4, 5]
                    };
                    let phase = if T::COMPLEX && rotate {
                        T::from_pair(0., 1.)
                    } else {
                        T::one()
                    };
                    // The two link cofactors use z, even though neither
                    // link contributes to Pf. Divide the powers first.
                    let ratio = big / pair;
                    let (input, inverse) = planes(
                        &order,
                        phase,
                        den,
                        &[
                            (0, 1, a, -p),
                            (0, 3, -r * big, 0.),
                            (0, 5, x, -y),
                            (1, 4, y, -x),
                            (2, 3, pair, -den / pair),
                            (3, 4, big, 0.),
                            (4, 5, p, -a),
                            (1, 2, 0., -z * 2f64.powi(-60) * ratio),
                            (2, 5, 0., (z - d) * ratio),
                        ],
                    );
                    let info = if d != 0. {
                        0
                    } else if rotate {
                        if pair >= big {
                            4
                        } else {
                            2
                        }
                    } else if big < y {
                        3
                    } else {
                        1
                    };
                    // At unit scale, the ordinary upper trial rounds
                    // p + y*(x/a) before multiplying back by a.
                    let retained = (!rotate && e == 0 && d == 16.)
                        .then(|| T::from_pair(a * (p + y * (x / a)), 0.));
                    cases.push(Case {
                        a: input,
                        inverse,
                        pf: phase * T::from_pair(pair * den, 0.),
                        info,
                        retained,
                    });
                }
            }
        }
    }
    cases
}

fn check<T: TestScalar, const SIZE: usize>(
    engine: &mut CudaEngine,
    view: fn(&[f64]) -> &[T],
    cases: &[Case<T, SIZE>],
) {
    let n = SIZE.isqrt();
    assert_eq!(n * n, SIZE);
    let input = cases.iter().flat_map(|c| c.a).collect::<Vec<_>>();
    // Same bound as check_rank_two_overflow, now including the link
    // cofactors. Structural zeros have no absolute allowance.
    let close = |x: T, y: T| (x - y).modulus() <= 8. * f64::EPSILON * y.modulus();
    let kernel = if T::COMPLEX { "pfinv_c64" } else { "pfinv_f64" };
    let (inv, pf, info) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, T::lanes());
    let out = probe(engine, n, &input, Mode::Refactor, false);
    let trial = probe(engine, n, &input, Mode::Pfaffian, false);
    assert_eq!(out.all, 0);
    assert_eq!(trial.all, -7);
    assert!(trial.valid.iter().all(|&v| v == -7));
    assert!(trial.inv.iter().all(|&v| v == sentinel()));
    for (i, c) in cases.iter().enumerate() {
        let label = format!("{kernel} plane {i}");
        assert_eq!(info[i], c.info, "{label}");
        assert_eq!(out.valid[i], i32::from(c.info == 0), "{label}");
        assert!(
            close(view(&pf)[i], c.pf) && close(out.pf[i], c.pf),
            "{label}"
        );
        assert!(trial.pf[i].modulus().is_finite(), "{label}");
        assert_eq!(trial.pf[i] == T::zero(), c.info != 0, "{label}");
        if let Some(expected) = c.retained {
            assert!(close(trial.pf[i], expected), "{label}");
        }
        for (j, &want) in c.inverse.iter().enumerate() {
            let index = i * SIZE + j;
            assert!(close(view(&inv)[index], want), "{label} inverse {j}");
            if c.info != 0 {
                assert_eq!(out.inv[index], sentinel());
            } else {
                assert!(close(out.inv[index], -want), "{label} resident inverse {j}");
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cancelling_cycle_rebuilds_cofactors_without_rounding_the_trial_again() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check::<f64, _>(&mut engine, |v| v, &four());
    check::<Complex64, _>(&mut engine, |v| crate::complex_pairs(v).unwrap(), &four());
}

#[test]
#[ignore = "requires CUDA"]
fn forced_pair_keeps_the_cycle_and_both_link_cofactors() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check::<f64, _>(&mut engine, |v| v, &six());
    check::<Complex64, _>(&mut engine, |v| crate::complex_pairs(v).unwrap(), &six());
}

fn check_links<T: TestScalar>(engine: &mut CudaEngine, q: T, h: T, b: T, p: T, expected: [T; 2]) {
    // Pf = -q(2p-b). Deleting row 0 and either row 4 or 5 gives
    // [B40, B50] = [h, -2h] / (q(2p-b)).
    let mut a = [T::zero(); 36];
    for (i, j, x) in [
        (0, 3, q),
        (1, 4, T::from_pair(2., 0.)),
        (1, 5, T::one()),
        (2, 3, h),
        (2, 4, b),
        (2, 5, p),
    ] {
        a[i + 6 * j] = x;
        a[j + 6 * i] = -x;
    }
    let kernel = if T::COMPLEX { "pfinv_c64" } else { "pfinv_f64" };
    let (inv, _, info) = rebuild(engine, kernel, T::as_f64_lanes(&a), 6, T::lanes());
    let resident = probe(engine, 6, &a, Mode::Refactor, false);
    assert_eq!(info, [0]);
    assert_eq!(resident.all, 1);
    // A normwise tolerance would hide the cancelled imaginary component.
    let resident = T::as_f64_lanes(&resident.inv);
    for (k, &want) in T::as_f64_lanes(&expected).iter().enumerate() {
        let i = 4 + k / T::lanes();
        for (index, sign) in [(i, 1.), (6 * i, -1.)] {
            let at = index * T::lanes() + k % T::lanes();
            for got in [inv[at], -resident[at]] {
                assert!(
                    (got - sign * want).abs() <= 8. * f64::EPSILON * want.abs(),
                    "{kernel} inverse lane {at}={got:e} expected {:e}",
                    sign * want
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn forced_pair_rounds_link_components_after_restoring_the_exponent() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let eps = f64::EPSILON;
    let unit = f64::from_bits(1);
    let q = 2f64.powi(1023);
    // The last two magnitudes, in subnormal units, are (1.5+kε)/(1+ε)
    // with k=1,2. They straddle 1.5 but both round to 1.5 in binary64.
    for (b, h, m, t) in [
        (2., 0.5, 0., -1.),
        (2., 1.5, 2., -3.),
        (2. - eps, 1.5 + eps, 1., -3.),
        (2. - eps, 1.5 + 2. * eps, 2., -3.),
    ] {
        let h = h * 2f64.powi(-51);
        check_links(&mut engine, q, h, b, 1.5, [m * unit, t * unit]);
        let i = Complex64::I;
        check_links(
            &mut engine,
            i * q,
            h.into(),
            b.into(),
            1.5.into(),
            [-i * (m * unit), -i * (t * unit)],
        );
    }
    // d = 3+i. In stored binary64, 3*RN(1/3)-1 = -2^-54 exactly.
    // Rounding 1/3 again during Smith division erases this component.
    let h = Complex64::new(1., 1. / 3.);
    let m = Complex64::new(2f64.powi(1000) / 3., -2f64.powi(946) / 10.);
    check_links(
        &mut engine,
        2f64.powi(-1000).into(),
        h,
        Complex64::new(5., -1.),
        4.0.into(),
        [m, -2. * m],
    );
}
