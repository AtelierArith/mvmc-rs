//! The C-compatible sampler can retry the colmat panel at an exact
//! rank-two cancellation. Cover both assembly routes at the cutover.

use super::*;
use num_complex::Complex64 as Z;

#[path = "../../../../tests/support/binary_pivot.rs"]
mod binary_pivot;

#[test]
fn isolated_complex_terms_keep_the_signed_cofactors() {
    let h = Z::from(2_f64.powi(-24));
    for n in [4, 64, 128] {
        for pairs in [false, true] {
            for pivot in [Z::new(5., 19.), Z::new(1., 12.)] {
                for (upper, pf) in binary_pivot::cases(pivot, 320) {
                    check(n, pairs, upper, pf);
                }
            }
            for (p, q, x) in [
                (Z::new(1., 12.), Z::ONE, Z::ONE),
                (Z::new(19., 5.), Z::from(2.), -Z::I),
                (Z::new(5., 19.), Z::new(1., 4.), Z::ONE),
                (Z::new(12., 1.), Z::new(1.5, 1.5), Z::I),
            ] {
                let y = x.conj() * q * p;
                for d in [Z::ZERO, h, -h] {
                    // Both orientations give Pf = dp. The multiplier
                    // on the other term vanishes, even with a nonzero Y.
                    check(n, pairs, [d - q, Z::ZERO, x, y, Z::ONE, p], d * p);
                    check(n, pairs, [d + q, y, Z::ZERO, Z::ONE, x, p], d * p);
                    // Reversing the leading four rows and columns and
                    // negating preserves Pf while changing the first pivot.
                    check(n, pairs, [p, Z::ONE, x, y, Z::ZERO, d - q], d * p);
                    check(n, pairs, [p, x, Z::ZERO, Z::ONE, y, d + q], d * p);
                }
            }
        }
    }
}

#[test]
fn reflected_binary_head_preserves_the_zero_cofactor() {
    let p = Z::new(5., 19.);
    let q = Z::new(1., 4.);
    let h = Z::from(2_f64.powi(-24));
    let g = 2_f64.powi(-320);
    // The exact Pfaffian does not prevent final triangular multiplication
    // from rounding an exact zero in B12 to a nonzero residual.
    for n in [4, 64, 128] {
        for d in [h, -h] {
            check(
                n,
                false,
                [p * g, Z::from(g), Z::ZERO, Z::ONE, p * q, q + d],
                p * g * d,
            );
        }
    }
}

#[test]
fn permuted_isolated_pivots_survive_the_panel_cutover() {
    for n in [4, 64, 128] {
        for pairs in [false, true] {
            for p in [Z::new(5., 19.), Z::new(19., 5.)] {
                for exponent in [64, -320, -900, 900] {
                    for (upper, pf) in binary_pivot::permuted_cases(p, exponent, false) {
                        check(n, pairs, upper, pf);
                    }
                }
            }
        }
    }
}

#[test]
fn a_unit_chain_before_the_last_four_rows_preserves_the_sampler_sign() {
    let p = Z::new(5., 19.);
    let q = Z::new(2., -1.);
    let g = 2_f64.powi(-900);
    for n in [6, 64, 128] {
        for r in [q.re, q.re.next_down(), q.re.next_up()] {
            check_at(
                n,
                n - 4,
                false,
                [-p * g, Z::ONE, p * q, Z::from(g), Z::ZERO, Z::new(r, q.im)],
                -p * g * (r - q.re),
            );
        }
    }
}

#[test]
fn a_bridge_keeps_the_sampler_sign_and_the_first_zero_column() {
    let h = 2_f64.powi(-24);
    for d in [0., h, -h] {
        // Both chains have a unit Pfaffian. The first bridge is
        // selected twice. The second can disappear in link / g.
        let (p, q, u) = (Z::new(19., 5.), Z::new(1.5, 1.5), -Z::I);
        check_link(
            8,
            4,
            false,
            [Z::ZERO, -u * (q + d), -p * q, u * 2., p * 2., -u],
            4.,
            expected_pf(u * p * 2. * d, 3),
        );
        let (p, q, g) = (Z::new(5., 19.), Z::new(-3., 1.), 2_f64.powi(64));
        check_link(
            8,
            4,
            false,
            [p * g, Z::ZERO, Z::I * g, p * q, Z::I, -Z::I * (q + d)],
            2_f64.powi(-1020),
            expected_pf(-Z::I * p * g * d, 1),
        );
        // The cross entry has an extra factor 2^100. A representable
        // Pfaffian with an overflowing inverse is not a zero pivot.
        let (p, g) = (Z::new(-3., 1.), 2_f64.powi(-997));
        check_link(
            8,
            4,
            false,
            [-p * g, Z::I, p * p, Z::I * g, Z::ZERO, Z::I * (p + d)],
            2_f64.powi(100),
            if d == 0. {
                expected_pf(Z::ZERO, 1)
            } else {
                Err(CalcMAllError::NonFinitePfaffian { qp: 0 })
            },
        );
    }
}

fn check(n: usize, pairs: bool, upper: [Z; 6], expected: Z) {
    check_at(n, 0, pairs, upper, expected);
}

fn check_at(n: usize, start: usize, pairs: bool, upper: [Z; 6], expected: Z) {
    let info = if pairs && n > 4 { n - 2 } else { 1 };
    check_link(n, start, pairs, upper, 1., expected_pf(expected, info))
}

fn expected_pf(pf: Z, info: usize) -> Result<Z, CalcMAllError> {
    if pf == Z::ZERO {
        Err(CalcMAllError::ZeroPivot { qp: 0, info })
    } else {
        Ok(pf)
    }
}

fn check_link(
    n: usize,
    start: usize,
    pairs: bool,
    upper: [Z; 6],
    link: f64,
    expected: Result<Z, CalcMAllError>,
) {
    let ne = n / 2;
    let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
    let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
    let pool = ThreadedPfaPackWorkspace::new(n, 1);
    let mut slater = SlaterElmFlat::zeros(1, ne);
    let mut inv = InvMColMajor::zeros(1, ne);
    let cells =
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)].map(|(i, j)| (start + i, start + j));
    let [a, b, c, d, e, f] = upper;
    // A unit chain before or after the quartet adds Pf=1. A single
    // connecting edge leaves all six quartet cofactors unchanged.
    for ((i, j), x) in cells.into_iter().zip(upper).chain(
        (1..=start)
            .chain(start + 4..n)
            .filter(|j| !pairs || j % 2 == 1)
            .map(|j| ((j - 1, j), if j == start { Z::from(link) } else { Z::ONE })),
    ) {
        slater.set(0, i, j, x);
        slater.set(0, j, i, -x);
    }
    for fsz in [false, true] {
        let mut pf = [f];
        let status = if fsz {
            calc_m_all_fsz_complex(
                &sites, &spins, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool,
            )
        } else {
            calc_m_all_complex_production(&sites, &slater, &mut inv, &mut pf, 0, 1, ne, ne, &pool)
        };
        let case = format!("n={n} start={start} pairs={pairs} fsz={fsz} upper={upper:?}");
        let expected = match &expected {
            Err(e) => {
                assert_eq!(status.as_ref().unwrap_err(), e, "{case}");
                assert_eq!(pf, [f], "{case}");
                continue;
            }
            Ok(pf) => *pf,
        };
        status.unwrap_or_else(|e| panic!("{case}: {e:?}"));
        // The sampler stores -A^-1. As in the direct upper test, allow
        // 16 epsilons for the complex products and two divisions.
        let tol = 16. * f64::EPSILON;
        assert!(
            (pf[0] - expected).norm() <= tol * expected.norm(),
            "{case} {pf:?}"
        );
        if start > 0 {
            for i in (0..start).step_by(2) {
                for j in (i + 1..start).step_by(2) {
                    assert!((inv.get(0, i, j) - 1.).norm() <= tol, "{case} ({i},{j})");
                    assert!((inv.get(0, j, i) + 1.).norm() <= tol, "{case} ({j},{i})");
                }
            }
        }
        for ((i, j), want) in cells.into_iter().zip([f, -e, d, c, -b, a]) {
            for (row, col, cofactor) in [(i, j, want), (j, i, -want)] {
                let got = inv.get(0, row, col) * expected;
                assert!(
                    (got - cofactor).norm() <= tol * cofactor.norm(),
                    "{case} ({row},{col}) {got}/{cofactor}"
                );
            }
        }
    }
}

#[path = "../../../../tests/support/bounded_ratio.rs"]
mod bounded_ratio;

#[test]
fn bounded_ratio_distinguishes_a_zero_pivot_from_inverse_overflow() {
    for (upper, d, overflow) in bounded_ratio::cases() {
        let expected = if overflow {
            Err(CalcMAllError::NonFinitePfaffian { qp: 0 })
        } else {
            expected_pf(upper[5] * d, 1)
        };
        let [a, b, c, d, e, f] = upper;
        check_link(4, 0, false, upper, 1., expected.clone());
        check_link(4, 0, false, [f, e, c, d, b, a], 1., expected);
    }
}

#[path = "../../../../tests/support/coupled_rank_two.rs"]
mod coupled_rank_two;

#[test]
fn coupled_rank_two_keeps_the_signed_sampler_cofactors() {
    let sites = &[0, 1, 2, 0, 1, 2];
    let spins = &[0, 0, 0, 1, 1, 1];
    let pool = ThreadedPfaPackWorkspace::new(6, 1);
    for c in coupled_rank_two::cases() {
        let mut slater = SlaterMatrixData::zeros(1, 3, 3, false);
        for (k, x) in c.input.into_iter().enumerate() {
            slater.slater_elm.set(0, k % 6, k / 6, Z::from(x));
            slater.slater_elm_real.set(0, k % 6, k / 6, x);
        }
        for (real, fsz) in [(false, false), (false, true), (true, false), (true, true)] {
            let status = match (real, fsz) {
                (false, false) => calc_m_all_complex_production(
                    sites,
                    &slater.slater_elm,
                    &mut slater.inv_m,
                    &mut slater.pf_m,
                    0,
                    1,
                    3,
                    3,
                    &pool,
                ),
                (false, true) => calc_m_all_fsz_complex(
                    sites,
                    spins,
                    &slater.slater_elm,
                    &mut slater.inv_m,
                    &mut slater.pf_m,
                    0,
                    1,
                    3,
                    3,
                    &pool,
                ),
                (true, false) => calc_m_all_real(
                    sites,
                    &slater.slater_elm_real,
                    &mut slater.inv_m_real,
                    &mut slater.pf_m_real,
                    0,
                    1,
                    3,
                    3,
                    &pool,
                ),
                (true, true) => calc_m_all_fsz_real(sites, spins, &mut slater, 0, 1, 3, 3, &pool),
            };
            let context = format!("real={real} fsz={fsz} input={:?}", c.input);
            if c.pf == 0. {
                assert_eq!(
                    status,
                    Err(CalcMAllError::ZeroPivot {
                        qp: 0,
                        info: c.info
                    }),
                    "{context}"
                );
                continue;
            }
            status.unwrap_or_else(|e| panic!("{context}: {e:?}"));
            // The sampler permits a zero separator between invertible
            // blocks and stores -A^-1. Bound each nonzero cofactor on its
            // own scale, allowing 16 eps for the LTL and triangular solves.
            let tol = 16. * f64::EPSILON;
            let pf = if real {
                Z::from(slater.pf_m_real[0])
            } else {
                slater.pf_m[0]
            };
            assert!((pf - c.pf).norm() <= tol * c.pf.abs(), "{context} pf={pf}");
            for (k, want) in c.inverse.into_iter().enumerate() {
                let got = if real {
                    Z::from(slater.inv_m_real.get(0, k % 6, k / 6))
                } else {
                    slater.inv_m.get(0, k % 6, k / 6)
                };
                assert!(
                    (got + want).norm() <= tol * want.abs(),
                    "{context} inverse[{k}]={got}, want {}",
                    -want
                );
            }
        }
    }
}
