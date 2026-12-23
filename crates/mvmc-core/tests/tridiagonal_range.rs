//! The C reproducer in tmisawa/Julia-mVMC#148 publishes infinities although
//! the tridiagonal inverse is representable. Check the analytical cofactors.
use mvmc_core::pfaffian::{
    calc_m_all_complex, calc_m_all_fsz_complex, calc_m_all_fsz_real, calc_m_all_real, CalcMAllError,
};
use mvmc_core::{SlaterMatrixData, ThreadedPfaPackWorkspace};
use num_complex::Complex64 as C;

fn check_inverse(n: usize, x: f64, y: C, t: f64, pf: C, inverse: impl Fn(usize, usize) -> C) {
    // Beyond the 4x4 block, independent unit pairs leave the product
    // Pf = xt unchanged. B = -A^-1 has B03 = y/(xt), B30 = -B03.
    let tol = 8. * f64::EPSILON;
    let matching = x * t;
    assert!((pf - matching).norm() <= tol * matching.abs());
    for i in 0..n {
        for j in i..n {
            let expected = match (i, j) {
                (0, 1) => C::from(1. / x),
                (2, 3) => C::from(1. / t),
                (0, 3) => y / matching,
                _ if i >= 4 && i % 2 == 0 && j == i + 1 => C::ONE,
                _ => C::ZERO,
            };
            // Dyadic inputs. Allow rounding on each entry's own scale,
            // including subnormal errors on the reciprocal of 2^1022.
            let bound = tol * expected.norm().max(f64::MIN_POSITIVE);
            assert!(
                (inverse(i, j) - expected).norm() <= bound,
                "n={n} ({i},{j})"
            );
            assert!(
                (inverse(j, i) + expected).norm() <= bound,
                "n={n} ({j},{i})"
            );
        }
    }
    // Multiplying AB directly would reproduce the same overflow. Apply
    // the exact power-of-two scaling before the two-term cancellation.
    for j in 0..4 {
        let r = [
            (x / 16.) * inverse(1, j),
            (-x / 16.) * inverse(0, j) + (y / 16.) * inverse(2, j),
            (-y / 16.) * inverse(1, j) + (t / 16.) * inverse(3, j),
            (-t / 16.) * inverse(2, j),
        ];
        for (i, z) in r.into_iter().enumerate() {
            assert!((z + f64::from(i == j) / 16.).norm() <= tol / 16.);
        }
    }
}

fn exercise(x: f64, y: f64, t: f64, expected: Result<(), CalcMAllError>) {
    for n in [4, 64, 128, 130] {
        let ne = n / 2;
        let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
        let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
        let pool = ThreadedPfaPackWorkspace::new(n, 1);
        let mut m = SlaterMatrixData::zeros(1, ne, ne, false);
        let z = C::new(y, -y / 2.);
        for i in 0..n - 1 {
            let edge = match i {
                0 => C::from(x),
                1 => C::from(y),
                2 => C::from(t),
                _ if i % 2 == 0 => C::ONE,
                _ => continue,
            };
            m.slater_elm.set(0, i, i + 1, edge);
            m.slater_elm.set(0, i + 1, i, -edge);
            m.slater_elm_real.set(0, i, i + 1, edge.re);
            m.slater_elm_real.set(0, i + 1, i, -edge.re);
        }
        for fsz in [false, true] {
            // Keep the real FSZ input purely real. Its shadow and the
            // matching complex inverse must both be published on success.
            m.slater_elm.set(0, 1, 2, y.into());
            m.slater_elm.set(0, 2, 1, (-y).into());
            m.pf_m_real.fill(0.);
            let real = if fsz {
                calc_m_all_fsz_real(&sites, &spins, &mut m, 0, 1, ne, ne, &pool)
            } else {
                calc_m_all_real(
                    &sites,
                    &m.slater_elm_real,
                    &mut m.inv_m_real,
                    &mut m.pf_m_real,
                    0,
                    1,
                    ne,
                    ne,
                    &pool,
                )
            };
            assert_eq!(real, expected, "n={n} fsz={fsz} real");
            if real.is_ok() {
                check_inverse(n, x, C::from(y), t, m.pf_m_real[0].into(), |i, j| {
                    m.inv_m_real.get(0, i, j).into()
                });
                if fsz {
                    check_inverse(n, x, C::from(y), t, m.pf_m[0], |i, j| m.inv_m.get(0, i, j));
                }
            }

            // A nonreal middle edge also checks the imaginary sign.
            m.slater_elm.set(0, 1, 2, z);
            m.slater_elm.set(0, 2, 1, -z);
            m.pf_m.fill(C::ZERO);
            let complex = if fsz {
                calc_m_all_fsz_complex(
                    &sites,
                    &spins,
                    &m.slater_elm,
                    &mut m.inv_m,
                    &mut m.pf_m,
                    0,
                    1,
                    ne,
                    ne,
                    &pool,
                )
            } else {
                calc_m_all_complex(
                    &sites,
                    &m.slater_elm,
                    &mut m.inv_m,
                    &mut m.pf_m,
                    0,
                    1,
                    ne,
                    ne,
                    &pool,
                )
            };
            assert_eq!(complex, expected, "n={n} fsz={fsz} complex");
            if complex.is_ok() {
                check_inverse(n, x, z, t, m.pf_m[0], |i, j| m.inv_m.get(0, i, j));
            }
        }
    }
}

#[test]
fn a_tiny_second_neighbor_preserves_its_nonzero_inverse_cofactor() {
    // A12 = y prevents row 1 from forcing B03 to zero. For A01 = A23
    // = 1 this representable cofactor, including its imaginary part, is y
    // in the sampler's negated inverse.
    exercise(1., 2f64.powi(-500), 1., Ok(()));
}

#[test]
fn forward_numerator_overflows_but_the_inverse_fits() {
    exercise(f64::MIN_POSITIVE, 8., 2_f64.powi(1022), Ok(()));
}

#[test]
fn backward_numerator_and_rank_two_temporary_overflow_but_the_inverse_fits() {
    exercise(2_f64.powi(1022), 8., f64::MIN_POSITIVE, Ok(()));
}

#[test]
fn a_subnormal_intermediate_keeps_both_normal_inverse_cofactors() {
    // The product y / 2^800 takes 3, 1.5 or less than half a
    // subnormal quantum before division by h brings it back in range.
    let large = 2_f64.powi(800);
    for (shift, factor) in [(274, 3.), (275, 3.), (400, 1.)] {
        let h = 2_f64.powi(-shift);
        exercise(large, factor * h, h, Ok(()));
        exercise(h, factor * h, large, Ok(()));
    }
}

#[test]
fn a_rank_two_update_retains_a_half_quantum_before_the_tridiagonal_division() {
    // tmisawa/Julia-mVMC#156. The first update produces
    // A03 = -(2q+3) 2^-1075 in the real lane. Independently, the
    // Pfaffian minor gives B12 = (A05 A34 + A03 A45)/Pf for -A^-1.
    let h = 2_f64.powi(-275);
    let f = 2_f64.powi(800);
    let pool = ThreadedPfaPackWorkspace::new(6, 1);
    let tol = 16. * f64::EPSILON;
    for q in [0, 1, -1, 2, -2] {
        let mut a = vec![0.; 36];
        let mut m = SlaterMatrixData::zeros(1, 3, 3, false);
        for (i, j, value) in [
            (0, 1, C::ONE),
            (2, 3, C::from(h)),
            (3, 4, C::new(6. * h, h.recip())),
            (4, 5, C::from(f)),
            (0, 5, C::from(-0.5)),
            (0, 3, C::from(-f64::from(q) * f64::from_bits(1))),
        ] {
            a[i + 6 * j] = value.re;
            a[j + 6 * i] = f64::NAN;
            m.slater_elm.set(0, i, j, value);
            m.slater_elm.set(0, j, i, -value);
        }
        let expected = f64::from(3 + 2 * q);
        let batch = mvmc_core::batched_pfaffian::pfaffian_inverse_in_place(&mut a, 6, 1);
        assert!((batch.pf[0] - f * h).abs() <= tol * (f * h));
        for x in [a[1 + 6 * 2], -a[2 + 6]] {
            assert!((x * f - expected).abs() <= tol * expected.abs());
        }
        calc_m_all_fsz_complex(
            &[0, 1, 2, 0, 1, 2],
            &[0, 0, 0, 1, 1, 1],
            &m.slater_elm,
            &mut m.inv_m,
            &mut m.pf_m,
            0,
            1,
            3,
            3,
            &pool,
        )
        .unwrap();
        assert!((m.pf_m[0] - f * h).norm() <= tol * (f * h));
        for z in [-m.inv_m.get(0, 1, 2), m.inv_m.get(0, 2, 1)] {
            assert!((z.re * f - expected).abs() <= tol * expected.abs());
            assert!((z.im * 2_f64.powi(251) - 1.).abs() <= tol);
        }
    }
}

#[test]
fn inverse_entry_of_magnitude_two_to_1030_still_fails() {
    let x = 2_f64.powi(-500);
    exercise(
        x,
        2_f64.powi(30),
        x,
        Err(CalcMAllError::NonFinitePfaffian { qp: 0 }),
    );
}
