//! The C reproducer in tmisawa/Julia-mVMC#148 publishes infinities although
//! the tridiagonal inverse is representable. Check the analytical cofactors.
use mvmc_core::pfaffian::{
    calc_m_all_complex, calc_m_all_fsz_complex, calc_m_all_fsz_real, calc_m_all_real, CalcMAllError,
};
use mvmc_core::{SlaterMatrixData, ThreadedPfaPackWorkspace};
use num_complex::Complex64 as C;

fn check_inverse(n: usize, x: f64, y: C, t: f64, pf: C, inverse: impl Fn(usize, usize) -> C) {
    // Pf = xt = 1. Beyond the 4x4 block, independent unit pairs leave
    // the Pfaffian unchanged. B = -A^-1 has B03 = y/(xt), B30 = -B03.
    let tol = 8. * f64::EPSILON;
    assert!((pf - C::ONE).norm() <= tol);
    for i in 0..n {
        for j in i..n {
            let expected = match (i, j) {
                (0, 1) => C::from(1. / x),
                (2, 3) => C::from(1. / t),
                (0, 3) => y,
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
fn inverse_entry_of_magnitude_two_to_1030_still_fails() {
    let x = 2_f64.powi(-500);
    exercise(
        x,
        2_f64.powi(30),
        x,
        Err(CalcMAllError::NonFinitePfaffian { qp: 0 }),
    );
}
