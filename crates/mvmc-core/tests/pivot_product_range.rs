//! Scalar and FSZ rebuilds must retain a finite Pfaffian across range loss (#1462).
use mvmc_core::{
    calc_m_all_complex, calc_m_all_fsz_complex, calc_m_all_fsz_real, calc_m_all_real,
    CalcMAllError, SlaterMatrixData, ThreadedPfaPackWorkspace,
};
use num_complex::Complex64 as C;

fn check(n: usize, values: [f64; 3], magnitude: f64, edge: f64, fsz: bool, phase: C) {
    let ne = n / 2;
    let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
    let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
    let mut m = SlaterMatrixData::zeros(1, ne, ne, false);
    let pool = ThreadedPfaPackWorkspace::new(n, 1);
    let [a, b, c] = values;
    let entries = [-a, edge, b, edge, c];
    for i in 0..n - 1 {
        let value = entries
            .get(i)
            .copied()
            .unwrap_or(if i % 2 == 0 { 1. } else { 0. });
        let z = if i == 0 {
            value * phase
        } else {
            C::from(value)
        };
        m.slater_elm.set(0, i, i + 1, z);
        m.slater_elm.set(0, i + 1, i, -z);
        m.slater_elm_real.set(0, i, i + 1, value);
        m.slater_elm_real.set(0, i + 1, i, -value);
    }
    let real = phase == C::ONE;
    let (status, pf) = if real {
        let status = if fsz {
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
        (status, C::from(m.pf_m_real[0]))
    } else {
        let status = if fsz {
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
        (status, m.pf_m[0])
    };
    let tag = (n, values, edge, fsz, phase);
    // Only (0,1)(2,3)(4,5) contributes. The optional two separator
    // entries affect inverse cofactors, but never this matching.
    if magnitude.is_infinite() {
        assert_eq!(
            status,
            Err(CalcMAllError::NonFinitePfaffian { qp: 0 }),
            "{tag:?}"
        );
        return;
    }
    assert_eq!(status, Ok(()), "{tag:?}");
    assert!(
        (pf + phase * magnitude).norm() <= 4. * f64::EPSILON * magnitude,
        "{tag:?} {pf:?}"
    );
    // Check the sampler's negative inverse. Each row has one or two
    // nonzero entries, so each sum has at most two products.
    for i in 0..n {
        for j in 0..n {
            let mut r = if i == j { C::ONE } else { C::ZERO };
            for k in i.saturating_sub(1)..=(i + 1).min(n - 1) {
                let inverse = if real {
                    C::from(m.inv_m_real.get(0, k, j))
                } else {
                    m.inv_m.get(0, k, j)
                };
                r += m.slater_elm.get(0, i, k) * inverse;
            }
            assert!(r.norm() <= 8. * f64::EPSILON, "{tag:?} i={i} j={j}");
        }
    }
}

#[test]
fn pivot_products_restore_disjoint_and_connected_powers_of_two() {
    for fsz in [false, true] {
        for phase in [C::ONE, C::I] {
            for connected in [false, true] {
                let pow = |e| 2_f64.powi(e);
                for (exponents, magnitude) in [
                    ([-800, -400, 400], pow(-800)),
                    ([800, 400, -400], pow(800)),
                    ([-800, -400, 126], f64::from_bits(1)),
                    ([800, 400, -176], f64::INFINITY),
                ] {
                    let [a, b, c] = exponents.map(pow);
                    let edge = if connected { b } else { 0. };
                    check(6, [a, b, c], magnitude, edge, fsz, phase);
                    check(6, [c, b, a], magnitude, edge, fsz, phase);
                }
            }
        }
    }
}

#[cfg(feature = "faer-pfaffian")]
#[test]
fn recover_a_nonzero_rounded_product_at_both_provider_cutovers() {
    // colmat 0.37 combines the first and third pivots. Their exact
    // product is 1.5 subnormal quanta, so a plain product rounds to two.
    let x = 3. * 2_f64.powi(-800);
    let y = 2_f64.powi(275);
    for fsz in [false, true] {
        for (n, phase) in [(128, C::ONE), (64, C::I)] {
            for values in [[x, y, 1. / y], [1. / y, y, x]] {
                check(n, values, x, 1., fsz, phase);
            }
        }
    }
}

#[test]
fn the_in_place_batch_uses_only_the_upper_entries_and_isolates_real_overflow() {
    use mvmc_core::batched_pfaffian::{pfaffian_inverse_in_place, PlaneOutcome};

    let mut input = [f64::NAN; 36 * 3];
    for (plane, exponents) in input.as_chunks_mut::<36>().0.iter_mut().zip([
        [-800, -400, 400],
        [800, 400, -176],
        [800, 400, -400],
    ]) {
        for j in 1..6 {
            plane[6 * j..6 * j + j].fill(0.);
            if j % 2 == 1 {
                plane[6 * j + j - 1] = 2_f64.powi(exponents[j / 2]);
            }
        }
    }
    let out = pfaffian_inverse_in_place(&mut input, 6, 3);
    assert_eq!(
        out.outcome,
        [PlaneOutcome::Ok, PlaneOutcome::NonFinite, PlaneOutcome::Ok]
    );
    assert!(!out.pf[1].is_finite());
    assert!(input[36..72].iter().all(|&v| v == 0.));
    for (q, e) in [(0, -800), (2, 800)] {
        let x = 2_f64.powi(e);
        assert!((out.pf[q] / x - 1.).abs() <= 4. * f64::EPSILON);
        assert!((input[q * 36 + 1] * x - 1.).abs() <= 4. * f64::EPSILON);
    }
}
