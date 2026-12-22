//! FSZ rebuilds publish the requested range only after every stage succeeds.
use mvmc_core::pfaffian::{calc_m_all_fsz_complex, calc_m_all_fsz_real, CalcMAllError};
use mvmc_core::{threading, InvMColMajor, SlaterMatrixData, ThreadedPfaPackWorkspace};
use num_complex::Complex64 as C;

const NQP: usize = 45;
const SITES: [i64; 2] = [2, 0];
const SPINS: [i64; 2] = [1, 0];
const SENTINEL: C = C::new(-19., 2.);

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn fsz_platform_reciprocal_preserves_the_small_paired_factor() {
    // The GNU ZSKTF2 probe in c_toolbox/pfaffian_zskr2 gives (1/p)*p = 1
    // for p=5+19i. A different quotient leaves an imaginary term of -2^-55
    // after cancellation, corrupting both Pf and the inverse (#1445).
    let p = C::new(5., 19.);
    let delta = 2_f64.powi(-24);
    let mut m = SlaterMatrixData::zeros(1, 2, 2, true);
    for (i, j, z) in [
        (0, 1, C::from(delta - 1.)),
        (0, 3, C::ONE),
        (1, 2, p),
        (2, 3, p),
    ] {
        m.slater_elm.set(0, i, j, z);
        m.slater_elm.set(0, j, i, -z);
    }
    calc_m_all_fsz_complex(
        &[0, 1, 0, 1],
        &[0, 0, 1, 1],
        &m.slater_elm,
        &mut m.inv_m,
        &mut m.pf_m,
        0,
        1,
        2,
        2,
        &ThreadedPfaPackWorkspace::new(4, 1),
    )
    .unwrap();
    // Pf = (delta-1)p + p. After the exact first cancellation allow
    // eight roundings for the final product and signed inverse cofactor.
    let expected = p * delta;
    let tol = 8. * f64::EPSILON;
    assert!((m.pf_m[0] - expected).norm() <= tol * expected.norm());
    assert!((m.inv_m.get(0, 0, 1) * delta - 1.).norm() <= tol);
}

fn set_pair(m: &mut SlaterMatrixData, qp: usize, v: C) {
    // Spins select 5 and 0, in that order. The upper entry of M is v.
    m.slater_elm.set(qp, 5, 0, v);
    m.slater_elm.set(qp, 0, 5, -v);
}

fn matrix() -> SlaterMatrixData {
    let mut m = SlaterMatrixData::zeros(NQP, 3, 1, false);
    for qp in 0..NQP {
        set_pair(&mut m, qp, C::from((qp + 1) as f64));
    }
    m.inv_m.as_mut_slice().fill(SENTINEL);
    m.inv_m_real.as_mut_slice().fill(SENTINEL.re);
    m.pf_m.fill(SENTINEL);
    m.pf_m_real.fill(SENTINEL.re);
    m
}

fn unchanged(m: &SlaterMatrixData) {
    assert!(m.pf_m.iter().all(|&p| p == SENTINEL));
    assert!(m.pf_m_real.iter().all(|&p| p == SENTINEL.re));
    assert!(m.inv_m.as_slice().iter().all(|&x| x == SENTINEL));
    assert!(m.inv_m_real.as_slice().iter().all(|&x| x == SENTINEL.re));
}

fn complex(
    m: &mut SlaterMatrixData,
    start: usize,
    end: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    calc_m_all_fsz_complex(
        &SITES,
        &SPINS,
        &m.slater_elm,
        &mut m.inv_m,
        &mut m.pf_m,
        start,
        end,
        3,
        1,
        pool,
    )
}

#[test]
fn fsz_ranges_preserve_pads_neighbors_and_worker_counts() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    for real in [false, true] {
        for range in [11..44, 44..45, 45..45] {
            let mut m = matrix();
            let observation = threading::start_observation();
            if real {
                calc_m_all_fsz_real(&SITES, &SPINS, &mut m, range.start, range.end, 3, 1, &pool)
                    .unwrap();
            } else {
                complex(&mut m, range.start, range.end, &pool).unwrap();
            }
            let measured = observation.finish();
            // The serial real shadow contributes no extra observed work.
            assert_eq!(measured.executed_qp_items, range.len());
            assert_eq!(
                measured.parallel_calls + measured.serial_calls,
                usize::from(!range.is_empty())
            );
            let config = threading::inner_thread_config();
            if config.threshold_explicit {
                let parallel = config.threads > 1 && range.len() >= config.threshold;
                assert_eq!(
                    measured.parallel_qp_items,
                    if parallel { range.len() } else { 0 }
                );
                if parallel {
                    assert_eq!(measured.worker_entries, range.len());
                }
            }
            for qp in 0..NQP {
                assert_eq!(m.inv_m.pad_slot(qp), SENTINEL);
                assert_eq!(m.inv_m_real.pad_slot(qp), SENTINEL.re);
                let v = (qp + 1) as f64;
                // Stored -M^-1 in column-major order, with one division.
                let inverse = [0., -1. / v, 1. / v, 0.];
                let tol = 8. * f64::EPSILON;
                if range.contains(&qp) {
                    assert!((m.pf_m[qp] - v).norm() <= tol * v);
                    for (z, value) in m.inv_m.qp_matrix_slice(qp).iter().zip(inverse) {
                        assert!((*z - value).norm() <= tol);
                    }
                } else {
                    assert_eq!(m.pf_m[qp], SENTINEL);
                    assert_eq!(m.inv_m.qp_matrix_slice(qp), [SENTINEL; 4]);
                }
                if real && range.contains(&qp) {
                    assert!((m.pf_m_real[qp] - v).abs() <= tol * v);
                    for (x, value) in m.inv_m_real.qp_matrix_slice(qp).iter().zip(inverse) {
                        assert!((*x - value).abs() <= tol);
                    }
                } else {
                    assert_eq!(m.pf_m_real[qp], SENTINEL.re);
                    assert_eq!(m.inv_m_real.qp_matrix_slice(qp), [SENTINEL.re; 4]);
                }
            }
        }
    }
}

#[test]
fn fsz_errors_are_ordered_within_each_stage_and_publish_nothing() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    let mut m = matrix();
    // A pure imaginary pivot succeeds in the complex stage but vanishes
    // under creal. The first stage must finish before real errors can win.
    set_pair(&mut m, 9, C::i());
    complex(&mut m.clone(), 5, NQP, &pool).unwrap();
    let capacity = pool.len();
    let refresh = |m: &mut SlaterMatrixData| {
        let err = calc_m_all_fsz_real(&SITES, &SPINS, m, 5, NQP, 3, 1, &pool).unwrap_err();
        unchanged(m);
        assert_eq!(pool.len(), capacity);
        err
    };
    assert_eq!(refresh(&mut m), CalcMAllError::ZeroPivot { qp: 9, info: 1 });
    set_pair(&mut m, 44, C::new(f64::NAN, 0.));
    assert_eq!(refresh(&mut m), CalcMAllError::NonFinitePfaffian { qp: 44 });
    set_pair(&mut m, 13, C::ZERO);
    for _ in 0..8 {
        assert_eq!(
            refresh(&mut m),
            CalcMAllError::ZeroPivot { qp: 13, info: 1 }
        );
    }
    assert_eq!(
        calc_m_all_fsz_real(&[3, 7], &SPINS, &mut m, 5, NQP, 3, 1, &pool),
        Err(CalcMAllError::SiteOutOfRange { qp: 5, site: 6 })
    );
    unchanged(&m);
    assert_eq!(pool.len(), capacity);

    // Reuse the failed stage for a valid retry without leaking stale values.
    for qp in [9, 13, 44] {
        set_pair(&mut m, qp, C::from(2.));
    }
    calc_m_all_fsz_real(&SITES, &SPINS, &mut m, 5, NQP, 3, 1, &pool).unwrap();
    for qp in [9, 13, 44] {
        assert!((m.pf_m[qp] - 2.).norm() <= f64::EPSILON);
        assert!((m.pf_m_real[qp] - 2.).abs() <= f64::EPSILON);
        assert!((m.inv_m.get(qp, 0, 1) - 0.5).norm() <= f64::EPSILON);
        assert!((m.inv_m_real.get(qp, 0, 1) - 0.5).abs() <= f64::EPSILON);
    }
}

#[test]
fn fsz_rejects_an_oversized_inverse_before_copying_a_partial_plane() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    let mut m = matrix();
    m.inv_m = InvMColMajor::zeros(NQP, 2);
    m.inv_m.as_mut_slice().fill(SENTINEL);
    let result = complex(&mut m, 3, 5, &pool);
    assert!(
        matches!(result, Err(CalcMAllError::InputShape { .. })),
        "{result:?}"
    );
    unchanged(&m);
}

#[test]
fn fsz_rejects_a_short_complex_output_before_publishing_the_real_shadow() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    let mut m = matrix();
    m.pf_m.truncate(4);
    let result = calc_m_all_fsz_real(&SITES, &SPINS, &mut m, 3, 5, 3, 1, &pool);
    assert!(
        matches!(result, Err(CalcMAllError::InputShape { .. })),
        "{result:?}"
    );
    unchanged(&m);
}

#[test]
fn fsz_preflights_both_output_ranges_and_input_dimensions() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    let mut m = matrix();
    let rejects = |m: &mut SlaterMatrixData, sites: &[i64], spins: &[i64], first, last, ns, ne| {
        let result = calc_m_all_fsz_real(sites, spins, m, first, last, ns, ne, &pool);
        assert!(
            matches!(result, Err(CalcMAllError::InputShape { .. })),
            "{result:?}"
        );
        unchanged(m);
    };
    rejects(&mut m, &SITES, &SPINS, 5, 3, 3, 1);
    rejects(&mut m, &SITES, &SPINS, 3, NQP + 1, 3, 1);
    rejects(&mut m, &SITES[..1], &SPINS, 3, 5, 3, 1);
    rejects(&mut m, &SITES, &SPINS[..1], 3, 5, 3, 1);
    rejects(&mut m, &SITES, &SPINS, 3, 5, usize::MAX, 1);
    rejects(&mut m, &SITES, &SPINS, 3, 5, 3, usize::MAX);
    m.inv_m_real = InvMColMajor::zeros(NQP, 2);
    m.inv_m_real.as_mut_slice().fill(SENTINEL.re);
    rejects(&mut m, &SITES, &SPINS, 3, 5, 3, 1);
    m.inv_m_real = InvMColMajor::zeros(4, 1);
    m.inv_m_real.as_mut_slice().fill(SENTINEL.re);
    rejects(&mut m, &SITES, &SPINS, 3, 5, 3, 1);
    m.pf_m_real.truncate(3);
    rejects(&mut m, &SITES, &SPINS, 3, 4, 3, 1);
    assert_eq!(pool.len(), 1);
}

#[test]
fn fsz_rejects_invalid_sites_and_spins_before_flattening() {
    let pool = ThreadedPfaPackWorkspace::new(2, 1);
    let mut m = matrix();
    for (site, spin, packed) in [
        (-1, 1, 2),
        (5, 0, 5),
        (0, 2, 6),
        (i64::MAX, 1, i64::MAX),
        (i64::MAX, i64::MIN, i64::MIN),
    ] {
        assert_eq!(
            calc_m_all_fsz_real(&[site, 0], &[spin, 0], &mut m, 3, 5, 3, 1, &pool),
            Err(CalcMAllError::SiteOutOfRange {
                qp: 3,
                site: packed
            })
        );
        unchanged(&m);
    }
}

#[test]
fn fsz_validates_sites_beyond_the_local_index_buffer() {
    let mut m = SlaterMatrixData::zeros(2, 1, 129, false);
    let pool = ThreadedPfaPackWorkspace::new(258, 1);
    let mut sites = [0; 258];
    sites[257] = 2;
    assert_eq!(
        calc_m_all_fsz_real(&sites, &[0; 258], &mut m, 1, 2, 1, 129, &pool),
        Err(CalcMAllError::SiteOutOfRange { qp: 1, site: 2 })
    );
    assert_eq!(pool.len(), 1);
}

#[test]
fn fsz_zero_electrons_skip_empty_ranges_and_reject_nonempty_ranges() {
    let mut m = matrix();
    m.inv_m = InvMColMajor::zeros(NQP, 0);
    m.inv_m_real = InvMColMajor::zeros(NQP, 0);
    m.inv_m.as_mut_slice().fill(SENTINEL);
    m.inv_m_real.as_mut_slice().fill(SENTINEL.re);
    let pool = ThreadedPfaPackWorkspace::new(0, 1);
    for end in [3, 4] {
        for result in [
            calc_m_all_fsz_complex(
                &[],
                &[],
                &m.slater_elm,
                &mut m.inv_m,
                &mut m.pf_m,
                3,
                end,
                3,
                0,
                &pool,
            ),
            calc_m_all_fsz_real(&[], &[], &mut m, 3, end, 3, 0, &pool),
        ] {
            if end == 3 {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(CalcMAllError::InputShape { .. })));
            }
        }
        unchanged(&m);
        assert_eq!(pool.len(), 1);
    }
}
