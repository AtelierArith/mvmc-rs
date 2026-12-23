//! Check inverse signs and upper/combined provider cutovers (#1515).
#[path = "../../../tests/support/rank_update_range.rs"]
mod fixture;
#[path = "../../../tests/support/mixed_rank_update.rs"]
mod mixed;
#[path = "../../../tests/support/raised_cofactor.rs"]
mod raised;
#[path = "../../../tests/support/permuted_tail.rs"]
mod tail;

use fixture::Ring;
use mvmc_core::batched_pfaffian::{pfaffian_inverse_in_place, PlaneOutcome};
use mvmc_core::pfaffian::{
    calc_m_all_complex, calc_m_all_fsz_complex, calc_m_all_fsz_real, calc_m_all_real,
};
use mvmc_core::{threading, SlaterMatrixData, ThreadedPfaPackWorkspace};
use num_complex::Complex64 as C;
use tail::permuted_tail;

#[test]
fn reject_a_rounded_inverse_on_either_side_of_the_colmat_cutover() {
    for n in [6, 128] {
        raised::cases(n, C::ONE, |a, i, j, want| {
            let mut plane: Vec<_> = a.iter().map(|z| z.re).collect();
            let batch = pfaffian_inverse_in_place(&mut plane, n, 1);
            assert_eq!(batch.outcome, [PlaneOutcome::Ok]);
            for got in [plane[i + n * j], -plane[j + n * i]] {
                assert!((got - want.re).abs() <= 16. * f64::EPSILON * want.re.abs());
            }
        });
    }
}

#[test]
fn mixed_rank_updates_keep_small_cofactors_across_both_cutovers() {
    fn cases(min_n: usize, phase: C, mut check: impl FnMut(mixed::Plane)) {
        mixed::cases(min_n, phase, |plane, _| check(plane));
        mixed::tails(min_n, phase, |pair| {
            for plane in pair {
                check(plane);
            }
        });
    }
    for min_n in [0, 64, 128] {
        cases(min_n, C::ONE, |plane| {
            let n = plane.n;
            let mut a: Vec<_> = plane.matrix.iter().map(|z| z.re).collect();
            let batch = pfaffian_inverse_in_place(&mut a, n, 1);
            assert_eq!(batch.outcome, [PlaneOutcome::Ok]);
            plane.check(batch.pf[0].into(), |i, j| a[i + n * j].into());
        });
        cases(min_n, C::I, |plane| {
            let n = plane.n;
            let ne = n / 2;
            let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
            let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
            let pool = ThreadedPfaPackWorkspace::new(n, 1);
            let mut m = SlaterMatrixData::zeros(1, ne, ne, false);
            m.slater_elm.qp_slice_mut(0).copy_from_slice(&plane.matrix);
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
            .unwrap();
            plane.check(m.pf_m[0], |i, j| -m.inv_m.get(0, i, j));
        });
    }
}

#[test]
fn both_sampler_orders_recover_tiny_rank_updates_and_keep_the_inverse_sign() {
    for n in [6, 64, 128] {
        let ne = n / 2;
        let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
        let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
        let shapes: Vec<_> = [(501, 500, -575), (700, 500, -575)]
            .into_iter()
            .chain(fixture::wider(n))
            .collect();
        let nq = 2 * shapes.len();
        let mut m = SlaterMatrixData::zeros(nq, ne, ne, false);
        let mut cases = Vec::new();
        for q in 0..nq {
            let (left, right, small) = shapes[q / 2];
            let ring = Ring {
                n,
                left,
                right,
                small,
                phase: C::ONE,
                reversed: q % 2 == 1,
            };
            let a = ring.matrix(false);
            for j in 0..n {
                for i in 0..n {
                    m.slater_elm_real.set(q, i, j, a[i + n * j].re);
                }
            }
            cases.push((ring, a));
        }
        let mut planes: Vec<_> = cases
            .iter()
            .flat_map(|(_, a)| a.iter().map(|z| z.re))
            .collect();
        for a in planes.chunks_exact_mut(n * n) {
            for (j, col) in a.chunks_exact_mut(n).enumerate() {
                col[j..].fill(f64::NAN);
            }
        }
        let observer = threading::start_observation();
        let batch = pfaffian_inverse_in_place(&mut planes, n, nq);
        let observed = observer.finish();
        // A forced worker count is a process-wide setting. Verify
        // actual QP dispatch when running the 1/2/4 worker controls.
        let config = threading::inner_thread_config();
        if config.threshold_explicit && threading::inner_parallel_enabled(nq) {
            assert_eq!(observed.parallel_qp_items, nq);
        } else if config.threads == 1 {
            assert_eq!(observed.serial_qp_items, nq);
        }
        for (q, (ring, a)) in cases.iter().enumerate() {
            assert_eq!(batch.outcome[q], PlaneOutcome::Ok);
            ring.check(a, batch.pf[q].into(), |i, j| {
                planes[q * n * n + i + n * j].into()
            });
        }
        let pool = ThreadedPfaPackWorkspace::new(n, threading::inner_worker_count(nq));
        for fsz in [false, true] {
            for (q, (_, a)) in cases.iter().enumerate() {
                m.slater_elm.qp_slice_mut(q).copy_from_slice(a);
            }
            if fsz {
                calc_m_all_fsz_real(&sites, &spins, &mut m, 0, nq, ne, ne, &pool).unwrap();
            } else {
                calc_m_all_real(
                    &sites,
                    &m.slater_elm_real,
                    &mut m.inv_m_real,
                    &mut m.pf_m_real,
                    0,
                    nq,
                    ne,
                    ne,
                    &pool,
                )
                .unwrap();
            }
            for (q, (ring, a)) in cases.iter().enumerate() {
                ring.check(a, m.pf_m_real[q].into(), |i, j| {
                    (-m.inv_m_real.get(q, i, j)).into()
                });
                if fsz {
                    ring.check(a, m.pf_m[q], |i, j| -m.inv_m.get(q, i, j));
                }
                let phased = Ring {
                    phase: C::I,
                    ..*ring
                };
                m.slater_elm
                    .qp_slice_mut(q)
                    .copy_from_slice(&phased.matrix(false));
            }
            if fsz {
                calc_m_all_fsz_complex(
                    &sites,
                    &spins,
                    &m.slater_elm,
                    &mut m.inv_m,
                    &mut m.pf_m,
                    0,
                    nq,
                    ne,
                    ne,
                    &pool,
                )
                .unwrap();
            } else {
                calc_m_all_complex(
                    &sites,
                    &m.slater_elm,
                    &mut m.inv_m,
                    &mut m.pf_m,
                    0,
                    nq,
                    ne,
                    ne,
                    &pool,
                )
                .unwrap();
            }
            for (q, (ring, _)) in cases.iter().enumerate() {
                let phased = Ring {
                    phase: C::I,
                    ..*ring
                };
                phased.check(&phased.matrix(false), m.pf_m[q], |i, j| {
                    -m.inv_m.get(q, i, j)
                });
            }
        }
    }
}

#[test]
fn a_balanced_plane_does_not_turn_a_true_inverse_overflow_into_success() {
    let ring = Ring {
        n: 6,
        left: 501,
        right: 500,
        small: -575,
        phase: C::ONE,
        reversed: false,
    };
    let a = ring.matrix(false);
    // The first plane swaps 4 and 5. Its U02 cannot be represented
    // unscaled, but the original B12 cofactor must still be recovered.
    let perm = [0, 1, 2, 3, 5, 4];
    let mut planes = vec![0.; 72];
    for i in 0..6 {
        for j in 0..6 {
            planes[perm[i] + 6 * perm[j]] = a[i + 6 * j].re;
            planes[36 + i + 6 * j] = a[i + 6 * j].re;
        }
    }
    // Here the second plane has B23 approximately -2^1025.
    let h = f64::MIN_POSITIVE / 8.;
    for (i, j, value) in [(2, 3, h), (3, 4, 6. * h)] {
        planes[36 + i + 6 * j] = value;
        planes[36 + j + 6 * i] = -value;
    }
    let batch = pfaffian_inverse_in_place(&mut planes, 6, 2);
    assert_eq!(batch.outcome, [PlaneOutcome::Ok, PlaneOutcome::NonFinite]);
    ring.check(&a, (-batch.pf[0]).into(), |i, j| {
        planes[perm[i] + 6 * perm[j]].into()
    });
    let expected = 2_f64.powi(-24);
    assert!((batch.pf[1] - expected).abs() <= 4. * f64::EPSILON * expected);
    assert!(planes[36..].iter().all(|&x| x == 0.));
}

#[test]
fn a_false_nonzero_in_both_triangles_cannot_hide_a_recovered_cofactor() {
    for (perm, powers) in [
        ([2, 6, 0, 1, 4, 3, 7, 5], [-511, 750, -1000, -275]),
        ([1, 7, 0, 2, 5, 4, 6, 3], [-275, 800, -275, 0]),
    ] {
        let [h, f, t, z] = powers.map(|e| 2_f64.powi(e));
        let a = permuted_tail(perm, [h, f, t, z], t, 0.);
        let check = |inverse: &dyn Fn(usize, usize) -> C| {
            // The first solve lost B12. It also left opposite nonzero
            // entries where B37 vanishes by cancellation or B27 rounds
            // to zero. In the second case B27 is three subnormal quanta.
            let get = |i: usize, j: usize| inverse(perm[i], perm[j]);
            for (i, j) in [(1, 2), (2, 1)] {
                let sign = if i == 1 { 1. } else { -1. };
                assert!((get(i, j) * f - sign * 3.).norm() <= 16. * f64::EPSILON);
            }
            let quantum = f64::from_bits(1);
            assert!(get(3, 7).norm() < quantum);
            let want = -6. * t / (f * z);
            assert!((get(2, 7) / quantum - want / quantum).norm() <= 0.5);
        };
        let mut plane = a;
        let batch = pfaffian_inverse_in_place(&mut plane, 8, 1);
        assert_eq!(batch.outcome, [PlaneOutcome::Ok]);
        check(&|i, j| plane[i + 8 * j].into());

        // Multiplying site 0 by i rotates one of the two proportional
        // rows. The checked cofactors do not touch this site.
        let mut m = SlaterMatrixData::zeros(1, 4, 4, false);
        for (k, &x) in a.iter().enumerate() {
            let phase = if k % 8 == perm[0] || k / 8 == perm[0] {
                C::I
            } else {
                C::ONE
            };
            m.slater_elm.qp_slice_mut(0)[k] = phase * x;
        }
        let pool = ThreadedPfaPackWorkspace::new(8, 1);
        calc_m_all_fsz_complex(
            &[0, 1, 2, 3, 0, 1, 2, 3],
            &[0, 0, 0, 0, 1, 1, 1, 1],
            &m.slater_elm,
            &mut m.inv_m,
            &mut m.pf_m,
            0,
            1,
            4,
            4,
            &pool,
        )
        .unwrap();
        check(&|i, j| -m.inv_m.get(0, i, j));
    }
}
