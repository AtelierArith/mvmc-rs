//! Bounded Krylov sums and exact GC refinement use the same signed terms.
use super::*;
use mvmc_expert_parsers::{CoulombIntraTerm, HundTerm, Spin, TransferTerm};

fn one_site(up: f64, down: f64, intra: f64) -> (ExpertModeData, VmcOptimizationState) {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 1;
    data.modpara.grand_canonical = true;
    data.modpara.nmp_trans = 1;
    data.modpara.nsp_gauss_leg = 1;
    data.para_qp_trans = vec![C::ONE];
    data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::filled(1, 0));
    data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(1, 1));
    crate::qp::init_qp_weight(&mut data);
    for (spin, value) in [(Spin::Up, up), (Spin::Down, down)] {
        data.transfer_terms.push(TransferTerm {
            site1: 0,
            spin1: spin,
            site2: 0,
            spin2: spin,
            value: value.into(),
        });
    }
    data.coulomb_intra_terms.push(CoulombIntraTerm {
        site: 0,
        value: intra,
    });
    let mut state = VmcOptimizationState::zeros(1, 1, 0, 1, 1, 1, true, false);
    state.slater_matrix.slater_elm.set(0, 0, 1, C::ONE);
    state.slater_matrix.slater_elm.set(0, 1, 0, -C::ONE);
    (data, state)
}

#[test]
fn stabilized_gc_diagonal_compensates_transfers_and_hund_before_scaling() {
    let big = (1u64 << 54) as f64;
    for intra in [1., 0.] {
        let (mut data, state) = one_site(big, big, intra);
        data.hund_terms.push(HundTerm {
            site1: 0,
            site2: 0,
            value: -big,
        });
        let mut rows = Vec::new();
        visit_stabilized_rows(&data, &state, [vec![], vec![0, 1]], |_, _, row| {
            rows.push(row)
        })
        .unwrap();
        assert!(rows[0].is_empty());
        if intra == 0. {
            assert!(rows[1].is_empty());
        } else {
            assert_eq!(rows[1].len(), 1);
            assert_eq!(rows[1][0].0, [0, 1]);
            assert!((rows[1][0].1 - C::ONE).norm() <= f64::EPSILON);
        }
    }
}

#[test]
fn stabilized_gc_diagonal_rejects_occupied_overflow_on_cpu_and_device_setup() {
    let (data, state) = one_site(f64::MAX, f64::MAX, f64::MAX);
    let model = grand(&data, &state).unwrap();
    assert!(model.evaluate(&[], 1).is_ok());
    assert!(model.evaluate(&[0, 1], 0).is_ok());
    // The ordered transfers overflow before the compensating intra term.
    let err = model.evaluate(&[0, 1], 1).err().unwrap();
    assert!(err.contains("nonfinite stabilized coupling sum"), "{err}");
    let setup = visit_stabilized_rows(&data, &state, [vec![0, 1]], |_, _, _| panic!());
    assert_eq!(setup.unwrap_err(), err);
}

#[cfg(feature = "gc-refinement")]
#[test]
fn stabilized_gc_refinement_keeps_sub_ulp_diagonal_until_exact_cancellation() {
    let tiny = 2f64.powi(-54);
    let (data, state) = one_site(-tiny, -tiny, 1.);
    let model = grand(&data, &state).unwrap();
    // On the pair H = 1 + 2^-53 rounds to 1. The exact proposal (1-H)Psi
    // has magnitude 2^-53, so a zero draw must still accept it.
    let coeff = [Amplitude::new(C::ONE, 0.), Amplitude::new(-C::ONE, 0.)];
    let (accept, amplitude, _) = refinement::decide(&model, &[], &[0, 1], &coeff, 0.).unwrap();
    assert!(accept);
    assert!((amplitude.log_abs() - (2. * tiny).ln()).abs() < 1e-13);
    assert!(
        !refinement::decide(&model, &[], &[0, 1], &coeff, 2f64.powi(-106))
            .unwrap()
            .0
    );
}
