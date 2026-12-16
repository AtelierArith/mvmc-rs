//! Weights of diagonal transitions in C's bounded Krylov engine.
use mvmc_core::lanczos::{visit_canonical_row, ClassicDiagonal, ClassicHamiltonian};
use mvmc_expert_parsers::{CoulombIntraTerm, ExpertModeData, Spin, TransferTerm};

#[test]
fn stabilized_diagonal_recovers_small_weight_or_exact_zero() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 2;
    data.modpara.nelec = 1;
    let big = (1u64 << 54) as f64;
    for (spin, value) in [(Spin::Up, -big), (Spin::Down, -1.)] {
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
        value: -big,
    });
    let occ = [1, 0, 1, 0];
    for (small, expected) in [(-1., 1.), (0., 0.)] {
        data.transfer_terms[1].value = small.into();
        let mut model = ClassicHamiltonian::new(&data).unwrap();
        model.swap_terms(&mut data);
        let weight = ClassicDiagonal::new(&data).evaluate(&occ).unwrap();
        // Only three signed dyadic coefficients contribute.
        assert!((weight - expected).abs() <= f64::EPSILON);
        assert_eq!(
            visit_canonical_row(&data, &[0, 2], false, |_, _| panic!()),
            0
        );
        model.swap_terms(&mut data);
    }
    // A well-formed model can still overflow on an occupied configuration.
    for t in &mut data.transfer_terms {
        t.value = (-f64::MAX).into();
    }
    ClassicHamiltonian::new(&data)
        .unwrap()
        .swap_terms(&mut data);
    let diag = ClassicDiagonal::new(&data);
    assert!(diag.evaluate(&occ).is_err());
    assert!(diag.evaluate(&[1, 0, 0, 1]).is_ok());
}
