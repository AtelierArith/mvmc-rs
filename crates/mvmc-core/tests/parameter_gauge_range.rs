//! Finite restart coefficients whose magnitude or common multiplier overflows (#1392).
use mvmc_core::{
    reducer::SingleProcessReducer,
    sync::{sync_modified_parameter, sync_modified_parameter_local},
    ExpertModeData,
};
use num_complex::Complex64 as C;

const LARGE: f64 = 3.0 / f64::MIN_POSITIVE;
const TINY: f64 = f64::MIN_POSITIVE / 16.0;

fn check(actual: &[C], expected: &[C]) {
    assert_eq!(actual.len(), expected.len());
    for (&got, &want) in actual.iter().zip(expected) {
        // The exceptional scale is a power of two. Allow for hypot, division,
        // multiplication and the rounded analytic unit vector at unit scale.
        let bound = 8.0 * f64::EPSILON * want.norm().max(1.0);
        assert!(
            (got - want).norm() <= bound,
            "got {got:?}, expected {want:?}"
        );
    }
}

#[test]
fn finite_large_and_tiny_complex_gauges_preserve_phase_and_relative_weights() {
    let u = std::f64::consts::FRAC_1_SQRT_2;
    for (s, t) in [(LARGE, TINY), (TINY, LARGE)] {
        let mut data = ExpertModeData::new();
        data.slater_params = vec![C::new(-s / 2.0, 0.0), C::new(s, -s), C::ZERO];
        data.opt_trans = vec![C::new(-t, t), C::ZERO, C::new(0.0, t / 2.0)];
        sync_modified_parameter(&mut data, &SingleProcessReducer);
        check(
            &data.slater_params,
            &[C::new(-2.0 * u, 0.0), C::new(4.0 * u, -4.0 * u), C::ZERO],
        );
        check(
            &data.opt_trans,
            &[C::new(-u, u), C::ZERO, C::new(0.0, u / 2.0)],
        );
    }
}

#[test]
fn tiny_real_gauges_normalize_without_forming_an_infinite_reciprocal() {
    for s in [f64::MIN_POSITIVE, TINY, f64::from_bits(1)] {
        let mut data = ExpertModeData::new();
        data.slater_params = vec![C::new(-s, 0.0), C::ZERO];
        data.opt_trans = vec![C::ZERO, C::new(s, 0.0)];
        sync_modified_parameter_local(&mut data, false);
        check(&data.slater_params, &[C::new(-4.0, 0.0), C::ZERO]);
        check(&data.opt_trans, &[C::ZERO, C::ONE]);
    }
}

#[test]
fn gc_preserves_extreme_slater_fugacity_and_normalizes_opt_trans_separately() {
    let mut data = ExpertModeData::new();
    data.modpara.grand_canonical = true;
    let slater = [C::new(LARGE, LARGE), C::new(-TINY, 0.0)];
    data.slater_params = slater.to_vec();
    data.opt_trans = vec![C::new(TINY, 0.0), C::new(0.0, -TINY / 2.0)];
    sync_modified_parameter_local(&mut data, true);
    // This is an untouched input, not an arithmetic result.
    assert_eq!(data.slater_params, slater);
    check(&data.opt_trans, &[C::ONE, C::new(0.0, -0.5)]);
}

#[test]
fn ordinary_zero_and_invalid_gauges_keep_their_existing_behavior() {
    let mut data = ExpertModeData::new();
    data.slater_params = vec![C::new(3.0, 4.0), C::new(0.0, -2.0)];
    data.opt_trans = vec![C::new(-4.0, 3.0)];
    sync_modified_parameter_local(&mut data, false);
    check(&data.slater_params, &[C::new(2.4, 3.2), C::new(0.0, -1.6)]);
    check(&data.opt_trans, &[C::new(-0.8, 0.6)]);
    data.slater_params.fill(C::ZERO);
    data.opt_trans.fill(C::ZERO);
    sync_modified_parameter_local(&mut data, false);
    assert_eq!(data.slater_params, [C::ZERO; 2]);
    assert_eq!(data.opt_trans, [C::ZERO]);
    for invalid in [f64::INFINITY, f64::NAN] {
        data.slater_params = vec![C::new(invalid, 0.0), C::ONE];
        data.opt_trans = data.slater_params.clone();
        sync_modified_parameter_local(&mut data, false);
        assert!(!data.slater_params[0].is_finite());
        assert!(!data.opt_trans[0].is_finite());
    }
}
