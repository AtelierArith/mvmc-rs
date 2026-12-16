//! C 1.5.0 RBMDiff with tied coefficients and permuted input rows.
use mvmc_core::sampling::{set_rbm_diff, RbmConfig};
use mvmc_expert_parsers::{
    ChargeRBMHiddenLayerTerm, ChargeRBMPhysHiddenTerm, ExpertModeData, GeneralRBMHiddenLayerTerm,
    GeneralRBMPhysHiddenTerm, SpinRBMHiddenLayerTerm, SpinRBMPhysHiddenTerm,
};
use num_complex::Complex64;

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical;

#[test]
fn tied_rbm_derivatives_follow_c_neuron_then_site_order() {
    let mut data = ExpertModeData::default();
    data.modpara.nsite = 4;
    data.rbm_section_widths = [1, 1, 1, 2, 2, 2, 2, 2, 3];
    let mut fields = vec![
        Complex64::new(2., 0.),
        Complex64::new(-1., 0.),
        Complex64::new(3., 0.),
    ];
    for i in 1..=3 {
        fields.extend([
            Complex64::new(30., 0.),
            Complex64::new(-30., 0.),
            Complex64::new(2f64.powi(-58), 0.),
            Complex64::new(0.25, i as f64 / 8.),
        ]);
    }
    let value = Complex64::ZERO;
    for site in [0, 2, 1, 3] {
        let idx = i64::from(site == 3);
        data.charge_rbm_hidden_layer_terms
            .push(ChargeRBMHiddenLayerTerm {
                site,
                idx,
                value,
                is_complex: true,
            });
        data.spin_rbm_hidden_layer_terms
            .push(SpinRBMHiddenLayerTerm {
                site,
                idx,
                value,
                is_complex: true,
            });
        data.general_rbm_hidden_layer_terms
            .push(GeneralRBMHiddenLayerTerm {
                site,
                idx,
                value,
                is_complex: true,
            });
    }
    // Site-major rows visit the tiny h=2 contribution before cancellation.
    for r in 0..8 {
        for h in 0..4 {
            if r < 4 {
                data.charge_rbm_phys_hidden_terms
                    .push(ChargeRBMPhysHiddenTerm {
                        site1: r,
                        site2: h,
                        idx: i64::from(h == 3 || r != if h == 2 { 0 } else { 3 }),
                        value,
                        is_complex: true,
                    });
                data.spin_rbm_phys_hidden_terms.push(SpinRBMPhysHiddenTerm {
                    site1: r,
                    site2: h,
                    idx: i64::from(h == 3 || r != if h == 2 { 1 } else { 2 }),
                    value,
                    is_complex: true,
                });
            }
            data.general_rbm_phys_hidden_terms
                .push(GeneralRBMPhysHiddenTerm {
                    site1: r % 4,
                    spin: r / 4,
                    site2: h,
                    idx: i64::from(h == 3 || r != if h == 2 { 4 } else { 5 + 2 * h }),
                    value,
                    is_complex: true,
                });
        }
    }
    let expected: Vec<f64> = include_str!("../../../tests/fixtures/rbm_1129/diff.tsv")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut out = [Complex64::ZERO; 32];
    for _ in 0..2 {
        set_rbm_diff(
            &mut out,
            &fields,
            &[1, 1, 0, 0, 1, 0, 1, 0],
            &RbmConfig::from(&data),
        );
        // Relative allowance for ctanh, absolute floor far below 2^-58.
        numerical::assert_values_close(
            out.iter().flat_map(|z| [z.re, z.im]),
            expected.iter().copied(),
            1e-30,
            16. * f64::EPSILON,
            "C RBMDiff",
        );
        out.fill(Complex64::ONE);
        data.charge_rbm_phys_hidden_terms.reverse();
        data.spin_rbm_phys_hidden_terms.reverse();
        data.general_rbm_phys_hidden_terms.reverse();
    }
}
