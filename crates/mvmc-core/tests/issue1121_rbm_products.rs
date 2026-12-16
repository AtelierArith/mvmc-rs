//! Serial C v1.5.0 log ratios, including generic zero fields at the block boundary.
use mvmc_core::{
    sampling::rbm::{log_rbm_ratio, RbmConfig},
    threading,
};
use mvmc_expert_parsers::{ChargeRBMPhysLayerTerm, ExpertModeData};
use num_complex::Complex64;
use std::process::Command;

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical;

#[test]
fn rbm_products_match_serial_c() {
    if std::env::var_os("MVMC_RBM_1121_CHILD").is_none() {
        for workers in ["1", "4"] {
            let status = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "rbm_products_match_serial_c", "--nocapture"])
                .env("MVMC_RBM_1121_CHILD", "1")
                .env("MVMC_RS_INNER_THREADS", workers)
                .env("MVMC_RS_INNER_THRESHOLD", "1")
                .status()
                .unwrap();
            assert!(status.success(), "{workers} workers");
        }
        return;
    }
    threading::install(|| {
        let observer = threading::start_observation();
        for line in include_str!("../../../tests/fixtures/rbm_1121/log_ratio.tsv")
            .lines()
            .skip(1)
        {
            let fields: Vec<_> = line.split_whitespace().collect();
            let name = fields[0];
            let mapped: usize = fields[1].parse().unwrap();
            let number = |i: usize| fields[i].parse::<f64>().unwrap();
            let low = Complex64::new(number(4), 0.0);
            let high = Complex64::new(number(5), number(6));
            let mut data = ExpertModeData::default();
            data.modpara.nneuron_charge = mapped as i64;
            data.modpara.nneuron = fields[2].parse().unwrap();
            data.modpara.nblock_size_rbm_ratio = fields[3].parse().unwrap();
            data.rbm_section_widths[0] = 1;
            data.charge_rbm_phys_layer_terms
                .push(ChargeRBMPhysLayerTerm {
                    site: 0,
                    idx: 0,
                    value: Complex64::new(number(7), number(8)),
                    is_complex: number(8) != 0.0,
                });
            let mut new = vec![Complex64::ONE];
            let mut old = vec![Complex64::ZERO];
            for h in 0..mapped {
                let (a, b) = if h % 16 < 8 { (low, high) } else { (high, low) };
                new.push(a);
                old.push(b);
            }
            let check = |data: &ExpertModeData| {
                let actual = log_rbm_ratio(&new, &old, &RbmConfig::from(data));
                // GCC vs compiler-rt differs by <5e-16 on phase. Allow libm
                // variation below the 2.12e-14 grouped/scalar separation.
                numerical::assert_close(actual.re, number(9), 8e-15, 2e-15, name);
                numerical::assert_close(actual.im, number(10), 8e-15, 2e-15, name);
            };
            check(&data);
            if name == "padded" {
                // More complete zero-only blocks leave the last occupied block intact.
                data.modpara.nneuron = i64::from(i32::MAX) - 513;
                check(&data);
            }
        }
        let observed = observer.finish();
        if threading::inner_thread_config().threads > 1 {
            assert!(observed.parallel_calls > 0, "{observed:?}");
        } else {
            assert_eq!(observed.parallel_calls, 0);
        }
    });
}
