//! Issue #518 milestone 1: the tenferro measurement stage (local energy + Slater
//! derivative of one real, non-FSZ sample) against the C-order oracle.
//!
//! (a) On a representative small real non-FSZ Hubbard sample, the tenferro CPU stage
//!     agrees with the C-order kernels (`calculate_local_energy`, `slater_elm_diff`) within the documented reordering bound.
//! (b) Two-body Green terms are added after the tensor transfer energy with the C-order
//!     kernel, in C's order, so the stage keeps the same bound (issue #778).
//!
//! The stage is the only production measurement since #778, so every runner test against the
//! C fixtures exercises it end to end, including the complex normal QP contraction.

use std::path::{Path, PathBuf};

use mvmc_core::observables::{calculate_ip_real, calculate_local_energy, slater_elm_diff};
use mvmc_core::pfaffian::calc_m_all_real;
use mvmc_core::tenferro_measurement::{MeasurementInput, MeasurementOutput};
use mvmc_core::TenferroMeasurement;
use mvmc_core::{ExpertModeData, SlaterMatrixData, ThreadedPfaPackWorkspace, VmcOptimizationState};
use mvmc_expert_parsers::utils::qp_weight::init_qp_weight;
use mvmc_expert_parsers::PairHopTerm;
use num_complex::Complex64;

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A genuine measurement sample of the L16 Hubbard chain: opaque quantum-projection
/// weights from the input, a random skew-symmetric Slater matrix, and the Pfaffian and
/// inverse tables of a chosen half-filled configuration built by the production
/// `calc_m_all_real`.
struct Sample {
    data: ExpertModeData,
    state: VmcOptimizationState,
    ip: Complex64,
    ele_idx: Vec<i64>,
    ele_cfg: Vec<i64>,
    ele_num: Vec<i64>,
    n_slater: usize,
}

fn hubbard_sample() -> Sample {
    let namelist =
        repo_root().join("benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files(namelist).unwrap();
    init_qp_weight(&mut data);
    assert_eq!(data.i_flg_orbital_general, 0);
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    let n_size = 2 * n_elec;
    let n_2site = 2 * n_site;
    let n_sp = data.modpara.nsp_gauss_leg.max(1) as usize;
    let n_mp = data.modpara.nmp_trans.unsigned_abs() as usize;
    let n_opt = data.n_qp_opt_trans.max(1) as usize;
    let n_qp_full = n_sp * n_mp * n_opt;
    let n_slater = mvmc_expert_parsers::utils::parameter_init::n_slater(&data);

    // Random skew-symmetric Slater planes (values are irrelevant for kernel equivalence;
    // the tables are made consistent with `ele_idx` by `calc_m_all_real`).
    let mut matrix = SlaterMatrixData::zeros(n_qp_full, n_site, n_elec, false);
    let mut seed = 20_260_518_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    for qp in 0..n_qp_full {
        let plane = matrix.slater_elm_real.qp_slice_mut(qp);
        for i in 0..n_2site {
            for j in 0..i {
                let value = next();
                plane[i + n_2site * j] = value;
                plane[j + n_2site * i] = -value;
            }
        }
    }
    // Half filling: even sites for spin up, odd sites for spin down.
    let ele_idx: Vec<i64> = (0..n_size)
        .map(|slot| {
            let site = 2 * (slot % n_elec) + usize::from(slot >= n_elec);
            site as i64
        })
        .collect();
    let pool = ThreadedPfaPackWorkspace::new(n_size, 1);
    calc_m_all_real(
        &ele_idx,
        &matrix.slater_elm_real,
        &mut matrix.inv_m_real,
        &mut matrix.pf_m_real,
        0,
        n_qp_full,
        n_site,
        n_elec,
        &pool,
    )
    .unwrap();
    let ip = Complex64::new(
        calculate_ip_real(&matrix.pf_m_real, 0, n_qp_full, &data),
        0.0,
    );
    assert!(ip.re != 0.0, "the test sample must have a nonzero overlap");

    let mut ele_num = vec![0_i64; n_2site];
    let mut ele_cfg = vec![-1_i64; n_2site];
    for (slot, &site) in ele_idx.iter().enumerate() {
        let site_slot = site as usize + usize::from(slot >= n_elec) * n_site;
        ele_num[site_slot] = 1;
        ele_cfg[site_slot] = (slot % n_elec) as i64;
    }

    let n_proj = data.projection_layout().n_proj;
    let n_para = data.count_variational_parameters();
    let mut state =
        VmcOptimizationState::zeros(n_site, n_elec, n_proj, n_para, n_qp_full, 1, false, false);
    state.slater_matrix = matrix;
    Sample {
        data,
        state,
        ip,
        ele_idx,
        ele_cfg,
        ele_num,
        n_slater,
    }
}

fn measure_both(sample: &mut Sample) -> (MeasurementOutput, MeasurementOutput) {
    let slater_len = 2 * sample.n_slater;
    let mut timing = mvmc_core::c_timer::CTimer::<false>::new();
    let local_energy = calculate_local_energy(
        sample.ip,
        &sample.data,
        &mut sample.state,
        &sample.ele_idx,
        &sample.ele_cfg,
        &sample.ele_num,
        &[],
    );
    let mut slater_diff = vec![Complex64::new(0.0, 0.0); slater_len];
    // The C-order derivative reads the complex copies of the real tables.
    let matrix = &mut sample.state.slater_matrix;
    for (out, &value) in matrix.pf_m.iter_mut().zip(&matrix.pf_m_real) {
        *out = Complex64::new(value, 0.0);
    }
    for (out, &value) in matrix
        .inv_m
        .as_mut_slice()
        .iter_mut()
        .zip(matrix.inv_m_real.as_slice())
    {
        *out = Complex64::new(value, 0.0);
    }
    slater_elm_diff(
        &mut slater_diff,
        sample.ip,
        &sample.ele_idx,
        &sample.data,
        &sample.state,
    );
    let c_out = MeasurementOutput {
        local_energy,
        slater_diff,
    };
    let mut tenferro = TenferroMeasurement::new();
    let t_out = {
        let mut input = MeasurementInput {
            data: &sample.data,
            state: &mut sample.state,
            ip: sample.ip,
            ele_idx: &sample.ele_idx,
            ele_cfg: &sample.ele_cfg,
            ele_num: &sample.ele_num,
            ele_proj_cnt: &[],
            ele_spn: &[],
        };
        tenferro
            .measure_sample(&mut input, slater_len, &mut timing)
            .expect("the tenferro stage must run the sample")
    };
    (c_out, t_out)
}

/// Worst componentwise deviation: absolute, and normalized by the compared magnitude.
fn worst_complex(actual: &[Complex64], expected: &[Complex64]) -> (f64, f64, usize) {
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut at = 0;
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        for (x, y) in [(a.re, e.re), (a.im, e.im)] {
            let scale = x.abs().max(y.abs()).max(1e-300);
            let difference = (x - y).abs();
            if difference > worst_abs {
                worst_abs = difference;
                at = i;
            }
            worst_rel = worst_rel.max(difference / scale);
        }
    }
    (worst_abs, worst_rel, at)
}

#[test]
fn tenferro_measurement_matches_c_order_on_a_hubbard_sample() {
    let mut sample = hubbard_sample();
    let (c_out, t_out) = measure_both(&mut sample);
    // Energy: the transfer section re-associates only the electron-slot dot product of
    // each `new_ip` (n = 2*Ne entries) and the QP fold; the diagonal and the
    // term-ordered accumulation are identical host operations.
    let energy_scale = c_out.local_energy.re.abs().max(t_out.local_energy.re.abs());
    let energy_deviation =
        (c_out.local_energy.re - t_out.local_energy.re).abs() / energy_scale.max(1e-300);
    println!(
        "energy: c-order {:.17e}, tenferro {:.17e}, relative deviation {:.2e}",
        c_out.local_energy.re, t_out.local_energy.re, energy_deviation
    );
    numerical_comparison::assert_close(
        t_out.local_energy.re,
        c_out.local_energy.re,
        1e-13,
        1e-13,
        "tenferro local energy",
    );
    numerical_comparison::assert_close(
        t_out.local_energy.im,
        c_out.local_energy.im,
        0.0,
        0.0,
        "tenferro local energy imag",
    );

    // Slater derivative: the per-pair QP fold is re-associated into per-sector QP
    // reductions (at most n_qp = 8 weighted plane entries per reduction for this input),
    // so the deviation is bounded by the reordering error of two sums of at most
    // `n_qp * n_size^2` separately rounded products (see the module docs).
    assert_eq!(c_out.slater_diff.len(), t_out.slater_diff.len());
    let (worst_abs, worst_rel, at) = worst_complex(&t_out.slater_diff, &c_out.slater_diff);
    println!(
        "slater derivative: {} components, worst absolute deviation {:.3e} (scale-relative {:.2e}) at {at}",
        t_out.slater_diff.len(),
        worst_abs,
        worst_rel
    );
    numerical_comparison::assert_values_close(
        t_out.slater_diff.iter().flat_map(|z| [z.re, z.im]),
        c_out.slater_diff.iter().flat_map(|z| [z.re, z.im]),
        1e-13,
        1e-13,
        "tenferro Slater derivative",
    );
}

/// Two-body Green terms (here one PairHop term) are evaluated by the C-order kernel on the
/// same tables and added after the transfer energy, as `calculate_local_energy` does; only the
/// tensor transfer energy re-associates, so test (a)'s bounds apply unchanged.
#[test]
fn tenferro_measurement_adds_two_body_terms_in_c_order() {
    let mut sample = hubbard_sample();
    sample.data.pair_hop_terms.push(PairHopTerm {
        site1: 0,
        site2: 1,
        value: 0.5,
    });
    let (c_out, t_out) = measure_both(&mut sample);
    println!(
        "energy with PairHop: c-order {:.17e}, tenferro {:.17e}",
        c_out.local_energy.re, t_out.local_energy.re
    );
    numerical_comparison::assert_close(
        t_out.local_energy.re,
        c_out.local_energy.re,
        1e-13,
        1e-13,
        "tenferro local energy with PairHop",
    );
    numerical_comparison::assert_close(
        t_out.local_energy.im,
        c_out.local_energy.im,
        0.0,
        0.0,
        "tenferro local energy imag with PairHop",
    );
    numerical_comparison::assert_values_close(
        t_out.slater_diff.iter().flat_map(|z| [z.re, z.im]),
        c_out.slater_diff.iter().flat_map(|z| [z.re, z.im]),
        1e-13,
        1e-13,
        "tenferro Slater derivative with PairHop",
    );
}

// C 1.5.0 calham_real.c:93–147 keeps myEnergy across the Coulomb and
// Transfer loops. On this sample both density Green functions are one.
// (2^54 - 2^54) - 1 = -1, whereas a separate (-2^54 - 1) rounds to -2^54.
#[test]
fn real_transfers_continue_the_diagonal_fold() {
    use mvmc_core::threading;
    use mvmc_expert_parsers::{CoulombInterTerm, Spin, TransferTerm};

    if std::env::var_os("MVMC_TEST_TRANSFER_FOLD").is_none() {
        for workers in ["1", "4"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "real_transfers_continue_the_diagonal_fold",
                    "--nocapture",
                ])
                .env("MVMC_TEST_TRANSFER_FOLD", "1")
                .env("MVMC_RS_INNER_THREADS", workers)
                .env("MVMC_RS_INNER_THRESHOLD", "2")
                .status()
                .unwrap();
            assert!(status.success(), "{workers} workers");
        }
        return;
    }
    threading::install(|| {
        let mut sample = hubbard_sample();
        let large = (1_u64 << 54) as f64;
        sample.data.coulomb_intra_terms.clear();
        sample.data.coulomb_inter_terms = vec![CoulombInterTerm {
            site1: 0,
            site2: 1,
            value: large,
        }];
        sample.data.transfer_terms = [(0, large), (2, 1.0)]
            .map(|(site, value)| TransferTerm {
                site1: site,
                site2: site,
                spin1: Spin::Up,
                spin2: Spin::Up,
                value: Complex64::new(value, 0.0),
            })
            .to_vec();

        let observer = threading::start_observation();
        let (fast, tensor) = measure_both(&mut sample);
        // A density term needs no inverse table. Remove the real Pfaffians
        // to force the generic transfer loop on the same occupations.
        sample.state.slater_matrix.pf_m_real.clear();
        let generic = calculate_local_energy(
            sample.ip,
            &sample.data,
            &mut sample.state,
            &sample.ele_idx,
            &sample.ele_cfg,
            &sample.ele_num,
            &[],
        );
        let observed = observer.finish();
        if threading::inner_thread_config().threads > 1 {
            assert!(observed.parallel_term_items >= 4, "{observed:?}");
        } else {
            assert_eq!(observed.parallel_term_items, 0);
        }
        for (name, value) in [
            ("fast", fast.local_energy),
            ("tensor", tensor.local_energy),
            ("generic", generic),
        ] {
            // The ordered operations use exactly representable integers.
            numerical_comparison::assert_close(value.re, -1.0, f64::EPSILON, 0.0, name);
        }
    });
}
