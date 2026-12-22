//! A callback may be installed on just one rank. Check the parts of the
//! distributed schedule it can change before entering the next collective.
use mvmc_expert_parsers::ExpertModeData;

/// Capture once just before the first callback, after normalizing the flags
/// and QP weight buffers. Copy only the component mask and the LocSpin table
/// among variable-size inputs.
pub(super) fn guard(
    data: &ExpertModeData,
) -> impl Fn(&ExpertModeData) -> Result<(), String> + 'static {
    let flags = data.optimization_flags.clone();
    let locspin = data.locspin_terms.clone();
    let controls = distributed_controls(data);
    let layout = component_layout(data);
    move |data: &ExpertModeData| {
        if flags != data.optimization_flags {
            return Err("distributed optimization callback changed optimization_flags".into());
        }
        // NLocalSpin alone does not identify which hopping proposals a
        // shared chain rejects before entering a comm1 overlap reduction.
        if locspin != data.locspin_terms {
            return Err("distributed optimization callback changed LocSpin sites".into());
        }
        if controls != distributed_controls(data) {
            return Err("distributed optimization callback changed sampling or SR controls".into());
        }
        if layout != component_layout(data) {
            return Err(
                "distributed optimization callback changed variational component layout".into(),
            );
        }
        Ok(())
    }
}

// Step and averaging-window counts are already frozen by vmc_para_opt.
// Solver selection, active-set cuts, CG stopping and fallback decisions can
// all change which ranks broadcast a product and how many times they do so.
fn distributed_controls(data: &ExpertModeData) -> impl Eq + 'static {
    let p = &data.modpara;
    (
        (
            p.nsrcg,
            p.nstore_o,
            p.sr_flag,
            p.nsr_opt_fix_smp,
            p.nsr_opt_cg_max_iter,
            p.use_diag_scale,
            p.rescale_smat,
            p.nsrcg_abort_on_fail,
            p.nsrcg_fallback,
        ),
        // Compare configuration changes exactly, including unchanged NaN inputs.
        [
            p.dsr_opt_red_cut,
            p.dsr_opt_sta_del,
            p.dsr_opt_step_dt,
            p.dsr_opt_cg_tol,
            p.lanczos_guide_eps,
        ]
        .map(f64::to_bits),
        (
            p.vmc_calc_mode,
            p.grand_canonical,
            p.nelec,
            p.nsite,
            p.nlocspin,
            p.two_sz,
            p.nsplit_size,
            p.nvmc_sample,
            p.nvmc_warmup,
            p.nvmc_interval,
            p.nex_update_path,
        ),
        (
            p.gc_init_nelec,
            p.ncond,
            p.reweight,
            p.nblock_size_rbm_ratio,
            data.update_weights.map(|weights| weights.map(f64::to_bits)),
        ),
        (p.nsp_gauss_leg, p.nsp_stot, p.nmp_trans),
    )
}

// Compare each block, even when two changes cancel in the total width.
// Never sum user-edited declarations here: they may themselves overflow.
fn component_layout(data: &ExpertModeData) -> impl Eq + 'static {
    (
        (
            data.n_gutzwiller_idx,
            data.gutzwiller_terms.len(),
            data.n_jastrow_idx,
            data.jastrow_terms.len(),
            data.spinjastrow_params.len(),
            data.doublon_holon_2site_indices.len(),
            data.doublon_holon_2site_params.len(),
            data.doublon_holon_4site_indices.len(),
            data.doublon_holon_4site_params.len(),
        ),
        (
            data.rbm_section_sizes(),
            data.rbm_params.len(),
            data.modpara.nneuron,
            data.modpara.nneuron_general,
            data.modpara.nneuron_charge,
            data.modpara.nneuron_spin,
        ),
        data.backflow
            .as_ref()
            .map(|bf| (bf.n_range_idx, bf.params.len())),
        (
            data.modpara.n_orbital_idx,
            data.slater_params.len(),
            data.i_flg_orbital_anti_parallel,
            data.i_flg_orbital_parallel,
            data.i_flg_orbital_general,
            data.n_orbital_anti_parallel,
        ),
        (
            data.n_qp_trans,
            data.n_qp_opt_trans,
            data.count_opt_trans_parameters(),
            data.para_qp_trans.len(),
            data.para_qp_opt_trans.len(),
        ),
        data.qp_weights.as_ref().map(|weights| {
            [
                weights.qp_full_weight.len(),
                weights.qp_fix_weight.len(),
                weights.spgl_cos.len(),
                weights.spgl_sin.len(),
                weights.spgl_cos_sin.len(),
                weights.spgl_cos_cos.len(),
                weights.spgl_sin_sin.len(),
            ]
        }),
    )
}
