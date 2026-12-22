//! Stochastic Reconfiguration optimizer.
//!
//! Port target: `MVMCOptimizers.jl/src/stochastic_opt.jl`.
//!
//! The direct solver factors S with tenferro's Cholesky and solves with two triangular
//! solves (`tenferro::TenferroSr::cholesky_solve`), keeping C's DPOSV contract: a failed
//! factorization reports LAPACK's INFO and never substitutes. Diagonal stabilization is
//! applied during matrix construction, before factorisation.

pub mod accumulator;
pub mod cg;
pub mod observer;
pub mod tenferro;

use mvmc_expert_parsers::utils::parameter_init::n_slater;
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;

use crate::c_timer::CTimer;
use crate::output_files::SrInfoRow;
use crate::state::{SROptData, SrStorage, VmcOptimizationState};
use tenferro::RealView;

/// Select the actual component flag, as C's stcOptInit does. OptTrans weights
/// carry their own real-component flags (#676); no remapping happens here.
pub fn component_is_optimized(data: &ExpertModeData, component: usize) -> bool {
    data.optimization_flags.get(component).copied() == Some(1)
}

/// Apply one Stochastic Reconfiguration step in real mode.
///
/// Mirrors `stochastic_opt!` in upstream Julia for `all_complex = false`.
/// The complex branch lives in [`stochastic_opt_complex`] and shares
/// the same `S`-matrix / `g`-vector construction logic.
///
/// Returns `0` on success and `1` for incomplete moments, a failed solve or a
/// nonfinite update. Remeasure with direct SR after a sampled CG run to fill
/// the square OO matrix. The two spare workspace columns are optional.
pub fn stochastic_opt_real(data: &mut ExpertModeData, state: &mut VmcOptimizationState) -> i32 {
    stochastic_opt_real_timed(data, state, &mut CTimer::<false>::new())
}

/// Time the direct SR preprocessing, matrix construction, solve and parameter update.
pub fn stochastic_opt_real_timed<const TIMED: bool>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    timer: &mut CTimer<TIMED>,
) -> i32 {
    stochastic_opt_real_with_sr_info_timed(data, state, timer, &mut None)
}

/// Direct real SR that also reports the C `_SRinfo.dat` row (`stcopt.c:157`).
///
/// `sr_info` is set only when a system is solved (C reaches the print after the
/// solve, before the finite check), and is left untouched otherwise.
pub fn stochastic_opt_real_with_sr_info_timed<const TIMED: bool>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    timer: &mut CTimer<TIMED>,
    sr_info: &mut Option<SrInfoRow>,
) -> i32 {
    direct_step(data, state, timer, sr_info, SrMode::Real)
}

/// Complex-mode SR step. The `O† O` matrix lives in
/// `sr_opt_oo` with logical leading dimension `2 * sr_opt_size`; the
/// system is assembled from the real parts of both component derivatives.
/// Incomplete OO or HO storage returns `1` before any parameter update,
/// as in [`stochastic_opt_real`].
pub fn stochastic_opt_complex(data: &mut ExpertModeData, state: &mut VmcOptimizationState) -> i32 {
    stochastic_opt_complex_timed(data, state, &mut CTimer::<false>::new())
}

/// Time the direct SR preprocessing, matrix construction, solve and parameter update.
pub fn stochastic_opt_complex_timed<const TIMED: bool>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    timer: &mut CTimer<TIMED>,
) -> i32 {
    stochastic_opt_complex_with_sr_info_timed(data, state, timer, &mut None)
}

/// Direct complex SR that also reports the C `_SRinfo.dat` row (`stcopt.c:157`).
pub fn stochastic_opt_complex_with_sr_info_timed<const TIMED: bool>(
    data: &mut ExpertModeData,
    state: &mut VmcOptimizationState,
    timer: &mut CTimer<TIMED>,
    sr_info: &mut Option<SrInfoRow>,
) -> i32 {
    direct_step(data, state, timer, sr_info, SrMode::Complex)
}

/// Storage layout for direct and sampled SR moments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrMode {
    /// One derivative per real parameter.
    Real,
    /// Two derivatives per parameter, in real/imaginary order.
    Complex,
}

impl SrMode {
    fn width(self) -> usize {
        match self {
            Self::Real => 1,
            Self::Complex => 2,
        }
    }

    /// Index in the alternating real/imaginary parameter flags and direct SR report.
    fn component(self, index: usize) -> usize {
        match self {
            Self::Real => 2 * index,
            Self::Complex => index,
        }
    }

    /// The SR system uses only the real parts, including for complex moments.
    fn moments(self, sr: &SROptData) -> (RealView<'_>, RealView<'_>) {
        match self {
            Self::Real => (
                RealView::Real(&sr.sr_opt_oo_real),
                RealView::Real(&sr.sr_opt_ho_real),
            ),
            Self::Complex => (
                RealView::ReOfComplex(&sr.sr_opt_oo),
                RealView::ReOfComplex(&sr.sr_opt_ho),
            ),
        }
    }

    fn apply_update(self, data: &mut ExpertModeData, mapping: &[usize], solution: &[f64]) {
        let n_proj = data.projection_layout().n_proj;
        for (&index, &value) in mapping.iter().zip(solution) {
            let component = self.component(index);
            let (re, im) = if component.is_multiple_of(2) {
                (value, 0.0)
            } else {
                (0.0, value)
            };
            update_parameter_value(data, component / 2, re, im, n_proj);
        }
    }
}

/// C stcopt.c:97-126 and stcopt_cg_impl.c:145-176 (1.5.0). Both solvers
/// use the first variance to seed the extrema, even when that slot is fixed.
/// A NaN there disables the cut, whereas a later NaN changes neither extremum.
/// tenferro's min/max reductions propagate a NaN at any position.
fn select_components(
    data: &ExpertModeData,
    mode: SrMode,
    storage: SrStorage,
    diagonal: &[f64],
) -> (Vec<usize>, SrInfoRow) {
    let implicit_imag = mode == SrMode::Real && storage == SrStorage::Direct;
    let mut maximum = diagonal[0];
    let mut minimum = diagonal[0];
    let mut observe = |value| {
        if value > maximum {
            maximum = value;
        }
        if value < minimum {
            minimum = value;
        }
    };
    // Direct real SR interleaves zeros. Only the first can change an extremum.
    if implicit_imag {
        observe(0.0);
    }
    for &value in &diagonal[1..] {
        observe(value);
    }

    let threshold = maximum * data.modpara.dsr_opt_red_cut;
    let (mut opt_num, mut cut_num) = (0, 0);
    let mut active = |component, variance| {
        if !component_is_optimized(data, component) {
            opt_num += 1;
            false
        } else if variance < threshold {
            cut_num += 1;
            false
        } else {
            true
        }
    };
    let mut mapping = Vec::new();
    for (index, &variance) in diagonal.iter().enumerate() {
        let component = mode.component(index);
        if active(component, variance) {
            mapping.push(index);
        }
        if implicit_imag {
            // Count the imaginary flag and cut without adding an absent derivative.
            active(component + 1, 0.0);
        }
    }
    let info = SrInfoRow {
        n_para: (diagonal.len() / mode.width()) as i64,
        n_smat: mapping.len() as i64,
        opt_num,
        cut_num,
        s_diag_max: maximum,
        s_diag_min: minimum,
        r_max: 0.0,
        i_max: -1,
        cg_info: (storage == SrStorage::Sampled).then_some(0),
    };
    (mapping, info)
}

fn direct_step<const TIMED: bool>(
    data: &mut ExpertModeData,
    state: &VmcOptimizationState,
    timer: &mut CTimer<TIMED>,
    sr_info: &mut Option<SrInfoRow>,
    requested: SrMode,
) -> i32 {
    let n_para = data.count_variational_parameters();
    if n_para == 0 {
        observer::not_solved(data, requested, observer::NotSolvedReason::NoParameters);
        return 0;
    }
    // A real caller can also provide moments in the complex workspace.
    let mode = match requested {
        SrMode::Real if state.sr_opt.sr_opt_oo_real.is_empty() => SrMode::Complex,
        _ => requested,
    };
    let offset = mode.width();
    let Some(ld) = offset.checked_mul(state.sr_opt.sr_opt_size) else {
        return 1;
    };
    let (oo, ho) = mode.moments(&state.sr_opt);
    // A compact CG state only holds two columns. Reject missing cross
    // moments before the variance cut can silently hide them (#1410).
    if state.sr_opt.sr_opt_size <= n_para
        || ho.len() < ld
        || ld.checked_mul(ld).is_none_or(|size| oo.len() < size)
    {
        return 1;
    }
    data.ensure_optimization_flags(n_para);

    timer.start(50);
    // C stcopt.c:83 assigns one iteration to each stored component.
    let mut diagonal = vec![0.0; offset * n_para];
    crate::threading::for_each_mut(&mut diagonal, 3, |pi, variance| {
        let idx = pi + offset;
        *variance = oo.at(idx * ld + idx) - oo.at(idx).powi(2);
    });
    let (mapping, mut info) = select_components(data, mode, SrStorage::Direct, &diagonal);
    timer.stop(50);
    let n = mapping.len();
    if n == 0 {
        observer::not_solved(data, mode, observer::NotSolvedReason::NoActiveComponents);
        return 0;
    }

    timer.start(51);
    timer.start(56);
    let mut s = vec![0.0; n * n];
    let mut g = vec![0.0; n];
    tenferro::assemble_s_g(
        &tenferro::SrAssembleInput {
            oo,
            ho,
            map: &mapping,
            ld,
            offset,
            sta_del: data.modpara.dsr_opt_sta_del,
            step_dt: data.modpara.dsr_opt_step_dt,
        },
        &mut s,
        &mut g,
    );
    timer.stop(56);
    timer.start(57);
    let observation = observer::before_solve(data, &s, &g, &mapping, mode);
    let result = tenferro::shared().cholesky_solve(&mut s, &mut g, n);
    observer::after_solve(observation, &g, &result);
    timer.stop(57);
    timer.stop(51);
    if result.is_err() {
        return 1;
    }
    record_solution(&mut info, mode, &mapping, &g);
    *sr_info = Some(info);
    timer.start(52);
    mode.apply_update(data, &mapping, &g);
    timer.stop(52);
    0
}

/// C retains the first signed value of largest magnitude. Direct SR reports
/// alternating component indices, CG reports indices in its stored array.
fn record_solution(info: &mut SrInfoRow, mode: SrMode, mapping: &[usize], solution: &[f64]) {
    let mut imax = 0;
    for i in 1..solution.len() {
        if solution[imax].abs() < solution[i].abs() {
            imax = i;
        }
    }
    info.r_max = solution[imax];
    let index = mapping[imax];
    info.i_max = match info.cg_info {
        Some(_) => index as i64,
        None => mode.component(index) as i64,
    };
}

#[cfg(test)]
mod opttrans_tests {
    use super::*;

    #[test]
    fn opttrans_real_weight_components_are_optimized_and_projection_is_untouched() {
        let mut data = ExpertModeData::new();
        data.n_gutzwiller_idx = 3;
        data.opt_trans = vec![Complex64::new(0.5, 0.0), Complex64::new(0.75, 0.0)];
        data.optimization_flags = vec![0; 6];
        mvmc_expert_parsers::set_opt_trans_opt_flags(&mut data);
        // C's GetInfoOptTrans would set components 3 and 4 (#676).
        assert!((0..6).all(|component| !component_is_optimized(&data, component)));
        assert!(component_is_optimized(&data, 6));
        assert!(!component_is_optimized(&data, 7));
        assert!(component_is_optimized(&data, 8));
        assert!(!component_is_optimized(&data, 9));
    }
}

pub(crate) fn update_parameter_value(
    data: &mut ExpertModeData,
    para_idx: usize,
    delta_real: f64,
    delta_imag: f64,
    n_proj: usize,
) {
    let layout = data.projection_layout();
    let n_gutz = layout.n_gutzwiller;
    let delta = Complex64::new(delta_real, delta_imag);
    if para_idx < n_gutz {
        if let Some(term) = data.gutzwiller_terms.get_mut(para_idx) {
            term.value += delta;
        }
    } else if para_idx < layout.spinjastrow_offset {
        let jastrow_idx = para_idx - layout.jastrow_offset;
        if jastrow_idx < data.jastrow_terms.len() {
            data.jastrow_terms[jastrow_idx].value += delta;
        }
    } else if para_idx < layout.dh2_offset {
        data.spinjastrow_params[para_idx - layout.spinjastrow_offset] += delta;
    } else if para_idx < layout.dh4_offset {
        if let Some(value) = data
            .doublon_holon_2site_params
            .get_mut(para_idx - layout.dh2_offset)
        {
            *value += delta;
        }
    } else if para_idx < n_proj {
        if let Some(value) = data
            .doublon_holon_4site_params
            .get_mut(para_idx - layout.dh4_offset)
        {
            *value += delta;
        }
    } else if para_idx < n_proj + data.count_rbm_parameters() {
        let index = para_idx - n_proj;
        data.set_rbm_parameter(index, data.rbm_params[index] + delta);
    } else if para_idx < data.slater_offset() {
        let index = para_idx - n_proj - data.count_rbm_parameters();
        data.backflow.as_mut().unwrap().params[index] += delta;
    } else if para_idx < data.slater_offset() + n_slater(data) {
        let orbital_idx = para_idx - data.slater_offset();
        if let Some(value) = data.slater_params.get_mut(orbital_idx) {
            *value += delta;
        }
    } else {
        let offset = data.slater_offset() + n_slater(data);
        if let Some(value) = data.opt_trans.get_mut(para_idx - offset) {
            *value += delta;
            crate::qp::update_qp_weight_for(data);
        }
    }
}

#[cfg(test)]
mod original_parameter_delta_tests {
    use super::update_parameter_value;
    use crate::pack_parameters;
    use num_complex::Complex64;
    use std::path::Path;

    #[test]
    fn original_m0581_additive_helper_updates_first_and_last_parameters() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/original_heisenberg_parser_184/namelist.def");
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(path).unwrap();
        assert!(data.input_errors.is_empty(), "{:?}", data.input_errors);
        let n = data.count_variational_parameters();
        assert!(n > 1);
        let n_proj = data.projection_layout().n_proj;
        // Julia's original first/last ordinals (1,n) become Rust (0,n-1).
        // Invoke the actual SR additive helper, not get/set as a replacement.
        for index in [0, n - 1] {
            let before = pack_parameters(&data).unwrap()[index];
            // Original parsed first projection and last declared Slater are zero;
            // independent literal endpoint expectations supplement the original
            // before+delta assertion, without initialization or an RNG draw.
            assert_eq!(before, Complex64::new(0.0, 0.0));
            update_parameter_value(&mut data, index, 0.25, -0.5, n_proj);
            let after = pack_parameters(&data).unwrap()[index];
            assert_eq!(after, before + Complex64::new(0.25, -0.5));
            assert_eq!(after, Complex64::new(0.25, -0.5));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_expert_parsers::OrbitalTerm;

    #[test]
    fn real_info_counts_zero_imaginary_variances_and_keeps_first_maximum() {
        let mut data = ExpertModeData::new();
        data.modpara.dsr_opt_red_cut = 0.5;
        data.optimization_flags = vec![0, 1, 1, 0, 1, 1];
        let (mapping, mut row) =
            select_components(&data, SrMode::Real, SrStorage::Direct, &[2., 5., 5.]);
        assert_eq!(mapping, [1, 2]);
        record_solution(&mut row, SrMode::Real, &mapping, &[-3., 3.]);
        assert_eq!(
            (row.n_para, row.n_smat, row.opt_num, row.cut_num),
            (3, 2, 2, 2)
        );
        assert_eq!(row.i_max, 2);
        assert!((row.r_max + 3.).abs() <= f64::EPSILON);
        assert!(row.s_diag_min.abs() <= f64::EPSILON);
        assert!((row.s_diag_max - 5.).abs() <= f64::EPSILON);

        let (mapping, mut row) =
            select_components(&data, SrMode::Real, SrStorage::Sampled, &[2., 5., 5.]);
        assert_eq!(mapping, [1, 2]);
        record_solution(&mut row, SrMode::Real, &mapping, &[-3., 3.]);
        assert_eq!((row.n_smat, row.opt_num, row.cut_num), (2, 1, 0));
        assert_eq!(row.i_max, 1);
        assert!((row.r_max + 3.).abs() <= f64::EPSILON);
        assert!((row.s_diag_min - 2.).abs() <= f64::EPSILON);
    }

    #[test]
    fn variance_cut_and_diagnostics_follow_c_component_order() {
        let mut data = ExpertModeData::new();
        data.modpara.dsr_opt_red_cut = 0.5;
        for storage in [SrStorage::Direct, SrStorage::Sampled] {
            let (fixed, min) = match storage {
                SrStorage::Direct => (4, 0.),
                SrStorage::Sampled => (1, 0.125),
            };
            // A fixed first NaN keeps the threshold NaN, so even 1/8 survives.
            data.optimization_flags = vec![0, 0, 1, 0, 1, 0];
            let (real, row) =
                select_components(&data, SrMode::Real, storage, &[f64::NAN, 0.125, 1.]);
            assert_eq!(real, [1, 2]);
            assert_eq!((row.n_smat, row.opt_num, row.cut_num), (2, fixed, 0));
            assert!(row.s_diag_min.is_nan() && row.s_diag_max.is_nan());
            let (complex, row) = select_components(
                &data,
                SrMode::Complex,
                storage,
                &[f64::NAN, 0., 0.125, 0., 1., 0.],
            );
            assert_eq!(complex, [2, 4]);
            assert!(row.s_diag_min.is_nan() && row.s_diag_max.is_nan());
            assert_eq!((row.n_smat, row.opt_num, row.cut_num), (2, 4, 0));

            // A fixed maximum still sets the threshold. Equality survives.
            let (real, row) = select_components(&data, SrMode::Real, storage, &[2., 1., -1.]);
            assert_eq!(real, [1]);
            assert_eq!((row.n_smat, row.opt_num, row.cut_num), (1, fixed, 1));
            assert!((row.s_diag_min + 1.).abs() <= f64::EPSILON);
            assert!((row.s_diag_max - 2.).abs() <= f64::EPSILON);

            // A later fixed NaN leaves the extrema and threshold finite.
            data.optimization_flags = vec![1, 0, 1, 0, 0, 0];
            let (real, row) =
                select_components(&data, SrMode::Real, storage, &[1., 0.125, f64::NAN]);
            assert_eq!(real, [0]);
            assert_eq!((row.n_smat, row.opt_num, row.cut_num), (1, fixed, 1));
            assert!((row.s_diag_min - min).abs() <= f64::EPSILON);
            assert!((row.s_diag_max - 1.).abs() <= f64::EPSILON);
            data.optimization_flags[1] = 1;
            let (complex, row) = select_components(
                &data,
                SrMode::Complex,
                storage,
                &[1., 0.5, 0.125, -1., f64::NAN, 0.],
            );
            assert_eq!(complex, [0, 1]);
            assert_eq!((row.n_smat, row.opt_num, row.cut_num), (2, 3, 1));
            assert!((row.s_diag_min + 1.).abs() <= f64::EPSILON);
            assert!((row.s_diag_max - 1.).abs() <= f64::EPSILON);
        }
    }

    #[test]
    fn rbm_sr_updates_preserve_unmapped_declared_slots_and_following_slater_offset() {
        use mvmc_expert_parsers::ChargeRBMPhysLayerTerm;
        let mut data = ExpertModeData::new();
        data.n_gutzwiller_idx = 2;
        data.rbm_section_widths = [97, 5, 0, 0, 0, 0, 0, 0, 0];
        data.rbm_params = vec![Complex64::new(0.0, 0.0); 102];
        data.modpara.n_orbital_idx = 4;
        data.slater_params = vec![Complex64::new(0.0, 0.0); 4];
        data.charge_rbm_phys_layer_terms = [0, 2, 0]
            .into_iter()
            .enumerate()
            .map(|(site, idx)| ChargeRBMPhysLayerTerm {
                site: site as i64,
                idx,
                value: Complex64::new(0.0, 0.0),
                is_complex: true,
            })
            .collect();
        for index in [1, 96, 97, 101] {
            update_parameter_value(&mut data, 2 + index, 0.125, -0.25, 2);
            assert_eq!(data.rbm_params[index], Complex64::new(0.125, -0.25));
        }
        assert!(data
            .charge_rbm_phys_layer_terms
            .iter()
            .all(|term| term.value == Complex64::new(0.0, 0.0)));
        update_parameter_value(&mut data, 2, 0.5, -0.125, 2);
        assert_eq!(data.rbm_params[0], Complex64::new(0.5, -0.125));
        assert!(data
            .charge_rbm_phys_layer_terms
            .iter()
            .filter(|term| term.idx == 0)
            .all(|term| term.value == data.rbm_params[0]));
        update_parameter_value(&mut data, 104, 0.25, 0.5, 2);
        assert_eq!(data.slater_params[0], Complex64::new(0.25, 0.5));
        assert_eq!(data.rbm_params[101], Complex64::new(0.125, -0.25));
    }

    #[test]
    fn rbm_parameter_updates_hit_all_shared_rows_and_leave_slater_at_final_offset() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/rbm/namelist_tied.def");
        let mut data = crate::historical_orbital_model::historical_kernel_model(path).unwrap();
        let n_proj = data.projection_layout().n_proj;
        let n_rbm = data.count_rbm_parameters();
        update_parameter_value(&mut data, n_proj, 0.5, -0.25, n_proj);
        assert_eq!(
            data.charge_rbm_phys_layer_terms[0].value,
            Complex64::new(0.5, -0.25)
        );
        assert_eq!(
            data.charge_rbm_phys_layer_terms[1].value,
            Complex64::new(0.5, -0.25)
        );
        assert!(data
            .slater_params
            .iter()
            .all(|&v| v == Complex64::new(0.0, 0.0)));
        update_parameter_value(&mut data, n_proj + n_rbm + 1, -0.25, 0.5, n_proj);
        assert_eq!(
            data.slater_params[data.orbital_terms[1].idx as usize],
            Complex64::new(-0.25, 0.5)
        );
    }

    fn two_parameter_problem(complex: bool) -> (ExpertModeData, VmcOptimizationState) {
        let mut data = ExpertModeData::new();
        data.modpara.n_orbital_idx = 2;
        data.slater_params = vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)];
        data.modpara.dsr_opt_sta_del = 0.0;
        data.optimization_flags = vec![1, 0, 1, 0];
        data.orbital_terms = (0..2)
            .map(|idx| OrbitalTerm {
                site1: 0,
                site2: 0,
                idx,
                is_complex: complex,
                sign: 1,
            })
            .collect();
        let mut state = VmcOptimizationState::zeros(1, 1, 0, 2, 1, 1, complex, false);
        if complex {
            let lda = 6;
            state.sr_opt.sr_opt_oo[2 * lda + 2] = Complex64::new(1.0, 0.0);
            state.sr_opt.sr_opt_oo[4 * lda + 4] = Complex64::new(1.0, 0.0);
            state.sr_opt.sr_opt_ho[2] = Complex64::new(1.0, 0.0);
            state.sr_opt.sr_opt_ho[4] = Complex64::new(f64::NAN, 0.0);
        } else {
            state.sr_opt.sr_opt_oo_real[4] = 1.0;
            state.sr_opt.sr_opt_oo_real[8] = 1.0;
            state.sr_opt.sr_opt_ho_real[1] = 1.0;
            state.sr_opt.sr_opt_ho_real[2] = f64::NAN;
        }
        (data, state)
    }

    #[test]
    fn sr_updates_declared_unmapped_slots_and_shared_mappings_only_once() {
        for complex in [false, true] {
            let (mut data, mut state) = two_parameter_problem(complex);
            data.modpara.dsr_opt_step_dt = 0.125;
            data.orbital_terms.truncate(1);
            data.orbital_terms.push(data.orbital_terms[0]);
            if complex {
                state.sr_opt.sr_opt_ho[4] = Complex64::new(0.5, 0.0);
            } else {
                state.sr_opt.sr_opt_ho_real[2] = 0.5;
            }
            let mappings = data.orbital_terms.clone();
            let result = if complex {
                stochastic_opt_complex(&mut data, &mut state)
            } else {
                stochastic_opt_real(&mut data, &mut state)
            };
            assert_eq!(result, 0);
            assert_eq!(
                data.slater_params,
                [Complex64::new(1.75, 0.0), Complex64::new(2.875, 0.0)]
            );
            assert_eq!(data.orbital_terms, mappings);
        }
    }

    #[test]
    fn real_nonfinite_update_preserves_all_parameters() {
        let (mut data, mut state) = two_parameter_problem(false);
        let before = data.slater_params.clone();
        assert_eq!(stochastic_opt_real(&mut data, &mut state), 1);
        assert_eq!(data.slater_params, before);
    }

    #[test]
    fn complex_nonfinite_update_preserves_all_parameters() {
        let (mut data, mut state) = two_parameter_problem(true);
        let before = data.slater_params.clone();
        assert_eq!(stochastic_opt_complex(&mut data, &mut state), 1);
        assert_eq!(data.slater_params, before);
    }

    #[test]
    fn nonfinite_variance_is_solved_and_rejected_without_dropping_its_parameter() {
        for complex in [false, true] {
            let (mut data, mut state) = two_parameter_problem(complex);
            if complex {
                state.sr_opt.sr_opt_oo[2 * 6 + 2] = Complex64::new(f64::NAN, 0.0);
                state.sr_opt.sr_opt_ho[4] = Complex64::new(1.0, 0.0);
            } else {
                state.sr_opt.sr_opt_oo_real[4] = f64::NAN;
                state.sr_opt.sr_opt_ho_real[2] = 1.0;
            }
            let before = data.slater_params.clone();
            let solve = if complex {
                stochastic_opt_complex
            } else {
                stochastic_opt_real
            };
            assert_eq!(solve(&mut data, &mut state), 1);
            assert_eq!(data.slater_params, before);
        }
    }

    #[test]
    fn incomplete_flags_keep_missing_components_fixed() {
        for complex in [false, true] {
            let (mut data, mut state) = two_parameter_problem(complex);
            data.optimization_flags = vec![1, 0];
            let before = data.slater_params[data.orbital_terms[1].idx as usize];
            let solve = if complex {
                stochastic_opt_complex
            } else {
                stochastic_opt_real
            };
            assert_eq!(solve(&mut data, &mut state), 0);
            assert_eq!(
                data.slater_params[data.orbital_terms[1].idx as usize],
                before
            );
        }
    }

    #[test]
    fn fixed_correlations_remain_unchanged_across_sr_steps_and_sync() {
        use mvmc_expert_parsers::{GutzwillerTerm, JastrowTerm};
        let mut data = ExpertModeData::new();
        data.gutzwiller_terms.push(GutzwillerTerm {
            site: 0,
            value: Complex64::new(2.0, 0.3),
            is_complex: false,
        });
        data.jastrow_terms.push(JastrowTerm {
            site1: 0,
            site2: 1,
            value: Complex64::new(5.0, 0.2),
            is_complex: false,
        });
        data.optimization_flags = vec![0, 0, 1, 0];
        // Explicit step and shift: the C defaults are 0.02/0.02, not 0.01/0.
        data.modpara.dsr_opt_step_dt = 0.01;
        data.modpara.dsr_opt_sta_del = 0.0;
        let before_g = data.gutzwiller_terms.clone();
        let before_j = data.jastrow_terms[0].value;
        let mut state = VmcOptimizationState::zeros(2, 1, 2, 2, 1, 1, false, false);
        state.sr_opt.sr_opt_oo_real[4] = 1.0;
        state.sr_opt.sr_opt_oo_real[8] = 1.0;
        state.sr_opt.sr_opt_ho_real[1] = 10.0;
        state.sr_opt.sr_opt_ho_real[2] = 1.0;
        for _ in 0..3 {
            assert_eq!(stochastic_opt_real(&mut data, &mut state), 0);
            crate::sync::sync_modified_parameter(&mut data, &crate::SingleProcessReducer);
            assert_eq!(data.gutzwiller_terms, before_g);
            assert_eq!(data.jastrow_terms[0].value.im, before_j.im);
        }
        // Julia's identity covariance gives -2*dt*HO=-0.02 per step.
        let mut expected = before_j.re;
        for _ in 0..3 {
            expected += -0.02;
        }
        crate::numerical_comparison::assert_close(
            data.jastrow_terms[0].value.re,
            expected,
            16.0 * f64::EPSILON,
            16.0 * f64::EPSILON,
            "three identity-covariance updates",
        );
    }

    #[test]
    fn cholesky_solve_matches_direct_inverse() {
        // Symmetric positive-definite 2x2 matrix.
        let mut s = vec![4.0, 1.0, 1.0, 3.0]; // column-major
        let mut b = vec![5.0, 6.0];
        tenferro::shared()
            .cholesky_solve(&mut s, &mut b, 2)
            .unwrap();
        // A * x = [4 1; 1 3] * x = [5; 6] -> x = [9/11; 19/11].
        assert!((b[0] - 9.0 / 11.0).abs() < 1e-12);
        assert!((b[1] - 19.0 / 11.0).abs() < 1e-12);
    }

    #[test]
    fn non_positive_definite_factorization_preserves_nonzero_rhs() {
        // diag(1,-1): the second leading principal minor is not positive.
        // Independent DPOSV contract: INFO=2, with no substitution of b.
        let mut matrix = [1.0, 0.0, 0.0, -1.0];
        let mut rhs = [3.25_f64, -7.5_f64];
        let before = rhs.map(f64::to_bits);
        let result = tenferro::shared().cholesky_solve(&mut matrix, &mut rhs, 2);
        assert_eq!(result, Err(()));
        assert_eq!(rhs.map(f64::to_bits), before);
    }

    #[test]
    fn complex_indefinite_direct_sr_rejects_finite_bad_update() {
        // Independent symmetric system [[1,2],[2,1]], with eigenvalues 3,-1.
        // Historical Julia could substitute through the incomplete factor and
        // accept a finite but invalid update; C DPOSV stops with INFO=2.
        let mut data = ExpertModeData::new();
        data.modpara.n_orbital_idx = 2;
        data.modpara.dsr_opt_red_cut = 0.0;
        data.modpara.dsr_opt_sta_del = 0.0;
        data.modpara.dsr_opt_step_dt = 0.5;
        data.slater_params = vec![Complex64::new(3.0, 0.25); 2];
        data.optimization_flags = vec![1, 0, 1, 0];
        let before = data.slater_params.clone();
        let mut state = VmcOptimizationState::zeros(1, 1, 0, 2, 1, 2, true, false);
        let lda = 2 * state.sr_opt.sr_opt_size;
        for (row, col, value) in [(2, 2, 1.0), (2, 4, 2.0), (4, 2, 2.0), (4, 4, 1.0)] {
            state.sr_opt.sr_opt_oo[col * lda + row] = Complex64::new(value, 0.0);
        }
        state.sr_opt.sr_opt_ho[2] = Complex64::new(1.0, 0.0);
        state.sr_opt.sr_opt_ho[4] = Complex64::new(2.0, 0.0);
        let guard = observer::capture().unwrap();
        assert_eq!(stochastic_opt_complex(&mut data, &mut state), 1);
        assert_eq!(data.slater_params, before);
        let records = guard.finish();
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(record.matrix, [1.0, 2.0, 2.0, 1.0]);
        assert_eq!(record.rhs, [-1.0, -2.0]);
        assert_eq!(record.factor_info, Some(2));
        assert_eq!(record.solve_info, None);
        assert_eq!(record.status, Some(1));
        assert_eq!(
            record
                .increment
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            record.rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn singular_direct_sr_stops_before_substitution_and_parameter_mutation() {
        // Independent singular system: zero covariance and zero gradient.
        // DPOSV's positive POTRF INFO must bypass POTRS, not produce NaNs.
        for complex in [false, true] {
            let mut data = ExpertModeData::new();
            data.modpara.n_orbital_idx = 2;
            data.modpara.dsr_opt_red_cut = 0.0;
            data.slater_params = vec![Complex64::new(3.0, 0.0); 2];
            data.optimization_flags = vec![1, 0, 1, 0];
            let before = data.slater_params.clone();
            let mut state = VmcOptimizationState::zeros(1, 1, 0, 2, 1, 2, complex, false);
            let guard = observer::capture().unwrap();
            let status = if complex {
                stochastic_opt_complex(&mut data, &mut state)
            } else {
                stochastic_opt_real(&mut data, &mut state)
            };
            let records = guard.finish();
            assert_eq!(status, 1);
            assert_eq!(data.slater_params, before);
            assert_eq!(records.len(), 1);
            let record = &records[0];
            assert_eq!(record.dimension, 2);
            assert_eq!(record.factor_info, Some(1));
            assert_eq!(record.solve_info, None);
            assert_eq!(record.status, Some(1));
            assert_eq!(record.increment, record.rhs);
            assert!(record.increment.iter().all(|value| value.is_finite()));
        }
    }
}

#[cfg(test)]
mod negative_stepdt_tests;
