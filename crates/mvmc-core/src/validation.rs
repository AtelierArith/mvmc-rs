//! Runtime compatibility checks, separate from Expert-mode format parsing.
//!
//! Permanent restrictions follow Julia's `unsupported_inputs.jl`. Grouped
//! (`NSplitSize > 1`) restrictions exist only where mVMC C itself is undefined;
//! C is the authority for every other grouped combination.

use mvmc_expert_parsers::{ExpertModeData, ModParaParameters};

/// Runtime entry point whose grouped support rules are being checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeEntryPoint {
    /// Parameter optimization (`VMCParaOpt`).
    ParaOpt,
    /// Fixed-parameter physical-quantity calculation (`VMCPhysCal`).
    PhysCal,
}

/// Validate the combinations that depend on grouped execution.
///
/// Keep this separate from the reducer check: the input contract must be
/// rejected before initialization, while reducer availability is checked by
/// the caller that owns the communicator.
pub fn validate_grouped_runtime(
    data: &ExpertModeData,
    entry_point: RuntimeEntryPoint,
) -> Result<(), String> {
    if data.modpara.nsplit_size <= 1 {
        return Ok(());
    }

    // C defines every other grouped combination (verified against native
    // MPI runs; see tests/fixtures/grouped_nsplit_349/README.md). SR-CG needs
    // stored O for all of a rank's samples, which C does not provide.
    if entry_point == RuntimeEntryPoint::ParaOpt && data.modpara.nsrcg != 0 {
        return Err(
            "NSplitSize > 1 with NSRCG != 0 is undefined in mVMC C: VMCMainCal writes \
             SROptO_Store at the global sample slot (vmccal.c:250,257) but reads it back from \
             column 0 with the local sample count (calculateOO_Store, vmccal.c:323-327), so ranks \
             after the first read unwritten malloc memory (setmemory.c:455-457); use NSRCG = 0"
                .into(),
        );
    }
    Ok(())
}

/// Validate a reducer before entering a path that may issue collectives.
pub fn validate_reducer_rank<R: crate::reducer::Reducer + ?Sized>(
    data: &ExpertModeData,
    reducer: &R,
) -> Result<(), String> {
    if data.modpara.nsplit_size > 1 && !reducer.supports_grouped_sampling() {
        return Err(
            "NSplitSize > 1 requires an MPI group communicator (C vmcmain.c:239-246 splits comm0)"
                .into(),
        );
    }
    let world_size = reducer.world_size();
    if world_size == 0 || reducer.rank() >= world_size {
        return Err(format!(
            "MPI rank {} is outside world size {}",
            reducer.rank(),
            world_size
        ));
    }
    Ok(())
}

/// Validate globally unsupported ModPara settings without mutating data.
pub fn validate_supported_modpara(p: &ModParaParameters) -> Result<(), String> {
    validate_modpara(p, false)
}

fn validate_modpara(p: &ModParaParameters, backflow: bool) -> Result<(), String> {
    // C's Expert manual requires one for no projection. Zero is not an
    // identity sector; reject it consistently before initialization or IO.
    if p.nmp_trans == 0 {
        return Err(
            "NMPTrans must be nonzero; use 1 for no translation projection (mVMC C contract)"
                .into(),
        );
    }
    if p.nsplit_size < 1 {
        return Err(format!("NSplitSize must be >= 1; got {}", p.nsplit_size));
    }
    mvmc_expert_parsers::parsers::modpara::validate_lanczos_keys(p)
        .map_err(|error| error.to_string())?;
    validate_ex_update_path(p.nex_update_path)?;
    if p.reweight == 1 && !backflow {
        return Err("reweight = 1 is not supported without BackFlow".into());
    }
    if !(0..=2).contains(&p.lanczos_mode) {
        return Err(format!(
            "NLanczosMode must be 0, 1, or 2; got {}",
            p.lanczos_mode
        ));
    }
    if p.lanczos_estimator_mode == 1 && p.lanczos_mode > 1 {
        return Err("NLanczosEstimatorMode=1 requires NLanczosMode=1".into());
    }
    if p.lanczos_guide_eps > 0.0 && (backflow || p.reweight != 0) {
        return Err("DLanczosGuideEps > 0 does not support BackFlow or reweight".into());
    }
    Ok(())
}

/// Reject the orbital/`2Sz` combinations that mVMC C rejects while reading ModPara.
///
/// C `ReadDefFileNInt` (readdef.c:689-701) requires general orbitals
/// (`OrbitalGeneral`, or `OrbitalAntiParallel` with `OrbitalParallel`) whenever
/// `2Sz != 0`. That includes the `-1` default of a ModPara file that omits `2Sz`
/// (readdef.c:2106). With general orbitals, `2Sz` must be even or `-1`
/// (not conserved).
pub fn validate_orbital_two_sz(data: &ExpertModeData) -> Result<(), String> {
    let two_sz = data.modpara.two_sz;
    if two_sz == 0 {
        return Ok(());
    }
    if data.i_flg_orbital_general != 1 {
        return Err(format!(
            "2Sz = {two_sz}{} requires OrbitalParallel or OrbitalGeneral files; normal orbitals \
             need 2Sz = 0 (mVMC C readdef.c:691-696)",
            if two_sz == -1 {
                " (the default when ModPara omits 2Sz)"
            } else {
                ""
            }
        ));
    }
    if two_sz % 2 != 0 && two_sz != -1 {
        return Err(format!(
            "2Sz = {two_sz} must be an even number (mVMC C readdef.c:697-699)"
        ));
    }
    Ok(())
}

/// Reject `NExUpdatePath` values outside the ported update paths 0-3.
///
/// mVMC `getUpdateType` (`vmcmake.c:797-826`) returns `NONE` for any value it does not
/// define and `readdef.c:714-724` checks `NExUpdatePath` only when local spins are
/// present, so C starts such a run, never proposes a move and saves the
/// initial configuration as every sample. That is a C defect, not an input
/// contract (#681). mVMC 1.4.0 assigns 4/5 to the t-J spin-hopping updates
/// and 6 to doublon-only pair hopping (upstream #94, #97, #98); those update
/// paths are not ported, so they are rejected with an explicit message.
pub fn validate_ex_update_path(path: i64) -> Result<(), String> {
    match path {
        0..=3 => Ok(()),
        4..=6 => Err(format!(
            "NExUpdatePath = {path} is not supported: the mVMC 1.4.0 {} update is not ported; \
             use 0, 1, 2 or 3 (the ported update paths)",
            if path == 6 {
                "doublon-only pair-hopping"
            } else {
                "t-J spin-hopping"
            }
        )),
        _ => Err(format!(
            "NExUpdatePath = {path} is not supported; use 0, 1, 2 or 3 (mVMC \
             getUpdateType has no move for other values, so the sampler would never move)"
        )),
    }
}

/// Reject the SR-CG storage combination that is undefined in C.
///
/// C selects the CG solver for any `NSRCG != 0` (vmcmain.c:463,487;
/// vmccal.c:591,602) but allocates `SROptO_Store` only when
/// `NSRCG == 1 || NStoreO != 0` (setmemory.c:428-452). mVMC 1.4.0 turns the file
/// value `NSRCG 2` into DiagScale CG with `NSRCG = 1` before allocation
/// (readdef.c:927-930, applied by the ModPara parser), so any other nonzero
/// `NSRCG` with `NStore == 0` leaves the CG solver without its O storage, which
/// is undefined behavior in C; Rust rejects it instead of imitating that.
pub fn validate_sr_storage_contract(p: &ModParaParameters) -> Result<(), String> {
    if p.nsrcg != 0 && p.nsrcg != 1 && p.nstore_o == 0 {
        return Err(format!(
            "NSRCG={} with NStore=0 is undefined in mVMC C: any nonzero NSRCG selects the CG solver, \
             but the SROptO storage it reads is allocated only when NSRCG == 1 or NStore != 0 \
             (setmemory.c); use NStore != 0, NSRCG = 1 or NSRCG = 2",
            p.nsrcg
        ));
    }
    Ok(())
}

/// Mode-independent namelist admission shared by optimization and PhysCal.
///
/// C readdef.c rejects unsupported sections and unknown keywords before
/// `NVMCCalMode` selects a calculation. `TwoBodyGEx` is read in every mode
/// and only consumed by PhysCal, so optimization accepts and ignores it.
fn validate_namelist_sections(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    if p.nelec <= 0 {
        return Err(format!("NElec must be positive, got {}", p.nelec));
    }
    let local = i128::from(p.nlocspin);
    let conduction = 2 * i128::from(p.nelec) - local;
    let capacity = 2 * (i128::from(p.nsite) - local);
    if conduction < 0 || conduction > capacity {
        return Err(format!(
            "conduction electron count {conduction} must be between 0 and 2*(Nsite-NLocalSpin) = {capacity}"
        ));
    }
    // The FSZ sampler starts at Sz=0 for the unconstrained sentinel -1.
    // Reject impossible fixed spin populations before initializing any rank.
    let sz = i128::from(p.two_sz / 2).abs();
    let pairs = i128::from(p.nelec);
    if data.i_flg_orbital_general != 0 && (sz > pairs || pairs + sz > i128::from(p.nsite)) {
        return Err(format!(
            "2Sz={} cannot fit Ne={} on {} sites",
            p.two_sz, p.nelec, p.nsite
        ));
    }
    mvmc_expert_parsers::validate_backflow(data)?;
    mvmc_expert_parsers::validate_update_weights(data)?;
    if data.backflow.is_some()
        && (data.slater_params.is_empty()
            || data
                .orbital_terms
                .iter()
                .any(|t| t.idx < 0 || t.idx as usize >= data.slater_params.len()))
    {
        return Err("BackFlow requires valid orbital coefficients".into());
    }
    if !data.n_body_g.is_empty() || !data.n_body_inter_all.is_empty() {
        let explicit_spins = p.grand_canonical || data.i_flg_orbital_general != 0;
        if (!data.n_body_inter_all.is_empty() || data.backflow.is_some())
            && (!crate::run::get_all_complex_flag(data)? || data.modpara.lanczos_mode != 0)
        {
            return Err(
                "NBodyInterAll and BackFlow NBodyG require complex parameters and NLanczosMode=0"
                    .into(),
            );
        }
        let ns = usize::try_from(data.modpara.nsite).map_err(|_| "invalid Nsite")?;
        for factors in data
            .n_body_g
            .iter()
            .chain(data.n_body_inter_all.iter().map(|(f, _)| f))
        {
            if factors.is_empty()
                || factors.iter().any(|&[i, s, j, t]| {
                    i >= ns || j >= ns || s > 1 || t > 1 || (!explicit_spins && s != t)
                })
            {
                return Err("invalid N-body factor site or spin for this orbital mode".into());
            }
        }
        if data.n_body_inter_all.iter().any(|(_, z)| !z.is_finite()) {
            return Err("nonfinite NBodyInterAll coefficient".into());
        }
    }
    if data.backflow.is_some()
        && data.modpara.lanczos_mode != 0
        && (data.modpara.lanczos_mode != 1
            || !data.pair_hop_terms.is_empty()
            || !data.exchange_terms.is_empty()
            || !data.inter_all_terms.is_empty())
    {
        return Err(
            "BackFlow Lanczos requires NLanczosMode=1 and only diagonal and Transfer terms".into(),
        );
    }
    for (kind, _) in &data.namelist {
        match kind.as_str() {
            "SpinJastrow" => {
                return Err("SpinJastrow inputs are not supported by Julia-mVMC; projection layout would be wrong".into());
            }
            // C reads TwoBodyGEx in every mode and only uses it for PhysCal.
            "AnomalousG" | "AnomalousTerm" if p.grand_canonical => {}
            "BF"
            | "BFRange"
            | "InUpdateWeight"
            | "NBodyG"
            | "NBodyInterAll"
            | "PairHop"
            | "InterAll"
            | "LsTrans"
            | "LsInterAll"
            | "DH2"
            | "DoublonHolon2Site"
            | "InDH2"
            | "DH4"
            | "DoublonHolon4Site"
            | "InDH4"
            | "OptTrans"
            | "InOptTrans"
            | "TwoBodyGEx"
            | "InGutzwiller"
            | "InJastrow"
            | "InOrbital"
            | "InOrbitalAntiParallel"
            | "InOrbitalParallel"
            | "InOrbitalGeneral"
            | "ModPara"
            | "LocSpin"
            | "Trans"
            | "CoulombIntra"
            | "CoulombInter"
            | "Hund"
            | "Exchange"
            | "Gutzwiller"
            | "Jastrow"
            | "Orbital"
            | "OrbitalAntiParallel"
            | "OrbitalParallel"
            | "OrbitalGeneral"
            | "OneBodyG"
            | "TwoBodyG"
            | "TransSym"
            | "QPTrans" => {}
            k if k.starts_with("ChargeRBM_")
                || k.starts_with("SpinRBM_")
                || k.starts_with("GeneralRBM_")
                || k.starts_with("InChargeRBM_")
                || k.starts_with("InSpinRBM_")
                || k.starts_with("InGeneralRBM_") => {}
            k => return Err(format!("unsupported namelist section {k}")),
        }
    }
    Ok(())
}

fn validate_inter_all(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    let has_interall = !data.inter_all_terms.is_empty()
        || data.namelist.iter().any(|(kind, _)| kind == "InterAll");
    if has_interall {
        for (index, term) in data.inter_all_terms.iter().enumerate() {
            // C GetInfoInterAll rejects invalid sites before execution.
            if [term.site0, term.site1, term.site2, term.site3]
                .iter()
                .any(|&site| site < 0 || site >= p.nsite)
            {
                return Err(format!(
                    "InterAll term {index}: site must be in 0..{}",
                    p.nsite
                ));
            }
            for (name, spin) in [
                ("spin0", term.spin0),
                ("spin1", term.spin1),
                ("spin2", term.spin2),
                ("spin3", term.spin3),
            ] {
                if !(0..=1).contains(&spin) {
                    return Err(format!(
                        "InterAll term {index}: {name} must be 0 or 1; got {spin}"
                    ));
                }
            }
            // C GetInfoInterAll requires each pair to conserve spin when
            // TwoSz is fixed. The normal Slater layout also requires this
            // when the input leaves TwoSz at its -1 default.
            if !p.grand_canonical
                && (data.i_flg_orbital_general == 0 || p.two_sz != -1)
                && (term.spin0 != term.spin1 || term.spin2 != term.spin3)
            {
                return Err(format!(
                    "InterAll term {index}: normal/fixed TwoSz mode requires spin-conserving pairs"
                ));
            }
        }
    }
    Ok(())
}

/// The real local-energy kernel cannot retain the imaginary contribution
/// to the second moment. Mirror C v1.5.0 readdef.c before sampling.
fn validate_hamiltonian_mode(data: &ExpertModeData) -> Result<(), String> {
    if crate::run::get_all_complex_flag(data)?
        || (data.backflow.is_some()
            && data.i_flg_orbital_general != 0
            && data.modpara.lanczos_mode == 0)
    {
        return Ok(());
    }
    for (name, index) in [
        (
            "Trans",
            data.transfer_terms
                .iter()
                .position(|term| term.value.im != 0.0),
        ),
        (
            "InterAll",
            data.inter_all_terms
                .iter()
                .position(|term| term.value.im != 0.0),
        ),
    ] {
        if let Some(row) = index {
            return Err(format!(
                "{name} row {row} has an imaginary coefficient. Use ComplexType 1 for the orbital."
            ));
        }
    }
    Ok(())
}

/// Validate parameter-optimization entry points before initialization or IO.
pub fn validate_para_opt(data: &ExpertModeData) -> Result<(), String> {
    if data.independent_lanczos() {
        return Err("LsTrans and LsInterAll require PhysCal".into());
    }
    crate::run::get_all_complex_flag(data)?;
    let p = &data.modpara;
    validate_modpara(p, data.backflow.is_some())?;
    validate_orbital_two_sz(data)?;
    validate_sr_storage_contract(p)?;
    validate_grouped_runtime(data, RuntimeEntryPoint::ParaOpt)?;
    if p.lanczos_mode > 0 {
        return Err(
            "NLanczosMode > 0 is not supported for parameter optimization; use PhysCal".into(),
        );
    }
    if p.vmc_calc_mode != 0 {
        return Err(format!(
            "NVMCCalMode={} cannot run parameter optimization; use fixed-parameter PhysCal",
            p.vmc_calc_mode
        ));
    }
    validate_inter_all(data)?;
    validate_hamiltonian_mode(data)?;
    validate_namelist_sections(data)?;
    if !data.input_errors.is_empty() {
        return Err(format!(
            "incomplete Expert input: {}",
            data.input_errors.join("; ")
        ));
    }
    // Avoid silently clamping malformed dimensions in the current runner.
    for (name, value) in [
        ("Nsite", p.nsite),
        ("NVMCWarmUp", p.nvmc_warmup),
        ("NSROptItrStep", p.nsr_opt_itr_step),
    ] {
        if value < 0 {
            return Err(format!("{name} must be nonnegative; got {value}"));
        }
    }
    for (name, value) in [
        ("NVMCSample", p.nvmc_sample),
        ("NVMCInterval", p.nvmc_interval),
    ] {
        if value <= 0 {
            return Err(format!("{name} must be positive; got {value}"));
        }
    }
    Ok(())
}

fn has_rbm(data: &ExpertModeData) -> bool {
    data.has_rbm_terms()
        || data.rbm_section_sizes().iter().any(|&n| n != 0)
        || data.namelist.iter().any(|(key, _)| {
            mvmc_expert_parsers::parsers::rbm::SECTION_NAMES
                .iter()
                .any(|name| name.eq_ignore_ascii_case(key))
        })
}

/// The model-dependent part of C 1.5.0 ValidateLanczos2Contract. ModPara
/// validation establishes that the update path is either electronic (0)
/// or pure localized spin (2).
fn validate_lanczos2_model(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    let pure_spin = p.nex_update_path == 2;
    if data.i_flg_orbital_general != 0 {
        return Err("NLanczosStep=2 does not support orbital-general (FSZ) mode".into());
    }
    if data.backflow.is_some() {
        return Err("NLanczosStep=2 does not support BackFlow".into());
    }
    if has_rbm(data) {
        return Err("NLanczosStep=2 does not support RBM".into());
    }
    if pure_spin {
        if !(1..=i64::from(i32::MAX / 2)).contains(&p.nelec)
            || p.nlocspin != p.nsite
            || p.nlocspin != 2 * p.nelec
        {
            return Err(
                "NLanczosStep=2 with NExUpdatePath=2 requires NLocalSpin=Nsite=2*Ne".into(),
            );
        }
        if !data.transfer_terms.is_empty() {
            return Err("NLanczosStep=2 pure-spin mode requires NTransfer=0".into());
        }
    }
    for (present, name) in [
        (!data.pair_hop_terms.is_empty(), "PairHopping"),
        (!pure_spin && !data.exchange_terms.is_empty(), "Exchange"),
        (!data.inter_all_terms.is_empty(), "InterAll"),
        (!data.n_body_inter_all.is_empty(), "NBodyInterAll"),
        (!data.n_body_g.is_empty(), "NBodyG"),
    ] {
        if present {
            return Err(format!("NLanczosStep=2 does not support {name}"));
        }
    }
    if data
        .transfer_terms
        .iter()
        .any(|term| term.spin1 != term.spin2)
    {
        return Err("NLanczosStep=2 supports only spin-conserving Transfer terms".into());
    }
    // C computes NQPFull = NSPGaussLeg * abs(NMPTrans) * NQPOptTrans.
    // Checking each factor for unity avoids overflow and preserves AP signs.
    if pure_spin
        && (p.nsp_gauss_leg != 1 || p.nmp_trans.unsigned_abs() != 1 || data.n_qp_opt_trans != 1)
    {
        return Err("NLanczosStep=2 pure-spin mode currently requires NQPFull=1".into());
    }
    Ok(())
}

/// Validate PhysCal input combinations that are independent of the reducer.
pub fn validate_phys_cal(data: &ExpertModeData) -> Result<(), String> {
    let complex = crate::run::get_all_complex_flag(data)?;
    let p = &data.modpara;
    if !data.input_errors.is_empty() {
        return Err(format!(
            "incomplete Expert input: {}",
            data.input_errors.join("; ")
        ));
    }
    validate_modpara(p, data.backflow.is_some())?;
    if p.lanczos_guide_eps > 0.0 && (complex || data.i_flg_orbital_general != 0 || has_rbm(data)) {
        return Err("DLanczosGuideEps > 0 requires real normal orbitals without RBM".into());
    }
    let stabilized = p.lanczos_mode == 1 && p.lanczos_estimator_mode == 1;
    if stabilized && !data.green_two_ex_terms.is_empty() {
        return Err("stabilized Lanczos excludes TwoBodyGEx".into());
    }
    if data.independent_lanczos() {
        if !stabilized
            || p.lanczos_step != 1
            || p.vmc_calc_mode != 1
            || complex
            || p.grand_canonical
            || data.i_flg_orbital_general != 0
            || data.backflow.is_some()
            || has_rbm(data)
            || p.reweight != 0
            || p.nex_update_path != 0
            || !data.coulomb_intra_terms.is_empty()
            || !data.coulomb_inter_terms.is_empty()
            || !data.hund_terms.is_empty()
            || !data.exchange_terms.is_empty()
            || !data.pair_hop_terms.is_empty()
            || !data.green_one_terms.is_empty()
            || !data.green_two_terms.is_empty()
            || !data.n_body_g.is_empty()
            || !data.n_body_inter_all.is_empty()
            || (data.transfer_terms.is_empty() && data.inter_all_terms.is_empty())
            || (data.ls_transfer_terms.is_empty() && data.ls_inter_all_terms.is_empty())
            || data
                .ls_transfer_terms
                .iter()
                .any(|t| t.spin1 != t.spin2 || t.value.im != 0. || !t.value.is_finite())
            || data
                .ls_inter_all_terms
                .iter()
                .any(|t| t.value.im != 0. || !t.value.is_finite())
        {
            return Err("LsTrans/LsInterAll require first-step stabilized real PhysCal with nonempty spin-conserving Trans/InterAll operators and no Green functions".into());
        }
    } else if p.lanczos_step == 2 || (stabilized && !p.grand_canonical) {
        validate_lanczos2_model(data)?;
    }
    validate_namelist_sections(data)?;
    validate_orbital_two_sz(data)?;
    validate_inter_all(data)?;
    validate_hamiltonian_mode(data)?;
    validate_grouped_runtime(data, RuntimeEntryPoint::PhysCal)?;
    if p.lanczos_mode > 0 {
        if data.i_flg_orbital_general != 0 {
            // C 1.5.0 readdef.c:1463 and 1881. Both spin channels are explicit.
            if p.lanczos_mode != 1
                || p.vmc_calc_mode != 1
                || p.nsp_gauss_leg > 1
                || p.nex_update_path != 0
                || p.reweight != 0
                || has_rbm(data)
                || data.count_opt_trans_parameters() > 0
                || !data.pair_hop_terms.is_empty()
                || !data.exchange_terms.is_empty()
                || !data.inter_all_terms.is_empty()
                || !data.n_body_inter_all.is_empty()
            {
                return Err("FSZ/general orbitals require first-step Lanczos PhysCal mode 1, NSPGaussLeg <= 1, path 0, diagonal and Transfer terms without RBM, OptTrans or reweight (C 1.5.0 readdef.c:1881)".into());
            }
        } else if data
            .transfer_terms
            .iter()
            .any(|term| term.spin1 != term.spin2)
        {
            return Err("spin-changing Transfer is not implemented for Lanczos PhysCal".into());
        }
        if p.lanczos_mode > 1 && data.green_two_ex_terms.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for term in &data.green_one_terms {
                let key = (term.site1, term.spin1, term.site2, term.spin2);
                if !seen.insert(key) {
                    return Err(format!(
                        "NLanczosMode = 2 does not support duplicate OneBodyG entries without TwoBodyGEx; duplicate=({}, {}, {}, {})",
                        term.site1,
                        term.spin1.as_code(),
                        term.site2,
                        term.spin2.as_code()
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn mpi_requested(get: impl Fn(&str) -> Option<String>) -> bool {
    if get("JULIA_MVMC_MPI").is_some_and(|v| v == "1")
        || get("OMPI_COMM_WORLD_SIZE").is_some()
        || get("PMIX_RANK").is_some()
    {
        return true;
    }
    let pmi_size = get("PMI_SIZE").and_then(|v| v.parse::<i64>().ok());
    let slurm_tasks = ["SLURM_NTASKS", "SLURM_NPROCS"]
        .iter()
        .find_map(|key| get(key).and_then(|v| v.parse::<i64>().ok()));
    pmi_size.is_some_and(|n| n > 1 || slurm_tasks.is_some_and(|n| n > 1))
}

#[cfg(test)]
mod tests {
    use super::mpi_requested;

    #[test]
    fn kondo_particle_counts_must_fit_the_itinerant_sites() {
        let mut data = mvmc_expert_parsers::ExpertModeData::new();
        data.modpara.nsite = 8;
        data.modpara.nlocspin = 4;
        data.modpara.nmp_trans = 1;
        data.modpara.two_sz = 0;
        for ne in [0, 1, 7] {
            data.modpara.nelec = ne;
            for error in [
                super::validate_phys_cal(&data),
                super::validate_para_opt(&data),
            ] {
                let error = error.unwrap_err();
                assert!(
                    error.contains(if ne == 0 {
                        "NElec"
                    } else {
                        "conduction electron"
                    }),
                    "{error}"
                );
            }
        }
        for ne in [2, 6] {
            data.modpara.nelec = ne;
            super::validate_namelist_sections(&data).unwrap();
        }
        data.i_flg_orbital_general = 1;
        for sz in [-6, 6] {
            data.modpara.two_sz = sz;
            assert!(super::validate_namelist_sections(&data)
                .unwrap_err()
                .contains("2Sz"));
        }
    }

    #[test]
    fn real_wavefunction_rejects_imaginary_hamiltonian_terms_before_sampling() {
        use mvmc_expert_parsers::{ExpertModeData, InterAllTerm, Spin, TransferTerm};
        use num_complex::Complex64;
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nelec = 1;
        data.modpara.nmp_trans = 1;
        data.modpara.two_sz = 0;
        data.transfer_terms.push(TransferTerm {
            site1: 0,
            spin1: Spin::Up,
            site2: 1,
            spin2: Spin::Up,
            value: Complex64::I,
        });
        data.inter_all_terms.push(InterAllTerm {
            site0: 0,
            spin0: 0,
            site1: 1,
            spin1: 0,
            site2: 0,
            spin2: 1,
            site3: 1,
            spin3: 1,
            is_complex: true,
            value: Complex64::I,
        });
        for name in ["Trans row 0", "InterAll row 0"] {
            for result in [
                super::validate_para_opt(&data),
                super::validate_phys_cal(&data),
            ] {
                assert!(result.unwrap_err().contains(name));
            }
            data.transfer_terms.clear();
        }
        data.complex_flags = vec![1];
        super::validate_hamiltonian_mode(&data).unwrap();
    }

    #[test]
    fn grouped_matrix_rejects_only_the_c_undefined_sr_cg_combination() {
        use super::{validate_grouped_runtime, RuntimeEntryPoint};
        let mut data = mvmc_expert_parsers::ExpertModeData::new();
        data.modpara.nsplit_size = 2;
        data.modpara.nmp_trans = 1;
        data.modpara.nsrcg = 1; // SR controls do not affect PhysCal.
        validate_grouped_runtime(&data, RuntimeEntryPoint::PhysCal).unwrap();
        let error = validate_grouped_runtime(&data, RuntimeEntryPoint::ParaOpt).unwrap_err();
        assert!(error.contains("undefined in mVMC C"), "{error}");
        assert!(error.contains("vmccal.c"), "{error}");
        data.modpara.nsrcg = 0;
        // FSZ with multiple QP points, Lanczos and OptTrans are defined in C.
        data.i_flg_orbital_general = 1;
        data.modpara.lanczos_mode = 2;
        data.n_qp_opt_trans = 3;
        for (gauss, trans) in [(1, 1), (2, 1), (1, 2), (1, -2)] {
            data.modpara.nsp_gauss_leg = gauss;
            data.modpara.nmp_trans = trans;
            for entry in [RuntimeEntryPoint::ParaOpt, RuntimeEntryPoint::PhysCal] {
                validate_grouped_runtime(&data, entry).unwrap();
            }
        }
        data.modpara.nsplit_size = 1;
        data.modpara.nsrcg = 1;
        validate_grouped_runtime(&data, RuntimeEntryPoint::ParaOpt).unwrap();
    }

    #[test]
    fn parsed_and_programmatic_rbm_terms_pass_runtime_validation() {
        use mvmc_expert_parsers::{
            parse_expert_mode_files, types::GeneralRBMHiddenLayerTerm, ExpertModeData,
        };
        use num_complex::Complex64;
        let rows: Vec<_> = include_str!("../../../tests/fixtures/rbm/c_reader_contracts.txt")
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect();
        let directory =
            std::env::temp_dir().join(format!("mvmc-c-rbm-validation-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("modpara.def"),
            "--------------------\nModel_Parameters 0\n--------------------\nVMC_Cal_Parameters\n--------------------\nCDataFileHead zvo\nCParaFileHead zqp\n--------------------\nNsite 3\nNe 1\n2Sz 0\nNMPTrans 1\nNneuronCharge 2\nNneuronSpin 2\nNneuronGeneral 2\n",
        )
        .unwrap();
        for (section, name) in mvmc_expert_parsers::parsers::rbm::SECTION_NAMES
            .iter()
            .enumerate()
        {
            let record = rows
                .as_chunks::<4>()
                .0
                .iter()
                .find(|record| {
                    let h: Vec<_> = record[0].split_whitespace().collect();
                    h[1] == section.to_string()
                        && h[2] == "3"
                        && h[3] == "2"
                        && h[6] == "0"
                        && h[0].ends_with("_complete")
                })
                .unwrap();
            std::fs::write(directory.join("rbm.def"), record[1].replace('|', "\n")).unwrap();
            std::fs::write(
                directory.join("namelist.def"),
                format!("{name} rbm.def\nModPara modpara.def\n"),
            )
            .unwrap();
            let mut data = parse_expert_mode_files(directory.join("namelist.def")).unwrap();
            assert!(
                data.input_errors.is_empty(),
                "{name}: {:?}",
                data.input_errors
            );
            super::validate_para_opt(&data).unwrap();
            data.namelist.clear();
            super::validate_para_opt(&data).unwrap();
        }
        std::fs::remove_dir_all(directory).unwrap();
        // A programmatic mapping still signals term presence when no declared
        // array is reserved; this check does not establish C index safety.
        let mut data = ExpertModeData::new();
        data.modpara.nmp_trans = 1;
        // Normal orbitals need 2Sz = 0 (C readdef.c:691-696).
        data.modpara.two_sz = 0;
        data.general_rbm_hidden_layer_terms
            .push(GeneralRBMHiddenLayerTerm {
                site: 0,
                idx: i64::MAX,
                value: Complex64::new(0.0, 0.0),
                is_complex: false,
            });
        assert_eq!(data.count_rbm_parameters(), 0);
        super::validate_para_opt(&data).unwrap();
    }

    #[test]
    fn mpi_detection_matches_julia_launch_policy() {
        for (env, expected) in [
            (vec![], false),
            (vec![("PMI_RANK", "0"), ("PMI_SIZE", "1")], false),
            (vec![("SLURM_NTASKS", "4")], false),
            (vec![("PMI_SIZE", "1"), ("SLURM_NTASKS", "4")], true),
            (vec![("PMI_SIZE", "2")], true),
            (vec![("OMPI_COMM_WORLD_SIZE", "1")], true),
            (vec![("PMIX_RANK", "0")], true),
            (vec![("JULIA_MVMC_MPI", "1")], true),
        ] {
            assert_eq!(
                mpi_requested(|key| env
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| (*v).into())),
                expected,
                "{env:?}"
            );
        }
    }
}

#[cfg(test)]
mod lanczos_scope_tests {
    use super::validate_supported_modpara;

    fn modpara() -> mvmc_expert_parsers::ModParaParameters {
        let mut p = mvmc_expert_parsers::ExpertModeData::new().modpara;
        p.nmp_trans = 1;
        p
    }

    /// The near-zero guide and stabilized estimator are separate switches.
    #[test]
    fn first_step_accepts_separate_guide_and_stabilized_estimator() {
        assert!(validate_supported_modpara(&modpara()).is_ok());
        let mut p = modpara();
        p.lanczos_support_mode = 1;
        assert!(validate_supported_modpara(&p).is_ok());
        let mut p = modpara();
        p.lanczos_estimator_mode = 1;
        p.lanczos_mode = 1;
        validate_supported_modpara(&p).unwrap();
        p.lanczos_mode = 2;
        let error = validate_supported_modpara(&p).unwrap_err();
        assert!(
            error.contains("NLanczosEstimatorMode=1 requires"),
            "{error}"
        );
        let mut p = modpara();
        p.vmc_calc_mode = 1;
        p.lanczos_mode = 1;
        p.lanczos_guide_eps = 1e-6;
        validate_supported_modpara(&p).unwrap();
    }
}

#[cfg(test)]
mod nsrcg_contract_tests {
    use super::{validate_sr_storage_contract, validate_supported_modpara};

    fn modpara(nsrcg: i64, nstore: i64) -> mvmc_expert_parsers::ModParaParameters {
        let mut p = mvmc_expert_parsers::ExpertModeData::new().modpara;
        p.nmp_trans = 1;
        p.nsrcg = nsrcg;
        p.nstore_o = nstore;
        p
    }

    #[test]
    fn nonzero_nsrcg_is_accepted_when_c_allocates_o_storage() {
        for (cg, store) in [(0, 0), (0, 1), (1, 0), (1, 1), (3, 1), (-1, 1), (3, -1)] {
            let p = modpara(cg, store);
            assert_eq!(validate_supported_modpara(&p), Ok(()), "{cg},{store}");
            assert_eq!(validate_sr_storage_contract(&p), Ok(()), "{cg},{store}");
        }
    }

    #[test]
    fn reweight_one_is_rejected_and_other_values_leave_unit_weights() {
        // mVMC 1.4.0 reweights only for `reweight == 1` (vmccal.c:153); Rust
        // does not port it (#682).
        let mut p = modpara(0, 1);
        p.reweight = 1;
        let error = validate_supported_modpara(&p).unwrap_err();
        assert!(error.contains("reweight = 1 is not supported"), "{error}");
        for value in [0, 2, -1] {
            p.reweight = value;
            assert_eq!(validate_supported_modpara(&p), Ok(()), "{value}");
        }
    }

    #[test]
    fn cg_other_than_nsrcg_one_without_store_is_rejected_as_c_undefined() {
        // The parser has already turned the file value NSRCG 2 into NSRCG 1.
        for cg in [3, 100, -1] {
            let error = validate_sr_storage_contract(&modpara(cg, 0)).unwrap_err();
            assert!(error.contains("undefined in mVMC C"), "{error}");
            assert!(error.contains(&format!("NSRCG={cg}")), "{error}");
        }
    }
}
