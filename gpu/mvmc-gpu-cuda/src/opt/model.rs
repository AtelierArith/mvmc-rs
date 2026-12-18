//! Setup-only host model. No walker optimizer state is allocated here.
use mvmc_core::{ExpertInput, ExpertModeData};
use mvmc_expert_parsers::utils::{
    parameter_init::init_parameter, read_input_parameters::apply_input_parameters,
};
use std::path::Path;

use super::OptConfig;

#[derive(Clone)]
pub(super) struct Model {
    pub data: ExpertModeData,
    pub repair: mvmc_core::sampling::repair::RepairSettings,
    pub seed: u64,
    pub ns: usize,
    pub ne: usize,
    pub nq: usize,
    pub ng: usize,
    /// Combined charge and spin Jastrow count. Only charge participates in GJ shifts.
    pub nj: usize,
    pub ncharge: usize,
    /// DH2 / DH4 table counts (C NDoublonHolon2siteIdx / NDoublonHolon4siteIdx).
    pub n2: usize,
    pub n4: usize,
    /// All projection parameters: `ng + nj + 6*n2 + 10*n4`.
    pub nproj: usize,
    pub np: usize,
    /// Number of final steps retained for C restart statistics, zero for timed runs.
    pub restart_steps: usize,
    pub parameters: Vec<f64>,
    pub flags: Vec<i32>,
    /// C SetFlagShift: FlagShiftGJ, FlagShiftDH2, FlagShiftDH4.
    pub shift: bool,
    pub shift_dh2: bool,
    pub shift_dh4: bool,
    /// DH2 neighbors `[n2][nsite][2]`, then DH4 neighbors `[n4][nsite][4]`.
    pub dh: Vec<i32>,
    /// RBM coefficients (C `NRBM`), stored between projection and Slater.
    pub nrbm: usize,
    /// Device fields for mapped families in charge, spin, general order.
    pub nneuron: usize,
    /// Device RBM index tables (`resident_rbm.cuh`); empty without RBM.
    pub rbm: Vec<i32>,
    pub backflow: Vec<i32>,
    /// OptTrans sectors (C `NOptTrans`), the last parameter block (#674).
    pub nopt: usize,
    /// Fixed QP weights (C `QPFixWeight`, `NSPGaussLeg*NMPTrans`); empty
    /// without OptTrans, whose full weights never change.
    pub fix: Vec<f64>,
    pub gutz: Vec<i32>,
    /// Jastrow class at `row + ns*col` (`-1` = none).
    pub jast: Vec<i32>,
    pub weights: Vec<f64>,
    pub pa: Vec<i32>,
    pub pb: Vec<i32>,
    pub sa: Vec<i32>,
    pub sb: Vec<i32>,
    pub cs: Vec<f64>,
    pub cc: Vec<f64>,
    pub ss: Vec<f64>,
    pub columns: Vec<i32>,
    /// C Slater row, column, QP for every sparse parameter coefficient.
    pub coordinates: Vec<i32>,
    pub coefficients: Vec<f64>,
    /// Julia GPUOperator layout: (dest1,src1,spin1,dest2,src2,spin2,pairs).
    pub operators: Vec<i32>,
    pub nbody: Vec<i32>,
    pub energies: Vec<f64>,
    /// Julia `get_loc_spn_array`: 1 for a local-spin site (`spin_value == 1`).
    pub localspins: Vec<i32>,
    /// Julia GPU exchange probability: 0 / 0.5 / 1 for NExUpdatePath 0 / 1 / 2.
    pub exchange: f64,
    /// C 1.5.0 projected update path (4-6), or zero for ordinary sampling.
    pub projected_path: i32,
    /// Device storage is complex for BackFlow and complex inputs (#678): `parameters`, `weights` and `energies`
    /// hold interleaved (re, im) pairs and `flags` the `2*np` real/imaginary
    /// component flags (C `OptFlag`). Projection factors use the real parts.
    pub complex: bool,
    /// C AllComplexFlag, independent of the BackFlow storage format.
    input_complex: bool,
    /// General orbitals / FSZ (C `iFlgOrbitalGeneral`, #714). Walker slots
    /// hold `rs = site + spin*ns`; the Slater tables `pa`/`pb`/`sa`/`sb` cover
    /// the full `2ns x 2ns` orbital matrix; `operators` hold `rs` positions.
    pub fsz: bool,
    /// Up-spin labels of the FSZ initial configuration: C makeInitialSample_fsz
    /// gives `Ne + 2Sz/2` electrons spin up, `Ne` for `2Sz = -1`.
    pub nup: usize,
    /// `2Sz = -1`: hops may change the spin (C `makeCandidate_hopping_fsz`
    /// and `makeCandidate_LocalSpinFlip_conduction`).
    pub spin_free: bool,
    /// FSZ local-spin-flip probability of C getUpdateType (`vmcmake.c`):
    /// 0.5 for NExUpdatePath=2 with 2Sz=-1, 0.25 for NExUpdatePath=3.
    pub flip: f64,
    /// 0 for the ordinary tape, 1 for explicit weights, 2 with pair spin flips enabled.
    pub weighted_moves: i32,
}

/// Device optimization flags (0/1) and the C SetFlagShift predicates.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FlagContract {
    pub flags: Vec<i32>,
    pub shift: bool,
    pub shift_dh2: bool,
    pub shift_dh4: bool,
}

/// C OptFlag semantics for the resident model (#700). A component is
/// optimized only when its raw signed flag is exactly 1 (C stcopt.c:112,
/// stcopt_cg_impl.c:156-161; Rust `component_is_optimized`), so `0`, `2` and
/// `-1` are fixed, and a missing flag is fixed as in the CPU predicates.
/// OptFlag holds real and imaginary component flags; real mode uses the real
/// ones, complex mode all `2*np`. The shifts follow C SetFlagShift
/// (parameter.c:255-313) on the raw real flags, as the CPU
/// `sync_modified_parameter` applies it: GJ needs every Gutzwiller and
/// Jastrow flag equal to 1, DH2/DH4 every Gutzwiller and every DH component.
pub(super) fn flag_contract(
    raw: &[i64],
    np: usize,
    complex: bool,
    ng: usize,
    (nj, nspin): (usize, usize),
    n2: usize,
    n4: usize,
) -> FlagContract {
    let active = |k: usize| raw.get(k).copied() == Some(1);
    let flag = |k: usize| i32::from(active(k));
    let flags: Vec<i32> = if complex {
        (0..2 * np).map(flag).collect()
    } else {
        (0..np).map(|p| flag(2 * p)).collect()
    };
    let all = |range: std::ops::Range<usize>| range.into_iter().all(|p| active(2 * p));
    let gutz_free = ng > 0 && all(0..ng);
    let start2 = ng + nj + nspin;
    let start4 = start2 + 6 * n2;
    FlagContract {
        flags,
        shift: gutz_free && nj > 0 && all(ng..ng + nj),
        shift_dh2: gutz_free && n2 > 0 && all(start2..start4),
        shift_dh4: gutz_free && n4 > 0 && all(start4..start4 + 10 * n4),
    }
}

/// One operator of the device layout `(dest1, src1, spin1, dest2, src2, spin2,
/// pairs)` from `[dest1, s1, src1, t1, dest2, s2, src2, t2, pairs]`, i.e.
/// `c+_{dest1 s1} c_{src1 t1} c+_{dest2 s2} c_{src2 t2}` (one pair: the second
/// is unused). Normal walkers need spin-conserving pairs and keep site
/// indices with one spin per pair. FSZ walkers (#714) encode every position as
/// `rs = site + spin*ns`, so a pair may flip a spin (C `GreenFunc1_fsz2`,
/// `GreenFunc2_fsz2`); the spin fields are 0.
pub(super) fn encode_operator(fsz: bool, ns: usize, op: [i64; 9]) -> Result<[i32; 7], String> {
    let [d1, s1, a1, t1, d2, s2, a2, t2, pairs] = op;
    let used = if pairs == 2 { 8 } else { 4 };
    for k in (0..used).step_by(2) {
        if op[k] < 0 || op[k] >= ns as i64 || !(0..=1).contains(&op[k + 1]) {
            return Err("invalid GPU operator site/spin".into());
        }
    }
    let ns = ns as i64;
    let code = if fsz {
        let rs = |site: i64, spin: i64| site + spin * ns;
        let (b1, b2) = if pairs == 2 {
            (rs(d2, s2), rs(a2, t2))
        } else {
            (0, 0)
        };
        [rs(d1, s1), rs(a1, t1), 0, b1, b2, 0, pairs]
    } else {
        if s1 != t1 || (pairs == 2 && s2 != t2) {
            return Err("normal-orbital GPU operators require spin-conserving pairs".into());
        }
        if pairs == 2 {
            [d1, a1, s1, d2, a2, s2, pairs]
        } else {
            [d1, a1, s1, 0, 0, 0, pairs]
        }
    };
    Ok(code.map(|x| x as i32))
}

// The energy table starts with expanded density products. The remaining
// ordinary first-step actions use one or two spin-conserving pairs
// or a single FSZ Transfer with explicit source and destination spins.
pub(super) fn lanczos_actions(data: &ExpertModeData) -> usize {
    data.transfer_terms.len()
        + data.pair_hop_terms.len()
        + 2 * data.exchange_terms.len()
        + data.inter_all_terms.len()
}

impl Model {
    /// FP64 values per device scalar: 2 for complex mode (interleaved re, im).
    pub fn lanes(&self) -> usize {
        1 + usize::from(self.complex)
    }

    /// First electron slot whose Slater row carries the down-spin offset:
    /// `Ne` for normal walkers (spin-major slots), `2Ne` for FSZ walkers,
    /// whose slots already hold `rs`.
    pub fn split(&self) -> usize {
        if self.fsz {
            2 * self.ne
        } else {
            self.ne
        }
    }

    /// Real projection parameters, the sampler's table (C `creal(Proj)`).
    pub fn projection(&self) -> Vec<f64> {
        let lanes = self.lanes();
        (0..self.nproj)
            .map(|p| self.parameters[lanes * p])
            .collect()
    }

    pub fn real_backflow(&self) -> bool {
        self.complex && !self.input_complex
    }

    pub fn real_backflow_cg(&self) -> bool {
        self.real_backflow() && self.data.modpara.nsrcg != 0
    }

    /// Device SR storage dimension: `np` real parameters, or C's `2*NPara` in complex mode.
    pub fn sr_dimension(&self) -> usize {
        self.lanes() * self.np
    }

    #[cfg(test)]
    pub fn prepare(path: &Path, config: &OptConfig) -> Result<Self, String> {
        Self::prepare_input(ExpertInput::parse_namelist(path)?, config, false, None)
    }

    #[cfg(test)]
    pub fn prepare_physcal(
        path: &Path,
        config: &OptConfig,
        opt_para: Option<&Path>,
    ) -> Result<Self, String> {
        Self::prepare_input(ExpertInput::parse_namelist(path)?, config, true, opt_para)
    }

    pub(super) fn prepare_input(
        input: ExpertInput,
        config: &OptConfig,
        physcal: bool,
        opt_para: Option<&Path>,
    ) -> Result<Self, String> {
        Self::prepare_for_execution(input, config, physcal, opt_para, false)
    }

    pub(super) fn prepare_for_execution(
        input: ExpertInput,
        config: &OptConfig,
        physcal: bool,
        opt_para: Option<&Path>,
        allow_split: bool,
    ) -> Result<Self, String> {
        let (mut data, path) = input.into_parts();
        if physcal {
            // Ordinary windows can reuse an optimization model. Lanczos
            // requires a measurement declaration before resolving repair.
            if data.modpara.lanczos_mode != 0 && data.modpara.vmc_calc_mode != 1 {
                return Err("resident Lanczos PhysCal requires NVMCCalMode=1".into());
            }
            mvmc_core::validation::validate_phys_cal(&data)?;
        } else {
            mvmc_core::validation::validate_para_opt(&data)?;
        }
        if let Some(warning) = data.twist_lattice_warning() {
            eprintln!("{warning}");
        }
        // Preserve C's antiperiodic flag: translated_site gates QPTransSgn
        // on NMPTrans < 0. Only the plane count uses its magnitude below.
        data.modpara
            .nmp_trans
            .checked_abs()
            .ok_or("NMPTrans out of range")?;
        if data.modpara.nelec == 0 {
            data.modpara.nelec = (data.modpara.nlocspin + data.modpara.ncond) / 2;
        }
        let m = &data.modpara;
        // Julia GPU accepts NExUpdatePath 0..2 with local spins
        // (`cuda_state.jl:47`); path 3 needs general orbitals. DH2/DH4 follow
        // the C counters (#665) and RBM the C complex-normal factors (#667);
        // Julia GPU supports neither. NSRCG is accepted: PhysCal ignores it as
        // Julia GPU does (`cuda_runners.jl:27`); Opt runs C SR-CG (#670).
        // OptTrans follows C `qp.c`/`vmccal.c` (#674); Julia GPU rejects it.
        // Complex normal orbitals follow C's complex normal path (#678).
        // General orbitals / FSZ follow C's FSZ path (#714). C requires them
        // for 2Sz != 0 (readdef.c:691-696), so normal orbitals need 2Sz = 0.
        let fsz = data.i_flg_orbital_general != 0;
        // NExUpdatePath=3 (KondoGC local spin flips) needs general orbitals.
        let paths = if fsz { 0..=3 } else { 0..=2 };
        if !(paths.contains(&m.nex_update_path) || (4..=6).contains(&m.nex_update_path))
            || !(m.nsplit_size == 1 || (allow_split && m.nsplit_size == 2))
            || (!fsz && m.two_sz != 0)
        {
            return Err(
                "resident GPU requires NExUpdatePath<=2 (3 with general orbitals, 4-5, 6 with normal orbitals), NSplitSize=1 \
                 (2 for supported direct Opt and --c-bins), and general orbitals for 2Sz != 0"
                    .into(),
            );
        }
        let seed = crate::resolve_resident_seed(m.rnd_seed, config.seed)?;
        data.modpara.rnd_seed = i64::from(seed);
        let mut rng = sfmt19937::Sfmt19937Rng::new(seed);
        init_parameter(&mut data, &mut rng).map_err(str::to_string)?;
        config.initial_def.load(&mut data, &path)?;
        if let Some(opt_para) = opt_para {
            let loaded = mvmc_core::read_opt_para_file(&mut data, opt_para)?;
            if loaded
                != mvmc_core::pack_parameters(&data)
                    .map_err(|e| e.to_string())?
                    .len()
            {
                return Err("incomplete optimized parameter file".into());
            }
        }
        // C PhysCal loads fixed parameters before applying explicit In*.def overlays.
        // Opt has no fixed parameter file, so its existing initialization order is unchanged.
        apply_input_parameters(&mut data, &path)?;
        mvmc_core::sync::sync_modified_parameter_local(&mut data, !physcal);
        mvmc_core::qp::init_qp_weight(&mut data);
        if physcal {
            Self::from_data_with_derivatives(data, u64::from(seed), false)
        } else {
            Self::from_data(data, u64::from(seed))
        }
    }

    pub fn from_data(data: ExpertModeData, seed: u64) -> Result<Self, String> {
        Self::from_data_with_derivatives(data, seed, true)
    }

    fn from_data_with_derivatives(
        mut data: ExpertModeData,
        seed: u64,
        derivatives: bool,
    ) -> Result<Self, String> {
        if data.modpara.grand_canonical {
            return Err("resident GPU does not support grand canonical sampling".into());
        }

        let (ns, ne) = (data.modpara.nsite as usize, data.modpara.nelec as usize);
        if ne == 0 || ne > ns || 2 * ne > crate::pfaffian::MAX_N {
            return Err("unsupported electron geometry".into());
        }
        let fsz = data.i_flg_orbital_general != 0;
        let path = data.modpara.nex_update_path;
        let projected_path = if (4..=6).contains(&path) {
            path as i32
        } else {
            0
        };
        let two_sz = data.modpara.two_sz;
        let spin_free = fsz && two_sz == -1;
        // C makeInitialSample_fsz: Ne + 2Sz/2 up spins (Ne for 2Sz = -1).
        let nup = if spin_free || !fsz {
            Some(ne)
        } else {
            (ne as i64)
                .checked_add(two_sz / 2)
                .and_then(|x| usize::try_from(x).ok())
        }
        .filter(|&x| x <= 2 * ne && x <= ns && 2 * ne - x <= ns)
        .ok_or("unsupported FSZ spin sectors (2Sz)")?;
        // C getUpdateType (vmcmake.c:797-826) as (exchange, local spin flip)
        // probabilities of one tape uniform: path 1 exchange or hop; path 2
        // exchange, or for FSZ with 2Sz=-1 exchange or local spin flip; path 3
        // (KondoGC) hop 1/2, exchange 1/4, local spin flip 1/4.
        let (mut exchange, mut flip) = match (data.modpara.nex_update_path, fsz, spin_free) {
            (0 | 4 | 5 | 6, _, _) => (0.0, 0.0),
            (1, _, _) => (0.5, 0.0),
            (2, true, true) => (0.5, 0.5),
            (2, _, _) => (1.0, 0.0),
            (3, true, _) => (0.25, 0.25),
            _ => return Err(
                "resident GPU requires NExUpdatePath in 0:2 (3 with FSZ, 4-5, 6 with normal orbitals)"
                    .into(),
            ),
        };
        let mut loc = vec![0i64; ns];
        mvmc_core::sampling::init_loc_spn(&mut loc, &data);
        let localspins: Vec<i32> = loc.iter().map(|&x| x as i32).collect();
        let nlocal = localspins.iter().filter(|&&x| x == 1).count();
        let weighted_moves =
            if let Some([exchange_weight, flip_weight, pair_weight]) = data.update_weights {
                mvmc_expert_parsers::validate_update_weights(&data)?;
                exchange = exchange_weight;
                flip = flip_weight.min(1.0 - exchange_weight);
                if pair_weight > 0.0 {
                    2
                } else {
                    1
                }
            } else {
                0
            };
        // Julia initial_gpu_state (`cuda_initial_sampling.jl:87`).
        if nlocal > 2 * ne || 2 * ne > 2 * ns - nlocal {
            return Err("infeasible local-spin filling".into());
        }
        let input_complex = mvmc_core::get_all_complex_flag(&data)?;
        let complex = input_complex || data.backflow.is_some();
        if projected_path != 0
            && (data.backflow.is_some() || (fsz && projected_path == 6) || nlocal != 0)
        {
            return Err(
                "resident GPU NExUpdatePath=4-6 requires no BackFlow or local spins and path 6 requires normal orbitals"
                    .into(),
            );
        }
        if matches!(projected_path, 4 | 5) && 2 * ne > ns {
            return Err(
                "resident GPU NExUpdatePath=4-5 requires at most one electron per site".into(),
            );
        }
        if projected_path == 4 && 2 * ne == ns {
            return Err("resident GPU NExUpdatePath=4 requires a nonempty hole sector".into());
        }
        // The C 1.5 single-sector FSZ BackFlow combination supplies OptTrans.
        let layout = data.projection_layout();
        let nopt = data.count_opt_trans_parameters();
        let backflow_opttrans =
            fsz && data.backflow.is_some() && nopt == 1 && data.n_qp_opt_trans == 1;
        if data.backflow.is_some() && nopt > 0 && !backflow_opttrans {
            return Err("resident BackFlow OptTrans requires FSZ and a single sector".into());
        }
        if fsz && (data.has_rbm_terms() || data.count_rbm_parameters() > 0) {
            return Err("resident GPU FSZ does not support RBM".into());
        }
        let packed = mvmc_core::pack_parameters(&data).map_err(|e| e.to_string())?;
        if input_complex {
            if packed
                .iter()
                .any(|p| !p.re.is_finite() || !p.im.is_finite())
            {
                return Err("resident GPU parameters must be finite".into());
            }
        } else if packed.iter().any(|p| p.im != 0.0 || !p.re.is_finite()) {
            return Err("resident GPU parameters must be finite and real".into());
        }
        let parameters: Vec<_> = if complex {
            packed.iter().flat_map(|p| [p.re, p.im]).collect()
        } else {
            packed.iter().map(|p| p.re).collect()
        };
        let np = packed.len();
        if np == 0 || np > i32::MAX as usize {
            return Err("invalid parameter count".into());
        }
        let (ng, nj, n2, n4) = (
            layout.n_gutzwiller,
            layout.n_jastrow + layout.n_spinjastrow,
            layout.n_dh2,
            layout.n_dh4,
        );
        let nproj = ng + nj + 6 * n2 + 10 * n4;
        let nrbm = data.count_rbm_parameters();
        if layout.n_proj != nproj
            || layout.dh2_offset != ng + nj
            || layout.dh4_offset != ng + nj + 6 * n2
            || nproj + nrbm > np
        {
            return Err("resident GPU projection supports Gutzwiller/Jastrow/DH2/DH4".into());
        }
        // C setmemory.c: OptTrans = Para + NProj + NRBM + NProjBF + NSlater, one weight
        // per sector of NQPFull = NQPFix * NQPOptTrans (readdef.c:984-1017).
        let slater_end = np - nopt.min(np);
        if nopt > 0
            && (data.n_qp_opt_trans.max(1) as usize != nopt
                || data.slater_offset() + data.slater_params.len() + nopt != np)
        {
            return Err("resident GPU OptTrans requires one weight per NQPOptTrans sector".into());
        }
        let FlagContract {
            mut flags,
            shift,
            shift_dh2,
            shift_dh4,
        } = flag_contract(
            &data.optimization_flags,
            np,
            complex,
            ng,
            (layout.n_jastrow, layout.n_spinjastrow),
            n2,
            n4,
        );
        if complex && !input_complex {
            flags
                .iter_mut()
                .skip(1)
                .step_by(2)
                .for_each(|flag| *flag = 0);
        }
        if let Some(bf) = &data.backflow {
            if data.modpara.nsp_gauss_leg != 1
                || (fsz && data.modpara.reweight == 1)
                || bf.ranges.len() != ns
            {
                return Err(
                    "resident BackFlow requires one spin-quadrature point and excludes FSZ reweighting".into(),
                );
            }
            flags[2 * (nproj + nrbm) + 1] = 0;
        }
        let dh = crate::dh::tables(&data, ns)?;
        let (rbm, nneuron) = rbm_tables(&data)?;
        if data.backflow.is_some() && nrbm > 0 {
            return Err("resident GPU BackFlow does not support RBM".into());
        }
        data.ensure_orbital_idx_matrix();
        let nsp = data.modpara.nsp_gauss_leg.max(1) as usize;
        let nmp = data.modpara.nmp_trans.unsigned_abs().max(1) as usize;
        let nsector = data.n_qp_opt_trans.max(1) as usize;
        let nq = nsp * nmp * nsector;
        let weights = data.qp_weights.as_ref().ok_or("missing QP weights")?;
        if weights.qp_full_weight.len() != nq {
            return Err("QP weight geometry mismatch".into());
        }
        let real = |x: num_complex::Complex64| {
            if x.im == 0.0 && x.re.is_finite() {
                Ok(x.re)
            } else {
                Err("complex or nonfinite GPU model coefficient".to_string())
            }
        };
        // Complex mode takes C's complex QPFullWeight (CalculateIP_fcmp); the
        // real path keeps rejecting complex weights.
        let finite = |x: num_complex::Complex64| x.re.is_finite() && x.im.is_finite();
        let qw = if complex {
            if !weights.qp_full_weight.iter().copied().all(finite) {
                return Err("nonfinite GPU QP weight".into());
            }
            weights
                .qp_full_weight
                .iter()
                .flat_map(|x| [x.re, if input_complex { x.im } else { 0. }])
                .collect()
        } else {
            weights
                .qp_full_weight
                .iter()
                .copied()
                .map(real)
                .collect::<Result<Vec<_>, _>>()?
        };
        // C UpdateQPWeight rebuilds the full weights from these after every
        // parameter update (qp.c:130-148).
        let fix = if nopt > 0 {
            if weights.qp_fix_weight.len() * nopt != nq {
                return Err("QP weight geometry mismatch".into());
            }
            if complex {
                if !weights.qp_fix_weight.iter().copied().all(finite) {
                    return Err("nonfinite GPU fixed QP weight".into());
                }
                weights
                    .qp_fix_weight
                    .iter()
                    .flat_map(|x| [x.re, if input_complex { x.im } else { 0.0 }])
                    .collect()
            } else {
                weights
                    .qp_fix_weight
                    .iter()
                    .copied()
                    .map(real)
                    .collect::<Result<Vec<_>, _>>()?
            }
        } else {
            vec![]
        };
        let cs = (0..nq)
            .map(|q| real(weights.spgl_cos_sin[q % nsp]))
            .collect::<Result<Vec<_>, _>>()?;
        let cc = (0..nq)
            .map(|q| real(weights.spgl_cos_cos[q % nsp]))
            .collect::<Result<Vec<_>, _>>()?;
        let ss = (0..nq)
            .map(|q| real(weights.spgl_sin_sin[q % nsp]))
            .collect::<Result<Vec<_>, _>>()?;
        let oi = data
            .orbital_idx_matrix
            .as_ref()
            .ok_or("orbital indices missing")?;
        let os = data
            .orbital_sgn_matrix
            .as_ref()
            .ok_or("orbital signs missing")?;
        let mut pa = vec![];
        let mut pb = vec![];
        let mut sa = vec![];
        let mut sb = vec![];
        if fsz {
            // C UpdateSlaterElm_fsz: one entry per (rsi, rsj) of the
            // translated general orbital matrix, in SLT order.
            for q in 0..nq {
                let opt = q / (nsp * nmp);
                let mp = (q % (nsp * nmp)) / nsp;
                let translated = (0..ns)
                    .map(|r| mvmc_core::qp::translated_site(&data, r, opt, mp, true))
                    .collect::<Vec<_>>();
                for rsj in 0..2 * ns {
                    let (tj, gj) = translated[rsj % ns];
                    for rsi in 0..2 * ns {
                        let (ti, gi) = translated[rsi % ns];
                        if ti >= ns || tj >= ns {
                            return Err("invalid orbital/translation mapping".into());
                        }
                        let (i, j) = (ti + (rsi / ns) * ns, tj + (rsj / ns) * ns);
                        let (a, b) = (oi[i][j], oi[j][i]);
                        if a < 0 || b < 0 || a as usize >= slater_end || b as usize >= slater_end {
                            return Err("invalid general orbital mapping".into());
                        }
                        let (a, b) = (
                            data.slater_offset() + a as usize,
                            data.slater_offset() + b as usize,
                        );
                        if a >= slater_end || b >= slater_end {
                            return Err("orbital parameter outside declared layout".into());
                        }
                        pa.push(a as i32);
                        pb.push(b as i32);
                        sa.push((os[i][j] * gi * gj) as i32);
                        sb.push((os[j][i] * gi * gj) as i32);
                    }
                }
            }
        }
        for q in 0..if fsz { 0 } else { nq } {
            let opt = q / (nsp * nmp);
            let mp = (q % (nsp * nmp)) / nsp;
            for rj in 0..ns {
                for ri in 0..ns {
                    let (i, si) = mvmc_core::qp::translated_site(&data, ri, opt, mp, true);
                    let (j, sj) = mvmc_core::qp::translated_site(&data, rj, opt, mp, true);
                    if i >= ns || j >= ns || oi[i][j] < 0 || oi[j][i] < 0 {
                        return Err("invalid orbital/translation mapping".into());
                    }
                    // C setmemory.c: Slater = Para + NProj + NRBM + NProjBF.
                    let a = data.slater_offset() + oi[i][j] as usize;
                    let b = data.slater_offset() + oi[j][i] as usize;
                    if a >= slater_end || b >= slater_end {
                        return Err("orbital parameter outside declared layout".into());
                    }
                    pa.push(a as i32);
                    pb.push(b as i32);
                    sa.push((os[i][j] * si * sj) as i32);
                    sb.push((os[j][i] * si * sj) as i32);
                }
            }
        }
        // Append in C's flat row order, exactly the Julia sparse-basis order.
        // Duplicate a/b parameter indices are combined before evaluation.
        let mut sparse: Vec<Vec<(i32, i32, i32, f64)>> = vec![vec![]; np];
        let unit = |a: f64, b: f64, q: usize, rs: usize, cs_: usize| match (rs, cs_) {
            (0, 0) => -(a - b) * cs[q],
            (0, 1) => a * cc[q] + b * ss[q],
            (1, 0) => -a * ss[q] - b * cc[q],
            _ => (a - b) * cs[q],
        };
        // FSZ: dS[q][rsi][rsj]/dF_k from the same tables (C SlaterElmDiff_fsz).
        let width = 2 * ns;
        let static_derivatives = derivatives && data.backflow.is_none();
        for k in 0..if static_derivatives && fsz {
            nq * width * width
        } else {
            0
        } {
            let (q, row, col) = (k / (width * width), (k / width) % width, k % width);
            let k = row + width * (col + width * q);
            let (a, b) = (pa[k] as usize, pb[k] as usize);
            let xa = sa[k] as f64 - if a == b { sb[k] as f64 } else { 0. };
            if xa != 0. {
                sparse[a].push((row as i32, col as i32, q as i32, xa));
            }
            if a != b && sb[k] != 0 {
                sparse[b].push((row as i32, col as i32, q as i32, -(sb[k] as f64)));
            }
        }
        for q in 0..if static_derivatives && !fsz { nq } else { 0 } {
            for rs in 0..2 {
                for ri in 0..ns {
                    for colspin in 0..2 {
                        for rj in 0..ns {
                            let k = ri + ns * (rj + ns * q);
                            let (a, b) = (pa[k] as usize, pb[k] as usize);
                            let (row, col) = ((ri + rs * ns) as i32, (rj + colspin * ns) as i32);
                            let x = unit(
                                sa[k] as f64,
                                if a == b { sb[k] as f64 } else { 0. },
                                q,
                                rs,
                                colspin,
                            );
                            if x != 0. {
                                sparse[a].push((row, col, q as i32, x));
                            }
                            if a != b {
                                let x = unit(0., sb[k] as f64, q, rs, colspin);
                                if x != 0. {
                                    sparse[b].push((row, col, q as i32, x));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut columns = vec![0i32];
        let mut coordinates = vec![];
        let mut coefficients = vec![];
        for entries in sparse {
            for (r, c, q, x) in entries {
                coordinates.extend([r, c, q]);
                coefficients.push(x);
            }
            columns.push(
                i32::try_from(coefficients.len()).map_err(|_| "too many sparse coefficients")?,
            );
        }
        let gutz = if ng == 0 {
            vec![-1; ns]
        } else {
            data.gutzwiller_idx
                .iter()
                .map(|&i| i32::try_from(i).map_err(|_| "Gutzwiller index out of range"))
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut jast = if layout.n_jastrow == 0 {
            vec![-1; ns * ns]
        } else {
            if data.jastrow_idx.len() != ns || data.jastrow_idx.iter().any(|row| row.len() != ns) {
                return Err("projection index dimensions mismatch".into());
            }
            (0..ns)
                .flat_map(|col| data.jastrow_idx.iter().map(move |row| &row[col]))
                .map(|&i| i32::try_from(i).map_err(|_| "Jastrow index out of range"))
                .collect::<Result<Vec<_>, _>>()?
        };
        if gutz.len() != ns || jast.len() != ns * ns {
            return Err("projection index dimensions mismatch".into());
        }
        if gutz.iter().any(|&p| p < -1 || p >= ng as i32)
            || jast.iter().any(|&p| p < -1 || p >= layout.n_jastrow as i32)
        {
            return Err("projection parameter index out of bounds".into());
        }
        // Charge uses only the upper triangle. Pack the spin index in the
        // opposite triangle and mark the unused diagonal for interval kernels.
        if layout.n_spinjastrow != 0 {
            if data.spinjastrow_idx.len() != ns * ns {
                return Err("SpinJastrow index dimensions mismatch".into());
            }
            jast[0] = -2;
            for hi in 1..ns {
                for lo in 0..hi {
                    let class = data.spinjastrow_idx[lo + ns * hi];
                    if !(-1..layout.n_spinjastrow as i64).contains(&class) {
                        return Err("SpinJastrow index out of bounds".into());
                    }
                    jast[hi + ns * lo] = if class == -1 {
                        -1
                    } else {
                        layout.n_jastrow as i32 + class as i32
                    };
                }
            }
        }
        let mut operators = vec![];
        let mut energies = vec![];
        // Complex mode keeps complex Transfer/InterAll coefficients (C
        // calham.c); the real path requires real ones.
        let coefficient = |x: num_complex::Complex64| {
            if complex {
                finite(x)
                    .then_some(x)
                    .ok_or_else(|| "nonfinite GPU model coefficient".to_string())
            } else {
                real(x).map(|re| num_complex::Complex64::new(re, 0.0))
            }
        };
        // `[dest1, s1, src1, t1, dest2, s2, src2, t2, pairs]` (encode_operator).
        let mut add = |op: [i64; 9], value: num_complex::Complex64| -> Result<(), String> {
            if !finite(value) {
                return Err("invalid Hamiltonian coefficient/spin".into());
            }
            operators.extend(encode_operator(fsz, ns, op)?);
            energies.push(value.re);
            if complex {
                energies.push(value.im);
            }
            Ok(())
        };
        let r = |x: f64| num_complex::Complex64::new(x, 0.0);
        for t in &data.coulomb_intra_terms {
            let i = t.site;
            add([i, 0, i, 0, i, 1, i, 1, 2], r(t.value))?;
        }
        for t in &data.coulomb_inter_terms {
            let (i, j) = (t.site1, t.site2);
            for s in 0..2 {
                for u in 0..2 {
                    add([i, s, i, s, j, u, j, u, 2], r(t.value))?;
                }
            }
        }
        for t in &data.hund_terms {
            let (i, j) = (t.site1, t.site2);
            for s in 0..2 {
                add([i, s, i, s, j, s, j, s, 2], r(-t.value))?;
            }
        }
        for t in &data.transfer_terms {
            // A spin-flip Transfer (C GreenFunc1_fsz2) needs FSZ walkers.
            if !fsz && t.spin1 != t.spin2 {
                return Err("GPU Transfer requires spin conservation".into());
            }
            let (s, u) = (t.spin1.as_code() as i64, t.spin2.as_code() as i64);
            add(
                [t.site1, s, t.site2, u, 0, 0, 0, 0, 1],
                -coefficient(t.value)?,
            )?;
        }
        for t in &data.pair_hop_terms {
            let (i, j) = (t.site1, t.site2);
            add([i, 0, j, 0, i, 1, j, 1, 2], r(t.value))?;
        }
        for t in &data.exchange_terms {
            let (i, j) = (t.site1, t.site2);
            for s in 0..2 {
                add([i, s, j, s, j, 1 - s, i, 1 - s, 2], r(t.value))?;
            }
        }
        for t in &data.inter_all_terms {
            // Spin-changing pairs (C GreenFunc2_fsz2) need FSZ walkers.
            if !fsz && (t.spin0 != t.spin1 || t.spin2 != t.spin3) {
                return Err("GPU InterAll requires spin-conserving pairs".into());
            }
            add(
                [
                    t.site0, t.spin0, t.site1, t.spin1, t.site2, t.spin2, t.site3, t.spin3, 2,
                ],
                coefficient(t.value)?,
            )?;
        }
        let mut nbody = Vec::new();
        for (factors, value) in &data.n_body_inter_all {
            append_nbody(&mut operators, &mut nbody, ns, factors)?;
            let value = coefficient(*value)?;
            energies.extend([value.re, value.im]);
        }
        let mut backflow = Vec::new();
        if let Some(bf) = &data.backflow {
            let mut offset = 0;
            backflow.extend([
                i32::try_from(nproj + nrbm).map_err(|_| "BackFlow parameter offset")?,
                i32::try_from(bf.n_range_idx).map_err(|_| "BackFlow range width")?,
            ]);
            for row in &bf.ranges {
                backflow.push(i32::try_from(offset).map_err(|_| "BackFlow bond offset")?);
                offset += row.len();
            }
            backflow.push(i32::try_from(offset).map_err(|_| "BackFlow bond offset")?);
            for bond in bf.ranges.iter().flatten() {
                backflow.extend([
                    i32::try_from(bond.site).map_err(|_| "BackFlow bond site")?,
                    i32::try_from(bond.shell).map_err(|_| "BackFlow bond shell")?,
                    i32::try_from(bond.phase).map_err(|_| "BackFlow bond phase")?,
                ]);
            }
            for (p, sign) in pa.iter().zip(&sa) {
                backflow.extend([*p, *sign]);
            }
            pa.clear();
            pb.clear();
            sa.clear();
            sb.clear();
        }
        if !derivatives && data.modpara.lanczos_mode != 0 {
            let m = &data.modpara;
            let nt = lanczos_actions(&data);
            let second_actions = match m.nex_update_path {
                0 => nt == data.transfer_terms.len(),
                2 => {
                    nlocal == ns
                        && ns == 2 * ne
                        && exchange == 1.
                        && nq == 1
                        && nt == 2 * data.exchange_terms.len()
                }
                _ => false,
            };
            if m.lanczos_step == 2
                && (!second_actions
                    || m.lanczos_mode != 1
                    || m.reweight != 0
                    || fsz
                    || data.backflow.is_some())
            {
                return Err("resident GPU NLanczosStep=2 requires normal orbitals with path 0 hopping or pure-spin path 2 exchange and NQPFull=1".into());
            }
            if !matches!(m.lanczos_mode, 1 | 2)
                || (m.lanczos_mode == 2 && m.lanczos_guide_eps != 0.)
                || !matches!(m.lanczos_step, 1 | 2)
                || m.lanczos_estimator_mode != 0
                || !m.lanczos_guide_eps.is_finite()
                || m.lanczos_guide_eps < 0.
                || !matches!(m.lanczos_support_mode, 0 | 1)
                || (nrbm != 0 && (!complex || m.lanczos_step != 1))
                || data.independent_lanczos()
                || !data.n_body_inter_all.is_empty()
                || energies.is_empty()
                || nt.checked_mul(nt).is_none_or(|n| n > i32::MAX as usize)
            {
                return Err("resident GPU Lanczos supports RBM only with complex normal orbitals at the first step. Normal orbitals support first-step modes 1 and 2, and second-step hopping or pure-spin exchange in mode 1. BackFlow and general orbitals require mode 1 with diagonal and Transfer terms. General orbitals require path 0.".into());
            }
        }
        let repair = if !derivatives && (data.modpara.lanczos_mode != 0 || data.backflow.is_some())
        {
            use mvmc_core::sampling::repair::{
                parse_repair_switch, RepairPath, RepairSettings, MVMC_SAMPLER_DRIFT_LOG,
                MVMC_SAMPLER_REPAIR,
            };
            let switch = |name| {
                parse_repair_switch(std::env::var_os(name).as_deref()).map_err(|e| e.to_string())
            };
            RepairSettings::for_measurement(
                RepairPath::physcal(&data, complex),
                switch(MVMC_SAMPLER_REPAIR)?,
                switch(MVMC_SAMPLER_DRIFT_LOG)?,
            )
            .map_err(|e| e.to_string())?
        } else {
            mvmc_core::sampling::repair::RepairSettings::OFF
        };
        Ok(Self {
            restart_steps: 0,
            data,
            repair,
            seed,
            ns,
            ne,
            nq,
            ng,
            nj,
            ncharge: layout.n_jastrow,
            n2,
            n4,
            nproj,
            np,
            parameters,
            flags,
            shift,
            shift_dh2,
            shift_dh4,
            dh,
            nrbm,
            nneuron,
            rbm,
            backflow,
            nopt,
            fix,
            gutz,
            jast,
            weights: qw,
            pa,
            pb,
            sa,
            sb,
            cs,
            cc,
            ss,
            columns,
            coordinates,
            coefficients,
            operators,
            nbody,
            energies,
            localspins,
            exchange,
            projected_path,
            complex,
            input_complex,
            fsz,
            nup,
            spin_free,
            flip,
            weighted_moves,
        })
    }
}

/// Device RBM tables in the layout of `resident_rbm.cuh`, and the neuron count.
///
/// Indices are relative to the RBM block (C `RBM = Para + NProj`), in C
/// section order: physical layers (charge, spin, general), hidden layers, then
/// physical-hidden couplings. Every present section must map each of its
/// cells exactly once, as the C readers require (`readdef.c` GetInfoRBM_*).
/// An absent section leaves its cells at -1, which C skips
/// (`if(NChargeRBM_PhysHiddenIdx>0)`, `rbm.c` MakeRBMCnt/UpdateRBMCnt).
fn rbm_tables(data: &ExpertModeData) -> Result<(Vec<i32>, usize), String> {
    if !data.has_rbm_terms() {
        return if data.count_rbm_parameters() == 0 {
            Ok((vec![], 0))
        } else {
            Err("resident GPU RBM requires complete section mappings".into())
        };
    }
    let m = &data.modpara;
    // C readdef.c adds Nneuron to the family counts. The shared real
    // initializer has already used the whole sum as its divisor. MakeRBMCnt
    // leaves the generic tail at zero, so each extra cosh is exactly one.
    let mut total = 0_i32;
    for count in [
        m.nneuron,
        m.nneuron_charge,
        m.nneuron_spin,
        m.nneuron_general,
    ] {
        total = i32::try_from(count)
            .ok()
            .filter(|&n| n >= 0)
            .and_then(|n| total.checked_add(n))
            .ok_or("invalid RBM neuron count")?;
    }
    let w = data.rbm_section_sizes();
    let physical = w[..3].iter().sum::<usize>();
    if physical > (i32::MAX - total) as usize {
        return Err("RBM physical and hidden count exceeds C index range".into());
    }
    let ns = usize::try_from(m.nsite)
        .ok()
        .filter(|&n| n <= i32::MAX as usize / 4)
        .ok_or("RBM site count exceeds CUDA index range")?;
    let mut neurons = [m.nneuron_charge, m.nneuron_spin, m.nneuron_general].map(|n| n as usize);
    // Families with neither bias nor coupling also produce only zeros.
    for (family, count) in neurons.iter_mut().enumerate() {
        if w[3 + family] == 0 && w[6 + family] == 0 {
            *count = 0;
        }
    }
    let h_total: usize = neurons.iter().sum();
    // Device family and bias offsets use int. Couplings use size_t.
    let header = 4 * ns + 2 * h_total;
    if header > i32::MAX as usize {
        return Err("RBM table header exceeds CUDA index range".into());
    }
    let [charge, spin, general] = neurons;
    let expected = [
        ns,
        ns,
        2 * ns,
        charge,
        spin,
        general,
        ns * charge,
        ns * spin,
        2 * ns * general,
    ];
    let actual = [
        data.charge_rbm_phys_layer_terms.len(),
        data.spin_rbm_phys_layer_terms.len(),
        data.general_rbm_phys_layer_terms.len(),
        data.charge_rbm_hidden_layer_terms.len(),
        data.spin_rbm_hidden_layer_terms.len(),
        data.general_rbm_hidden_layer_terms.len(),
        data.charge_rbm_phys_hidden_terms.len(),
        data.spin_rbm_phys_hidden_terms.len(),
        data.general_rbm_phys_hidden_terms.len(),
    ];
    // Check cardinality before allocation. put() checks index range and
    // uniqueness, so no second collection of all table offsets is needed.
    for k in 0..9 {
        let required = if w[k] == 0 { 0 } else { expected[k] };
        if actual[k] != required {
            return Err("resident GPU RBM requires complete section mappings".into());
        }
    }
    let mut offset = [0usize; 9];
    for k in 1..9 {
        offset[k] = offset[k - 1] + w[k - 1];
    }
    let first = [0, neurons[0], neurons[0] + neurons[1]];
    let len = (2 * ns)
        .checked_mul(h_total)
        .and_then(|cells| header.checked_add(cells))
        .ok_or("RBM table size overflow")?;
    let mut tab = Vec::new();
    tab.try_reserve_exact(len)
        .map_err(|_| format!("cannot allocate {len} RBM table entries"))?;
    tab.resize(len, -1i32);
    let fail = |what: &str| format!("resident GPU RBM requires a complete {what} mapping");
    // One assignment per cell; `section` gives the relative index offset.
    let mut put = |cell: usize, section: usize, idx: i64, what: &str| -> Result<(), String> {
        if idx < 0 || idx as usize >= w[section] || tab[cell] != -1 {
            return Err(fail(what));
        }
        tab[cell] = (offset[section] + idx as usize) as i32;
        Ok(())
    };
    let site = |r: i64, n: usize| (r >= 0 && (r as usize) < n).then_some(r as usize);
    let spin = |s: i64| (0..=1).contains(&s).then_some(s as usize);
    for t in &data.charge_rbm_phys_layer_terms {
        let r = site(t.site, ns).ok_or_else(|| fail("ChargeRBM_PhysLayer"))?;
        put(r, 0, t.idx, "ChargeRBM_PhysLayer")?;
    }
    for t in &data.spin_rbm_phys_layer_terms {
        let r = site(t.site, ns).ok_or_else(|| fail("SpinRBM_PhysLayer"))?;
        put(ns + r, 1, t.idx, "SpinRBM_PhysLayer")?;
    }
    for t in &data.general_rbm_phys_layer_terms {
        let r = site(t.site, ns).ok_or_else(|| fail("GeneralRBM_PhysLayer"))?;
        let s = spin(t.spin).ok_or_else(|| fail("GeneralRBM_PhysLayer"))?;
        put(2 * ns + r + s * ns, 2, t.idx, "GeneralRBM_PhysLayer")?;
    }
    let bias = 4 * ns + h_total;
    let mut put_bias = |family: usize, h, idx| {
        let h = site(h, neurons[family]).ok_or_else(|| fail("RBM_HiddenLayer"))?;
        put(bias + first[family] + h, 3 + family, idx, "RBM_HiddenLayer")
    };
    for t in &data.charge_rbm_hidden_layer_terms {
        put_bias(0, t.site, t.idx)?;
    }
    for t in &data.spin_rbm_hidden_layer_terms {
        put_bias(1, t.site, t.idx)?;
    }
    for t in &data.general_rbm_hidden_layer_terms {
        put_bias(2, t.site, t.idx)?;
    }
    let coupling = |h: usize, rs: usize| header + h * 2 * ns + rs;
    for t in &data.charge_rbm_phys_hidden_terms {
        let r = site(t.site1, ns).ok_or_else(|| fail("ChargeRBM_PhysHidden"))?;
        let h = site(t.site2, neurons[0]).ok_or_else(|| fail("ChargeRBM_PhysHidden"))?;
        put(coupling(h, r), 6, t.idx, "ChargeRBM_PhysHidden")?;
    }
    for t in &data.spin_rbm_phys_hidden_terms {
        let r = site(t.site1, ns).ok_or_else(|| fail("SpinRBM_PhysHidden"))?;
        let h = site(t.site2, neurons[1]).ok_or_else(|| fail("SpinRBM_PhysHidden"))?;
        put(coupling(first[1] + h, r), 7, t.idx, "SpinRBM_PhysHidden")?;
    }
    for t in &data.general_rbm_phys_hidden_terms {
        let r = site(t.site1, ns).ok_or_else(|| fail("GeneralRBM_PhysHidden"))?;
        let s = spin(t.spin).ok_or_else(|| fail("GeneralRBM_PhysHidden"))?;
        let h = site(t.site2, neurons[2]).ok_or_else(|| fail("GeneralRBM_PhysHidden"))?;
        put(
            coupling(first[2] + h, r + s * ns),
            8,
            t.idx,
            "GeneralRBM_PhysHidden",
        )?;
    }
    for (family, &count) in neurons.iter().enumerate() {
        for h in 0..count {
            tab[4 * ns + first[family] + h] = family as i32;
        }
    }
    Ok((tab, h_total))
}

/// Negative pair counts tag variable-length products. Offsets count integers
/// from the end of all seven-word headers, including measurement operators.
/// The shared CPU validator checks site, spin, order and scalar restrictions.
pub(super) fn append_nbody(
    ops: &mut Vec<i32>,
    payload: &mut Vec<i32>,
    ns: usize,
    factors: &[[usize; 4]],
) -> Result<(), String> {
    let offset = i32::try_from(payload.len()).map_err(|_| "N-body offset overflow")?;
    let count = i32::try_from(factors.len()).map_err(|_| "N-body order overflow")?;
    for &[i, s, j, t] in factors {
        payload.push(i32::try_from(i + s * ns).map_err(|_| "N-body site overflow")?);
        payload.push(i32::try_from(j + t * ns).map_err(|_| "N-body site overflow")?);
    }
    i32::try_from(payload.len()).map_err(|_| "N-body payload overflow")?;
    ops.extend([offset, 0, 0, 0, 0, 0, -count]);
    Ok(())
}
