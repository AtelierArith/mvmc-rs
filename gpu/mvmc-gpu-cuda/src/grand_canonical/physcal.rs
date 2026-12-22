//! Indexed GC PhysCal. Initialization and per-bin output run
//! on the host. The optional C tape is a single upload for reference replay.
use super::{invalid, GcOutput, GeneralGcEndpoints, GeneralGcProposal, GeneralGcWalkers, THREADS};
use crate::opt::upload;
use mvmc_core::state::{PhysicalQuantities, SlaterElmFlat, VmcOptimizationState};
use mvmc_core::InitialDef;
use mvmc_expert_parsers::{ExpertModeData, Spin};
use num_complex::Complex64;
use sfmt19937::Sfmt19937Rng;
use std::path::Path;
use tenferro_ext::raw_exec::{with_kernel_exec, Arg, DeviceBuffer, DeviceRng, RawExec};
use tenferro_gpu::cuda::CudaEngine;
use tenferro_tensor::Result;

#[cfg(test)]
mod cofactor_tests;
mod memory;
pub(super) mod split;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod split_records;

const KERNELS: &[&str] = &[
    "gc_start",
    "gc_check",
    "gc_measure",
    "gc_means",
    "gc_step",
    super::endpoints::KERNEL,
    super::KERNELS[1],
    "gc_split_planes",
    "gc_split_reduce",
];

/// How to initialize and advance GC chains from RndSeed.
#[derive(Clone, Copy, Debug)]
pub enum GcSampling {
    /// Distribute NVMCSample evenly over independent resident walker rows.
    Xorwow { walkers: usize },
    /// Replay the single C chain with one precomputed SFMT tape.
    CReplay,
}

pub(super) struct Plan {
    seed: u32,
    pub(super) walkers: usize,
    sites: usize,
    initial: usize,
    steps: usize,
    warm: usize,
    saved: usize,
    ops: Vec<i32>,
    nop: usize,
    nh: usize,
    coefficients: Vec<Complex64>,
}

pub(super) struct Chain {
    pub(super) group: Option<(usize, tenferro_ext::raw_exec::DeviceExchange)>,
    state: GeneralGcWalkers,
    tape: DeviceBuffer,
    cursors: DeviceBuffer,
    rng: Option<DeviceRng>,
    fixed_endpoints: Option<GeneralGcEndpoints>,
    starts: DeviceBuffer,
    fresh: DeviceBuffer,
    burn_hash: Option<u64>,
    ops: DeviceBuffer,
    coefficients: DeviceBuffer,
}

fn is_overlay(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "ingutzwiller"
            | "injastrow"
            | "inspinjastrow"
            | "indh2"
            | "indh4"
            | "inorbital"
            | "inorbitalantiparallel"
            | "inorbitalparallel"
            | "inorbitalgeneral"
    )
}

impl Plan {
    pub(super) fn initialize(
        &self,
        data: &mut ExpertModeData,
        namelist: &Path,
        initial: InitialDef,
    ) -> std::result::Result<(VmcOptimizationState, Sfmt19937Rng), String> {
        let rng = self.load_parameters(data, namelist, initial)?;
        Ok((self.initial_state(data), rng))
    }

    pub(super) fn initial_state(&self, data: &mut ExpertModeData) -> VmcOptimizationState {
        let mut state = VmcOptimizationState::zeros(
            self.sites,
            self.initial / 2,
            0,
            0,
            data.modpara.nmp_trans.unsigned_abs() as usize * data.modpara.nsp_gauss_leg as usize,
            0,
            true,
            data.i_flg_orbital_general != 0,
        );
        if data.i_flg_orbital_general == 0 {
            mvmc_core::slater_update::update_slater_elm(data, &mut state);
        } else {
            mvmc_core::slater_update::update_slater_elm_fsz(data, &mut state);
        }
        state
    }

    fn load_parameters(
        &self,
        data: &mut ExpertModeData,
        namelist: &Path,
        initial: InitialDef,
    ) -> std::result::Result<Sfmt19937Rng, String> {
        use mvmc_expert_parsers::utils::{
            parameter_init::init_parameter, qp_weight::init_qp_weight,
        };
        data.modpara.rnd_seed = i64::from(self.seed);
        let mut rng = Sfmt19937Rng::new(self.seed);
        init_parameter(data, &mut rng)?;
        initial.load(data, namelist)?;
        // vmcmain.c loads In* sections after the optional record. Paths
        // remain relative to the namelist even for an external restart.
        mvmc_expert_parsers::utils::read_input_parameters::apply_input_parameters(data, namelist)?;
        init_qp_weight(data);
        Ok(rng)
    }

    pub(super) fn new(
        data: &ExpertModeData,
        sampling: GcSampling,
    ) -> std::result::Result<Self, String> {
        mvmc_core::validation::validate_phys_cal(data)?;
        if data.modpara.vmc_calc_mode != 1 {
            return Err("CUDA GC PhysCal requires NVMCCalMode=1".into());
        }
        let p = &data.modpara;
        if p.n_data_qty_smp > 0
            && p.n_data_idx_start
                .checked_add(p.n_data_qty_smp - 1)
                .is_none()
        {
            return Err("invalid GC PhysCal output range".into());
        }
        Self::sampling(data, sampling)
    }

    pub(super) fn sampling(
        data: &ExpertModeData,
        sampling: GcSampling,
    ) -> std::result::Result<Self, String> {
        let p = &data.modpara;
        if !p.grand_canonical
            || p.nmp_trans.unsigned_abs() > data.para_qp_trans.len() as u64
            || p.lanczos_mode != 0
            || !matches!(p.nsplit_size, 1 | 2)
            || p.nex_update_path != 0
            || !(1..=23170).contains(&p.nsite)
            || !(-1..=2 * p.nsite).contains(&p.gc_init_nelec)
            || p.nvmc_warmup < 0
            || p.nvmc_interval <= 0
            || p.nvmc_sample <= 0
        {
            return Err("CUDA GC requires translation planes, positive sampling counts, no Lanczos and NSplitSize=1 or 2".into());
        }
        for (name, _) in &data.namelist {
            if is_overlay(name) {
                continue;
            }
            if !matches!(
                name.to_ascii_lowercase().as_str(),
                "modpara"
                    | "locspin"
                    | "trans"
                    | "coulombintra"
                    | "anomalousterm"
                    | "anomalousg"
                    | "onebodyg"
                    | "twobodyg"
                    | "twobodygex"
                    | "twist"
                    | "lattice"
                    | "gutzwiller"
                    | "jastrow"
                    | "spinjastrow"
                    | "dh2"
                    | "dh4"
                    | "doublonholon2site"
                    | "doublonholon4site"
                    | "coulombinter"
                    | "hund"
                    | "pairhop"
                    | "exchange"
                    | "interall"
                    | "nbodyinterall"
                    | "nbodyg"
                    | "orbitalantiparallel"
                    | "orbital"
                    | "orbitalparallel"
                    | "orbitalgeneral"
                    | "transsym"
            ) {
                return Err(format!("unsupported CUDA GC section {name}"));
            }
        }
        let walkers = match sampling {
            GcSampling::CReplay => 1,
            GcSampling::Xorwow { walkers } => walkers,
        };
        let sites = p.nsite as usize;
        let samples = p.nvmc_sample as usize;
        if walkers == 0 || walkers > i32::MAX as usize || !samples.is_multiple_of(walkers) {
            return Err("walker count must be positive and divide NVMCSample".into());
        }
        let initial = usize::try_from(p.gc_init_nelec).unwrap_or(sites) & !1;
        let steps = (p.nvmc_interval as usize)
            .checked_mul(sites)
            .ok_or("GC interval overflow")?;
        let warm = p.nvmc_warmup as usize;
        let saved = samples / walkers;
        (warm + saved)
            .checked_mul(steps)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(initial))
            .filter(|&n| n <= isize::MAX as usize / 4)
            .ok_or("GC random stream too large")?;
        // Signed, one-based spin-orbitals keep zero available for padding.
        let id = |i: i64, s: Spin| -> std::result::Result<i32, String> {
            if !(0..p.nsite).contains(&i) {
                return Err("GC operator site out of bounds".into());
            }
            Ok((1 + i + s.as_code() as i64 * p.nsite) as i32)
        };
        let pair = |[kind, i, s, j, t]: [usize; 5]| -> std::result::Result<[i32; 4], String> {
            if kind > 1 || i >= sites || j >= sites || s > 1 || t > 1 || (i, s) == (j, t) {
                return Err("invalid GC anomalous pair".into());
            }
            let sign = if kind == 1 { 1 } else { -1 };
            Ok([
                sign * (1 + i + s * sites) as i32,
                sign * (1 + j + t * sites) as i32,
                0,
                0,
            ])
        };
        let normal = |factors: &[[usize; 4]]| -> std::result::Result<Vec<i32>, String> {
            let mut words = Vec::with_capacity(2 * factors.len());
            for &[i, s, j, t] in factors {
                if i >= sites || j >= sites || s > 1 || t > 1 {
                    return Err("invalid GC normal product".into());
                }
                words.push((1 + i + s * sites) as i32);
                words.push(-((1 + j + t * sites) as i32));
            }
            Ok(words)
        };
        let mut ops: Vec<Vec<i32>> = Vec::new();
        let mut coefficients = Vec::new();
        for t in &data.coulomb_intra_terms {
            let up = id(t.site, Spin::Up)?;
            let dn = id(t.site, Spin::Down)?;
            ops.push(vec![up, -up, dn, -dn]);
            coefficients.push(Complex64::from(t.value));
        }
        // A zero prefix reserves grouped operators in gc_measure. The
        // exchange coefficient multiplies the sum of both spin products.
        for t in &data.coulomb_inter_terms {
            ops.push(vec![
                0,
                1,
                id(t.site1, Spin::Up)? - 1,
                id(t.site2, Spin::Up)? - 1,
            ]);
            coefficients.push(t.value.into());
        }
        for t in &data.hund_terms {
            ops.push(vec![
                0,
                2,
                id(t.site1, Spin::Up)? - 1,
                id(t.site2, Spin::Up)? - 1,
            ]);
            coefficients.push((-t.value).into());
        }
        for t in &data.transfer_terms {
            ops.push(vec![id(t.site1, t.spin1)?, -id(t.site2, t.spin2)?, 0, 0]);
            coefficients.push(-t.value);
        }
        for t in &data.pair_hop_terms {
            ops.push(vec![
                id(t.site1, Spin::Up)?,
                -id(t.site2, Spin::Up)?,
                id(t.site1, Spin::Down)?,
                -id(t.site2, Spin::Down)?,
            ]);
            coefficients.push(t.value.into());
        }
        for t in &data.exchange_terms {
            let (a, b, c, d) = (
                id(t.site1, Spin::Up)?,
                id(t.site2, Spin::Up)?,
                id(t.site1, Spin::Down)?,
                id(t.site2, Spin::Down)?,
            );
            ops.push(vec![0, 3, a, -b, d, -c, c, -d, b, -a]);
            coefficients.push(t.value.into());
        }
        for t in &data.inter_all_terms {
            ops.push(normal(&[
                [t.site0, t.spin0, t.site1, t.spin1].map(|i| i as usize),
                [t.site2, t.spin2, t.site3, t.spin3].map(|i| i as usize),
            ])?);
            coefficients.push(t.value);
        }
        for (f, z) in &data.n_body_inter_all {
            ops.push(normal(f)?);
            coefficients.push(*z);
        }
        for &(f, z) in &data.anomalous_terms {
            ops.push(pair(f)?.to_vec());
            coefficients.push(z);
        }
        let nh = coefficients.len();
        for t in &data.green_one_terms {
            ops.push(vec![id(t.site1, t.spin1)?, -id(t.site2, t.spin2)?, 0, 0]);
        }
        // The parser has already reversed the second pair and added any
        // implicit one-body rows. Index their per-sample values on device.
        if data.green_two_ex_indices.len() != data.green_two_ex_terms.len() {
            return Err("unresolved TwoBodyGEx rows".into());
        }
        for &(a, b) in &data.green_two_ex_indices {
            if a.max(b) >= data.green_one_terms.len() {
                return Err("invalid TwoBodyGEx one-body index".into());
            }
            ops.push(vec![0, 5, a as i32, b as i32]);
        }
        for t in &data.green_two_terms {
            ops.push(vec![
                id(t.site1, t.spin1)?,
                -id(t.site2, t.spin2)?,
                id(t.site3, t.spin3)?,
                -id(t.site4, t.spin4)?,
            ]);
        }
        for f in &data.n_body_g {
            ops.push(normal(f)?);
        }
        for &f in &data.anomalous_g {
            ops.push(pair(f)?.to_vec());
        }
        if !data.twist.is_empty() {
            let (indices, phases) = crate::twist::tables(data, sites)?;
            for (row, weights) in indices
                .chunks_exact(2 * sites)
                .zip(phases.chunks_exact(2 * sites))
            {
                let start =
                    i32::try_from(coefficients.len()).map_err(|_| "Twist table too large")?;
                let mut op = vec![0, 4, start];
                op.extend_from_slice(row);
                ops.push(op);
                coefficients.extend(weights.iter().copied().map(Complex64::from));
            }
        }
        if ops.len() > (i32::MAX as usize - 7 - usize::from(p.reweight == 1)) / 2
            || coefficients.iter().any(|z| !z.is_finite())
        {
            return Err("invalid GC operator table".into());
        }
        let nop = ops.len();
        let mut packed = vec![0; nop + 1];
        for (k, product) in ops.into_iter().enumerate() {
            packed[k] = i32::try_from(packed.len()).map_err(|_| "GC operator table too large")?;
            packed.extend(product);
        }
        packed[nop] = i32::try_from(packed.len()).map_err(|_| "GC operator table too large")?;
        Ok(Self {
            seed: crate::resolve_resident_seed(p.rnd_seed, None)?,
            walkers,
            sites,
            initial,
            steps,
            warm,
            saved,
            ops: packed,
            nop,
            nh,
            coefficients,
        })
    }

    #[cfg(test)]
    pub(super) fn run(
        &self,
        exec: &RawExec<'_, '_>,
        free: usize,
        data: &ExpertModeData,
        slater: &SlaterElmFlat<Complex64>,
        replay: Option<&mut Sfmt19937Rng>,
        mut on_save: impl FnMut(&RawExec<'_, '_>, &GeneralGcWalkers, &DeviceBuffer) -> Result<()>,
    ) -> Result<Vec<f64>> {
        let mut chain = self.chain(exec, free, data, replay)?;
        self.run_inner(
            exec,
            data,
            slater,
            &mut chain,
            false,
            None,
            |exec, state, cursors, _| on_save(exec, state, cursors),
        )
        .map(|(v, _)| v)
    }

    /// Use the free-byte count queried on this device just before the raw scope.
    pub(super) fn chain(
        &self,
        exec: &RawExec<'_, '_>,
        free: usize,
        data: &ExpertModeData,
        replay: Option<&mut Sfmt19937Rng>,
    ) -> Result<Chain> {
        let count = self.walkers;
        let (sectors, projected, _) =
            mvmc_core::gc::initial_support(data).map_err(|e| invalid(&e))?;
        let spin = if data.i_flg_orbital_general != 0 {
            -2
        } else {
            projected.map_or(-1, |s| s as i32)
        };
        // One column per walker. Reserve the longest possible bridge path,
        // all C startup attempts and extra rejected bounded draws. The
        // device detects exhaustion instead of discarding a rejection.
        let startup: usize = sectors
            .iter()
            .map(|&n| {
                let limit = if n == 0 || n == 2 * self.sites {
                    1
                } else {
                    100
                };
                limit * (n + usize::from(spin > 0))
            })
            .sum();
        let per_move = match spin {
            -2 => 4,
            -1 => 5,
            _ => (2 * self.sites + 2).max(6),
        };
        // A node after an update can require any even sector. For finite
        // spin, include every eligible sector even if the initial one was fixed.
        let iterations = if data.modpara.vmc_calc_mode == 0 {
            data.modpara.nsr_opt_itr_step as usize
        } else {
            data.modpara.n_data_qty_smp.max(0) as usize
        };
        let startup = if iterations <= 1 {
            startup
        } else if spin > 0 {
            (spin as usize..=self.sites - spin as usize)
                .map(|m| 100 * (2 * m + 1))
                .sum()
        } else {
            100 * (2 * self.sites - 2).max(1)
        };
        let tape = memory::Tape::new(
            self,
            per_move,
            startup + if spin == -2 { 0 } else { 256 },
            if replay.is_some() { iterations } else { 1 },
        )?;
        let words = self.preflight(data, tape, sectors.len(), free)?;
        let state = GeneralGcWalkers::new(exec, self.sites, &vec![&[][..]; count])?;
        let cursors = exec.alloc_bytes(4 * count)?;
        // SFMT replay preserves every unused word between updates. The GPU
        // generator advances continuously and refills one bounded slab per step.
        let (tape, rng) = if let Some(sfmt) = replay {
            let mut host = Vec::new();
            host.try_reserve_exact(words)
                .map_err(|_| invalid("cannot allocate GC replay tape"))?;
            host.extend((0..words).map(|_| sfmt.gen_rand32()));
            (upload(exec, &host)?, None)
        } else {
            let rng = DeviceRng::new(exec, u64::from(self.seed))?;
            let tape = exec.alloc_bytes(4 * words)?;
            (tape, Some(rng))
        };
        Ok(Chain {
            group: None,
            state,
            tape,
            cursors,
            rng,
            fresh: exec.alloc_bytes(4 * (count + 1))?,
            burn_hash: None,
            fixed_endpoints: None,
            starts: upload(exec, &sectors.iter().map(|&n| n as i32).collect::<Vec<_>>())?,
            ops: upload(exec, &self.ops)?,
            coefficients: super::upload_complex(exec, &self.coefficients)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_inner(
        &self,
        exec: &RawExec<'_, '_>,
        data: &ExpertModeData,
        slater: &SlaterElmFlat<Complex64>,
        chain: &mut Chain,
        resume: bool,
        sr: Option<&super::sr::Dense>,
        mut on_save: impl FnMut(
            &RawExec<'_, '_>,
            &GeneralGcWalkers,
            &DeviceBuffer,
            &GeneralGcEndpoints,
        ) -> Result<()>,
    ) -> Result<(Vec<f64>, f64)> {
        let count = self.walkers;
        let Chain {
            group,
            state,
            tape,
            cursors,
            rng,
            starts,
            fixed_endpoints,
            fresh,
            burn_hash,
            ops,
            coefficients,
        } = chain;
        // Release the peer on any error before the first plane exchange,
        // even when the caller retains this chain across SR steps.
        let group = group.take();
        let capacity = tape.byte_len() / 4 / count;
        if let Some(rng) = rng {
            rng.fill_u32(exec, tape, capacity * count)?;
        }
        let hash = mvmc_core::gc::burn_hash(data);
        let unchanged = hash.is_some() && *burn_hash == hash;
        *burn_hash = hash;
        // PhysCal holds the pairing planes fixed across all indexed bins.
        // SR updates replace them, so their scratch stays scoped to one step.
        let mut updated = None;
        let model = if sr.is_some() {
            &mut updated
        } else {
            fixed_endpoints
        };
        if model.is_none() {
            let (projected, triplet) =
                mvmc_core::gc::restored_spin_support(data).map_err(|e| invalid(&e))?;
            let spin = if data.i_flg_orbital_general != 0 {
                -2
            } else {
                projected.map_or(-1, |s| s as i32)
            };
            *model = Some(GeneralGcEndpoints::for_chain(
                exec, state, data, slater, spin, triplet,
            )?);
        }
        let m = model.as_mut().unwrap();
        let (spin, triplet) = (m.spin, m.triplet);
        let weighted = data.modpara.reweight == 1;
        let (fields, local) = self.measurement_shape(data);
        let total = fields
            .checked_add(2 * local)
            .ok_or_else(|| invalid("GC one-body scratch too large"))?
            .checked_mul(count)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("GC sums too large"))?;
        let sums = exec.alloc_f64(total)?;
        let result = exec.alloc_f64(fields + 1)?;
        let error = exec.alloc_bytes(4)?;
        let module = crate::load_module(exec, KERNELS)?;
        let ptr = |buffer: &DeviceBuffer| exec.ptr(buffer).map(Arg::P);
        let grid = ((count as u32).div_ceil(THREADS), 1, 1);
        let walkers = Arg::I(count as i32);
        // SAFETY: one walker per block with its own scratch and bounded
        // tape column. Each sector is even and within the orbital capacity.
        unsafe {
            // Only the chain's fresh counter is reused across bins.
            exec.zero_bytes(exec.ptr(fresh)?, 4)?;
            exec.launch(
                module.function(KERNELS[0])?,
                (count as u32, 1, 1),
                THREADS,
                0,
                &[
                    ptr(&state.current)?,
                    ptr(tape)?,
                    Arg::I(capacity as i32),
                    ptr(cursors)?,
                    ptr(&error)?,
                    Arg::I(state.orbitals),
                    ptr(starts)?,
                    Arg::I((starts.byte_len() / 4) as i32),
                    ptr(&m.slater)?,
                    ptr(&m.scratch)?,
                    ptr(&m.weights)?,
                    Arg::I(m.planes),
                    Arg::I(i32::from(m.empty_zero)),
                    Arg::I(spin),
                    Arg::I(i32::from(triplet)),
                    Arg::I(i32::from(resume)),
                    Arg::I(i32::from(rng.is_none())),
                    Arg::I(i32::from(unchanged)),
                    Arg::I(if data.modpara.gc_init_nelec < 0 {
                        -1
                    } else {
                        data.modpara.gc_init_nelec as i32 & !1
                    }),
                    ptr(fresh)?,
                ],
            )?;
        }
        // Read just the aggregate restart bit, once per update. The common
        // path keeps the single extra sweep without launching a full warmup.
        let mut restarted = [0i32];
        if resume && self.warm > 1 {
            // SAFETY: fresh[0] is the aggregate flag before the per-walker flags.
            unsafe {
                exec.download(&mut restarted, exec.ptr(fresh)?)?;
            }
        }
        let warm = if resume && restarted[0] == 0 {
            1
        } else {
            self.warm
        };
        // Each module acquisition retains a tenferro resource until this
        // scope ends. Reuse both functions across all sweeps and moves.
        let evaluate = module.function(super::endpoints::KERNEL)?;
        let commit = module.function(super::KERNELS[1])?;
        let samples = self.saved * count;
        let grouped = group.is_some();
        let (owned, mut planes) = if let Some((rank, endpoint)) = group {
            let owned = mvmc_core::parallel::partition_range(samples, 2, rank);
            let planes = super::endpoints::Split::new(exec, m, count, rank, endpoint, &module)?;
            (owned, planes)
        } else {
            (0..samples, None)
        };
        for sweep in 0..warm + self.saved {
            let warm_group = if resume && self.warm == 0 && sweep == 0 {
                0 // only restored walkers
            } else if resume && sweep + 1 < warm {
                1 // only reinitialized walkers
            } else {
                -1 // all walkers
            };
            for _ in 0..self.steps {
                // SAFETY: one checked row and cursor per thread. The general
                // path reuses the fixed four-word move with private words.
                unsafe {
                    exec.launch(
                        module.function(KERNELS[4])?,
                        grid,
                        THREADS,
                        0,
                        &[
                            ptr(&state.current)?,
                            ptr(&state.candidate)?,
                            ptr(&state.probabilities)?,
                            ptr(&state.moves)?,
                            ptr(tape)?,
                            Arg::I(capacity as i32),
                            ptr(cursors)?,
                            ptr(&error)?,
                            Arg::I(state.orbitals),
                            walkers,
                            Arg::I(spin),
                            ptr(fresh)?,
                            Arg::I(warm_group),
                        ],
                    )?;
                }
                let proposal = GeneralGcProposal(state);
                if let Some(planes) = &mut planes {
                    planes.evaluate(exec, proposal.0, m)?;
                } else {
                    proposal.evaluate_with(exec, m, evaluate)?;
                }
                proposal.commit_with(exec, m.values(), commit)?;
                // SAFETY: one decision per walker and one sticky i32 flag.
                unsafe {
                    exec.launch(
                        module.function(KERNELS[1])?,
                        grid,
                        THREADS,
                        0,
                        &[ptr(state.decisions())?, ptr(&error)?, walkers],
                    )?;
                }
            }
            if sweep < warm {
                continue;
            }
            // Save the committed row and both endpoint logs before proposal
            // scratch is reused by gc_measure. The production hook is empty.
            on_save(exec, state, cursors, m)?;
            // C vmccal_gc.c partitions the saved rows, independently of
            // the proposal plane ranges. A rank can own an empty window.
            let base = (sweep - warm) * count;
            let begin = owned.start.saturating_sub(base).min(count);
            let end = owned.end.saturating_sub(base).min(count);
            if begin == end {
                continue;
            }
            let sr_args = if let Some(sr) = sr {
                sr.args(exec, (sweep - warm) * count)?
            } else {
                [
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::I(0),
                    Arg::I(0),
                    Arg::I(0),
                    Arg::P(0),
                ]
            };
            // SAFETY: one block per walker, pair products stay within the
            // full spin-orbital capacity, and the proposal scratch is now free for reuse.
            unsafe {
                exec.launch(
                    module.function(KERNELS[2])?,
                    ((end - begin) as u32, 1, 1),
                    THREADS,
                    0,
                    &[
                        ptr(&state.current)?,
                        ptr(&state.candidate)?,
                        ptr(&m.slater)?,
                        ptr(&m.terms)?,
                        ptr(&m.parameters)?,
                        ptr(&m.difference)?,
                        ptr(&m.scratch)?,
                        Arg::I(state.orbitals),
                        Arg::I(m.nterms),
                        Arg::I(m.nproj),
                        Arg::I(m.spin_offset),
                        ptr(&m.weights)?,
                        Arg::I(m.planes),
                        Arg::I(i32::from(m.empty_zero)),
                        Arg::I(spin),
                        Arg::I(i32::from(triplet)),
                        ptr(ops)?,
                        ptr(coefficients)?,
                        Arg::I(self.nh as i32),
                        Arg::I(self.nop as i32),
                        Arg::I(local as i32),
                        ptr(&sums)?,
                        ptr(&error)?,
                        sr_args[0],
                        sr_args[1],
                        sr_args[2],
                        sr_args[3],
                        sr_args[4],
                        sr_args[5],
                        sr_args[6],
                        sr_args[7],
                        if weighted {
                            ptr(m.values())?
                        } else {
                            Arg::P(0)
                        },
                        ptr(state.decisions())?,
                        if let Some(d) = sr {
                            d.weight_args(exec)?[0]
                        } else {
                            Arg::P(0)
                        },
                        Arg::I(begin as i32),
                        walkers,
                    ],
                )?;
            }
        }
        if let Some(planes) = planes {
            planes.finish()?;
        }
        let mut values = vec![0.; fields + 1];
        // SAFETY: each field reads one column of sums. The result has one
        // additional slot for the error flag and download waits for completion.
        unsafe {
            exec.launch(
                module.function(KERNELS[3])?,
                ((fields as u32).div_ceil(THREADS), 1, 1),
                THREADS,
                0,
                &[
                    ptr(&sums)?,
                    ptr(&error)?,
                    ptr(&result)?,
                    Arg::I(fields as i32),
                    walkers,
                    // With divisor one, gc_means returns raw sums including
                    // the final weight field. Normalize once after pooling.
                    Arg::D(if grouped { 1. } else { samples as f64 }),
                    Arg::I(i32::from(weighted && !grouped)),
                    if let Some(d) = sr {
                        d.weight_args(exec)?[1]
                    } else {
                        Arg::P(0)
                    },
                ],
            )?;
            if let Some(d) = sr.filter(|_| !grouped) {
                d.means(exec, &error)?;
            }
            exec.download(&mut values, exec.ptr(&result)?)?;
        }
        let status = values.pop().unwrap() as i32;
        if status & 16 != 0 {
            return Err(invalid(
                "GC restored state is zero without a pair-function change",
            ));
        }
        if status & 2 != 0 {
            return Err(invalid("GC random tape exhausted during bounded draws"));
        }
        // Later kernels can flag nonfinite derivatives after startup has
        // already failed. Report the first failure without a host barrier.
        if status & 4 != 0 {
            return Err(invalid("GC initial sectors exhausted at zero amplitude"));
        }
        if status & 8 != 0 {
            return Err(invalid("GC SR produced a nonfinite log derivative"));
        }
        if status != 0 || values.iter().any(|x: &f64| !x.is_finite()) {
            return Err(invalid("invalid GC endpoint or measurement"));
        }
        let wc = if weighted {
            values.pop().unwrap()
        } else {
            owned.len() as f64
        };
        if !grouped && wc <= 0. {
            return Err(invalid("GC measurement has zero total weight"));
        }
        Ok((values, wc))
    }
}

/// Run the indexed GC PhysCal bins from one continuous chain. Supported sections are
/// OrbitalGeneral or OrbitalAntiParallel, TransSym, Gutzwiller, Jastrow,
/// SpinJastrow, Trans, Coulomb, Hund, PairHop, Exchange, InterAll,
/// NBodyInterAll, AnomalousTerm, AnomalousG, OneBodyG, TwoBodyG, TwoBodyGEx and NBodyG.
pub fn run_gc_physcal(
    backend: &mut CudaEngine,
    namelist: &Path,
    initial: &Path,
    output: GcOutput<'_>,
    sampling: GcSampling,
) -> std::result::Result<(), String> {
    let input = mvmc_core::ExpertInput::parse_namelist(namelist)?;
    let plan = Plan::new(input.data(), sampling)?;
    execute_physcal(backend, input, initial, output, sampling, plan)
}

/// Validate an already parsed Expert input before opening the resident CUDA engine.
pub fn run_gc_physcal_input(
    input: mvmc_core::ExpertInput,
    initial: &Path,
    output: GcOutput<'_>,
    sampling: GcSampling,
    device: usize,
) -> std::result::Result<(), String> {
    let plan = Plan::new(input.data(), sampling)?;
    if input.data().modpara.n_data_qty_smp <= 0 {
        let (mut data, namelist) = input.into_parts();
        plan.load_parameters(&mut data, &namelist, InitialDef::Path(initial.to_owned()))?;
        return Ok(());
    }
    crate::opt::with_runtime(device, |backend| {
        execute_physcal(backend, input, initial, output, sampling, plan)
    })
}

fn execute_physcal(
    backend: &mut CudaEngine,
    input: mvmc_core::ExpertInput,
    initial: &Path,
    output: GcOutput<'_>,
    sampling: GcSampling,
    plan: Plan,
) -> std::result::Result<(), String> {
    let (mut data, namelist) = input.into_parts();
    let (mut state, rng) =
        plan.initialize(&mut data, &namelist, InitialDef::Path(initial.to_owned()))?;
    let mut worker = split::Worker::new(&plan, &data, sampling, rng);
    if data.modpara.nsplit_size == 2 {
        return split::run(backend, worker, &mut state, output);
    }
    for bin in 0..data.modpara.n_data_qty_smp.max(0) as usize {
        let (v, wc) = worker.bin(backend, &state.slater_matrix.slater_elm, bin, None)?;
        write_bin(&data, &mut state, bin, output, &v, wc)?;
    }
    Ok(())
}

fn write_bin(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    bin: usize,
    output: GcOutput<'_>,
    v: &[f64],
    wc: f64,
) -> std::result::Result<(), String> {
    state.energy.wc = wc.into();
    state.energy.etot = Complex64::new(v[0], v[1]);
    state.energy.etot2 = v[2].into();
    state.energy.sztot = v[3].into();
    state.energy.sztot2 = v[4].into();
    state.gc.number = [v[5], v[6]];
    state
        .gc
        .anomalous
        .resize(data.anomalous_g.len(), Complex64::ZERO);
    let mut phys = PhysicalQuantities::zeros(
        data.green_one_terms.len(),
        data.green_two_ex_indices.len(),
        data.green_two_terms.len(),
    );
    phys.phys_n_body_g
        .resize(data.n_body_g.len(), Complex64::ZERO);
    phys.phys_twist.resize(data.twist.len(), Complex64::ZERO);
    let measurements = crate::complex_pairs(&v[7..]).map_err(crate::cuda_error)?;
    for (dst, &z) in phys
        .phys_cis_ajs
        .iter_mut()
        .chain(&mut phys.phys_cis_ajs_ckt_alt)
        .chain(&mut phys.phys_cis_ajs_ckt_alt_dc)
        .chain(&mut phys.phys_n_body_g)
        .chain(&mut state.gc.anomalous)
        .chain(&mut phys.phys_twist)
        .zip(measurements)
    {
        *dst = z;
    }
    state.phys_quantities = Some(phys);
    mvmc_core::io::output_phys_data(data, state, bin, Some(output.directory), output.binary)
        .map_err(|e| e.to_string())
}

#[test]
fn gc_initial_overlays_preserve_rng_and_validate_required_files() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let source = fixtures.join("gc_811/general");
    let list = source.join("namelist.def");
    let mut baseline =
        mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&list, false).unwrap();
    let plan = Plan::new(&baseline, GcSampling::CReplay).unwrap();
    let mut changed = baseline.clone();
    let mut a = plan
        .load_parameters(&mut baseline, &list, InitialDef::None)
        .unwrap();
    let overlay_list = fixtures.join("gc_1201/overlay/namelist.def");
    changed
        .namelist
        .push(("InGutzwiller".into(), "in_gutz.def".into()));
    changed
        .namelist
        .push(("InOrbitalGeneral".into(), "in_orb.def".into()));
    let restart = InitialDef::Path(source.join("initial.def"));
    let mut b = plan
        .load_parameters(&mut changed, &overlay_list, restart.clone())
        .unwrap();
    // Both overrides use exactly representable or directly parsed values.
    assert!((changed.gutzwiller_terms[0].value.re - 0.4).abs() <= f64::EPSILON);
    assert!((changed.slater_params[0].re + 0.5625).abs() <= f64::EPSILON);
    for _ in 0..64 {
        assert_eq!(a.gen_rand32(), b.gen_rand32());
    }
    let missing = InitialDef::Path(source.join("missing.def"));
    assert!(plan
        .load_parameters(&mut changed, &overlay_list, missing)
        .is_err());
    assert!(plan.load_parameters(&mut changed, &list, restart).is_err());
}

#[test]
fn gc_complex_lanes_follow_operator_and_parameter_order() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811/general/namelist.def");
    let mut data =
        mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&file, false).unwrap();
    // The first off-diagonal hopping pair follows four site interactions
    // and two diagonal transfers. GC uses the negative transfer coefficient.
    data.transfer_terms[2].value = Complex64::new(1., 0.5);
    data.transfer_terms[3].value = Complex64::new(1., -0.5);
    let plan = Plan::new(&data, GcSampling::CReplay).unwrap();
    let coefficients = crate::interleaved(&plan.coefficients).unwrap();
    assert_eq!(&coefficients[12..16], &[-1., -0.5, -1., 0.5]);

    plan.initialize(&mut data, &file, InitialDef::Auto).unwrap();
    data.slater_params[0] = Complex64::new(-3., 4.);
    data.slater_params[1] = Complex64::new(5., -6.);
    let packed = mvmc_core::pack_parameters(&data).unwrap();
    let lanes = crate::interleaved(&packed).unwrap();
    let first = 2 * data.projection_layout().n_proj;
    assert_eq!(&lanes[first..first + 4], &[-3., 4., 5., -6.]);
}

#[test]
fn gc_clock_seed_is_shared_by_sfmt_and_the_resident_plan() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        root.join("namelist.def"),
        false,
    )
    .unwrap();
    data.modpara.rnd_seed = -1;
    let plan = Plan::new(&data, GcSampling::Xorwow { walkers: 8 }).unwrap();
    let mut fixed = data.clone();
    fixed.modpara.rnd_seed = i64::from(plan.seed);
    let replay = Plan::new(&fixed, GcSampling::CReplay).unwrap();
    let initial = root.join("initial.def");
    let mut clock_rng = plan
        .load_parameters(
            &mut data,
            &root.join("namelist.def"),
            InitialDef::Path(initial.clone()),
        )
        .unwrap();
    let mut replay_rng = replay
        .load_parameters(
            &mut fixed,
            &root.join("namelist.def"),
            InitialDef::Path(initial),
        )
        .unwrap();
    assert_eq!(data.modpara.rnd_seed, fixed.modpara.rnd_seed);
    for _ in 0..64 {
        assert_eq!(clock_rng.gen_rand32(), replay_rng.gen_rand32());
    }
    for seed in [0, u32::MAX] {
        fixed.modpara.rnd_seed = i64::from(seed);
        assert_eq!(Plan::new(&fixed, GcSampling::CReplay).unwrap().seed, seed);
    }
    fixed.modpara.rnd_seed += 1;
    assert!(Plan::new(&fixed, GcSampling::CReplay).is_err());
    assert!(crate::resolve_resident_seed(1, Some(-1)).is_err());
}

#[test]
fn general_gc_physcal_rejects_unsupported_inputs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        root.join("namelist.def"),
        false,
    )
    .unwrap();
    Plan::new(&data, GcSampling::CReplay).unwrap();
    data.modpara.n_data_qty_smp = 2;
    data.modpara.nsplit_size = 2;
    Plan::new(&data, GcSampling::CReplay).unwrap();
    data.modpara.vmc_calc_mode = 0;
    Plan::sampling(&data, GcSampling::CReplay).unwrap();
    data.modpara.vmc_calc_mode = 1;
    data.modpara.nsplit_size = 3;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
    data.modpara.nsplit_size = 1;
    Plan::new(&data, GcSampling::CReplay).unwrap();
    data.modpara.n_data_idx_start = i64::MAX;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
    data.modpara.n_data_idx_start = 1;
    for count in [i64::MIN, -1, 0] {
        data.modpara.n_data_qty_smp = count;
        Plan::new(&data, GcSampling::CReplay).unwrap();
    }
    data.modpara.n_data_qty_smp = 1;
    for walkers in [0, 3, 65] {
        assert!(Plan::new(&data, GcSampling::Xorwow { walkers }).is_err());
    }
    data.namelist.push(("Unsupported".into(), "v.def".into()));
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
    data.namelist.pop();
    data.modpara.nmp_trans = 0;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
    data.modpara.nmp_trans = -1;
    data.modpara.vmc_calc_mode = 0;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
}

#[test]
#[ignore = "requires CUDA, reinitialize a node alongside a valid restored row"]
fn gc_restore_mixed_rows_follow_c_tape() {
    use super::tests::download;
    use tenferro_gpu::cuda::cuda_devices;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (kind, fixture, node, valid) in [
        ("ap", "gc_822/ap_retry", [2, 3, 6, 7], [0, 4]),
        ("s1", "gc_811/s1", [0, 1, 4, 5], [2, 7]),
    ] {
        let input = root.join("gc_811").join(kind);
        let path = root.join(fixture);
        let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            input.join("namelist.def"),
            false,
        )
        .unwrap();
        // Both rows receive the same independent copy of the C tape. The
        // forced node has N=4, the first sector in the original reference.
        data.modpara.nvmc_sample *= 2;
        let mut plan = Plan::new(&data, GcSampling::Xorwow { walkers: 2 }).unwrap();
        let (state, rng) = plan
            .initialize(
                &mut data,
                &input.join("namelist.def"),
                InitialDef::Path(path.join("initial.def")),
            )
            .unwrap();
        let run = |backend: &mut CudaEngine, plan: &Plan, unchanged: bool| {
            let free = crate::device_free_bytes(backend).unwrap();
            with_kernel_exec(backend, "test.gc.restore", |exec| {
                let mut chain = plan.chain(exec, free, &data, Some(&mut rng.clone()))?;
                chain.state = GeneralGcWalkers::new(exec, 4, &[&node, &valid])?;
                let mut tape = rng.clone();
                let words: Vec<_> = (0..chain.tape.byte_len() / 8)
                    .flat_map(|_| [tape.gen_rand32(); 2])
                    .collect();
                chain.tape = upload(exec, &words)?;
                chain.cursors = upload(exec, &[0i32; 2])?;
                if unchanged {
                    chain.burn_hash = mvmc_core::gc::burn_hash(&data);
                }
                let mut out = Vec::new();
                plan.run_inner(
                    exec,
                    &data,
                    &state.slater_matrix.slater_elm,
                    &mut chain,
                    true,
                    None,
                    |exec, walkers, cursors, _| {
                        out.push((
                            download::<i32>(exec, walkers.current())?,
                            download::<i32>(exec, cursors)?,
                        ));
                        Ok(())
                    },
                )?;
                Ok(out)
            })
        };
        let rows = run(&mut backend, &plan, false).unwrap();
        let expected = std::fs::read_to_string(path.join("expected/state.txt")).unwrap();
        let samples: Vec<_> = expected
            .lines()
            .filter_map(|s| s.strip_prefix("SAMPLE "))
            .collect();
        assert_eq!(rows.len(), samples.len());
        for ((row, _), sample) in rows.iter().zip(samples) {
            let n = row[0] as usize;
            let labels: Vec<_> = sample
                .split_whitespace()
                .skip(1)
                .take(n + 1)
                .map(|v| v.parse::<i32>().unwrap())
                .collect();
            assert_eq!(row[..=n], labels, "{kind}");
        }
        let words = std::fs::read_to_string(path.join("expected/rng.txt")).unwrap();
        let draws = words
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u128>()
            .unwrap();
        assert_eq!(
            rng.words_consumed() + rows.last().unwrap().1[0] as u128,
            draws
        );
        if kind == "s1" {
            let err = run(&mut backend, &plan, true).unwrap_err();
            assert!(err.to_string().contains("without a pair-function change"));
        }
        // Reinitialization with zero warmup leaves the valid row's one
        // extra sweep unchanged, including its cursor at every sample.
        plan.warm = 0;
        let cold = run(&mut backend, &plan, false).unwrap();
        assert!(cold[0].1[0] < rows[0].1[0]);
        for ((a, ca), (b, cb)) in rows.iter().zip(cold) {
            assert_eq!(a[17..], b[17..]);
            assert_eq!(ca[1], cb[1]);
        }
    }
}

#[test]
#[ignore = "requires CUDA, restored S=1 leaves the initial sector after a pure-triplet update"]
fn gc_restore_triplet_uses_nearest_permitted_sector() {
    use super::tests::download;
    use tenferro_gpu::cuda::cuda_devices;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let input = root.join("gc_811/s1");
    let path = root.join("gc_822/s1_restore");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        input.join("namelist.def"),
        false,
    )
    .unwrap();
    data.modpara.gc_init_nelec = 4;
    let plan = Plan::new(&data, GcSampling::CReplay).unwrap();
    let (mut state, mut rng) = plan
        .initialize(&mut data, &input.join("namelist.def"), InitialDef::Auto)
        .unwrap();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let reference = std::fs::read_to_string(path.join("state.txt")).unwrap();
    let mut rows = reference.lines().filter_map(|s| s.strip_prefix("SAMPLE "));
    let free = crate::device_free_bytes(&backend).unwrap();
    with_kernel_exec(&mut backend, "test.gc.triplet", |exec| {
        let mut chain = plan.chain(exec, free, &data, Some(&mut rng))?;
        chain.state = GeneralGcWalkers::new(exec, 4, &[&[0, 1, 4, 6]])?;
        chain.cursors = upload(exec, &[0i32])?;
        chain.burn_hash = mvmc_core::gc::burn_hash(&data);
        assert!(
            mvmc_core::initial_params::read_initial_def(&mut data, path.join("initial.def"))
                .unwrap()
        );
        mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        // Binding N=4 would reject a first start. Recovery may change N.
        assert!(mvmc_core::gc::initial_support(&data).is_err());
        plan.run_inner(
            exec,
            &data,
            &state.slater_matrix.slater_elm,
            &mut chain,
            true,
            None,
            |exec, walkers, _, _| {
                let row = download::<i32>(exec, walkers.current())?;
                let n = row[0] as usize;
                let labels: Vec<_> = rows
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .skip(1)
                    .take(n + 1)
                    .map(|v| v.parse::<i32>().unwrap())
                    .collect();
                assert_eq!(row[..=n], labels);
                Ok(())
            },
        )?;
        Ok(())
    })
    .unwrap();
    assert!(rows.next().is_none());
}

#[test]
fn gc_twist_requires_coordinates_and_ordinary_physcal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_954");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        root.join("namelist.def"),
        false,
    )
    .unwrap();
    Plan::new(&data, GcSampling::CReplay).unwrap();
    data.modpara.lanczos_mode = 1;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
    data.modpara.lanczos_mode = 0;
    data.lattice = None;
    assert!(Plan::new(&data, GcSampling::CReplay).is_err());
}

#[test]
#[ignore = "requires CUDA, GC committed endpoints and nonunit weights"]
fn gc_reweight_preserves_rng_and_weights_all_observables() {
    use super::tests::download;
    use tenferro_gpu::cuda::cuda_devices;
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for fixture in ["gc_811/general", "gc_811/s1", "gc_954"] {
        let root = fixtures.join(fixture);
        let initial = if fixture == "gc_954" {
            fixtures.join("gc_811/general")
        } else {
            root.clone()
        }
        .join("initial.def");
        let mut run = |samples, reweight, shift: f64| {
            let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
                root.join("namelist.def"),
                false,
            )
            .unwrap();
            data.modpara.reweight = reweight;
            data.modpara.nvmc_sample = samples;
            let plan = Plan::new(&data, GcSampling::CReplay).unwrap();
            let (state, mut rng) = plan
                .initialize(
                    &mut data,
                    &root.join("namelist.def"),
                    InitialDef::Path(initial.clone()),
                )
                .unwrap();
            let free = crate::device_free_bytes(&backend).unwrap();
            with_kernel_exec(&mut backend, "gc.reweight", |exec| {
                let mut chain = plan.chain(exec, free, &data, Some(&mut rng))?;
                let mut trace = Vec::new();
                let (means, wc) = plan.run_inner(
                    exec,
                    &data,
                    &state.slater_matrix.slater_elm,
                    &mut chain,
                    false,
                    None,
                    |exec, walkers, cursors, m| {
                        let decision = download::<i32>(exec, walkers.decisions())?[0];
                        trace.push((
                            download::<i32>(exec, walkers.current())?,
                            decision,
                            download::<i32>(exec, cursors)?[0],
                        ));
                        if trace.len() <= 32 && shift != 0. {
                            // Change only the committed endpoint after the decision.
                            let mut logs = download::<f64>(exec, m.values())?;
                            logs[2 * decision as usize] -= shift;
                            // SAFETY: write back the exact endpoint allocation.
                            unsafe { exec.upload(exec.ptr(m.values())?, &logs)? };
                        }
                        Ok(())
                    },
                )?;
                Ok((means, wc, trace))
            })
        };
        let (all, _, original) = run(64, 0, 0.).unwrap();
        let (prefix, _, _) = run(32, 0, 0.).unwrap();
        let (actual, wc, trace) = run(64, 1, std::f64::consts::LN_2).unwrap();
        assert_eq!(trace, original, "{fixture}");
        assert!(trace.iter().any(|r| r.1 == 0) && trace.iter().any(|r| r.1 == 1));
        // First 32 weights become four, last 32 stay one. Allow for
        // roundoff in the shifted log amplitudes and 64-term reduction.
        assert!((wc - 160.).abs() < 2e-11, "{fixture} Wc={wc}");
        for (i, (&full, first)) in all.iter().zip(prefix).enumerate() {
            let expected = (2. * full + 3. * first) / 5.;
            assert!(
                (actual[i] - expected).abs() < 1e-12 * (1. + expected.abs()),
                "{fixture} row {i}: {} vs {expected}",
                actual[i]
            );
        }
        assert!(run(64, 1, 1000.)
            .unwrap_err()
            .to_string()
            .contains("invalid GC"));
    }
}

#[test]
#[ignore = "requires CUDA, resident GC reweighting across eight XORWOW chains"]
fn gc_reweight_keeps_xorwow_measurements_resident() {
    use tenferro_ext::raw_exec::raw_exec_counters;
    use tenferro_gpu::cuda::cuda_devices;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_952");
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut run = |reweight| {
        let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            root.join("namelist.def"),
            false,
        )
        .unwrap();
        data.modpara.reweight = reweight;
        let plan = Plan::new(&data, GcSampling::Xorwow { walkers: 8 }).unwrap();
        let (state, _) = plan
            .initialize(&mut data, &root.join("namelist.def"), InitialDef::Auto)
            .unwrap();
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        let free = crate::device_free_bytes(&backend).unwrap();
        let (v, wc) = with_kernel_exec(&mut backend, "gc.multi.reweight", |exec| {
            let mut chain = plan.chain(exec, free, &data, None)?;
            plan.run_inner(
                exec,
                &data,
                &state.slater_matrix.slater_elm,
                &mut chain,
                false,
                None,
                |_, _, _, _| Ok(()),
            )
        })
        .unwrap();
        let counters = raw_exec_counters() - before;
        eprintln!(
            "GC reweight={reweight} 8 walkers {:?} {counters:?}",
            start.elapsed()
        );
        assert_eq!(counters.download_calls, 1);
        assert_eq!(counters.download_bytes, 576 + reweight as u64 * 8);
        assert!((wc - data.modpara.nvmc_sample as f64).abs() < 1e-12);
        (v, counters)
    };
    let (unweighted, before) = run(0);
    let (weighted, after) = run(1);
    assert_eq!(before.upload_calls, after.upload_calls);
    assert_eq!(before.upload_bytes, after.upload_bytes);
    assert_eq!(before.synchronizations, after.synchronizations);
    // The saved and measured labels coincide on these full rebuilds.
    for (a, b) in unweighted.iter().zip(weighted) {
        assert!((a - b).abs() < 1e-13 * (1. + a.abs()));
    }
}
