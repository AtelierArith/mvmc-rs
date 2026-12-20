//! Resident first-step stabilized GC Lanczos with compact or streamed powers.
mod rows;
mod split;
use crate::stabilized::split::{FitChannel, Worker};
use mvmc_core::{
    lanczos::{StabilizedFit, StabilizedStatistics},
    ExpertInput, ExpertModeData, VmcOptimizationState,
};
use num_complex::Complex64 as C;
use split::{Handoff, Rank};
use std::path::Path;
use tenferro_ext::raw_exec::{with_kernel_exec, Arg, DeviceBuffer};
use tenferro_gpu::cuda::CudaEngine;

macro_rules! gc_source {
    ($sites:literal, $shared:literal) => {
        concat!(
            "constexpr int gc_side = 2 * ",
            $sites,
            "; constexpr int gc_shared = 2 * ",
            $shared,
            ";\n",
            include_str!("../pfaffian_panel.cuh"),
            "\n",
            include_str!("../resident_complex.cuh"),
            "\n",
            include_str!("../stabilized_chain.cuh"),
            "\n",
            include_str!("../stabilized_moments.cuh"),
            "\n",
            include_str!("../stabilized_potential.cuh"),
            "\n",
            include_str!("../stabilized_occupation.cuh"),
            "\n",
            include_str!("lanczos_rows.cuh"),
            "\n",
            include_str!("../stabilized_reduce.cuh"),
            "\n",
            include_str!("lanczos_reduce.cuh"),
            "\n",
            include_str!("../stabilized_ess.cuh"),
            "\n",
            include_str!("../stabilized_pfaffian.cuh"),
            "\n",
            include_str!("lanczos.cu")
        )
    };
}
const KERNELS: &[&str] = &[
    "gc_pl_base",
    "gc_pl_powers",
    "gc_pl_measure",
    "gc_pl_final",
    "gc_pl_fit",
    "combine_stabilized_pilot",
    "reduce_stabilized",
    "gc_pl_reduce_final",
];
const TABLE_SITES: usize = 10;
const CHECKPOINT: usize = 11;

/// Input for 1-16383 site stabilized GC bins, general or antiparallel.
pub struct GcLanczos {
    model: Vec<f64>,
    streamed: bool,
    sites: usize,
    #[cfg(feature = "gc-refinement")]
    exact: Box<(ExpertModeData, VmcOptimizationState)>,
    planes: i32,
    chains: usize,
    samples: usize,
    blocks: usize,
    warm: u64,
    interval: u64,
    bins: crate::stabilized::Bins,
}

/// Final energy estimates, shared tenferro fit and fixed-coefficient particle statistics.
pub struct GcLanczosReport {
    pub chains: usize,
    /// Samples per chain.
    pub samples: usize,
    pub blocks: usize,
    pub fit: StabilizedFit,
    pub statistics: StabilizedStatistics,
    pub effective_samples: f64,
    pub tau_int: f64,
    pub number_report: String,
    /// Number of ambiguous proposals sent to the CPU exact evaluator.
    pub refinements: usize,
}

impl GcLanczosReport {
    /// Indexed pl_out table in CPU PhysCal format.
    pub fn format_report(&self) -> String {
        self.fit.format_report(
            &self.statistics,
            self.chains,
            self.samples,
            self.effective_samples,
            None,
        )
    }
}

type RefinementRequest = (Vec<u64>, Vec<u64>, u64, bool);

#[derive(Default)]
struct Diagnostics {
    trace: Vec<u64>,
    request_chains: Vec<usize>,
    requests: Vec<RefinementRequest>,
    scales: [f64; 3],
    matrices: Vec<C>,
}

impl GcLanczos {
    /// Resolved seed shared by all chains and bins, before domain separation.
    pub fn base_seed(&self) -> u32 {
        self.bins.base_seed
    }

    /// Load an Expert input with fixed variational parameters.
    pub fn from_input(input: ExpertInput, restart: &Path) -> Result<Self, String> {
        Self::from_input_with_chains(input, restart, 1)
    }

    /// Run one independent chain per C rank group, with a common fit per bin.
    pub fn from_input_with_chains(
        input: ExpertInput,
        restart: &Path,
        chains: usize,
    ) -> Result<Self, String> {
        let (data, _, model) = input.load_fixed_phys_cal_with_model(restart)?;
        Self::build(data, model, TABLE_SITES, chains)
    }

    #[cfg(test)]
    fn prepare(data: ExpertModeData) -> Result<Self, String> {
        Self::prepare_with_limit(data, TABLE_SITES)
    }

    #[cfg(test)]
    fn prepare_with_limit(data: ExpertModeData, limit: usize) -> Result<Self, String> {
        Self::prepare_chains(data, limit, 1)
    }

    #[cfg(test)]
    fn prepare_chains(data: ExpertModeData, limit: usize, chains: usize) -> Result<Self, String> {
        Self::build(data, None, limit, chains)
    }

    fn build(
        mut data: ExpertModeData,
        model: Option<mvmc_core::lanczos::ClassicHamiltonian>,
        limit: usize,
        chains: usize,
    ) -> Result<Self, String> {
        let p = &data.modpara;
        if !p.grand_canonical
            || p.vmc_calc_mode != 1
            || p.lanczos_mode != 1
            || p.lanczos_estimator_mode != 1
            || p.lanczos_step != 1
            || !(1..=crate::stabilized::MAX_SITES).contains(&p.nsite)
            || data.independent_lanczos()
        {
            return Err(
                "resident stabilized GC requires a first-step PhysCal input with 1-16383 sites"
                    .into(),
            );
        }
        // Both row representations and optional refinement use the model
        // prepared at load time. Direct programmatic inputs still need both checks.
        let mut model = match model {
            Some(model) => model,
            None => mvmc_core::validation::prepare_phys_cal(&data)?
                .ok_or("missing stabilized GC model")?,
        };
        model.swap_terms(&mut data);
        drop(model);
        let p = &data.modpara;
        let sites = p.nsite as usize;
        let orbitals = 2 * sites;
        let streamed = sites > limit.min(TABLE_SITES);
        let samples = usize::try_from(p.nvmc_sample).map_err(|_| "invalid GC sample count")?;
        let bins = crate::stabilized::Bins::new(&data)?;
        let (total, blocks) = bins.block_layout(samples, chains)?;
        if total > i32::MAX as usize {
            return Err("GC NVMCSample × chains exceeds the CUDA index range".into());
        }
        let (warm, interval) = crate::stabilized::proposal_schedule(p)?;
        let general = data.i_flg_orbital_general != 0;
        let plane_width = 2 * (orbitals * orbitals + 1);
        let planes = p
            .nmp_trans
            .unsigned_abs()
            .checked_mul(p.nsp_gauss_leg as u64)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&n| n > 0 && n <= (i32::MAX - 4 - sites as i32) / plane_width as i32)
            .ok_or("invalid GC plane count")?;
        mvmc_core::qp::init_qp_weight(&mut data);
        let mut state =
            VmcOptimizationState::zeros(sites, sites, 0, 0, planes as usize, 0, true, general);
        if general {
            mvmc_core::slater_update::update_slater_elm_fsz(&mut data, &mut state);
        } else {
            mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        }
        let (sectors, spin, triplet) = mvmc_core::gc::initial_support(&data)?;
        // Three control words and room for every even particle count.
        let mut model = vec![0.; sites + 4];
        model[0] = if general {
            -2.
        } else {
            spin.map_or(-1., |s| s as f64)
        };
        model[1] = f64::from(triplet);
        model[2] = sectors.len() as f64;
        for (dst, n) in model[3..].iter_mut().zip(sectors) {
            *dst = n as f64;
        }
        let weights = &data
            .qp_weights
            .as_ref()
            .ok_or("missing GC weights")?
            .qp_full_weight;
        if weights.len() != planes as usize {
            return Err("GC plane count mismatch".into());
        }
        crate::stabilized::pack_planes(&mut model, &state.slater_matrix, true, weights)?;
        if streamed {
            rows::pack(&data, &state, &mut model)?;
        } else {
            let states = 1usize << orbitals;
            // Reuse the physical GC visitor. Every state is ordered by increasing
            // spin-orbital label. Odd and spin-incompatible keys have no rows.
            let base = model.len();
            model.resize(base + 3 * states + 1, 0.);
            model[base + states..base + 2 * states].fill(1.);
            let keys = (0usize..states).filter(|&k| {
                k.count_ones() % 2 == 0
                    && (general
                        || (k & ((1 << sites) - 1)).count_ones() == (k >> sites).count_ones())
            });
            let configurations = keys
                .clone()
                .map(|key| (0..orbitals).filter(|i| key & (1 << i) != 0).collect());
            let mut valid = keys;
            let mut next = 0;
            let mut terms = 0;
            mvmc_core::gc::visit_stabilized_rows(
                &data,
                &state,
                configurations,
                |projection, forbidden, row| {
                    let key = valid.next().expect("one callback per supplied state");
                    model[base + key] = projection;
                    model[base + states + key] = f64::from(forbidden);
                    model[base + 2 * states + next..=base + 2 * states + key].fill(terms as f64);
                    next = key + 1;
                    for (labels, z) in row {
                        if z == C::ZERO {
                            continue;
                        }
                        let target = labels.iter().fold(0usize, |key, &i| key | (1 << i));
                        model.extend([target as f64, z.re, z.im]);
                        terms += 1;
                    }
                },
            )?;
            model[base + 2 * states + next..=base + 3 * states].fill(terms as f64);
        }
        if model.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite GC Lanczos model".into());
        }
        Ok(Self {
            model,
            streamed,
            sites,
            #[cfg(feature = "gc-refinement")]
            exact: Box::new((data, state)),
            planes,
            chains,
            samples,
            blocks,
            warm,
            interval,
            bins,
        })
    }

    /// Run the pilot, coefficient and final chains. Only block-level
    /// statistics, fitted coefficients and ambiguous decisions cross the host boundary.
    pub fn run(&self, engine: &mut CudaEngine) -> Result<GcLanczosReport, String> {
        self.execute(engine, None, None)
    }

    /// Stream completed reports in C file-index order, stopping on the first error.
    pub fn run_bins(
        &self,
        engine: &mut CudaEngine,
        mut write: impl FnMut(i64, GcLanczosReport) -> Result<(), String>,
    ) -> Result<(), String> {
        for index in self.bins.indices() {
            let report = self
                .execute(engine, Some(index), None)
                .map_err(|e| format!("stabilized bin {index}: {e}"))?;
            write(index, report)?;
        }
        Ok(())
    }

    // Coefficients, block energies and status, then histogram and block triples.
    fn output_len(&self) -> usize {
        37 + 2 * self.sites + 1 + 16 * 3
    }

    fn words(&self) -> usize {
        self.sites.div_ceil(32)
    }

    fn request_masks(request: &[f64], count: usize) -> [Vec<u64>; 2] {
        [0, 1].map(|k| {
            let mut words = vec![request[33 + k].to_bits()];
            for w in 1..count {
                words.push(request[37 + 2 * (w - 1) + k].to_bits());
            }
            words
        })
    }

    #[cfg(feature = "gc-refinement")]
    fn refine(&self, fit: &StabilizedFit, request: &[f64]) -> Result<Option<(f64, C)>, String> {
        let (data, state) = self.exact.as_ref();
        mvmc_core::gc::refine_stabilized_move(
            data,
            state,
            fit,
            [request[0], request[1]],
            Self::request_masks(request, self.words())
                .each_ref()
                .map(Vec::as_slice),
            request[35],
        )
    }

    #[cfg(not(feature = "gc-refinement"))]
    fn refine(&self, _: &StabilizedFit, _: &[f64]) -> Result<Option<(f64, C)>, String> {
        Err("GC numeric zero in final Lanczos chain requires refinement".into())
    }

    fn execute(
        &self,
        engine: &mut CudaEngine,
        index: Option<i64>,
        trace: Option<&mut Diagnostics>,
    ) -> Result<GcLanczosReport, String> {
        self.execute_worker(engine, index, trace, None)
            .map(Option::unwrap)
    }

    fn execute_worker(
        &self,
        engine: &mut CudaEngine,
        index: Option<i64>,
        mut trace: Option<&mut Diagnostics>,
        mut rank: Option<Rank>,
    ) -> Result<Option<GcLanczosReport>, String> {
        let peer = rank.as_ref().is_some_and(|r| r.worker.is_peer());
        let assigned = |n| mvmc_core::parallel::partition_range(n, 2, usize::from(peer));
        let shared = self.chains == 1 && rank.is_some();
        let chains = if self.chains > 1 && rank.is_some() {
            assigned(self.chains)
        } else {
            0..self.chains
        };
        let bins = if shared {
            assigned(self.blocks)
        } else {
            0..self.blocks
        };
        let seed = self.bins.execution_seed(index)?;
        let mut matrices = vec![C::ZERO; self.blocks * 12];
        // One block cooperates on each requested endpoint in streamed mode.
        let states = if self.streamed {
            self.samples
        } else {
            1usize << (2 * self.sites)
        };
        // A GC chain can reach full occupation, independent of the initial
        // sector. Reuse one device matrix after the sample series for
        // endpoints beyond the static shared-memory limit.
        let (source, shared_sites) = crate::stabilized::stabilized_kernel!(self.sites, gc_source);
        let scratch = if self.sites > shared_sites {
            2 * (2 * self.sites).pow(2)
        } else {
            0
        };
        // Even a dilute chain proposes dense sectors in uniform moves.
        // Use multiple warps for their trailing Pfaffian updates.
        let threads = if self.streamed && self.sites <= 256 {
            32
        } else {
            256
        };
        let streamed_planes = Arg::I(if self.streamed { self.planes } else { 0 });
        let output_len = self.output_len();
        let extra = 2 * (self.words() - 1);
        let total = self.samples * self.chains;
        let trace_len = 2 * total * (self.words() + 2);
        let grid = (self.chains as u32, 1, 1);
        let series_stride = i32::try_from(self.samples + scratch)
            .map_err(|_| "GC sample and Pfaffian workspace stride exceeds i32")?;
        // The pilot needs words + 2 slots. A suspended final chain
        // repurposes the same tail for CHECKPOINT + 2*(words - 1).
        let output_stride = output_len + CHECKPOINT + extra;
        let report_offset = if self.chains == 1 {
            0
        } else {
            self.chains * output_stride
        };
        let allocation = self.chains * output_stride + usize::from(self.chains > 1) * output_len;
        let strides = [Arg::I(series_stride), Arg::I(output_stride as i32)];
        let schedule = [
            Arg::I(self.sites as i32),
            Arg::I(self.samples as i32),
            Arg::L(self.warm as i64),
            Arg::L(self.interval as i64),
            Arg::I((total / self.blocks) as i32),
            Arg::L(seed as i64),
        ];
        let (model, table, errors, series, output, debug) =
            with_kernel_exec(engine, "gc.pl.measure", |exec| {
                let module = crate::load_module(exec, &source, KERNELS)?;
                // SAFETY: self.model stays immutable through the kernel scope's
                // terminal synchronization, including on submission errors.
                let model = unsafe { exec.upload_f64(&self.model)? };
                let table = exec.alloc_f64(9 * if self.streamed { total } else { states })?;
                let errors = exec.alloc_f64(if self.streamed { 1 } else { 3 * states })?;
                let series = exec.alloc_f64(self.chains * series_stride as usize)?;
                let output = exec.alloc_f64(allocation)?;
                let debug = trace
                    .is_some()
                    .then(|| exec.alloc_bytes(trace_len * 8))
                    .transpose()?;
                let blocks = exec.alloc_f64(self.chains * 2 * matrices.len())?;
                let ptr = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
                let base = [
                    ptr(&model)?,
                    Arg::I(self.planes),
                    Arg::I(self.sites as i32),
                    ptr(&table)?,
                    ptr(&errors)?,
                ];
                let mut args = vec![ptr(&model)?, ptr(&table)?];
                args.extend(schedule);
                args.extend([
                    ptr(&series)?,
                    ptr(&output)?,
                    ptr(&blocks)?,
                    Arg::P(
                        debug
                            .as_ref()
                            .map(|b| exec.ptr(b))
                            .transpose()?
                            .unwrap_or(0),
                    ),
                ]);
                args.push(streamed_planes);
                args.extend(strides);
                args.extend([
                    Arg::I(chains.start as i32),
                    Arg::I(chains.end as i32),
                    Arg::I(bins.start as i32),
                    Arg::I(bins.end as i32),
                ]);
                // SAFETY: Compact tables have three values and bounds per key.
                // Streaming stores three values per sample and keeps errors local.
                // Each statistical block holds 12 ordered complex sums.
                unsafe {
                    if !self.streamed {
                        exec.launch(
                            module.function("gc_pl_base")?,
                            (states as u32, 1, 1),
                            32,
                            0,
                            &base,
                        )?;
                        // Stream ordering makes all H^j rows visible to H^(j+1).
                        for step in 1..=2 {
                            let mut power = base.to_vec();
                            power.push(Arg::I(step));
                            exec.launch(
                                module.function("gc_pl_powers")?,
                                (states.div_ceil(256) as u32, 1, 1),
                                256,
                                0,
                                &power,
                            )?;
                        }
                    }
                    // Multiple groups checkpoint their pilot on-device before
                    // a stream-ordered reduction makes the common scales visible.
                    if self.chains > 1 {
                        args.push(Arg::I(1));
                        exec.launch(module.function("gc_pl_measure")?, grid, threads, 0, &args)?;
                        args.pop();
                        if let Some(r) = &mut rank {
                            r.rows(exec, &output, self.chains, output_stride, true)?;
                        }
                        exec.launch(
                            module.function("combine_stabilized_pilot")?,
                            (1, 1, 1),
                            32,
                            0,
                            &[
                                ptr(&output)?,
                                Arg::I(self.chains as i32),
                                Arg::I(self.samples as i32),
                                Arg::I(output_stride as i32),
                                Arg::I(3),
                            ],
                        )?;
                    }
                    args.push(Arg::I(0));
                    exec.launch(module.function("gc_pl_measure")?, grid, threads, 0, &args)?;
                    if let Some(r) = &mut rank {
                        r.worker.exchange(
                            exec,
                            &blocks,
                            false,
                            if shared { self.blocks } else { self.chains },
                        )?;
                    }
                    if !peer {
                        if self.chains > 1 {
                            exec.launch(
                                module.function("reduce_stabilized")?,
                                (1, 1, 1),
                                256,
                                0,
                                &[
                                    ptr(&blocks)?,
                                    Arg::I(self.chains as i32),
                                    Arg::I((2 * matrices.len()) as i32),
                                    Arg::I(0),
                                    Arg::I(0),
                                ],
                            )?;
                        }
                        exec.download(&mut matrices, exec.ptr(&blocks)?)?;
                    }
                }
                Ok((model, table, errors, series, output, debug))
            })
            .map_err(crate::cuda_error)?;
        // One replicated chain splits the ordered moment blocks. Only the
        // root runs its final chain, including any exact refinement.
        if shared {
            if peer {
                return Ok(None);
            }
            rank = None;
        }
        let (fit, coefficients) =
            if let Some(FitChannel::Peer(rx)) = rank.as_ref().map(|r| &r.worker.side) {
                (None, rx.recv().map_err(|_| "GC root fit failed")?)
            } else {
                if matrices.iter().any(|z| !z.is_finite()) {
                    return Err("nonfinite GC amplitude or exhausted spin sectors".into());
                }
                let fit = StabilizedFit::from_blocks(2, &matrices)?;
                if let Some(FitChannel::Root(tx)) = rank.as_ref().map(|r| &r.worker.side) {
                    tx.send(fit.coeff.clone()).map_err(|_| "GC peer closed")?;
                }
                let coefficients = fit.coeff.clone();
                (Some(fit), coefficients)
            };
        let coefficient_lanes = crate::interleaved(&coefficients)?;
        let mut result = vec![0f64; output_len];
        let mut refinements = 0;
        with_kernel_exec(engine, "gc.pl.final", |exec| {
            let module = crate::load_module(exec, &source, KERNELS)?;
            // SAFETY: the owning coefficients outlive this synchronizing
            // scope. The kernels read each adjacent pair as one rcx.
            let coeff = unsafe { exec.upload_f64(coefficient_lanes)? };
            let ptr = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
            if !self.streamed {
                // SAFETY: each thread reads its three powers and error bounds
                // before reusing the first slot of that same row. The fit has
                // two coefficients and the first two output words are scales.
                unsafe {
                    exec.launch(
                        module.function("gc_pl_fit")?,
                        (states.div_ceil(256) as u32, 1, 1),
                        256,
                        0,
                        &[
                            ptr(&table)?,
                            ptr(&errors)?,
                            Arg::I(states as i32),
                            ptr(&coeff)?,
                            ptr(&output)?,
                        ],
                    )?;
                }
            }
            let mut args = vec![ptr(&model)?, ptr(&table)?, ptr(&errors)?];
            args.extend(schedule);
            args.extend([
                ptr(&series)?,
                ptr(&output)?,
                Arg::P(
                    debug
                        .as_ref()
                        .map(|b| exec.ptr(b))
                        .transpose()?
                        .unwrap_or(0),
                ),
            ]);
            args.push(Arg::I(i32::from(cfg!(feature = "gc-refinement"))));
            args.extend([streamed_planes, ptr(&coeff)?]);
            let fixed = args.len();
            let mut chain = chains.start;
            let mut resume = [Arg::I(0), Arg::D(0.), Arg::D(0.), Arg::D(0.)];
            loop {
                args.truncate(fixed);
                args.extend(resume);
                args.extend(strides);
                args.push(Arg::I(chain as i32));
                // SAFETY: the kernel owns the report and CHECKPOINT
                // tail. Only the report prefix crosses the device boundary.
                unsafe {
                    exec.launch(
                        module.function("gc_pl_final")?,
                        if refinements == 0 {
                            (chains.len() as u32, 1, 1)
                        } else {
                            (1, 1, 1)
                        },
                        threads,
                        0,
                        &args,
                    )?;
                    // Gather the complete live checkpoints once. On suspension
                    // the root resumes all pending chains in global rank order.
                    if refinements == 0 {
                        if let Some(r) = &mut rank {
                            r.rows(exec, &output, self.chains, output_stride, false)?;
                            if let Some(buffer) = &debug {
                                r.worker.exchange(exec, buffer, false, self.chains)?;
                            }
                            if let Handoff::Peer(rx) = &r.handoff {
                                if rx.recv().unwrap_or(false) {
                                    r.worker.exchange(exec, &series, false, self.chains)?;
                                }
                                return Ok(());
                            }
                        }
                    }
                    // Most runs need only one download. After a suspension
                    // read just the two keys, draw and status until completion.
                    if self.chains > 1 {
                        exec.launch(
                            module.function("gc_pl_reduce_final")?,
                            (1, 1, 1),
                            256,
                            0,
                            &[
                                ptr(&output)?,
                                Arg::I(self.chains as i32),
                                Arg::I(output_stride as i32),
                                Arg::I(output_len as i32),
                            ],
                        )?;
                    }
                    let base = exec.ptr(&output)? + 8 * report_offset as u64;
                    if refinements > 0 {
                        exec.download(&mut result[33..37 + extra], base + 33 * 8)?;
                    }
                    if refinements == 0 || result[36] > -2. {
                        exec.download(&mut result, base)?;
                    }
                }
                if refinements == 0 {
                    if let Some(Rank {
                        worker,
                        handoff: Handoff::Root(tx),
                    }) = &mut rank
                    {
                        // Only suspended exact-mode runs need the prefix
                        // of the energy history for the final ESS.
                        let suspended = cfg!(feature = "gc-refinement") && result[36] <= -2.;
                        tx.send(suspended)
                            .map_err(|_| super::invalid("GC peer closed"))?;
                        if suspended {
                            worker.exchange(exec, &series, false, self.chains)?;
                        }
                    }
                }
                if result[36] > -2. {
                    break;
                }
                // A suspended chain encodes its index in the status word.
                chain = (-2. - result[36]) as usize;
                if chain >= self.chains || !result[36].is_finite() {
                    return Err(super::invalid("invalid GC refinement chain"));
                }
                let decision = self
                    .refine(fit.as_ref().unwrap(), &result)
                    .map_err(|e| super::invalid(&e))?;
                if let Some(dst) = trace.as_deref_mut() {
                    // SplitMix uses the high 53 bits of the draw.
                    let [current, trial] = Self::request_masks(&result, self.words());
                    dst.request_chains.push(chain);
                    dst.requests.push((
                        current,
                        trial,
                        (result[35] * ((1u64 << 53) as f64)) as u64,
                        decision.is_some(),
                    ));
                }
                refinements += 1;
                resume = match decision {
                    Some((log, z)) => [Arg::I(2), Arg::D(log), Arg::D(z.re), Arg::D(z.im)],
                    None => [Arg::I(1), Arg::D(0.), Arg::D(0.), Arg::D(0.)],
                };
            }
            // SAFETY: each chain saves occupation words, state and draw count.
            unsafe {
                if let (Some(dst), Some(buffer)) =
                    (trace, debug.as_ref().filter(|_| result[36] > 0.))
                {
                    dst.trace.resize(trace_len, 0);
                    dst.scales.copy_from_slice(&result[..3]);
                    dst.matrices = matrices;
                    exec.download(&mut dst.trace, exec.ptr(buffer)?)?;
                }
            }
            Ok(())
        })
        .map_err(crate::cuda_error)?;
        let Some(fit) = fit else {
            return Ok(None);
        };
        let effective_samples = result[36];
        if effective_samples <= 0. || !effective_samples.is_finite() {
            return Err("failed GC Lanczos final chain".into());
        }
        let energies = crate::stabilized::block_energies(&result, self.blocks)?;
        let statistics = fit.statistics(energies, total)?;
        let peak = fit
            .coeff
            .iter()
            .zip(result.iter().copied())
            .map(|(c, s)| c.norm().ln() + s)
            .fold(f64::NEG_INFINITY, f64::max);
        let physical = [0, 1].map(|k| {
            let c = fit.coeff[k];
            if c == C::ZERO {
                c
            } else {
                c / c.norm() * (c.norm().ln() + result[k] - peak).exp()
            }
        });
        let histogram_end = 37 + 2 * self.sites + 1;
        let number_report = mvmc_core::gc::stabilized_number_report(
            result[37..histogram_end]
                .iter()
                .map(|&v| v as i64)
                .collect(),
            result[histogram_end..histogram_end + 3 * self.blocks]
                .as_chunks::<3>()
                .0
                .to_vec(),
            self.chains,
            self.samples,
            physical,
        )?;
        Ok(Some(GcLanczosReport {
            chains: self.chains,
            samples: self.samples,
            blocks: self.blocks,
            fit,
            statistics,
            effective_samples,
            tau_int: total as f64 / (2. * effective_samples),
            number_report,
            refinements,
        }))
    }
}

#[cfg(test)]
#[path = "lanczos_tests.rs"]
mod tests;
