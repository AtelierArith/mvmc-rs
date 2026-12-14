//! Resident first-step stabilized GC Lanczos on a four-site Fock table.
use super::physcal::upload;
use mvmc_core::{
    lanczos::{StabilizedFit, StabilizedStatistics},
    ExpertInput, ExpertModeData, VmcOptimizationState,
};
use num_complex::Complex64 as C;
use std::path::Path;
use tenferro_ext::raw_exec::{with_kernel_exec, Arg, DeviceBuffer};
use tenferro_gpu::cuda::CudaEngine;

const SOURCE: &str = concat!(
    include_str!("../pfaffian_panel.cuh"),
    "\n",
    include_str!("../resident_complex.cuh"),
    "\n",
    include_str!("../stabilized_chain.cuh"),
    "\n",
    include_str!("../stabilized_moments.cuh"),
    "\n",
    include_str!("lanczos.cu")
);
const KERNELS: &[&str] = &["gc_pl_base", "gc_pl_powers", "gc_pl_measure", "gc_pl_final"];
const STATES: usize = 256;
const OUTPUT: usize = 46 + 16 * 3;
const CHECKPOINT: usize = 10;

/// Input for four-site stabilized GC bins, general or antiparallel.
pub struct GcLanczos {
    model: Vec<f64>,
    #[cfg(feature = "gc-refinement")]
    exact: Box<(ExpertModeData, VmcOptimizationState)>,
    planes: i32,
    samples: usize,
    blocks: usize,
    warm: i32,
    interval: i32,
    bins: crate::stabilized::Bins,
}

/// Final energy estimates, shared tenferro fit and fixed-coefficient particle statistics.
pub struct GcLanczosReport {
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
            1,
            self.samples,
            self.effective_samples,
            None,
        )
    }
}

#[derive(Default)]
struct Diagnostics {
    trace: Vec<u64>,
    requests: Vec<(u8, u8, u64, bool)>,
    scales: [f64; 3],
    matrices: Vec<C>,
}

impl GcLanczos {
    /// Load an Expert input with fixed variational parameters.
    pub fn from_input(input: ExpertInput, restart: &Path) -> Result<Self, String> {
        let prepared =
            input.prepare_phys_cal(Some(restart), None, &mvmc_core::SingleProcessReducer)?;
        Self::prepare(prepared.data)
    }

    fn prepare(mut data: ExpertModeData) -> Result<Self, String> {
        mvmc_core::validation::validate_phys_cal(&data)?;
        let p = &data.modpara;
        if !p.grand_canonical
            || p.vmc_calc_mode != 1
            || p.lanczos_mode != 1
            || p.lanczos_estimator_mode != 1
            || p.lanczos_step != 1
            || p.nsite != 4
            || p.nsplit_size != 1
            || p.rnd_seed < 0
            || data.independent_lanczos()
        {
            return Err("resident stabilized GC requires a four-site first-step PhysCal input, NSplitSize=1 and a fixed seed".into());
        }
        let samples = usize::try_from(p.nvmc_sample).map_err(|_| "invalid GC sample count")?;
        let blocks = StabilizedFit::block_count(samples)?;
        let interval = p
            .nvmc_interval
            .checked_mul(4)
            .and_then(|n| i32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or("invalid GC interval")?;
        let warm = i32::try_from(p.nvmc_warmup)
            .ok()
            .filter(|&n| n >= 0)
            .and_then(|n| n.checked_mul(interval))
            .ok_or("invalid GC warmup")?;
        if samples > ((i32::MAX - warm) / interval) as usize {
            return Err("GC schedule exceeds device index range".into());
        }
        let bins = crate::stabilized::Bins::new(&data)?;
        let general = data.i_flg_orbital_general != 0;
        let planes = i32::try_from(p.nmp_trans.unsigned_abs() * p.nsp_gauss_leg as u64)
            .ok()
            .filter(|&n| n > 0 && n <= (i32::MAX - 520) / 130)
            .ok_or("invalid GC plane count")?;
        mvmc_core::qp::init_qp_weight(&mut data);
        let mut state = VmcOptimizationState::zeros(4, 2, 0, 0, planes as usize, 0, true, general);
        if general {
            mvmc_core::slater_update::update_slater_elm_fsz(&mut data, &mut state);
        } else {
            mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        }
        let (sectors, spin, triplet) = mvmc_core::gc::initial_support(&data)?;
        let mut model = vec![0.; 8];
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
        for (q, w) in weights.iter().enumerate() {
            for i in 0..8 {
                for j in 0..8 {
                    let z = state.slater_matrix.slater_elm.get(q, i, j);
                    model.extend([z.re, z.im]);
                }
            }
            model.extend([w.re, w.im]);
        }
        // Reuse the physical GC visitor. Every state is ordered by increasing
        // spin-orbital label. Odd and spin-incompatible keys have no rows.
        let base = model.len();
        model.resize(base + 3 * STATES + 1, 0.);
        model[base + STATES..base + 2 * STATES].fill(1.);
        let keys = (0usize..STATES).filter(|&k| {
            k.count_ones() % 2 == 0 && (general || (k & 15).count_ones() == (k >> 4).count_ones())
        });
        let states = keys
            .clone()
            .map(|key| (0..8).filter(|i| key & (1 << i) != 0).collect());
        let mut valid = keys;
        let mut next = 0;
        let mut terms = 0;
        mvmc_core::gc::visit_stabilized_rows(
            &data,
            &state,
            states,
            |projection, forbidden, row| {
                let key = valid.next().expect("one callback per supplied state");
                model[base + key] = projection;
                model[base + STATES + key] = f64::from(forbidden);
                model[base + 2 * STATES + next..=base + 2 * STATES + key].fill(terms as f64);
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
        model[base + 2 * STATES + next..=base + 3 * STATES].fill(terms as f64);
        if model.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite GC Lanczos model".into());
        }
        Ok(Self {
            model,
            #[cfg(feature = "gc-refinement")]
            exact: Box::new((data, state)),
            planes,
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

    #[cfg(feature = "gc-refinement")]
    fn refine(
        &self,
        fit: &StabilizedFit,
        request: &[f64; OUTPUT],
    ) -> Result<Option<(f64, C)>, String> {
        let (data, state) = self.exact.as_ref();
        mvmc_core::gc::refine_stabilized_move(
            data,
            state,
            fit,
            [request[0], request[1]],
            [request[33] as u8, request[34] as u8],
            request[35],
        )
    }

    #[cfg(not(feature = "gc-refinement"))]
    fn refine(&self, _: &StabilizedFit, _: &[f64; OUTPUT]) -> Result<Option<(f64, C)>, String> {
        Err("GC numeric zero in final Lanczos chain requires refinement".into())
    }

    fn execute(
        &self,
        engine: &mut CudaEngine,
        index: Option<i64>,
        mut trace: Option<&mut Diagnostics>,
    ) -> Result<GcLanczosReport, String> {
        let seed = match index {
            Some(index) => self.bins.seed(index),
            None => self.bins.single()?,
        };
        let mut matrices = vec![C::ZERO; self.blocks * 12];
        let schedule = [
            Arg::I(self.samples as i32),
            Arg::I(self.warm),
            Arg::I(self.interval),
            Arg::I((self.samples / self.blocks) as i32),
            Arg::L(seed as i64),
        ];
        let (model, table, errors, series, output, debug) =
            with_kernel_exec(engine, "gc.pl.measure", |exec| {
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                let model = upload(exec, &self.model)?;
                let table = exec.alloc_f64(9 * STATES)?;
                let errors = exec.alloc_f64(3 * STATES)?;
                let series = exec.alloc_f64(self.samples)?;
                let output = exec.alloc_f64(OUTPUT + CHECKPOINT)?;
                let debug = trace
                    .is_some()
                    .then(|| exec.alloc_bytes(6 * self.samples * 8))
                    .transpose()?;
                let blocks = exec.alloc_f64(2 * matrices.len())?;
                let ptr = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
                let base = [
                    ptr(&model)?,
                    Arg::I(self.planes),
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
                // SAFETY: 256 keys, each with three phase/log triples and
                // three error bounds. Each block holds 12 ordered complex sums.
                unsafe {
                    exec.zero_bytes(exec.ptr(&output)?, OUTPUT * 8)?;
                    exec.launch(module.function(KERNELS[0])?, (256, 1, 1), 32, 0, &base)?;
                    exec.launch(module.function(KERNELS[1])?, (1, 1, 1), 256, 0, &base)?;
                    exec.launch(module.function(KERNELS[2])?, (1, 1, 1), 256, 0, &args)?;
                    exec.download(&mut matrices, exec.ptr(&blocks)?)?;
                }
                Ok((model, table, errors, series, output, debug))
            })
            .map_err(|e| e.to_string())?;
        if matrices.iter().any(|z| !z.is_finite()) {
            return Err("nonfinite GC amplitude or exhausted spin sectors".into());
        }
        let fit = StabilizedFit::from_blocks(2, &matrices)?;
        let mut result = [0f64; OUTPUT];
        let mut refinements = 0;
        with_kernel_exec(engine, "gc.pl.final", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            let coeff = upload(exec, &fit.coeff)?;
            let ptr = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
            let mut args = vec![ptr(&model)?, ptr(&table)?, ptr(&errors)?];
            args.extend(schedule);
            args.extend([
                ptr(&series)?,
                ptr(&output)?,
                ptr(&coeff)?,
                Arg::P(
                    debug
                        .as_ref()
                        .map(|b| exec.ptr(b))
                        .transpose()?
                        .unwrap_or(0),
                ),
            ]);
            args.push(Arg::I(i32::from(cfg!(feature = "gc-refinement"))));
            let fixed = args.len();
            let mut resume = [Arg::I(0), Arg::D(0.), Arg::D(0.), Arg::D(0.)];
            loop {
                args.truncate(fixed);
                args.extend(resume);
                // SAFETY: the kernel owns the OUTPUT report and CHECKPOINT
                // tail. Only the report prefix crosses the device boundary.
                unsafe {
                    exec.launch(module.function(KERNELS[3])?, (1, 1, 1), 256, 0, &args)?;
                    // Most runs need only one download. After a suspension
                    // read just the two keys, draw and status until completion.
                    let base = exec.ptr(&output)?;
                    if refinements > 0 {
                        exec.download(&mut result[33..37], base + 33 * 8)?;
                    }
                    if refinements == 0 || result[36] != -2. {
                        exec.download(&mut result, base)?;
                    }
                }
                if result[36] != -2. {
                    break;
                }
                let decision = self.refine(&fit, &result).map_err(|e| super::invalid(&e))?;
                if let Some(dst) = trace.as_deref_mut() {
                    // SplitMix uses the high 53 bits of the draw.
                    dst.requests.push((
                        result[33] as u8,
                        result[34] as u8,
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
            // SAFETY: diagnostic storage has six words for each sample.
            unsafe {
                if let (Some(dst), Some(buffer)) =
                    (trace, debug.as_ref().filter(|_| result[36] > 0.))
                {
                    dst.trace.resize(6 * self.samples, 0);
                    dst.scales.copy_from_slice(&result[..3]);
                    dst.matrices = matrices;
                    exec.download(&mut dst.trace, exec.ptr(buffer)?)?;
                }
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        let effective_samples = result[36];
        if effective_samples <= 0. || !effective_samples.is_finite() {
            return Err("failed GC Lanczos final chain".into());
        }
        let energies = result[4..4 + 2 * self.blocks]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| C::new(re, im))
            .collect::<Vec<_>>();
        let statistics = fit.statistics(&energies, self.samples)?;
        let peak = fit
            .coeff
            .iter()
            .zip(result)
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
        let number_report = mvmc_core::gc::stabilized_number_report(
            result[37..46].iter().map(|&v| v as i64).collect(),
            result[46..46 + 3 * self.blocks].as_chunks::<3>().0.to_vec(),
            self.samples,
            physical,
        )?;
        Ok(GcLanczosReport {
            samples: self.samples,
            blocks: self.blocks,
            fit,
            statistics,
            effective_samples,
            tau_int: self.samples as f64 / (2. * effective_samples),
            number_report,
            refinements,
        })
    }
}

#[cfg(test)]
#[path = "lanczos_tests.rs"]
mod tests;
