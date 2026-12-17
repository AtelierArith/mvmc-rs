//! Device-resident fixed-parameter PhysCal with the Julia GPU walker contract.
//!
//! This explicit API uses independently initialized XORWOW walkers. It does not
//! replace the CPU/C-order or legacy single-SFMT-chain `vmc_phys_cal` runner.

use super::*;
mod bins;
mod reports;
pub use bins::run_gpu_phys_cal_bins;
mod corrected;
mod drift;
pub use corrected::CorrectedGreen;
pub use drift::BackflowDrift;

/// Bin diagnostics available even if the subsequent support check fails.
#[derive(Clone, Copy, Debug)]
pub enum DriftReport {
    Backflow(BackflowDrift),
    Sampler([u64; 8]),
}
mod lanczos;
pub use lanczos::FirstStep;
mod second;
pub use second::SecondStep;
pub(super) const SECOND_OUTPUT: usize = second::OUTPUT;
#[cfg(test)]
mod lanczos_tests;
use num_complex::Complex64;
use std::path::PathBuf;

#[cfg(test)]
mod complex_tests;
#[cfg(test)]
mod dh_tests;
#[cfg(test)]
mod fsz_complex_tests;
#[cfg(test)]
mod fsz_tests;
#[cfg(test)]
mod localspin_tests;
#[cfg(test)]
mod opttrans_tests;
#[cfg(test)]
mod projected_tests;
#[cfg(test)]
mod rbm_tests;
#[cfg(test)]
mod reweight_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod twist_tests;
#[cfg(test)]
mod weighted_tests;
#[cfg(test)]
mod window_tests;

pub(crate) const PHYS_SOURCE: &str = concat!(
    include_str!("../resident_status.cuh"),
    "\n",
    include_str!("../fmad_probe.cuh"),
    "\n",
    include_str!("../pfaffian_panel.cuh"),
    "\n",
    include_str!("../resident_complex.cuh"),
    "\n",
    include_str!("physcal.cu"),
    "\n",
    include_str!("sector.cuh"),
    "\n",
    include_str!("physcal/lanczos.cu"),
    "\n",
    include_str!("physcal/third_power.cu"),
    "\n",
    include_str!("physcal/second_moments.cu"),
    "\n",
    include_str!("physcal/corrected.cu")
);
pub(crate) const PHYS_KERNELS: &[&str] = &[
    "physcal_bf_drift",
    "ls_green_begin",
    "ls_green_add",
    "ls_green_sum",
    "ls_guide_weights",
    "ls_weighted_rows",
    "physcal_twist_guided",
    "ls_products",
    "ls_triples",
    "ls_third_add",
    "ls_second_moments",
    "ls_begin",
    "ls_begin_c",
    "ls_add_c",
    "ls_add",
    "ls_accumulate",
    "physcal_reduce",
    "physcal_reduce_c",
    "physcal_twist",
    "fmad_probe",
];

/// Sampling lengths count proposals per walker; omitted lengths follow modpara.
#[derive(Clone, Debug, Default)]
pub struct PhysCalConfig {
    pub device: usize,
    pub walkers: Option<usize>,
    pub nsamples: Option<usize>,
    pub warmup: Option<usize>,
    pub interval: Option<usize>,
    pub seed: Option<i64>,
    pub initial_def: InitialDef,
    pub opt_para: Option<PathBuf>,
    /// Save Green-function means for every window (potentially large).
    pub window_greens: bool,
}

/// One walker-averaged measurement window. For complex local energies the
/// second moment is mean(|E_loc|²), as in C vmccal.c, not mean(E_loc²).
#[derive(Debug)]
pub struct EnergyWindow {
    pub energy: f64,
    pub energy_imag: f64,
    pub energy_second_moment: f64,
}

/// One window's Green-function means, in parsed operator order.
#[derive(Debug, Default, Clone)]
pub struct GreenWindow {
    pub green_one: Vec<f64>,
    pub green_two: Vec<f64>,
    pub green_n_body: Vec<f64>,
    pub green_two_ex: Vec<f64>,
    pub green_one_imag: Vec<f64>,
    pub green_two_imag: Vec<f64>,
    pub green_n_body_imag: Vec<f64>,
    pub green_two_ex_imag: Vec<f64>,
}

impl GreenWindow {
    fn from_flat(values: &[f64], ops: &Operators, lanes: usize) -> Self {
        let one = ops.n_one * lanes;
        let two = one + ops.n_two * lanes;
        let body = two + ops.n_body * lanes;
        let re = |s: &[f64]| s.chunks_exact(lanes).map(|x| x[0]).collect();
        let im = |s: &[f64]| {
            s.chunks_exact(lanes)
                .map(|x| if lanes == 2 { x[1] } else { 0. })
                .collect()
        };
        Self {
            green_one: re(&values[..one]),
            green_two: re(&values[one..two]),
            green_n_body: re(&values[two..body]),
            green_two_ex: re(&values[body..]),
            green_one_imag: im(&values[..one]),
            green_two_imag: im(&values[one..two]),
            green_n_body_imag: im(&values[two..body]),
            green_two_ex_imag: im(&values[body..]),
        }
    }
}

/// Ensemble means in parsed operator order, averaged over measurement windows.
/// With TwoBodyGEx, the shared parser supplies C's canonical one-body list.
/// The `*_imag` fields are the imaginary parts: zeros for real inputs, C's
/// complex observables for complex normal orbitals (#678).
#[derive(Debug)]
pub struct PhysCalResult {
    /// Refresh accepts, components, reference/step/minimum triggers, invalid
    /// proposals, successful direct recoveries and rollbacks, including warmup.
    pub sampler_drift: Option<[u64; 8]>,
    /// Normal BackFlow measurement summaries, including rejected samples.
    pub backflow_drift: Option<BackflowDrift>,
    pub lanczos: Option<FirstStep>,
    /// Classical second-step Power-Lanczos estimate and diagnostics.
    pub second: Option<SecondStep>,
    pub energy: f64,
    pub green_one: Vec<f64>,
    pub green_two: Vec<f64>,
    pub green_n_body: Vec<f64>,
    pub green_two_ex: Vec<f64>,
    pub energy_imag: f64,
    pub green_one_imag: Vec<f64>,
    pub green_two_imag: Vec<f64>,
    pub green_n_body_imag: Vec<f64>,
    pub green_two_ex_imag: Vec<f64>,
    pub seed: u64,
    pub walkers: usize,
    pub nsamples: usize,
    pub warmup: usize,
    pub interval: usize,
    pub energy_second_moment: f64,
    pub energy_windows: Vec<EnergyWindow>,
    /// None unless PhysCalConfig::window_greens was enabled.
    pub green_windows: Option<Vec<GreenWindow>>,
    /// Ensemble polarization in Twist definition order.
    pub twist: Vec<Complex64>,
}

/// Run resident PhysCal with normal or general orbitals. First-step
/// Lanczos supports normal modes 1 and 2 and FSZ mode 1. The second step
/// accepts normal hopping models and single-sector pure-spin exchange.
/// Input parsing, fresh initialization, sampling and final host results belong
/// to this call. RNG and intermediate configurations/observables stay on CUDA.
pub fn run_gpu_phys_cal_from_namelist(
    path: impl AsRef<Path>,
    config: PhysCalConfig,
) -> Result<PhysCalResult, String> {
    run_gpu_phys_cal_with_support(
        mvmc_core::ExpertInput::parse_namelist(path)?,
        config,
        |_, _, _| Ok(()),
    )
}

/// Report support diagnostics and the optional nzguide row before solving for alpha.
/// A strict support failure reports only the support diagnostic, as in C.
pub fn run_gpu_phys_cal_with_support(
    input: mvmc_core::ExpertInput,
    config: PhysCalConfig,
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
) -> Result<PhysCalResult, String> {
    run_gpu_phys_cal_with_diagnostics(input, config, report, |_| {}, |_| {})?
        .ok_or_else(|| "no PhysCal windows to average".into())
}

/// Return `None` without opening CUDA when the requested window count is zero.
/// A nonpositive NDataQtySmp requests no windows unless overridden by `nsamples`.
/// Emit the completed drift summary before testing rejection and support limits.
/// On a first-step coefficient failure, return the ordinary measurements to
/// the caller before propagating the error, as in C 1.5.0 vmcmain.c.
pub fn run_gpu_phys_cal_with_diagnostics(
    input: mvmc_core::ExpertInput,
    config: PhysCalConfig,
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
    drift: impl FnOnce(DriftReport),
    on_alpha_failure: impl FnOnce(PhysCalResult),
) -> Result<Option<PhysCalResult>, String> {
    let mut sampling = OptConfig {
        samples_per_walker: 1,
        device: config.device,
        walkers: config.walkers,
        warmup: config.warmup,
        interval: config.interval,
        seed: config.seed,
        initial_def: config.initial_def,
        nsteps: 1,
    };
    let model = Model::prepare_input(input, &sampling, true, config.opt_para.as_deref())?;
    sampling.nsteps = config
        .nsamples
        .unwrap_or_else(|| model.data.modpara.n_data_qty_smp.max(0) as usize);
    let operators = Operators::prepare(&model)?;
    if sampling.nsteps == 0 {
        State::sampling_lengths(&model, &sampling)?;
        return Ok(None);
    }
    with_runtime(config.device, |engine| {
        let mut state = State::prepare_with_derivatives(engine, model, &sampling, false)?;
        // Julia's PhysCal runner uses immediate updates; its Opt runner opts
        // into delayed queues. Retain that distinction for proposal decisions.
        state.resident.delayed_updates = false;
        state.initialize(engine)?;
        let mut measurement =
            Measurement::prepare(engine, operators, &state, config.window_greens)?;
        measurement.run(engine, &mut state)?;
        measurement.result_with_diagnostics(engine, &state, report, drift, on_alpha_failure)
    })
    .map(Some)
}

#[derive(Debug)]
struct Operators {
    ops: Vec<i32>,
    n_energy: usize,
    n_one: usize,
    n_two: usize,
    n_body: usize,
    n_ex: usize,
}

impl Operators {
    fn prepare(model: &Model) -> Result<Self, String> {
        let data = &model.data;
        let mut ops = model.operators.clone();
        // `[dest1, s1, src1, t1, dest2, s2, src2, t2, pairs]` (encode_operator).
        // FSZ walkers measure spin-flip pairs (C calgrn_fsz.c GreenFunc1_fsz2,
        // GreenFunc2_fsz2); normal walkers require spin-conserving pairs.
        let mut add = |op: [i64; 9], what: &str| -> Result<(), String> {
            ops.extend(
                super::model::encode_operator(model.fsz, model.ns, op)
                    .map_err(|_| format!("GPU PhysCal requires spin-conserving {what} pairs"))?,
            );
            Ok(())
        };
        let spin = |s: mvmc_expert_parsers::types::Spin| s.as_code() as i64;
        for t in &data.green_one_terms {
            let op = [
                t.site1,
                spin(t.spin1),
                t.site2,
                spin(t.spin2),
                0,
                0,
                0,
                0,
                1,
            ];
            add(op, "OneBodyG")?;
        }
        for t in &data.green_two_terms {
            let op = [
                t.site1,
                spin(t.spin1),
                t.site2,
                spin(t.spin2),
                t.site3,
                spin(t.spin3),
                t.site4,
                spin(t.spin4),
                2,
            ];
            add(op, "TwoBodyG")?;
        }
        for t in &data.green_two_ex_terms {
            let one = [
                t.site1,
                spin(t.spin1),
                t.site2,
                spin(t.spin2),
                0,
                0,
                0,
                0,
                1,
            ];
            let two = [
                t.site3,
                spin(t.spin3),
                t.site4,
                spin(t.spin4),
                0,
                0,
                0,
                0,
                1,
            ];
            add(one, "TwoBodyGEx")?;
            add(two, "TwoBodyGEx")?;
        }
        let mut payload = model.nbody.clone();
        let ex = ops.split_off(ops.len() - 14 * data.green_two_ex_terms.len());
        for factors in &data.n_body_g {
            super::model::append_nbody(&mut ops, &mut payload, model.ns, factors)?;
        }
        ops.extend(ex);
        ops.extend(payload);
        Ok(Self {
            n_body: data.n_body_g.len(),
            ops,
            n_energy: model.energies.len() / model.lanes(),
            n_one: data.green_one_terms.len(),
            n_two: data.green_two_terms.len(),
            n_ex: data.green_two_ex_terms.len(),
        })
    }

    fn terms(&self) -> usize {
        self.n_energy + self.n_one + self.n_two + self.n_body + 2 * self.n_ex
    }

    fn rows(&self) -> usize {
        1 + self.n_one + self.n_two + self.n_body + self.n_ex
    }
}

struct TwistBuffers {
    indices: DeviceBuffer,
    phases: DeviceBuffer,
    count: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Output {
    Windows { greens: bool },
    IndexedBin,
}

struct Measurement {
    drift: Option<drift::Source>,
    operators: Operators,
    ops: DeviceBuffer,
    values: DeviceBuffer,
    means: DeviceBuffer,
    twist: Option<TwistBuffers>,
    twist_offset: usize,
    lanczos_offset: usize,
    lanczos: Option<lanczos::Device>,
    output_len: usize,
    energy_stride: usize,
    output: Output,
}

impl Measurement {
    fn drift_ptr(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<Arg> {
        Ok(Arg::P(if self.drift.is_some() {
            exec.ptr(&self.means)? + (8 * self.output_len) as u64
        } else {
            0
        }))
    }

    fn prepare<B: Engine + ?Sized>(
        backend: &mut B,
        operators: Operators,
        state: &State,
        window_greens: bool,
    ) -> Result<Self, String> {
        Self::prepare_output(
            backend,
            operators,
            state,
            Output::Windows {
                greens: window_greens,
            },
        )
    }

    fn prepare_output<B: Engine + ?Sized>(
        backend: &mut B,
        operators: Operators,
        state: &State,
        output: Output,
    ) -> Result<Self, String> {
        let w = state.resident.sampler.geom.walkers;
        let terms = operators.terms();
        let rows = operators.rows();
        let lanes = state.model.lanes();
        let entries = w
            .checked_mul(terms)
            .filter(|&v| v <= i32::MAX as usize)
            .ok_or("GPU PhysCal operator capacity exceeded")?;
        let spin_row = output == Output::IndexedBin && state.model.fsz;
        if rows + usize::from(spin_row) > i32::MAX as usize {
            return Err("GPU PhysCal output capacity exceeded".into());
        }
        // The packed result holds aggregate numerators, window records and Twist.
        // A weighted window stores its total weight after the energy fields.
        let first = state.model.data.modpara.lanczos_mode > 0;
        let weighted = state.resident.guide_scale > 0.
            || (first
                && (state.model.fsz
                    || state.resident.backflow.is_some()
                    || state.buffers.reweight.is_some()));
        let energy_stride = 3 + usize::from(state.buffers.reweight.is_some() || weighted);
        let twist_count = state.model.data.twist.len();
        if twist_count > i32::MAX as usize {
            return Err("GPU PhysCal Twist operator capacity exceeded".into());
        }
        // Indexed bins accumulate E², normalization, Sz and Sz² directly
        // after the observable numerators, independent of the window count.
        let records = match output {
            Output::IndexedBin => Some(4),
            Output::Windows { greens } => {
                let width = if greens { (rows - 1) * lanes } else { 0 };
                state.steps.checked_mul(energy_stride + width)
            }
        };
        let twist_offset = records
            .and_then(|n| n.checked_add(rows * lanes))
            .ok_or("GPU PhysCal window capacity exceeded")?;
        let lanczos_offset = twist_offset
            .checked_add(2 * twist_count)
            .ok_or("GPU PhysCal Twist output capacity exceeded")?;
        let corrected_len = corrected::output_size(state, &operators)?;
        if first
            && w.checked_mul(state.steps)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err("GPU Lanczos sample capacity exceeded".into());
        }
        let output_len = lanczos_offset
            .checked_add(if first && state.model.data.modpara.lanczos_step == 2 {
                second::OUTPUT
            } else if first {
                lanczos::OUTPUT
                    + corrected_len
                    + usize::from(weighted) * lanczos::WEIGHTED_OUTPUT
                    + usize::from(state.model.complex) * lanczos::COMPLEX_OUTPUT
            } else {
                0
            })
            .ok_or("GPU Lanczos output capacity exceeded")?;
        with_raw_exec(backend, "mvmc.physcal.prepare", |exec| {
            let ops = upload(exec, &operators.ops)?;
            let values = exec.alloc_f64(entries * lanes)?;
            let drift = (state.model.repair.logging && state.resident.backflow.is_some())
                .then(|| drift::Source::prepare(exec, state))
                .transpose()?;
            let tail = if drift.is_some() {
                BackflowDrift::WIDTH
            } else if state.resident.repair.logging {
                8
            } else {
                0
            };
            let capacity = output_len
                .checked_add(tail)
                .ok_or_else(|| gpu_error("GPU drift output capacity exceeded"))?;
            let means = exec.alloc_f64(capacity)?;
            let twist = if twist_count > 0 {
                let data = &state.model.data;
                let (indices, phases) =
                    crate::twist::tables(data, state.model.ns).map_err(gpu_error)?;
                Some(TwistBuffers {
                    indices: upload(exec, &indices)?,
                    phases: upload_f64(exec, &phases)?,
                    count: twist_count,
                })
            } else {
                None
            };
            Ok(Self {
                drift,
                operators,
                ops,
                values,
                means,
                twist,
                twist_offset,
                lanczos_offset,
                lanczos: first
                    .then(|| lanczos::Device::prepare(exec, state))
                    .transpose()?,
                output_len,
                energy_stride,
                output,
            })
        })
        .map_err(|e| e.to_string())
    }

    fn observe(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        debug_assert!(window < state.steps);
        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        // C VMCMainCal refactors sampled positions before measuring. A
        // carried plane can dominate the spin-projected overlap after
        // rank updates (#746). Refresh on device, as for SpinJastrow
        // (#851) and first Lanczos, before forming any Green ratios.
        let model = &state.model;
        let refresh_real =
            !model.complex && (model.nj != model.ncharge || model.data.modpara.nsp_gauss_leg > 1);
        let weighted = self.lanczos.as_ref().and_then(|ls| ls.weighted.as_ref());
        let guide = weighted.filter(|_| state.resident.guide_scale > 0.);
        if let Some(g) = guide {
            g.save(exec, state)?;
        }
        if let Some(drift::Source::Lanczos(saved)) = &self.drift {
            let sampler = &state.resident.sampler;
            // SAFETY: both buffers contain one FP64 logarithm per walker.
            unsafe {
                exec.copy_device(
                    exec.ptr(saved)?,
                    exec.ptr(&sampler.logip)?,
                    8 * sampler.geom.walkers,
                )?;
            }
        }
        // Preserve the existing BackFlow detached path. Ordinary reweighting
        // leaves the refresh schedule unchanged, including the accept counter.
        let refresh = refresh_real
            || (self.lanczos.is_some()
                && !(state.resident.backflow.is_some() && state.buffers.reweight.is_some()));
        state.prepare_observation(exec, &module, refresh)?;
        if let Some(drift) = &self.drift {
            drift.observe(exec, state, self.drift_ptr(exec)?, window)?;
        }
        if let Some(g) = guide {
            g.measure(exec, state, self, window)?;
        }
        let [sample_weights, sample_total] = if let Some(g) = weighted {
            [Arg::P(exec.ptr(&g.weights)?), Arg::P(exec.ptr(&g.total)?)]
        } else {
            state.sample_weight_args(exec)?
        };
        let b = &state.buffers;
        let w = state.resident.sampler.geom.walkers;
        let terms = self.operators.terms();
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let rows = self.operators.rows();
        let lanes = state.model.lanes();
        let base = exec.ptr(&self.means)?;
        let indexed = self.output == Output::IndexedBin;
        let record = if indexed { 0 } else { window };
        let energy_out = base + ((rows * lanes + self.energy_stride * record) * 8) as u64;
        let green_out = if matches!(self.output, Output::Windows { greens: true }) && rows > 1 {
            base + ((rows * lanes + self.energy_stride * state.steps + window * (rows - 1) * lanes)
                * 8) as u64
        } else {
            0
        };
        // The common operator evaluator reads resident tables and writes disjoint slots.
        if terms != 0 {
            state.energy_terms(
                exec,
                &module,
                &self.values,
                &self.ops,
                terms,
                !state.model.nbody.is_empty() || self.operators.n_body > 0,
            )?;
        }
        if let Some(r) = &b.reweight {
            // SAFETY: one output per walker, with energies first in each operator row.
            unsafe {
                exec.launch(
                    module.function("opt_reweight_filter")?,
                    (w.div_ceil(128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&r.weights)?,
                        p(&self.values)?,
                        p(&b.energies)?,
                        i(terms),
                        i(self.operators.n_energy),
                        i(w),
                        i(lanes),
                        p(&state.resident.error)?,
                    ],
                )?;
            }
            state.finish_weights(exec, &module, false)?;
        }
        if let Some(ls) = &self.lanczos {
            ls.observe(exec, state, self, window)?;
        }
        // SAFETY: all dimensions were checked before allocation.
        unsafe {
            let reduce = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
            exec.launch(
                reduce.function(if state.model.complex {
                    "physcal_reduce_c"
                } else {
                    "physcal_reduce"
                })?,
                (rows as u32 + u32::from(indexed && model.fsz), 1, 1),
                256,
                0,
                &[
                    p(&self.means)?,
                    p(&self.values)?,
                    p(&b.energies)?,
                    i(self.operators.n_energy),
                    i(self.operators.n_one + self.operators.n_two + self.operators.n_body),
                    i(self.operators.n_ex),
                    i(terms),
                    i(w),
                    p(&state.resident.error)?,
                    Arg::P(energy_out),
                    Arg::P(green_out),
                    sample_weights,
                    sample_total,
                    if indexed {
                        p(&state.resident.sampler.occ)?
                    } else {
                        Arg::P(0)
                    },
                    i(model.ns),
                ],
            )?;
            if let Some(twist) = &self.twist {
                exec.launch(
                    reduce.function(if self.energy_stride == 4 {
                        "physcal_twist_guided"
                    } else {
                        "physcal_twist"
                    })?,
                    (twist.count as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(base + (self.twist_offset * 8) as u64),
                        p(&state.resident.sampler.occ)?,
                        p(&twist.indices)?,
                        p(&twist.phases)?,
                        i(2 * state.model.ns),
                        i(w),
                        p(&state.resident.error)?,
                    ]
                    .into_iter()
                    .chain((self.energy_stride == 4).then_some(sample_weights))
                    .collect::<Vec<_>>(),
                )?;
            }
        }
        Ok(())
    }

    fn run<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        state: &mut State,
    ) -> Result<(), String> {
        with_raw_exec(backend, "mvmc.physcal.run", |exec| {
            state.resident.enqueue_random(exec, state.warmup)?;
            for window in 0..state.steps {
                state.resident.enqueue_random(exec, state.interval)?;
                self.observe(exec, state, window)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    #[cfg(test)]
    fn result<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        state: &State,
    ) -> Result<PhysCalResult, String> {
        self.result_with_report(backend, state, |_, _, _| Ok(()))
    }

    #[cfg(test)]
    fn result_with_report<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        state: &State,
        report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
    ) -> Result<PhysCalResult, String> {
        self.result_with_diagnostics(backend, state, report, |_| {}, |_| {})
    }

    fn result_with_diagnostics<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        state: &State,
        report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
        drift_report: impl FnOnce(DriftReport),
        on_alpha_failure: impl FnOnce(PhysCalResult),
    ) -> Result<PhysCalResult, String> {
        let mut output = vec![0.0f64; self.means.byte_len() / size_of::<f64>()];
        let mut summary = None;
        let mut counters = None;
        let guided = state.resident.guide_scale > 0.;
        let checked_rows =
            (state.model.fsz || state.resident.backflow.is_some()) && self.lanczos.is_some();
        let measured = with_raw_exec(backend, "mvmc.physcal.result", |exec| {
            let mut error = [0i32];
            let lanes = state.model.lanes();

            // SAFETY: allocations have these exact lengths, execution has
            // completed before the public API returns host observations. A
            // failed run exposes only the status word.
            unsafe {
                exec.download(&mut error, exec.ptr(&state.resident.error)?)?;
            }
            if let Some(failure) = ResidentFailure::from_status(error[0]) {
                return Err(gpu_error(format!("GPU PhysCal failed: {failure}")));
            }
            let base = exec.ptr(&self.means)?;
            if state.resident.repair.logging {
                // Sampler history and BackFlow logging are mutually exclusive.
                // Copy the eight u64 counters verbatim to the reserved tail
                // on the same tenferro stream before the single result read.
                assert!(self.drift.is_none());
                assert_eq!(output.len() - self.output_len, 8);
                let history = state.resident.history.as_ref().expect("logged sampler");
                // SAFETY: history starts with 64 bytes of counters. Both
                // allocations remain live through the following download.
                unsafe {
                    exec.copy_device(base + (8 * self.output_len) as u64, exec.ptr(history)?, 64)?;
                }
            }
            // SAFETY: output spans the means allocation including any drift tail.
            unsafe {
                exec.download(&mut output, base)?;
            }
            if state.resident.repair.logging {
                // Decode before checking floating-point data for finiteness.
                counters = Some(std::array::from_fn(|i| {
                    output[self.output_len + i].to_bits()
                }));
                output.truncate(self.output_len);
            }
            if self.drift.is_some() {
                summary = Some(BackflowDrift::read(&output[self.output_len..]));
                output.truncate(self.output_len);
            }
            self.validate_means(state, &output)?;
            let mean_len = self.operators.rows() * lanes;
            let (ordinary, twist) = output[..self.lanczos_offset].split_at_mut(self.twist_offset);
            let (means, windows) = ordinary.split_at_mut(mean_len);
            let energy_len = self.energy_stride * state.steps;
            let rows = windows[..energy_len].chunks_exact(self.energy_stride);
            let weighted = state.buffers.reweight.is_some() || guided || checked_rows;
            let total_weight = if weighted {
                rows.clone().map(|row| row[3]).sum::<f64>()
            } else {
                state.steps as f64
            };
            if state.buffers.reweight.is_some() && (!total_weight.is_finite() || total_weight <= 0.)
            {
                return Err(gpu_error(
                    "GPU PhysCal has no finite positive measurement weight",
                ));
            }
            // Zero-weight windows are allowed. If the whole bin is empty,
            // finish_weighted reports the support decision before failing.
            let divisor = if guided && total_weight == 0. {
                1.
            } else {
                total_weight
            };
            let twist = twist
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Complex64::new(pair[0], pair[1]) / divisor)
                .collect();
            for mean in means.iter_mut() {
                *mean /= divisor;
            }
            let greens = GreenWindow::from_flat(&means[lanes..], &self.operators, lanes);
            let energy_windows: Vec<_> = rows
                .clone()
                .map(|v| EnergyWindow {
                    energy: v[0],
                    energy_imag: v[1],
                    energy_second_moment: v[2],
                })
                .collect();
            let energy_second_moment = rows
                .map(|row| if weighted { row[2] * row[3] } else { row[2] })
                .sum::<f64>()
                / divisor;
            let green_windows =
                matches!(self.output, Output::Windows { greens: true }).then(|| {
                    let width = (self.operators.rows() - 1) * lanes;
                    if width == 0 {
                        vec![GreenWindow::default(); state.steps]
                    } else {
                        windows[energy_len..]
                            .chunks_exact(width)
                            .map(|v| GreenWindow::from_flat(v, &self.operators, lanes))
                            .collect()
                    }
                });
            Ok((
                PhysCalResult {
                    sampler_drift: counters,
                    backflow_drift: summary,
                    lanczos: None,
                    second: None,
                    energy: means[0],
                    energy_imag: if lanes == 2 { means[1] } else { 0. },
                    green_one: greens.green_one,
                    green_two: greens.green_two,
                    green_n_body: greens.green_n_body,
                    green_n_body_imag: greens.green_n_body_imag,
                    green_two_ex: greens.green_two_ex,
                    green_one_imag: greens.green_one_imag,
                    green_two_imag: greens.green_two_imag,
                    green_two_ex_imag: greens.green_two_ex_imag,
                    seed: state.model.seed,
                    walkers: state.resident.sampler.geom.walkers,
                    nsamples: state.steps,
                    warmup: state.warmup,
                    interval: state.interval,
                    energy_second_moment,
                    energy_windows,
                    green_windows,
                    twist,
                },
                total_weight,
            ))
        });
        if let Some(summary) = summary {
            drift_report(DriftReport::Backflow(summary));
        } else if let Some(counts) = counters {
            drift_report(DriftReport::Sampler(counts));
        }
        let (mut result, weight) = measured.map_err(|e| e.to_string())?;
        match self.finish_lanczos(
            state,
            state.model.data.modpara.n_data_idx_start,
            &output,
            weight,
            report,
        ) {
            Ok((first, second)) => {
                result.lanczos = first;
                result.second = second;
            }
            Err(error) => {
                if error == mvmc_core::io::LANCZOS_ALPHA_FAILURE {
                    on_alpha_failure(result);
                }
                return Err(error);
            }
        }
        Ok(result)
    }

    fn validate_means(&self, state: &State, output: &[f64]) -> tenferro_tensor::Result<()> {
        let guided = state.resident.guide_scale > 0.;
        let checked_rows =
            (state.model.fsz || state.resident.backflow.is_some()) && self.lanczos.is_some();
        if checked_rows {
            let family = if state.model.fsz { "FSZ" } else { "BackFlow" };
            let stats = &output[self.lanczos_offset + lanczos::OUTPUT..];
            let (checked, rejected) = (stats[0] as i64, stats[1] as i64);
            for row in stats[2..8]
                .as_chunks::<2>()
                .0
                .iter()
                .take(rejected as usize)
            {
                let sample = row[0] as usize;
                let cause = if row[1] > 0. {
                    "numerical candidate rebuild"
                } else {
                    "non-finite local vector"
                };
                eprintln!("warning: {family} Lanczos rejected {cause} rank:0 sample:{sample}.");
            }
            mvmc_core::lanczos::validate_lanczos_counts(checked, rejected, !state.model.fsz)
                .map_err(gpu_error)?;
            if rejected > 0 {
                eprintln!("warning: {family} Lanczos rejected {rejected}/{checked} samples due to non-finite local vectors or numerical candidate rebuild failures.");
            }
        }
        // The minimum diagnostic weight remains +inf if no weight could
        // be measured. Leave that field for the C diagnostic formatter.
        if output.iter().enumerate().any(|(j, x)| {
            !x.is_finite()
                && !(guided
                    && j == self.lanczos_offset + lanczos::OUTPUT + 6
                    && *x == f64::INFINITY)
        }) {
            return Err(gpu_error("GPU PhysCal produced nonfinite means"));
        }

        Ok(())
    }

    fn finish_lanczos(
        &self,
        state: &State,
        index: i64,
        output: &[f64],
        weight: f64,
        report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
    ) -> Result<(Option<FirstStep>, Option<SecondStep>), String> {
        let Some(ls) = &self.lanczos else {
            return Ok((None, None));
        };
        let weighted_lanczos = ls.weighted.is_some();
        let samples = state.resident.sampler.geom.walkers * state.steps;
        let m = &state.model.data.modpara;
        let mode = mvmc_core::lanczos::support::SupportMode::from_modpara(m.lanczos_support_mode)
            .ok_or("invalid NLanczosSupportMode")?;
        let sums = &output[self.lanczos_offset..];
        if m.lanczos_step == 2 {
            let second = second::finish(index, mode, samples, sums, !state.model.complex, report)?;
            return Ok((None, Some(second)));
        }
        let count = if weighted_lanczos {
            sums[lanczos::OUTPUT + 8] as usize
        } else {
            samples
        };
        let extra = &sums[lanczos::OUTPUT..];
        let solution = if state.model.complex {
            lanczos::finish_complex(
                index,
                mode,
                count,
                sums,
                weighted_lanczos.then_some(weight),
                report,
            )
        } else if weighted_lanczos {
            lanczos::finish_weighted(index, mode, m.lanczos_guide_eps, weight, sums, report)
        } else {
            lanczos::finish(index, mode, count, sums, |i, s| report(i, s, None))
        };
        let mut first = solution?;
        if m.lanczos_mode == 2 {
            first.corrected = Some(CorrectedGreen::finish(
                &first,
                &self.operators,
                &extra[usize::from(weighted_lanczos) * lanczos::WEIGHTED_OUTPUT
                    + usize::from(state.model.complex) * lanczos::COMPLEX_OUTPUT..],
                if weighted_lanczos {
                    weight
                } else {
                    count as f64
                },
                state.model.complex,
            ));
        }
        Ok((Some(first), None))
    }
}
