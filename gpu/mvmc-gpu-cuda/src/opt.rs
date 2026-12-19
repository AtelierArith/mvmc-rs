//! Device-resident variational optimization (Julia GPU contract).
//!
//! On a single GPU, setup uploads one model, then configuration initialization, sampling, local
//! energy/derivatives, direct or CG SR, and parameter refresh execute on one stream.
//! The two-device direct solver exchanges proposal planes, observation columns
//! and post-gauge parameters through pinned memory.

#[cfg(test)]
mod antiperiodic_tests;
#[cfg(test)]
mod backflow_tests;
mod cg;
#[cfg(test)]
mod cg_tests;
#[cfg(test)]
mod complex_tests;
#[cfg(test)]
mod dh_tests;
#[cfg(test)]
mod fsz_complex_tests;
#[cfg(test)]
mod fsz_tests;
#[cfg(test)]
mod gauge_tests;
#[cfg(test)]
mod localspin_tests;
mod memory;
mod model;
mod partition;
pub(crate) use partition::matching_devices;
mod restart;
mod split;
pub use restart::{run_gpu_para_opt_with_history, run_gpu_para_opt_with_restart, OptRestart};
#[cfg(test)]
mod multi_tests;
#[cfg(test)]
mod opttrans_tests;
pub mod physcal;
#[cfg(test)]
mod rbm_tests;
#[cfg(test)]
mod scope_tests;
#[cfg(test)]
mod tests;
use crate::interval::{
    IntervalGeometry, IntervalHost, IntervalSampler, ResidentFailure, ResidentInterval,
    INTERVAL_KERNELS, INTERVAL_MODULE,
};
use model::Model;
use mvmc_core::sr::tenferro::SrProduct;
use mvmc_core::InitialDef;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use tenferro_ext::raw_exec::{
    dot_general_f64_into, enqueue_raw_exec, with_raw_exec, Arg, DeviceBuffer, Op, RawExec,
    RawModule,
};
use tenferro_gpu::cuda::raw::with_cuda_engine;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
use tenferro_gpu::gpu::GpuError;
use tenferro_tensor::{Engine, Tensor, TensorDot, TensorRead, TensorWrite};

pub(crate) const SOURCE: &str = concat!(
    include_str!("resident_guide.cuh"),
    "\n",
    include_str!("resident_status.cuh"),
    "\n",
    include_str!("fmad_probe.cuh"),
    "\n",
    include_str!("pfaffian_panel.cuh"),
    "\n",
    include_str!("resident_dense.cuh"),
    "\n",
    include_str!("resident_dh.cuh"),
    "\n",
    include_str!("resident_rbm.cuh"),
    "\n",
    include_str!("resident_complex.cuh"),
    "\n",
    include_str!("resident_rbm_complex.cuh"),
    "\n",
    include_str!("resident_backflow.cuh"),
    "\n",
    include_str!("opt/sector.cuh"),
    "\n",
    include_str!("opt/nbody.cuh"),
    "\n",
    include_str!("opt/kernels.cu"),
    "\n",
    include_str!("opt/restart.cu"),
    "\n",
    include_str!("opt/fsz_lanczos.cu"),
    "\n",
    include_str!("opt/complex.cu"),
    "\n",
    include_str!("opt/reweight.cu"),
    "\n",
    include_str!("opt/cg.cu")
);
pub(crate) const KERNELS: &[&str] = &[
    "opt_fill",
    "opt_merge_error",
    "opt_peer_weights",
    "opt_peer_tables_c",
    "opt_initial",
    "opt_initial_commit",
    "opt_slater",
    "opt_slater_f",
    "opt_counts",
    "opt_ratio_planes",
    "opt_derivatives",
    "opt_energy_terms",
    "opt_fsz_lanczos_candidates",
    "opt_bf_lanczos_candidates",
    "opt_complex_fsz_lanczos_candidates",
    "opt_energy_fallback",
    "opt_cofactors",
    "opt_energy",
    "opt_means",
    "opt_window_energy",
    "opt_window_record",
    "opt_variance",
    "opt_cutoff",
    "gc_sr_info",
    "opt_system",
    "opt_update",
    "opt_gauge",
    "opt_rbm_theta",
    "opt_rbm_diff",
    "cg_moments",
    "cg_rescale",
    "cg_rescale_samples",
    "cg_prepare",
    "cg_diag_init",
    "cg_ty",
    "cg_oy",
    "cg_iterate",
    "cg_alpha",
    "cg_refresh",
    "cg_fallback",
    "cg_finish",
    "opt_slater_c",
    "opt_slater_f_c",
    "opt_initial_commit_c",
    "opt_overlaps_c",
    "opt_derivatives_c",
    "opt_energy_terms_c",
    "opt_energy_fallback_c",
    "opt_cofactors_c",
    "opt_energy_c",
    "opt_reweight",
    "opt_reweight_total",
    "opt_reweight_filter",
    "opt_scale_sr_samples",
    "opt_gauge_c",
    "fmad_probe",
];

thread_local! {
    // Compiled modules and native library handles are keyed by the exact backend
    // runtime identity. Retain that identity across calls, as CUDA.jl does. Only
    // the execution context is cached: each run still owns fresh RNG and arrays.
    // This flag has no destructor. Even an unsuccessful first lookup must
    // leave RUNTIMES uninitialized until the raw scope below has run.
    static CACHE_READY: Cell<bool> = const { Cell::new(false) };
    static RUNTIMES: RefCell<HashMap<usize, CudaEngine>> = RefCell::new(HashMap::new());
}

pub(crate) fn with_runtime<T>(
    device: usize,
    f: impl FnOnce(&mut CudaEngine) -> Result<T, String>,
) -> Result<T, String> {
    let open = || {
        let devices = cuda_devices().map_err(|e| e.to_string())?;
        let id = devices
            .get(device)
            .ok_or("CUDA device ordinal out of bounds")?
            .id();
        CudaEngine::open(id).map_err(|e| e.to_string())
    };
    if !CACHE_READY.get() {
        // tenferro 0.15 destroys cuTENSOR plans inside a raw scope. Register
        // its per-thread scope tracking before the cache so that on Linux
        // the engines are destroyed first, while that tracking is still live.
        let engine = open()?;
        engine
            .runtime()
            .with_current_context("mvmc.runtime.init", || ())
            .map_err(|e| e.to_string())?;
        RUNTIMES.set(HashMap::from([(device, engine)]));
        CACHE_READY.set(true);
    }
    RUNTIMES.with(|r| {
        let mut runtimes = r.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(entry) = runtimes.entry(device) {
            entry.insert(open()?);
        }
        f(runtimes.get_mut(&device).expect("engine inserted"))
    })
}

/// Explicit CUDA runner settings. Omitted sampling lengths follow modpara.def.
#[derive(Clone, Debug)]
pub struct OptConfig {
    pub device: usize,
    pub nsteps: usize,
    pub walkers: Option<usize>,
    /// Measurements from each walker before one SR update (default one).
    pub samples_per_walker: usize,
    pub warmup: Option<usize>,
    pub interval: Option<usize>,
    pub seed: Option<i64>,
    pub initial_def: InitialDef,
}

impl OptConfig {
    fn sample_count(&self, walkers: usize) -> Result<usize, String> {
        walkers
            .checked_mul(self.samples_per_walker)
            .filter(|&count| (1..=i32::MAX as usize).contains(&count))
            .ok_or_else(|| "walkers × samples per walker must be in 1..=2147483647".into())
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            device: 0,
            nsteps: 20,
            walkers: None,
            samples_per_walker: 1,
            warmup: None,
            interval: None,
            seed: None,
            initial_def: InitialDef::Auto,
        }
    }
}

/// Final host result. Energy is total local energy averaged over the ensemble
/// before each update, as in Julia's GPU Opt runner. Parameters are after the
/// final update and gauge normalization; no CPU optimizer state is constructed.
#[derive(Debug)]
pub struct OptResult {
    pub energies: Vec<f64>,
    /// Populated by [`run_gpu_para_opt_with_restart`] or [`run_gpu_para_opt_with_history`].
    pub restart: Option<OptRestart>,
    /// Real parts of the final parameters (all of them for real inputs).
    pub parameters: Vec<f64>,
    /// Imaginary parts of the final parameters: zeros for real inputs,
    /// C's complex parameters for `AllComplexFlag != 0` (#678).
    pub parameters_imag: Vec<f64>,
    pub seed: u64,
    pub walkers: usize,
    pub samples_per_step: usize,
    /// SR-CG info of each step, the last `zqp_SRinfo.dat` column: the C 1.4.0
    /// return value of the first solve (`StochasticOptCG_Main`, or the
    /// DiagScale Main with `useDiagScale`): its iteration count, or
    /// `-(iter+1)` after a breakdown or non-convergence that the fallback or
    /// `NSRCGAbortOnFail = 0` continued. Empty for direct SR.
    pub cg_iterations: Vec<i32>,
    /// Status of the `NSRCGFallback` solve (the other CG variant from `x = 0`)
    /// of each step, `None` where it did not run. Empty for direct SR.
    pub cg_fallback: Vec<Option<i32>>,
    /// True for steps skipped because every component was fixed or cut.
    /// The corresponding C CG info is zero. Empty for direct SR.
    pub cg_no_active: Vec<bool>,
}

/// Optimize real normal-orbital Gutzwiller/Jastrow inputs, including DH2/DH4,
/// RBM factors, OptTrans weights, local spins and `NExUpdatePath`
/// 1/2 exchanges, with direct SR or, for `NSRCG != 0`, the C SR-CG algorithm.
/// Complex normal-orbital inputs (Gutzwiller/Jastrow, complex QP weights and
/// coefficients, exchanges and projected paths 4–6) use C's complex path with direct SR or SR-CG (#678, #1109).
/// With two devices, direct SR also supports real and complex general
/// orbitals, including KondoGC spin flips. Both orbital families support BackFlow.
/// Unsupported modes fail before allocating CUDA state.
pub fn run_gpu_para_opt_from_namelist(
    path: impl AsRef<Path>,
    config: OptConfig,
) -> Result<OptResult, String> {
    run_gpu_para_opt(mvmc_core::ExpertInput::parse_namelist(path)?, config)
}

/// Optimize an already parsed input without rereading the CLI definitions.
pub fn run_gpu_para_opt(
    input: mvmc_core::ExpertInput,
    config: OptConfig,
) -> Result<OptResult, String> {
    let model = Model::prepare_for_execution(input, &config, false, None, true)?;
    run_model(model, config)
}

fn run_model(model: Model, config: OptConfig) -> Result<OptResult, String> {
    if model.data.modpara.nsplit_size == 2 {
        return split::run(model, config);
    }
    with_runtime(config.device, |engine| {
        let mut state = State::prepare(engine, model, &config)?;
        state.initialize(engine)?;
        state.run(engine)?;
        state.result(engine)
    })
}

struct ReweightBuffers {
    rebuild_all: DeviceBuffer,
    weights: DeviceBuffer,
    total: DeviceBuffer,
}

struct Buffers {
    parameters: std::sync::Arc<DeviceBuffer>,
    flags: DeviceBuffer,
    pa: DeviceBuffer,
    pb: DeviceBuffer,
    sa: DeviceBuffer,
    sb: DeviceBuffer,
    cs: DeviceBuffer,
    cc: DeviceBuffer,
    ss: DeviceBuffer,
    columns: DeviceBuffer,
    xyz: DeviceBuffer,
    coefficients: DeviceBuffer,
    operators: DeviceBuffer,
    energies: DeviceBuffer,
    /// Fixed QP weights for the OptTrans weight refresh (#674).
    fix: DeviceBuffer,
    lookup: DeviceBuffer,
    counts: DeviceBuffer,
    ratio_planes: Option<DeviceBuffer>,
    overlaps: DeviceBuffer,
    logs: DeviceBuffer,
    derivatives: DeviceBuffer,
    values: DeviceBuffer,
    local_energy: DeviceBuffer,
    mean: DeviceBuffer,
    gram: DeviceBuffer,
    ho: DeviceBuffer,
    variance: DeviceBuffer,
    cutoff: DeviceBuffer,
    rhs: DeviceBuffer,
    info: DeviceBuffer,
    workspace: DeviceBuffer,
    workspace_len: usize,
    reweight: Option<ReweightBuffers>,
    history: DeviceBuffer,
    restart: Option<restart::Window>,
    initial_tape: DeviceBuffer,
    initial_scratch: DeviceBuffer,
    candidate: DeviceBuffer,
    remaining: DeviceBuffer,
    /// SR-CG state (`NSRCG != 0`); direct SR otherwise.
    cg: Option<cg::CgBuffers>,
}

struct State {
    model: Model,
    resident: ResidentInterval,
    buffers: Buffers,
    warmup: usize,
    interval: usize,
    steps: usize,
    /// SR rows per lane, grouped by measurement then walker.
    samples: usize,
    /// First row of the current measurement. Zero during the solve.
    sample_start: usize,
    tenferro_products: bool,
}

fn i(n: usize) -> Arg {
    Arg::I(n as i32)
}
fn gpu_error(message: impl Into<String>) -> tenferro_tensor::Error {
    tenferro_tensor::Error::unsupported("resident Opt", message.into())
}
fn upload<T: Copy>(exec: &RawExec<'_, '_>, values: &[T]) -> tenferro_tensor::Result<DeviceBuffer> {
    upload_into(
        exec,
        exec.alloc_bytes(std::mem::size_of_val(values))?,
        values,
    )
}

// Some tests construct short-lived pageable inputs inside the raw closure.
#[cfg(test)]
fn upload_f64(exec: &RawExec<'_, '_>, values: &[f64]) -> tenferro_tensor::Result<DeviceBuffer> {
    upload_into(exec, exec.alloc_f64(values.len())?, values)
}

fn upload_into<T: Copy>(
    exec: &RawExec<'_, '_>,
    b: DeviceBuffer,
    values: &[T],
) -> tenferro_tensor::Result<DeviceBuffer> {
    if b.byte_len() < std::mem::size_of_val(values) {
        return Err(gpu_error("device upload exceeds buffer capacity"));
    }
    // SAFETY: validated capacity and the scope synchronizes before returning.
    unsafe {
        exec.upload(exec.ptr(&b)?, values)?;
    }
    Ok(b)
}

fn tenferro_products_available<B: Engine + ?Sized>(
    backend: &mut B,
) -> tenferro_tensor::Result<bool> {
    let result = with_cuda_engine(backend, |cuda| {
        let (input, mut output) = cuda.with_raw("mvmc.opt.probe_products", |raw| {
            Ok((
                Tensor::from_typed(raw.alloc_output::<f64>(&[2, 2])?),
                Tensor::from_typed(raw.alloc_output::<f64>(&[2, 2])?),
            ))
        })?;
        cuda.dot_general_read_into(
            TensorRead::Tensor(&input),
            TensorRead::Tensor(&input),
            &SrProduct::gram(2, 2).dot,
            TensorWrite::Tensor(&mut output),
        )
    })
    .ok_or_else(|| gpu_error("CUDA execution session required"))?;
    match result {
        Ok(()) => Ok(true),
        Err(error) if tensor_product_unavailable(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

pub(crate) fn tensor_product_unavailable(error: &tenferro_tensor::Error) -> bool {
    match error {
        tenferro_tensor::Error::Unsupported { .. } => true,
        tenferro_tensor::Error::RuntimeStateSource { source, .. } => matches!(
            source.downcast_ref::<GpuError>(),
            Some(GpuError::Unavailable { .. })
        ),
        _ => false,
    }
}

// Lower the shared tenferro dot configuration on the active CUDA stream. Calling
// back into the engine here would leave the raw scope and synchronize the device.
pub(crate) fn sr_product(
    exec: &RawExec<'_, '_>,
    product: mvmc_core::sr::tenferro::SrProduct,
    lhs: &DeviceBuffer,
    rhs: &DeviceBuffer,
    out: &DeviceBuffer,
) -> tenferro_tensor::Result<()> {
    let mvmc_core::sr::tenferro::SrProduct {
        lhs: a,
        rhs: b,
        dot,
    } = product;
    let shape = tenferro_tensor::backend::dot_general_output_shape(&a, &b, &dot, "SR product")?;
    let ([1], [axis @ (0 | 1)], [m, n]) = (
        dot.lhs_contracting_dims.as_slice(),
        dot.rhs_contracting_dims.as_slice(),
        shape.as_slice(),
    ) else {
        return Err(gpu_error("unsupported SR contraction"));
    };
    let fits = |buffer: &DeviceBuffer, [rows, cols]: [usize; 2]| {
        rows.checked_mul(cols)
            .is_some_and(|len| len <= buffer.byte_len() / size_of::<f64>())
    };
    if !fits(lhs, a)
        || !fits(rhs, b)
        || !fits(out, [*m, *n])
        || std::ptr::eq(out, lhs)
        || std::ptr::eq(out, rhs)
    {
        return Err(gpu_error("invalid resident SR buffers"));
    }
    let op = if *axis == 1 { Op::T } else { Op::N };
    // SAFETY: the checked FP64 spans belong to the resident state for the entire scope.
    unsafe {
        exec.dgemm(
            Op::N,
            op,
            *m,
            *n,
            a[1],
            1.,
            exec.ptr(lhs)?,
            a[0],
            exec.ptr(rhs)?,
            b[0],
            0.,
            exec.ptr(out)?,
            *m,
        )
    }
}

impl State {
    fn prepare<B: Engine + ?Sized>(
        backend: &mut B,
        model: Model,
        config: &OptConfig,
    ) -> Result<Self, String> {
        Self::prepare_with_derivatives(backend, model, config, true)
    }

    fn sampling_lengths(
        model: &Model,
        config: &OptConfig,
    ) -> Result<(usize, usize, usize), String> {
        let mp = &model.data.modpara;
        let convert =
            |n: i64| usize::try_from(n).map_err(|_| "negative sampling length".to_string());
        let w = config
            .walkers
            .map(Ok)
            .unwrap_or_else(|| convert(mp.nvmc_sample))?;
        let interval = config.interval.map(Ok).unwrap_or_else(|| {
            convert(mp.nvmc_interval).and_then(|n| {
                n.checked_mul(model.ns)
                    .ok_or_else(|| format!("NVMCInterval × Nsite exceeds {}", usize::MAX))
            })
        })?;
        let warmup = config.warmup.map(Ok).unwrap_or_else(|| {
            convert(mp.nvmc_warmup).and_then(|n| {
                convert(mp.nvmc_interval).and_then(|s| {
                    n.checked_mul(s)
                        .and_then(|x| x.checked_mul(model.ns))
                        .ok_or_else(|| {
                            format!("NVMCWarmUp × NVMCInterval × Nsite exceeds {}", usize::MAX)
                        })
                })
            })
        })?;
        if w == 0 {
            return Err("resident GPU walkers must be positive".into());
        }
        for (name, n) in [
            ("walkers", w),
            ("interval proposals per walker", interval),
            ("warmup proposals per walker", warmup),
            ("steps", config.nsteps),
            ("parameters", model.np),
            ("QP planes", model.nq),
            ("sites", model.ns),
        ] {
            if n > i32::MAX as usize {
                return Err(format!("resident GPU {name} ({n}) exceeds {}", i32::MAX));
            }
        }
        Ok((w, interval, warmup))
    }

    fn checked_geometry(
        model: &Model,
        config: &OptConfig,
    ) -> Result<(IntervalGeometry, usize, usize, usize), String> {
        if config.nsteps == 0 {
            return Err("resident GPU walkers and step count must be positive".into());
        }
        let (w, interval, warmup) = Self::sampling_lengths(model, config)?;
        // opt_rbm_theta assigns one thread per mapped field. Its linear
        // index is size_t, but CUDA limits the x grid to INT_MAX blocks.
        if w.checked_mul(model.nneuron)
            .is_none_or(|n| n.div_ceil(128) > i32::MAX as usize)
        {
            return Err("resident GPU RBM field grid exceeds CUDA launch range".into());
        }
        let samples = config.sample_count(w)?;
        let n = 2 * model.ne;
        let lanes = model.lanes();
        let sr = model.sr_dimension();
        // Kernel indexing is i32 within a walker; allocations use checked usize.
        for (name, dims) in [
            (
                "lanes × samples × SR dimension",
                [lanes, samples, sr.max(1)],
            ),
            ("walkers × energy terms", [w, model.energies.len(), 1]),
            (
                "QP planes × spin sites × spin sites with lanes",
                [model.nq, 2 * model.ns, 2 * model.ns * lanes],
            ),
            ("walkers × QP planes × lanes", [w, model.nq, lanes]),
            ("SR dimension squared", [sr, sr, 1]),
            (
                "walkers × initial words per walker",
                [w, 2 * model.ne + 2 * model.ns + 16, 1],
            ),
        ] {
            if dims
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .filter(|&v| v <= i32::MAX as usize)
                .is_none()
            {
                return Err(format!("resident GPU {name} {dims:?} exceeds {}", i32::MAX));
            }
        }
        w.checked_mul(model.nq)
            .and_then(|v| v.checked_mul(n * n * 8 * lanes))
            .ok_or_else(|| {
                format!(
                    "GPU inverse bytes (walkers × QP planes × electrons² × 8 × lanes) exceeds {}",
                    usize::MAX
                )
            })?;
        let geom = IntervalGeometry {
            walkers: w,
            n,
            ne: model.ne,
            nsite: model.ns,
            nqp: model.nq,
            ngutz: model.ng,
            nproj: model.nproj,
        };
        let shared = if model.complex {
            crate::interval::resident::complex_shared_bytes(geom)
        } else {
            geom.shared_bytes()
        };
        if shared > 48 * 1024 {
            return Err(format!(
                "GPU sampler shared memory ({shared} bytes) exceeds 49152 bytes"
            ));
        }
        Ok((geom, samples, interval, warmup))
    }

    fn prepare_with_derivatives<B: Engine + ?Sized>(
        backend: &mut B,
        model: Model,
        config: &OptConfig,
        derivatives: bool,
    ) -> Result<Self, String> {
        Self::prepare_buffers(
            backend,
            model,
            config,
            if derivatives {
                memory::Run::Opt
            } else {
                memory::Run::Measurement
            },
        )
    }

    fn prepare_buffers<B: Engine + ?Sized>(
        backend: &mut B,
        model: Model,
        config: &OptConfig,
        run: memory::Run,
    ) -> Result<Self, String> {
        let derivatives = matches!(run, memory::Run::Opt);
        let (geom, samples, interval, warmup) = Self::checked_geometry(&model, config)?;
        let w = geom.walkers;
        let n = geom.n;
        let lanes = model.lanes();
        let sr = model.sr_dimension();
        let cg_layout = (derivatives && model.data.modpara.nsrcg != 0)
            .then(|| cg::Layout::new(&model, config))
            .transpose()?;
        memory::preflight(
            backend,
            geom,
            &model,
            run,
            warmup.max(interval),
            cg_layout.as_ref(),
            if derivatives {
                config.samples_per_walker
            } else {
                config.nsteps
            },
        )?;
        let placeholder: Vec<i32> = (0..w * n).map(|a| (a % model.ne) as i32).collect();
        let slater = if model.backflow.is_empty() {
            vec![0.; model.nq * 4 * model.ns * model.ns * lanes]
        } else {
            Vec::new()
        };
        let projection = model.projection();
        let host = IntervalHost {
            ele: &placeholder,
            inv: &[],
            pf: &[],
            slater: &slater,
            weights: &model.weights,
            gutz: &model.gutz,
            jast: &model.jast,
            params: &projection,
        };
        let hops = warmup.max(interval);
        // Projected paths allocate their wider packets after FSZ setup.
        let capacity = if model.projected_path == 0 {
            crate::interval::resident::tape_hops(w, hops, 5)?
        } else {
            0
        };
        let mut sampler =
            IntervalSampler::prepare_for_rebuild(backend, geom, &host, capacity, model.complex)?;
        sampler.total_hops = hops;
        let mut resident = ResidentInterval::from_sampler(backend, sampler, model.seed)?;
        // BackFlow only logs measurement drift, never sampler repair events.
        if model.data.backflow.is_none() {
            resident.repair = model.repair;
        }
        resident.guide_scale = model.data.modpara.lanczos_guide_eps.sqrt();
        if resident.repair.enabled || resident.repair.logging {
            resident.delayed_updates = false;
            resident.history = Some(
                with_raw_exec(backend, "mvmc.repair.allocate", |exec| {
                    // Eight zeroed bin counters precede the per-walker history.
                    exec.alloc_bytes(64 + 32 * geom.walkers * geom.nqp)
                })
                .map_err(|e| e.to_string())?,
            );
        }
        resident.set_moves(backend, &model.localspins, model.exchange)?;
        resident.set_fsz(model.fsz, model.spin_free, model.flip)?;
        resident.weighted_moves = model.weighted_moves;
        if model.projected_path != 0 {
            resident.set_projected_hops(backend, model.projected_path)?;
        }
        resident.set_doublon_holon(backend, &model.dh, model.n2, model.n4)?;
        resident.set_rbm(
            backend,
            &model.rbm,
            &model.parameters[lanes * model.nproj..lanes * (model.nproj + model.nrbm)],
            model.nneuron,
        )?;
        let tenferro_products = derivatives
            && cg_layout.is_none()
            && tenferro_products_available(backend).map_err(|error| error.to_string())?;
        let buffers = with_raw_exec(backend, "mvmc.opt.prepare", |exec| {
            // SR runs on C's 2*NPara real components in complex mode, on the
            // stacked [Re O; Im O] derivative rows (opt/complex.cu).
            let np = sr;
            let alloc_i32 = |count: usize| exec.alloc_bytes((count * 4).max(1));
            let sr_np = if derivatives { np } else { 0 };
            // SR-CG never forms the parameter Gram matrix (C stcopt_cg.c).
            let use_cg = derivatives && model.data.modpara.nsrcg != 0;
            let direct_np = if use_cg { 0 } else { sr_np };
            let product = |rows, cols| {
                if tenferro_products {
                    exec.alloc_f64_tensor(&[rows, cols])
                } else {
                    exec.alloc_f64(rows * cols)
                }
            };
            let gram = product(direct_np, direct_np)?;
            // SAFETY: this is the allocated square FP64 matrix on this context.
            let workspace_len = if derivatives && !use_cg {
                unsafe { exec.dpotrf_workspace(exec.ptr(&gram)?, np)? }
            } else {
                0
            };
            // SAFETY: all fields borrow the immutable model through the end
            // of this synchronizing raw scope, including on submission errors.
            let upload_field =
                |field: fn(&Model) -> &[f64]| unsafe { exec.upload_f64(field(&model)) };
            Ok(Buffers {
                parameters: std::sync::Arc::new(upload_field(|m| &m.parameters)?),
                flags: upload(exec, &model.flags)?,
                pa: upload(exec, &model.pa)?,
                pb: upload(exec, &model.pb)?,
                sa: upload(exec, &model.sa)?,
                sb: upload(exec, &model.sb)?,
                cs: upload_field(|m| &m.cs)?,
                cc: upload_field(|m| &m.cc)?,
                ss: upload_field(|m| &m.ss)?,
                columns: upload(exec, &model.columns)?,
                xyz: upload(exec, &model.coordinates)?,
                coefficients: upload_field(|m| &m.coefficients)?,
                operators: upload(
                    exec,
                    &[model.operators.as_slice(), model.nbody.as_slice()].concat(),
                )?,
                energies: upload_field(|m| &m.energies)?,
                fix: upload_field(|m| &m.fix)?,
                lookup: alloc_i32(w * 2 * model.ns)?,
                counts: alloc_i32(w * geom.nproj)?,
                ratio_planes: (model.nq > 1 && model.backflow.is_empty())
                    .then(|| alloc_i32(w * model.nq))
                    .transpose()?,
                overlaps: exec.alloc_f64(w * lanes)?,
                logs: exec.alloc_f64(w)?,
                derivatives: product(sr_np, lanes * samples)?,
                values: exec.alloc_f64(w * model.energies.len())?,
                local_energy: product(lanes * samples, 1)?,
                mean: exec.alloc_f64(sr_np + 1)?,
                gram,
                ho: product(sr_np, 1)?,
                variance: exec.alloc_f64(sr_np)?,
                cutoff: exec.alloc_f64(1)?,
                rhs: exec.alloc_f64(sr_np)?,
                info: alloc_i32(2)?,
                workspace: exec.alloc_f64(workspace_len)?,
                workspace_len,
                reweight: if model.data.modpara.reweight == 1 {
                    Some(ReweightBuffers {
                        rebuild_all: upload(exec, &vec![1i32; w * model.nq])?,
                        weights: exec.alloc_f64(samples)?,
                        total: exec.alloc_f64(1)?,
                    })
                } else {
                    None
                },
                history: exec.alloc_f64(config.nsteps)?,
                restart: restart::Window::allocate(exec, &model)?,
                initial_tape: alloc_i32(w * (n + 2 * model.ns + 16))?,
                initial_scratch: alloc_i32(w * (n + model.ns))?,
                candidate: alloc_i32(w)?,
                remaining: alloc_i32(1)?,
                cg: cg_layout
                    .as_ref()
                    .map(|layout| layout.allocate(exec, w))
                    .transpose()?,
            })
        })
        .map_err(|e| e.to_string())?;
        if !model.backflow.is_empty() {
            let table = with_raw_exec(backend, "mvmc.opt.backflow", |exec| {
                upload(exec, &model.backflow)
            })
            .map_err(|e| e.to_string())?;
            resident.backflow = Some((table, buffers.parameters.clone()));
        }
        Ok(Self {
            model,
            resident,
            buffers,
            warmup,
            interval,
            steps: config.nsteps,
            samples,
            sample_start: 0,
            tenferro_products,
        })
    }

    fn slater(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        if self.resident.backflow.is_some() {
            return Ok(());
        }
        let b = &self.buffers;
        let m = &self.model;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // FSZ writes every entry of the 2ns x 2ns plane (C UpdateSlaterElm_fsz);
        // the normal kernels write the four spin blocks of one (r, c) pair.
        let items = m.nq * m.ns * m.ns * if m.fsz { 4 } else { 1 };
        unsafe {
            exec.launch(
                module.function(if m.fsz && m.complex {
                    "opt_slater_f_c"
                } else if m.fsz {
                    "opt_slater_f"
                } else if m.complex {
                    "opt_slater_c"
                } else {
                    "opt_slater"
                })?,
                (items.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &[
                    p(&self.resident.sampler.slater)?,
                    p(&b.parameters)?,
                    p(&b.pa)?,
                    p(&b.pb)?,
                    p(&b.sa)?,
                    p(&b.sb)?,
                ]
                .into_iter()
                // C UpdateSlaterElm_fsz has no spin-projection weights.
                .chain(if m.fsz {
                    vec![]
                } else {
                    vec![p(&b.cs)?, p(&b.cc)?, p(&b.ss)?]
                })
                .chain([i(m.ns), i(m.nq)])
                .collect::<Vec<_>>(),
            )
        }
    }

    fn counts(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let m = &self.model;
        let s = &self.resident.sampler;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        unsafe {
            exec.launch(
                module.function("opt_counts")?,
                (s.geom.walkers as u32, 1, 1),
                256,
                0,
                &[
                    p(&s.ele)?,
                    p(&s.occ)?,
                    p(&b.lookup)?,
                    p(&b.counts)?,
                    p(&s.gutz)?,
                    p(&s.jast)?,
                    // Complex mode: the real projection copy (C creal(Proj)).
                    p(if m.complex { &s.params } else { &b.parameters })?,
                    p(&s.pf)?,
                    p(&s.weights)?,
                    p(&b.overlaps)?,
                    p(&b.logs)?,
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(m.ng),
                    i(m.nj),
                    self.resident.dh_ptr(exec)?,
                    i(m.n2),
                    i(m.n4),
                    i(m.split()),
                ],
            )?;
            if m.complex {
                // The complex overlap replaces opt_counts' real-table value.
                let w = s.geom.walkers;
                exec.launch(
                    module.function("opt_overlaps_c")?,
                    (w.div_ceil(128) as u32, 1, 1),
                    128,
                    0,
                    &[p(&b.overlaps)?, p(&s.pf)?, p(&s.weights)?, i(m.nq), i(w)],
                )?;
            }
            Ok(())
        }
    }

    /// C MakeRBMCnt hidden fields of every walker from its current occupation.
    /// No-op without RBM terms.
    fn rbm_theta(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        let Some(r) = &self.resident.rbm else {
            return Ok(());
        };
        let s = &self.resident.sampler;
        let items = s.geom.walkers * r.nneuron;
        if items == 0 {
            return Ok(());
        }
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: theta holds walkers*nneuron model scalars, occ walkers*2*ns i32.
        unsafe {
            exec.launch(
                module.function("opt_rbm_theta")?,
                (items.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    p(&r.theta)?,
                    p(&s.occ)?,
                    p(&r.tables)?,
                    p(&r.weights)?,
                    i(self.model.ns),
                    i(r.nneuron),
                    i(s.geom.walkers),
                    p(&self.resident.error)?,
                    Arg::I(i32::from(self.model.complex)),
                ],
            )
        }
    }

    fn initialize<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<(), String> {
        let w = self.resident.sampler.geom.walkers;
        with_raw_exec(backend, "mvmc.opt.initial_model", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            self.slater(exec, &module)?;
            unsafe {
                exec.launch(
                    module.function("opt_fill")?,
                    (w.div_ceil(256) as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(exec.ptr(&self.resident.sampler.rebuild)?),
                        i(1),
                        i(w),
                    ],
                )
            }
        })
        .map_err(|e| e.to_string())?;
        for _ in 0..100 {
            let remaining = with_raw_exec(backend, "mvmc.opt.initialize", |exec| {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                let interval = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
                let m = &self.model;
                let words = w * (2 * m.ne + 2 * m.ns + 16);
                self.resident
                    .rng
                    .fill_u32(exec, &mut self.buffers.initial_tape, words)?;
                let s = &self.resident.sampler;
                let b = &self.buffers;
                let g = s.geom;
                let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
                let (nt, shared) = crate::pfaffian::launch_geometry(g.n, 8, m.lanes());
                let mut remaining = [0i32];
                unsafe {
                    exec.zero_bytes(exec.ptr(&b.remaining)?, 4)?;
                    exec.launch(
                        module.function("opt_initial")?,
                        (w.div_ceil(128) as u32, 1, 1),
                        128,
                        0,
                        &[
                            p(&s.ele)?,
                            p(&b.initial_scratch)?,
                            p(&b.initial_tape)?,
                            p(&s.rebuild)?,
                            p(&b.candidate)?,
                            self.resident.localspin_ptr(exec)?,
                            i(m.ns),
                            i(m.ne),
                            i(w),
                            i(m.nup),
                            Arg::I(i32::from(m.fsz)),
                            Arg::I(m.projected_path),
                        ],
                    )?;
                    self.counts(exec, &module)?;
                    self.rbm_theta(exec, &module)?;
                    let mut factor_args = vec![
                        p(&s.rebuild)?,
                        p(&self.resident.error)?,
                        p(&s.ele)?,
                        p(&s.slater)?,
                        p(&s.planes)?,
                        p(&s.pfinv_w)?,
                        p(&s.pfinv_out)?,
                        p(&s.pfinv_pf)?,
                        p(&s.pfinv_st)?,
                        i(g.n),
                        i(m.split()),
                        i(m.ns),
                        i(m.nq),
                    ];
                    if m.complex {
                        factor_args.extend(self.resident.backflow_args(exec)?);
                        factor_args.push(p(&s.occ)?);
                    } else {
                        factor_args.push(Arg::I(
                            ((m.data.modpara.lanczos_mode > 0
                                && m.data.modpara.vmc_calc_mode == 1)
                                || (m.nq == 1 && m.data.modpara.vmc_calc_mode == 0))
                                .into(),
                        ));
                    }
                    exec.launch(
                        interval.function(if m.complex {
                            "interval_complex_factor"
                        } else {
                            "interval_resident_factor"
                        })?,
                        ((w * m.nq) as u32, 1, 1),
                        nt,
                        shared,
                        &factor_args,
                    )?;
                    exec.launch(
                        module.function(if m.complex {
                            "opt_initial_commit_c"
                        } else {
                            "opt_initial_commit"
                        })?,
                        (w as u32, 1, 1),
                        256,
                        0,
                        &[
                            p(&s.rebuild)?,
                            p(&b.candidate)?,
                            p(&s.pfinv_st)?,
                            p(&s.pfinv_out)?,
                            p(&s.pfinv_pf)?,
                            p(&s.weights)?,
                            p(&b.logs)?,
                            p(&s.inv)?,
                            p(&s.pf)?,
                            p(&s.logip)?,
                            p(&s.aw)?,
                            p(&b.remaining)?,
                            i(g.n),
                            i(m.nq),
                            Arg::D(self.resident.guide_scale),
                        ],
                    )?;
                    exec.download(&mut remaining, exec.ptr(&b.remaining)?)?;
                }
                Ok(remaining[0])
            })
            .map_err(|e| e.to_string())?;
            if remaining == 0 {
                if self.model.repair.enabled {
                    with_raw_exec(backend, "mvmc.repair.initialize", |exec| {
                        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                        self.rebuild_all(exec, &module)
                    })
                    .map_err(|e| e.to_string())?;
                }
                return Ok(());
            }
        }
        Err(format!(
            "GPU Opt failed: {}",
            ResidentFailure::Initialization
        ))
    }

    /// Dynamic shared bytes of the dense single-block fallbacks: n sites, 2n doubles.
    fn dense_shared(&self) -> u32 {
        let n = 2 * self.model.ne;
        (((n + 1) & !1) * 4 + 2 * n * 8 * self.model.lanes()) as u32
    }

    /// Exact minor cofactors for invalid planes; every valid plane returns.
    fn cofactors(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        let m = &self.model;
        let s = &self.resident.sampler;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: per-plane scratch `planes` and the inverse table are sized
        // walkers*nq*n*n; one stream orders this before the derivatives.
        unsafe {
            exec.launch(
                module.function(if m.complex {
                    "opt_cofactors_c"
                } else {
                    "opt_cofactors"
                })?,
                ((s.geom.walkers * m.nq) as u32, 1, 1),
                256,
                self.dense_shared(),
                &[
                    p(&s.inv)?,
                    p(&self.resident.valid)?,
                    p(&s.ele)?,
                    p(&s.slater)?,
                    p(&s.planes)?,
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(s.geom.walkers),
                    p(&self.resident.error)?,
                    i(m.split()),
                ],
            )
        }
    }

    /// Full-Pfaffian terms for walkers with an invalid plane, after `opt_energy_terms`.
    pub(crate) fn energy_fallback(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        values: &DeviceBuffer,
        operators: &DeviceBuffer,
        terms: usize,
        has_nbody: bool,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let m = &self.model;
        let s = &self.resident.sampler;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        if m.complex {
            // SAFETY: as opt_energy_terms_c, plus per-walker complex `planes` scratch.
            return unsafe {
                exec.launch(
                    module.function("opt_energy_fallback_c")?,
                    (s.geom.walkers as u32, 1, 1),
                    256,
                    self.dense_shared(),
                    &[
                        p(values)?,
                        p(operators)?,
                        p(&s.ele)?,
                        p(&s.occ)?,
                        p(&b.lookup)?,
                        p(&b.overlaps)?,
                        p(&s.gutz)?,
                        p(&s.jast)?,
                        p(&s.params)?,
                        p(&s.slater)?,
                        p(&s.weights)?,
                        p(b.ratio_planes.as_ref().unwrap_or(self.observation_valid()))?,
                        p(&s.planes)?,
                        i(m.ns),
                        i(m.ne),
                        i(m.nq),
                        i(m.ng),
                        i(m.nj),
                        i(terms),
                        i(s.geom.walkers),
                        p(&self.resident.error)?,
                        Arg::I(i32::from(m.fsz)),
                        self.resident.backflow_args(exec)?[0],
                        self.resident.backflow_args(exec)?[1],
                        Arg::I(i32::from(has_nbody)),
                        self.sample_weight_args(exec)?[0],
                        Arg::I(m.projected_path),
                        self.resident.dh_ptr(exec)?,
                        i(m.n2),
                        i(m.n4),
                    ]
                    .into_iter()
                    .chain(self.resident.rbm_args(exec)?)
                    .collect::<Vec<_>>(),
                )
            };
        }
        // SAFETY: as opt_energy_terms, plus per-walker `planes` scratch.
        unsafe {
            exec.launch(
                module.function("opt_energy_fallback")?,
                (s.geom.walkers as u32, 1, 1),
                256,
                self.dense_shared(),
                &[
                    p(values)?,
                    p(operators)?,
                    p(&s.ele)?,
                    p(&s.occ)?,
                    p(&b.lookup)?,
                    p(&b.overlaps)?,
                    p(&s.gutz)?,
                    p(&s.jast)?,
                    p(&b.parameters)?,
                    p(&s.slater)?,
                    p(&s.weights)?,
                    p(b.ratio_planes.as_ref().unwrap_or(self.observation_valid()))?,
                    p(&s.planes)?,
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(m.ng),
                    i(m.nj),
                    i(terms),
                    i(s.geom.walkers),
                    p(&self.resident.error)?,
                    self.resident.dh_ptr(exec)?,
                    i(m.n2),
                    i(m.n4),
                ]
                .into_iter()
                .chain(self.resident.rbm_args(exec)?)
                .chain([
                    Arg::I(i32::from(m.fsz)),
                    Arg::I(m.projected_path),
                    Arg::I(i32::from(has_nbody)),
                    self.sample_weight_args(exec)?[0],
                ])
                .collect::<Vec<_>>(),
            )
        }
    }

    /// Hamiltonian or Green operator values of all-valid walkers, then the
    /// full-Pfaffian fallback for walkers with an invalid plane.
    pub(crate) fn energy_terms(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        values: &DeviceBuffer,
        operators: &DeviceBuffer,
        terms: usize,
        has_nbody: bool,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let m = &self.model;
        let s = &self.resident.sampler;
        let w = s.geom.walkers;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        if self.resident.backflow.is_some() {
            return self.energy_fallback(exec, module, values, operators, terms, has_nbody);
        }
        if m.complex {
            // SAFETY: `values` holds walkers*terms complex slots; the complex
            // tables were allocated with two FP64 lanes.
            unsafe {
                exec.launch(
                    module.function("opt_energy_terms_c")?,
                    ((terms * w).div_ceil(8) as u32, 1, 1),
                    256,
                    0,
                    &[
                        p(values)?,
                        p(operators)?,
                        p(&s.ele)?,
                        p(&s.occ)?,
                        p(&b.lookup)?,
                        p(&b.overlaps)?,
                        p(&s.gutz)?,
                        p(&s.jast)?,
                        p(&s.params)?,
                        p(&s.slater)?,
                        p(&s.weights)?,
                        p(self.observation_factors().0)?,
                        p(self.observation_factors().1)?,
                        i(m.ns),
                        i(m.ne),
                        i(m.nq),
                        i(m.ng),
                        i(m.nj),
                        i(terms),
                        i(w),
                        p(&self.resident.error)?,
                        p(b.ratio_planes.as_ref().unwrap_or(self.observation_valid()))?,
                        Arg::I(i32::from(m.fsz)),
                        Arg::I(m.projected_path),
                        self.resident.dh_ptr(exec)?,
                        i(m.n2),
                        i(m.n4),
                    ]
                    .into_iter()
                    .chain(self.resident.rbm_args(exec)?)
                    .chain([self.sample_weight_args(exec)?[0]])
                    .collect::<Vec<_>>(),
                )?;
            }
            return self.energy_fallback(exec, module, values, operators, terms, has_nbody);
        }
        // SAFETY: `values` holds walkers*terms FP64 slots and `operators`
        // 7*terms i32 codes; every resident table is sized by the model.
        unsafe {
            exec.launch(
                module.function("opt_energy_terms")?,
                ((terms * w).div_ceil(8) as u32, 1, 1),
                256,
                0,
                &[
                    p(values)?,
                    p(operators)?,
                    p(&s.ele)?,
                    p(&s.occ)?,
                    p(&b.lookup)?,
                    p(&b.overlaps)?,
                    p(&s.gutz)?,
                    p(&s.jast)?,
                    p(&b.parameters)?,
                    p(&s.slater)?,
                    p(&s.weights)?,
                    p(self.observation_factors().0)?,
                    p(self.observation_factors().1)?,
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(m.ng),
                    i(m.nj),
                    i(terms),
                    i(w),
                    p(&self.resident.error)?,
                    p(b.ratio_planes.as_ref().unwrap_or(self.observation_valid()))?,
                    self.resident.dh_ptr(exec)?,
                    i(m.n2),
                    i(m.n4),
                ]
                .into_iter()
                .chain(self.resident.rbm_args(exec)?)
                .chain([
                    Arg::I(i32::from(m.fsz)),
                    Arg::I(m.projected_path),
                    self.sample_weight_args(exec)?[0],
                ])
                .collect::<Vec<_>>(),
            )?;
        }
        self.energy_fallback(exec, module, values, operators, terms, has_nbody)
    }

    // The stack for each lane has samples rows. Each launch writes one
    // contiguous walker batch, with a full-stack stride for imaginary rows.
    fn sample_ptr(
        &self,
        exec: &RawExec<'_, '_>,
        buffer: &DeviceBuffer,
        width: usize,
    ) -> tenferro_tensor::Result<Arg> {
        Ok(Arg::P(tenferro_ext::raw_exec::at8(
            exec.ptr(buffer)?,
            self.sample_start * width,
        )))
    }

    fn sample_weight_args(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<[Arg; 2]> {
        match &self.buffers.reweight {
            Some(r) => Ok([
                self.sample_ptr(exec, &r.weights, 1)?,
                Arg::P(exec.ptr(&r.total)?),
            ]),
            None => Ok([Arg::P(0), Arg::P(0)]),
        }
    }

    // C saves the sampling log amplitude before refactoring each configuration.
    // Both split estimators need that history even when the live chain refreshes.
    fn copy_sampled_logs(
        &self,
        exec: &RawExec<'_, '_>,
        live: &State,
        first: usize,
    ) -> tenferro_tensor::Result<()> {
        let needs_log =
            |state: &State| state.buffers.reweight.is_some() || state.resident.guide_scale > 0.;
        if needs_log(self) != needs_log(live) {
            return Err(gpu_error("split sampled log requirements differ"));
        }
        if !needs_log(self) {
            return Ok(());
        }
        let source = &live.resident.sampler;
        let target = &self.resident.sampler;
        if first > source.geom.walkers || target.geom.walkers > source.geom.walkers - first {
            return Err(gpu_error("invalid split reweight walker range"));
        }
        // SAFETY: both samplers store one FP64 log per walker on this device.
        // The checked range corresponds to the shard's contiguous label rows.
        unsafe {
            exec.copy_device(
                exec.ptr(&target.logip)?,
                tenferro_ext::raw_exec::at8(exec.ptr(&source.logip)?, first),
                target.logip.byte_len(),
            )
        }
    }

    fn prepare_observation(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        refresh: bool,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        if refresh {
            if let Some(r) = &b.reweight {
                let s = &self.resident.sampler;
                // PhysCal reuses one window. Preserve the pre-refresh log
                // in the output slot until opt_reweight consumes it.
                debug_assert_eq!(self.sample_start, 0);
                unsafe {
                    exec.copy_device(
                        exec.ptr(&r.weights)?,
                        exec.ptr(&s.logip)?,
                        8 * s.geom.walkers,
                    )?;
                }
            }
            self.rebuild_all(exec, module)?;
        }
        self.counts(exec, module)?;
        if let Some(reweight) = &b.reweight {
            let sampler = &self.resident.sampler;
            let g = sampler.geom;
            // The committed refresh leaves the same detached factor buffers.
            if !refresh {
                let interval = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
                if self.model.complex {
                    self.resident
                        .enqueue_complex_factor(exec, &interval, &reweight.rebuild_all)?;
                } else {
                    self.resident
                        .enqueue_real_factor(exec, &interval, &reweight.rebuild_all)?;
                }
            }
            let p = |buffer| exec.ptr(buffer).map(Arg::P);
            // SAFETY: the detached factor stage filled all walker-plane scratch.
            // Its inverse and overlap are used only for the current observations.
            unsafe {
                exec.launch(
                    module.function("opt_reweight")?,
                    (g.walkers as u32, 1, 1),
                    128,
                    0,
                    &[
                        self.sample_ptr(exec, &reweight.weights, 1)?,
                        p(&b.overlaps)?,
                        p(&sampler.pfinv_out)?,
                        p(&sampler.pfinv_pf)?,
                        p(&sampler.pfinv_st)?,
                        p(&sampler.weights)?,
                        p(&b.logs)?,
                        p(if refresh {
                            &reweight.weights
                        } else {
                            &sampler.logip
                        })?,
                        p(&self.resident.error)?,
                        i(g.n),
                        i(g.nqp),
                        i(self.model.lanes()),
                        i(g.nsite),
                        p(&sampler.occ)?,
                    ]
                    .into_iter()
                    .chain(self.resident.rbm_args(exec)?)
                    .collect::<Vec<_>>(),
                )?;
            }
        }
        if let Some(usable) = &b.ratio_planes {
            let s = &self.resident.sampler;
            let g = s.geom;
            let p = |buffer| exec.ptr(buffer).map(Arg::P);
            let i = |n: usize| Arg::I(n as i32);
            // SAFETY: one warp per walker-plane. Both tables use the model's
            // lane count and the mask has one i32 per plane.
            unsafe {
                exec.launch(
                    module.function("opt_ratio_planes")?,
                    ((g.walkers * g.nqp) as u32, 1, 1),
                    32,
                    0,
                    &[
                        p(usable)?,
                        p(self.observation_valid())?,
                        p(&s.ele)?,
                        p(&s.slater)?,
                        p(self.observation_factors().0)?,
                        i(g.nsite),
                        i(g.n),
                        i(self.model.split()),
                        i(g.nqp),
                        i(self.model.lanes()),
                        p(&self.resident.error)?,
                    ],
                )?;
            }
        }
        Ok(())
    }

    // Only nonzero-weight rows use detached factors. Those rows passed
    // every plane status check, regardless of the chain's validity mask.
    fn observation_valid(&self) -> &DeviceBuffer {
        self.buffers
            .reweight
            .as_ref()
            .map_or(&self.resident.valid, |r| &r.rebuild_all)
    }

    fn observation_factors(&self) -> (&DeviceBuffer, &DeviceBuffer) {
        let s = &self.resident.sampler;
        if self.buffers.reweight.is_some() {
            (&s.pfinv_out, &s.pfinv_pf)
        } else {
            (&s.inv, &s.pf)
        }
    }

    fn finish_weights(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        require_positive: bool,
    ) -> tenferro_tensor::Result<()> {
        if self.sample_start + self.resident.sampler.geom.walkers < self.samples {
            return Ok(());
        }
        self.finish_all_weights(exec, module, require_positive)
    }

    // A split Opt root assembles all windows without advancing sample_start.
    fn finish_all_weights(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        require_positive: bool,
    ) -> tenferro_tensor::Result<()> {
        let Some(reweight) = &self.buffers.reweight else {
            return Ok(());
        };
        let p = |b| exec.ptr(b).map(Arg::P);
        // SAFETY: every sample now has its final weight, including skipped energies.
        unsafe {
            exec.launch(
                module.function("opt_reweight_total")?,
                (1, 1, 1),
                1,
                0,
                &[
                    p(&reweight.total)?,
                    p(&reweight.weights)?,
                    i(self.samples),
                    p(&self.resident.error)?,
                    Arg::I(require_positive.into()),
                ],
            )
        }
    }

    fn observe(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        self.observe_rows(exec, module)?;
        self.finish_weights(exec, module, true)
    }

    // A split sample range can have zero weight even when the entire step is valid.
    fn observe_rows(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        self.prepare_observation(exec, module, false)?;
        let b = &self.buffers;
        let m = &self.model;
        let s = &self.resident.sampler;
        let w = s.geom.walkers;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        if b.reweight.is_none() {
            self.cofactors(exec, module)?;
        }
        if m.complex {
            return self.observe_complex(exec, module);
        }
        unsafe {
            exec.launch(
                module.function("opt_derivatives")?,
                ((m.np * w).div_ceil(8) as u32, 1, 1),
                256,
                0,
                &[
                    self.sample_ptr(exec, &b.derivatives, m.sr_dimension())?,
                    p(&b.counts)?,
                    p(&b.lookup)?,
                    p(&b.columns)?,
                    p(&b.xyz)?,
                    p(&b.coefficients)?,
                    p(self.observation_factors().0)?,
                    p(self.observation_factors().1)?,
                    p(&s.weights)?,
                    p(&b.overlaps)?,
                    i(m.np),
                    i(m.nproj),
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(w),
                    p(&self.resident.error)?,
                    p(self.observation_valid())?,
                    i(m.nrbm),
                    p(&b.fix)?,
                    i(m.fix.len()),
                    i(m.nopt),
                    self.sample_weight_args(exec)?[0],
                ],
            )?;
            self.rbm_diff(exec, module)?;
            let terms = m.energies.len();
            if terms > 0 {
                self.energy_terms(
                    exec,
                    module,
                    &b.values,
                    &b.operators,
                    terms,
                    !m.nbody.is_empty(),
                )?;
            }
            exec.launch(
                module.function("opt_energy")?,
                (w.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    self.sample_ptr(exec, &b.local_energy, 1)?,
                    p(&b.values)?,
                    p(&b.energies)?,
                    i(terms),
                    i(w),
                    p(&self.resident.error)?,
                    self.sample_weight_args(exec)?[0],
                ],
            )?;
        }
        Ok(())
    }

    fn rbm_diff(&self, exec: &RawExec<'_, '_>, module: &RawModule) -> tenferro_tensor::Result<()> {
        let m = &self.model;
        let b = &self.buffers;
        let s = &self.resident.sampler;
        let w = s.geom.walkers;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: one thread per walker writes only its RBM columns, in
        // both stacked rows for complex SR, or a single row for real SR.
        unsafe {
            if let Some(r) = &self.resident.rbm {
                exec.launch(
                    module.function("opt_rbm_diff")?,
                    (w.div_ceil(64) as u32, 1, 1),
                    64,
                    0,
                    &[
                        self.sample_ptr(exec, &b.derivatives, m.sr_dimension())?,
                        p(&s.occ)?,
                        p(&r.theta)?,
                        p(&r.tables)?,
                        i(m.np),
                        i(m.nproj),
                        i(m.nrbm),
                        i(m.ns),
                        i(r.nneuron),
                        i(w),
                        p(&self.resident.error)?,
                        i(if m.complex { self.samples } else { 0 }),
                        self.sample_weight_args(exec)?[0],
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// Complex derivatives and local energies (C SlaterElmDiff_fcmp,
    /// CalculateHamiltonian) into the stacked SR rows of `opt/complex.cu`.
    fn observe_complex(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let m = &self.model;
        let s = &self.resident.sampler;
        let w = s.geom.walkers;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: derivatives hold 2*samples x 2np FP64 values, every complex table
        // two lanes; one stream orders the cofactors before this launch.
        unsafe {
            exec.launch(
                module.function("opt_derivatives_c")?,
                ((m.np * w).div_ceil(8) as u32, 1, 1),
                256,
                0,
                &[
                    self.sample_ptr(exec, &b.derivatives, m.sr_dimension())?,
                    p(&b.counts)?,
                    p(&b.lookup)?,
                    p(&b.columns)?,
                    p(&b.xyz)?,
                    p(&b.coefficients)?,
                    p(self.observation_factors().0)?,
                    p(self.observation_factors().1)?,
                    p(&s.weights)?,
                    p(&b.overlaps)?,
                    i(m.np),
                    i(m.nproj),
                    i(m.ns),
                    i(m.ne),
                    i(m.nq),
                    i(w),
                    p(&self.resident.error)?,
                    p(self.observation_valid())?,
                    self.resident.backflow_args(exec)?[0],
                    self.resident.backflow_args(exec)?[1],
                    p(&s.ele)?,
                    p(&s.occ)?,
                    Arg::I(i32::from(m.fsz)),
                    self.sample_weight_args(exec)?[0],
                    if m.nopt == 0 { Arg::P(0) } else { p(&b.fix)? },
                    i(m.nopt),
                    i(self.samples),
                    i(m.nrbm),
                    Arg::I(m.real_backflow().into()),
                ],
            )?;
            self.rbm_diff(exec, module)?;
            let terms = m.energies.len() / 2;
            if terms > 0 {
                self.energy_terms(
                    exec,
                    module,
                    &b.values,
                    &b.operators,
                    terms,
                    !m.nbody.is_empty(),
                )?;
            }
            exec.launch(
                module.function("opt_energy_c")?,
                (w.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    self.sample_ptr(exec, &b.local_energy, 1)?,
                    p(&b.values)?,
                    p(&b.energies)?,
                    i(terms),
                    i(w),
                    p(&self.resident.error)?,
                    self.sample_weight_args(exec)?[0],
                    i(self.samples),
                ],
            )?;
        }
        Ok(())
    }

    fn direct_means(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let np = self.model.sr_dimension();
        let w = self.samples;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let [weights, total] = self.sample_weight_args(exec)?;
        // SAFETY: the derivative, local energy and mean buffers match the kernel ABI.
        unsafe {
            exec.launch(
                module.function("opt_means")?,
                ((np + 1) as u32, 1, 1),
                256,
                0,
                &[
                    p(&b.mean)?,
                    p(&b.derivatives)?,
                    p(&b.local_energy)?,
                    i(np),
                    i(w),
                    weights,
                    total,
                ],
            )?;
        }
        self.scale_sr_samples(exec, module)
    }

    fn scale_sr_samples(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let np = self.model.sr_dimension();
        let w = self.samples;
        let p = |b| exec.ptr(b).map(Arg::P);
        let [weights, _] = self.sample_weight_args(exec)?;
        // SAFETY: both real and imaginary stacks contain exactly w samples.
        unsafe {
            if b.reweight.is_some() {
                let rows = self.model.lanes() * w;
                exec.launch(
                    module.function("opt_scale_sr_samples")?,
                    (rows as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&b.derivatives)?,
                        p(&b.local_energy)?,
                        weights,
                        i(np),
                        i(w),
                        p(&self.resident.error)?,
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn direct_raw_products(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let np = self.model.sr_dimension();
        let rows = self.model.lanes() * self.samples;
        sr_product(
            exec,
            SrProduct::gram(np, rows),
            &b.derivatives,
            &b.derivatives,
            &b.gram,
        )?;
        sr_product(
            exec,
            SrProduct::energy(np, rows),
            &b.derivatives,
            &b.local_energy,
            &b.ho,
        )
    }

    fn direct_tensor_products<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> tenferro_tensor::Result<()> {
        let b = &mut self.buffers;
        let np = self.model.sr_dimension();
        let rows = self.model.lanes() * self.samples;
        dot_general_f64_into(
            backend,
            &b.derivatives,
            &b.derivatives,
            &SrProduct::gram(np, rows).dot,
            &mut b.gram,
        )?;
        dot_general_f64_into(
            backend,
            &b.derivatives,
            &b.local_energy,
            &SrProduct::energy(np, rows).dot,
            &mut b.ho,
        )
    }

    /// Assemble masked covariance and factor it in place. The factor/solve
    /// status remains on the device until the parameter update checks it.
    fn solve_direct(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        step: usize,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let np = self.model.sr_dimension();
        let w = self.samples;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let mp = &self.model.data.modpara;
        let [_, total] = self.sample_weight_args(exec)?;
        // SAFETY: Gram, workspace and SR vectors were allocated for np parameters.
        unsafe {
            exec.launch(
                module.function("opt_variance")?,
                (np.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &[
                    p(&b.variance)?,
                    p(&b.gram)?,
                    p(&b.mean)?,
                    i(np),
                    i(w),
                    total,
                ],
            )?;
            exec.launch(
                module.function("opt_cutoff")?,
                (1, 1, 1),
                1,
                0,
                &[
                    p(&b.cutoff)?,
                    p(&b.variance)?,
                    p(&b.mean)?,
                    p(&b.history)?,
                    i(step),
                    i(np),
                    Arg::D(mp.dsr_opt_red_cut),
                    Arg::I(0),
                ],
            )?;
            exec.launch(
                module.function("opt_system")?,
                (np.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    p(&b.gram)?,
                    p(&b.rhs)?,
                    p(&b.ho)?,
                    p(&b.mean)?,
                    p(&b.variance)?,
                    p(&b.cutoff)?,
                    p(&b.flags)?,
                    i(np),
                    i(w),
                    Arg::D(mp.dsr_opt_sta_del),
                    Arg::D(mp.dsr_opt_step_dt),
                    total,
                    Arg::I(0),
                ],
            )?;
            exec.dpotrf_solve(
                exec.ptr(&b.gram)?,
                exec.ptr(&b.rhs)?,
                np,
                exec.ptr(&b.workspace)?,
                b.workspace_len,
                exec.ptr(&b.info)?,
            )?;
        }
        Ok(())
    }

    fn update(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        step: usize,
    ) -> tenferro_tensor::Result<()> {
        if self.buffers.cg.is_some() {
            self.solve_cg(exec, module, step)?;
        } else {
            self.direct_means(exec, module)?;
            self.direct_raw_products(exec)?;
            self.solve_direct(exec, module, step)?;
        }
        self.apply_update(exec, module)
    }

    fn apply_update(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        self.update_parameters(exec, module)?;
        // C VMCMakeSample rebuilds rbmCnt with the new coefficients (vmcmake.c:72-79).
        self.rbm_theta(exec, module)?;
        self.slater(exec, module)?;
        self.rebuild_all(exec, module)
    }

    fn update_parameters(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let b = &self.buffers;
        let m = &self.model;
        let np = m.sr_dimension();
        let s = &self.resident.sampler;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        unsafe {
            exec.launch(
                module.function("opt_update")?,
                (np.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    p(&b.parameters)?,
                    p(&b.rhs)?,
                    p(&b.info)?,
                    p(&self.resident.error)?,
                    i(np),
                ],
            )?;
            if m.complex {
                exec.launch(
                    module.function("opt_gauge_c")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[
                        p(&b.parameters)?,
                        p(&s.params)?,
                        i(m.np),
                        i(m.ng),
                        i(m.ncharge),
                        i(m.nproj),
                        Arg::I(i32::from(m.shift)),
                        p(&self.resident.error)?,
                        i(m.data.slater_offset()),
                        p(&s.weights)?,
                        if m.nopt == 0 { Arg::P(0) } else { p(&b.fix)? },
                        i(m.nq),
                        i(m.nopt),
                        i(m.n2),
                        i(m.n4),
                        Arg::I(i32::from(m.shift_dh2)),
                        Arg::I(i32::from(m.shift_dh4)),
                        self.resident.rbm_args(exec)?[1],
                        i(m.nrbm),
                    ],
                )?;
            } else {
                exec.launch(
                    module.function("opt_gauge")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[
                        p(&b.parameters)?,
                        p(&s.params)?,
                        i(np),
                        i(m.ng),
                        i(m.nj),
                        i(m.ncharge),
                        i(m.n2),
                        i(m.n4),
                        Arg::I(i32::from(m.shift)),
                        Arg::I(i32::from(m.shift_dh2)),
                        Arg::I(i32::from(m.shift_dh4)),
                        p(&self.resident.error)?,
                        match &self.resident.rbm {
                            Some(r) => p(&r.weights)?,
                            None => Arg::P(0),
                        },
                        i(m.nrbm),
                        i(m.nopt),
                        p(&s.weights)?,
                        p(&b.fix)?,
                        i(m.fix.len()),
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn rebuild_all(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.resident.sampler;
        let w = s.geom.walkers;
        // SAFETY: the sampler owns one i32 rebuild flag per walker.
        unsafe {
            exec.launch(
                module.function("opt_fill")?,
                (w.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &[Arg::P(exec.ptr(&s.rebuild)?), i(1), i(w)],
            )?;
        }
        let interval = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        self.resident.enqueue_rebuild(exec, &interval)
    }

    fn sample_step(
        &mut self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let walkers = self.resident.sampler.geom.walkers;
        for start in (0..self.samples).step_by(walkers) {
            self.resident.enqueue_random(exec, self.interval)?;
            self.sample_start = start;
            let observed = self.observe(exec, module);
            self.sample_start = 0;
            observed?;
        }
        Ok(())
    }

    fn run<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<(), String> {
        if self.tenferro_products {
            return self
                .run_with_tensor_products(backend)
                .map_err(|error| error.to_string());
        }
        // One raw scope for the complete warmup/optimization series. No intermediate
        // host reads, transfers, or per-step stream synchronization.
        with_raw_exec(backend, "mvmc.opt.run", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            self.resident.enqueue_random(exec, self.warmup)?;
            for step in 0..self.steps {
                self.sample_step(exec, &module)?;
                self.capture_energy(exec, &module, step)?;
                self.update(exec, &module, step)?;
                self.record_restart(exec, &module, step)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    fn tensor_products<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> tenferro_tensor::Result<()> {
        if self.tenferro_products {
            if let Err(error) = self.direct_tensor_products(backend) {
                if !tensor_product_unavailable(&error) {
                    return Err(error);
                }
                self.tenferro_products = false;
            }
        }
        Ok(())
    }

    fn finish_direct(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        step: usize,
    ) -> tenferro_tensor::Result<()> {
        if !self.tenferro_products {
            self.direct_raw_products(exec)?;
        }
        self.solve_direct(exec, module, step)?;
        self.apply_update(exec, module)?;
        self.record_restart(exec, module, step)
    }

    fn run_with_tensor_products<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> tenferro_tensor::Result<()> {
        let submit = (|| {
            for step in 0..self.steps {
                // SAFETY: all launches use the resident state and cached modules.
                // The terminal sync below also executes after a submission error.
                unsafe {
                    enqueue_raw_exec(backend, "mvmc.opt.observe", |exec| {
                        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                        if step == 0 {
                            self.resident.enqueue_random(exec, self.warmup)?;
                        }
                        self.sample_step(exec, &module)?;
                        self.capture_energy(exec, &module, step)?;
                        self.direct_means(exec, &module)
                    })?;
                }
                self.tensor_products(backend)?;
                // SAFETY: same resident owners and terminal sync as above.
                unsafe {
                    enqueue_raw_exec(backend, "mvmc.opt.update", |exec| {
                        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                        self.finish_direct(exec, &module, step)
                    })?;
                }
            }
            Ok(())
        })();
        let waited = with_raw_exec(backend, "mvmc.opt.finish", |_| Ok(()));
        submit.and(waited)
    }

    fn result<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<OptResult, String> {
        with_raw_exec(backend, "mvmc.opt.result", |exec| {
            let mut error = [0i32];
            unsafe {
                exec.download(&mut error, exec.ptr(&self.resident.error)?)?;
            }
            if let Some(failure) = ResidentFailure::from_status(error[0]) {
                return Err(gpu_error(format!("GPU Opt failed: {failure}")));
            }
            let mut energies = vec![0.; self.steps];
            let mut values = vec![0.; self.model.sr_dimension()];
            unsafe {
                exec.download(&mut energies, exec.ptr(&self.buffers.history)?)?;
                exec.download(&mut values, exec.ptr(&self.buffers.parameters)?)?;
            }
            let (parameters, parameters_imag) = if self.model.complex {
                values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|z| (z[0], z[1]))
                    .unzip()
            } else {
                let zeros = vec![0.; values.len()];
                (values, zeros)
            };
            let mut cg_iterations = vec![];
            let mut cg_fallback = vec![];
            let mut cg_no_active = vec![];
            if let Some(cg) = &self.buffers.cg {
                cg_iterations = vec![0; self.steps];
                let mut fallback = vec![0; self.steps];
                // SAFETY: one i32 per optimization step in each buffer.
                unsafe {
                    exec.download(&mut cg_iterations, exec.ptr(&cg.iterations)?)?;
                    exec.download(&mut fallback, exec.ptr(&cg.fallback)?)?;
                }
                cg_fallback = fallback
                    .into_iter()
                    .map(|s| (s != i32::MIN).then_some(s))
                    .collect();
                cg_no_active = cg_iterations
                    .iter_mut()
                    .map(|info| {
                        let skipped = *info == cg::NO_ACTIVE;
                        if skipped {
                            *info = 0;
                        }
                        skipped
                    })
                    .collect();
                if cg_no_active.contains(&true) {
                    let full = self.model.flags.len();
                    let fixed = self.model.flags.iter().filter(|&&flag| flag != 1).count();
                    let cut = full - fixed;
                    eprintln!(
                        "warning: SR-CG has no active variational parameter ({fixed} of {full} \
                         parameter slots fixed by OptFlag, {cut} removed by DSROptRedCut); \
                         the parameter update is skipped."
                    );
                }
            }
            Ok(OptResult {
                restart: self
                    .buffers
                    .restart
                    .as_ref()
                    .map(|w| w.download(exec, &self.model))
                    .transpose()?,
                energies,
                parameters,
                parameters_imag,
                cg_iterations,
                cg_fallback,
                cg_no_active,
                seed: self.model.seed,
                walkers: self.resident.sampler.geom.walkers,
                samples_per_step: self.samples,
            })
        })
        .map_err(|e| e.to_string())
    }
}
