//! Single-output general GC PhysCal. Only initialization and final I/O run
//! on the host. The optional C tape is a single upload for reference replay.
use super::{invalid, GeneralGcEndpoints, GeneralGcProposal, GeneralGcWalkers, THREADS};
use mvmc_core::state::{PhysicalQuantities, SlaterElmFlat, VmcOptimizationState};
use mvmc_expert_parsers::{ExpertModeData, Spin};
use num_complex::Complex64;
use sfmt19937::Sfmt19937Rng;
use std::path::Path;
use tenferro_ext::raw_exec::{with_kernel_exec, Arg, DeviceBuffer, DeviceRng, RawExec};
use tenferro_gpu::cuda::CudaEngine;
use tenferro_tensor::Result;

const SOURCE: &str = concat!(
    include_str!("../pfaffian_panel.cuh"),
    "\n",
    include_str!("../resident_complex.cuh"),
    "\n",
    include_str!("../grand_canonical.cu"),
    "\n",
    include_str!("endpoints.cu"),
    "\n",
    include_str!("physcal.cu"),
);
const KERNELS: &[&str] = &["gc_start", "gc_check", "gc_measure", "gc_means"];

/// How to initialize and advance general GC chains from RndSeed.
#[derive(Clone, Copy, Debug)]
pub enum GeneralGcSampling {
    /// Distribute NVMCSample evenly over independent resident walker rows.
    Xorwow { walkers: usize },
    /// Replay the single C chain with one precomputed SFMT tape. The first
    /// initial row must have nonzero amplitude (no variable-length retries).
    CReplay,
}

struct Plan {
    walkers: usize,
    sites: usize,
    initial: usize,
    steps: usize,
    warm: usize,
    saved: usize,
    ops: Vec<[i32; 4]>,
    coefficients: Vec<Complex64>,
}

impl Plan {
    fn new(
        data: &ExpertModeData,
        sampling: GeneralGcSampling,
    ) -> std::result::Result<Self, String> {
        mvmc_core::validation::validate_phys_cal(data)?;
        let p = &data.modpara;
        if !p.grand_canonical
            || p.vmc_calc_mode != 1
            || data.i_flg_orbital_general == 0
            || p.nmp_trans.unsigned_abs() > data.para_qp_trans.len() as u64
            || p.nsp_gauss_leg != 1
            || p.lanczos_mode != 0
            || p.reweight != 0
            || p.n_data_qty_smp != 1
            || p.nsplit_size != 1
            || p.nex_update_path != 0
            || p.rnd_seed < 0
            || !(1..=23170).contains(&p.nsite)
            || !(-1..=2 * p.nsite).contains(&p.gc_init_nelec)
            || p.nvmc_warmup < 0
            || p.nvmc_interval <= 0
            || p.nvmc_sample <= 0
        {
            return Err("CUDA GC PhysCal requires general translation planes, one output, positive sampling counts, nonnegative seed and no Lanczos, reweighting or split".into());
        }
        for (name, _) in &data.namelist {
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
                    | "gutzwiller"
                    | "jastrow"
                    | "spinjastrow"
                    | "orbitalgeneral"
                    | "transsym"
            ) {
                return Err(format!("unsupported CUDA GC PhysCal section {name}"));
            }
        }
        let walkers = match sampling {
            GeneralGcSampling::CReplay => 1,
            GeneralGcSampling::Xorwow { walkers } => walkers,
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
        let mut ops = Vec::new();
        let mut coefficients = Vec::new();
        for t in &data.coulomb_intra_terms {
            let up = id(t.site, Spin::Up)?;
            let dn = id(t.site, Spin::Down)?;
            ops.push([up, -up, dn, -dn]);
            coefficients.push(Complex64::from(t.value));
        }
        for t in &data.transfer_terms {
            ops.push([id(t.site1, t.spin1)?, -id(t.site2, t.spin2)?, 0, 0]);
            coefficients.push(-t.value);
        }
        for &(f, z) in &data.anomalous_terms {
            ops.push(pair(f)?);
            coefficients.push(z);
        }
        for t in &data.green_one_terms {
            ops.push([id(t.site1, t.spin1)?, -id(t.site2, t.spin2)?, 0, 0]);
        }
        for t in &data.green_two_terms {
            ops.push([
                id(t.site1, t.spin1)?,
                -id(t.site2, t.spin2)?,
                id(t.site3, t.spin3)?,
                -id(t.site4, t.spin4)?,
            ]);
        }
        for &f in &data.anomalous_g {
            ops.push(pair(f)?);
        }
        if ops.len() > (i32::MAX as usize - 7) / 2 || coefficients.iter().any(|z| !z.is_finite()) {
            return Err("invalid GC operator table".into());
        }
        Ok(Self {
            walkers,
            sites,
            initial,
            steps,
            warm,
            saved,
            ops,
            coefficients,
        })
    }

    fn run(
        &self,
        exec: &RawExec<'_, '_>,
        data: &ExpertModeData,
        slater: &SlaterElmFlat<Complex64>,
        replay: Option<&mut Sfmt19937Rng>,
    ) -> Result<Vec<f64>> {
        let count = self.walkers;
        let mut state = GeneralGcWalkers::new(exec, self.sites, &vec![&[][..]; count])?;
        let mut m = GeneralGcEndpoints::new(exec, &state, data, slater)?;
        let fields = 7 + 2 * (self.ops.len() - self.coefficients.len());
        let total = fields
            .checked_mul(count)
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("GC sums too large"))?;
        let sums = exec.alloc_f64(total)?;
        let result = exec.alloc_f64(fields + 1)?;
        let error = exec.alloc_bytes(4)?;
        let ops = upload(exec, &self.ops)?;
        let coefficients = upload(exec, &self.coefficients)?;
        let sweeps = self.warm + self.saved;
        let (tape, mut rng) = if let Some(sfmt) = replay {
            let mut words = Vec::new();
            let n = self.initial + 4 * self.steps * sweeps;
            words
                .try_reserve_exact(n)
                .map_err(|_| invalid("cannot allocate GC replay tape"))?;
            words.extend((0..n).map(|_| sfmt.gen_rand32()));
            (upload(exec, &words)?, None)
        } else {
            let mut rng = DeviceRng::new(exec, data.modpara.rnd_seed as u64)?;
            let mut initial = exec.alloc_bytes(4 * self.initial * count)?;
            rng.fill_u32(exec, &mut initial, self.initial * count)?;
            (initial, Some(rng))
        };
        let module = crate::load_module(exec, SOURCE, KERNELS)?;
        let ptr = |buffer: &DeviceBuffer| exec.ptr(buffer).map(Arg::P);
        let grid = ((count as u32).div_ceil(THREADS), 1, 1);
        let walkers = Arg::I(count as i32);
        // SAFETY: initial <= 2*sites, the tape starts with initial words per
        // walker and all current rows were initialized to vacuum.
        unsafe {
            exec.zero_bytes(exec.ptr(&sums)?, sums.byte_len())?;
            exec.zero_bytes(exec.ptr(&error)?, 4)?;
            exec.launch(
                module.function(KERNELS[0])?,
                grid,
                THREADS,
                0,
                &[
                    ptr(&state.current)?,
                    ptr(&tape)?,
                    Arg::I(state.orbitals),
                    Arg::I(self.initial as i32),
                    walkers,
                ],
            )?;
        }
        let mut offset = self.initial;
        for sweep in 0..sweeps {
            for _ in 0..self.steps {
                let proposal = if let Some(device_rng) = &mut rng {
                    state.propose_random(exec, device_rng)?
                } else {
                    state.enqueue_proposal(exec, &tape, offset)?;
                    offset += 4;
                    GeneralGcProposal(&mut state)
                };
                proposal.evaluate_and_commit(exec, &mut m)?;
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
            if sweep < self.warm {
                continue;
            }
            // SAFETY: one block per walker, pair products stay within the
            // full spin-orbital capacity, and the proposal scratch is now free for reuse.
            unsafe {
                exec.launch(
                    module.function(KERNELS[2])?,
                    (count as u32, 1, 1),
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
                        ptr(&ops)?,
                        ptr(&coefficients)?,
                        Arg::I(self.coefficients.len() as i32),
                        Arg::I(self.ops.len() as i32),
                        ptr(&sums)?,
                        ptr(&error)?,
                    ],
                )?;
            }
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
                    Arg::D(data.modpara.nvmc_sample as f64),
                ],
            )?;
            exec.download(&mut values, exec.ptr(&result)?)?;
        }
        if values.pop() != Some(0.) || values.iter().any(|x: &f64| !x.is_finite()) {
            return Err(invalid("invalid GC endpoint or measurement (initial nodes require retries and are unsupported)"));
        }
        Ok(values)
    }
}

fn upload<T: Copy>(exec: &RawExec<'_, '_>, values: &[T]) -> Result<DeviceBuffer> {
    let buffer = exec.alloc_bytes(std::mem::size_of_val(values))?;
    if !values.is_empty() {
        // SAFETY: exact-size destination and initialized scalar or array inputs.
        unsafe {
            exec.upload(exec.ptr(&buffer)?, values)?;
        }
    }
    Ok(buffer)
}

/// Run one indexed general GC PhysCal output. Supported sections are
/// OrbitalGeneral, TransSym, Gutzwiller, Jastrow, SpinJastrow, Trans,
/// CoulombIntra, AnomalousTerm, AnomalousG, OneBodyG and direct TwoBodyG.
pub fn run_general_gc_physcal(
    backend: &mut CudaEngine,
    namelist: &Path,
    initial: &Path,
    output: &Path,
    sampling: GeneralGcSampling,
) -> std::result::Result<(), String> {
    use mvmc_expert_parsers::utils::{parameter_init::init_parameter, qp_weight::init_qp_weight};
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(namelist, false)
        .map_err(|e| e.to_string())?;
    let plan = Plan::new(&data, sampling)?;
    let mut rng = Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
    init_parameter(&mut data, &mut rng)?;
    if !mvmc_core::initial_params::read_initial_def(&mut data, initial)
        .map_err(|e| e.to_string())?
    {
        return Err("GC PhysCal requires valid initial parameters".into());
    }
    init_qp_weight(&mut data);
    let mut state = VmcOptimizationState::zeros(
        plan.sites,
        plan.initial / 2,
        0,
        0,
        data.modpara.nmp_trans.unsigned_abs() as usize,
        0,
        true,
        true,
    );
    mvmc_core::slater_update::update_slater_elm_fsz(&mut data, &mut state);
    let replay = matches!(sampling, GeneralGcSampling::CReplay).then_some(&mut rng);
    let v = with_kernel_exec(backend, "general.gc.physcal", |exec| {
        plan.run(exec, &data, &state.slater_matrix.slater_elm, replay)
    })
    .map_err(|e| e.to_string())?;
    state.energy.wc = (data.modpara.nvmc_sample as f64).into();
    state.energy.etot = Complex64::new(v[0], v[1]);
    state.energy.etot2 = v[2].into();
    state.energy.sztot = v[3].into();
    state.energy.sztot2 = v[4].into();
    state.gc.number = [v[5], v[6]];
    state
        .gc
        .anomalous
        .resize(data.anomalous_g.len(), Complex64::ZERO);
    let mut phys =
        PhysicalQuantities::zeros(data.green_one_terms.len(), 0, data.green_two_terms.len());
    for (dst, &[re, im]) in phys
        .phys_cis_ajs
        .iter_mut()
        .chain(&mut phys.phys_cis_ajs_ckt_alt_dc)
        .chain(&mut state.gc.anomalous)
        .zip(v[7..].as_chunks::<2>().0)
    {
        *dst = Complex64::new(re, im);
    }
    state.phys_quantities = Some(phys);
    mvmc_core::io::output_phys_data(&data, &state, 0, Some(output), false)
        .map_err(|e| e.to_string())
}

#[test]
fn general_gc_physcal_rejects_unsupported_inputs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        root.join("namelist.def"),
        false,
    )
    .unwrap();
    Plan::new(&data, GeneralGcSampling::CReplay).unwrap();
    for walkers in [0, 3, 65] {
        assert!(Plan::new(&data, GeneralGcSampling::Xorwow { walkers }).is_err());
    }
    data.namelist.push(("CoulombInter".into(), "v.def".into()));
    assert!(Plan::new(&data, GeneralGcSampling::CReplay).is_err());
    data.namelist.pop();
    data.modpara.nmp_trans = 0;
    assert!(Plan::new(&data, GeneralGcSampling::CReplay).is_err());
    data.modpara.nmp_trans = -1;
    data.modpara.vmc_calc_mode = 0;
    assert!(Plan::new(&data, GeneralGcSampling::CReplay).is_err());
}
