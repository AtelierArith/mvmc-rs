//! Resident dense GC optimization. Keep the measured derivative rows in
//! tenferro tensors through both contractions and the direct SR solve.
mod split;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod split_tests;
use super::{
    invalid,
    physcal::{upload, Plan},
    GcOutput, GcSampling,
};
use crate::opt;
use mvmc_core::output_files::{create_sr_info, format_sr_info_row, SrInfoRow};
use mvmc_core::sr::tenferro::SrProduct;
use mvmc_core::state::VmcOptimizationState;
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;
use std::io::Write;
use std::path::Path;
use tenferro_ext::raw_exec::raw_exec_counters;
use tenferro_ext::raw_exec::{
    dot_general_f64_into, with_kernel_exec, with_raw_exec, Arg, DeviceBuffer, RawExec,
};
use tenferro_gpu::cuda::CudaEngine;
use tenferro_tensor::Result;

/// Pre-update energy, second moment, particle moments and the updated C-order parameters.
pub struct GcSrStep {
    pub energy: Complex64,
    pub energy_second_moment: f64,
    pub number: [f64; 2],
    pub parameters: Vec<Complex64>,
}

pub(super) struct Dense {
    samples: usize,
    dim: usize,
    index: DeviceBuffer,
    scale: DeviceBuffer,
    derivatives: DeviceBuffer,
    cofactors: Option<DeviceBuffer>,
    energy: DeviceBuffer,
    gram: DeviceBuffer,
    ho: DeviceBuffer,
    mean: DeviceBuffer,
    weights: Option<(DeviceBuffer, DeviceBuffer)>,
}

impl Dense {
    pub(super) fn dimension(data: &ExpertModeData) -> Result<usize> {
        let p = &data.modpara;
        let samples = p.nvmc_sample as usize;
        let dim = data
            .count_variational_parameters()
            .checked_mul(2)
            .filter(|&n| {
                n > 0
                    && n.checked_mul(n).is_some_and(|v| v <= i32::MAX as usize)
                    && samples <= i32::MAX as usize / (2 * n)
            })
            .ok_or_else(|| invalid("GC SR requires 0 < dim² and 2 × samples × dim <= i32::MAX"))?;
        let nproj = data.projection_layout().n_proj;
        if dim != 2 * (nproj + data.slater_params.len()) {
            return Err(invalid("expected projection and orbital GC parameters"));
        }
        Ok(dim)
    }

    // One complex square plus a vector for pivots and permutation per
    // walker. The validated GC width is at most 46340 spin orbitals.
    pub(super) fn cofactor_bytes(width: usize) -> usize {
        if width < 8 {
            return 0;
        }
        size_of::<Complex64>() * width * (width + 1)
    }

    fn new(exec: &RawExec<'_, '_>, data: &ExpertModeData, walkers: usize) -> Result<Self> {
        let dim = Self::dimension(data)?;
        let nproj = data.projection_layout().n_proj;
        let p = &data.modpara;
        let samples = p.nvmc_sample as usize;
        let ns = p.nsite as usize;
        let general = data.i_flg_orbital_general != 0;
        let gauss = p.nsp_gauss_leg as usize;
        let w = data
            .qp_weights
            .as_ref()
            .ok_or_else(|| invalid("missing GC quadrature weights"))?;
        let indices = data
            .orbital_idx_matrix
            .as_ref()
            .ok_or_else(|| invalid("missing GC orbital indices"))?;
        let signs = data
            .orbital_sgn_matrix
            .as_ref()
            .ok_or_else(|| invalid("missing GC orbital signs"))?;
        let mut index = Vec::new();
        let mut scale = Vec::new();
        // Contiguous [a, b, q] planes. The device still accumulates both
        // orientations of each occupied pair in C order.
        for q in 0..w.qp_full_weight.len() {
            let spin = q % gauss;
            let cs = w.spgl_cos_sin[spin].re;
            let alpha = [
                [-cs, w.spgl_cos_cos[spin].re],
                [-w.spgl_sin_sin[spin].re, cs],
            ];
            let map = |r: usize| {
                let (site, sign) = mvmc_core::qp::translated_site(data, r % ns, 0, q / gauss, true);
                (if general { site + r / ns * ns } else { site }, sign)
            };
            for b in 0..2 * ns {
                let (j, sj) = map(b);
                for a in 0..2 * ns {
                    let (i, si) = map(a);
                    let slot = indices[(i, j)] as usize;
                    if a == b {
                        index.push(0);
                        scale.push(0.);
                    } else if slot < data.slater_params.len() {
                        let rotation = if general { 1. } else { alpha[a / ns][b / ns] };
                        index.push((2 * (nproj + slot)) as i32);
                        scale.push(rotation * (si * sj * signs[(i, j)]) as f64);
                    } else {
                        return Err(invalid("invalid GC derivative index"));
                    }
                }
            }
        }
        let bytes = Self::cofactor_bytes(2 * ns)
            .checked_mul(walkers)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| invalid("GC cofactor scratch exceeds address capacity"))?;
        Ok(Self {
            cofactors: (bytes != 0).then(|| exec.alloc_bytes(bytes)).transpose()?,
            samples,
            dim,
            index: upload(exec, &index)?,
            scale: upload(exec, &scale)?,
            derivatives: exec.alloc_f64_tensor(&[dim, 2 * samples])?,
            energy: exec.alloc_f64_tensor(&[2 * samples, 1])?,
            gram: exec.alloc_f64_tensor(&[dim, dim])?,
            ho: exec.alloc_f64_tensor(&[dim, 1])?,
            mean: exec.alloc_f64(dim + 1)?,
            weights: if p.reweight == 1 {
                Some((exec.alloc_f64(samples)?, exec.alloc_f64(1)?))
            } else {
                None
            },
        })
    }

    pub(super) fn args(&self, exec: &RawExec<'_, '_>, first: usize) -> Result<[Arg; 8]> {
        let p = |x| exec.ptr(x).map(Arg::P);
        Ok([
            p(&self.index)?,
            p(&self.scale)?,
            p(&self.derivatives)?,
            p(&self.energy)?,
            Arg::I(self.dim as i32),
            Arg::I(self.samples as i32),
            Arg::I(first as i32),
            self.cofactors
                .as_ref()
                .map(p)
                .transpose()?
                .unwrap_or(Arg::P(0)),
        ])
    }

    pub(super) fn weight_args(&self, exec: &RawExec<'_, '_>) -> Result<[Arg; 2]> {
        match &self.weights {
            Some((w, wc)) => Ok([Arg::P(exec.ptr(w)?), Arg::P(exec.ptr(wc)?)]),
            None => Ok([Arg::P(0); 2]),
        }
    }

    pub(super) fn means(&self, exec: &RawExec<'_, '_>, error: &DeviceBuffer) -> Result<()> {
        let module = crate::load_module(exec, opt::SOURCE, opt::KERNELS)?;
        let p = |x| exec.ptr(x).map(Arg::P);
        let [weights, total] = self.weight_args(exec)?;
        let np = Arg::I(self.dim as i32);
        let count = Arg::I(self.samples as i32);
        // SAFETY: the first block of each stack contains its real part.
        // Weight both blocks after taking means on the unscaled observations.
        unsafe {
            exec.launch(
                module.function("opt_means")?,
                ((self.dim + 1) as u32, 1, 1),
                256,
                0,
                &[
                    p(&self.mean)?,
                    p(&self.derivatives)?,
                    p(&self.energy)?,
                    np,
                    count,
                    weights,
                    total,
                ],
            )?;
            if self.weights.is_some() {
                exec.launch(
                    module.function("opt_scale_sr_samples")?,
                    ((2 * self.samples) as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&self.derivatives)?,
                        p(&self.energy)?,
                        weights,
                        np,
                        count,
                        p(error)?,
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn products(&mut self, backend: &mut CudaEngine) -> Result<()> {
        let gram = SrProduct::gram(self.dim, 2 * self.samples);
        let ho = SrProduct::energy(self.dim, 2 * self.samples);
        let d = &self.derivatives;
        let result = dot_general_f64_into(backend, d, d, &gram.dot, &mut self.gram)
            .and_then(|_| dot_general_f64_into(backend, d, &self.energy, &ho.dot, &mut self.ho));
        match result {
            Err(e) if opt::tensor_product_unavailable(&e) => {
                with_raw_exec(backend, "gc.sr.products", |exec| {
                    opt::sr_product(exec, gram, d, d, &self.gram)?;
                    opt::sr_product(exec, ho, d, &self.energy, &self.ho)
                })
            }
            other => other,
        }
    }

    fn solve(
        &self,
        exec: &RawExec<'_, '_>,
        data: &ExpertModeData,
        report: bool,
    ) -> Result<(Vec<Complex64>, Option<SrInfoRow>)> {
        let n = self.dim;
        let mp = &data.modpara;
        let module = crate::load_module(exec, opt::SOURCE, opt::KERNELS)?;
        let p = |x| exec.ptr(x).map(Arg::P);
        let np = Arg::I(n as i32);
        let count = Arg::I(self.samples as i32);
        let flags = upload(
            exec,
            &(0..n)
                .map(|i| i32::from(mvmc_core::sr::component_is_optimized(data, i)))
                .collect::<Vec<_>>(),
        )?;
        let mut values = mvmc_core::pack_parameters(data).map_err(|e| invalid(&e.to_string()))?;
        if values.len() * 2 != n {
            return Err(invalid("GC parameter dimension mismatch"));
        }
        let params = upload(exec, &values)?;
        let [_, total] = self.weight_args(exec)?;
        let variance = exec.alloc_f64(n)?;
        let cutoff = exec.alloc_f64(1)?;
        // Reuse the cutoff kernel's unused energy slot after the solve.
        let history = exec.alloc_f64(if report { 6 } else { 1 })?;
        let mut stats = [0.0f64; 6];
        let rhs = exec.alloc_f64(n)?;
        let info = exec.alloc_bytes(8)?;
        let error = exec.alloc_bytes(4)?;
        let mut status = [0i32];
        // SAFETY: checked n² and 2*samples*n FP64 spans. The same Opt
        // kernels use stacked complex rows, one history slot and an optional total weight.
        // The solve writes both status words before opt_update checks them.
        unsafe {
            let len = exec.dpotrf_workspace(exec.ptr(&self.gram)?, n)?;
            let scratch = exec.alloc_f64(len)?;
            exec.launch(
                module.function("opt_variance")?,
                (n.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &[
                    p(&variance)?,
                    p(&self.gram)?,
                    p(&self.mean)?,
                    np,
                    count,
                    total,
                ],
            )?;
            exec.launch(
                module.function("opt_cutoff")?,
                (1, 1, 1),
                1,
                0,
                &[
                    p(&cutoff)?,
                    p(&variance)?,
                    p(&self.mean)?,
                    p(&history)?,
                    Arg::I(0),
                    np,
                    Arg::D(mp.dsr_opt_red_cut),
                    Arg::I(1),
                ],
            )?;
            let blocks = (n.div_ceil(128) as u32, 1, 1);
            exec.launch(
                module.function("opt_system")?,
                blocks,
                128,
                0,
                &[
                    p(&self.gram)?,
                    p(&rhs)?,
                    p(&self.ho)?,
                    p(&self.mean)?,
                    p(&variance)?,
                    p(&cutoff)?,
                    p(&flags)?,
                    np,
                    count,
                    Arg::D(mp.dsr_opt_sta_del),
                    Arg::D(mp.dsr_opt_step_dt),
                    total,
                    Arg::I(1),
                ],
            )?;
            exec.dpotrf_solve(
                exec.ptr(&self.gram)?,
                exec.ptr(&rhs)?,
                n,
                exec.ptr(&scratch)?,
                len,
                exec.ptr(&info)?,
            )?;
            // A common Slater rescaling would change relative particle-sector weights.
            exec.launch(
                module.function("opt_update")?,
                blocks,
                128,
                0,
                &[p(&params)?, p(&rhs)?, p(&info)?, p(&error)?, np],
            )?;
            exec.download(&mut status, exec.ptr(&error)?)?;
            if status[0] != 0 {
                return Err(invalid(&format!(
                    "GC dense SR failed with device status {}",
                    status[0]
                )));
            }
            if report {
                exec.launch(
                    module.function("gc_sr_info")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[
                        p(&history)?,
                        p(&variance)?,
                        p(&cutoff)?,
                        p(&flags)?,
                        p(&rhs)?,
                        np,
                    ],
                )?;
                exec.download(&mut stats, exec.ptr(&history)?)?;
            }
            exec.download(&mut values, exec.ptr(&params)?)?;
        }
        let [fixed, cut, s_diag_max, s_diag_min, r_max, i_max] = stats;
        // CPU direct SR produces only the header when no component is active.
        let row = (report && i_max >= 0.).then_some(SrInfoRow {
            n_para: values.len() as i64,
            n_smat: n as i64 - fixed as i64 - cut as i64,
            opt_num: fixed as i64,
            cut_num: cut as i64,
            s_diag_max,
            s_diag_min,
            r_max,
            i_max: i_max as i64,
            cg_info: None,
        });
        Ok((values, row))
    }
}

fn sr_plan(data: &ExpertModeData, sampling: GcSampling) -> std::result::Result<Plan, String> {
    mvmc_core::validation::validate_para_opt(data)?;
    let mp = &data.modpara;
    if mp.nsrcg != 0
        || mp.nsr_opt_itr_step <= 0
        || !(1..=mp.nsr_opt_itr_step).contains(&mp.nsr_opt_itr_smp)
    {
        return Err("GC SR requires dense steps and a valid NSROptItrSmp window".into());
    }
    Plan::sampling(data, sampling)
}

/// Run a single direct SR update from a GC Opt namelist and initial.def.
/// Both execution modes use resident CUDA sampling and the same tensor contractions.
pub fn run_gc_sr_step(
    backend: &mut CudaEngine,
    namelist: &Path,
    initial: &Path,
    sampling: GcSampling,
) -> std::result::Result<GcSrStep, String> {
    let data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(namelist, false)
        .map_err(|e| e.to_string())?;
    if data.modpara.nsr_opt_itr_step != 1 {
        return Err("run_gc_sr_step requires NSROptItrStep=1".into());
    }
    optimize(
        backend,
        data,
        namelist,
        mvmc_core::InitialDef::Path(initial.to_owned()),
        sampling,
        None,
    )
}

/// Run direct SR on resident GC chains, writing C-format history and the
/// NSROptItrSmp restart window. Returns the last step before window averaging.
pub fn run_gc_opt(
    device: usize,
    data: ExpertModeData,
    namelist: &Path,
    initial: mvmc_core::InitialDef,
    sampling: GcSampling,
    output: GcOutput<'_>,
) -> std::result::Result<GcSrStep, String> {
    opt::with_runtime(device, |backend| {
        optimize(backend, data, namelist, initial, sampling, Some(output))
    })
}

fn optimize(
    backend: &mut CudaEngine,
    mut data: ExpertModeData,
    namelist: &Path,
    initial: mvmc_core::InitialDef,
    sampling: GcSampling,
    output: Option<GcOutput<'_>>,
) -> std::result::Result<GcSrStep, String> {
    let plan = sr_plan(&data, sampling)?;
    let (mut state, rng) = plan.initialize(&mut data, namelist, initial)?;
    let replay = matches!(sampling, GcSampling::CReplay).then_some(rng);
    let mut worker = split::Worker::new(backend, &plan, &data, replay.clone())?;
    if data.modpara.nsplit_size == 2 {
        let [_, peer] = opt::matching_devices(backend.runtime().device_ordinal())?;
        return split::with_peer(peer, &plan, data.clone(), replay, |p| {
            series(
                backend,
                &plan,
                &mut worker,
                data,
                &mut state,
                output,
                Some(p),
            )
        });
    }
    series(backend, &plan, &mut worker, data, &mut state, output, None)
}

fn series(
    backend: &mut CudaEngine,
    plan: &Plan,
    worker: &mut split::Worker,
    mut data: ExpertModeData,
    state: &mut VmcOptimizationState,
    output: Option<GcOutput<'_>>,
    mut peer: Option<split::Peer>,
) -> std::result::Result<GcSrStep, String> {
    let steps = data.modpara.nsr_opt_itr_step as usize;
    let window = steps - data.modpara.nsr_opt_itr_smp as usize;
    let mut diagnostics = if let Some(path) = output {
        std::fs::create_dir(path.directory).map_err(|e| e.to_string())?;
        Some(create_sr_info(path.directory, &data).map_err(|e| e.to_string())?)
    } else {
        None
    };
    for step in 0..steps {
        let before = raw_exec_counters();
        let group = peer
            .as_mut()
            .map(|p| p.start().map(|links| (0, links)))
            .transpose()?;
        let local = worker.sample(backend, plan, &data, state, step, group)?;
        let sr = &mut worker.sr;
        let (v, wc) = if let Some(p) = &peer {
            p.finish(backend, sr, local)?
        } else {
            local
        };
        sr.products(backend).map_err(|e| e.to_string())?;
        let (parameters, row) = with_raw_exec(backend, "gc.sr.solve", |exec| {
            sr.solve(exec, &data, diagnostics.is_some())
        })
        .map_err(|e| format!("GC SR step {step}: {e}"))?;
        if peer.is_some() && std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
            eprintln!(
                "GC SR step={step} rank=0 total={:?}",
                raw_exec_counters() - before
            );
        }
        state.energy.wc = wc.into();
        state.energy.etot = Complex64::new(v[0], v[1]);
        state.energy.etot2 = v[2].into();
        state.energy.sztot = v[3].into();
        state.energy.sztot2 = v[4].into();
        state.gc.number = [v[5], v[6]];
        // C writes history with pre-update parameters, and stores the
        // post-update parameters with the same energy in the final window.
        if let Some(files) = output {
            mvmc_core::io::output_data(&data, state, step, Some(files.directory), files.binary)
                .map_err(|e| e.to_string())?;
        }
        if let (Some(writer), Some(row)) = (&mut diagnostics, row) {
            writer
                .write_all(format_sr_info_row(&row).as_bytes())
                .map_err(|e| e.to_string())?;
        }
        mvmc_core::unpack_parameters(&mut data, &parameters).map_err(|e| e.to_string())?;
        if output.is_some() && step >= window {
            mvmc_core::io::store_opt_data(&data, state, step - window);
        }
        if step + 1 == steps {
            if let Some(writer) = &mut diagnostics {
                writer.flush().map_err(|e| e.to_string())?;
            }
            if let Some(files) = output {
                mvmc_core::io::output_opt_data(&data, state, Some(files.directory))
                    .map_err(|e| e.to_string())?;
            }
            return Ok(GcSrStep {
                energy: state.energy.etot,
                energy_second_moment: v[2],
                number: state.gc.number,
                parameters,
            });
        }
        if let Some(p) = &mut peer {
            p.parameters = Some(parameters);
        }
        refresh(&mut data, state);
    }
    unreachable!("validated positive NSROptItrStep")
}

fn refresh(data: &mut ExpertModeData, state: &mut VmcOptimizationState) {
    if data.i_flg_orbital_general == 0 {
        mvmc_core::slater_update::update_slater_elm(data, state);
    } else {
        mvmc_core::slater_update::update_slater_elm_fsz(data, state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_ext::raw_exec::raw_exec_counters;
    use tenferro_gpu::cuda::cuda_devices;
    #[test]
    fn gc_dense_sr_rejects_unsupported_requests() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/gc_811/general/namelist_opt.def");
        let mut data =
            mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&file, false).unwrap();
        for count in [-1, 0, 1, 7] {
            data.modpara.n_data_qty_smp = count;
            sr_plan(&data, GcSampling::CReplay).unwrap();
            sr_plan(&data, GcSampling::Xorwow { walkers: 8 }).unwrap();
        }
        assert!(sr_plan(&data, GcSampling::Xorwow { walkers: 3 }).is_err());
        data.modpara.nsr_opt_itr_step = 0;
        assert!(sr_plan(&data, GcSampling::CReplay).is_err());
        data.modpara.nsr_opt_itr_step = 1;
        data.modpara.nsrcg = 1;
        assert!(sr_plan(&data, GcSampling::CReplay).is_err());
    }

    #[test]
    #[ignore = "requires CUDA for the uploaded GC derivative maps"]
    fn gc_dense_sr_maps_use_column_major_orbital_planes() {
        use super::super::tests::download;
        use crate::numerical_comparison::assert_close;
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/gc_811/s1/namelist_opt.def");
        let mut data =
            mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&file, false).unwrap();
        let plan = sr_plan(&data, GcSampling::CReplay).unwrap();
        plan.initialize(&mut data, &file, mvmc_core::InitialDef::Auto)
            .unwrap();
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let (index, scale) = with_kernel_exec(&mut backend, "gc.sr.maps", |exec| {
            let sr = Dense::new(exec, &data, 1)?;
            Ok((
                download::<i32>(exec, &sr.index)?,
                download::<f64>(exec, &sr.scale)?,
            ))
        })
        .unwrap();
        // s1 uses the identity translation and orbital slot 4*i+j. The
        // opposite spin blocks have distinct slots and rotation factors.
        let first = data.projection_layout().n_proj;
        let w = data.qp_weights.as_ref().unwrap();
        assert_eq!(index.len(), 8 * 8 * 16);
        assert_eq!(scale.len(), index.len());
        for q in 0..16 {
            let up_down = 1 + 8 * (6 + 8 * q);
            let down_up = 6 + 8 * (1 + 8 * q);
            assert_eq!(index[up_down] as usize, 2 * (first + 6));
            assert_eq!(index[down_up] as usize, 2 * (first + 9));
            // Only multiplication by unit signs separates these weights.
            assert_close(
                scale[up_down],
                w.spgl_cos_cos[q].re,
                0.,
                f64::EPSILON,
                "up-down",
            );
            assert_close(
                scale[down_up],
                -w.spgl_sin_sin[q].re,
                0.,
                f64::EPSILON,
                "down-up",
            );
        }
    }

    #[test]
    #[ignore = "CUDA, one dense GC SR step vs mVMC 1.5.0"]
    fn gc_dense_sr_matches_c() {
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        for (kind, list, record) in [
            ("gc_811/general", "namelist_opt.def", "zqp_opt.dat"),
            ("gc_811/general", "namelist_split_opt.def", "zqp_split.dat"),
            ("gc_811/ap", "namelist_opt.def", "zqp_opt.dat"),
            ("gc_811/s1", "namelist_opt.def", "zqp_opt.dat"),
            ("gc_952", "namelist_opt.def", "zqp_opt.dat"),
            ("gc_824/general16", "namelist_opt.def", "zqp_opt.dat"),
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures")
                .join(kind);
            let run = |backend: &mut CudaEngine, sampling| {
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                let result = run_gc_sr_step(
                    backend,
                    &path.join(list),
                    &path.join("initial.def"),
                    sampling,
                )
                .unwrap();
                eprintln!(
                    "{kind}/{list} {sampling:?} {:?} {:?}",
                    start.elapsed(),
                    raw_exec_counters() - before
                );
                result
            };
            let result = run(&mut backend, GcSampling::CReplay);
            let read = |file: &str| {
                std::fs::read_to_string(path.join("expected_opt").join(file))
                    .unwrap()
                    .split_whitespace()
                    .map(|x| x.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            };
            let c = read(record);
            let number = read("zvo_gc.dat");
            assert_eq!(c.len(), 6 + 3 * result.parameters.len());
            let close = |x: f64, y: f64, eps: f64| {
                assert!(
                    (x - y).abs() <= eps * (1. + 10. * y.abs()),
                    "{kind}: {x} vs {y}"
                )
            };
            // Match the CPU CLI tolerances for the 64-sample GC C fixtures:
            // integer counts, Pfaffian ratios and one regularized update.
            close(result.number[0], number[0], 1e-14);
            close(result.number[1], number[1], 1e-14);
            close(result.energy.re, c[0], 1e-13);
            close(result.energy.im, c[1], 1e-13);
            close(result.energy_second_moment, c[3], 1e-13);
            let mut worst = 0.0_f64;
            for (z, row) in result.parameters.iter().zip(c[6..].as_chunks::<3>().0) {
                close(z.re, row[0], 1e-12);
                close(z.im, row[1], 1e-12);
                worst = worst.max((z.re - row[0]).abs()).max((z.im - row[1]).abs());
            }
            eprintln!("{kind}/{list} max component error {worst:e}");
            let sampling = GcSampling::Xorwow { walkers: 8 };
            let a = run(&mut backend, sampling);
            let b = run(&mut backend, sampling);
            close(a.energy.re, b.energy.re, 1e-13);
            close(a.energy.im, b.energy.im, 1e-13);
            close(a.energy_second_moment, b.energy_second_moment, 1e-13);
            close(a.number[0], b.number[0], 1e-14);
            close(a.number[1], b.number[1], 1e-14);
            for (x, y) in a.parameters.iter().zip(&b.parameters) {
                close(x.re, y.re, 1e-12);
                close(x.im, y.im, 1e-12);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA, weighted GC dense SR on a fixed C replay tape"]
    fn gc_reweight_dense_sr_matches_c_for_uniform_rescaling() {
        use super::super::tests::download;
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
        let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            root.join("namelist_opt.def"),
            false,
        )
        .unwrap();
        data.modpara.reweight = 1;
        let plan = sr_plan(&data, GcSampling::CReplay).unwrap();
        let (state, mut rng) = plan
            .initialize(
                &mut data,
                &root.join("namelist_opt.def"),
                mvmc_core::InitialDef::Auto,
            )
            .unwrap();
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let mut sr = with_kernel_exec(&mut backend, "gc.reweight.sr", |exec| {
            let sr = Dense::new(exec, &data, plan.walkers)?;
            let mut chain = plan.chain(exec, &data, Some(&mut rng))?;
            let (_, wc) = plan.run_inner(
                exec,
                &data,
                &state.slater_matrix.slater_elm,
                &mut chain,
                false,
                Some(&sr),
                |exec, _, _, m| {
                    let mut logs = download::<f64>(exec, m.values())?;
                    // Multiply all weights by four. Normalized SR must give the
                    // original C update, including the diagonal variance cutoff.
                    logs[0] -= std::f64::consts::LN_2;
                    logs[2] -= std::f64::consts::LN_2;
                    // SAFETY: restore the endpoint buffer at its original length.
                    unsafe { exec.upload(exec.ptr(m.values())?, &logs)? };
                    Ok(())
                },
            )?;
            assert!((wc - 4. * sr.samples as f64).abs() < 2e-11);
            Ok(sr)
        })
        .unwrap();
        sr.products(&mut backend).unwrap();
        let values = with_raw_exec(&mut backend, "gc.reweight.solve", |exec| {
            sr.solve(exec, &data, false).map(|(v, _)| v)
        })
        .unwrap();
        let expected: Vec<f64> = std::fs::read_to_string(root.join("expected_opt/zqp_opt.dat"))
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(expected.len(), 6 + 3 * values.len());
        // Same component bounds as gc_dense_sr_matches_c.
        for (z, row) in values.iter().zip(expected[6..].as_chunks::<3>().0) {
            assert!((z.re - row[0]).abs() <= 1e-12 * (1. + 10. * row[0].abs()));
            assert!((z.im - row[1]).abs() <= 1e-12 * (1. + 10. * row[1].abs()));
        }
    }
}
