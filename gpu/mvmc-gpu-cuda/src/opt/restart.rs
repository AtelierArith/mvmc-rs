//! Optional resident C 1.5.0 StoreOptData / CalcAveVar output.
use super::{
    i, run_model, Arg, DeviceBuffer, Model, OptConfig, OptResult, RawExec, RawModule, State,
};
use num_complex::Complex64;
use tenferro_ext::raw_exec::at8;
use tenferro_tensor::{Result as TensorResult, TypedTensorViewMut};

/// The C restart record and the two extra diagnostics for the final snapshot.
#[derive(Debug)]
pub struct OptRestart {
    pub steps: usize,
    /// Optional step-major parameters used to sample each step, before SR.
    pub parameter_history: Option<Vec<Complex64>>,
    /// (real mean, imaginary mean, sample deviation) for E, |E|², then each parameter.
    pub triples: Vec<[f64; 3]>,
    pub final_energy_imag: f64,
    pub final_energy_squared: f64,
}

/// Collect C restart diagnostics alongside the explicit final-step result.
/// A shortened run averages only the available steps.
pub fn run_gpu_para_opt_with_restart(
    input: mvmc_core::ExpertInput,
    config: OptConfig,
) -> Result<OptResult, String> {
    collect(input, config, false)
}

/// Collect pre-update C parameter records as well as the post-update restart.
pub fn run_gpu_para_opt_with_history(
    input: mvmc_core::ExpertInput,
    config: OptConfig,
) -> Result<OptResult, String> {
    collect(input, config, true)
}

fn collect(
    input: mvmc_core::ExpertInput,
    config: OptConfig,
    history: bool,
) -> Result<OptResult, String> {
    let mut model = Model::prepare_for_execution(input, &config, false, None, true)?;
    let p = &model.data.modpara;
    if !(1..=p.nsr_opt_itr_step).contains(&p.nsr_opt_itr_smp) {
        return Err("expected 1 <= NSROptItrSmp <= NSROptItrStep".into());
    }
    model.restart_steps = config.nsteps.min(p.nsr_opt_itr_smp as usize);
    if history {
        let steps = i32::try_from(config.nsteps).map_err(|_| "step count exceeds C int")?;
        i32::try_from(model.np).map_err(|_| "NPara exceeds C int")?;
        if 16 * model.np as u128 * steps as u128 > isize::MAX as u128 {
            return Err("parameter history exceeds host address range".into());
        }
        model.history_steps = config.nsteps;
    }
    run_model(model, config)
}

pub(super) fn bytes(np: usize, count: usize) -> Result<u128, String> {
    let bytes = 8 * ((np as u128 + 2) * (2 * count as u128 + 3) + 2);
    if bytes > isize::MAX as u128 {
        return Err("NSROptItrSmp restart tensor exceeds host address range".into());
    }
    Ok(bytes)
}

pub(super) struct Window {
    rows: DeviceBuffer,
    summary: DeviceBuffer,
    history: Option<DeviceBuffer>,
}

fn real_history(values: Vec<f64>) -> Vec<Complex64> {
    values.into_iter().map(Complex64::from).collect()
}

/// Fill the final [parameter, step] buffer through its [2, parameter, step] view.
fn download_complex_history(
    np: usize,
    steps: usize,
    download: impl FnOnce(&mut [f64]) -> TensorResult<()>,
) -> TensorResult<Vec<Complex64>> {
    let mut values = vec![Complex64::ZERO; np * steps];
    let mut view = TypedTensorViewMut::from_col_major(&[np, steps], &mut values)?;
    download(view.as_real_view_mut()?.host_storage_mut()?)?;
    Ok(values)
}

fn download_history(
    exec: &RawExec<'_, '_>,
    history: &DeviceBuffer,
    np: usize,
    steps: usize,
    complex: bool,
) -> TensorResult<Vec<Complex64>> {
    if complex {
        download_complex_history(np, steps, |lanes| {
            if history.byte_len() != std::mem::size_of_val(lanes) {
                return Err(super::gpu_error("invalid complex parameter history length"));
            }
            // SAFETY: the initialized pre-update columns span exactly this view.
            unsafe { exec.download(lanes, exec.ptr(history)?) }
        })
    } else {
        // The whole [np, steps] tensor is in step-major order on the host.
        exec.download_f64(history, np * steps).map(real_history)
    }
}

impl Window {
    pub(super) fn allocate(exec: &RawExec<'_, '_>, model: &Model) -> TensorResult<Option<Self>> {
        if model.restart_steps == 0 {
            return Ok(None);
        }
        let width = model.np + 2;
        Ok(Some(Self {
            history: (model.history_steps > 0)
                .then(|| exec.alloc_f64_tensor(&[model.sr_dimension(), model.history_steps]))
                .transpose()?,
            rows: exec.alloc_f64_tensor(&[2, width, model.restart_steps])?,
            summary: exec.alloc_f64(3 * width + 2)?,
        }))
    }

    pub(super) fn download(
        &self,
        exec: &RawExec<'_, '_>,
        model: &Model,
    ) -> TensorResult<OptRestart> {
        let len = 3 * (model.np + 2);
        // The final record kernel fills all triples and both diagnostics.
        let fields = exec.download_f64(&self.summary, len + 2)?;
        let parameter_history = if let Some(history) = &self.history {
            Some(download_history(
                exec,
                history,
                model.np,
                model.history_steps,
                model.complex,
            )?)
        } else {
            None
        };
        Ok(OptRestart {
            parameter_history,
            steps: model.restart_steps,
            triples: fields[..len].as_chunks::<3>().0.to_vec(),
            final_energy_imag: fields[len],
            final_energy_squared: fields[len + 1],
        })
    }
}

impl State {
    fn window(&self, step: usize) -> Option<(&Window, usize)> {
        let slot = step.checked_sub(self.steps - self.model.restart_steps)?;
        Some((self.buffers.restart.as_ref()?, slot))
    }

    pub(super) fn capture_energy(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        step: usize,
    ) -> TensorResult<()> {
        // C vmcmain.c:1409 emits outputData before the SR solve at 1456.
        // Keep the entire series on device, independently of the restart tail.
        if let Some(history) = self
            .buffers
            .restart
            .as_ref()
            .and_then(|w| w.history.as_ref())
        {
            let width = self.model.sr_dimension();
            // SAFETY: the root owns one column per step and a separate live
            // vector of the same width. Both stay alive through the run.
            unsafe {
                exec.copy_device(
                    at8(exec.ptr(history)?, step * width),
                    exec.ptr(&self.buffers.parameters)?,
                    width * 8,
                )?;
            }
        }
        let Some((window, slot)) = self.window(step) else {
            return Ok(());
        };
        let [weights, total] = self.sample_weight_args(exec)?;
        let offset = 2 * (self.model.np + 2) * slot;
        // SAFETY: two 256-thread reductions write fields 1 and 2 of this slot.
        unsafe {
            exec.launch(
                module.function("opt_window_energy")?,
                (2, 1, 1),
                256,
                0,
                &[
                    Arg::P(tenferro_ext::raw_exec::at8(exec.ptr(&window.rows)?, offset)),
                    Arg::P(exec.ptr(&self.buffers.local_energy)?),
                    weights,
                    total,
                    i(self.samples),
                    i(self.model.lanes()),
                ],
            )
        }
    }

    pub(super) fn record_restart(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        step: usize,
    ) -> TensorResult<()> {
        let Some((window, slot)) = self.window(step) else {
            return Ok(());
        };
        let model = &self.model;
        // SAFETY: each thread owns a distinct quantity, including its full
        // history. Ordered launches on one stream serialize the step writes.
        unsafe {
            exec.launch(
                module.function("opt_window_record")?,
                ((model.np + 2).div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(exec.ptr(&window.rows)?),
                    Arg::P(exec.ptr(&window.summary)?),
                    Arg::P(exec.ptr(&self.buffers.parameters)?),
                    Arg::P(exec.ptr(&self.buffers.history)?),
                    i(model.np),
                    i(model.lanes()),
                    i(step),
                    i(slot),
                    i(model.restart_steps),
                ],
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::{
        complex_tests, cuda_devices, scope_tests, tests::close, with_raw_exec, CudaEngine, KERNELS,
    };
    use mvmc_core::ExpertInput;
    use std::path::Path;

    #[test]
    fn restart_history_download_preserves_step_order_and_complex_storage() {
        let mut destination = std::ptr::null();
        let history = download_complex_history(2, 2, |lanes| {
            destination = lanes.as_ptr();
            lanes.copy_from_slice(&[1., -1., 2., -2., 3., -3., 4., -4.]);
            Ok(())
        })
        .unwrap();
        assert_eq!(destination, history.as_ptr().cast::<f64>());
        let real = real_history(vec![1., 2., 3., 4.]);
        for (i, value) in [1., 2., 3., 4.].into_iter().enumerate() {
            assert_eq!(history[i], Complex64::new(value, -value));
            assert_eq!(real[i], Complex64::new(value, 0.));
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn resident_opt_restart_history_downloads_one_complete_tensor() {
        use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

        let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        with_raw_exec(&mut engine, "test.restart.history", |exec| {
            for complex in [false, true] {
                let values = if complex {
                    &[1., -1., 2., -2., 3., -3., 4., -4., 5., -5., 6., -6.][..]
                } else {
                    &[1., 2., 3., 4., 5., 6.][..]
                };
                let bytes = std::mem::size_of_val(values);
                let source = exec.upload_f64(values)?;
                let history = exec.alloc_f64_tensor(&[values.len() / 3, 3])?;
                // SAFETY: both buffers span the same six real or complex values.
                unsafe { exec.copy_device(exec.ptr(&history)?, exec.ptr(&source)?, bytes)? };
                let before = raw_exec_counters();
                assert!(download_history(exec, &history, 2, 2, complex).is_err());
                assert_eq!(before, raw_exec_counters());
                let actual = download_history(exec, &history, 2, 3, complex)?;
                assert_eq!(
                    raw_exec_counters() - before,
                    RawExecCounters {
                        download_calls: 1,
                        download_bytes: bytes as u64,
                        synchronizations: 1,
                        ..Default::default()
                    }
                );
                assert_eq!(actual.len(), 6);
                for (index, value) in actual.into_iter().enumerate() {
                    let re = (index + 1) as f64;
                    assert_eq!(value, Complex64::new(re, if complex { -re } else { 0. }));
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn restart_budget_and_invalid_window_before_cuda() {
        assert_eq!(bytes(8, 10).unwrap(), 8 * (10 * 23 + 2));
        assert!(bytes(i32::MAX as usize, i32::MAX as usize).is_err());
        let path = scope_tests::edited_from(
            &complex_tests::input("hubbard_complex_L16"),
            "restart-invalid",
            &[("modpara.def", "NSROptItrSmp   20", "NSROptItrSmp   21")],
        );
        let input = ExpertInput::parse_namelist(&path).unwrap();
        let err = run_gpu_para_opt_with_restart(input, OptConfig::default()).unwrap_err();
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert!(err.contains("NSROptItrSmp"), "{err}");
    }

    #[test]
    #[ignore = "requires CUDA; weighted complex local energies"]
    fn resident_opt_restart_weighted_moments() {
        let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let mut row = [0.; 4];
        with_raw_exec(&mut engine, "test.restart.energy", |exec| {
            let module = crate::load_module(exec, KERNELS)?;
            let output = exec.upload_f64(&row)?;
            // Energies 1+2i and 3-4i, with one rejected sample.
            let energy = exec.upload_f64(&[1., 3., f64::NAN, -2., 4., f64::NAN])?;
            let weights = exec.upload_f64(&[1., 3., 0.])?;
            let total = exec.upload_f64(&[4.])?;
            // SAFETY: three complex samples in two contiguous lanes, one row.
            unsafe {
                exec.launch(
                    module.function("opt_window_energy")?,
                    (2, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(exec.ptr(&output)?),
                        Arg::P(exec.ptr(&energy)?),
                        Arg::P(exec.ptr(&weights)?),
                        Arg::P(exec.ptr(&total)?),
                        i(3),
                        i(2),
                    ],
                )?;
                exec.download(&mut row, exec.ptr(&output)?)?;
            }
            Ok(())
        })
        .unwrap();
        close(
            "Im E and second moment",
            &row[1..3],
            &[-2.5, 20.],
            0.,
            f64::EPSILON,
        );
    }

    #[test]
    #[ignore = "requires CUDA; compare final two steps to independent seeded prefixes"]
    fn resident_opt_restart_window_matches_prefixes() {
        let real = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def");
        for (path, tag, smp) in [
            (real, "real", "NSROptItrSmp   30"),
            (
                complex_tests::input("hubbard_complex_L16"),
                "complex",
                "NSROptItrSmp   20",
            ),
        ] {
            let mut edits = vec![("modpara.def", smp, "NSROptItrSmp   2")];
            if tag == "real" {
                // The real fixture needs 149–173 iterations on RTX 3060,
                // above the default cap of at most 100 active parameters.
                // Keep C's residual tolerance and abort-on-failure policy.
                edits.push((
                    "modpara.def",
                    "NSRCG          0",
                    "NSRCG          1\nNSROptCGMaxIter 500",
                ));
            }
            let path = scope_tests::edited_from(&path, &format!("restart-{tag}"), &edits);
            let mut previous: Option<Vec<[f64; 2]>> = None;
            for nsteps in 1..=3 {
                let config = OptConfig {
                    nsteps,
                    walkers: Some(8),
                    samples_per_walker: 2,
                    warmup: Some(0),
                    interval: Some(4),
                    seed: Some(79),
                    ..Default::default()
                };
                let result = run_gpu_para_opt_with_restart(
                    ExpertInput::parse_namelist(&path).unwrap(),
                    config,
                )
                .unwrap();
                let restart = result.restart.unwrap();
                assert!(restart.parameter_history.is_none());
                assert_eq!(restart.steps, nsteps.min(2));
                let e = result.energies[nsteps - 1];
                let im = restart.final_energy_imag;
                assert!(restart.final_energy_squared + 1e-12 >= e * e + im * im);
                let mut current = vec![[e, im], [restart.final_energy_squared, 0.]];
                current.extend(
                    result
                        .parameters
                        .into_iter()
                        .zip(result.parameters_imag)
                        .map(|(re, im)| [re, im]),
                );
                assert_eq!(restart.triples.len(), current.len());
                for ((&[x, y], &[a, b]), actual) in current
                    .iter()
                    .zip(previous.as_ref().unwrap_or(&current))
                    .zip(&restart.triples)
                {
                    let expected = [
                        (x + a) / 2.,
                        (y + b) / 2.,
                        (x - a).hypot(y - b) / std::f64::consts::SQRT_2,
                    ];
                    // Two-term centered sum versus hypot of the difference.
                    close(tag, actual, &expected, 1e-12, 1e-12);
                }
                previous = Some(current);
            }
            std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
