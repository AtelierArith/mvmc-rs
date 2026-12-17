//! C-compatible output bins on a continuous resident XORWOW ensemble.
use super::*;
use mvmc_core::state::{PhysicalQuantities, VmcOptimizationState};

/// Write canonical PhysCal reports using the C index range and sample count.
/// A bin contains NVMCSample / walkers windows. Keep the chain across bins and
/// warm it once, as in the resident window interface. Return the bins written.
pub fn run_gpu_phys_cal_bins(
    input: mvmc_core::ExpertInput,
    config: PhysCalConfig,
    output: &Path,
) -> Result<usize, String> {
    let p = &input.data().modpara;
    if p.grand_canonical
        || (p.lanczos_mode != 0 && p.lanczos_estimator_mode != 0)
        || p.vmc_calc_mode != 1
    {
        return Err(
            "--c-bins requires ordinary or classical Lanczos fixed-particle PhysCal".into(),
        );
    }
    if config.nsamples.is_some() || config.window_greens {
        return Err("--c-bins excludes window overrides and --green-windows".into());
    }
    let head = &p.c_data_file_head;
    if !head.is_empty() && Path::new(head).file_name() != Some(head.as_ref()) {
        return Err("CDataFileHead must be a file prefix within the output directory".into());
    }
    let bins = p.n_data_qty_smp.max(0);
    if bins > 0 && p.n_data_idx_start.checked_add(bins - 1).is_none() {
        return Err("invalid PhysCal output index range".into());
    }
    let samples = usize::try_from(p.nvmc_sample)
        .ok()
        .filter(|&n| n > 0)
        .ok_or("NVMCSample must be positive")?;
    let walkers = config.walkers.unwrap_or(samples);
    if walkers == 0 || !samples.is_multiple_of(walkers) {
        return Err("--walkers must be a positive divisor of NVMCSample".into());
    }
    let sampling = OptConfig {
        nsteps: samples / walkers,
        samples_per_walker: 1,
        device: config.device,
        walkers: Some(walkers),
        warmup: config.warmup,
        interval: config.interval,
        seed: config.seed,
        initial_def: config.initial_def,
    };
    let model = Model::prepare_input(input, &sampling, true, config.opt_para.as_deref())?;
    let ops = Operators::prepare(&model)?;
    State::sampling_lengths(&model, &sampling)?;
    if bins == 0 {
        return Ok(0);
    }
    with_runtime(config.device, |engine| {
        let mut state = State::prepare_with_derivatives(engine, model, &sampling, false)?;
        state.resident.delayed_updates = false;
        state.initialize(engine)?;
        let measure = Measurement::prepare_output(engine, ops, &state, Output::IndexedBin)?;
        // Only the energy and physical quantities are needed by the shared
        // C writer. Do not mirror the walker's matrices or samples on host.
        let mut report =
            VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, state.model.complex, state.model.fsz);
        for bin in 0..bins as usize {
            let values = measure
                .run_bin(engine, &mut state, bin == 0)
                .map_err(|error| format!("PhysCal bin {bin}: {error}"))?;
            measure.write_bin(&values, &state, &mut report, bin, output)?;
        }
        Ok(bins as usize)
    })
}

impl Measurement {
    fn run_bin<B: Engine + ?Sized>(
        &self,
        engine: &mut B,
        state: &mut State,
        first: bool,
    ) -> Result<Vec<f64>, String> {
        debug_assert!(self.output == Output::IndexedBin);
        let mut output = vec![0.; self.output_len];
        with_raw_exec(engine, "mvmc.physcal.bin", |exec| {
            let base = exec.ptr(&self.means)?;
            // SAFETY: reset the packed accumulators, including any drift tail.
            unsafe {
                exec.zero_bytes(base, self.means.byte_len())?;
            }
            if first {
                state.resident.enqueue_random(exec, state.warmup)?;
            }
            for window in 0..state.steps {
                state.resident.enqueue_random(exec, state.interval)?;
                self.observe(exec, state, window)?;
            }
            let mut error = [0i32];
            // SAFETY: status is one i32, and output covers only the packed
            // bin, excluding the optional diagnostics tail.
            unsafe {
                exec.download(&mut error, exec.ptr(&state.resident.error)?)?;
                if let Some(failure) = ResidentFailure::from_status(error[0]) {
                    return Err(gpu_error(format!("GPU PhysCal failed: {failure}")));
                }
                exec.download(&mut output, base)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        self.validate_means(state, &output)
            .map_err(|e| e.to_string())?;
        Ok(output)
    }

    fn write_bin(
        &self,
        values: &[f64],
        state: &State,
        report: &mut VmcOptimizationState,
        bin: usize,
        output: &Path,
    ) -> Result<(), String> {
        let data = &state.model.data;
        let m = &data.modpara;
        let head = if m.c_data_file_head.is_empty() {
            "zvo"
        } else {
            &m.c_data_file_head
        };
        let index = m.n_data_idx_start + bin as i64;
        let weight = values[self.operators.rows() * state.model.lanes() + 1];
        let mut diagnostic = None;
        let solution = self.finish_lanczos(state, index, values, weight, |_, support, guide| {
            diagnostic = Some((support.to_owned(), guide.map(str::to_owned)));
            Ok(())
        });
        let write_ordinary = |report: &mut VmcOptimizationState| {
            self.decode_bin(&values[..self.lanczos_offset], state, report)?;
            mvmc_core::io::output_phys_observables(data, report, bin, output)
                .map_err(|e| e.to_string())
        };
        let (first, second) = match solution {
            Ok(pair) => pair,
            Err(error) => {
                // Strict support failures retain the audit only. A failed alpha
                // solve also preserves the ordinary bin and C's empty LS files.
                if let Some((support, guide)) = diagnostic {
                    mvmc_core::io::output_lanczos_support(data, bin, output, &support)
                        .map_err(|e| e.to_string())?;
                    if let Some(line) = guide {
                        std::fs::write(output.join(format!("{head}_nzguide_{index:03}.dat")), line)
                            .map_err(|e| e.to_string())?;
                    }
                }
                if error == mvmc_core::io::LANCZOS_ALPHA_FAILURE {
                    write_ordinary(report)?;
                    mvmc_core::io::output_lanczos_alpha_failure(
                        output,
                        head,
                        index,
                        m.lanczos_mode == 2,
                    )
                    .map_err(|e| e.to_string())?;
                }
                return Err(error);
            }
        };
        write_ordinary(report)?;
        if let Some(ls) = first {
            ls.write_report(output, head, &data.green_one_terms, &data.green_two_terms)
                .map_err(|e| e.to_string())?;
        }
        if let Some(ls) = second {
            ls.write_report(output, head).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub(super) fn decode_bin(
        &self,
        output: &[f64],
        state: &State,
        report: &mut VmcOptimizationState,
    ) -> Result<(), String> {
        let lanes = state.model.lanes();
        let (values, twist) = output.split_at(self.twist_offset);
        let (rows, moments) = values.split_at(self.operators.rows() * lanes);
        let divisor = moments[1];
        if divisor <= 0.
            || output
                .iter()
                .any(|x| !x.is_finite() || !(x / divisor).is_finite())
        {
            return Err("GPU PhysCal requires finite means and positive bin weight".into());
        }
        let mut entries = rows
            .chunks_exact(lanes)
            .map(|row| Complex64::new(row[0], row.get(1).copied().unwrap_or_default()) / divisor);
        report.energy.etot = entries.next().expect("energy row");
        report.energy.etot2 = (moments[0] / divisor).into();
        report.energy.sztot = (moments[2] / divisor).into();
        report.energy.sztot2 = (moments[3] / divisor).into();
        report.energy.wc = if self.energy_stride == 4 {
            divisor
        } else {
            divisor * state.resident.sampler.geom.walkers as f64
        }
        .into();
        let ops = &self.operators;
        let phys = report.phys_quantities.get_or_insert_with(|| {
            let mut phys = PhysicalQuantities::zeros(ops.n_one, ops.n_ex, ops.n_two);
            phys.phys_n_body_g.resize(ops.n_body, Complex64::ZERO);
            phys.phys_twist.resize(twist.len() / 2, Complex64::ZERO);
            phys
        });
        for (dst, z) in phys
            .phys_cis_ajs
            .iter_mut()
            .chain(&mut phys.phys_cis_ajs_ckt_alt_dc)
            .chain(&mut phys.phys_n_body_g)
            .chain(&mut phys.phys_cis_ajs_ckt_alt)
            .zip(entries)
        {
            *dst = z;
        }
        for (dst, row) in phys.phys_twist.iter_mut().zip(twist.as_chunks::<2>().0) {
            *dst = Complex64::new(row[0], row[1]) / divisor;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires CUDA; indexed FSZ moments and terminal transfers"]
fn indexed_fsz_bins_measure_occupations_on_device() {
    use crate::opt::{fsz_tests::arrays, scope_tests::fsz_input};
    use tenferro_ext::raw_exec::raw_exec_counters;
    with_runtime(0, |engine| {
        let walkers = 8;
        let sampling = OptConfig {
            walkers: Some(walkers),
            nsteps: 1,
            warmup: Some(0),
            interval: Some(64),
            seed: Some(79),
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let model = Model::prepare_physcal(&fsz_input("kondo_fsz_kgc"), &sampling, None)?;
        let ops = Operators::prepare(&model)?;
        let mut state = State::prepare_with_derivatives(engine, model, &sampling, false)?;
        state.resident.delayed_updates = false;
        state.initialize(engine)?;
        let measure = Measurement::prepare_output(engine, ops, &state, Output::IndexedBin)?;
        let mut report = VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, true);
        for bin in 0..3 {
            let before = raw_exec_counters();
            let values = measure.run_bin(engine, &mut state, bin == 0)?;
            measure.decode_bin(&values, &state, &mut report)?;
            let traffic = raw_exec_counters() - before;
            assert_eq!((traffic.upload_calls, traffic.download_calls), (0, 2));
            let cfg = state.resident.snapshot(engine)?.ele;
            let spins = cfg.chunks_exact(2 * state.model.ne).map(|walker| {
                let (_, _, _, num) = arrays(walker, state.model.ns);
                mvmc_core::observables::calculate_sz(&num, state.model.ns)
            });
            // The eight integer spin measurements have a dyadic mean.
            let first = spins.clone().sum::<f64>() / walkers as f64;
            let second = spins.map(|s| s * s).sum::<f64>() / walkers as f64;
            assert!((report.energy.sztot.re - first).abs() <= f64::EPSILON);
            assert!((report.energy.sztot2.re - second).abs() <= f64::EPSILON);
        }
        Ok(())
    })
    .unwrap();
}
