//! C-compatible output bins on a continuous resident XORWOW ensemble.
use super::*;
use mvmc_core::state::{PhysicalQuantities, VmcOptimizationState};

/// Write canonical PhysCal reports using the C index range and sample count.
/// A bin contains NVMCSample / walkers windows. Keep the chain across bins and
/// warm it once, as in the resident window interface. Return the bins written.
/// With `binary`, each bin writes a C 1.5.0 parameter record instead of text.
pub fn run_gpu_phys_cal_bins(
    input: mvmc_core::ExpertInput,
    config: PhysCalConfig,
    output: &Path,
    binary: bool,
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
    let model =
        Model::prepare_for_execution(input, &sampling, true, config.opt_para.as_deref(), true)?;
    let ops = Operators::prepare(&model)?;
    State::sampling_lengths(&model, &sampling)?;
    if model.data.modpara.nsplit_size == 2 {
        // The second rank owns the extra walker for an odd split.
        ops.checked_entries(walkers.div_ceil(2), model.fsz)?;
        return split::run(model, sampling, bins as usize, output, binary);
    }
    if bins == 0 {
        return Ok(0);
    }
    with_runtime(config.device, |engine| {
        let mut state = State::prepare_buffers(
            engine,
            model,
            &sampling,
            crate::opt::memory::Run::Bin {
                walkers,
                phase: crate::opt::memory::BinPhase::Single,
            },
        )?;
        state.resident.delayed_updates = false;
        state.initialize(engine)?;
        let measure = Measurement::prepare_output(engine, ops, &state, Output::IndexedBin)?;
        // Only the energy and physical quantities are needed by the shared
        // C writer. Do not mirror the walker's matrices or samples on host.
        let mut report =
            VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, state.model.complex, state.model.fsz);
        for bin in 0..bins as usize {
            let (values, drift) = measure
                .run_bin(engine, &mut state, bin == 0)
                .map_err(|error| format!("PhysCal bin {bin}: {error}"))?;
            if let Some(drift) = drift {
                drift
                    .write_indexed(output, bin as i64)
                    .map_err(|e| e.to_string())?;
            }
            measure
                .validate_means(&state, &values)
                .map_err(|e| format!("PhysCal bin {bin}: {e}"))?;
            measure.write_bin(&values, &state, &mut report, bin, output, binary)?;
        }
        Ok(bins as usize)
    })
}

// Indexed bins put four scalar statistics between the operator rows
// and the interleaved Twist pairs.
struct BinSums<'a> {
    rows: &'a [f64],
    moments: &'a [f64; 4],
    twist: &'a [f64],
}

fn split_bin(output: &[f64], row_len: usize, twist_offset: usize) -> Result<BinSums<'_>, String> {
    let invalid = "invalid GPU PhysCal bin length";
    let (values, twist) = output.split_at_checked(twist_offset).ok_or(invalid)?;
    let (rows, moments) = values
        .split_last_chunk::<4>()
        .filter(|(rows, _)| rows.len() == row_len)
        .ok_or(invalid)?;
    let divisor = moments[1];
    if divisor <= 0.
        || output
            .iter()
            .any(|x| !x.is_finite() || !(x / divisor).is_finite())
    {
        return Err("GPU PhysCal requires finite means and positive bin weight".into());
    }
    Ok(BinSums {
        rows,
        moments,
        twist,
    })
}

impl Measurement {
    fn run_bin<B: Engine + ?Sized>(
        &self,
        engine: &mut B,
        state: &mut State,
        first: bool,
    ) -> Result<(Vec<f64>, Option<DriftReport>), String> {
        debug_assert!(self.output == Output::IndexedBin);
        let mut output = vec![0.; self.means.byte_len() / size_of::<f64>()];
        let drift = with_raw_exec(engine, "mvmc.physcal.bin", |exec| {
            let base = exec.ptr(&self.means)?;
            // SAFETY: reset the packed accumulators, including any drift tail.
            unsafe {
                exec.zero_bytes(base, self.means.byte_len())?;
            }
            if first {
                state.resident.enqueue_random(exec, state.warmup)?;
            } else if state.resident.repair.logging {
                Self::reset_drift(exec, state)?;
            }
            for window in 0..state.steps {
                state.resident.enqueue_random(exec, state.interval)?;
                self.observe(exec, state, window)?;
            }
            self.download_measurement(exec, state, &mut output)
        })
        .map_err(|e| e.to_string())?;
        Ok((output, drift))
    }

    pub(super) fn write_bin(
        &self,
        values: &[f64],
        state: &State,
        report: &mut VmcOptimizationState,
        bin: usize,
        output: &Path,
        binary: bool,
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
        let mut second_failed = false;
        let solution = self.finish_lanczos(
            state,
            index,
            values,
            weight,
            |_, support, guide| {
                diagnostic = Some((support.to_owned(), guide.map(str::to_owned)));
                Ok(())
            },
            || second_failed = true,
        );
        let write_ordinary = |report: &mut VmcOptimizationState| {
            self.decode_bin(&values[..self.lanczos_offset], state, report)?;
            mvmc_core::io::output_phys_observables(data, report, bin, output, binary)
                .map_err(|e| e.to_string())
        };
        let (first, second) = match solution {
            Ok(pair) => pair,
            Err(error) => {
                // C opens indexed files before the audit. Later solve failures
                // also preserve ordinary numerical results.
                if let Some((support, guide)) = diagnostic {
                    if !second_failed
                        && error != mvmc_core::io::LANCZOS_ALPHA_FAILURE
                        && m.lanczos_support_mode == 0
                    {
                        mvmc_core::io::output_lanczos_support_stop(data, bin, output, binary)
                            .map_err(|e| e.to_string())?;
                    }
                    mvmc_core::io::output_lanczos_support(data, bin, output, &support)
                        .map_err(|e| e.to_string())?;
                    if let Some(line) = guide {
                        std::fs::write(output.join(format!("{head}_nzguide_{index:03}.dat")), line)
                            .map_err(|e| e.to_string())?;
                    }
                }
                if second_failed {
                    write_ordinary(report)?;
                    mvmc_core::io::create_lanczos2_files(output, head, index)
                        .map_err(|e| e.to_string())?;
                } else if error == mvmc_core::io::LANCZOS_ALPHA_FAILURE {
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
        let row_len = self.operators.rows() * state.model.lanes();
        let BinSums {
            rows,
            moments,
            twist,
        } = split_bin(output, row_len, self.twist_offset)?;
        let divisor = moments[1];
        let mut entries =
            row_means(rows, divisor, state.model.complex).map_err(crate::cuda_error)?;
        let means = row_means(twist, divisor, true).map_err(crate::cuda_error)?;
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
        for (dst, z) in phys.phys_twist.iter_mut().zip(means) {
            *dst = z;
        }
        Ok(())
    }
}

#[test]
fn indexed_bins_keep_real_and_complex_rows_separate_from_moments_and_twist() {
    for (complex, raw) in [(false, &[2., -6.][..]), (true, &[2., 4., -6., 8.][..])] {
        let moments = [10., 2., 14., 16.];
        let output = [raw, &moments, &[18., -20.]].concat();
        let offset = raw.len() + 4;
        let bin = split_bin(&output, raw.len(), offset).unwrap();
        assert_eq!(bin.moments, &moments);
        let entries = row_means(bin.rows, bin.moments[1], complex)
            .unwrap()
            .collect::<Vec<_>>();
        assert_eq!(entries.len(), 2);
        let scale = f64::from(complex);
        // One real division per component, including the complex Twist
        // value which follows the four scalar statistics in both layouts.
        for (z, expected) in entries.into_iter().zip([
            Complex64::new(1., 2. * scale),
            Complex64::new(-3., 4. * scale),
        ]) {
            assert!((z - expected).norm() <= f64::EPSILON * expected.norm());
        }
        let z = row_means(bin.twist, bin.moments[1], true)
            .unwrap()
            .next()
            .unwrap();
        assert!((z - Complex64::new(9., -10.)).norm() <= 16. * f64::EPSILON);
        assert!(split_bin(&output, raw.len(), offset - 1).is_err());
        assert!(split_bin(&output[..offset - 1], raw.len(), offset).is_err());
    }
    for weight in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(split_bin(&[1., 2., weight, 4., 5.], 1, 5).is_err());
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
            let (values, drift) = measure.run_bin(engine, &mut state, bin == 0)?;
            assert!(drift.is_none());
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

#[test]
#[ignore = "requires CUDA; indexed drift counter reset and unchanged chain"]
fn indexed_drift_preserves_sampler_and_transfer_counts() {
    use crate::opt::{complex_tests::download, scope_tests::edited_from, tests::close};
    use tenferro_ext::raw_exec::raw_exec_counters;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let repair = edited_from(
        &root.join("lanczos2_809/real/namelist.def"),
        "indexed-drift",
        &[
            ("modpara.def", "NLanczosStep    2", "NLanczosStep    1"),
            ("modpara.def", "NExUpdatePath  0", "NExUpdatePath  1"),
        ],
    );
    for (list, params, is_repair) in [
        (repair.clone(), "zqp_opt.dat", true),
        (
            root.join("backflow_805/inputs/namelist.def"),
            "init.dat",
            false,
        ),
    ] {
        with_runtime(0, |engine| {
            let config = OptConfig {
                walkers: Some(8),
                nsteps: 2,
                warmup: Some(8),
                interval: Some(4),
                seed: Some(79),
                ..Default::default()
            };
            let mut run = |logging: bool| {
                let mut model =
                    Model::prepare_physcal(&list, &config, Some(&list.with_file_name(params)))?;
                assert_eq!(model.repair.enabled, is_repair);
                model.repair.logging = logging;
                let ops = Operators::prepare(&model)?;
                let mut state = State::prepare_with_derivatives(engine, model, &config, false)?;
                state.resident.delayed_updates = false;
                state.initialize(engine)?;
                let measure = Measurement::prepare_output(engine, ops, &state, Output::IndexedBin)?;
                let mut values = Vec::new();
                for bin in 0..2 {
                    if is_repair && logging && bin == 1 {
                        let sentinel = [1u64 << 50; 8];
                        with_raw_exec(engine, "test.indexed.drift.inject", |exec| {
                            let history = state.resident.history.as_ref().unwrap();
                            // SAFETY: only the eight u64 bin counters are overwritten.
                            unsafe { exec.upload(exec.ptr(history)?, &sentinel) }
                        })
                        .map_err(|e| e.to_string())?;
                    }
                    let before = raw_exec_counters();
                    let (rows, drift) = measure.run_bin(engine, &mut state, bin == 0)?;
                    let traffic = raw_exec_counters() - before;
                    assert_eq!((traffic.upload_calls, traffic.download_calls), (0, 2));
                    assert_eq!(
                        traffic.download_bytes,
                        4 + 8 * measure.output_len as u64 + if logging { 64 } else { 0 }
                    );
                    match (logging, is_repair, drift) {
                        (false, _, None) => {}
                        (true, true, Some(DriftReport::Sampler(counts))) => {
                            assert!(counts.iter().all(|&x| x < 1u64 << 50))
                        }
                        (true, false, Some(DriftReport::Backflow(row))) => {
                            assert_eq!(row.samples, 16)
                        }
                        _ => panic!("unexpected drift summary {drift:?}"),
                    }
                    values.extend(rows);
                }
                let cfg = state.resident.snapshot(engine)?.ele;
                let next = with_raw_exec(engine, "test.indexed.drift.next", |exec| {
                    let mut tape = exec.alloc_bytes(16 * 4)?;
                    state.resident.rng.fill_u32(exec, &mut tape, 16)?;
                    download::<u32>(exec, &tape, 16)
                })
                .map_err(|e| e.to_string())?;
                Ok::<_, String>((cfg, next, values))
            };
            let (cfg, next, values) = run(false)?;
            let (logged, words, rows) = run(true)?;
            assert_eq!(cfg, logged);
            assert_eq!(next, words);
            // Same FP64 observation and reduction order as the window logging test.
            close("indexed logging", &rows, &values, 1e-13, 1e-13);
            Ok(())
        })
        .unwrap();
    }
    std::fs::remove_dir_all(repair.parent().unwrap()).unwrap();
}
