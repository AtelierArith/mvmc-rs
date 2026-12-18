//! Three signed translations with complex orbital parameters (#1269).
use super::*;

pub(in crate::opt::split) fn complex_input(
    tag: &str,
    update: usize,
    ranks: usize,
    weighted: bool,
) -> PathBuf {
    let path = input(tag, update, ranks);
    let edit = |name: &str, before: &str, after: &str| {
        let file = path.with_file_name(name);
        let raw = fs::read_to_string(&file).unwrap();
        assert!(raw.contains(before), "{name} missing {before}");
        fs::write(file, raw.replace(before, after)).unwrap();
    };
    edit("orbitalidx.def", "ComplexType          0", "ComplexType 1");
    edit(
        "modpara.def",
        "NMPTrans 3",
        if weighted {
            "NMPTrans -3\nreweight 1"
        } else {
            "NMPTrans -3"
        },
    );
    edit("qptransidx.def", "1 0.5 0.0", "1 0.5 -0.375");
    edit("qptransidx.def", "2 -0.25 0.0", "2 -0.25 0.25");
    edit(
        "qptransidx.def",
        "1     3     0     1",
        "1     3     0    -1",
    );
    let file = path.with_file_name("zqp_opt.dat");
    let raw = fs::read_to_string(&file).unwrap();
    let mut fields: Vec<_> = raw.split_whitespace().map(str::to_owned).collect();
    for (idx, value) in fields[10..].iter_mut().step_by(3).enumerate() {
        *value = ((idx as f64 - 7.) / 16.).to_string();
    }
    fs::write(file, fields.join(" ") + "\n").unwrap();
    apply_orbitals(&path);
    path
}

fn fixture(tag: &str, weighted: bool, optimized: bool) -> PathBuf {
    let path = complex_input(tag, 1, 1, weighted);
    if optimized {
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/guide_809/projected/opttrans.def"),
            path.with_file_name("opttrans.def"),
        )
        .unwrap();
        fs::write(
            path.with_file_name("inopttrans.def"),
            "===\nNQPOptTrans 3\n===\n===\n===\n0 0.75 0.125\n1 0.5 -0.25\n2 -0.375 0.875\n",
        )
        .unwrap();
        let names = fs::read_to_string(&path).unwrap();
        fs::write(
            &path,
            format!("{names}\nOptTrans opttrans.def\nInOptTrans inopttrans.def\n"),
        )
        .unwrap();
    }
    path
}

#[test]
fn two_gpu_complex_opt_inputs() {
    for optimized in [false, true] {
        let path = fixture("split-complex-input", true, optimized);
        let model = Model::prepare(&path, &config()).unwrap();
        assert!(model.complex && model.data.modpara.reweight == 1);
        assert_eq!(model.nq, if optimized { 9 } else { 3 });
        assert!(model.data.modpara.nmp_trans < 0);
        assert!(model.parameters[2 * model.nproj + 1].abs() > 0.1);
        if optimized {
            assert_eq!(model.nopt, 3);
            assert!(model.parameters[2 * (model.np - 3) + 1..]
                .iter()
                .step_by(2)
                .any(|im| im.abs() > 0.1));
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

// Use the same detached observation schedule as split Opt but no transfers
// or partitioning. Independently assemble C restart records on CPU
// from the raw (unscaled) conjugated energies and post-gauge parameters.
pub(super) fn reference(path: &Path, cfg: &OptConfig) -> (OptResult, Vec<f64>, [f64; 2]) {
    let model = Model::prepare(path, cfg).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut state = State::prepare(&mut engine, model, cfg).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(&mut engine).unwrap();
    let scratch = detached(&mut engine, &state);
    let samples = state.samples;
    let lanes = state.model.lanes();
    let mut output = mvmc_core::VmcOptimizationState::zeros(
        0,
        0,
        0,
        0,
        0,
        0,
        state.model.complex,
        state.model.fsz,
    );
    for step in 0..STEPS {
        let (energy, weights) = with_raw_exec(&mut engine, "split.complex.reference", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            if step == 0 {
                state.resident.enqueue_random(exec, state.warmup)?;
            }
            for start in (0..samples).step_by(WALKERS) {
                state.resident.enqueue_random(exec, state.interval)?;
                observe_window(exec, &mut state, &scratch, start)?;
            }
            let energy = download::<f64>(exec, &state.buffers.local_energy, lanes * samples)?;
            let weights = match &state.buffers.reweight {
                Some(r) => download::<f64>(exec, &r.weights, samples)?,
                None => vec![1.; samples],
            };
            state.direct_means(exec, &module)?;
            Ok((energy, weights))
        })
        .unwrap();
        state.tensor_products(&mut engine).unwrap();
        let params = with_raw_exec(&mut engine, "split.complex.post_gauge", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            state.finish_direct(exec, &module, step)?;
            download::<f64>(exec, &state.buffers.parameters, lanes * state.model.np)
        })
        .unwrap();
        if step >= STEPS - WINDOW {
            let mut mean = Complex64::default();
            let mut second = 0.;
            let total = weights.iter().sum::<f64>();
            for (w, &weight) in weights.iter().enumerate() {
                if weight == 0. {
                    continue;
                }
                let im = if state.model.complex {
                    -energy[w + samples]
                } else {
                    0.
                };
                let e = Complex64::new(energy[w], im);
                mean += weight * e;
                second += weight * e.norm_sqr();
            }
            output.opt_data.push(OptDataPoint {
                energy: mean / total,
                energy_squared: Complex64::new(second / total, 0.),
                parameters: if state.model.complex {
                    crate::opt::complex_tests::complex(&params)
                } else {
                    params.into_iter().map(Complex64::from).collect()
                },
            });
        }
    }
    let last = output.opt_data.last().unwrap();
    let dir = path.with_file_name("cpu-complex-record");
    fs::create_dir(&dir).unwrap();
    mvmc_core::io::output_opt_data(&state.model.data, &output, Some(&dir)).unwrap();
    let triples = fs::read_to_string(dir.join("zqp_opt.dat"))
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    (
        state.result(&mut engine).unwrap(),
        triples,
        [last.energy.im, last.energy_squared.re],
    )
}

#[test]
#[ignore = "requires two matching CUDA devices for complex Opt"]
fn two_gpu_complex_opt_and_restart_repeat_twenty_steps() {
    let cfg = OptConfig {
        samples_per_walker: 3,
        ..config()
    };
    for (weighted, optimized) in [(false, false), (true, false), (true, true)] {
        let path = fixture("split-complex-record", weighted, optimized);
        let model = Model::prepare(&path, &cfg).unwrap();
        let (expected, triples, diagnostics) = reference(&path, &cfg);
        let controls = path.with_file_name("modpara.def");
        let raw = fs::read_to_string(&controls).unwrap();
        assert!(raw.contains("NSplitSize 1"));
        fs::write(controls, raw.replace("NSplitSize 1", "NSplitSize 2")).unwrap();
        let ordinary = run_gpu_para_opt_from_namelist(&path, cfg.clone()).unwrap();
        assert!(ordinary.restart.is_none());
        same(&ordinary, &expected);
        let offset = if optimized {
            model.np - model.nopt
        } else {
            model.nproj
        };
        assert!(ordinary.parameters_imag[offset..]
            .iter()
            .zip(model.parameters[2 * offset + 1..].iter().step_by(2))
            .any(|(a, b)| (a - b).abs() > 1e-8));
        for _ in 0..2 {
            let result = run_gpu_para_opt_with_restart(
                ExpertInput::parse_namelist(&path).unwrap(),
                cfg.clone(),
            )
            .unwrap();
            same(&result, &ordinary);
            let r = result.restart.unwrap();
            assert_eq!(r.steps, WINDOW);
            // 99-term CPU sums vs GPU block reductions and the common C
            // three-step sample deviation, with no additional SR solve.
            close(
                "complex energy moments",
                &[r.final_energy_imag, r.final_energy_squared],
                &diagnostics,
                1e-12,
                1e-12,
            );
            close(
                "complex C restart",
                &r.triples.into_flattened(),
                &triples,
                1e-12,
                1e-12,
            );
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for complex RBM refresh"]
fn two_gpu_complex_rbm_refreshes_both_lanes() {
    // Reweighting refactors the same samples on the single GPU. Two steps
    // exercise the refreshed peer fields and both detached RBM copies.
    let path = crate::opt::complex_tests::rbm_input("split-complex-rbm");
    let file = path.with_file_name("modpara.def");
    let raw = format!("{}\nreweight 1\n", fs::read_to_string(&file).unwrap());
    assert!(raw.contains("NSplitSize     1"));
    fs::write(&file, &raw).unwrap();
    let cfg = OptConfig {
        nsteps: 2,
        samples_per_walker: 3,
        ..config()
    };
    let expected = run_gpu_para_opt_from_namelist(&path, cfg.clone()).unwrap();
    fs::write(file, raw.replace("NSplitSize     1", "NSplitSize 2")).unwrap();
    let actual = run_gpu_para_opt_from_namelist(&path, cfg).unwrap();
    same(&actual, &expected);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
