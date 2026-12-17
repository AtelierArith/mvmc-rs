//! Two-device public direct Opt and C restart window parity (#1244).
use super::*;
use crate::opt::{complex_tests::download, dh_tests::Cpu, scope_tests::edited_from, tests::close};
use mvmc_core::{ExpertInput, OptDataPoint};
use num_complex::Complex64;
use std::{fs, path::PathBuf};

const WALKERS: usize = 33;
const STEPS: usize = 20;
const WINDOW: usize = 3;

pub(super) fn config() -> OptConfig {
    OptConfig {
        nsteps: STEPS,
        walkers: Some(WALKERS),
        warmup: Some(8),
        interval: Some(4),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    }
}

pub(super) fn input(tag: &str, update: usize, ranks: usize) -> PathBuf {
    let path = edited_from(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/namelist.def"),
        tag,
        &[
            ("modpara.def", "NVMCCalMode     1", "NVMCCalMode 0"),
            ("modpara.def", "NLanczosMode    1", "NLanczosMode 0"),
            ("modpara.def", "DLanczosGuideEps 0.125", ""),
            (
                "modpara.def",
                "NExUpdatePath  0",
                &format!("NExUpdatePath {update}"),
            ),
            (
                "modpara.def",
                "NSplitSize     1",
                &format!("NSplitSize {ranks}"),
            ),
            (
                "modpara.def",
                "NSROptItrStep  1",
                &format!("NSROptItrStep {STEPS}"),
            ),
            (
                "modpara.def",
                "NSROptItrSmp   1",
                &format!("NSROptItrSmp {WINDOW}"),
            ),
            (
                "modpara.def",
                "NVMCSample      256",
                &format!("NVMCSample {WALKERS}"),
            ),
            ("modpara.def", "NMPTrans 4", "NMPTrans 3"),
            ("qptransidx.def", "NQPTrans          4", "NQPTrans 3"),
        ],
    );
    // Both splits are uneven: 1+2 translation planes and 16+17 samples.
    let file = path.with_file_name("qptransidx.def");
    let text = fs::read_to_string(&file).unwrap();
    let three: Vec<_> = text
        .lines()
        .filter(|s| s.split_whitespace().next() != Some("3"))
        .collect();
    fs::write(file, three.join("\n") + "\n").unwrap();
    path
}

#[test]
fn two_gpu_opt_rejects_cg_and_multiple_windows_before_device_selection() {
    let path = input("split-opt-preflight", 0, 2);
    let mut cfg = OptConfig {
        device: usize::MAX,
        samples_per_walker: 2,
        ..config()
    };
    let error = run_gpu_para_opt_from_namelist(&path, cfg.clone()).unwrap_err();
    assert!(error.contains("NSplitSize=2 Opt"), "{error}");
    cfg.samples_per_walker = 1;
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    fs::write(file, text.replace("NSRCG          0", "NSRCG 1")).unwrap();
    let error = run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&path).unwrap(), cfg)
        .unwrap_err();
    assert!(
        error.contains("NSplitSize > 1 cannot be combined with NSRCG != 0"),
        "{error}"
    );
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

// Re-evaluate the same GPU labels with C-order CPU factors and local
// energies. A single tenferro Gram of [1, O, E] includes OO, HO and |E|².
// Restart each CPU step at the incoming single-device parameters so any
// error is localized to that update, independently of later proposals.
fn cpu_step(model: &Model, parameters: &[f64], labels: &[i32]) -> OptDataPoint {
    let mut cpu = Cpu::new(model, parameters);
    let n = model.np + 1;
    let width = n + 1;
    let mut columns = Vec::with_capacity(width * WALKERS);
    for walker in labels.as_chunks::<2>().0 {
        let e = cpu.evaluate(walker);
        columns.push(1.);
        columns.extend(e.derivatives);
        columns.push(e.energy);
    }
    assert_eq!(columns.len(), width * WALKERS);
    let mut gram = vec![0.; width * width];
    mvmc_core::sr::tenferro::TenferroSr::new()
        .gram_real(&columns, width, WALKERS, &mut gram)
        .unwrap();
    for value in &mut gram {
        *value /= WALKERS as f64;
    }
    let sr = &mut cpu.state.sr_opt;
    for (dst, src) in sr.sr_opt_oo_real[..n * n]
        .chunks_exact_mut(n)
        .zip(gram.chunks_exact(width))
    {
        dst.copy_from_slice(&src[..n]);
    }
    sr.sr_opt_ho_real[..n].copy_from_slice(&gram[n * width..n * width + n]);
    assert_eq!(
        mvmc_core::sr::stochastic_opt_real(&mut cpu.data, &mut cpu.state),
        0
    );
    mvmc_core::sync::sync_modified_parameter_local(&mut cpu.data, model.shift);
    OptDataPoint {
        energy: Complex64::new(gram[n], 0.),
        energy_squared: Complex64::new(gram[n * width + n], 0.),
        parameters: mvmc_core::pack_parameters(&cpu.data).unwrap(),
    }
}

// The split measurement refactors its own complete planes. Match that
// boundary on one device while retaining a single, unsplit sample matrix.
fn single(path: &Path) -> (OptResult, Vec<f64>, f64) {
    let cfg = config();
    let model = Model::prepare(path, &cfg).unwrap();
    assert_eq!((model.ne, model.nq), (1, 3));
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut state = State::prepare(&mut engine, model, &cfg).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(&mut engine).unwrap();
    let mut parameters = state.model.parameters.clone();
    let mut points = Vec::new();
    for step in 0..STEPS {
        let labels = with_raw_exec(&mut engine, "split.opt.reference.observe", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            if step == 0 {
                state.resident.enqueue_random(exec, state.warmup)?;
            }
            state.resident.enqueue_random(exec, state.interval)?;
            state.rebuild_all(exec, &module)?;
            state.observe(exec, &module)?;
            state.capture_energy(exec, &module, step)?;
            state.direct_means(exec, &module)?;
            download::<i32>(exec, &state.resident.sampler.ele, WALKERS * 2)
        })
        .unwrap();
        let point = cpu_step(&state.model, &parameters, &labels);
        state.tensor_products(&mut engine).unwrap();
        parameters = with_raw_exec(&mut engine, "split.opt.reference.update", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            state.finish_direct(exec, &module, step)?;
            download::<f64>(exec, &state.buffers.parameters, state.model.np)
        })
        .unwrap();
        let expected: Vec<_> = point.parameters.iter().map(|z| z.re).collect();
        // A 17-component centered Gram is rank deficient before the 1%
        // diagonal stabilization. Allow amplification of reduction roundoff
        // by the shifted solve and gauge, without carrying it to later steps.
        close(
            "CPU post-gauge parameters",
            &parameters,
            &expected,
            5e-11,
            5e-11,
        );
        points.push(point);
    }
    let result = state.result(&mut engine).unwrap();
    let energies: Vec<_> = points.iter().map(|p| p.energy.re).collect();
    close(
        "CPU pre-update energy",
        &result.energies,
        &energies,
        1e-12,
        1e-12,
    );

    let final_squared = points.last().unwrap().energy_squared.re;
    let mut output = mvmc_core::VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false);
    output.opt_data = points.split_off(STEPS - WINDOW);
    let dir = path.with_file_name("cpu-restart");
    fs::create_dir(&dir).unwrap();
    mvmc_core::io::output_opt_data(&state.model.data, &output, Some(&dir)).unwrap();
    let triples = fs::read_to_string(dir.join("zqp_opt.dat"))
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    (result, triples, final_squared)
}

fn same(actual: &OptResult, expected: &OptResult) {
    assert_eq!(actual.seed, expected.seed);
    assert_eq!(
        (actual.walkers, actual.samples_per_step),
        (WALKERS, WALKERS)
    );
    assert!(
        actual.cg_iterations.is_empty()
            && actual.cg_fallback.is_empty()
            && actual.cg_no_active.is_empty()
    );
    // Same-device fixed-seed repeatability bound from resident_opt_repeats_twenty_steps.
    close(
        "twenty energies",
        &actual.energies,
        &expected.energies,
        1e-12,
        1e-12,
    );
    close(
        "final parameters",
        &actual.parameters,
        &expected.parameters,
        1e-12,
        1e-12,
    );
    close(
        "imaginary parameters",
        &actual.parameters_imag,
        &expected.parameters_imag,
        1e-12,
        1e-12,
    );
}

#[test]
#[ignore = "requires two matching CUDA devices for direct Opt and restart parity"]
fn two_gpu_opt_and_restart_repeat_twenty_steps() {
    for update in [0, 1] {
        let one = input(&format!("opt-one-{update}"), update, 1);
        let two = input(&format!("opt-two-{update}"), update, 2);
        let (reference, cpu, final_squared) = single(&one);
        let ordinary = run_gpu_para_opt_from_namelist(&two, config()).unwrap();
        assert!(ordinary.restart.is_none());
        same(&ordinary, &reference);
        let restart = || {
            run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&two).unwrap(), config())
                .unwrap()
        };
        let first = restart();
        let repeat = restart();
        same(&first, &ordinary);
        same(&repeat, &first);
        let snapshot = |result: OptResult| {
            let r = result.restart.unwrap();
            assert_eq!(r.steps, WINDOW);
            close(
                "CPU final energy diagnostics",
                &[r.final_energy_imag, r.final_energy_squared],
                &[0., final_squared],
                1e-12,
                1e-12,
            );
            r.triples.into_flattened()
        };
        let record = snapshot(first);
        close("CPU C-order restart", &record, &cpu, 5e-11, 5e-11);
        close("repeat restart", &snapshot(repeat), &record, 1e-12, 1e-12);
        for path in [one, two] {
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
