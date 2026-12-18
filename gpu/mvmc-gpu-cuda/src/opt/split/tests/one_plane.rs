//! Both replicas advance one plane and gather distinct measurement rows.
use super::*;

pub(in crate::opt::split) fn one_plane_input(tag: &str, complex: bool, weighted: bool) -> PathBuf {
    let path = if complex {
        complex_input(tag, 0, 1, weighted)
    } else {
        let path = input(tag, 0, 1);
        apply_orbitals(&path);
        path
    };
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    let mut text = text.replace(
        if complex { "NMPTrans -3" } else { "NMPTrans 3" },
        "NMPTrans 1",
    );
    if weighted && !complex {
        text.push_str("\nreweight 1\n");
    }
    fs::write(file, text).unwrap();
    fs::write(
        path.with_file_name("qptransidx.def"),
        "===\nNQPTrans 1\n===\n===\n===\n0 1.0 0.0\n0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n",
    )
    .unwrap();
    path
}

#[test]
#[ignore = "requires two matching CUDA devices for single-plane direct SR"]
fn two_gpu_one_plane_opt_and_restart_repeat_twenty_steps() {
    let cfg = OptConfig {
        samples_per_walker: 3,
        ..config()
    };
    for complex in [false, true] {
        for weighted in [false, true] {
            for store in [0, 1] {
                let path = one_plane_input("one-plane-restart", complex, weighted);
                let file = path.with_file_name("modpara.def");
                let raw = fs::read_to_string(&file).unwrap();
                fs::write(
                    &file,
                    raw.replace("NStore         1", &format!("NStore {store}")),
                )
                .unwrap();
                let model = Model::prepare(&path, &cfg).unwrap();
                assert_eq!((model.complex, model.nq), (complex, 1));
                assert_eq!(model.data.modpara.nstore_o, store);
                assert_eq!(model.data.modpara.reweight, i64::from(weighted));
                let (expected, triples, diagnostics) = complex::reference(&path, &cfg);
                check_restart(&path, &cfg, &expected, &triples, &diagnostics);

                // Remove the initial orbital overlay so the three-step
                // average in the C-format restart supplies all parameters.
                let names = fs::read_to_string(&path).unwrap();
                fs::write(&path, names.replace("InOrbital inorbital.def", "")).unwrap();
                let restart = path.with_file_name("resume.dat");
                fs::copy(
                    path.with_file_name("cpu-complex-record")
                        .join("zqp_opt.dat"),
                    &restart,
                )
                .unwrap();
                let resume = OptConfig {
                    initial_def: InitialDef::Path(restart),
                    ..cfg.clone()
                };
                let split = run_gpu_para_opt_with_restart(
                    ExpertInput::parse_namelist(&path).unwrap(),
                    resume.clone(),
                )
                .unwrap();
                let raw = fs::read_to_string(&file).unwrap();
                fs::write(file, raw.replace("NSplitSize 2", "NSplitSize 1")).unwrap();
                fs::remove_dir_all(path.with_file_name("cpu-complex-record")).unwrap();
                let (expected, triples, _) = complex::reference(&path, &resume);
                same(&split, &expected);
                close(
                    "resumed SR restart",
                    &split.restart.unwrap().triples.into_flattened(),
                    &triples,
                    1e-12,
                    1e-12,
                );
                fs::remove_dir_all(path.parent().unwrap()).unwrap();
            }
        }
    }
}

// #1304. The upper left 2x2 pairing minor cancels in FP64. Depending on
// label order a rounded nonzero pivot can still pass the pivot check.
#[test]
#[ignore = "requires two matching CUDA devices for single-plane initialization"]
fn two_gpu_one_plane_opt_retries_unusable_initial_inverse() {
    let path = edited_from(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lanczos2_809/real/namelist.def"),
        "one-plane-node",
        &[
            ("modpara.def", "NVMCCalMode     1", "NVMCCalMode 0"),
            ("modpara.def", "NLanczosMode    1", "NLanczosMode 0"),
            ("modpara.def", "NLanczosStep    2", ""),
            ("modpara.def", "NStore         1", "NStore 0"),
            ("modpara.def", "NSROptItrStep  1", "NSROptItrStep 3"),
            ("modpara.def", "NSROptItrSmp   1", "NSROptItrSmp 2"),
            ("modpara.def", "NVMCSample      256", "NVMCSample 99"),
        ],
    );
    let cfg = OptConfig {
        samples_per_walker: 3,
        nsteps: 3,
        warmup: None,
        interval: None,
        initial_def: InitialDef::Path(path.with_file_name("zqp_opt.dat")),
        ..config()
    };
    check_initial_inverse(&path, &cfg);
    let single =
        run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&path).unwrap(), cfg.clone())
            .unwrap();
    let file = path.with_file_name("modpara.def");
    let raw = fs::read_to_string(&file).unwrap();
    fs::write(&file, raw.replace("NSplitSize     1", "NSplitSize 2")).unwrap();
    let split =
        run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&path).unwrap(), cfg).unwrap();
    same(&split, &single);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[inline(never)]
fn check_initial_inverse(path: &Path, cfg: &OptConfig) {
    let model = Model::prepare(path, cfg).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut state = State::prepare(&mut engine, model, cfg).unwrap();
    state.initialize(&mut engine).unwrap();
    let initial = state.resident.snapshot(&mut engine).unwrap();
    let inverses = with_raw_exec(&mut engine, "opt.initial.inverse", |exec| {
        download::<f64>(exec, &state.resident.sampler.inv, WALKERS * 16)
    })
    .unwrap();
    for (w, row) in initial.ele.as_chunks::<4>().0.iter().enumerate() {
        let inv = &inverses[16 * w..16 * (w + 1)];
        let max = inv.iter().fold(0f64, |a, b| a.max(b.abs()));
        assert!(
            row.iter().any(|&site| site >= 2),
            "walker {w} {row:?}, pf={}, max inverse={max}",
            initial.pf[w]
        );
    }
}
