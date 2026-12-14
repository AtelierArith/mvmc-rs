//! Replay saved C 1.5.0 configurations separately from CUDA/XORWOW sampling.
use super::*;
use crate::opt::{physcal::projected_tests::upload_saved_samples, tests::close};
use tenferro_ext::raw_exec::RawExecCounters;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/corrected")
}

fn input_path(tag: &str) -> PathBuf {
    let root = fixture();
    let path = edited_from(&root.parent().unwrap().join("namelist.def"), tag, &[]);
    for file in [
        "namelist.def",
        "modpara.def",
        "greenone.def",
        "greentwo.def",
        "greentwoex.def",
    ] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
    }
    path
}

fn prepare(
    backend: &mut CudaEngine,
    path: &Path,
    parameters: &str,
    walkers: usize,
    steps: usize,
) -> Result<(State, Measurement), String> {
    let config = OptConfig {
        seed: Some(79),
        walkers: Some(walkers),
        nsteps: steps,
        warmup: Some(24),
        interval: Some(6),
        ..Default::default()
    };
    let model = Model::prepare_physcal(path, &config, Some(&path.with_file_name(parameters)))?;
    let ops = Operators::prepare(&model)?;
    let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
    state.resident.delayed_updates = false;
    state.initialize(backend)?;
    let m = Measurement::prepare(backend, ops, &state, false)?;
    Ok((state, m))
}

fn resident_only(traffic: RawExecCounters) {
    assert_eq!(
        traffic,
        RawExecCounters {
            scopes: 1,
            synchronizations: 1,
            ..Default::default()
        }
    );
}

fn values(path: &Path) -> Vec<f64> {
    fs::read_to_string(path)
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_corrected_replays_c_samples() {
    with_runtime(0, |backend| {
        #[derive(Clone, Copy, PartialEq)]
        enum Interaction {
            Local,
            Intersite,
            DoubleHops,
        }
        use Interaction::*;
        for (name, parameters, interaction) in [
            ("expected", "zqp_opt.dat", Local),
            ("nodal", "cancel.dat", Local),
            ("four", "zqp_opt.dat", Local),
            ("four", "zqp_opt.dat", Intersite),
            ("four", "zqp_opt.dat", DoubleHops),
            ("nodal", "cancel.dat", DoubleHops),
        ] {
            let path = input_path("corrected-replay");
            if name == "four" {
                for file in ["greentwo.def", "modpara.def", "zqp_opt.dat"] {
                    fs::copy(fixture().join(name).join(file), path.with_file_name(file)).unwrap();
                }
            }
            if name == "nodal" {
                fs::copy(
                    path.with_file_name("cancel_qptransidx.def"),
                    path.with_file_name("qptransidx.def"),
                )
                .unwrap();
            }
            let base_dir = fixture().join(name);
            // C uses the same samples and ordinary Greens for the same wavefunction.
            let dir = match interaction {
                Local => base_dir.clone(),
                Intersite => add_intersite(&path).join("corrected"),
                DoubleHops => add_double_hops(&path).join(if name == "nodal" {
                    "nodal"
                } else {
                    "corrected"
                }),
            };
            let samples = fs::read_to_string(base_dir.join("state.txt")).unwrap();
            let ele = samples
                .lines()
                .next()
                .unwrap()
                .strip_prefix("ele_idx ")
                .unwrap()
                .split_whitespace()
                .map(|n| n.parse::<i32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(ele.len(), if name == "four" { 1024 } else { 512 });
            if name == "nodal" {
                // The up-spin 1 → 0 transfer can reach the exact node (0,0)
                // as an intermediate even though it is absent from the sample.
                assert!(ele.as_chunks::<2>().0.contains(&[1, 0]));
                assert!(!ele.as_chunks::<2>().0.contains(&[0, 0]));
            }
            let (state, mut m) = prepare(backend, &path, parameters, 256, 1)?;
            let intersite = interaction != Local;
            assert_eq!(!state.model.data.coulomb_inter_terms.is_empty(), intersite);
            assert_eq!(!state.model.data.hund_terms.is_empty(), intersite);
            if interaction == DoubleHops {
                split_double_hops(&state, &mut m);
            } else {
                // Exercise a short last tile on the 17² transfer pairs.
                let ls = m.lanczos.as_mut().unwrap();
                assert!(ls.tile > 53);
                ls.tile = 53;
            }
            upload_saved_samples(backend, &state, &ele);
            let before = raw_exec_counters();
            with_raw_exec(backend, "corrected.replay", |exec| {
                m.observe(exec, &state, 0)
            })
            .unwrap();
            resident_only(raw_exec_counters() - before);
            let result = m.result(backend, &state)?;
            let energy = values(&dir.join("zvo_out_001.dat"));
            close(
                "energy moments",
                &[result.energy, result.energy_second_moment],
                &[energy[0], energy[2]],
                5e-11,
                5e-11,
            );
            let first = result.lanczos.unwrap();
            assert_eq!(first.support.sample_count, 256);
            assert_eq!(first.support.status, SupportStatus::Pass);
            let support = fs::read_to_string(dir.join("zvo_ls_support_001.dat")).unwrap();
            let row: Vec<f64> = support
                .lines()
                .last()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(first.support.block_count, row[1] as usize);
            close(
                "second-moment support",
                &[first.support.standard_error2, first.support.score2],
                &[row[11], row[12]],
                5e-11,
                5e-11,
            );
            let corrected = first.corrected.unwrap();
            // As for the independent two-hop tests, allow for device contraction
            // and block summation before the normalized first-step combination.
            close(
                "QQQQ",
                &first.moments,
                &values(&dir.join("zvo_ls_qqqq_001.dat")),
                5e-11,
                5e-11,
            );
            close(
                "first step",
                &[
                    first.estimate.energy,
                    first.estimate.variance,
                    first.estimate.alpha,
                ],
                &values(&dir.join("zvo_ls_out_001.dat")),
                5e-11,
                5e-11,
            );
            for (name, width, base, actual) in [
                ("cisajs", 6, result.green_one, corrected.one),
                ("cisajscktalt", 10, result.green_two, corrected.two),
                ("cisajscktaltex", 2, result.green_two_ex, corrected.factored),
            ] {
                for (prefix, actual, output) in [("", base, &base_dir), ("ls_", actual, &dir)] {
                    let data = values(&output.join(format!("zvo_{prefix}{name}_001.dat")));
                    assert_eq!(data.len(), actual.len() * width);
                    assert!(!actual.is_empty());
                    let expected: Vec<_> =
                        data.chunks_exact(width).map(|row| row[width - 2]).collect();
                    close(&format!("{prefix}{name}"), &actual, &expected, 5e-11, 5e-11);
                }
            }
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_corrected_keeps_windows_resident_and_repeats() {
    let path = input_path("corrected-windows");
    let run = |backend: &mut CudaEngine| {
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let (mut state, mut m) = prepare(backend, &path, "zqp_opt.dat", 32, 20)?;
        let prepared = raw_exec_counters();
        m.run(backend, &mut state)?;
        resident_only(raw_exec_counters() - prepared);
        let result = m.result(backend, &state)?;
        let traffic = raw_exec_counters() - before;
        eprintln!("Corrected 32 x 20 {:?} {traffic:?}", start.elapsed());
        let first = result.lanczos.unwrap();
        assert_eq!(first.support.sample_count, 640);
        Ok::<_, String>((
            state.resident.snapshot(backend)?.ele,
            first.corrected.unwrap(),
        ))
    };
    with_runtime(0, |backend| {
        let (a, left) = run(backend)?;
        let (b, right) = run(backend)?;
        assert_eq!(a, b);
        close("repeat one", &left.one, &right.one, 1e-13, 1e-13);
        close("repeat two", &left.two, &right.two, 1e-13, 1e-13);
        close(
            "repeat factored",
            &left.factored,
            &right.factored,
            1e-13,
            1e-13,
        );
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn add_double_hops(path: &Path) -> PathBuf {
    let root = add_intersite(path).with_file_name("double_hops");
    let mut list = fs::read_to_string(path).unwrap();
    for (key, file) in [
        ("PairHop", "pairhop.def"),
        ("Exchange", "exchange.def"),
        ("InterAll", "interall.def"),
    ] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
        list.push_str(&format!("{key} {file}\n"));
    }
    fs::write(path, list).unwrap();
    root
}

pub(super) fn split_double_hops(state: &State, m: &mut Measurement) {
    let data = &state.model.data;
    let singles = data.transfer_terms.len();
    let doubles =
        data.pair_hop_terms.len() + 2 * data.exchange_terms.len() + data.inter_all_terms.len();
    assert_eq!((singles, doubles), (17, 12));
    // A 23-entry tile splits the first 29-term H² row within the
    // three-pair products. Check for a split inside four-pair products too.
    let ls = m.lanczos.as_mut().unwrap();
    assert!(ls.tile > 23);
    ls.tile = 23;
    let n = singles + doubles;
    assert!((singles..n)
        .any(|i| ((i * n + singles + 1)..((i + 1) * n)).any(|j| j.is_multiple_of(ls.tile))));
}
