//! Compare each CUDA chain with its C MPI rank group and the shared fit.
use super::*;
use std::{fs, path::Path};

fn input(name: &str) -> mvmc_core::ExpertModeData {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    if name == "mobile65" {
        let root = fixtures.join("stabilized_809/mobile65");
        return mvmc_core::ExpertInput::parse_namelist(root.join("namelist.def"))
            .unwrap()
            .prepare_phys_cal(
                Some(&root.join("initial.def")),
                None,
                &mvmc_core::SingleProcessReducer,
            )
            .unwrap()
            .data;
    }
    let dir = std::env::temp_dir().join(format!("cuda-mpi-{name}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let case = if name == "spin1" { "spin" } else { "real" };
    for entry in fs::read_dir(fixtures.join("lanczos2_809").join(case)).unwrap() {
        let from = entry.unwrap();
        if from.path().is_file() {
            fs::copy(from.path(), dir.join(from.file_name())).unwrap();
        }
    }
    let params = dir.join("modpara.def");
    let mut text = fs::read_to_string(&params)
        .unwrap()
        .lines()
        .filter(|line| {
            !matches!(
                line.split_whitespace().next(),
                Some("NLanczosStep" | "NVMCWarmUp" | "NVMCSample" | "NVMCInterval")
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let step = if name.starts_with("real2") { 2 } else { 1 };
    text.push_str(&format!("\nNLanczosStep {step}\nNLanczosEstimatorMode 1\nNVMCWarmUp 1\nNVMCSample 32\nNVMCInterval 1\n"));
    fs::write(params, text).unwrap();
    let list = dir.join("namelist.def");
    if name == "LsTrans" {
        fs::copy(
            fixtures.join("stabilized_809/interall.def"),
            dir.join("interall.def"),
        )
        .unwrap();
        let physical = fs::read_to_string(&list)
            .unwrap()
            .replace("CoulombIntra  coulombintra.def", "InterAll interall.def");
        fs::write(&list, format!("{physical}LsTrans trans.def\n")).unwrap();
    }
    let data = mvmc_core::ExpertInput::parse_namelist(list)
        .unwrap()
        .prepare_phys_cal(
            Some(&dir.join("zqp_opt.dat")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    fs::remove_dir_all(dir).unwrap();
    data
}

#[test]
fn stabilized_chain_count_rejects_zero_and_overflow() {
    let data = load(&cases()[0]);
    for (count, reason) in [
        (0, "one chain"),
        (usize::MAX, "overflow"),
        (i32::MAX as usize, "CUDA index range"),
    ] {
        let error = CanonicalLanczos::prepare_chains(data.clone(), 1024, count)
            .err()
            .unwrap();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_multichain_matches_c_mpi() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, chains) in [
        ("real2", 2),
        ("spin1", 2),
        ("LsTrans", 2),
        ("real2x3", 3),
        ("mobile65", 2),
    ] {
        let data = input(name);
        let read = |suffix: &str| {
            fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/stabilized_809/multichain")
                    .join(format!("{name}.{suffix}")),
            )
            .unwrap()
        };
        let trace = (0..chains)
            .map(|id| read(&format!("{id}.state")))
            .collect::<Vec<_>>()
            .join("\n")
            .split_whitespace()
            .map(|v| v.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        let samples = data.modpara.nvmc_sample as usize;
        let width = (2 * data.modpara.nsite as usize).div_ceil(64) + 2;
        assert_eq!(trace.len(), chains * 2 * samples * width);
        let expected = read("dat");
        let d = data.modpara.lanczos_step as usize + 1;
        let limits: &[usize] = if name == "mobile65" { &[0] } else { &[1024, 0] };
        for &limit in limits {
            let model = CanonicalLanczos::prepare_chains(data.clone(), limit, chains).unwrap();
            assert_eq!(model.streamed, limit == 0);
            let start = std::time::Instant::now();
            let before = raw_exec_counters();
            let report = model.run(&mut engine).unwrap();
            let traffic = raw_exec_counters() - before;
            eprintln!(
                "{name} streamed={} {:?} {traffic:?}",
                model.streamed,
                start.elapsed()
            );
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (2, 2, 4)
            );
            assert_eq!(
                traffic.download_bytes,
                (16 * 3 * d * d * report.blocks + 37 * 8) as u64
            );
            let mut diag = Diagnostics::default();
            let replay = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            assert_eq!(diag.trace.len(), trace.len());
            for (i, (actual, want)) in diag
                .trace
                .chunks_exact(width)
                .zip(trace.chunks_exact(width))
                .enumerate()
            {
                assert_eq!(
                    actual,
                    want,
                    "{name} chain {} sample {}",
                    i / (2 * samples),
                    i % (2 * samples)
                );
            }
            check_compact_moments(&report, &diag, &read("moments"), d, false);
            let actual = report.format_report();
            assert!(
                actual.lines().take(2).eq(expected.lines().take(2)),
                "{actual}"
            );
            check_numeric(name, &report_fields(&actual), &report_fields(&expected));
            check_numeric(
                "repeat",
                &report_fields(&actual),
                &report_fields(&replay.format_report()),
            );
        }
    }
}
