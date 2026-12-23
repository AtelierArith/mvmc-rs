//! Compare each CUDA chain with its C MPI rank group and the shared fit.
use super::*;
use std::{fs, path::Path};

fn input(name: &str) -> mvmc_core::ExpertModeData {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    if let Some(sites) = name.strip_prefix("mobile") {
        return wide::wide_input(
            &fixtures.join("stabilized_809").join(name),
            sites.parse().unwrap(),
        );
    }
    let dir = std::env::temp_dir().join(format!("cuda-mpi-{name}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let case = if name.starts_with("spin") {
        "spin"
    } else {
        "real"
    };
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
    let step = if name.starts_with("real2") || name == "spin2" {
        2
    } else {
        1
    };
    text.push_str(&format!("\nNLanczosStep {step}\nNLanczosEstimatorMode 1\nNVMCWarmUp 1\nNVMCSample 32\nNVMCInterval 1\n"));
    if name == "real2qp" {
        text = text.replace("NSPGaussLeg    1", "NSPGaussLeg 2");
    }
    if matches!(name, "real2qp" | "LsTrans" | "real2x3") {
        text = text.replace("NSplitSize     1", "NSplitSize 2");
    }
    fs::write(params, text).unwrap();
    let list = dir.join("namelist.def");
    if case == "spin" {
        fs::copy(
            fixtures.join("stabilized_809/multichain/updateweight.def"),
            dir.join("updateweight.def"),
        )
        .unwrap();
        let original = fs::read_to_string(&list).unwrap();
        fs::write(
            &list,
            format!("{original}\nInUpdateWeight updateweight.def\n"),
        )
        .unwrap();
    }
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
    let restart = dir.join("zqp_opt.dat");
    let input = mvmc_core::ExpertInput::parse_namelist(&list).unwrap();
    if matches!(name, "real2qp" | "LsTrans" | "real2x3") {
        assert_eq!(input.data().modpara.nsplit_size, 2);
        let err = mvmc_core::ExpertInput::parse_namelist(&list)
            .unwrap()
            .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
            .unwrap_err();
        assert!(err.contains("MPI group communicator"), "{err}");
    }
    let (data, _) = input.load_fixed_phys_cal(&restart).unwrap();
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
fn stabilized_exchange_weights_require_pure_spin_and_exclude_flips() {
    let mut spin = input("spin1");
    assert_eq!(spin.update_weights, Some([1., 0., 0.]));
    CanonicalLanczos::prepare(spin.clone()).unwrap();
    for (weights, reason) in [
        ([0., 1., 0.], "LocalSpinFlip"),
        ([0., 0., 1.], "PairSpinFlip"),
        ([0., 0., 0.], "normalized"),
    ] {
        spin.update_weights = Some(weights);
        let err = CanonicalLanczos::prepare(spin.clone()).err().unwrap();
        assert!(err.contains(reason), "{err}");
    }
    let mut mobile = input("real2");
    mobile.update_weights = Some([1., 0., 0.]);
    let err = CanonicalLanczos::prepare(mobile).err().unwrap();
    assert!(err.contains("NExUpdatePath=2"), "{err}");
}

#[test]
fn stabilized_grouped_rejects_invalid_controls() {
    let data = input("real2qp");
    for (split, cg, seed, field) in [
        (0, 0, 1, "NSplitSize"),
        (i64::MAX, 0, 1, "NSplitSize"),
        (2, 1, 1, "NSRCG"),
        (2, 0, i64::MAX, "UInt32"),
    ] {
        let mut trial = data.clone();
        trial.modpara.nsplit_size = split;
        trial.modpara.nsrcg = cg;
        trial.modpara.rnd_seed = seed;
        let err = CanonicalLanczos::prepare_chains(trial, 1024, 2)
            .err()
            .unwrap();
        assert!(err.contains(field), "{err}");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_multichain_matches_c_mpi() {
    check_multichain(false);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_multichain_matches_c_mpi() {
    check_multichain(true);
}

fn check_multichain(pair: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, chains) in [
        ("real2", 2),
        ("real2qp", 2),
        ("spin1", 2),
        ("spin2", 2),
        ("LsTrans", 2),
        ("real2x3", 3),
        ("mobile65", 2),
        ("mobile512", 2),
    ] {
        let mut data = input(name);
        if pair {
            data.modpara.nsplit_size = 2;
        }
        if name == "real2qp" {
            assert_eq!(data.modpara.nsp_gauss_leg, 2);
        }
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
        let limits: &[usize] = if name.starts_with("mobile") {
            &[0]
        } else {
            &[1024, 0]
        };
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
            let replay = if pair {
                model
                    .execute_pair(
                        &mut engine,
                        cuda_devices().unwrap()[1].id(),
                        None,
                        Some(&mut diag),
                    )
                    .unwrap()
            } else {
                let before = raw_exec_counters();
                let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
                check_diagnostic_traffic(raw_exec_counters() - before, &model, &report, d);
                report
            };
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

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_single_chain_and_indexed_bins() {
    let mut data = input("real2qp");
    data.modpara.n_data_idx_start = 3;
    data.modpara.nvmc_sample = 512;
    data.modpara.n_data_qty_smp = 2;
    let model = CanonicalLanczos::prepare_chains(data.clone(), 1024, 1).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut expected = Vec::new();
    model
        .run_bins(&mut engine, |idx, report| {
            expected.push((idx, report_fields(&report.format_report())));
            Ok(())
        })
        .unwrap();
    let mut index = 0;
    model
        .run_bins_two_gpu(|idx, report| {
            assert_eq!(idx, expected[index].0);
            check_numeric(
                "single-chain",
                &report_fields(&report.format_report()),
                &expected[index].1,
            );
            index += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(index, 2);
    let streamed = CanonicalLanczos::prepare_chains(data, 0, 1).unwrap();
    let mut index = 0;
    streamed
        .run_bins_two_gpu(|idx, r| {
            assert_eq!(idx, expected[index].0);
            check_numeric(
                "single-streamed",
                &report_fields(&r.format_report()),
                &expected[index].1,
            );
            index += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(index, 2);
}
