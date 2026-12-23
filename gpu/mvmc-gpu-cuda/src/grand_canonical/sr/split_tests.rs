//! The same GC tape must drive every update, including across the SR window.
use super::*;
use crate::numerical_comparison::{assert_close, assert_numeric_text, assert_values_close};
use mvmc_core::InitialDef;
use std::fs;

fn check_records(actual: &Path, expected: &Path) {
    // Same bounds as gc_resident_opt_series_matches_c for particle moments,
    // 8x8 Pfaffian ratios and the two-step regularized SR restart window.
    for (file, eps) in [
        ("zvo_gc.dat", 1e-14),
        ("zvo_out_001.dat", 1e-13),
        ("zvo_var_001.dat", 1e-12),
        ("zqp_opt.dat", 1e-12),
    ] {
        let record = fs::read_to_string(actual.join(file)).unwrap();
        let reference = fs::read_to_string(expected.join(file)).unwrap();
        assert_eq!(
            record.lines().count(),
            if file == "zqp_opt.dat" { 1 } else { 3 }
        );
        assert_numeric_text(
            record.trim(),
            reference.trim(),
            eps,
            10. * eps,
            &[],
            actual.join(file).display(),
        );
    }
}

fn series(kind: &str, sampling: GcSampling, samples: i64) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let list = fixtures.join("gc_811").join(kind).join("namelist_opt.def");
    let mut data =
        mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&list, false).unwrap();
    data.modpara.nsr_opt_itr_step = 3;
    data.modpara.nsr_opt_itr_smp = 2;
    data.modpara.nvmc_sample = samples;
    let replay = matches!(sampling, GcSampling::CReplay);
    if !replay {
        data.modpara.reweight = 1;
        if kind == "general" {
            // Use the full signed translation table as in gc_822/projected.
            data.modpara.nmp_trans = -4;
        }
        if samples == 1 {
            data.optimization_flags.fill(0);
        } else {
            data.optimization_flags[..2].fill(0);
        }
    }
    let work = std::env::temp_dir().join(format!("gc-opt-{kind}-{samples}-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    for restart in [false, true] {
        let stage = if restart { "resume" } else { "start" };
        let run = |split| {
            let mut input = data.clone();
            input.modpara.nsplit_size = split;
            let initial = if restart {
                InitialDef::Path(work.join(format!("start{split}/zqp_opt.dat")))
            } else {
                InitialDef::Auto
            };
            let dir = work.join(format!("{stage}{split}"));
            let result = run_gc_opt(
                0,
                input,
                &list,
                initial,
                sampling,
                GcOutput {
                    directory: &dir,
                    binary: false,
                },
            )
            .unwrap();
            (result, dir)
        };
        let (single, reference) = run(1);
        let (split, actual) = run(2);
        check_records(&actual, &reference);
        if replay && !restart {
            check_records(&actual, &fixtures.join("gc_822/opt_series").join(kind));
        }
        // Inactive components retain their initial value even across three solves.
        let history = fs::read_to_string(actual.join("zvo_var_001.dat")).unwrap();
        let first: Vec<f64> = history
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        for (i, z) in split.parameters.iter().enumerate() {
            for (j, value) in [z.re, z.im].into_iter().enumerate() {
                if !mvmc_core::sr::component_is_optimized(&data, 2 * i + j) {
                    assert_close(value, first[6 + 3 * i + j], 1e-15, 1e-15, kind);
                }
            }
        }
        // History is pre-update and the restart averages two steps. Check
        // the last post-update parameters separately.
        let components = |step: GcSrStep| step.parameters.into_iter().flat_map(|z| [z.re, z.im]);
        assert_values_close(components(split), components(single), 1e-12, 1e-11, kind);
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
#[ignore = "requires two matching CUDA devices for GC direct SR and C replay"]
fn two_gpu_gc_sr_series_matches_c_and_restarts() {
    for kind in ["general", "ap", "s1"] {
        series(kind, GcSampling::CReplay, 64);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for weighted GC SR"]
fn two_gpu_gc_sr_weighted_odd_split_and_restart() {
    for kind in ["general", "ap", "s1"] {
        series(kind, GcSampling::Xorwow { walkers: 5 }, 15);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for an empty peer sample range"]
fn two_gpu_gc_sr_inactive_with_empty_shard() {
    series("general", GcSampling::Xorwow { walkers: 1 }, 1);
}

// Exercise different weights on the two sides of the gather. Reuse the
// same model twice so changes in the traces can only come from sampling.
#[test]
#[ignore = "requires two matching CUDA devices for GC SR tapes"]
fn two_gpu_gc_sr_weighted_columns_and_continuing_tapes() {
    for sampling in [GcSampling::CReplay, GcSampling::Xorwow { walkers: 1 }] {
        columns(sampling);
    }
}

fn columns(sampling: GcSampling) {
    use tenferro_ext::raw_exec::DeviceExchange;
    use tenferro_gpu::cuda::CudaDeviceId;
    let list = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811/general/namelist_opt.def");
    let mut data =
        mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&list, false).unwrap();
    data.modpara.reweight = 1;
    data.modpara.nmp_trans = -4;
    data.modpara.nsr_opt_itr_step = 2;
    data.modpara.nsplit_size = 2;
    let plan = sr_plan(&data, sampling).unwrap();
    let (state, rng) = plan.initialize(&mut data, &list, InitialDef::Auto).unwrap();
    let run = |device: CudaDeviceId, group: Option<(usize, [[DeviceExchange; 2]; 2])>| {
        let mut backend = CudaEngine::open(device).unwrap();
        let mut rng = rng.clone();
        let free = crate::device_free_bytes(&backend).unwrap();
        let (sr, mut chain) = with_kernel_exec(&mut backend, "gc.sr.trace.init", |exec| {
            let replay = matches!(sampling, GcSampling::CReplay).then_some(&mut rng);
            let chain = plan.chain(exec, free, &data, replay)?;
            Ok((Dense::new(exec, &data, 1)?, chain))
        })
        .unwrap();
        let rank = group.as_ref().map(|x| x.0);
        let mut links = group.map(|(_, links)| links.into_iter());
        let mut trace = Vec::new();
        let mut columns = Vec::new();
        for step in 0..2 {
            let mut row = 0;
            let wc = with_kernel_exec(&mut backend, "gc.sr.trace", |exec| {
                let gather = links.as_mut().map(|pairs| {
                    let [proposal, rows] = pairs.next().unwrap();
                    chain.group = Some((rank.unwrap(), proposal));
                    rows
                });
                let (_, wc) = plan.run_inner(
                    exec,
                    &data,
                    &state.slater_matrix.slater_elm,
                    &mut chain,
                    step != 0,
                    Some(&sr),
                    |exec, walkers, cursors, m| {
                        let decision = exec.download_i32(walkers.decisions(), walkers.count())?[0];
                        let labels = walkers.download_current(exec)?;
                        trace.push((
                            labels[..=labels[0] as usize].to_vec(),
                            decision,
                            exec.download_i32(cursors, walkers.count())?[0],
                        ));
                        if row < 32 {
                            let mut logs = exec.download_f64(m.values(), 5 * walkers.count())?;
                            logs[2 * decision as usize] -= std::f64::consts::LN_2;
                            // SAFETY: round-trip the allocation just read.
                            unsafe {
                                exec.upload(exec.ptr(m.values())?, &logs)?;
                            }
                        }
                        row += 1;
                        Ok(())
                    },
                )?;
                if let Some(rows) = gather {
                    sr.gather(exec, rank.unwrap(), rows)?;
                }
                Ok(wc)
            })
            .unwrap();
            // Four per prefix sample, one per suffix sample, as in #1295.
            assert_close(
                wc,
                match rank {
                    Some(0) => 128.,
                    Some(_) => 32.,
                    None => 160.,
                },
                2e-11,
                0.,
                "SR weight",
            );
            if rank == Some(1) {
                continue;
            }
            if rank == Some(0) {
                sr.center(&mut backend, 160.).unwrap();
            }
            with_kernel_exec(&mut backend, "gc.sr.trace.rows", |exec| {
                let width = 2 * sr.samples;
                for (buf, len) in [
                    (&sr.derivatives, sr.dim * width),
                    (&sr.energy, width),
                    (&sr.mean, sr.dim + 1),
                ] {
                    columns.extend(exec.download_f64(buf, len)?);
                }
                Ok(())
            })
            .unwrap();
        }
        (trace, columns)
    };
    let [left, right] = opt::matching_devices(0).unwrap();
    let expected = run(left, None);
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let [e, f] = DeviceExchange::pair();
    let [g, h] = DeviceExchange::pair();
    let (root, peer) = std::thread::scope(|s| {
        let peer = s.spawn(|| run(right, Some((1, [[b, d], [f, h]]))));
        (run(left, Some((0, [[a, c], [e, g]]))), peer.join().unwrap())
    });
    assert_eq!(expected.0.len(), 128);
    assert_eq!(root.0, expected.0);
    assert_eq!(peer.0, expected.0);
    assert_values_close(root.1, expected.1, 1e-12, 1e-12, "GC SR columns and means");
}
