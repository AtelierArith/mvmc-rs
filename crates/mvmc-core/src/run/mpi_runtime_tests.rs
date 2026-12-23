//! Live protocol gates. Launch each ignored test separately on 2 and 4 MPI ranks.
//! Synthetic sampling/SR faults test agreement boundaries, not kernel parity.

use super::*;
use std::cell::Cell;

#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn mixed_output_directories_preserve_rank_local_paths() {
    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let group = world.split_groups(2).unwrap();
    let namelist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stdface/KondoChain/expected/namelist.def");
    let last = world.rank() + 1 == world.world_size();
    for (reducer, width) in [(&world as &dyn Reducer, 1), (&group as &dyn Reducer, 2)] {
        let root = reducer.is_output_root();
        // The last case also gives a non-root an explicit path while peers
        // elsewhere in the four-rank communicator need a broadcast.
        for explicit in [root, !root, true, false, last] {
            let mut input = ExpertInput::parse(&namelist, false).unwrap();
            input.data.modpara.nsplit_size = width;
            input.data.modpara.nvmc_sample = 8;
            let scratch = fresh_output_directory().unwrap();
            let local = explicit.then(|| scratch.join("chosen"));
            let config = RunConfig {
                output_dir: local.clone(),
                initial_def: InitialDef::None,
                seed: Some(2),
                nsmp: Some(1),
                ..RunConfig::new(1, "real")
            };
            let summary = input.run_para_opt(config, reducer).unwrap();
            let path = summary.output_dir;
            if let Some(local) = &local {
                assert_eq!(path, fs::canonicalize(local).unwrap());
            }
            // Only the writer and peers using its default see the output.
            assert_eq!(path.join("zqp_opt.dat").is_file(), root || !explicit);
            assert_eq!(summary.zvo_first_n.len(), usize::from(root));
            world.barrier();
            if root && !explicit {
                fs::remove_dir_all(path).unwrap();
            }
            fs::remove_dir_all(scratch).unwrap();
        }
        // An existing regular file cannot be the requested directory. All
        // peers must see the setup failure before any path broadcast.
        let result = optimization_output_directory(root.then(|| namelist.clone()), reducer);
        assert!(!reducer.any_failure(result.is_ok()), "{result:?}");
        if !root {
            assert_eq!(
                result.unwrap_err(),
                "optimization output directory failed on another MPI rank"
            );
        }
    }
}

#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn nsteps_mismatch_stops_before_sampling() {
    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let group = world.split_groups(2).unwrap();
    let namelist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stdface/KondoChain/expected/namelist.def");
    let last = world.rank() + 1 == world.world_size();
    for (reducer, width) in [(&world as &dyn Reducer, 1), (&group as &dyn Reducer, 2)] {
        // Both schedules pass local validation. At four ranks an agreement
        // confined to a single sampling group would miss the second case.
        let dir = fresh_output_directory().unwrap();
        for short_ranks in 1..=world.world_size() / 2 {
            let mut input = ExpertInput::parse(&namelist, false).unwrap();
            input.data.modpara.nsplit_size = width;
            input.data.modpara.nvmc_sample = 8;
            let config = RunConfig {
                output_dir: Some(dir.clone()),
                initial_def: InitialDef::None,
                seed: Some(2),
                nsmp: Some(1),
                ..RunConfig::new(if world.rank() < short_ranks { 1 } else { 2 }, "real")
            };
            let result = input.run_para_opt(config, reducer);
            assert!(!reducer.any_failure(result.is_ok()), "{result:?}");
            let error = result.unwrap_err();
            assert!(error.contains("nsteps"), "{error}");
            assert!(fs::read_dir(&dir).unwrap().next().is_none());
        }

        // Check direct callers too. Include a one-unit difference above
        // binary64 precision and a rank exactly at the mean for four ranks.
        let centered = if world.is_root() {
            1
        } else if last {
            3
        } else {
            2
        };
        for (steps, invalid) in [
            (i64::MAX - i64::from(last), false),
            (1 + (i64::from(last) << 16), false),
            (1 + (i64::from(last) << 32), false),
            (1 + (i64::from(last) << 62), false),
            (centered, false),
            (if last { 1 } else { 2 }, true),
        ] {
            let (mut data, mut rng) = callback_tests::kondo_callback_input();
            data.modpara.nsplit_size = width;
            data.modpara.nsr_opt_itr_step = steps;
            data.modpara.nsr_opt_itr_smp = if invalid { 2 } else { 1 };
            let mut state = state_from_data(&data).unwrap();
            let before = crate::sync::pack_variational_parameters(&data);
            let initial_rng = (rng.state_snapshot(), rng.words_consumed());
            let calls = Cell::new(0);
            let mut callback = |_, _: &mut ExpertModeData, _, _| {
                calls.set(calls.get() + 1);
                Ok(())
            };
            let result = vmc_para_opt_timed(
                &mut data,
                &mut state,
                &mut rng,
                Some(&dir),
                reducer,
                OptimizationOptions {
                    callback: Some(&mut callback),
                    ..Default::default()
                },
                &mut CTimer::<true>::new(),
            );
            let mut totals = [i64::from(result.is_err()), calls.get()];
            reducer.allreduce_sum_i64(&mut totals);
            assert_eq!(totals, [world.world_size() as i64, 0]);
            let error = result.unwrap_err();
            if invalid {
                assert!(
                    error.contains(if last { "nsmp" } else { "another MPI rank" }),
                    "{error}"
                );
            } else {
                assert!(error.contains("nsteps"), "{error}");
            }
            assert_eq!((rng.state_snapshot(), rng.words_consumed()), initial_rng);
            assert_eq!(crate::sync::pack_variational_parameters(&data), before);
            assert!(state.opt_data.is_empty());
            assert!(fs::read_dir(&dir).unwrap().next().is_none());
        }
        fs::remove_dir(dir).unwrap();
    }
}

#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn skip_sr_mismatch_stops_before_sampling() {
    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let group = world.split_groups(2).unwrap();
    let last = world.rank() + 1 == world.world_size();
    for (reducer, cg) in [
        (&world as &dyn Reducer, true),
        (&group as &dyn Reducer, false),
    ] {
        // CG broadcasts the first DiagScale product. Grouped sampling uses direct SR.
        for (skip_sr, mismatch) in [
            (last, true),
            (world.is_root(), true),
            (true, false),
            (false, false),
        ] {
            let (mut data, mut rng) = if cg {
                (
                    callback_tests::cg_callback_input(),
                    Sfmt19937Rng::new(11272 + world.rank() as u32),
                )
            } else {
                callback_tests::kondo_callback_input()
            };
            let before = crate::sync::pack_variational_parameters(&data);
            let initial_rng = (rng.state_snapshot(), rng.words_consumed());
            let mut state = state_from_data(&data).unwrap();
            let dir = fresh_output_directory().unwrap();
            let calls = Cell::new(0);
            let mut callback = |_, _: &mut ExpertModeData, _, _| {
                calls.set(calls.get() + 1);
                Ok(())
            };
            let result = vmc_para_opt(
                &mut data,
                &mut state,
                &mut rng,
                Some(&dir),
                reducer,
                OptimizationOptions {
                    skip_sr,
                    callback: if last { Some(&mut callback) } else { None },
                    ..Default::default()
                },
            );
            // Reuse the same communicator before inspecting rank-local state.
            let mut totals = [i64::from(result.is_err()), calls.get()];
            reducer.allreduce_sum_i64(&mut totals);
            if mismatch {
                assert_eq!(totals, [world.world_size() as i64, 0]);
                let error = result.unwrap_err();
                assert!(error.contains("skip_sr"), "{error}");
                assert_eq!((rng.state_snapshot(), rng.words_consumed()), initial_rng);
                assert_eq!(crate::sync::pack_variational_parameters(&data), before);
                assert!(state.opt_data.is_empty());
                assert!(fs::read_dir(&dir).unwrap().next().is_none());
            } else {
                result.unwrap();
                assert_eq!(totals, [0, if skip_sr { 1 } else { 2 }]);
                assert_eq!(state.opt_data.len(), usize::from(!skip_sr));
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

struct FaultReducer<'a> {
    inner: &'a dyn Reducer,
    fail_here: bool,
    sampling: bool,
    sr: bool,
    checks: Cell<usize>,
}

impl Reducer for FaultReducer<'_> {
    fn sampling_max_info(&self, info: i32) -> Result<i32, String> {
        self.inner.sampling_max_info(info)
    }
    fn broadcast_i64(&self, root: usize, values: &mut [i64]) -> Result<(), String> {
        self.inner.broadcast_i64(root, values)
    }
    fn broadcast_c64(&self, root: usize, values: &mut [Complex64]) {
        self.inner.broadcast_c64(root, values);
    }
    fn allreduce_sum_f64(&self, values: &mut [f64]) {
        self.inner.allreduce_sum_f64(values);
    }
    fn allreduce_sum_c64(&self, values: &mut [Complex64]) {
        self.inner.allreduce_sum_c64(values);
    }
    fn allreduce_sum_i64(&self, values: &mut [i64]) {
        if self.sr && values.len() == 1 {
            assert_eq!(
                values[0], 0,
                "local SR must succeed before injected peer failure"
            );
            values[0] += i64::from(self.fail_here);
        }
        self.inner.allreduce_sum_i64(values);
    }
    fn sampling_qp_range(&self, length: usize) -> std::ops::Range<usize> {
        self.inner.sampling_qp_range(length)
    }
    fn sampling_sum_f64(&self, values: &mut [f64]) {
        self.inner.sampling_sum_f64(values);
    }
    fn sampling_sum_c64(&self, values: &mut [Complex64]) {
        self.inner.sampling_sum_c64(values);
    }
    fn reduce_counters(&self, values: &mut [i64]) {
        self.inner.reduce_counters(values);
    }
    fn any_failure(&self, failed: bool) -> bool {
        let check = self.checks.get() + 1;
        self.checks.set(check);
        self.inner
            .any_failure(failed || (self.sampling && check == 3 && self.fail_here))
    }
    fn rank(&self) -> usize {
        self.inner.rank()
    }
    fn world_size(&self) -> usize {
        self.inner.world_size()
    }
    fn reduction_size(&self) -> usize {
        self.inner.reduction_size()
    }
    fn supports_grouped_sampling(&self) -> bool {
        self.inner.supports_grouped_sampling()
    }
    fn seed_offset(&self) -> usize {
        self.inner.seed_offset()
    }
    fn is_output_root(&self) -> bool {
        self.inner.is_output_root()
    }
}

#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn negative_clock_and_asymmetric_runner_failures() {
    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let mut root_pid = [if world.is_root() {
        i64::from(std::process::id())
    } else {
        0
    }];
    world.broadcast_i64(0, &mut root_pid).unwrap();
    let directory = std::env::temp_dir().join(format!("mvmc-runtime-mpi-{}", root_pid[0]));
    let root_setup = if world.is_root() {
        std::fs::create_dir(&directory).map_err(|e| e.to_string())
    } else {
        Ok(())
    };
    collective_result(root_setup, &world, "live test setup").unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../extern/Julia-mVMC/test/integration/reference/heisenberg_chain_real/physcal_ref",
    );
    let namelist = fixture.join("inputs/namelist.def");
    let fixed = fixture.join("zqp_opt.dat");
    // Optimization must use its own supported input, not the PhysCal-only
    // TwoBodyGEx fixture. Keep the actual runtime rejection policy intact.
    let optimization_namelist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../extern/Julia-mVMC/examples/inputs/heisenberg_chain_real/namelist.def");
    let optimization_data =
        mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(&optimization_namelist, false)
            .unwrap();
    crate::validation::validate_para_opt(&optimization_data).unwrap();
    let missing = directory.join("missing.def");
    let last_rank = world.rank() + 1 == world.world_size();

    // NSplitSize=1 world execution plus groups with one and multiple local ranks.
    let group_one = world.split_groups(1).unwrap();
    let group_two = world.split_groups(2).unwrap();
    for (case, reducer, split) in [
        ("world", &world as &dyn Reducer, 1),
        ("group-one", &group_one as &dyn Reducer, 1),
        ("group-two", &group_two as &dyn Reducer, 2),
    ] {
        let clocks = Cell::new(0);
        if !world.is_root() {
            std::thread::sleep(std::time::Duration::from_millis(10 * world.rank() as u64));
        }
        let seed = resolve_seed_with_reducer(-1, None, reducer.seed_offset(), reducer, || {
            clocks.set(clocks.get() + 1);
            Ok(1_700_000_000 + world.rank() as i64 * 100)
        })
        .unwrap();
        assert_eq!(clocks.get(), usize::from(world.is_root()));
        assert_eq!(seed.base, 1_700_000_000);
        assert_eq!(seed.local, 1_700_000_000 + reducer.seed_offset() as i64);
        let mut actual = seeded_rng_with_reducer(seed.local, reducer).unwrap();
        let mut expected = Sfmt19937Rng::new((1_700_000_000 + reducer.seed_offset()) as u32);
        for _ in 0..624 {
            assert_eq!(actual.gen_rand32(), expected.gen_rand32(), "{case}");
        }
        assert!(
            resolve_seed_with_reducer(-1, None, reducer.seed_offset(), reducer, || {
                assert!(world.is_root());
                Err("injected root clock failure".into())
            })
            .unwrap_err()
            .contains("time-based RndSeed")
        );
        assert!(seeded_rng_with_reducer(if last_rank { -1 } else { 7 }, reducer).is_err());

        // Actual rank-local parse/load errors must stop before output creation.
        assert!(prepare_phys_cal_from_namelist_with_reducer(
            if last_rank { &missing } else { &namelist },
            &fixed,
            "real",
            Some(1),
            reducer,
        )
        .is_err());
        assert!(prepare_phys_cal_from_namelist_with_reducer(
            &namelist,
            if last_rank { &missing } else { &fixed },
            "real",
            Some(1),
            reducer,
        )
        .is_err());
        let parse_output = directory.join(format!("{case}-parse"));
        let mut config = RunConfig::new(1, "real");
        config.nsmp = Some(1);
        config.seed = Some(1);
        config.output_dir = Some(parse_output.clone());
        assert!(run_para_opt_from_namelist_with_reducer(
            if last_rank {
                &missing
            } else {
                &optimization_namelist
            },
            config,
            reducer,
        )
        .is_err());
        assert!(!parse_output.exists());

        let load_output = directory.join(format!("{case}-load"));
        let mut config = RunConfig::new(1, "real");
        config.nsmp = Some(1);
        config.seed = Some(1);
        config.output_dir = Some(load_output.clone());
        config.initial_def = if last_rank {
            InitialDef::Path(missing.clone())
        } else {
            InitialDef::None
        };
        assert!(
            run_para_opt_from_namelist_with_reducer(&optimization_namelist, config, reducer,)
                .is_err()
        );
        assert!(!load_output.exists());

        let prepared = || {
            let mut prepared = prepare_phys_cal_from_namelist_with_reducer(
                &namelist,
                &fixed,
                "real",
                Some(1),
                reducer,
            )
            .unwrap();
            prepared.data.modpara.nsplit_size = split;
            prepared.data.modpara.nvmc_sample = 8;
            prepared.data.modpara.nvmc_warmup = 1;
            prepared.data.modpara.nvmc_interval = 1;
            prepared.data.modpara.n_data_qty_smp = 2;
            prepared
        };
        let invalid_output = directory.join(format!("{case}-validation"));
        let mut invalid = prepared();
        if last_rank {
            invalid.data.modpara.lanczos_mode = 3;
        }
        assert!(vmc_phys_cal_with_reducer(invalid, Some(&invalid_output), reducer).is_err());
        assert!(!invalid_output.exists());

        // Only root writes: make root's output path a file, and peers' paths valid.
        let blocked = directory.join(format!("{case}-blocked"));
        let root_setup = if world.is_root() {
            std::fs::write(&blocked, b"blocked").map_err(|e| e.to_string())
        } else {
            Ok(())
        };
        collective_result(root_setup, reducer, "blocked output fixture").unwrap();
        let peer_output = directory.join(format!("{case}-peer-output"));
        let output = if world.is_root() {
            &blocked
        } else {
            &peer_output
        };
        assert!(vmc_phys_cal_with_reducer(prepared(), Some(output), reducer).is_err());
        assert!(!peer_output.exists());

        // Directory setup succeeds, but root's first actual file write fails.
        let sample_output = directory.join(format!("{case}-sample-output"));
        let setup = if world.is_root() {
            std::fs::create_dir(&sample_output)
                .and_then(|()| std::fs::create_dir(sample_output.join("zvo_cisajs_001.dat")))
                .map_err(|error| error.to_string())
        } else {
            Ok(())
        };
        collective_result(setup, reducer, "sample output failure fixture").unwrap();
        let output_callback_calls = Cell::new(0);
        let mut callback = |_: usize, _: &ExpertModeData, _: Complex64, _: i32| {
            output_callback_calls.set(output_callback_calls.get() + 1);
            Ok(())
        };
        assert!(vmc_phys_cal_with_reducer_and_callback(
            prepared(),
            Some(&sample_output),
            reducer,
            Some(&mut callback),
        )
        .is_err());
        assert_eq!(output_callback_calls.get(), 0);
        assert!(!sample_output.join("zvo_cisajs_002.dat").exists());

        let sampling_output = directory.join(format!("{case}-sampling"));
        let fault = FaultReducer {
            inner: reducer,
            fail_here: last_rank,
            sampling: true,
            sr: false,
            checks: Cell::new(0),
        };
        assert!(vmc_phys_cal_with_reducer(prepared(), Some(&sampling_output), &fault).is_err());
        // C InitFile opens the time file before sampling. An injected failure
        // before the first sample must leave exactly that empty file, and no
        // sample outputs; an entirely empty directory is not C-compatible.
        let mut names: Vec<_> = std::fs::read_dir(&sampling_output)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        assert_eq!(names, [std::ffi::OsString::from("zvo_time_001.dat")]);
        assert_eq!(
            std::fs::metadata(sampling_output.join("zvo_time_001.dat"))
                .unwrap()
                .len(),
            0
        );

        // Some ranks have no callback, but still join the failure agreement.
        let callback_output = directory.join(format!("{case}-callback"));
        let calls = Cell::new(0);
        let mut callback = |sample, _: &ExpertModeData, _: Complex64, status| {
            calls.set(calls.get() + 1);
            assert_eq!((sample, status), (0, 0));
            Err("injected rank-local callback failure".into())
        };
        let callback: Option<&mut PhysCalCallback<'_>> =
            if last_rank { Some(&mut callback) } else { None };
        let error = vmc_phys_cal_with_reducer_and_callback(
            prepared(),
            Some(&callback_output),
            reducer,
            callback,
        )
        .unwrap_err();
        assert!(error.contains("callback"));
        assert_eq!(calls.get(), usize::from(last_rank));
        assert!(callback_output.join("zvo_cisajs_001.dat").exists());
        assert!(!callback_output.join("zvo_cisajs_002.dat").exists());

        // A peer failure after a locally successful solve restores parameters.
        let mut data = optimization_data.clone();
        data.modpara.nsplit_size = split;
        data.modpara.nvmc_sample = 8;
        data.modpara.nvmc_warmup = 1;
        data.modpara.nvmc_interval = 1;
        data.modpara.nsr_opt_itr_step = 1;
        data.modpara.nsr_opt_itr_smp = 1;
        let mut rng = seeded_rng_with_reducer(1 + reducer.seed_offset() as i64, reducer).unwrap();
        init_parameter(&mut data, &mut rng).unwrap();
        sync_modified_parameter(&mut data, true);
        init_qp_weight(&mut data);
        let before = data.clone();
        let mut state = state_from_data(&data).unwrap();
        let sr_output = directory.join(format!("{case}-sr"));
        let setup = if world.is_root() {
            std::fs::create_dir(&sr_output).map_err(|e| e.to_string())
        } else {
            Ok(())
        };
        collective_result(setup, reducer, "SR output fixture").unwrap();
        let fault = FaultReducer {
            inner: reducer,
            fail_here: last_rank,
            sampling: false,
            sr: true,
            checks: Cell::new(0),
        };
        let error = vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&sr_output),
            &fault,
            OptimizationOptions::default(),
        )
        .unwrap_err();
        assert!(error.contains("local status 0"), "{error}");
        assert_eq!(data.slater_params, before.slater_params);
        assert_eq!(data.projection_parameters(), before.projection_parameters());
        assert!(!sr_output.join("zqp_opt.dat").exists());
        assert_eq!(
            std::fs::read_to_string(sr_output.join("zvo_out_001.dat"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        assert!(
            !reducer.any_failure(false),
            "all ranks must remain usable after faults"
        );
    }
    // All peers have finished checking files before root removes its temporary tree.
    assert!(!world.any_failure(false));
    let cleanup = if world.is_root() {
        std::fs::remove_dir_all(&directory).map_err(|e| e.to_string())
    } else {
        Ok(())
    };
    collective_result(cleanup, &world, "live test cleanup").unwrap();
}

/// Changing one rank's active set can skip a CG broadcast. Changing the
/// localized sites can split a shared chain's sampling reductions even
/// before direct SR. Use a bounded launcher for both cases.
#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn cg_callback_rejects_rank_local_active_set_changes() {
    use super::callback_tests;

    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let data = callback_tests::cg_callback_input();
    // First prove all ranks broadcast a nonempty search vector at step 1.
    callback_tests::check_cg_callback_products(&data, &world, false);
    check_callback_rejection(
        &world,
        data,
        Sfmt19937Rng::new(11272 + world.rank() as u32),
        |data| data.optimization_flags.fill(0),
        "optimization_flags",
    );

    let group = world.split_groups(2).unwrap();
    let (data, rng) = callback_tests::kondo_callback_input();
    check_callback_rejection(
        &group,
        data,
        rng,
        callback_tests::move_local_spin,
        "LocSpin",
    );
}

fn check_callback_rejection(
    reducer: &impl Reducer,
    mut data: ExpertModeData,
    mut rng: Sfmt19937Rng,
    change: fn(&mut ExpertModeData),
    expected_error: &str,
) {
    let mut state = state_from_data(&data).unwrap();
    let last_rank = reducer.world_rank() + 1 == reducer.reduction_size();
    let calls = Cell::new(0);
    let mut mutate = |step, data: &mut ExpertModeData, _: Complex64, _: i32| {
        calls.set(calls.get() + 1);
        if step == 0 {
            change(data);
        }
        Ok(())
    };
    let callback: Option<&mut StepCallback<'_>> = if last_rank { Some(&mut mutate) } else { None };
    let output = fresh_output_directory().unwrap();
    let result = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&output),
        reducer,
        OptimizationOptions {
            callback,
            ..Default::default()
        },
    );
    // Use the same communicator again before any rank asserts locally.
    let mut totals = [i64::from(result.is_err()), calls.get()];
    reducer.allreduce_sum_i64(&mut totals);
    if reducer.is_output_root() {
        assert_eq!(
            fs::read_to_string(output.join("zvo_out_001.dat"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        assert!(!output.join("zqp_opt.dat").exists());
    }
    fs::remove_dir_all(output).unwrap();
    assert_eq!(totals, [reducer.reduction_size() as i64, 1]);
    assert_eq!(calls.get(), i64::from(last_rank));
    let error = result.unwrap_err();
    assert!(error.contains("callback"), "{error}");
    if last_rank {
        assert!(error.contains(expected_error), "{error}");
    }
}
