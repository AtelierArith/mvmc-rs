//! Exercise the actual buffered run logs, including write failures after a
//! successful solve. Reuse the Heisenberg input from the native C PhysCal
//! suite, restricting SR to one orbital for a well-conditioned control.
use super::*;
#[cfg(target_os = "linux")]
use crate::sync::pack_variational_parameters;

fn input(cg: bool) -> ExpertModeData {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/physcal_181/heisenberg_chain_real");
    let mut data = parse_expert_mode_files(root.join("inputs/namelist.def")).unwrap();
    read_opt_para_file(&mut data, root.join("zqp_opt.dat")).unwrap();
    // The converged PhysCal input already satisfies the CG stopping rule.
    // Move one orbital off the optimum so both solvers take a genuine step.
    data.slater_params[1].re += 0.5;
    data.ensure_optimization_flags(data.count_variational_parameters());
    data.optimization_flags.fill(0);
    let orbital = data.slater_offset() + 1;
    data.optimization_flags[2 * orbital] = 1;
    data.namelist.retain(|(kind, _)| kind != "TwoBodyGEx");
    data.green_two_ex_terms.clear();
    data.modpara.vmc_calc_mode = 0;
    data.modpara.nsr_opt_itr_step = 1;
    data.modpara.nsr_opt_itr_smp = 1;
    data.modpara.nvmc_warmup = 1;
    data.modpara.nvmc_sample = 8;
    data.modpara.dsr_opt_sta_del = 0.02;
    data.modpara.nsrcg = i64::from(cg);
    init_qp_weight(&mut data);
    data
}

#[test]
fn callbacks_see_only_the_scheduled_direct_and_cg_flushes() {
    for cg in [false, true] {
        let mut data = input(cg);
        data.modpara.nsr_opt_itr_step = 4;
        let mut state = state_from_data(&data).unwrap();
        let mut rng = Sfmt19937Rng::new(11272);
        let dir = fresh_output_directory().unwrap();
        let rows = || {
            fs::read_to_string(dir.join("zvo_SRinfo.dat"))
                .unwrap()
                .lines()
                .count()
        };
        let mut visible = vec![];
        let mut callback = |_, _: &mut ExpertModeData, _, _| {
            visible.push(rows());
            Ok(())
        };
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            &SingleProcessReducer,
            OptimizationOptions {
                callback: Some(&mut callback),
                file_flush_interval: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        // Header and step 0, then another pair of rows at step 2. Step 3
        // reaches the file only when the run logs are closed.
        assert_eq!(visible, [2, 2, 4, 4]);
        assert_eq!(rows(), 5);
        fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(target_os = "linux")]
fn log_directory(reducer: &impl Reducer, full: bool) -> std::path::PathBuf {
    let setup = || {
        let dir = fresh_output_directory()?;
        if full && reducer.is_output_root() {
            std::os::unix::fs::symlink("/dev/full", dir.join("zvo_SRinfo.dat"))
                .map_err(|error| error.to_string())?;
        }
        Ok(dir)
    };
    collective_result(setup(), reducer, "SR output setup").unwrap()
}

#[cfg(target_os = "linux")]
fn buffered_failure(reducer: &impl Reducer, cg: bool, skip_sr: bool) {
    let initial = input(cg);
    let before = pack_variational_parameters(&initial);
    let mut control = None;
    for fail in [false, true] {
        let dir = log_directory(reducer, fail);
        let writer = reducer.is_output_root();
        let mut data = initial.clone();
        let mut state = state_from_data(&data).unwrap();
        let mut rng = Sfmt19937Rng::new(11272 + reducer.seed_offset() as u32);
        let mut callbacks = 0;
        let mut callback = |_, _: &mut ExpertModeData, _, _| {
            callbacks += 1;
            Ok(())
        };
        let result = vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&dir),
            reducer,
            OptimizationOptions {
                callback: Some(&mut callback),
                skip_sr,
                ..Default::default()
            },
        );
        let after = pack_variational_parameters(&data);
        let checkpoint = (rng.state_snapshot(), rng.words_consumed());
        let recorded = state.opt_data.len();
        let saved = dir.join("zqp_opt.dat").exists();
        fs::remove_dir_all(dir).unwrap();
        assert!(
            !reducer.any_failure(result.is_err() != fail),
            "CG={cg} skip_sr={skip_sr} fail={fail}: {result:?}"
        );
        if fail {
            let error = result.unwrap_err();
            assert_eq!((callbacks, recorded, saved), (0, 0, false), "{error}");
            assert!(error.contains("step 0"), "{error}");
            if writer {
                assert!(error.contains(&no_space_error()), "{error}");
            }
            assert_eq!(after, before, "unpublished SR update");
            assert_eq!(Some(checkpoint), control);
        } else {
            result.unwrap();
            if skip_sr {
                assert_eq!((callbacks, recorded, saved), (1, 0, false));
                assert_eq!(after, before);
            } else {
                assert_eq!((callbacks, recorded, saved), (1, 1, writer));
                // A genuine update of the active orbital is required to test rollback.
                assert!((data.slater_params[1] - initial.slater_params[1]).norm() > 1e-10);
            }
            control = Some(checkpoint);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn direct_flush_failure_restores_parameters_before_callback() {
    buffered_failure(&SingleProcessReducer, false, false);
}

#[cfg(target_os = "linux")]
#[test]
fn cg_flush_failure_restores_parameters_before_callback() {
    buffered_failure(&SingleProcessReducer, true, false);
}

#[cfg(target_os = "linux")]
#[test]
fn sampling_only_close_failure_reaches_the_output_agreement_before_callback() {
    buffered_failure(&SingleProcessReducer, false, true);
}

#[cfg(target_os = "linux")]
fn no_space_error() -> String {
    std::io::Error::from_raw_os_error(libc::ENOSPC).to_string()
}

#[cfg(target_os = "linux")]
fn buffered_close_failure(reducer: &impl Reducer) {
    use crate::output_files::{RunFiles, RunKind};

    let dir = log_directory(reducer, true);
    let writer = reducer.is_output_root();
    for earlier_failure in [false, true] {
        let files = writer.then(|| {
            // A header fits in the actual BufWriter. The unscheduled flush
            // leaves its first write to /dev/full for CloseFile.
            let mut files =
                RunFiles::init(&ExpertModeData::new(), &dir, RunKind::ParaOpt, Some(2)).unwrap();
            files.flush_file(1).unwrap();
            assert_eq!(files.flush_count(), 0);
            files
        });
        let output = if earlier_failure && writer {
            Err("first output error".to_owned())
        } else {
            Ok(())
        };
        let result = finish_para_opt_output(output, files, reducer);
        let expected = match (writer, earlier_failure) {
            (false, _) => "final output failed on another MPI rank".to_owned(),
            (true, true) => "first output error".to_owned(),
            (true, false) => no_space_error(),
        };
        assert!(!reducer.any_failure(result != Err(expected)), "{result:?}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn final_close_reports_the_first_buffered_error() {
    buffered_close_failure(&SingleProcessReducer);
}

fn invalid_flush_interval(reducer: &impl Reducer, invalid_here: bool) {
    let mut data = input(false);
    let mut state = state_from_data(&data).unwrap();
    let mut rng = Sfmt19937Rng::new(11272);
    let dir = fresh_output_directory().unwrap();
    let result = vmc_para_opt(
        &mut data,
        &mut state,
        &mut rng,
        Some(&dir),
        reducer,
        OptimizationOptions {
            file_flush_interval: invalid_here.then_some(0),
            skip_sr: true,
            ..Default::default()
        },
    );
    let expected = if invalid_here {
        "FileFlushInterval should be natural number"
    } else {
        "optimization validation failed on another MPI rank"
    };
    let empty = fs::read_dir(&dir).unwrap().next().is_none();
    fs::remove_dir_all(dir).unwrap();
    // Reuse the communicator before asserting on a rank-local result.
    let failed = result != Err(expected.to_owned()) || rng.words_consumed() != 0 || !empty;
    assert!(!reducer.any_failure(failed), "{result:?}");
}

#[test]
fn invalid_flush_interval_fails_before_sampling_and_opening_files() {
    invalid_flush_interval(&SingleProcessReducer, true);
}

#[cfg(all(target_os = "linux", feature = "mpi"))]
#[test]
#[ignore = "requires an explicit 2/4-rank MPI launch with a timeout"]
fn buffered_sr_errors_agree_before_reusing_the_communicator() {
    let world = crate::mpi::MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    invalid_flush_interval(&world, world.is_root());
    invalid_flush_interval(&world, world.rank() + 1 == world.world_size());
    buffered_failure(&world, false, false);
    buffered_failure(&world, true, false);
    buffered_failure(&world, false, true);
    buffered_close_failure(&world);
    let mut ranks = [1];
    world.allreduce_sum_i64(&mut ranks);
    assert_eq!(ranks, [world.world_size() as i64]);
}
