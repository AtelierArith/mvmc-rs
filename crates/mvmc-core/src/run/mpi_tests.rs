use super::*;

#[test]
fn direct_sr_output_error_restores_the_writer_and_successful_peers() {
    struct Rank {
        writer: bool,
        calls: std::cell::Cell<usize>,
    }
    impl Reducer for Rank {
        fn allreduce_sum_i64(&self, flags: &mut [i64]) {
            self.calls.set(self.calls.get() + 1);
            assert_eq!(flags, [i64::from(self.writer)]);
            flags[0] = 1;
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {
            panic!("unexpected real reduction");
        }
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {
            panic!("unexpected complex reduction");
        }
    }
    for writer in [true, false] {
        let rank = Rank {
            writer,
            calls: 0.into(),
        };
        let mut data = ExpertModeData::new();
        data.slater_params = vec![Complex64::new(1., 0.)];
        data.opt_trans = vec![Complex64::new(2., 0.)];
        data.qp_weights = Some(mvmc_expert_parsers::QuantumProjectionWeights {
            qp_fix_weight: vec![Complex64::new(0.5, 0.)],
            ..Default::default()
        });
        crate::qp::update_qp_weight_for(&mut data);
        let before = crate::sync::pack_variational_parameters(&data);
        data.slater_params[0].re = 3.;
        data.opt_trans[0].re = 4.;
        crate::qp::update_qp_weight_for(&mut data);
        let output = if writer {
            Err(std::io::Error::other("writer full"))
        } else {
            Ok(())
        };
        let error = agree_sr_update(&mut data, Some(before), 4, Ok(0), output, &rank).unwrap_err();
        assert_eq!(rank.calls.get(), 1);
        assert_eq!(data.slater_params, [Complex64::new(1., 0.)]);
        assert_eq!(data.opt_trans, [Complex64::new(2., 0.)]);
        // One product of the restored OptTrans value and fixed weight.
        let weight = data.qp_weights.unwrap().qp_full_weight[0];
        assert!((weight - Complex64::new(1., 0.)).norm() <= f64::EPSILON);
        assert!(error.contains("step 4"));
        assert_eq!(error.contains("writer full"), writer);
    }
}

#[test]
fn failed_options_agree_once_per_group_and_reach_the_multidef_job() {
    #[derive(Default)]
    struct Agreements(std::cell::RefCell<Vec<bool>>);

    impl Reducer for Agreements {
        fn any_failure(&self, failed: bool) -> bool {
            self.0.borrow_mut().push(failed);
            true // One rank rejected its options.
        }
        fn allreduce_sum_f64(&self, _: &mut [f64]) {
            panic!("unexpected measurement");
        }
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {
            panic!("unexpected measurement");
        }
        fn allreduce_sum_i64(&self, _: &mut [i64]) {
            panic!("unexpected counter reduction");
        }
    }

    for local_failure in [true, false] {
        for multi_def in [true, false] {
            let group = Agreements::default();
            let job = Agreements::default();
            let config = RunConfig::new(if local_failure { 0 } else { 1 }, "real");
            let error = run_para_opt_input(
                |_| panic!("must not parse input after an option error"),
                config,
                &group,
                multi_def.then_some(&job as &dyn Reducer),
            )
            .unwrap_err();
            assert_eq!(group.0.into_inner(), [local_failure]);
            assert_eq!(job.0.into_inner(), vec![true; usize::from(multi_def)]);
            if local_failure {
                assert!(error.contains("nsteps must be positive"), "{error}");
            } else {
                assert!(
                    error.contains("optimization configuration failed on another MPI rank"),
                    "{error}"
                );
            }
        }
    }
}

#[derive(Debug)]
struct ScalingReducer {
    world: usize,
    rank: usize,
}

impl Reducer for ScalingReducer {
    fn allreduce_sum_f64(&self, values: &mut [f64]) {
        for value in values {
            *value *= self.world as f64;
        }
    }

    fn allreduce_sum_c64(&self, values: &mut [Complex64]) {
        for value in values {
            *value *= self.world as f64;
        }
    }

    fn allreduce_sum_i64(&self, values: &mut [i64]) {
        for value in values {
            *value *= self.world as i64;
        }
    }

    fn world_size(&self) -> usize {
        self.world
    }

    fn rank(&self) -> usize {
        self.rank
    }
}

#[test]
fn equal_maximum_step_counts_fit_the_largest_mpi_communicator() {
    let reducer = ScalingReducer {
        world: i32::MAX as usize,
        rank: 0,
    };
    // This also exercises the largest possible 16-bit sum of squares.
    for skip_sr in [false, true] {
        assert!(agree_optimization_schedule(Ok(true), skip_sr, i64::MAX, &reducer).unwrap());
    }
}

#[test]
fn sample_parallel_reduction_sums_energy_and_sr_buffers() {
    let mut state = VmcOptimizationState::zeros(2, 2, 0, 1, 1, 2, true, false);
    state.energy.wc = Complex64::new(3.0, 0.0);
    state.sr_opt.sr_opt_oo[0] = Complex64::new(4.0, -1.0);
    state.sr_opt.sr_opt_ho[0] = Complex64::new(-2.0, 0.5);
    let mut physical = crate::state::PhysicalQuantities::zeros(0, 0, 0);
    let twist = Complex64::new(0.5, -0.25);
    physical.phys_twist.push(twist);
    state.phys_quantities = Some(physical);
    let reducer = ScalingReducer { world: 2, rank: 1 };
    reduce_accumulators(&mut state, &reducer, true, SrStorage::Direct);
    let reduced = state.phys_quantities.as_ref().unwrap().phys_twist[0];
    assert!((reduced - 2.0 * twist).norm() <= f64::EPSILON);
    average_physcal_rank_contributions(&mut state, &reducer);
    let normalized = state.phys_quantities.as_ref().unwrap().phys_twist[0];
    assert!((normalized - twist).norm() <= f64::EPSILON);
    assert_eq!(state.energy.wc, Complex64::new(6.0, 0.0));
    assert_eq!(state.sr_opt.sr_opt_oo[0], Complex64::new(8.0, -2.0));
    assert_eq!(state.sr_opt.sr_opt_ho[0], Complex64::new(-4.0, 1.0));
}

#[test]
fn accumulator_reduction_selects_only_active_sr_branch_in_exact_order() {
    use std::cell::RefCell;
    #[derive(Default)]
    struct RecordingReducer(RefCell<Vec<(&'static str, usize)>>);
    impl Reducer for RecordingReducer {
        fn allreduce_sum_f64(&self, values: &mut [f64]) {
            self.0.borrow_mut().push(("real", values.len()));
            values.iter_mut().for_each(|value| *value *= 2.0);
        }
        fn allreduce_sum_c64(&self, values: &mut [Complex64]) {
            self.0.borrow_mut().push(("complex", values.len()));
            values.iter_mut().for_each(|value| *value *= 2.0);
        }
        fn allreduce_sum_i64(&self, _: &mut [i64]) {
            panic!("no integer accumulator reduction");
        }
    }
    for all_complex in [false, true] {
        let mut state = VmcOptimizationState::zeros(2, 2, 0, 1, 1, 2, all_complex, false);
        state.sr_opt.sr_opt_oo.fill(Complex64::new(3.0, -4.0));
        state.sr_opt.sr_opt_ho.fill(Complex64::new(-5.0, 6.0));
        state.sr_opt.sr_opt_oo_real.fill(7.0);
        state.sr_opt.sr_opt_ho_real.fill(-8.0);
        let before = state.sr_opt.clone();
        let reducer = RecordingReducer::default();
        reduce_accumulators(&mut state, &reducer, all_complex, SrStorage::Direct);
        let expected = if all_complex {
            assert_eq!(state.sr_opt.sr_opt_oo_real, before.sr_opt_oo_real);
            assert_eq!(state.sr_opt.sr_opt_ho_real, before.sr_opt_ho_real);
            vec![
                ("complex", 5),
                ("complex", before.sr_opt_oo.len()),
                ("complex", before.sr_opt_ho.len()),
            ]
        } else {
            assert_eq!(state.sr_opt.sr_opt_oo, before.sr_opt_oo);
            assert_eq!(state.sr_opt.sr_opt_ho, before.sr_opt_ho);
            vec![
                ("complex", 5),
                ("real", before.sr_opt_oo_real.len()),
                ("real", before.sr_opt_ho_real.len()),
            ]
        };
        assert_eq!(*reducer.0.borrow(), expected);
    }

    // C 1.5.0 average.c:215–220,252–257 reduces 3*d values. Rust keeps
    // the two columns of OO and one of HO in separate collectives.
    for complex in [false, true] {
        let mut data = ExpertModeData::new();
        data.modpara.nsrcg = 1;
        data.modpara.vmc_calc_mode = 0;
        data.modpara.n_orbital_idx = 31;
        data.complex_flags = vec![i64::from(complex)];
        let (kind, d) = if complex {
            ("complex", 64)
        } else {
            ("real", 32)
        };
        let mut state = state_from_data(&data).unwrap();
        // MPI counts must agree even if a peer supplied a general-purpose state.
        for full in [false, true] {
            if full {
                state.sr_opt = SROptData::zeros(32, 2, complex);
            }
            let reducer = RecordingReducer::default();
            reduce_accumulators(&mut state, &reducer, complex, SrStorage::for_run(&data));
            assert_eq!(
                reducer.0.into_inner(),
                [("complex", 5), (kind, 2 * d), (kind, d)]
            );
        }
    }
}
