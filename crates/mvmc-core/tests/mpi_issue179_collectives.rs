//! Optional live MPI protocol checks, independent of the numerical runner.

/// A failed local sample contraction must release even peers with no samples.
#[cfg(feature = "mpi")]
#[test]
#[ignore = "launch this exact test with mpirun -n 2 or -n 4 and a timeout"]
fn rank_local_cg_error_keeps_the_global_communicator_usable() {
    use mvmc_core::{
        mpi::MpiContext,
        reducer::Reducer,
        sr::cg::{CgVariant, SampledSrOperator},
        StageError,
    };

    let world = MpiContext::initialize().unwrap();
    let ranks = world.world_size();
    assert!(matches!(ranks, 2 | 4));
    let group = world.split_groups(2).unwrap();
    let owner = world.rank() == ranks - 1;
    // One sample e_0 on the last rank. The first nonzero search direction
    // exercises the injected error after DiagScale's initial zero product.
    for reducer in [&world as &dyn Reducer, &group as &dyn Reducer] {
        for variant in [CgVariant::Plain, CgVariant::DiagScale] {
            let mut op = SampledSrOperator::new(128, usize::from(owner), false);
            if owner {
                op.real_samples_mut()[0] = 1.;
            }
            op.diagonal.fill(1.);
            let mut rhs = [0.; 128];
            rhs[0] = 1.;
            let result = op.solve_with_product(
                variant,
                &mut |_, x, z| {
                    assert!(owner);
                    if x[0] != 0. {
                        return Err(StageError("local sample error".into()));
                    }
                    z.fill(0.);
                    Ok(())
                },
                &rhs,
                1.,
                0.,
                1e-12,
                3,
                reducer,
            );
            let error = result.expect_err("all ranks must report the failure");
            if owner {
                assert_eq!(error, "local sample error");
            } else {
                assert!(error.contains("another MPI rank"), "{error}");
            }
            // Exercise the ordinary tenferro path on the very same communicator.
            let solved = op
                .solve_variant_with_reducer(variant, &rhs, 1., 0., 1e-12, 3, reducer)
                .unwrap();
            assert_eq!(solved.status, 1);
            for (&x, expected) in solved.solution.iter().zip(rhs) {
                // Unit sample and RHS, one step with unit coefficients.
                assert!((x - expected).abs() <= f64::EPSILON);
            }
        }
    }
}

#[cfg(feature = "mpi")]
fn check_complex_collectives(
    comm: &dyn mvmc_core::reducer::Reducer,
    rank: usize,
    size: usize,
    length: usize,
) {
    use num_complex::Complex64;
    // Group reducers can have a different sampling rank. The broadcast and
    // accumulator root are ranks in the full (possibly MultiDef) communicator.
    let base = comm.world_rank() - rank;
    let root = size - 1;
    let guard = Complex64::new(-17., 23.);
    let mut storage = vec![guard; length + 2];
    let buf = &mut storage[1..1 + length];
    if rank == root {
        for (i, z) in buf.iter_mut().enumerate() {
            *z = Complex64::new((i + base + root) as f64, -(i as f64));
        }
    }
    comm.broadcast_c64(root, buf);
    for (i, z) in buf.iter_mut().enumerate() {
        assert!((z.re - (i + base + root) as f64).abs() <= f64::EPSILON);
        assert!((z.im + i as f64).abs() <= f64::EPSILON && z.im.is_sign_negative());
        *z = Complex64::new((i + base + rank) as f64, rank as f64 - 0.5);
    }
    comm.allreduce_sum_c64(buf);
    let ranks = size * (size - 1) / 2;
    for (i, z) in buf.iter().enumerate() {
        // Integers and halves below 2^53, with at most four ranks.
        assert!((z.re - (size * (i + base) + ranks) as f64).abs() <= f64::EPSILON);
        assert!((z.im - (ranks as f64 - 0.5 * size as f64)).abs() <= f64::EPSILON);
    }
    assert_eq!(storage[0], guard);
    assert_eq!(storage[length + 1], guard);
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "launch this exact test with mpirun -n 2 or -n 4"]
fn issue179_collectives() {
    use mvmc_core::{mpi::MpiContext, reducer::Reducer};
    use num_complex::Complex64;
    let world = MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let group = world.split_groups(2).unwrap();
    let rank = world.rank();
    let n = world.world_size();
    for (reducer, width) in [(&world as &dyn Reducer, 1), (&group as &dyn Reducer, 2)] {
        // All ranks enter the same empty collectives before nonempty work.
        reducer.allreduce_sum_f64(&mut []);
        reducer.allreduce_sum_c64(&mut []);
        reducer.allreduce_sum_i64(&mut []);
        // Only comm2 roots receive the reduced statistics. Short buffers
        // must keep their actual MPI count and never touch the next slot.
        for len in [0, 2, 6, 7] {
            let mut counters = [1; 8];
            reducer.reduce_counters(&mut counters[..len]);
            let expected = if rank < width { n / width } else { 1 };
            for (i, &value) in counters.iter().enumerate() {
                assert_eq!(value, if i < len.min(6) { expected as i64 } else { 1 });
            }
        }
        // Two complete 2^20-double chunks plus a partial final chunk.
        for len in [0, 1, (1 << 20) + 3] {
            check_complex_collectives(reducer, rank, n, len);
        }
        let mut counts = [if rank < 3 { 1 } else { 0 }, rank as i64];
        reducer.allreduce_sum_i64(&mut counts);
        assert_eq!(counts, [n.min(3) as i64, (n * (n - 1) / 2) as i64]);
        // Dyadic/integer synthetic values have no rounding ambiguity here.
        // Numerical kernels require separately justified #190 bounds.
        let mut values = [rank as f64 + 0.5];
        reducer.allreduce_sum_f64(&mut values);
        assert!((values[0] - (n * n) as f64 / 2.0).abs() <= f64::EPSILON);
        let mut complex = [Complex64::new(rank as f64, 0.5)];
        reducer.allreduce_sum_c64(&mut complex);
        assert!((complex[0].re - (n * (n - 1) / 2) as f64).abs() <= f64::EPSILON);
        assert!((complex[0].im - n as f64 / 2.0).abs() <= f64::EPSILON);
        assert!(reducer.any_failure(rank == n - 1));
        assert!(!reducer.any_failure(false));
        // Fresh contributions catch accidental extra group multiplicity.
        let mut once = [1_i64];
        reducer.allreduce_sum_i64(&mut once);
        assert_eq!(once, [n as i64]);
        // Root-only gather in rank order (#743). The second length makes the gather run
        // in more than one block (2^20 received values) with a partial last block.
        for length in [0_usize, 3, 700_001] {
            let local: Vec<f64> = (0..length).map(|i| (rank * length + i) as f64).collect();
            let gathered = reducer.gather_f64_to_root(&local).unwrap();
            if rank == 0 {
                let gathered = gathered.expect("root has the rows");
                assert_eq!(gathered.len(), n * length);
                assert!(gathered.iter().enumerate().all(|(i, &v)| v == i as f64));
            } else {
                assert!(gathered.is_none());
            }
        }
        // Copied, not summed: the sign of a zero survives.
        if let Some(zeros) = reducer.gather_f64_to_root(&[-0.0]).unwrap() {
            assert!(zeros.iter().all(|v| v.to_bits() == (-0.0_f64).to_bits()));
        }
        assert_eq!(reducer.world_rank(), rank);
    }
    // Sampling only sums the two ranks sharing comm1, across a chunk boundary.
    let start = world.rank() - group.rank();
    for len in [0, 1, (1 << 19) + 1] {
        let mut pairs = vec![Complex64::new(world.rank() as f64, -0.5); len];
        group.sampling_sum_c64(&mut pairs);
        assert!(pairs.iter().all(|z| {
            (z.re - (2 * start + 1) as f64).abs() <= f64::EPSILON
                && (z.im + 1.).abs() <= f64::EPSILON
        }));
    }
    // A MultiDef group keeps C's MPI_COMM_WORLD rank (#743); its own ranks restart at 0.
    let half = world.split_multi_def(2).unwrap();
    let half_group = half.split_groups(1).unwrap();
    for reducer in [&half as &dyn Reducer, &half_group as &dyn Reducer] {
        assert_eq!(reducer.world_rank(), world.rank());
        check_complex_collectives(reducer, half.rank(), half.world_size(), 7);
    }
    assert_eq!(half.rank(), world.rank() % (world.world_size() / 2));
}

/// Exercise the actual ten-column support layout independently of sampling.
/// A group of two receives 2^20 + 4 doubles by default, so the final
/// collective starts inside a row. Larger local sizes expose RSS scaling.
#[cfg(feature = "mpi")]
#[test]
#[ignore = "launch this exact test with mpirun -n 2 or -n 4"]
fn multidef_support_rows() {
    use mvmc_core::{lanczos::support::SUPPORT_SAMPLE_WIDTH, mpi::MpiContext, reducer::Reducer};

    let world = MpiContext::initialize().unwrap();
    assert!(matches!(world.world_size(), 2 | 4));
    let definition = world.split_multi_def(world.world_size() / 2).unwrap();
    let group = definition.split_groups(1).unwrap();
    let rows = std::env::var("MVMC_TEST_SUPPORT_ROWS")
        .map(|n| n.parse::<usize>().unwrap())
        .unwrap_or(52_429);
    let length = rows * SUPPORT_SAMPLE_WIDTH;
    let local: Vec<_> = (0..length)
        .map(|i| (world.rank() * length + i) as f64)
        .collect();
    let gathered = group.gather_f64_to_root(&local).unwrap();
    assert_eq!(group.world_rank(), world.rank());
    if definition.rank() == 0 {
        let values = gathered.expect("definition leader missing support rows");
        assert_eq!(values.len(), 2 * length);
        for (i, &value) in values.iter().enumerate() {
            // These are copied integer labels, not computed observables.
            assert_eq!(value, (world.rank() * length + i) as f64);
        }
    } else {
        assert!(gathered.is_none());
    }
    // Record peak resident memory without a platform-dependent assertion.
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(peak) = status.lines().find(|s| s.starts_with("VmHWM:")) {
            eprintln!("rank={} rows={rows} {peak}", world.rank());
        }
    }
}
