//! Canonical BackFlow checks every allowed hop, including hops to a node.
use super::*;
use crate::opt::scope_tests::edited_from;
use std::fs;

fn model(config: &OptConfig, count: usize) -> Model {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backflow_805/inputs/namelist_ls.def");
    let path = edited_from(
        &input,
        "bf-split-reject",
        &[
            ("modpara_ls.def", "NMPTrans       1", "NMPTrans 2"),
            ("modpara_ls.def", "NSplitSize     1", "NSplitSize 2"),
            (
                "modpara_ls.def",
                "NVMCSample     64",
                &format!("NVMCSample {count}"),
            ),
            ("namelist_ls.def", "CoulombIntra coulombintra.def", ""),
        ],
    )
    .with_file_name("namelist_ls.def");
    fs::write(
        path.with_file_name("trans.def"),
        "===\nNTransfer 2\n===\n===\n===\n2 0 1 0 1 0\n1 0 2 0 1 0\n",
    )
    .unwrap();
    fs::write(
        path.with_file_name("qptransidx.def"),
        "===\nNQPTrans 2\n===\n===\n===\n0 1 0\n1 1 0\n\
         0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n1 0 1 1\n1 1 2 1\n1 2 3 1\n1 3 0 1\n",
    )
    .unwrap();
    let mut m = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        config,
        true,
        Some(&path.with_file_name("init.dat")),
        true,
    )
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    // Same unit diagonal pairing and eta=1 as lanczos_tests::bf_nodes.
    let offset = m.data.slater_offset();
    m.parameters.fill(0.);
    m.parameters[0] = 1.;
    for k in 0..4 {
        m.parameters[2 * (offset + 5 * k)] = 1.;
    }
    assert!(mvmc_core::lanczos::canonical_backflow(&m.data));
    validate(&m, config).unwrap();
    m
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_backflow_counts_nodal_rebuilds_across_windows() {
    for (walkers, windows) in [(25, 4), (33, 3)] {
        let config = OptConfig {
            walkers: Some(walkers),
            nsteps: windows,
            warmup: Some(0),
            interval: Some(0),
            seed: Some(79),
            ..Default::default()
        };
        let count = walkers * windows;
        let m = model(&config, count);
        let energy = Operators::prepare(&m).unwrap().rows() * m.lanes();
        let stats = energy + 4 + lanczos::OUTPUT;
        let [root, peer] = partition::devices(&config).unwrap();
        for rank in 0..2 {
            let pos = partition_range(walkers, 2, rank).start + 2;
            let ordinal = walkers + pos;
            // Two doublons on 0 and 3 permit no hops. In window 1 move
            // the second doublon to site 1, making 1 -> 2 a singular hop.
            let mut rows = vec![[0i32, 3, 0, 3]; count];
            rows[ordinal] = [0, 1, 0, 1];
            let measure = |gpu: &mut CudaEngine, worker: &Worker, link: DeviceExchange| {
                with_raw_exec(gpu, "split.bf.reject", |exec| {
                    let ele = exec.ptr(&worker.live.resident.sampler.ele)?;
                    let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                    for (t, window) in rows.chunks_exact(walkers).enumerate() {
                        // SAFETY: four electron labels per walker. The
                        // Lanczos boundary refreshes both states.
                        unsafe { exec.upload(ele, window.as_flattened())? };
                        // BackFlow needs occupations before factorization.
                        worker.live.counts(exec, &module)?;
                        worker.shard.enqueue(exec, &worker.live, t)?;
                    }
                    worker.shard.pool_support(exec, link)?;
                    worker.shard.download(exec)
                })
                .unwrap()
            };
            let [left, right] = DeviceExchange::pair();
            let mut engine = CudaEngine::open(root).unwrap();
            let a = Worker::new(&mut engine, m.clone(), &config, 0, walkers).unwrap();
            std::thread::scope(|scope| {
                let other = scope.spawn(|| {
                    let mut gpu = CudaEngine::open(peer).unwrap();
                    let b = Worker::new(&mut gpu, m.clone(), &config, 1, walkers).unwrap();
                    measure(&mut gpu, &b, right)
                });
                let mut values = measure(&mut engine, &a, left);
                let result = a.shard.combine(&mut values, &other.join().unwrap());
                assert_eq!(
                    &values[stats..stats + 4],
                    &[count as f64, 1., ordinal as f64, 1.]
                );
                assert_eq!(values[stats + 8] as usize, count - 1);
                assert_eq!(values[energy + 1] as usize, count - 1);
                if count == 100 {
                    result.unwrap();
                } else {
                    let err = result.unwrap_err();
                    assert!(
                        err.contains("BackFlow Lanczos rejected 1/99 samples (>1%)"),
                        "{err}"
                    );
                }
            });
        }
    }
}
