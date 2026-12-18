//! The C FSZ rejection limit applies to checked samples in the entire bin.
use super::*;
use crate::opt::physcal::lanczos_tests::fsz_singular;
use std::fs;

const WALKERS: usize = 25;
const WINDOWS: usize = 4;
type Samples = [[[i32; 2]; WALKERS]; WINDOWS];

// In this two-plane model [2,4] permits no transfer. [1,4] has a singular
// initial plane and is skipped, while [0,4] reaches that plane through an
// allowed 0 -> 1 hop and fails the intermediate rebuild check.
fn model(complex: bool, config: &OptConfig) -> Model {
    let path = fsz_singular::input_path(complex);
    let controls = path.with_file_name("modpara_fixed.def");
    let raw = fs::read_to_string(&controls)
        .unwrap()
        .replace("NSplitSize     1", "NSplitSize 2")
        .replace("NVMCSample     64", "NVMCSample 100");
    fs::write(controls, raw).unwrap();
    let mut params = String::from("0 0 0\n0 0 0\n-1 0 0\n");
    for i in 0..28 {
        params.push_str(match i {
            9 => "0 0 0\n",
            15 if complex => "0 1 0\n",
            _ => "1 0 0\n",
        });
    }
    let restart = path.with_file_name("zqp_opt.dat");
    fs::write(&restart, params).unwrap();
    let m = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        config,
        true,
        Some(&restart),
        true,
    )
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert!(m.fsz && m.complex == complex);
    assert_eq!(m.data.modpara.nsplit_size, 2);
    assert_eq!(validate(&m, config).unwrap(), WALKERS);
    m
}

fn measure_bin(
    engine: &mut CudaEngine,
    worker: &Worker,
    link: DeviceExchange,
    samples: &Samples,
) -> Vec<f64> {
    with_raw_exec(engine, "split.fsz.reject", |exec| {
        let ele = exec.ptr(&worker.live.resident.sampler.ele)?;
        for (t, rows) in samples.iter().enumerate() {
            // SAFETY: each window contains two spin-site labels per walker.
            // The shared Lanczos boundary rebuilds both live and detached states.
            unsafe { exec.upload(ele, rows.as_flattened())? };
            worker.shard.enqueue(exec, &worker.live, t)?;
        }
        worker.shard.pool_support(exec, link)?;
        worker.shard.download(exec)
    })
    .unwrap()
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_fsz_rejection_uses_global_counts_and_ordinals() {
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: WINDOWS,
        warmup: Some(0),
        interval: Some(0),
        seed: Some(79),
        ..Default::default()
    };
    let [root, peer] = partition::devices(&config).unwrap();
    for complex in [false, true] {
        let m = model(complex, &config);
        let energy = Operators::prepare(&m).unwrap().rows() * m.lanes();
        let stats = energy + 4 + lanczos::OUTPUT;
        for rank in 0..2 {
            let owned = partition_range(WALKERS, 2, rank);
            // All rows of one rank are skipped before the checked count.
            let mut rows = [[[2, 4]; WALKERS]; WINDOWS];
            for window in &mut rows {
                window[owned.clone()].fill([1, 4]);
            }
            let run = |rows: &Samples, inject: bool| {
                let [left, right] = DeviceExchange::pair();
                let mut engine = CudaEngine::open(root).unwrap();
                let mut a = Worker::new(&mut engine, m.clone(), &config, 0, WALKERS).unwrap();
                let local = owned.len() + 2;
                if inject && rank == 0 {
                    a.shard.inject_nonfinite(local);
                }
                std::thread::scope(|scope| {
                    let other = scope.spawn(|| {
                        let mut gpu = CudaEngine::open(peer).unwrap();
                        let mut b = Worker::new(&mut gpu, m.clone(), &config, 1, WALKERS).unwrap();
                        if inject && rank == 1 {
                            b.shard.inject_nonfinite(local);
                        }
                        measure_bin(&mut gpu, &b, right, rows)
                    });
                    let mut values = measure_bin(&mut engine, &a, left, rows);
                    let result = a.shard.combine(&mut values, &other.join().unwrap());
                    (values, result)
                })
            };
            let (values, result) = run(&rows, false);
            result.unwrap();
            let count = WINDOWS * (WALKERS - owned.len());
            assert_eq!(values[stats] as usize, count);
            assert_eq!(values[stats + 8] as usize, count);

            // Inject a non-finite local vector in the second window. One
            // rejection exceeds 1% on its shard but exactly meets it globally.
            let mut rows = [[[2, 4]; WALKERS]; WINDOWS];
            let (values, result) = run(&rows, true);
            result.unwrap();
            let ordinal = WALKERS + owned.start + 2;
            assert_eq!(&values[stats..stats + 4], &[100., 1., ordinal as f64, 0.]);
            assert_eq!(values[stats + 8] as usize, 99);
            assert_eq!(values[energy + 1] as usize, 99);

            // A skipped row removes one checked sample but no rejection.
            rows[0][0] = [1, 4];
            let (_, result) = run(&rows, true);
            let err = result.unwrap_err();
            assert!(
                err.contains("FSZ Lanczos rejected 1/99 samples (>1%)"),
                "{err}"
            );

            // Force a rebuild failure on the opposite rank, earlier than
            // the injected nonfinite. Keep both reasons in global order.
            let first = partition_range(WALKERS, 2, 1 - rank).start;
            rows[0][0] = [2, 4];
            rows[0][first] = [0, 4];
            let (values, result) = run(&rows, true);
            let err = result.unwrap_err();
            assert!(
                err.contains("FSZ Lanczos rejected 2/100 samples (>1%)"),
                "{err}"
            );
            assert_eq!(
                &values[stats..stats + 6],
                &[100., 2., first as f64, 1., ordinal as f64, 0.]
            );
        }
    }
}
