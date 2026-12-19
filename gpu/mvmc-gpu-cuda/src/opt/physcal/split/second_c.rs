//! Replay the projected and pure-spin C 1.5.0 configurations in their saved order.
use super::*;
use crate::numerical_comparison::{assert_close, assert_numeric_text};
use crate::opt::physcal::lanczos_tests::second::{fixture, moment, samples};
use crate::opt::scope_tests::edited_from;
use std::fs;

const WALKERS: usize = 8;

fn measure(
    gpu: &mut CudaEngine,
    worker: &Worker,
    labels: &[i32],
    endpoint: DeviceExchange,
) -> Vec<f64> {
    with_raw_exec(gpu, "split.second.c", |exec| {
        let ele = exec.ptr(&worker.live.resident.sampler.ele)?;
        for (window, rows) in labels.as_chunks::<{ 4 * WALKERS }>().0.iter().enumerate() {
            // SAFETY: four electron labels per walker. Each observation
            // rebuilds all projection planes before computing H, H² and H³.
            unsafe { exec.upload(ele, rows)? };
            worker.shard.enqueue(exec, &worker.live, window)?;
        }
        worker.shard.pool_support(exec, endpoint)?;
        worker.shard.download(exec)
    })
    .unwrap()
}

#[test]
#[ignore = "requires two matching CUDA devices for projected C second-step samples"]
fn two_gpu_lanczos_second_replays_projected_c_bin() {
    replay("projected", 32, true, 4);
}

#[test]
#[ignore = "requires two matching CUDA devices for pure-spin C second-step samples"]
fn two_gpu_lanczos_second_replays_spin_c_bins() {
    replay("spin", 64, false, 1);
    replay("spin_complex", 64, true, 1);
}

fn replay(case: &str, windows: usize, complex: bool, nq: usize) {
    let root = fixture(case);
    let labels = samples(&root, WALKERS * windows);
    let path = edited_from(
        &root.join("namelist.def"),
        &format!("split-second-c-{case}"),
        &[],
    );
    pl_records::controls(&path, "NSplitSize", 2);
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: windows,
        warmup: Some(0),
        interval: Some(0),
        seed: Some(79),
        ..Default::default()
    };
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(&path).unwrap(),
        &config,
        true,
        Some(&path.with_file_name("zqp_opt.dat")),
        true,
    )
    .unwrap();
    assert_eq!(model.complex, complex);
    assert_eq!(model.nq, nq);
    validate(&model, &config).unwrap();
    let [root_id, peer] = partition::devices(&config).unwrap();
    let mut gpu = CudaEngine::open(root_id).unwrap();
    let mut worker = Worker::new(&mut gpu, model.clone(), &config, 0, WALKERS).unwrap();
    let [left, right] = DeviceExchange::pair();
    let (mut values, other) = std::thread::scope(|scope| {
        let remote = scope.spawn(|| {
            let mut device = CudaEngine::open(peer).unwrap();
            let shard = Worker::new(&mut device, model.clone(), &config, 1, WALKERS).unwrap();
            measure(&mut device, &shard, &labels, right)
        });
        let local = measure(&mut gpu, &worker, &labels, left);
        (local, remote.join().unwrap())
    });
    worker.shard.combine(&mut values, &other).unwrap();
    let out = path.with_file_name("output");
    fs::create_dir(&out).unwrap();
    worker
        .shard
        .write(&worker.live, &values, 0, &out, false)
        .unwrap();

    // Each support block spans multiple windows and both devices.
    // Use the same #809 bounds as the single-GPU C replay for the sixth
    // degree Gram entries and the conditioned 3x3 solve.
    let read = |dir: &Path, suffix: &str| {
        fs::read_to_string(dir.join(format!("zvo_{suffix}_001.dat"))).unwrap()
    };
    let reference = root.join("expected");
    let (shift, actual) = moment(&read(&out, "ls2_moment"));
    let (basis, expected) = moment(&read(&reference, "ls2_moment"));
    assert_close(shift, basis, 1e-13, 1e-12, "pooled basis shift");
    assert_numeric_text(&actual, &expected, 2e-12, 2e-12, &[], "centered Gram");
    for (suffix, bound, exact) in [
        ("out", 1e-12, &[][..]),
        ("ls_support", 2e-12, &[0, 1][..]),
        ("ls2_out", 2e-11, &[12][..]),
    ] {
        assert_numeric_text(
            &read(&out, suffix),
            &read(&reference, suffix),
            bound,
            bound,
            exact,
            suffix,
        );
    }
    if case == "spin" {
        worker.live.model.data.modpara.lanczos_support_mode = 0;
        let strict = path.with_file_name("strict");
        fs::create_dir(&strict).unwrap();
        let error = worker
            .shard
            .write(&worker.live, &values, 0, &strict, false)
            .unwrap_err();
        assert!(error.contains("power-Lanczos support mismatch"), "{error}");
        super::tests::strict_files(&strict, &["ls2_out", "ls2_moment"]);
        assert_numeric_text(
            &read(&strict, "ls_support"),
            &fs::read_to_string(reference.join("strict_support.dat")).unwrap(),
            2e-12,
            2e-12,
            &[0, 1],
            "spin strict support",
        );
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
