//! Independent C 1.5.0 canonical pilot, coefficient and final streams.
use tenferro_ext::raw_exec::{raw_exec_counters, with_raw_exec, Arg};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

const SOURCE: &str = concat!(
    include_str!("stabilized_chain.cuh"),
    "\n",
    include_str!("stabilized_replay.cu")
);
const SAMPLES: usize = 512;

fn weights() -> Vec<f64> {
    let mut table = vec![f64::NAN; 3 * 256];
    for row in include_str!("../../../tests/fixtures/stabilized_809/real2_log_weights.txt").lines()
    {
        let mut fields = row.split_whitespace();
        let phase: usize = fields.next().unwrap().parse().unwrap();
        let mask: usize = fields.next().unwrap().parse().unwrap();
        assert_eq!(((mask & 15).count_ones(), (mask >> 4).count_ones()), (2, 2));
        let slot = &mut table[phase * 256 + mask];
        assert!(slot.is_nan());
        *slot = fields.next().unwrap().parse().unwrap();
    }
    table
}

#[test]
fn c_log_weights_cover_every_balanced_configuration() {
    for t in weights().as_chunks::<256>().0 {
        assert_eq!(t.iter().filter(|v| v.is_finite()).count(), 36);
    }
}

#[test]
#[ignore = "CUDA, replay full C SplitMix streams with C endpoint log weights"]
fn stabilized_canonical_chains_replay_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let weights = weights();
    let expected = include_str!("../../../tests/fixtures/stabilized_809/state.txt")
        .split_whitespace()
        .map(|s| s.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), 3 * SAMPLES);
    let (input, output) = with_raw_exec(&mut engine, "stabilized.prepare", |exec| {
        let input = exec.alloc_f64(weights.len())?;
        let output = exec.alloc_bytes(3 * SAMPLES * 8)?;
        // SAFETY: upload covers the exact allocation.
        unsafe {
            exec.upload(exec.ptr(&input)?, &weights)?;
        }
        super::load_module(exec, SOURCE, &["replay_stabilized"])?;
        Ok((input, output))
    })
    .unwrap();
    let before = raw_exec_counters();
    let start = std::time::Instant::now();
    with_raw_exec(&mut engine, "stabilized.replay", |exec| {
        let module = super::load_module(exec, SOURCE, &["replay_stabilized"])?;
        // SAFETY: one thread reads three 256-entry tables and writes 512 triples.
        unsafe {
            exec.launch(
                module.function("replay_stabilized")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&input)?), Arg::P(exec.ptr(&output)?)],
            )
        }
    })
    .unwrap();
    let traffic = raw_exec_counters() - before;
    println!("2688 transitions {:?}, {traffic:?}", start.elapsed());
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (0, 0, 1)
    );
    let mut actual = vec![0u64; 3 * SAMPLES];
    with_raw_exec(&mut engine, "stabilized.results", |exec| {
        // SAFETY: one triple per sample.
        unsafe { exec.download(&mut actual, exec.ptr(&output)?) }
    })
    .unwrap();
    for (i, (a, b)) in actual
        .as_chunks::<3>()
        .0
        .iter()
        .zip(expected.as_chunks::<3>().0)
        .enumerate()
    {
        assert_eq!(a, b, "occupation, state and draws at sample {i}");
    }
}
