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

const MEASUREMENT: &str = concat!(
    include_str!("pfaffian_panel.cuh"),
    "\n",
    include_str!("resident_complex.cuh"),
    "\n",
    include_str!("stabilized_chain.cuh"),
    "\n",
    include_str!("stabilized_replay.cu"),
    "\n",
    include_str!("stabilized_moments.cuh"),
    "\n",
    include_str!("stabilized_measure.cu")
);

struct Case {
    name: &'static str,
    d: usize,
    input: Vec<f64>,
    expected: Vec<f64>,
    trace: Vec<u64>,
}

impl Case {
    fn new(name: &'static str, d: usize, moments: &str, report: &str, state: &str) -> Self {
        assert!((2..=3).contains(&d));
        // Three complex coefficient slots, then four (phase, log_abs)
        // triples per configuration. Poison unused states and powers.
        let mut input = vec![f64::NAN; 6 + 256 * 12];
        let mut rows = moments.lines();
        for key in 0usize..256 {
            if ((key & 15).count_ones(), (key >> 4).count_ones()) != (2, 2) {
                continue;
            }
            let mut fields = rows.next().unwrap().split_whitespace();
            assert_eq!(fields.next(), Some("amplitude"));
            assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), key);
            let start = 6 + 12 * key;
            for x in &mut input[start..start + 3 * (d + 1)] {
                *x = fields.next().unwrap().parse().unwrap();
            }
            assert!(fields.next().is_none());
        }
        let mut read = |tag: &str| {
            let mut fields = rows.next().unwrap().split_whitespace();
            assert_eq!(fields.next(), Some(tag));
            fields
                .map(|x| x.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let mut expected = read("scales");
        assert_eq!(expected.len(), d + 1);
        expected.resize(4, 0.);
        input[..2 * d].copy_from_slice(&read("coeff"));
        let summary = report
            .lines()
            .find(|s| !s.starts_with('#'))
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        expected.extend([summary[0], summary[4], summary[2], summary[5]]);
        for _ in 0..d * (d + 1) / 2 {
            let entry = read("moment");
            assert_eq!(entry.len(), 8);
            expected.extend(entry);
        }
        assert!(rows.next().is_none());
        let trace = state
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(trace.len(), 3 * SAMPLES);
        Self {
            name,
            d,
            input,
            expected,
            trace,
        }
    }
}

fn cases() -> [Case; 5] {
    macro_rules! case {
        ($name:literal, $d:literal, $dir:literal, $state:literal) => {
            Case::new(
                $name,
                $d,
                include_str!(concat!(
                    "../../../tests/fixtures/stabilized_809/",
                    $name,
                    ".moments"
                )),
                include_str!(concat!(
                    "../../../tests/fixtures/stabilized_",
                    $dir,
                    "/",
                    $name,
                    ".dat"
                )),
                include_str!(concat!(
                    "../../../tests/fixtures/stabilized_",
                    $dir,
                    "/",
                    $state
                )),
            )
        };
    }
    [
        case!("real2", 3, "809", "state.txt"),
        case!("complex1", 2, "809", "complex1.state"),
        case!("complex2", 3, "809", "complex2.state"),
        case!("projection-high", 3, "range_817", "projection-high.state"),
        case!("projection-low", 3, "range_817", "projection-low.state"),
    ]
}

#[test]
fn c_power_tables_cover_both_exponent_tails() {
    let [_, _, _, high, low] = cases();
    let logs = |c: &Case| {
        c.input[6..]
            .as_chunks::<12>()
            .0
            .iter()
            .map(|v| v[2])
            .collect::<Vec<_>>()
    };
    assert!(logs(&high).iter().any(|&x| x > f64::MAX.ln()));
    assert!(logs(&low).iter().any(|&x| x < f64::from_bits(1).ln()));
}

#[test]
#[ignore = "CUDA, scaled canonical Power-Lanczos moments and final chain"]
fn stabilized_moments_match_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in cases() {
        let overall = std::time::Instant::now();
        let initial_traffic = raw_exec_counters();
        let (input, trace, output) = with_raw_exec(&mut engine, "stabilized.prepare", |exec| {
            let input = exec.alloc_f64(case.input.len())?;
            // SAFETY: the exact input length is allocated above.
            unsafe {
                exec.upload(exec.ptr(&input)?, &case.input)?;
            }
            super::load_module(exec, MEASUREMENT, &["measure_stabilized"])?;
            Ok((
                input,
                exec.alloc_bytes(3 * SAMPLES * 8)?,
                exec.alloc_f64(case.expected.len())?,
            ))
        })
        .unwrap();
        for pass in 0..2 {
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            with_raw_exec(&mut engine, "stabilized.measure", |exec| {
                let module = super::load_module(exec, MEASUREMENT, &["measure_stabilized"])?;
                // SAFETY: one lane per occupation key. The driver writes 512
                // triples, four scales, two complex results and four complex
                // entries per packed pair. Case::new checks each length.
                unsafe {
                    exec.launch(
                        module.function("measure_stabilized")?,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::I(case.d as i32),
                            Arg::P(exec.ptr(&input)?),
                            Arg::P(exec.ptr(&trace)?),
                            Arg::P(exec.ptr(&output)?),
                        ],
                    )
                }
            })
            .unwrap();
            let traffic = raw_exec_counters() - before;
            println!("{} {:?}, {traffic:?}", case.name, start.elapsed());
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 0, 1)
            );
            let mut actual_trace = vec![0u64; case.trace.len()];
            let mut actual = vec![0f64; case.expected.len()];
            with_raw_exec(&mut engine, "stabilized.results", |exec| {
                // SAFETY: exact sizes allocated in stabilized.prepare.
                unsafe {
                    exec.download(&mut actual_trace, exec.ptr(&trace)?)?;
                    exec.download(&mut actual, exec.ptr(&output)?)
                }
            })
            .unwrap();
            if pass == 0 {
                println!(
                    "{} with preparation and retrieval {:?}, {:?}",
                    case.name,
                    overall.elapsed(),
                    raw_exec_counters() - initial_traffic
                );
            }
            for (i, (a, b)) in actual_trace
                .as_chunks::<3>()
                .0
                .iter()
                .zip(case.trace.as_chunks::<3>().0)
                .enumerate()
            {
                assert_eq!(a, b, "{} sample {i}", case.name);
            }
            let mut delta = [0f64; 3];
            for (i, (&a, &b)) in actual.iter().zip(&case.expected).enumerate() {
                let group = if i < 4 {
                    0
                } else if i < 8 {
                    1
                } else {
                    2
                };
                delta[group] = delta[group].max((a - b).abs());
                // C 1.5 stabilized fixture policy. Moment entries sum 256
                // rounded complex products with logs up to +/-834.
                assert!(
                    (a - b).abs() <= 2e-12 + 2e-13 * b.abs(),
                    "{} entry {i}: {a} vs {b}",
                    case.name
                );
            }
            println!(
                "{} max absolute errors (scales, energy/variance, moments) {delta:?}",
                case.name
            );
        }
    }
}
