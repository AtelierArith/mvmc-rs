//! Multiple windows per bin, two consecutive bins, odd walker and plane counts.
use super::*;
use crate::interval::IntervalResults;
use crate::opt::{
    complex_tests::download,
    dh_tests::{arrays, replay, replay_with, tape, Cpu},
    localspin_tests::assert_local_spins,
    physcal::lanczos_tests::corrected::four_electron_input,
    rbm_tests,
    scope_tests::with_spinjastrow,
    tests::close,
};
use std::fs;

pub(super) mod complex;
mod corrected;
mod one_plane;
mod pl;
pub(super) use pl::{complex_lanczos_input, lanczos_input};
mod weighted;

const WALKERS: usize = 5;
const WINDOWS: usize = 3;
const WARMUP: usize = 17;
const INTERVAL: usize = 7;

pub(super) struct Bin {
    pub(super) values: Vec<f64>,
    pub(super) snapshot: IntervalResults,
    pub(super) accepts: Vec<i32>,
    theta: Vec<f64>,
}

pub(super) fn checkpoint(engine: &mut CudaEngine, state: &mut State, values: Vec<f64>) -> Bin {
    Bin {
        values,
        snapshot: state.resident.snapshot(engine).unwrap(),
        // The resident API reports the final interval of the bin.
        accepts: state.resident.accepted(engine).unwrap(),
        theta: if state.model.nrbm > 0 {
            rbm_tests::device_theta(engine, state)
        } else {
            Vec::new()
        },
    }
}

pub(super) fn next_words(engine: &mut CudaEngine, state: &mut State) -> Vec<u32> {
    with_raw_exec(engine, "test.split.windows.next", |exec| {
        let mut words = exec.alloc_bytes(16 * 4)?;
        state.resident.rng.fill_u32(exec, &mut words, 16)?;
        download(exec, &words, 16)
    })
    .unwrap()
}

// Keep the single-device proposal and measurement implementations independent
// of partition::advance and of the split worker's detached sample ranges.
fn single(
    engine: &mut CudaEngine,
    model: Model,
    config: &OptConfig,
    tapes: [Option<&[u32]>; 2],
) -> (Vec<Bin>, Vec<u32>) {
    let operators = Operators::prepare(&model).unwrap();
    assert!(operators.n_one > 0 && operators.n_two > 0 && operators.n_ex > 0);
    let mut state = State::prepare_with_derivatives(engine, model, config, false).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(engine).unwrap();
    let measure =
        Measurement::prepare_output(engine, operators, &state, Output::IndexedBin).unwrap();
    let rbm = state.model.nrbm > 0;
    let local = state.model.localspins.contains(&1);
    let projected = state.model.projected_path != 0;
    let width = packet_width(&state.model);
    assert_eq!(state.resident.tape().1, width);
    let weighted = state.buffers.reweight.is_some();
    let mut complex = state
        .model
        .complex
        .then(|| complex::Reference::new(&state.model));
    let mut reference = (!state.model.complex
        && (state.model.nq == 1
            || weighted
            || rbm
            || local
            || projected
            || state.model.n2 + state.model.n4 > 0))
        .then(|| Cpu::new(&state.model, &state.model.parameters));
    let mut powers = (measure.lanczos.is_some() && !state.model.complex)
        .then(|| Cpu::new(&state.model, &state.model.parameters));
    let mut flips = 0;
    let mut bins = Vec::new();
    for (bin, mut supplied) in tapes.into_iter().enumerate() {
        let mut moments = vec![
            0.;
            lanczos::OUTPUT
                + usize::from(weighted) * lanczos::WEIGHTED_OUTPUT
                + usize::from(state.model.complex) * lanczos::COMPLEX_OUTPUT
        ];
        let mut qgq =
            vec![0.; super::super::corrected::output_size(&state, &measure.operators).unwrap()];
        let mut expected = vec![0.; measure.operators.rows() * state.model.lanes() + 1];
        let mut polarization = [0.; 4];
        let mut total = 0.;
        let initial = if !weighted
            && state.model.n2 + state.model.n4 > 0
            && !rbm
            && !local
            && !projected
            && reference.is_some()
            && supplied.is_some()
        {
            Some(state.resident.snapshot(engine).unwrap().ele)
        } else {
            None
        };
        let tape = supplied;
        with_raw_exec(engine, "test.windows.clear", |exec| {
            // SAFETY: reset the full packed aggregate before the first sample.
            unsafe { exec.zero_bytes(exec.ptr(&measure.means)?, measure.means.byte_len()) }
        })
        .unwrap();
        for window in 0..config.nsteps {
            let warmup = if bin == 0 && window == 0 { WARMUP } else { 0 };
            for hops in [warmup, INTERVAL].into_iter().filter(|&n| n != 0) {
                let live = &mut state.resident;
                live.sampler.total_hops = hops;
                let start =
                    (rbm || local || state.model.nq == 1 || complex.is_some() || powers.is_some())
                        .then(|| live.snapshot(engine).unwrap().ele);
                if let Some(words) = supplied {
                    let (head, tail) = words.split_at(width * WALKERS * hops);
                    live.advance_with_tape(engine, head).unwrap();
                    supplied = Some(tail);
                } else {
                    live.advance(engine).unwrap();
                }
                if let (Some(start), Some(cpu)) = (&start, &mut complex) {
                    cpu.replay(engine, &mut state, start, hops);
                } else if let (Some(start), Some(cpu)) = (&start, &mut powers) {
                    pl::replay_interval(engine, &mut state, start, hops, cpu);
                } else if let (Some(start), Some(cpu)) = (start, &mut reference) {
                    // Both the generated and supplied packets fit in a single fill.
                    let words = with_raw_exec(engine, "split.window.tape", |exec| {
                        download::<u32>(exec, live.tape().0, width * WALKERS * hops)
                    })
                    .unwrap();
                    if local || state.model.nq == 1 {
                        assert_local_spins(&state.model, &start);
                        let (labels, accepted, margin) =
                            replay_local(cpu, &state.model, &start, &words, hops);
                        assert_eq!(live.snapshot(engine).unwrap().ele, labels);
                        assert_eq!(live.accepted(engine).unwrap(), accepted);
                        assert!(margin > 1e-8, "decision margin {margin}");
                        assert_local_spins(&state.model, &labels);
                        continue;
                    }
                    let expected =
                        rbm_tests::replay(cpu, &state.model, &start, &words, WALKERS, hops);
                    assert_eq!(live.snapshot(engine).unwrap().ele, expected.cfg);
                    assert_eq!(live.accepted(engine).unwrap(), expected.accepted);
                    assert!(
                        expected.margin > 1e-8,
                        "RBM decision margin {}",
                        expected.margin
                    );
                    flips += expected.flips;
                    let m = &state.model;
                    rbm_tests::assert_theta_close(
                        "CPU replay",
                        m,
                        &m.parameters[m.nproj..m.nproj + m.nrbm],
                        &rbm_tests::device_theta(engine, &state),
                        &expected.theta,
                        &rbm_tests::accepted_moves(&expected.accepted),
                    );
                }
            }
            if powers.is_some()
                || reference.is_some()
                || complex.is_some()
                || measure.twist.is_some()
            {
                let current = state.resident.snapshot(engine).unwrap();
                assert_sector(&state.model, &current.ele);
                let weights = if !weighted {
                    [1. / WALKERS as f64; WALKERS]
                } else if let Some(cpu) = &mut complex {
                    cpu.sample_weights(&current)
                } else {
                    weighted::sample_weights(reference.as_mut().unwrap(), &current)
                };
                total += weights.iter().sum::<f64>();
                // Ordinary unweighted measurements store window means, whereas
                // unit-weight Lanczos rows contribute raw sums to a single fit.
                let ls_weights = weighted.then_some(&weights);
                if let Some(cpu) = &powers {
                    pl::accumulate(cpu, &current.ele, window, ls_weights, &mut moments);
                    corrected::accumulate(cpu, &current.ele, ls_weights, &mut qgq);
                }
                if let Some(cpu) = &mut complex {
                    cpu.accumulate(&state.model, &current.ele, &weights, &mut expected);
                    if measure.lanczos.is_some() {
                        pl::accumulate_complex(
                            &cpu.cpu,
                            &current.ele,
                            window,
                            ls_weights,
                            &mut moments,
                        );
                        corrected::accumulate_complex(&cpu.cpu, &current.ele, ls_weights, &mut qgq);
                    }
                }
                if let Some(cpu) = &mut reference {
                    accumulate_cpu(cpu, &current.ele, &weights, &mut expected);
                }
                if measure.twist.is_some() {
                    accumulate_twist(&current.ele, &weights, &mut polarization);
                }
            }
            with_raw_exec(engine, "test.windows.observe", |exec| {
                measure.observe(exec, &state, window)
            })
            .unwrap();
        }
        assert!(supplied.is_none_or(<[u32]>::is_empty));
        let mut values = vec![0.; measure.output_len];
        with_raw_exec(engine, "test.windows.download", |exec| {
            measure.download_measurement(exec, &state, &mut values)
        })
        .unwrap();
        if measure.lanczos.is_some() {
            let (raw, green) = values[measure.lanczos_offset..].split_at(moments.len());
            pl::check(raw, &moments, state.model.complex);
            close("CPU QGQ", green, &qgq, 5e-11, 5e-11);
        }
        let weight = values[expected.len()];
        if complex.is_some() {
            // Compare both lanes and mean |E|² before bin normalization.
            close(
                "complex CPU bin",
                &values[..expected.len()],
                &expected,
                1e-12,
                1e-12,
            );
            assert!(expected[1].abs() > 1e-8);
            assert!(expected[3..].iter().step_by(2).any(|v| v.abs() > 1e-8));
        }
        if weighted {
            // Detached GPU vs CPU refactor of the signed overlap in exp(2 Δlog).
            close("CPU bin weight", &[weight], &[total], 1e-12, 1e-12);
        } else {
            assert!((weight - config.nsteps as f64).abs() <= f64::EPSILON);
        }
        if measure.twist.is_some() {
            // As in resident_twist_repeats_without_sampling_transfers, allow
            // the CPU/CUDA trigonometric and short-sum rounding differences.
            close(
                "CPU polarization",
                &values[measure.twist_offset..],
                &polarization,
                5e-14,
                5e-14,
            );
        }
        let sample = checkpoint(engine, &mut state, values);
        if let Some(cpu) = &mut reference {
            // CPU full refactors vs incremental GPU factors and short sums of
            // five walkers, with the same bounds as the detached measurement.
            close(
                "CPU E, Green families and E²",
                &sample.values[..expected.len()],
                &expected,
                1e-12,
                1e-12,
            );
            if let (Some(start), Some(words)) = (initial, tape) {
                let hops = words.len() / (5 * WALKERS);
                let (labels, _, _) = replay(cpu, &state.model, &start, words, WALKERS, hops);
                assert_eq!(labels, sample.snapshot.ele, "CPU replay for bin {bin}");
            }
        }
        bins.push(sample);
    }
    if rbm {
        assert!(flips > 0, "RBM must affect Metropolis decisions");
    }
    if let Some(cpu) = complex {
        if state.model.nq == 1 {
            // A single projection weight cancels in every ratio.
            assert_eq!(cpu.flips, 0);
        } else {
            assert!(
                cpu.flips > 0,
                "imaginary projection weights must affect decisions"
            );
        }
    }
    (bins, next_words(engine, &mut state))
}

pub(super) fn split(
    engine: &mut CudaEngine,
    worker: &mut Worker,
    endpoints: [DeviceExchange; 2],
    tapes: [Option<&[u32]>; 2],
) -> (Vec<Bin>, Vec<u32>) {
    let mut bins = Vec::new();
    for (bin, endpoint) in endpoints.into_iter().enumerate() {
        let values = worker
            .bin_with_tape(engine, endpoint, bin, tapes[bin])
            .unwrap();
        bins.push(checkpoint(engine, &mut worker.live, values));
    }
    (bins, next_words(engine, &mut worker.live))
}

fn compare(path: &Path, spin: bool, supplied: bool, opttrans: bool) {
    compare_bins(path, spin, supplied, opttrans);
}

fn compare_bins(path: &Path, spin: bool, supplied: bool, opttrans: bool) -> (Vec<Bin>, Vec<u32>) {
    compare_windows(path, spin, supplied, opttrans, WINDOWS)
}

fn compare_windows(
    path: &Path,
    spin: bool,
    supplied: bool,
    opttrans: bool,
    windows: usize,
) -> (Vec<Bin>, Vec<u32>) {
    compare_planes(path, spin, supplied, if opttrans { 9 } else { 3 }, windows)
}

fn compare_planes(
    path: &Path,
    spin: bool,
    supplied: bool,
    planes: usize,
    windows: usize,
) -> (Vec<Bin>, Vec<u32>) {
    let config = OptConfig {
        walkers: Some(WALKERS),
        nsteps: windows,
        warmup: Some(WARMUP),
        interval: Some(INTERVAL),
        seed: Some(79),
        ..Default::default()
    };
    let restart = path.with_file_name("zqp_opt.dat");
    if spin {
        // Insert two SpinJastrow triples between the one Gutzwiller and Slater.
        let text = fs::read_to_string(&restart).unwrap();
        let mut fields: Vec<_> = text.split_whitespace().collect();
        fields.splice(9..9, ["0.125", "0", "0", "-0.0625", "0", "0"]);
        fs::write(&restart, fields.join(" ") + "\n").unwrap();
    }
    let model = Model::prepare_for_execution(
        mvmc_core::ExpertInput::parse_namelist(path).unwrap(),
        &config,
        true,
        Some(&restart),
        true,
    )
    .unwrap();
    assert_eq!(model.nq, planes);
    let opttrans = planes == 9;
    if opttrans {
        check_opttrans(&model);
    }
    let mut cpu = (opttrans
        || (planes == 1 && !model.complex)
        || model.projected_path != 0
        || model.localspins.contains(&1)
        || model.n2 + model.n4 > 0)
        .then(|| Cpu::new(&model, &model.parameters));
    assert_eq!(model.nj != model.ncharge, spin);
    assert_eq!(validate(&model, &config).unwrap(), WALKERS);
    let weights = model.weights.clone();
    let lanes = model.lanes();
    let nq = model.nq;
    let width = packet_width(&model);
    let nwords = width * WALKERS * (WARMUP + 2 * windows * INTERVAL);
    // The existing deterministic generator emits five words per packet.
    let mut words = tape(1, nwords.div_ceil(5));
    words.truncate(nwords);
    let (a, b) = words.split_at(width * WALKERS * (WARMUP + windows * INTERVAL));
    let tapes = [supplied.then_some(a), supplied.then_some(b)];

    let [root, peer] = partition::devices(&config).unwrap();
    let mut engine = CudaEngine::open(root).unwrap();
    let (reference, rng) = single(&mut engine, model.clone(), &config, tapes);
    let mut worker = Worker::new(&mut engine, model.clone(), &config, 0, WALKERS).unwrap();
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let ((mut left, l_rng), (right, r_rng)) = std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            let mut gpu = CudaEngine::open(peer).unwrap();
            let mut worker = Worker::new(&mut gpu, model, &config, 1, WALKERS).unwrap();
            split(&mut gpu, &mut worker, [b, d], tapes)
        });
        let local = split(&mut engine, &mut worker, [a, c], tapes);
        (local, other.join().unwrap())
    });
    assert_eq!(l_rng, rng);
    assert_eq!(r_rng, rng);
    for ((root, peer), base) in left.iter_mut().zip(right).zip(reference) {
        worker
            .shard
            .combine(&mut root.values, &peer.values)
            .unwrap();
        // Small incremental vs detached factors, and a short sum
        // over two unequal sample slices. Same bound as the one-window case.
        close(
            "E, Greens, second moment, weight and spin",
            &root.values,
            &base.values,
            1e-12,
            1e-12,
        );
        let mut pf = vec![0.; WALKERS * weights.len()];
        for (rank, actual) in [&*root, &peer].into_iter().enumerate() {
            if worker.live.model.localspins.contains(&1) {
                assert_local_spins(&worker.live.model, &actual.snapshot.ele);
            }
            assert_sector(&worker.live.model, &actual.snapshot.ele);
            assert_eq!(actual.snapshot.ele, base.snapshot.ele);
            assert_eq!(actual.snapshot.aw, base.snapshot.aw);
            assert_eq!(actual.accepts, base.accepts);
            if !base.theta.is_empty() {
                // Dyadic inputs keep these four-site fields exactly representable.
                close(
                    "RBM hidden fields",
                    &actual.theta,
                    &base.theta,
                    f64::EPSILON,
                    f64::EPSILON,
                );
            }
            close(
                "log overlap",
                &actual.snapshot.logip,
                &base.snapshot.logip,
                1e-12,
                1e-12,
            );
            for walker in 0..WALKERS {
                for q in partition_range(nq, 2, rank) {
                    let k = (walker * nq + q) * lanes;
                    pf[k..k + lanes].copy_from_slice(&actual.snapshot.pf[k..k + lanes]);
                }
            }
        }
        close("owned Pfaffians", &pf, &base.snapshot.pf, 1e-12, 1e-12);
        if worker.live.model.complex {
            complex::check_overlap(&worker.live.model, &root.snapshot.ele, &pf);
            continue;
        }
        let signed = |p: &[f64]| {
            p.chunks_exact(weights.len())
                .map(|row| row.iter().zip(&weights).map(|(p, w)| p * w).sum::<f64>())
                .collect::<Vec<_>>()
        };
        if let Some(cpu) = &mut cpu {
            let expected: Vec<_> = root
                .snapshot
                .ele
                .chunks_exact(2 * worker.live.model.ne)
                .map(|row| {
                    let sites = row.iter().map(|&r| i64::from(r)).collect::<Vec<_>>();
                    cpu.factor(&sites)
                })
                .collect();
            // Full CPU refactor against the incrementally updated planes.
            close("CPU signed overlap", &signed(&pf), &expected, 1e-12, 1e-12);
        }
        close(
            "signed overlap",
            &signed(&pf),
            &signed(&base.snapshot.pf),
            1e-12,
            1e-12,
        );
    }
    (left, l_rng)
}

fn input(tag: &str, spin: bool) -> PathBuf {
    let path = four_electron_input(tag);
    let controls = path.with_file_name("modpara.def");
    let input = fs::read_to_string(&controls)
        .unwrap()
        .replace("NLanczosMode 2", "NLanczosMode 0")
        .replace("NDataQtySmp    1", "NDataQtySmp 2")
        .replace("NVMCSample      256", "NVMCSample 15")
        .replace("NMPTrans 4", "NMPTrans 3")
        .replace(
            "NExUpdatePath 1",
            if spin {
                "NExUpdatePath 1"
            } else {
                "NExUpdatePath 0"
            },
        );
    fs::write(controls, input).unwrap();
    let qp = path.with_file_name("qptransidx.def");
    let content = fs::read_to_string(&qp)
        .unwrap()
        .replace("NQPTrans          4", "NQPTrans 3");
    let lines: Vec<_> = content
        .lines()
        .filter(|line| line.split_whitespace().next() != Some("3"))
        .collect();
    fs::write(qp, lines.join("\n") + "\n").unwrap();
    path
}

fn run(spin: bool, supplied: bool) {
    let path = input(&format!("split-windows-{spin}-{supplied}"), spin);
    if spin {
        with_spinjastrow(&path, |file| compare(file, true, supplied, false));
    } else {
        compare(&path, false, supplied, false);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_three_windows_generated_xorwow() {
    run(false, false);
    run(true, false);
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_three_windows_supplied_tape() {
    run(false, true);
    run(true, true);
}

fn signed_input(tag: &str) -> PathBuf {
    let path = input(tag, false);
    let controls = path.with_file_name("modpara.def");
    let content = fs::read_to_string(&controls).unwrap();
    fs::write(controls, content.replace("NMPTrans 3", "NMPTrans -3")).unwrap();

    // Use antiperiodic translations in both tables. The second sector
    // crosses the device partition and the third is not a cyclic shift.
    let fixed = path.with_file_name("qptransidx.def");
    let table = fs::read_to_string(&fixed).unwrap();
    let signed: String = table
        .lines()
        .map(|row| {
            let fields: Vec<_> = row.split_whitespace().collect();
            match fields.as_slice() {
                [t, from, to, "1"]
                    if from.parse::<usize>().unwrap() > to.parse::<usize>().unwrap() =>
                {
                    format!("{t} {from} {to} -1\n")
                }
                _ => format!("{row}\n"),
            }
        })
        .collect();
    fs::write(fixed, signed).unwrap();
    path
}

fn opttrans_input(tag: &str) -> PathBuf {
    let path = signed_input(tag);
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/guide_809/projected/opttrans.def");
    let table = fs::read_to_string(source)
        .unwrap()
        .replace("1 3 0 1", "1 3 0 -1");
    fs::write(path.with_file_name("opttrans.def"), table).unwrap();
    let list = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{list}\nOptTrans opttrans.def\n")).unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let record = fs::read_to_string(&restart).unwrap();
    fs::write(
        restart,
        format!("{} 1 0 0 -0.21875 0 0 0.3125 0 0\n", record.trim_end()),
    )
    .unwrap();
    path
}

fn check_opttrans(model: &Model) {
    assert_eq!(model.nopt, 3);
    assert_eq!(
        mvmc_core::qp::translated_site(&model.data, 3, 1, 0, true),
        (0, -1)
    );
    assert_eq!(
        mvmc_core::qp::translated_site(&model.data, 3, 0, 1, true),
        (0, -1)
    );
    let expected: Vec<_> = [1., -0.21875, 0.3125]
        .into_iter()
        .flat_map(|w| [w, 0.5 * w, -0.25 * w])
        .collect();
    close(
        "sector-major weights",
        &model.weights,
        &expected,
        0.,
        f64::EPSILON,
    );
}

#[test]
fn two_gpu_opttrans_signed_planes_cpu() {
    let path = opttrans_input("split-windows-opttrans-cpu");
    let restart = path.with_file_name("zqp_opt.dat");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
    check_opttrans(&model);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_opttrans_three_windows_both_tapes() {
    let path = opttrans_input("split-windows-opttrans");
    for supplied in [false, true] {
        compare(&path, false, supplied, true);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_opttrans_indexed_bins_match_single_and_repeat() {
    let path = opttrans_input("split-windows-opttrans-indexed");
    check_indexed(&path, &[], true);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

fn check_indexed(path: &Path, correlations: &[f64], opttrans: bool) {
    check_records(path, correlations, opttrans, None);
}

fn check_records(path: &Path, correlations: &[f64], opttrans: bool, twist: Option<&[Bin]>) {
    let run = |dir: &str| {
        let out = path.with_file_name(dir);
        fs::create_dir(&out).unwrap();
        let config = PhysCalConfig {
            walkers: Some(WALKERS),
            seed: Some(79),
            warmup: Some(WARMUP),
            interval: Some(INTERVAL),
            opt_para: Some(path.with_file_name("zqp_opt.dat")),
            ..Default::default()
        };
        let input = mvmc_core::ExpertInput::parse_namelist(path).unwrap();
        assert_eq!(
            run_gpu_phys_cal_bins(input, config, &out, false).unwrap(),
            2
        );
        assert_eq!(
            fs::read_dir(&out).unwrap().count(),
            if twist.is_some() { 12 } else { 10 }
        );
        out
    };
    let single = run("single");
    let controls = path.with_file_name("modpara.def");
    let content = fs::read_to_string(&controls).unwrap();
    assert!(content.contains("NSplitSize     1"));
    fs::write(
        controls,
        content.replace("NSplitSize     1", "NSplitSize 2"),
    )
    .unwrap();
    let split = run("split");
    let repeat = run("repeat");
    for index in 1..=2 {
        for (suffix, count) in [
            ("out", 6),
            (
                "var",
                3 * (2 + 17 + correlations.len() + 3 * usize::from(opttrans)),
            ),
            ("cisajs", 9 * 6),
            ("cisajscktalt", 11 * 10),
            ("cisajscktaltex", 7 * 2),
        ]
        .into_iter()
        .chain(twist.map(|_| ("twist", 8)))
        {
            let read = |dir: &Path| {
                let file = dir.join(format!("zvo_{suffix}_{index:03}.dat"));
                let values: Vec<f64> = fs::read_to_string(file)
                    .unwrap()
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
                assert_eq!(values.len(), count);
                values
            };
            let actual = read(&split);
            // Same full refactor vs incremental bound as the in-memory comparison.
            close(suffix, &actual, &read(&single), 1e-12, 1e-12);
            close(suffix, &actual, &read(&repeat), 1e-14, 1e-14);
            if suffix == "twist" {
                // The packed complex sums have already been checked against
                // CPU phases. Divide before computing magnitude and argument.
                let values = &twist.unwrap()[index - 1].values;
                let divisor = values[values.len() - 7]; // Wc, Sz, Sz², then two complex twists.
                let expected: Vec<_> = values[values.len() - 4..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|&[x, y]| {
                        let re = x / divisor;
                        let im = y / divisor;
                        [re, im, re.hypot(im), im.atan2(re)]
                    })
                    .collect();
                close("indexed Twist", &actual, &expected, 5e-14, 5e-14);
                assert!(actual[1] > 0. && actual[5] < 0.);
            }
            if suffix == "var" && !correlations.is_empty() {
                let triples: Vec<_> = correlations.iter().flat_map(|&x| [x, 0., 0.]).collect();
                close(
                    "correlation parameters in restart",
                    &actual[9..9 + triples.len()],
                    &triples,
                    1e-14,
                    1e-14,
                );
            }
            if suffix == "var" && opttrans {
                close(
                    "OptTrans record",
                    &actual[count - 9..],
                    &[1., 0., 0., -0.21875, 0., 0., 0.3125, 0., 0.],
                    1e-14,
                    1e-14,
                );
            }
        }
    }
}

fn accumulate_cpu(cpu: &mut Cpu, labels: &[i32], weights: &[f64; WALKERS], sums: &mut [f64]) {
    use mvmc_core::observables::{green_func1, green_func2};
    let ne = cpu.data.modpara.nelec as usize;
    for (row, weight) in labels.chunks_exact(2 * ne).zip(weights) {
        let sample = cpu.evaluate(row);
        let (idx, cfg, num) = arrays(row, 4, ne);
        let ip = num_complex::Complex64::new(sample.ip, 0.);
        let data = &cpu.data;
        let one = |i: i64, j: i64, s, t| {
            green_func1(
                i as usize,
                j as usize,
                s,
                t,
                ip,
                data,
                &cpu.state,
                &idx,
                &cfg,
                &num,
                &sample.counts,
            )
            .re
        };
        let mut values = vec![sample.energy];
        for t in &data.green_one_terms {
            values.push(one(t.site1, t.site2, t.spin1.as_code(), t.spin2.as_code()));
        }
        for t in &data.green_two_terms {
            values.push(
                green_func2(
                    t.site1 as usize,
                    t.site2 as usize,
                    t.site3 as usize,
                    t.site4 as usize,
                    t.spin1.as_code(),
                    t.spin3.as_code(),
                    ip,
                    data,
                    &cpu.state,
                    &idx,
                    &cfg,
                    &num,
                    &sample.counts,
                )
                .re,
            );
        }
        for t in &data.green_two_ex_terms {
            values.push(
                one(t.site1, t.site2, t.spin1.as_code(), t.spin2.as_code())
                    * one(t.site3, t.site4, t.spin3.as_code(), t.spin4.as_code()),
            );
        }
        values.push(sample.energy * sample.energy);
        assert_eq!(values.len(), sums.len());
        for (sum, x) in sums.iter_mut().zip(values) {
            *sum += x * weight;
        }
    }
}

fn dh_input(tag: &str, dh2: bool, dh4: bool) -> (PathBuf, Vec<f64>) {
    let path = if dh2 && dh4 {
        opttrans_input(tag)
    } else {
        input(tag, false)
    };
    let mut names = fs::read_to_string(&path).unwrap();
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/projected");
    let mut coefficients = Vec::new();
    for (enabled, key, file, range) in [
        (dh2, "DH2", "dh2.def", 1..=6),
        (dh4, "DH4", "dh4.def", 7..=16),
    ] {
        if enabled {
            fs::copy(source.join(file), path.with_file_name(file)).unwrap();
            names.push_str(&format!("\n{key} {file}\n"));
            // Different magnitudes and signs make a misplaced DH offset observable.
            coefficients.extend(range.map(|k| f64::from(if k % 2 == 0 { -k } else { k }) / 64.));
        }
    }
    fs::write(&path, names).unwrap();
    if dh4 {
        let controls = path.with_file_name("modpara.def");
        let text = fs::read_to_string(&controls).unwrap();
        fs::write(controls, text.replace("NExUpdatePath 0", "NExUpdatePath 1")).unwrap();
    }
    let restart = path.with_file_name("zqp_opt.dat");
    let text = fs::read_to_string(&restart).unwrap();
    let mut fields: Vec<_> = text.split_whitespace().map(str::to_owned).collect();
    fields.splice(9..9, coefficients.iter().map(|x| format!("{x} 0 0")));
    fs::write(&restart, fields.join(" ") + "\n").unwrap();
    (path, coefficients)
}

#[test]
fn two_gpu_dh_restart_layout_cpu() {
    for (dh2, dh4) in [(true, false), (false, true), (true, true)] {
        let (path, coefficients) = dh_input("split-dh-cpu", dh2, dh4);
        let restart = path.with_file_name("zqp_opt.dat");
        let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
        assert_eq!((model.n2, model.n4), (usize::from(dh2), usize::from(dh4)));
        close(
            "DH coefficients",
            &model.parameters[1..model.nproj],
            &coefficients,
            0.,
            f64::EPSILON,
        );
        if dh2 && dh4 {
            check_opttrans(&model);
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_dh_three_windows_both_tapes_and_indexed_bins() {
    for (dh2, dh4) in [(true, false), (false, true), (true, true)] {
        let (path, coefficients) = dh_input(&format!("split-dh-{dh2}-{dh4}"), dh2, dh4);
        for supplied in [false, true] {
            compare(&path, false, supplied, dh2 && dh4);
        }
        check_indexed(&path, &coefficients, dh2 && dh4);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

// Physical (2+2+4), hidden (1+1+1), then coupling (2+2+4) blocks.
// Small dyadic coefficients exercise all families without introducing a
// rounding difference between carried and freshly reconstructed fields.
const RBM: [f64; 19] = [
    0.125, -0.125, 0.25, -0.25, 0.375, -0.125, 0.0625, -0.3125, -0.25, 0.125, 0.375, 0.25, -0.125,
    -0.375, 0.125, 0.5, -0.25, 0.125, -0.375,
];

fn rbm_input(tag: &str, update: usize) -> PathBuf {
    let path = input(tag, false);
    let controls = path.with_file_name("modpara.def");
    let mut text = fs::read_to_string(&controls)
        .unwrap()
        .replace("NExUpdatePath 0", &format!("NExUpdatePath {update}"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/rbm_818");
    let mut names = fs::read_to_string(&path).unwrap();
    for (family, case) in [
        ("Charge", "charge-normal"),
        ("Spin", "spin-normal"),
        ("General", "general-exchange"),
    ] {
        text.push_str(&format!("\nNneuron{family} 1\n"));
        for (section, table) in [
            ("PhysLayer", "phys"),
            ("HiddenLayer", "hidden"),
            ("PhysHidden", "coupling"),
        ] {
            let name = format!("{}_rbm_{table}.def", family.to_lowercase());
            let source = fs::read_to_string(root.join(case).join(&name)).unwrap();
            // Restrict the ten-site C tables to sites 0..4. All tied parameter
            // and flag indices are in 0..4 too, so the flag rows stay intact.
            let rows = source
                .lines()
                .filter(|line| {
                    line.split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .is_none_or(|i| i < 4)
                })
                .collect::<Vec<_>>();
            fs::write(path.with_file_name(&name), rows.join("\n") + "\n").unwrap();
            names.push_str(&format!("\n{family}RBM_{section} {name}\n"));
        }
    }
    fs::write(controls, text).unwrap();
    fs::write(&path, names).unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let record = fs::read_to_string(&restart).unwrap();
    let mut fields: Vec<_> = record.split_whitespace().map(str::to_owned).collect();
    fields.splice(9..9, RBM.iter().map(|x| format!("{x} 0 0")));
    fs::write(restart, fields.join(" ") + "\n").unwrap();
    path
}

#[test]
fn two_gpu_rbm_restart_layout_and_cpu_replay() {
    let path = rbm_input("split-rbm-cpu", 1);
    let restart = path.with_file_name("zqp_opt.dat");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
    assert_eq!((model.nrbm, model.nneuron), (RBM.len(), 3));
    close(
        "RBM input",
        &model.parameters[1..1 + RBM.len()],
        &RBM,
        0.,
        f64::EPSILON,
    );
    let mut cpu = Cpu::new(&model, &model.parameters);
    let initial = [0, 1, 2, 3].repeat(WALKERS);
    let steps = WARMUP + WINDOWS * INTERVAL;
    let result = rbm_tests::replay(
        &mut cpu,
        &model,
        &initial,
        &tape(WALKERS, steps),
        WALKERS,
        steps,
    );
    assert!(result.flips > 0);
    let fresh: Vec<_> = result
        .cfg
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|row| cpu.evaluate(row).theta)
        .collect();
    rbm_tests::assert_theta_close(
        "recount",
        &model,
        &RBM,
        &result.theta,
        &fresh,
        &rbm_tests::accepted_moves(&result.accepted),
    );
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_rbm_three_windows_both_tapes_and_indexed_bins() {
    for update in [0, 1] {
        let path = rbm_input(&format!("split-rbm-{update}"), update);
        for supplied in [false, true] {
            compare(&path, false, supplied, false);
        }
        check_indexed(&path, &RBM, false);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

fn replay_local(
    cpu: &mut Cpu,
    model: &Model,
    start: &[i32],
    words: &[u32],
    hops: usize,
) -> (Vec<i32>, Vec<i32>, f64) {
    replay_with(cpu, model, start, words, WALKERS, hops, |cpu, row| {
        let sites: Vec<_> = row.iter().map(|&r| i64::from(r)).collect();
        cpu.factor(&sites)
    })
}

// Sites 0 and 1 are local in both systems. The mixed case allows hopping
// between 2 and 3. Exchange couples local and itinerant sites in that case.
fn local_input(all: bool, explicit: bool, tag: &str) -> PathBuf {
    let path = input(&format!("split-local-{tag}-{all}-{explicit}"), false);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls)
        .unwrap()
        .replace("Ncond 4", if all { "Ncond 0" } else { "Ncond 2" })
        .replace(
            "NExUpdatePath 0",
            if all {
                "NExUpdatePath 2"
            } else {
                "NExUpdatePath 1"
            },
        );
    fs::write(controls, text).unwrap();
    let header = "===\n===\n===\n";
    let nlocal = if all { 4 } else { 2 };
    let flag = usize::from(all);
    fs::write(
        path.with_file_name("locspn.def"),
        format!("===\nNlocalSpin {nlocal}\n{header}0 1\n1 1\n2 {flag}\n3 {flag}\n"),
    )
    .unwrap();
    let mut names = fs::read_to_string(&path)
        .unwrap()
        .replace("Trans  trans.def", "Exchange exchange.def");
    fs::write(
        path.with_file_name("exchange.def"),
        format!("===\nNExchange 2\n{header}0 2 0.3125\n1 3 -0.1875\n"),
    )
    .unwrap();
    if !all {
        names.push_str("\nTrans trans.def\n");
        fs::write(
            path.with_file_name("trans.def"),
            format!(
                "===\nNTransfer 4\n{header}2 0 3 0 1 0\n3 0 2 0 1 0\n2 1 3 1 1 0\n3 1 2 1 1 0\n"
            ),
        )
        .unwrap();
    }
    if explicit {
        names.push_str("\nInUpdateWeight weights.def\n");
        fs::write(
            path.with_file_name("weights.def"),
            format!("===\nNUpdateWeight 1\n{header}Exchange 3\n"),
        )
        .unwrap();
    }
    fs::write(&path, names).unwrap();
    path
}

const LOCAL_CASES: [(bool, bool); 3] = [(false, false), (true, false), (true, true)];

#[test]
fn two_gpu_local_spin_cpu_moves() {
    for (all, explicit) in LOCAL_CASES {
        let path = local_input(all, explicit, "cpu");
        let restart = path.with_file_name("zqp_opt.dat");
        let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
        assert_eq!(model.localspins, [1, 1, i32::from(all), i32::from(all)]);
        assert_eq!(model.weighted_moves, i32::from(explicit));
        assert_eq!(model.data.exchange_terms.len(), 2);
        let mut cpu = Cpu::new(&model, &model.parameters);
        // First pick site 0 with the maximum move word. On path 1 a hop
        // from that localized site is forbidden even at u=0. Path 2 exchanges
        // with site 1. Then explicitly exchange the same pair on both paths.
        let start = [0, 2, 1, 3].repeat(WALKERS);
        let mut words = [0, 0, 0, u32::MAX, 0].repeat(WALKERS);
        words.extend([0; 5 * WALKERS]);
        let (labels, accepted, _) = replay_local(&mut cpu, &model, &start, &words, 2);
        assert_eq!(accepted, [if all { 2 } else { 1 }; WALKERS]);
        assert_eq!(
            labels,
            if all {
                start
            } else {
                [1, 2, 0, 3].repeat(WALKERS)
            }
        );
        assert_local_spins(&model, &labels);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_local_spin_three_windows_both_tapes_and_indexed_bins() {
    for (all, explicit) in LOCAL_CASES {
        let path = local_input(all, explicit, "indexed");
        for supplied in [false, true] {
            compare(&path, false, supplied, false);
        }
        check_indexed(&path, &[], false);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

// Independent four-site packet sizes. Count the slot, source spin (4/5),
// exchange selector (5), 4²+2 destination attempts, and Metropolis word.
fn packet_width(model: &Model) -> usize {
    assert_eq!(model.ns, 4);
    match model.projected_path {
        0 => 5,
        4 => 21,
        5 => 22,
        6 => 20,
        path => panic!("unexpected projected path {path}"),
    }
}

fn assert_sector(model: &Model, labels: &[i32]) {
    if model.projected_path == 0 {
        return;
    }
    assert_eq!(labels.len(), WALKERS * 2 * model.ne);
    for row in labels.chunks_exact(2 * model.ne) {
        let (up, down) = row.split_at(model.ne);
        for site in 0..4 {
            let n_up = up.iter().filter(|&&r| r == site).count();
            let n_down = down.iter().filter(|&&r| r == site).count();
            if model.projected_path == 6 {
                assert_eq!(n_up, n_down, "unpaired site {site} in {row:?}");
                assert!(n_up <= 1);
            } else {
                assert!(n_up + n_down <= 1, "doublon at {site} in {row:?}");
            }
        }
    }
}

const PROJECTED_CASES: [(i32, usize); 4] = [(4, 2), (5, 2), (5, 4), (6, 4)];

fn projected_input(tag: &str, update: i32, electrons: usize) -> PathBuf {
    let path = input(
        &format!("split-projected-{tag}-{update}-{electrons}"),
        false,
    );
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls)
        .unwrap()
        .replace("Ncond 4", &format!("Ncond {electrons}"))
        .replace("NExUpdatePath 0", &format!("NExUpdatePath {update}"));
    fs::write(controls, text).unwrap();
    // Retain one-electron transfers to exercise forbidden matrix elements.
    // Include spin exchange for the t-J sector and pair motion for doublons.
    let (key, file) = if update == 6 {
        ("PairHop", "pairhop.def")
    } else {
        ("Exchange", "exchange.def")
    };
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/double_hops");
    fs::copy(source.join(file), path.with_file_name(file)).unwrap();
    let names = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{names}\n{key} {file}\n")).unwrap();
    path
}

#[test]
fn two_gpu_projected_windows_cpu_sectors() {
    for (update, electrons) in PROJECTED_CASES {
        let path = projected_input("cpu", update, electrons);
        let restart = path.with_file_name("zqp_opt.dat");
        let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
        assert_eq!(model.projected_path, update);
        assert_eq!(model.ne * 2, electrons);
        let mut cpu = Cpu::new(&model, &model.parameters);
        // Check every reachable unordered spin population. Permuting labels
        // only changes the Pfaffian sign. No test configuration is a node.
        let mut count = 0;
        for up in 0u32..16 {
            for down in 0u32..16 {
                if up.count_ones() as usize != model.ne
                    || down.count_ones() as usize != model.ne
                    || if update == 6 {
                        up != down
                    } else {
                        up & down != 0
                    }
                {
                    continue;
                }
                let labels: Vec<i64> = [up, down]
                    .into_iter()
                    .flat_map(|mask| (0..4).filter(move |&site| mask & (1u32 << site) != 0))
                    .collect();
                let ip = cpu.factor(&labels);
                assert!(
                    ip.abs() > 1e-2 && ip.is_finite(),
                    "case {update}: {labels:?}, {ip}"
                );
                count += 1;
            }
        }
        assert_eq!(count, if electrons == 2 { 12 } else { 6 });
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_projected_three_windows_both_tapes_and_indexed_bins() {
    for (update, electrons) in PROJECTED_CASES {
        let path = projected_input("indexed", update, electrons);
        for supplied in [false, true] {
            compare(&path, false, supplied, false);
        }
        check_indexed(&path, &[], false);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

/// Four-site chain. Rows are intentionally neither grouped by Twist nor
/// ordered by site. Each operator couples only to one of the spin species.
pub(in crate::opt) fn add_twist(path: &Path) {
    use std::fmt::Write;
    let list = fs::read_to_string(path).unwrap();
    fs::write(
        path,
        format!("{list}\nLattice lattice.def\nTwist twist.def\n"),
    )
    .unwrap();
    fs::write(
        path.with_file_name("lattice.def"),
        "===\nNLattice 4 1 1 1\n===\n===\n===\n0 0 0 0 0\n1 1 0 0 0\n2 2 0 0 0\n3 3 0 0 0\n",
    )
    .unwrap();
    let mut rows = String::from("===\nNTwist 2\n===\n===\n===\n");
    for site in [2, 0, 3, 1] {
        for spin in [1, 0] {
            let positive = if spin == 1 { 0.0625 } else { 0. };
            let negative = if spin == 0 { -0.03125 } else { 0. };
            writeln!(rows, "1 {site} {spin} {negative} 0 0").unwrap();
            writeln!(rows, "0 {site} {spin} {positive} 0 0").unwrap();
        }
    }
    fs::write(path.with_file_name("twist.def"), rows).unwrap();
}

// C calgrn.c uses exp(2*pi*i*turns) for every sample. Use the four electron
// labels directly so a mismatch in packed indices or spin ordering is visible.
fn accumulate_twist(labels: &[i32], weights: &[f64; WALKERS], sums: &mut [f64; 4]) {
    assert_eq!(labels.len(), WALKERS * 4);
    for (&[u, v, d, e], weight) in labels.as_chunks::<4>().0.iter().zip(weights) {
        let turns = [f64::from(d + e) / 16., -f64::from(u + v) / 32.];
        for (pair, phase) in sums.as_chunks_mut::<2>().0.iter_mut().zip(turns) {
            let (im, re) = (std::f64::consts::TAU * phase).sin_cos();
            pair[0] += re * weight;
            pair[1] += im * weight;
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_twist_signed_three_windows_both_tapes_and_indexed_bins() {
    let plain = input("split-twist-baseline", false);
    let path = input("split-twist", false);
    add_twist(&path);
    for supplied in [true, false] {
        let (baseline, words) = compare_bins(&plain, false, supplied, false);
        let (twisted, next) = compare_bins(&path, false, supplied, false);
        assert_eq!(words, next);
        for (base, actual) in baseline.iter().zip(&twisted) {
            assert_eq!(base.snapshot.ele, actual.snapshot.ele);
            assert_eq!(base.accepts, actual.accepts);
            assert_eq!(base.snapshot.aw, actual.snapshot.aw);
            assert_eq!(actual.values.len(), base.values.len() + 4);
            close(
                "unmodified E and Greens",
                &actual.values[..base.values.len()],
                &base.values,
                1e-14,
                1e-14,
            );
        }
        if !supplied {
            check_records(&path, &[], false, Some(&twisted));
        }
    }
    for file in [plain, path] {
        fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }
}
