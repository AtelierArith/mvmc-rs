use super::*;
use crate::{numerical_comparison, opt::upload};
use tenferro_ext::raw_exec::{raw_exec_counters, with_raw_exec, RawExecCounters};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

const ORBITALS: usize = 6;
const STRIDE: usize = 1 + 2 * ORBITALS;

struct Case {
    initial: Vec<i32>,
    tape: [u32; 4],
    endpoint: [f64; 5],
    proposed: [i32; STRIDE],
    moves: [i32; 3],
    probabilities: [f64; 2],
    decision: i32,
}

fn fixture() -> Vec<Case> {
    include_str!("../../../../tests/fixtures/gc_822/general_proposals.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let count: usize = fields.next().unwrap().parse().unwrap();
            let ordered: [i32; ORBITALS] = array(&mut fields);
            let tape = array(&mut fields);
            let endpoint = array(&mut fields);
            let moves = array(&mut fields);
            let probabilities = array(&mut fields);
            let decision = fields.next().unwrap().parse().unwrap();
            let proposed = array(&mut fields);
            assert!(fields.next().is_none());
            Case {
                initial: ordered[..count].to_vec(),
                tape,
                endpoint,
                proposed,
                moves,
                probabilities,
                decision,
            }
        })
        .collect()
}

fn array<T: std::str::FromStr, const N: usize>(
    fields: &mut std::str::SplitAsciiWhitespace<'_>,
) -> [T; N] {
    std::array::from_fn(|_| fields.next().unwrap().parse().ok().unwrap())
}

impl GeneralGcWalkers {
    pub(super) fn count(&self) -> usize {
        self.walkers as usize
    }

    pub(super) fn download_current(&self, exec: &RawExec<'_, '_>) -> Result<Vec<i32>> {
        let stride = 1 + 2 * self.orbitals as usize;
        exec.download_i32(self.current(), stride * self.count())
    }
}

fn download_tape(exec: &RawExec<'_, '_>, buffer: &DeviceBuffer) -> Result<Vec<u32>> {
    // XORWOW tapes store opaque u32 words. The session has no u32 tensor.
    let mut words = vec![0; buffer.byte_len() / size_of::<u32>()];
    // SAFETY: the destination covers the whole initialized tape and the copy waits.
    unsafe { exec.download(&mut words, exec.ptr(buffer)?)? };
    Ok(words)
}

#[test]
#[ignore = "requires CUDA; complete GC coefficient and parameter uploads"]
fn gc_complete_upload_owns_coefficients_and_supports_empty_inputs() {
    use num_complex::Complex64;

    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.complex_upload", |exec| {
        let before = raw_exec_counters();
        let empty = upload_complex(exec, &[])?;
        assert_eq!(empty.byte_len(), 0);
        assert_ne!(exec.ptr(&empty)?, 0);
        let mut host = vec![Complex64::new(1., -2.), Complex64::new(3., -4.)];
        let actual = upload_complex(exec, &host)?;
        host.fill(Complex64::ZERO);
        drop(host);
        assert_eq!(actual.byte_len(), 4 * size_of::<f64>());
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                upload_calls: 1,
                upload_bytes: 32,
                ..Default::default()
            }
        );
        assert_eq!(exec.download_f64(&actual, 4)?, [1., -2., 3., -4.]);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; compares variable-sector proposals and commits with C mVMC 1.5.0"]
fn fixed_general_proposals_and_commits_match_c() {
    let cases = fixture();
    let initial: Vec<_> = cases.iter().map(|case| case.initial.as_slice()).collect();
    let words: Vec<_> = cases.iter().flat_map(|case| case.tape).collect();
    let endpoints: Vec<_> = cases.iter().flat_map(|case| case.endpoint).collect();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.fixed_moves", |exec| {
        let start = raw_exec_counters();
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0]]).is_err());
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0, 0]]).is_err());
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0, ORBITALS as i32]]).is_err());
        let mut state = GeneralGcWalkers::new(exec, ORBITALS / 2, &initial)?;
        let cells = STRIDE * cases.len();
        assert_eq!(
            raw_exec_counters() - start,
            RawExecCounters {
                upload_calls: 1,
                upload_bytes: (cells * size_of::<i32>()) as u64,
                ..Default::default()
            }
        );
        let words = upload(exec, &words)?;
        let endpoints = upload(exec, &endpoints)?;
        let reads = raw_exec_counters();
        let original = exec.download_i32(state.current(), cells)?;
        let proposal = state.propose_with_tape(exec, &words)?;
        let candidates = exec.download_i32(proposal.candidate(), cells)?;
        let moves = exec.download_i32(proposal.moves(), 3 * cases.len())?;
        let probabilities = exec.download_f64(proposal.probabilities(), 2 * cases.len())?;
        let before = raw_exec_counters();
        proposal.commit(exec, &endpoints)?;
        assert_eq!(raw_exec_counters(), before);
        let committed = exec.download_i32(state.current(), cells)?;
        let decisions = exec.download_i32(state.decisions(), cases.len())?;
        // Three configurations, one move triple, one decision and two f64s
        // per walker. The proposal and commit stay on the device.
        let ints = 3 * cells + 4 * cases.len();
        let bytes = ints * size_of::<i32>() + 2 * cases.len() * size_of::<f64>();
        assert_eq!(
            raw_exec_counters() - reads,
            RawExecCounters {
                download_calls: 6,
                download_bytes: bytes as u64,
                synchronizations: 6,
                ..Default::default()
            }
        );
        for (w, case) in cases.iter().enumerate() {
            let row = w * STRIDE..(w + 1) * STRIDE;
            assert_eq!(moves[3 * w..3 * (w + 1)], case.moves);
            assert_eq!(candidates[row.clone()], case.proposed);
            for (&actual, expected) in probabilities[2 * w..2 * (w + 1)]
                .iter()
                .zip(case.probabilities)
            {
                assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
            }
            assert_eq!(decisions[w], case.decision);
            let expected = if case.decision == 1 {
                &case.proposed[..]
            } else {
                &original[row.clone()]
            };
            assert_eq!(&committed[row], expected);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; checks four XORWOW words per general GC walker and robust repeatability"]
fn general_gc_replay_preserves_xorwow_and_particle_moments() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.xorwow", |exec| {
        const WALKERS: usize = 13;
        let rows: [&[i32]; WALKERS] = [&[4, 2]; WALKERS];
        let mut random = GeneralGcWalkers::new(exec, ORBITALS / 2, &rows)?;
        let mut replay = GeneralGcWalkers::new(exec, ORBITALS / 2, &rows)?;
        let mut first_rng = DeviceRng::new(exec, 79)?;
        let mut replay_rng = DeviceRng::new(exec, 79)?;
        let mut exact_tape = exec.alloc_bytes(WALKERS * 4 * size_of::<u32>())?;
        let endpoints = upload(exec, &[0.; WALKERS * 5])?;
        let mut particles = [0; 2];
        for _ in 0..20 {
            let before = raw_exec_counters();
            random
                .propose_random(exec, &mut first_rng)?
                .commit(exec, &endpoints)?;
            replay_rng.fill_u32(exec, &mut exact_tape, WALKERS * 4)?;
            replay
                .propose_with_tape(exec, &exact_tape)?
                .commit(exec, &endpoints)?;
            assert_eq!(raw_exec_counters(), before);
            let current = exec.download_i32(random.current(), STRIDE * WALKERS)?;
            assert_eq!(
                current,
                exec.download_i32(replay.current(), STRIDE * WALKERS)?
            );
            for row in current.as_chunks::<STRIDE>().0 {
                let n = row[0];
                assert!((0..=ORBITALS as i32).contains(&n) && n % 2 == 0);
                assert_eq!(n, row[1 + ORBITALS..].iter().sum());
                particles[0] += n;
                particles[1] += n * n;
            }
        }
        first_rng.fill_u32(exec, &mut random.tape, 16)?;
        replay_rng.fill_u32(exec, &mut exact_tape, 16)?;
        assert_eq!(
            download_tape(exec, &random.tape)?[..16],
            download_tape(exec, &exact_tape)?[..16],
        );
        assert!(particles[0] > 0 && particles[1] > particles[0]);
        Ok(())
    })
    .unwrap();
}

fn model_path(projected: bool) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(if projected {
            "gc_822/projected"
        } else {
            "gc_811/general"
        })
}

fn general_model(
    root: &std::path::Path,
) -> (
    mvmc_expert_parsers::ExpertModeData,
    mvmc_core::state::SlaterElmFlat<num_complex::Complex64>,
    sfmt19937::Sfmt19937Rng,
) {
    use mvmc_expert_parsers::utils::{parameter_init::init_parameter, qp_weight::init_qp_weight};

    let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
        root.join("namelist.def"),
        false,
    )
    .unwrap();
    let mut rng = sfmt19937::Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
    init_parameter(&mut data, &mut rng).unwrap();
    assert!(mvmc_core::initial_params::read_initial_def(
        &mut data,
        if root.ends_with("projected") {
            model_path(false)
        } else {
            root.to_owned()
        }
        .join("initial.def")
    )
    .unwrap());
    init_qp_weight(&mut data);
    let mut state = mvmc_core::state::VmcOptimizationState::zeros(
        4,
        2,
        0,
        0,
        data.modpara.nmp_trans.unsigned_abs() as usize,
        0,
        true,
        true,
    );
    mvmc_core::slater_update::update_slater_elm_fsz(&mut data, &mut state);
    (data, state.slater_matrix.slater_elm, rng)
}

#[test]
#[ignore = "requires CUDA for complete GC endpoint table uploads"]
fn gc_endpoint_tables_outlive_their_host_inputs() {
    use num_complex::Complex64 as C;
    use std::mem::size_of_val;

    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.endpoint_tables", |exec| {
        let state = GeneralGcWalkers::new(exec, 4, &[&[], &[0, 1]])?;
        for projected in [false, true] {
            let (mut data, mut slater, _) = general_model(&model_path(projected));
            if !projected {
                data.n_gutzwiller_idx = 0;
                data.gutzwiller_terms.clear();
                data.n_jastrow_idx = 0;
                data.jastrow_terms.clear();
            }
            let before = raw_exec_counters();
            // Reject each invalid table before submitting the first copy.
            data.qp_weights.as_mut().unwrap().qp_full_weight[0] = C::from(f64::NAN);
            assert!(GeneralGcEndpoints::new(exec, &state, &data, &slater).is_err());
            data.qp_weights.as_mut().unwrap().qp_full_weight[0] = C::new(2., -3.);
            slater.as_mut_slice()[1] = C::from(f64::INFINITY);
            assert!(GeneralGcEndpoints::new(exec, &state, &data, &slater).is_err());
            slater.as_mut_slice()[1] = C::new(-4., 5.);
            if projected {
                data.gutzwiller_terms[0].value = C::from(f64::NAN);
                assert!(GeneralGcEndpoints::new(exec, &state, &data, &slater).is_err());
                data.gutzwiller_terms[0].value = C::from(0.25);
            }
            assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
            let model = GeneralGcEndpoints::new(exec, &state, &data, &slater)?;
            let expected: Vec<_> = data.projection_parameters().iter().map(|x| x.re).collect();
            assert_eq!(expected.is_empty(), !projected);
            let weights = &data.qp_weights.as_ref().unwrap().qp_full_weight;
            let bytes = size_of_val(weights.as_slice())
                + size_of_val(slater.as_slice())
                + size_of_val(expected.as_slice())
                + model.terms.byte_len();
            assert_eq!(
                raw_exec_counters() - before,
                RawExecCounters {
                    upload_calls: if projected { 4 } else { 3 },
                    upload_bytes: bytes as u64,
                    ..Default::default()
                }
            );
            // The temporary real parameter vector is already gone. Invalidate
            // the other sources before the first wait and check the complete tensors.
            let weights = weights.clone();
            let matrix = slater.as_slice().to_vec();
            data.qp_weights
                .as_mut()
                .unwrap()
                .qp_full_weight
                .fill(C::ZERO);
            slater.as_mut_slice().fill(C::ZERO);
            let w = exec.download_f64(&model.weights, 2 * weights.len())?;
            let a = exec.download_f64(&model.slater, 2 * matrix.len())?;
            assert_eq!(crate::complex_pairs(&w)?, weights);
            assert_eq!(crate::complex_pairs(&a)?, matrix);
            // Even a projection-free endpoint includes the three DH
            // descriptor words after the projection triples.
            let layout = data.projection_layout();
            let dh = 3 * model.nterms as usize;
            let len = dh + 3 + 4 * (2 * layout.n_dh2 + 4 * layout.n_dh4);
            let terms = exec.download_i32(&model.terms, len)?;
            assert_eq!(
                terms[dh..dh + 3],
                [
                    layout.n_dh2 as i32,
                    layout.n_dh4 as i32,
                    layout.dh2_offset as i32
                ]
            );
            assert_ne!(exec.ptr(&model.parameters)?, 0);
            if expected.is_empty() {
                assert_eq!(model.parameters.byte_len(), 0);
                assert!(exec.download_f64(&model.parameters, 0).is_err());
            } else {
                assert_eq!(
                    exec.download_f64(&model.parameters, expected.len())?,
                    expected
                );
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA to measure GC endpoint preparation"]
fn gc_endpoint_preparation_traffic_and_latency() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // The fixture names distinguish one plane (general) from four (projected).
    // Both have projection coefficients. The empty table is tested separately.
    for projected in [false, true] {
        let (data, mut slater, _) = general_model(&model_path(projected));
        if projected {
            slater.as_mut_slice()[1].im = 0.25;
        } else {
            for z in slater.as_mut_slice() {
                z.im = 0.;
            }
        }
        for walkers in [1, 64] {
            let state = with_raw_exec(&mut backend, "test.gc.setup", |exec| {
                GeneralGcWalkers::new(exec, 4, &vec![&[][..]; walkers])
            })
            .unwrap();
            let mut timings = Vec::new();
            let mut first = None;
            for pass in 0..121 {
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                let model = with_raw_exec(&mut backend, "test.gc.prepare", |exec| {
                    GeneralGcEndpoints::new(exec, &state, &data, &slater)
                })
                .unwrap();
                let elapsed = start.elapsed().as_nanos();
                let traffic = raw_exec_counters() - before;
                assert_eq!(first.get_or_insert(traffic), &traffic);
                drop(model);
                if pass >= 20 {
                    timings.push(elapsed);
                }
            }
            timings.sort_unstable();
            eprintln!(
                "gc.endpoint.prepare projected={projected} walkers={walkers} median_ns={} {:?}",
                timings[50],
                first.unwrap()
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA; C v1.5.0 #811 general APBC chain, endpoint and decision replay"]
fn general_gc_device_endpoints_reproduce_saved_c_chain() {
    check_saved_chain(&model_path(false), [222, 948]);
    check_saved_chain(&model_path(true), [176, 808]);
    check_saved_chain(&model_path(false).join("../../gc_952"), [236, 1040]);
}

fn check_saved_chain(root: &std::path::Path, expected_moments: [i32; 2]) {
    let (data, slater, mut rng) = general_model(root);
    // C draws without replacement in the requested nonzero initial sector.
    let mut empty = (0..8).collect::<Vec<i32>>();
    let initial = (0..4)
        .map(|_| empty.remove(rng.gen_rand32() as usize % empty.len()))
        .collect::<Vec<_>>();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.chain", |exec| {
        let mut state = GeneralGcWalkers::new(exec, 4, &[&initial])?;
        let mut model = GeneralGcEndpoints::new(exec, &state, &data, &slater)?;
        let saved = std::fs::read_to_string(root.join("expected/state.txt")).unwrap();
        let mut rows = saved.lines().filter_map(|s| s.strip_prefix("SAMPLE "));
        let mut moments = [0; 2];
        for sweep in 0..72 {
            for _ in 0..4 {
                let tape = upload(exec, &std::array::from_fn::<_, 4, _>(|_| rng.gen_rand32()))?;
                let before = raw_exec_counters();
                state
                    .propose_with_tape(exec, &tape)?
                    .evaluate_and_commit(exec, &mut model)?;
                assert_eq!(raw_exec_counters(), before);
                assert!(exec.download_i32(state.decisions(), 1)?[0] >= 0);
            }
            if sweep < 8 {
                continue;
            }
            let row = state.download_current(exec)?;
            let mut sections = rows.next().unwrap().split('|');
            let mut record = sections.next().unwrap().split_ascii_whitespace();
            assert_eq!(record.next().unwrap().parse::<usize>().unwrap(), sweep - 8);
            let n = record.next().unwrap().parse::<usize>().unwrap();
            let labels = record
                .take(n)
                .map(|s| s.parse::<i32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(row[0], n as i32, "sweep {sweep}");
            assert_eq!(&row[1..1 + n], labels, "sweep {sweep}");
            let mut occupancy = sections.nth(1).unwrap().split_ascii_whitespace();
            assert_eq!(row[9..], array::<i32, 8>(&mut occupancy), "sweep {sweep}");
            if root.ends_with("gc_952") {
                let mut counts = vec![0; data.projection_layout().n_proj];
                let occ = row[9..].iter().copied().map(i64::from).collect::<Vec<_>>();
                mvmc_core::sampling::make_proj_cnt(&mut counts, &occ, &data);
                let reference = sections
                    .next()
                    .unwrap()
                    .split_ascii_whitespace()
                    .map(|x| x.parse::<i64>().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(counts, reference, "projection counts at sweep {sweep}");
            }
            moments[0] += row[0];
            moments[1] += row[0] * row[0];
        }
        assert!(rows.next().is_none());
        assert_eq!(moments, expected_moments);
        Ok(())
    })
    .unwrap();
    let words = std::fs::read_to_string(
        if root.ends_with("projected") {
            model_path(false)
        } else {
            root.to_owned()
        }
        .join("expected/rng.txt"),
    )
    .unwrap();
    let mut expected = words.split_ascii_whitespace();
    assert_eq!(expected.next(), Some("draws"));
    assert_eq!(
        rng.words_consumed(),
        expected.next().unwrap().parse::<u128>().unwrap()
    );
    assert_eq!(expected.next(), Some("next624"));
    let mut continuation = [0; 624];
    rng.dump_rand32(&mut continuation);
    assert_eq!(continuation, array::<u32, 624>(&mut expected));
}

#[test]
#[ignore = "requires CUDA; check complex phase, vacuum, full shell and exact zero"]
fn general_gc_endpoint_phases_and_zero_decisions() {
    use num_complex::Complex64 as C;
    let (mut data, mut slater, _) = general_model(&model_path(false));
    slater.as_mut_slice().fill(C::ZERO);
    let z = C::new(3., 4.);
    for i in (0..8).step_by(2) {
        let value = if i == 0 { z } else { C::ONE };
        slater.set(0, i, i + 1, value);
        slater.set(0, i + 1, i, -value);
    }
    for term in &mut data.gutzwiller_terms {
        term.value = C::ZERO;
    }
    for term in &mut data.jastrow_terms {
        term.value = C::ZERO;
    }
    data.gutzwiller_terms[0].value = C::from(0.5);
    data.jastrow_terms[0].value = C::from(0.25);
    data.spinjastrow_idx = vec![-1; 16];
    data.spinjastrow_idx[4] = 0;
    data.spinjastrow_params = vec![C::from(0.125)];
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.phases", |exec| {
        let mut state = GeneralGcWalkers::new(
            exec,
            4,
            &[&[], &[1, 0], &[0, 1], &[0, 2], &[0, 1, 2, 3, 4, 5, 6, 7]],
        )?;
        let mut model = GeneralGcEndpoints::new(exec, &state, &data, &slater)?;
        let tape = upload(
            exec,
            &[
                [0u32; 4],
                [u32::MAX, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 1, 0, 0],
                [u32::MAX, 0, 0, 0],
            ],
        )?;
        state
            .propose_with_tape(exec, &tape)?
            .evaluate_and_commit(exec, &mut model)?;
        let values = exec.download_f64(model.values(), 5 * 5)?;
        let rows = values.as_chunks::<5>().0;
        let near = |a: f64, b: f64| {
            assert!(
                (a - b).abs() <= 8. * f64::EPSILON * b.abs().max(1.),
                "{a} != {b}"
            )
        };
        // Exact input pivots, with a few ulps for hypot, log and atan2.
        near(rows[0][0], 0.);
        near(rows[0][2], 5f64.ln());
        near(rows[0][3], z.arg());
        // Empty sites 0 and 1 become two singly occupied up sites.
        near(rows[0][4], -0.25 + 0.125);
        near(rows[1][1], (-z).arg());
        near(rows[1][2], 0.);
        near(rows[1][4], 0.25 - 0.125);
        assert_eq!(rows[2][2], f64::NEG_INFINITY);
        assert_eq!(rows[3][0], f64::NEG_INFINITY);
        near(rows[4][0], 5f64.ln());
        near(rows[4][1], z.arg());
        near(rows[4][2], 0.);
        // Removing two up electrons from the full shell also loses a doublon.
        near(rows[4][4], -0.5 - 0.25 + 0.125);
        assert_eq!(exec.download_i32(state.decisions(), 5)?, [1, 1, 0, -1, 1]);
        let mut other = GeneralGcWalkers::new(exec, 4, &[&[]])?;
        let words = upload(exec, &[0u32; 4])?;
        assert!(other
            .propose_with_tape(exec, &words)?
            .evaluate_and_commit(exec, &mut model)
            .is_err());
        data.modpara.nmp_trans = 2;
        assert!(GeneralGcEndpoints::new(exec, &state, &data, &slater).is_err());
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; time resident general GC moves and check repeatability"]
fn general_gc_resident_endpoint_window() {
    let (data, slater, _) = general_model(&model_path(false));
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.window", |exec| {
        const WALKERS: usize = 64;
        let mut previous = None;
        for _ in 0..2 {
            let mut state = GeneralGcWalkers::new(exec, 4, &[&[][..]; WALKERS])?;
            let mut model = GeneralGcEndpoints::new(exec, &state, &data, &slater)?;
            let mut rng = DeviceRng::new(exec, 79)?;
            state
                .propose_random(exec, &mut rng)?
                .evaluate_and_commit(exec, &mut model)?;
            exec.synchronize()?;
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            for _ in 0..20 * 4 {
                state
                    .propose_random(exec, &mut rng)?
                    .evaluate_and_commit(exec, &mut model)?;
            }
            assert_eq!(raw_exec_counters(), before);
            exec.synchronize()?;
            eprintln!(
                "64 walkers x 80 resident GC moves {:?}, {:?}",
                start.elapsed(),
                raw_exec_counters() - before
            );
            let final_state = state.download_current(exec)?;
            assert!(final_state.as_chunks::<17>().0.iter().any(|row| row[0] > 0));
            assert!(exec
                .download_i32(state.decisions(), WALKERS)?
                .iter()
                .all(|&v| v >= 0));
            if let Some(prior) = previous.replace(final_state.clone()) {
                assert_eq!(prior, final_state);
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; C v1.5.0 GC PhysCal and resident XORWOW repeatability"]
fn general_gc_physcal_matches_c_outputs() {
    for (case, bytes) in [
        ("gc_811/general", 576),
        ("gc_952", 576),
        ("gc_953", 704),
        ("gc_954", 608),
        ("gc_822/projected", 688),
        ("gc_811/ap", 1408),
        ("gc_811/s1", 1664),
    ] {
        check_physcal(case, bytes, "namelist.def");
    }
}

#[test]
#[ignore = "requires CUDA, split AP and parallel tables with an explicit parallel overlay"]
fn gc_split_physcal_matches_general_c_outputs() {
    check_physcal("gc_811/general", 576, "namelist_split.def");
}

fn check_physcal(case: &str, bytes: u64, list: &str) {
    use std::{fs, time::Instant};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(case);
    let initial = if matches!(case, "gc_822/projected" | "gc_953" | "gc_954") {
        model_path(false)
    } else {
        root.clone()
    }
    .join("initial.def");
    let work = std::env::temp_dir().join(format!("gc-physcal-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let replay = GcSampling::CReplay;
    let resident = GcSampling::Xorwow { walkers: 8 };
    for (i, sampling) in [replay, replay, resident, resident].into_iter().enumerate() {
        let out = work.join(i.to_string());
        let before = raw_exec_counters();
        let start = Instant::now();
        run_gc_physcal(
            &mut backend,
            &root.join(list),
            &initial,
            GcOutput {
                directory: &out,
                binary: false,
            },
            sampling,
        )
        .unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!(
            "GC PhysCal {case} {sampling:?} {:?} {traffic:?}",
            start.elapsed()
        );
        assert_eq!(traffic.download_calls, 1);
        assert_eq!(traffic.download_bytes, bytes);
        if i == 2 {
            continue;
        }
        let reference = if i == 3 {
            work.join("2")
        } else if case == "gc_954" {
            model_path(false).join("expected")
        } else {
            root.join("expected")
        };
        // Same bounds as the CPU #811 fixture: integer-based moments and
        // energy/Green estimators involving complex ratios of up to 8x8 planes.
        for (file, abs, rel) in [
            ("zvo_gc.dat", 1e-14, 1e-14),
            ("zvo_out_001.dat", 1e-13, 1e-12),
            ("zvo_cisajs_001.dat", 1e-13, 1e-12),
            ("zvo_cisajscktalt_001.dat", 1e-13, 1e-12),
        ]
        .into_iter()
        .chain((case == "gc_954").then_some(("zvo_twist_001.dat", 1e-13, 1e-12)))
        .chain((case == "gc_953").then_some(("zvo_cisajscktaltex_001.dat", 1e-13, 1e-12)))
        .chain(
            (!matches!(case, "gc_811/general" | "gc_952" | "gc_953" | "gc_954")).then_some((
                "zvo_anomalousg_001.dat",
                1e-13,
                1e-12,
            )),
        )
        .chain(matches!(case, "gc_811/ap" | "gc_811/s1").then_some((
            "zvo_NBodyG_001.dat",
            1e-13,
            1e-12,
        ))) {
            numerical_comparison::assert_numeric_text(
                fs::read_to_string(out.join(file)).unwrap().trim(),
                fs::read_to_string(if i != 3 && file == "zvo_twist_001.dat" {
                    root.join("expected").join(file)
                } else {
                    reference.join(file)
                })
                .unwrap()
                .trim(),
                abs,
                rel,
                &[],
                file,
            );
        }
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
#[ignore = "requires CUDA; exact symmetry zeros after translation reduction"]
fn general_gc_masks_vacuum_and_full_shell_even_when_float_sum_is_nonzero() {
    let (mut data, slater, _) = general_model(&model_path(true));
    // Successive binary64 additions give -1 despite exact cancellation.
    let weights = [1e16, 1., -1e16, -1.].map(num_complex::Complex64::from);
    data.para_qp_trans.copy_from_slice(&weights);
    mvmc_expert_parsers::utils::qp_weight::init_qp_weight(&mut data);
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.projected", |exec| {
        let mut state = GeneralGcWalkers::new(exec, 4, &[&[], &[0, 1, 2, 3, 4, 5, 6, 7]])?;
        let mut model = GeneralGcEndpoints::new(exec, &state, &data, &slater)?;
        let tape = upload(exec, &[0u32; 8])?;
        state
            .propose_with_tape(exec, &tape)?
            .evaluate_and_commit(exec, &mut model)?;
        let rows = exec.download_f64(model.values(), 5 * 2)?;
        for row in rows.as_chunks::<5>().0 {
            assert_eq!(row[0], f64::NEG_INFINITY);
        }
        assert_eq!(exec.download_i32(state.decisions(), 2)?, [-1, -1]);
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; replay C AP and finite-spin sectors including initial nodes"]
fn grand_canonical_ap_labels_occupations_and_cursors_match_c() {
    use mvmc_expert_parsers::utils::{parameter_init::init_parameter, qp_weight::init_qp_weight};
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in ["gc_811/ap", "gc_811/s1", "gc_822/ap_retry"] {
        let root = fixtures.join(case);
        let input = if case.ends_with("retry") {
            fixtures.join("gc_811/ap")
        } else {
            root.clone()
        };
        let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            input.join("namelist.def"),
            false,
        )
        .unwrap();
        let plan = physcal::Plan::new(&data, GcSampling::CReplay).unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
        init_parameter(&mut data, &mut rng).unwrap();
        assert!(
            mvmc_core::initial_params::read_initial_def(&mut data, root.join("initial.def"))
                .unwrap()
        );
        init_qp_weight(&mut data);
        let mut state = mvmc_core::state::VmcOptimizationState::zeros(
            4,
            2,
            0,
            0,
            data.modpara.nsp_gauss_leg as usize,
            0,
            true,
            false,
        );
        mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        let saved = std::fs::read_to_string(root.join("expected/state.txt")).unwrap();
        let mut rows = saved.lines().filter_map(|s| s.strip_prefix("SAMPLE "));
        let mut sweep = 0;
        let mut cursor = 0;
        let mut tape = rng.clone();
        let free = crate::device_free_bytes(&backend).unwrap();
        with_raw_exec(&mut backend, "test.gc.ap", |exec| {
            plan.run(
                exec,
                free,
                &data,
                &state.slater_matrix.slater_elm,
                Some(&mut tape),
                |exec, walkers, cursors| {
                    let row = walkers.download_current(exec)?;
                    let mut parts = rows.next().unwrap().split('|');
                    let mut labels = parts
                        .next()
                        .unwrap()
                        .split_ascii_whitespace()
                        .map(|x| x.parse::<i32>().unwrap());
                    assert_eq!(labels.next(), Some(sweep));
                    let n = labels.next().unwrap();
                    assert_eq!(row[0], n, "{case} sweep {sweep}");
                    assert_eq!(
                        &row[1..1 + n as usize],
                        labels.take(n as usize).collect::<Vec<_>>(),
                        "{case} sweep {sweep}"
                    );
                    let mut mask = parts.nth(1).unwrap().split_ascii_whitespace();
                    assert_eq!(row[9..], array::<i32, 8>(&mut mask), "{case} sweep {sweep}");
                    cursor = exec.download_i32(cursors, walkers.count())?[0];
                    sweep += 1;
                    Ok(())
                },
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(sweep, 64);
        assert!(rows.next().is_none());
        // The tape reserves room for every startup retry. Only the prefix
        // read by the device advances the logical C chain.
        for _ in 0..cursor {
            rng.gen_rand32();
        }
        let reference = std::fs::read_to_string(root.join("expected/rng.txt")).unwrap();
        let mut fields = reference.split_ascii_whitespace();
        assert_eq!(fields.next(), Some("draws"));
        assert_eq!(
            rng.words_consumed(),
            fields.next().unwrap().parse::<u128>().unwrap(),
            "{case}"
        );
        assert_eq!(fields.next(), Some("next624"));
        let mut continuation = [0; 624];
        rng.dump_rand32(&mut continuation);
        assert_eq!(continuation, array::<u32, 624>(&mut fields), "{case}");

        if case.ends_with("retry") {
            state
                .slater_matrix
                .slater_elm
                .as_mut_slice()
                .fill(num_complex::Complex64::ZERO);
            let free = crate::device_free_bytes(&backend).unwrap();
            let failure = with_raw_exec(&mut backend, "test.gc.exhausted", |exec| {
                plan.run(
                    exec,
                    free,
                    &data,
                    &state.slater_matrix.slater_elm,
                    None,
                    |_, _, _| Ok(()),
                )
            })
            .unwrap_err();
            assert!(
                failure.to_string().contains("initial sectors exhausted"),
                "{failure}"
            );
            continue;
        }
        let parallel = physcal::Plan::new(&data, GcSampling::Xorwow { walkers: 8 }).unwrap();
        let mut chain = || {
            let mut trace = Vec::new();
            let free = crate::device_free_bytes(&backend).unwrap();
            with_raw_exec(&mut backend, "test.gc.repeat", |exec| {
                parallel.run(
                    exec,
                    free,
                    &data,
                    &state.slater_matrix.slater_elm,
                    None,
                    |exec, walkers, cursors| {
                        trace.push((
                            walkers.download_current(exec)?,
                            exec.download_i32(cursors, walkers.count())?,
                        ));
                        Ok(())
                    },
                )?;
                Ok(())
            })
            .unwrap();
            trace
        };
        let first = chain();
        assert_eq!(first.len(), 8);
        assert!(first
            .iter()
            .any(|(_, cursors)| cursors.iter().any(|&n| n != cursors[0])));
        assert_eq!(first, chain(), "{case}");
    }
}

#[test]
#[ignore = "requires CUDA, verify indexed bins continue the C chain"]
fn gc_physcal_continues_stream_across_bins() {
    use std::{fs, path::Path, time::Instant};
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let work = std::env::temp_dir().join(format!("gc-bins-{}", std::process::id()));
    fs::create_dir(&work).unwrap();
    for entry in fs::read_dir(fixtures.join("gc_811/ap")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().is_some_and(|ext| ext == "def") {
            fs::copy(&p, work.join(p.file_name().unwrap())).unwrap();
        }
    }
    let m = work.join("modpara.def");
    fs::write(
        &m,
        fs::read_to_string(&m)
            .unwrap()
            .replace("NDataIdxStart  1", "NDataIdxStart  7")
            .replace("NDataQtySmp    1", "NDataQtySmp    2"),
    )
    .unwrap();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let replay = GcSampling::CReplay;
    let resident = GcSampling::Xorwow { walkers: 8 };
    for (i, sampling) in [replay, replay, resident, resident].into_iter().enumerate() {
        let out = work.join(i.to_string());
        let before = raw_exec_counters();
        let start = Instant::now();
        run_gc_physcal(
            &mut backend,
            &work.join("namelist.def"),
            &work.join("initial.def"),
            GcOutput {
                directory: &out,
                binary: false,
            },
            sampling,
        )
        .unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!("GC bins {sampling:?} {:?} {traffic:?}", start.elapsed());
        // Two result buffers, one aggregate restart bit, one set of uploads.
        assert_eq!(traffic.download_calls, 3);
        assert_eq!(traffic.download_bytes, 2 * 1408 + 4);
        assert_eq!(traffic.upload_calls, if i < 2 { 9 } else { 8 });
        if i == 2 {
            continue;
        }
        let reference = if i == 3 {
            work.join("2")
        } else {
            fixtures.join("gc_951")
        };
        let mut files = 0;
        for entry in fs::read_dir(reference).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_none_or(|ext| ext != "dat") {
                continue;
            }
            let file = p.file_name().unwrap().to_str().unwrap();
            // Same bounds as single-bin #811 for 64 samples of 8x8 Pfaffian ratios.
            let (abs, rel) = if file == "zvo_gc.dat" {
                (1e-14, 1e-14)
            } else {
                (1e-13, 1e-12)
            };
            numerical_comparison::assert_numeric_text(
                fs::read_to_string(out.join(file)).unwrap().trim(),
                fs::read_to_string(&p).unwrap().trim(),
                abs,
                rel,
                &[],
                file,
            );
            files += 1;
        }
        assert_eq!(files, 13);
        assert_eq!(fs::read_dir(out).unwrap().count(), files);
    }
    fs::remove_dir_all(work).unwrap();
}

#[test]
#[ignore = "requires CUDA, 1152 moves in one GC measurement scope"]
fn gc_long_replay_reuses_modules_across_moves() {
    use std::fs;
    let root = model_path(false);
    let work = std::env::temp_dir().join(format!("gc-long-replay-{}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "def") {
            fs::copy(&path, work.join(path.file_name().unwrap())).unwrap();
        }
    }
    let params = work.join("modpara.def");
    let text = fs::read_to_string(&params).unwrap();
    assert!(text.contains("NVMCInterval 1"));
    fs::write(params, text.replace("NVMCInterval 1", "NVMCInterval 4")).unwrap();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let out = work.join("output");
    let before = raw_exec_counters();
    run_gc_physcal(
        &mut backend,
        &work.join("namelist.def"),
        &work.join("initial.def"),
        GcOutput {
            directory: &out,
            binary: false,
        },
        GcSampling::CReplay,
    )
    .unwrap();
    let traffic = raw_exec_counters() - before;
    eprintln!("long GC replay {traffic:?}");
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (9, 1, 2)
    );
    // C 1.5.0 serial, gc_811/general with only NVMCInterval changed to 4.
    // Same 64-sample error bounds as check_physcal above.
    let energy = fs::read_to_string(out.join("zvo_out_001.dat")).unwrap();
    let moments = fs::read_to_string(out.join("zvo_gc.dat")).unwrap();
    fs::remove_dir_all(work).unwrap();
    for (row, expected, abs, rel) in [
        (
            &energy,
            &[-4.692041079543993, -0.24815906569829163, 29.518625749859968][..],
            1e-13,
            1e-12,
        ),
        (
            &moments,
            &[3.40625, 14.0625, 2.4599609375][..],
            1e-14,
            1e-14,
        ),
    ] {
        let mut values = row.split_whitespace();
        for &want in expected {
            let got = values.next().unwrap().parse::<f64>().unwrap();
            assert!(
                numerical_comparison::within(got, want, abs, rel),
                "{got} vs {want}"
            );
        }
    }
}
