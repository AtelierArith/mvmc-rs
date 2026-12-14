//! C 1.5.0 near-zero guide. Replay C configurations and GPU proposals separately.
use super::*;
use crate::opt::physcal::projected_tests::upload_saved_samples;
use crate::opt::tests::close;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809")
}

fn numbers(text: &str) -> Vec<f64> {
    text.split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Base,
    Intersite,
    DoubleHops,
    Projected,
    Tiny,
    Cancel,
}

fn setup(
    backend: &mut CudaEngine,
    case: Case,
    walkers: usize,
) -> Result<(State, Measurement), String> {
    let input = root().join("namelist.def");
    let (path, params) = match case {
        Case::Base => (input, "zqp_opt.dat"),
        Case::Projected => {
            let path = edited_from(&input, "guide-projected", &[]);
            corrected::add_projection(&path, "guided");
            (path, "zqp_opt.dat")
        }
        Case::DoubleHops => {
            let path = edited_from(&input, "guide-double-hops", &[]);
            corrected::add_double_hops(&path);
            (path, "zqp_opt.dat")
        }
        Case::Intersite => {
            let path = edited_from(&input, "guide-intersite", &[]);
            add_intersite(&path);
            (path, "zqp_opt.dat")
        }
        Case::Tiny => (
            edited_from(
                &input,
                "guide-tiny",
                &[(
                    "modpara.def",
                    "DLanczosGuideEps 0.125",
                    "DLanczosGuideEps 1e20",
                )],
            ),
            "zqp_opt.dat",
        ),
        Case::Cancel => (
            edited_from(
                &input,
                "guide-cancel",
                &[("namelist.def", "qptransidx.def", "cancel_qptransidx.def")],
            ),
            "cancel.dat",
        ),
    };
    let cfg = OptConfig {
        walkers: Some(walkers),
        warmup: Some(0),
        interval: Some(1),
        nsteps: 1,
        seed: Some(79),
        ..Default::default()
    };
    let model = Model::prepare_physcal(&path, &cfg, Some(&path.with_file_name(params)))?;
    if case != Case::Base {
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
    if case == Case::Projected {
        corrected::check_projection(&model);
        assert_eq!(model.ne, 1);
    } else {
        assert_eq!((model.ns, model.ne, model.nq), (4, 1, 4));
    }
    if matches!(case, Case::Intersite | Case::DoubleHops | Case::Projected) {
        // One electron per spin makes the Hund energy zero here. The
        // four-electron corrected case checks its nonzero contribution.
        assert!(!model.data.coulomb_inter_terms.is_empty());
        assert!(!model.data.hund_terms.is_empty());
    }
    let ops = Operators::prepare(&model)?;
    let mut state = State::prepare_with_derivatives(backend, model, &cfg, false)?;
    state.resident.delayed_updates = false;
    state.initialize(backend)?;
    let m = Measurement::prepare(backend, ops, &state, false)?;
    Ok((state, m))
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_guide_c_saved_observations() {
    with_runtime(0, |backend| {
        for (case, state_file, prefix, suffix) in [
            (Case::Base, "state.txt", "zvo_", "_001.dat"),
            (Case::Intersite, "state.txt", "zvo_", "_001.dat"),
            (Case::DoubleHops, "state.txt", "zvo_", "_001.dat"),
            (Case::Projected, "state.txt", "zvo_", "_001.dat"),
            (
                Case::Tiny,
                "tiny_weights_state.txt",
                "tiny_weights_",
                ".dat",
            ),
            (Case::Cancel, "cancel_state.txt", "cancel_", ".dat"),
        ] {
            let file = |kind: &str| format!("{prefix}{kind}{suffix}");
            // Interactions change only the measured Hamiltonian. The C run
            // uses the same saved states and guide weights as the base case.
            let common = if case == Case::Projected {
                corrected::projected_dir("guided")
            } else {
                root().join("expected")
            };
            let measured = match case {
                Case::Intersite => root().join("intersite/guided"),
                Case::DoubleHops => root().join("double_hops/guided"),
                _ => common.clone(),
            };
            let expected =
                |kind: &str| numbers(&fs::read_to_string(measured.join(file(kind))).unwrap());
            let state_txt = fs::read_to_string(common.join(state_file)).unwrap();
            let ele = state_txt
                .lines()
                .next()
                .unwrap()
                .strip_prefix("ele_idx ")
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse::<i32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(ele.len(), 512);
            let (state, mut m) = setup(backend, case, 256)?;
            if matches!(case, Case::DoubleHops | Case::Projected) {
                corrected::split_double_hops(&state, &mut m);
            }
            upload_saved_samples(backend, &state, &ele);
            if case == Case::Projected {
                corrected::check_saved_counts(backend, &state, &state_txt);
            }
            let before = raw_exec_counters();
            with_raw_exec(backend, "guide.c_saved", |exec| m.observe(exec, &state, 0)).unwrap();
            let counts = raw_exec_counters() - before;
            assert_eq!(
                (
                    counts.upload_calls,
                    counts.download_calls,
                    counts.synchronizations
                ),
                (0, 0, 1)
            );
            let result = m.result(backend, &state)?;
            let ls = result.lanczos.unwrap();
            let oracle = numbers(&fs::read_to_string(common.join(file("nzguide"))).unwrap());
            check_diagnostic(ls.guide.as_deref().unwrap(), &oracle);
            let out = expected("out");
            close(
                "weighted energy",
                &[result.energy, result.energy_second_moment],
                &[out[0], out[2]],
                2e-12,
                2e-12,
            );
            if case == Case::Tiny {
                continue;
            }
            if matches!(
                case,
                Case::Base | Case::Intersite | Case::DoubleHops | Case::Projected
            ) {
                // Same bound as the independent Laplace-expansion test for the
                // two-hop products, including the weighted block reductions.
                close(
                    "weighted QQQQ",
                    &ls.moments,
                    &expected("ls_qqqq"),
                    5e-11,
                    5e-11,
                );
                close(
                    "first step",
                    &[ls.estimate.energy, ls.estimate.variance, ls.estimate.alpha],
                    &expected("ls_out"),
                    5e-11,
                    5e-11,
                );
            }
            let text = fs::read_to_string(measured.join(file("ls_support"))).unwrap();
            let support = numbers(text.lines().last().unwrap());
            let s = ls.support;
            assert_eq!(s.status, SupportStatus::Pass);
            assert_eq!((s.sample_count, s.block_count), (support[0] as usize, 16));
            close(
                "weighted support",
                &[
                    s.total_weight,
                    s.effective_sample_count,
                    s.m02.re,
                    s.m11.re,
                    s.delta2.re,
                    s.standard_error2,
                    s.score2,
                ],
                &[
                    support[2],
                    support[3],
                    support[4],
                    support[6],
                    support[8],
                    support[11],
                    support[12],
                ],
                5e-11,
                5e-11,
            );
        }
        Ok(())
    })
    .unwrap();
}
fn rng_words(backend: &mut CudaEngine, state: &mut State, n: usize) -> Vec<u32> {
    with_raw_exec(backend, "guide.rng", |exec| {
        let mut buffer = exec.alloc_bytes(n * 4)?;
        state.resident.rng.fill_u32(exec, &mut buffer, n)?;
        download(exec, &buffer, n)
    })
    .unwrap()
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_guide_replays_every_move_through_projected_nodes() {
    with_runtime(0, |backend| {
        for case in [Case::Base, Case::Cancel, Case::Projected] {
            let cancel = case == Case::Cancel;
            let name = if cancel {
                "cancel_rows.dat"
            } else {
                "guide_rows.dat"
            };
            let dir = if case == Case::Projected {
                root().join("projected/guided")
            } else {
                root().join("expected")
            };
            let text = fs::read_to_string(dir.join(name)).unwrap();
            let rows: Vec<_> = text
                .lines()
                .filter(|line| !line.starts_with('#'))
                .map(numbers)
                .collect();
            assert_eq!(rows.len(), 16);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row.len(), 11);
                assert_eq!((row[0] as usize, row[1] as usize), (i / 4, i % 4));
            }
            let (mut state, m) = setup(backend, case, 16)?;
            let (mut oracle, _) = setup(backend, case, 16)?;
            assert_eq!(
                state.resident.snapshot(backend)?.ele,
                oracle.resident.snapshot(backend)?.ele
            );
            let mut config: Vec<_> = (0..16).flat_map(|k| [k / 4, k % 4]).collect();
            upload_saved_samples(backend, &state, &config);
            let initial = state.resident.snapshot(backend)?;
            let logs = rows.iter().map(|row| row[5]).collect::<Vec<_>>();
            // Two electrons give scalar Pfaffians, then four or twelve weighted terms
            // and a logarithm. Include the projection only in the saved log.
            close("guide rebuild", &initial.logip, &logs, 2e-13, 2e-13);
            with_raw_exec(backend, "guide.rows", |exec| m.observe(exec, &state, 0)).unwrap();
            let guide = m.lanczos.as_ref().unwrap().weighted.as_ref().unwrap();
            let weights = with_raw_exec(backend, "guide.weights", |exec| {
                download::<f64>(exec, &guide.weights, 16)
            })
            .unwrap();
            state.resident.check_status(backend)?;
            close(
                "importance",
                &weights,
                &rows.iter().map(|r| r[9]).collect::<Vec<_>>(),
                0.,
                2e-12,
            );
            if cancel {
                assert!(weights[0].abs() <= f64::MIN_POSITIVE);
            }
            let index = |e: &[i32]| (4 * e[0] + e[1]) as usize;
            for step in 0..17 {
                let words = if step == 0 {
                    // Hop the up electron to the first hole with u=0. In the
                    // cancellation case walkers 0 and 4 leave and enter P=0.
                    let words = vec![0; 16 * 5];
                    state.resident.advance_with_tape(backend, &words)?;
                    words
                } else {
                    let words = rng_words(backend, &mut oracle, 16 * 5);
                    state.resident.advance(backend)?;
                    words
                };
                // One electron per spin, so word 2 selects one of three holes.
                // C vmcmake_real.c accepts a finite exponential strictly above u.
                let mut next = config.clone();
                let mut accepted = vec![0; 16];
                for (walker, packet) in words.as_chunks::<5>().0.iter().enumerate() {
                    let e = &mut next[2 * walker..2 * walker + 2];
                    let spin = (packet[1] >> 31) as usize;
                    let old = e[spin];
                    let before = &rows[index(e)];
                    let hole = (packet[2] % 3) as i32;
                    e[spin] = hole + i32::from(hole >= old);
                    let after = &rows[index(e)];
                    let h = (after[7] - before[7]) + (after[5] - before[5]);
                    let ratio = (2. * h).exp();
                    let u = packet[4] as f64 / 4294967296.;
                    assert!((ratio - u).abs() > 1e-9);
                    if ratio.is_finite() && ratio > u {
                        accepted[walker] = 1;
                    } else {
                        e[spin] = old;
                    }
                }
                let got = state.resident.snapshot(backend)?;
                assert_eq!(got.ele, next, "{name} step {step}");
                assert_eq!(state.resident.accepted(backend)?, accepted);
                if step == 0 && cancel {
                    assert_eq!(&got.ele[0..2], &[1, 0]);
                    assert_eq!(&got.ele[8..10], &[0, 0]);
                }
                // At most 17 successive rank updates of two-electron planes.
                let want = next
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|e| logs[index(e)])
                    .collect::<Vec<_>>();
                close("guide trajectory", &got.logip, &want, 2e-12, 2e-12);
                config = next;
            }
            assert_eq!(
                rng_words(backend, &mut state, 32),
                rng_words(backend, &mut oracle, 32)
            );
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_guide_repeats_resident_windows() {
    let path = edited_from(
        &root().join("namelist.def"),
        "guide-windows",
        &[(
            "modpara.def",
            "NLanczosSupportMode 0",
            "NLanczosSupportMode 1",
        )],
    );
    let run = || {
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let result = run_gpu_phys_cal_from_namelist(
            &path,
            PhysCalConfig {
                walkers: Some(32),
                nsamples: Some(20),
                warmup: Some(24),
                interval: Some(6),
                seed: Some(79),
                opt_para: Some(path.with_file_name("zqp_opt.dat")),
                ..Default::default()
            },
        )
        .unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!("Guide 32 x 20 {:?} {traffic:?}", start.elapsed());
        let first = result.lanczos.unwrap();
        let stats = numbers(first.guide.as_deref().unwrap());
        assert_eq!(stats[1] as usize, 640);
        assert!(stats[2] > 0. && stats[2] < 640.);
        (first.moments, stats, traffic)
    };
    let (a, sa, ta) = run();
    let (b, sb, tb) = run();
    assert_eq!(ta.download_calls, tb.download_calls);
    close("repeated guided QQQQ", &a, &b, 1e-13, 1e-13);
    close("repeated guide diagnostic", &sa, &sb, 0., 1e-13);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn check_diagnostic(line: &str, oracle: &[f64]) {
    let diagnostic = numbers(line);
    assert_eq!(diagnostic.len(), 9);
    for j in 1..=4 {
        assert_eq!(diagnostic[j] as usize, oracle[j] as usize);
    }
    // Each weight uses four or twelve planes, log/exp and a projection.
    // The projected case reaches a cancellation ratio A/|P| of 260.
    close("nzguide", &diagnostic, oracle, 0., 2e-12);
}
