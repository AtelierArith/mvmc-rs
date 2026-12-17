//! Replay saved C 1.5.0 configurations separately from CUDA/XORWOW sampling.
use super::*;
use crate::opt::{physcal::projected_tests::upload_saved_samples, tests::close};
use tenferro_ext::raw_exec::RawExecCounters;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/corrected")
}

fn input_path(tag: &str) -> PathBuf {
    let root = fixture();
    let path = edited_from(&root.parent().unwrap().join("namelist.def"), tag, &[]);
    for file in [
        "namelist.def",
        "modpara.def",
        "greenone.def",
        "greentwo.def",
        "greentwoex.def",
    ] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
    }
    path
}

pub(super) fn prepare(
    backend: &mut CudaEngine,
    path: &Path,
    parameters: &str,
    walkers: usize,
    steps: usize,
) -> Result<(State, Measurement), String> {
    let config = OptConfig {
        seed: Some(79),
        walkers: Some(walkers),
        nsteps: steps,
        warmup: Some(24),
        interval: Some(6),
        ..Default::default()
    };
    let model = Model::prepare_physcal(path, &config, Some(&path.with_file_name(parameters)))?;
    let ops = Operators::prepare(&model)?;
    let mut state = State::prepare_with_derivatives(backend, model, &config, false)?;
    state.resident.delayed_updates = false;
    state.initialize(backend)?;
    let m = Measurement::prepare(backend, ops, &state, false)?;
    Ok((state, m))
}

pub(super) fn resident_only(traffic: RawExecCounters) {
    assert_eq!(
        traffic,
        RawExecCounters {
            scopes: 1,
            synchronizations: 1,
            ..Default::default()
        }
    );
}

fn values(path: &Path) -> Vec<f64> {
    fs::read_to_string(path)
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_corrected_replays_c_samples() {
    with_runtime(0, |backend| {
        #[derive(Clone, Copy, PartialEq)]
        enum Interaction {
            Local,
            Intersite,
            DoubleHops,
            Projected,
        }
        use Interaction::*;
        for (name, parameters, interaction) in [
            ("expected", "zqp_opt.dat", Local),
            ("nodal", "cancel.dat", Local),
            ("four", "zqp_opt.dat", Local),
            ("four", "zqp_opt.dat", Intersite),
            ("four", "zqp_opt.dat", DoubleHops),
            ("nodal", "cancel.dat", DoubleHops),
            ("four", "zqp_opt.dat", Projected),
        ] {
            let path = if interaction == Projected {
                projected_input("corrected-replay").0
            } else if name == "four" {
                four_electron_input("corrected-replay")
            } else {
                input_path("corrected-replay")
            };
            if name == "nodal" {
                fs::copy(
                    path.with_file_name("cancel_qptransidx.def"),
                    path.with_file_name("qptransidx.def"),
                )
                .unwrap();
            }
            let base_dir = if interaction == Projected {
                projected_dir("corrected")
            } else {
                fixture().join(name)
            };
            // C uses the same samples and ordinary Greens for the same wavefunction.
            let dir = match interaction {
                Local | Projected => base_dir.clone(),
                Intersite => add_intersite(&path).join("corrected"),
                DoubleHops => add_double_hops(&path).join(if name == "nodal" {
                    "nodal"
                } else {
                    "corrected"
                }),
            };
            let samples = fs::read_to_string(base_dir.join("state.txt")).unwrap();
            let ele = samples
                .lines()
                .next()
                .unwrap()
                .strip_prefix("ele_idx ")
                .unwrap()
                .split_whitespace()
                .map(|n| n.parse::<i32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(ele.len(), if name == "four" { 1024 } else { 512 });
            if name == "nodal" {
                // The up-spin 1 → 0 transfer can reach the exact node (0,0)
                // as an intermediate even though it is absent from the sample.
                assert!(ele.as_chunks::<2>().0.contains(&[1, 0]));
                assert!(!ele.as_chunks::<2>().0.contains(&[0, 0]));
            }
            let (state, mut m) = prepare(backend, &path, parameters, 256, 1)?;
            let intersite = interaction != Local;
            assert_eq!(!state.model.data.coulomb_inter_terms.is_empty(), intersite);
            assert_eq!(!state.model.data.hund_terms.is_empty(), intersite);
            if interaction == Projected {
                check_projection(&state.model);
            }
            if matches!(interaction, DoubleHops | Projected) {
                split_double_hops(&state, &mut m);
            } else {
                // Exercise a short last tile on the 17² transfer pairs.
                let ls = m.lanczos.as_mut().unwrap();
                assert!(ls.tile > 53);
                ls.tile = 53;
            }
            upload_saved_samples(backend, &state, &ele);
            if interaction == Projected {
                check_saved_counts(backend, &state, &samples);
            }
            let before = raw_exec_counters();
            with_raw_exec(backend, "corrected.replay", |exec| {
                m.observe(exec, &state, 0)
            })
            .unwrap();
            resident_only(raw_exec_counters() - before);
            let result = m.result(backend, &state)?;
            check_result(result, &dir, &base_dir, false);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_corrected_keeps_windows_resident_and_repeats() {
    let path = input_path("corrected-windows");
    let run = |backend: &mut CudaEngine| {
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let (mut state, mut m) = prepare(backend, &path, "zqp_opt.dat", 32, 20)?;
        let prepared = raw_exec_counters();
        m.run(backend, &mut state)?;
        resident_only(raw_exec_counters() - prepared);
        let result = m.result(backend, &state)?;
        let traffic = raw_exec_counters() - before;
        eprintln!("Corrected 32 x 20 {:?} {traffic:?}", start.elapsed());
        let first = result.lanczos.unwrap();
        assert_eq!(first.support.sample_count, 640);
        Ok::<_, String>((
            state.resident.snapshot(backend)?.ele,
            first.corrected.unwrap(),
        ))
    };
    with_runtime(0, |backend| {
        let (a, left) = run(backend)?;
        let (b, right) = run(backend)?;
        assert_eq!(a, b);
        close("repeat one", &left.one, &right.one, 1e-13, 1e-13);
        close("repeat two", &left.two, &right.two, 1e-13, 1e-13);
        close(
            "repeat factored",
            &left.factored,
            &right.factored,
            1e-13,
            1e-13,
        );
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

pub(super) fn add_double_hops(path: &Path) -> PathBuf {
    let root = add_intersite(path).with_file_name("double_hops");
    let mut list = fs::read_to_string(path).unwrap();
    for (key, file) in [
        ("PairHop", "pairhop.def"),
        ("Exchange", "exchange.def"),
        ("InterAll", "interall.def"),
    ] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
        list.push_str(&format!("{key} {file}\n"));
    }
    fs::write(path, list).unwrap();
    root
}

pub(super) fn split_double_hops(state: &State, m: &mut Measurement) {
    let data = &state.model.data;
    let singles = data.transfer_terms.len();
    let doubles =
        data.pair_hop_terms.len() + 2 * data.exchange_terms.len() + data.inter_all_terms.len();
    assert_eq!((singles, doubles), (17, 12));
    // A 23-entry tile splits the first 29-term H² row within the
    // three-pair products. Check for a split inside four-pair products too.
    let ls = m.lanczos.as_mut().unwrap();
    assert!(ls.tile > 23);
    ls.tile = 23;
    let n = singles + doubles;
    assert!((singles..n)
        .any(|i| ((i * n + singles + 1)..((i + 1) * n)).any(|j| j.is_multiple_of(ls.tile))));
}

pub(super) fn projected_dir(kind: &str) -> PathBuf {
    fixture().with_file_name("projected").join(kind)
}

/// Add DH tables and variational translations to the mixed Hamiltonian.
pub(super) fn add_projection(path: &Path, kind: &str) {
    let root = add_double_hops(path).with_file_name("projected");
    let mut list = fs::read_to_string(path).unwrap();
    for (key, file) in [
        ("DH2", "dh2.def"),
        ("DH4", "dh4.def"),
        ("OptTrans", "opttrans.def"),
    ] {
        fs::copy(root.join(file), path.with_file_name(file)).unwrap();
        list.push_str(&format!("{key} {file}\n"));
    }
    fs::write(path, list).unwrap();
    fs::copy(
        root.join(kind).join("zqp_opt.dat"),
        path.with_file_name("zqp_opt.dat"),
    )
    .unwrap();
}

pub(in crate::opt::physcal) fn four_electron_input(tag: &str) -> PathBuf {
    let path = input_path(tag);
    for file in ["greentwo.def", "modpara.def", "zqp_opt.dat"] {
        fs::copy(fixture().join("four").join(file), path.with_file_name(file)).unwrap();
    }
    path
}

pub(super) fn projected_input(tag: &str) -> (PathBuf, PathBuf) {
    let path = four_electron_input(tag);
    add_projection(&path, "corrected");
    let restart = path.with_file_name("zqp_opt.dat");
    (path, restart)
}

pub(super) fn check_projection(model: &Model) {
    assert_eq!(
        (model.ns, model.n2, model.n4, model.nopt, model.nq),
        (4, 1, 1, 3, 12)
    );
    assert_eq!(model.nproj, model.ng + model.nj + 6 + 10);
    assert_eq!(model.dh.len(), 4 * (2 + 4));
    assert_eq!(model.fix.len(), 4);
    assert_eq!(model.weights.len(), 12);
    // The restart stores 16 alternating dyadic DH coefficients and three
    // OptTrans values distinct from the defaults in opttrans.def.
    let dh: Vec<_> = (1..=16)
        .map(|k| {
            let signed = f64::from(if k % 2 == 1 { k } else { -k });
            if k <= 6 {
                signed / 256.
            } else {
                signed * f64::from(k) / 2048.
            }
        })
        .collect();
    close(
        "DH2 and DH4",
        &model.parameters[model.ng + model.nj..model.nproj],
        &dh,
        0.,
        f64::EPSILON,
    );
    close(
        "OptTrans restart",
        &model.parameters[model.np - model.nopt..],
        &[1., -0.21875, 0.3125],
        0.,
        f64::EPSILON,
    );
}

/// Debug readback before the transfer-free measurement scope.
pub(super) fn check_saved_counts(backend: &mut CudaEngine, state: &State, saved: &str) {
    let expected = saved
        .lines()
        .find_map(|s| s.strip_prefix("ele_proj_cnt "))
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse::<i32>().unwrap())
        .collect::<Vec<_>>();
    let len = state.resident.sampler.geom.walkers * state.model.nproj;
    assert_eq!(expected.len(), len);
    let counts = with_raw_exec(backend, "projected.counts", |exec| {
        download::<i32>(exec, &state.buffers.counts, len)
    })
    .unwrap();
    for (w, (actual, reference)) in counts
        .chunks_exact(state.model.nproj)
        .zip(expected.chunks_exact(state.model.nproj))
        .enumerate()
    {
        assert_eq!(actual, reference, "C projection counts for sample {w}");
    }
}

fn check_energy_and_support(result: &PhysCalResult, dir: &Path, weights: Option<[f64; 2]>) {
    let energy = values(&dir.join("zvo_out_001.dat"));
    close(
        "energy moments",
        &[
            result.energy,
            result.energy_imag,
            result.energy_second_moment,
        ],
        &energy[..3],
        5e-11,
        5e-11,
    );
    let first = result.lanczos.as_ref().unwrap();
    assert_eq!(first.support.sample_count, 256);
    assert_eq!(first.support.status, SupportStatus::Pass);
    let support = fs::read_to_string(dir.join("zvo_ls_support_001.dat")).unwrap();
    let mut row: Vec<f64> = support
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(first.support.block_count, row[1] as usize);
    if let Some(weights) = weights {
        row[2..4].copy_from_slice(&weights);
    }
    close(
        "second-moment support",
        &[
            first.support.total_weight,
            first.support.effective_sample_count,
            first.support.m02.re,
            first.support.m02.im,
            first.support.m11.re,
            first.support.m11.im,
            first.support.delta2.re,
            first.support.delta2.im,
            first.support.relative_difference2,
            first.support.standard_error2,
            first.support.score2,
        ],
        &row[2..13],
        5e-11,
        5e-11,
    );
}

fn check_moments(result: &PhysCalResult, dir: &Path, weights: Option<[f64; 2]>) {
    check_energy_and_support(result, dir, weights);
    let first = result.lanczos.as_ref().unwrap();
    // As for the independent two-hop tests, allow for device contraction
    // and block summation before the normalized first-step combination.
    close(
        "QQQQ",
        &first.moments,
        &values(&dir.join("zvo_ls_qqqq_001.dat")),
        5e-11,
        5e-11,
    );
    close(
        "first step",
        &[
            first.estimate.energy,
            first.estimate.variance,
            first.estimate.alpha,
        ],
        &values(&dir.join("zvo_ls_out_001.dat")),
        5e-11,
        5e-11,
    );
}

pub(super) fn check_result(result: PhysCalResult, dir: &Path, base_dir: &Path, guided: bool) {
    check_moments(&result, dir, None);
    check_outputs(result, dir, base_dir, guided);
}

fn check_outputs(result: PhysCalResult, dir: &Path, base_dir: &Path, guided: bool) {
    let first = result.lanczos.unwrap();
    if guided {
        guide::check_diagnostic(
            first.guide.as_deref().unwrap(),
            &values(&dir.join("zvo_nzguide_001.dat")),
        );
        assert!(first.corrected.is_none());
        return;
    }
    assert!(first.guide.is_none());
    let corrected = first.corrected.unwrap();
    check_greens(
        base_dir,
        "",
        [
            (&result.green_one, &result.green_one_imag),
            (&result.green_two, &result.green_two_imag),
            (&result.green_two_ex, &result.green_two_ex_imag),
        ],
    );
    check_greens(
        dir,
        "ls_",
        [
            (&corrected.one, &corrected.one_imag),
            (&corrected.two, &corrected.two_imag),
            (&corrected.factored, &corrected.factored_imag),
        ],
    );
}

fn check_greens(dir: &Path, prefix: &str, greens: [(&[f64], &[f64]); 3]) {
    for ((name, width), (re, im)) in [("cisajs", 6), ("cisajscktalt", 10), ("cisajscktaltex", 2)]
        .into_iter()
        .zip(greens)
    {
        let data = values(&dir.join(format!("zvo_{prefix}{name}_001.dat")));
        assert_eq!(data.len(), re.len() * width);
        assert!(!re.is_empty());
        assert_eq!(re.len(), im.len());
        let actual: Vec<_> = re.iter().zip(im).flat_map(|(&r, &i)| [r, i]).collect();
        let expected: Vec<_> = data
            .chunks_exact(width)
            .flat_map(|row| &row[width - 2..])
            .copied()
            .collect();
        close(&format!("{prefix}{name}"), &actual, &expected, 5e-11, 5e-11);
    }
}

pub(super) fn complex_samples(dir: &Path) -> Vec<i32> {
    let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
    let ele: Vec<i32> = saved
        .lines()
        .next()
        .unwrap()
        .strip_prefix("ele_idx ")
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    assert_eq!(ele.len(), 256 * 4);
    ele
}

#[test]
#[ignore = "requires CUDA for complex translation projection"]
fn lanczos_complex_projected_replays_c_anchors() {
    // The C second-step fixture records unshifted M02 and M11 before
    // centering. Only these shared anchors and ordinary energy are used.
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/lanczos2_809/projected");
    let dir = root.join("expected");
    let path = edited_from(
        &root.join("namelist.def"),
        "complex-projected",
        &[("modpara.def", "NLanczosStep    2", "NLanczosStep    1")],
    );
    with_runtime(0, |backend| {
        let (state, m) = prepare(backend, &path, "zqp_opt.dat", 32, 8)?;
        assert!(state.model.complex && !state.model.fsz);
        assert_eq!(state.model.nq, 4);
        fsz_reject::replay(backend, &state, &m, &complex_samples(&dir));
        check_energy_and_support(&m.result(backend, &state)?, &dir, None);
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

fn edited_complex_input(tag: &str, edits: &[(&str, &str, &str)]) -> PathBuf {
    let root = fixture().with_file_name("complex");
    let source = root.join("namelist.def");
    let input = edited_from(&source, tag, edits);
    // The fixture shares operator tables with other C cases. Keep their
    // paths valid from the temporary directory.
    let mut namelist = String::new();
    for line in fs::read_to_string(&source).unwrap().lines() {
        let (key, file) = line.split_once(' ').unwrap();
        let path = if key == "ModPara" {
            input.with_file_name(file)
        } else {
            root.join(file)
        };
        namelist.push_str(&format!("{key} {}\n", path.display()));
    }
    fs::write(&input, namelist).unwrap();
    input
}

#[test]
#[ignore = "requires CUDA for complex normal-orbital modes 1 and 2"]
fn lanczos_complex_normal_replays_c_samples() {
    let root = fixture().with_file_name("complex");
    let dir = root.join("expected");
    let ele = complex_samples(&dir);
    let source = root.join("namelist.def");
    let mode_one = edited_complex_input(
        "ls-complex-one",
        &[("modpara.def", "NLanczosMode 2", "NLanczosMode 1")],
    );
    with_runtime(0, |backend| {
        // Both modes share the same first-step moments. Eight walkers
        // place each of the 16 support blocks across two windows.
        for (path, corrected, walkers) in [
            (&mode_one, false, 8),
            (&source, true, 256),
            (&source, true, 8),
        ] {
            let (state, mut m) = prepare(backend, path, "zqp_opt.dat", walkers, 256 / walkers)?;
            assert!(state.model.complex && !state.model.fsz && !state.model.repair.enabled);
            assert!(state
                .model
                .data
                .transfer_terms
                .iter()
                .any(|t| t.value.im != 0.));
            assert!(state
                .model
                .data
                .inter_all_terms
                .iter()
                .any(|t| t.value.im != 0.));
            split_double_hops(&state, &mut m);
            fsz_reject::replay(backend, &state, &m, &ele);
            let result = m.result(backend, &state)?;
            let first = result.lanczos.as_ref().unwrap();
            assert_eq!(first.mode, SupportMode::Strict);
            assert!(first.guide.is_none());
            if corrected {
                assert!(first.corrected.as_ref().unwrap().complex);
                check_result(result, &dir, &dir, false);
            } else {
                assert!(first.corrected.is_none());
                check_moments(&result, &dir, None);
                check_greens(
                    &dir,
                    "",
                    [
                        (&result.green_one, &result.green_one_imag),
                        (&result.green_two, &result.green_two_imag),
                        (&result.green_two_ex, &result.green_two_ex_imag),
                    ],
                );
            }
        }
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(mode_one.parent().unwrap()).unwrap();
}

/// Dress each endpoint before summing, independently of the four Q G Q
/// blocks used on device. C supplies the fixed electron labels only.
#[test]
#[ignore = "requires CUDA for complex RBM corrected observables"]
fn lanczos_complex_rbm_corrected_matches_dressed_endpoints() {
    use super::complex_dh::{power, rbm_input};
    use crate::opt::complex_tests::Cpu as ComplexCpu;
    use mvmc_core::lanczos::{accumulate_lanczos_qqqq, lanczos_energy};

    let (path, cfg) = rbm_input(2);
    let mut list = fs::read_to_string(&path).unwrap();
    for (key, file) in [
        ("OneBodyG", "greenone.def"),
        ("TwoBodyG", "four/greentwo.def"),
        ("TwoBodyGEx", "greentwoex.def"),
    ] {
        list.push_str(&format!("\n{key} {}\n", fixture().join(file).display()));
    }
    fs::write(&path, list).unwrap();
    with_runtime(0, |backend| {
        let (state, mut m) = prepare(backend, &path, "params.dat", 32, 8)?;
        assert!(state.model.complex && state.model.nrbm > 0);
        // Split inside a row of the 17-term transfer table.
        m.lanczos.as_mut().unwrap().tile = 53;
        fsz_reject::replay(backend, &state, &m, &cfg);
        let first = m.result(backend, &state)?.lanczos.unwrap();
        let actual = first.corrected.unwrap().complex_values();
        let cpu = ComplexCpu::new(&state.model, &state.model.parameters);
        let d = &cpu.data;
        let psi = |row, k| power(d, &cpu.state, row, k);
        let rows = cfg
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| [a, b, c + 4, d + 4]);
        let mut moments = [Complex64::default(); 16];
        for row in rows.clone() {
            let norm = psi(row, 0);
            accumulate_lanczos_qqqq(
                &mut moments,
                1.,
                psi(row, 1) / norm,
                psi(row, 2) / norm,
                true,
            )
            .unwrap();
        }
        let alpha = lanczos_energy(&moments.map(|z| z / 256.), rows.len())
            .unwrap()
            .alpha;
        assert!(alpha.abs() > 1e-5);
        close("RBM alpha", &[first.estimate.alpha], &[alpha], 5e-11, 5e-11);
        let mut sums = [
            vec![Complex64::default(); d.green_one_terms.len()],
            vec![Complex64::default(); d.green_two_terms.len()],
            vec![Complex64::default(); d.green_two_ex_indices.len()],
        ];
        let mut weight = 0.;
        for row in rows {
            let norm = psi(row, 0);
            // Ratios use the original amplitude even when the moved
            // configuration is a node. Apply the rightmost operator first.
            let dress = |pairs: &[(i64, i64, u8)]| {
                let mut moved = row;
                for &(to, from, spin) in pairs.iter().rev() {
                    let shift = 4 * i32::from(spin);
                    let Some(i) = moved.iter().position(|&site| site == from as i32 + shift) else {
                        return Complex64::default();
                    };
                    if to != from && moved.contains(&(to as i32 + shift)) {
                        return Complex64::default();
                    }
                    moved[i] = to as i32 + shift;
                }
                (psi(moved, 0) + alpha * psi(moved, 1)) / norm
            };
            let q = dress(&[]);
            weight += q.norm_sqr();
            let one: Vec<_> = d
                .green_one_terms
                .iter()
                .map(|t| dress(&[(t.site1, t.site2, t.spin1.as_code())]))
                .collect();
            // C conjugates the left one-body factor, but leaves direct
            // two-body values unconjugated (lslocgrn.c).
            for (sum, g) in sums[0].iter_mut().zip(&one) {
                *sum += g.conj() * q;
            }
            for (sum, t) in sums[1].iter_mut().zip(&d.green_two_terms) {
                *sum += dress(&[
                    (t.site1, t.site2, t.spin1.as_code()),
                    (t.site3, t.site4, t.spin3.as_code()),
                ]) * q;
            }
            for (sum, &(a, b)) in sums[2].iter_mut().zip(&d.green_two_ex_indices) {
                *sum += one[a].conj() * one[b];
            }
        }
        for (family, (got, reference)) in actual.iter().zip(sums).enumerate() {
            assert_eq!(got.len(), reference.len());
            assert!(reference.iter().any(|v| v.im.abs() > 1e-5 * weight));
            for (i, (z, total)) in got.iter().zip(reference).enumerate() {
                let expected = total / weight;
                // Same bound as check_greens for the four-site C fixtures.
                assert!(
                    (*z - expected).norm() <= 5e-11 * (1. + expected.norm()),
                    "family {family} term {i}: {z} vs {expected}"
                );
            }
        }
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for weighted C first-step and Q G Q replay"]
fn lanczos_reweight_normal_matches_c_blocks_and_corrected_greens() {
    with_runtime(0, |backend| {
        for complex in [false, true] {
            let (path, dir) = if complex {
                (
                    edited_complex_input("complex-weighted", &[]),
                    fixture().with_file_name("complex").join("expected"),
                )
            } else {
                (input_path("real-weighted"), fixture().join("expected"))
            };
            let mp = path.with_file_name("modpara.def");
            fs::write(&mp, fs::read_to_string(&mp).unwrap() + "\nreweight 1\n").unwrap();
            let (state, m) = prepare(backend, &path, "zqp_opt.dat", 64, 5)?;
            let sampler = &state.resident.sampler;
            let n = sampler.geom.n;
            let mut ele: Vec<i32> = fs::read_to_string(dir.join("state.txt"))
                .unwrap()
                .lines()
                .next()
                .unwrap()
                .strip_prefix("ele_idx ")
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(ele.len(), 256 * n);
            // Within C's first 16-sample block replace A,B,B by A,A,B and
            // use weights 1,1,4 instead of 2,2,2. Every block and normalized
            // observable still equals the C fixture. The total is twice the
            // count so an accidental count divisor cannot pass.
            assert_ne!(ele[4 * n..5 * n], ele[5 * n..6 * n]);
            assert_eq!(ele[5 * n..6 * n], ele[6 * n..7 * n]);
            ele.copy_within(4 * n..5 * n, 5 * n);
            // Prefix a window of skipped samples. A finite +1000 log
            // shift makes exp(-2000) vanish before any operator is read.
            let windows = std::iter::once(&ele[..64 * n]).chain(ele.chunks_exact(64 * n));
            for (window, batch) in windows.enumerate() {
                upload_saved_samples(backend, &state, batch);
                with_raw_exec(backend, "weighted.saved", |exec| {
                    let mut logs = download::<f64>(exec, &sampler.logip, 64)?;
                    for (i, log) in logs.iter_mut().enumerate() {
                        if window == 0 {
                            *log += 1000.;
                            continue;
                        }
                        let weight: f64 = match (window - 1) * 64 + i {
                            4 | 5 => 1.,
                            6 => 4.,
                            _ => 2.,
                        };
                        *log -= 0.5 * weight.ln();
                    }
                    // SAFETY: one sampled log amplitude per walker.
                    unsafe { exec.upload(exec.ptr(&sampler.logip)?, &logs) }
                })
                .unwrap();
                let before = raw_exec_counters();
                with_raw_exec(backend, "weighted.observe", |exec| {
                    m.observe(exec, &state, window)
                })
                .unwrap();
                resident_only(raw_exec_counters() - before);
            }
            let result = m.result(backend, &state)?;
            // Sum of squares is 253*4 + 1 + 1 + 16.
            check_moments(&result, &dir, Some([512., 512. * 512. / 1030.]));
            check_outputs(result, &dir, &dir, false);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
        Ok(())
    })
    .unwrap();
}
