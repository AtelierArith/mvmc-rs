//! Independent C 1.5.0 canonical pilot, coefficient and final streams.
mod cache;
mod compaction;
mod independent;
mod moments;
mod multichain;
mod pilot;
mod spin20;
mod wide;
use super::stabilized::{CanonicalLanczos, CanonicalReport, Diagnostics};
use num_complex::Complex64 as C;
use tenferro_ext::raw_exec::{raw_exec_counters, with_raw_exec, Arg};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
pub(crate) use wide::cyclic_input;

#[test]
#[ignore = "requires CUDA"]
fn stabilized_canonical_scaled_phase() {
    // Canonical restart synchronization rescales the Slater parameters.
    // Supply a packed plane to test the same scaled primitive as GC, with
    // a zero, a nonfinite pivot, and an ordinary pivot as controls.
    let big = 1.5 * (2. / f64::MIN_POSITIVE);
    let mut model = vec![0.; 4];
    let mut table = mvmc_core::SlaterMatrixData::zeros(1, 2, 1, true);
    let plane = &mut table.slater_elm;
    for col in 0..4 {
        for row in 0..4 {
            let z = match (row.min(col), row.max(col)) {
                (0, 2) => C::new(big, -big),
                (0, 3) => C::new(f64::INFINITY, 1.),
                (1, 3) => C::new(3., 4.),
                _ => C::ZERO,
            };
            plane.set(0, row, col, if row > col { -z } else { z });
        }
    }
    crate::stabilized::pack_planes(&mut model, &table, true, &[C::ONE]).unwrap();
    let source = crate::stabilized::canonical_kernel(2).0;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut values = [0f64; 4 * 4 * 4];
    with_raw_exec(&mut engine, "stabilized.scaled_phase", |exec| {
        let module = crate::load_module(exec, &source, &["stabilized_base"])?;
        let table = exec.alloc_f64(values.len())?;
        // SAFETY: two masks per spin on two sites give four keys. Every key
        // initializes four powers, each containing phase, log and log error.
        unsafe {
            let packed = exec.upload_f64(&model)?;
            let masks = exec.upload_f64(&[1., 2.])?;
            let before = raw_exec_counters();
            exec.launch(
                module.function("stabilized_base")?,
                (4, 1, 1),
                32,
                0,
                &[
                    Arg::P(exec.ptr(&packed)?),
                    Arg::I(1),
                    Arg::I(2),
                    Arg::I(2),
                    Arg::I(0),
                    Arg::P(exec.ptr(&masks)?),
                    Arg::P(exec.ptr(&table)?),
                    Arg::I(0),
                ],
            )?;
            assert_eq!(raw_exec_counters() - before, Default::default());
            exec.download(&mut values, exec.ptr(&table)?)
        }
    })
    .unwrap();
    let [large, node, invalid, ordinary] = values.as_chunks::<16>().0 else {
        unreachable!()
    };
    assert!(node[0].abs() + node[1].abs() <= f64::EPSILON && node[2] == f64::NEG_INFINITY);
    assert!(invalid[..3].iter().all(|v| !v.is_finite()), "{invalid:?}");
    let unit = std::f64::consts::FRAC_1_SQRT_2;
    for (actual, phase, log) in [
        (ordinary, C::new(0.6, 0.8), 5f64.ln()),
        (
            large,
            C::new(unit, -unit),
            1023.5 * std::f64::consts::LN_2 + 1.5f64.ln(),
        ),
    ] {
        // Pivot and one-term sum normalization plus the two log additions.
        assert!(
            (C::new(actual[0], actual[1]) - phase).norm() <= 8. * f64::EPSILON,
            "got {:?}, expected {phase} log {log}",
            &actual[..3]
        );
        assert!((actual[2] - log).abs() <= 8. * f64::EPSILON * log.abs());
    }
}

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

struct Case {
    name: &'static str,
    d: usize,
    expected_powers: Vec<f64>,
    scales: Vec<f64>,
    coeff: Vec<f64>,
    report: Vec<f64>,
    moments: Vec<f64>,
    trace: Vec<u64>,
}

impl Case {
    fn new(name: &'static str, d: usize, moments: &str, report: &str, state: &str) -> Self {
        assert!((2..=3).contains(&d));
        // Four (phase, log_abs) triples per configuration.
        // Poison unused states and powers.
        let mut expected_powers = vec![f64::NAN; 256 * 12];
        let mut rows = moments.lines();
        for key in 0usize..256 {
            if ((key & 15).count_ones(), (key >> 4).count_ones()) != (2, 2) {
                continue;
            }
            let mut fields = rows.next().unwrap().split_whitespace();
            assert_eq!(fields.next(), Some("amplitude"));
            assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), key);
            let start = 12 * key;
            for x in &mut expected_powers[start..start + 3 * (d + 1)] {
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
        let scales = read("scales");
        assert_eq!(scales.len(), d + 1);
        let coeff = read("coeff");
        assert_eq!(coeff.len(), 2 * d);
        let summary = report
            .lines()
            .find(|s| !s.starts_with('#'))
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(summary.len(), 11);
        let mut packed = Vec::new();
        for _ in 0..d * (d + 1) / 2 {
            let entry = read("moment");
            assert_eq!(entry.len(), 8);
            packed.extend(entry);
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
            expected_powers,
            scales,
            coeff,
            report: summary,
            moments: packed,
            trace,
        }
    }
}

fn cases() -> [Case; 7] {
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
        case!("projected2", 3, "809", "projected2.state"),
        case!("opttrans2", 3, "809", "opttrans2.state"),
        case!("projection-high", 3, "range_817", "projection-high.state"),
        case!("projection-low", 3, "range_817", "projection-low.state"),
    ]
}

#[test]
fn c_power_tables_cover_both_exponent_tails() {
    let [_, _, _, _, _, high, low] = cases();
    let logs = |c: &Case| {
        c.expected_powers
            .as_chunks::<12>()
            .0
            .iter()
            .map(|v| v[2])
            .collect::<Vec<_>>()
    };
    assert!(logs(&high).iter().any(|&x| x > f64::MAX.ln()));
    assert!(logs(&low).iter().any(|&x| x < f64::from_bits(1).ln()));
}

fn check_numeric(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    let mut delta = 0f64;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        // C 1.5 stabilized fixture policy. Moment entries sum 256
        // rounded complex products with logs up to +/-834.
        delta = delta.max((a - b).abs());
        assert!(
            (a - b).abs() <= 2e-12 + 2e-13 * b.abs(),
            "{label} entry {i}: {a} vs {b}"
        );
    }
    println!("{label} maximum absolute error {delta:.3e}");
}

fn packed_moments(diag: &Diagnostics, d: usize) -> Vec<f64> {
    let matrices = &diag.matrices;
    let mut sums = vec![C::ZERO; 3 * d * d];
    for block in matrices.chunks_exact(sums.len()) {
        for (s, &x) in sums.iter_mut().zip(block) {
            *s += x;
        }
    }
    // Compare all four C packed quantities, including both directions
    // of the raw Hamiltonian before symmetrization in the shared fit.
    let mut packed = Vec::new();
    for i in 0..d {
        for j in i..d {
            let ij = i + d * j;
            for z in [
                sums[ij],
                sums[d * d + ij],
                sums[d * d + j + d * i],
                sums[2 * d * d + ij],
            ] {
                packed.extend([z.re, z.im]);
            }
        }
    }
    packed
}

impl Case {
    fn check_fit(&self, report: &CanonicalReport, diag: &Diagnostics) {
        let fit = &report.fit;
        let packed = packed_moments(diag, self.d);
        check_numeric("moments", &packed, &self.moments);
        check_numeric("pilot", &diag.scales, &self.scales);
        let coeff = fit
            .coeff
            .iter()
            .flat_map(|z| [z.re, z.im])
            .collect::<Vec<_>>();
        check_numeric("fit", &coeff, &self.coeff);
        let stats = &report.statistics;
        let ess = report.effective_samples;
        let tau = report.tau_int;
        let values = [
            stats.energy.re,
            stats.energy_se,
            stats.variance.re,
            stats.variance_se,
            stats.energy.im,
            stats.variance.im,
            tau,
            ess,
            fit.rank as f64,
            fit.condition,
            fit.residual,
        ];
        check_numeric("energy and variance", &values[..6], &self.report[..6]);
        check_numeric(
            "sampling and GEVP diagnostics",
            &values[6..],
            &self.report[6..],
        );
        assert_eq!(fit.rank as f64, self.report[8]);
        assert!(fit.residual < 1e-12);
    }
}

fn load(case: &Case) -> mvmc_core::ExpertModeData {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lanczos2_809")
        .join(if case.name.starts_with("complex") {
            "complex"
        } else if case.name == "opttrans2" {
            "../stabilized_809/opttrans"
        } else if case.name == "projected2" {
            "projected"
        } else {
            "real"
        });
    let mut data = mvmc_core::prepare_phys_cal_from_namelist(
        base.join("namelist.def"),
        base.join("zqp_opt.dat"),
        "cmp",
        None,
    )
    .unwrap()
    .data;
    data.modpara.lanczos_step = case.d as i64 - 1;
    data.modpara.lanczos_estimator_mode = 1;
    if case.name.starts_with("projection-") {
        data.gutzwiller_terms[0].value = C::from(if case.name == "projection-high" {
            400.
        } else {
            -400.
        });
    }
    data
}

fn real_restart(name: &str) -> Result<CanonicalLanczos, String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809/real_restart");
    CanonicalLanczos::from_namelist(dir.join("namelist.def"), dir.join(name))
}

#[test]
fn stabilized_real_restart_rejects_imaginary_full_weight_before_cuda() {
    let error = real_restart("imaginary_weight.dat")
        .err()
        .expect("nonreal projection accepted");
    assert!(error.contains("real full projection weights"), "{error}");
}

#[test]
#[ignore = "requires CUDA for C real stabilized restart with imaginary orbitals"]
fn stabilized_real_restart_matches_c_chains_and_fit() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let model = real_restart("real_weight.dat").unwrap();
    let [case, ..] = cases();
    assert_eq!(case.name, "real2");
    let mut diag = Diagnostics::default();
    let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
    assert_eq!(diag.trace, case.trace);
    case.check_fit(&report, &diag);
}

#[test]
#[ignore = "requires CUDA for real Slater normalization after complex restart"]
fn stabilized_real_restart_normalizes_before_selecting_real_orbitals() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut data = mvmc_core::prepare_phys_cal_from_namelist(
        root.join("lanczos2_809/real/namelist.def"),
        root.join("stabilized_809/real_restart/large_slater.dat"),
        "real",
        None,
    )
    .unwrap()
    .data;
    data.modpara.lanczos_estimator_mode = 1;
    let model = CanonicalLanczos::prepare(data).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut diag = Diagnostics::default();
    model.execute(&mut engine, None, Some(&mut diag)).unwrap();
    // C probe, occupation 53 (up 0101, down 0011), compact row 1.
    // The overall scale cancels from energy and is visible here.
    check_numeric(
        "real restart base amplitude",
        &diag.powers[12..15],
        &[1., 0., -2.9493902909993333],
    );
}

#[test]
fn stabilized_opttrans_checks_all_planes_before_allocation() {
    let cases = cases();
    let mut data = load(cases.iter().find(|c| c.name == "opttrans2").unwrap());
    assert_eq!((data.n_qp_opt_trans, data.modpara.nmp_trans), (3, -4));
    assert_eq!(data.qp_opt_trans_sgn[1][3], -1);
    assert!(data.opt_trans.iter().any(|w| w.im.abs() > 0.1));
    CanonicalLanczos::prepare(data.clone()).unwrap();
    data.opt_trans.pop();
    assert!(matches!(CanonicalLanczos::prepare(data), Err(e) if e.contains("sector count")));
}

#[test]
fn stabilized_rejects_oversized_lattices_before_setup() {
    let mut data = load(&cases()[0]);
    data.modpara.nsite = super::stabilized::MAX_SITES + 1;
    assert!(matches!(CanonicalLanczos::prepare(data), Err(e) if e.contains("2..16383 sites")));
}

fn mobile16() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809/mobile16")
}

fn half_filled_input(namelist: &str) -> mvmc_core::ExpertModeData {
    let root = mobile16();
    mvmc_core::ExpertInput::parse_namelist(root.join(namelist))
        .unwrap()
        .prepare_phys_cal(
            Some(&root.join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data
}

#[test]
fn stabilized_independent_rejects_nonfinite_physical_row_before_cuda() {
    use std::fs;

    let root = mobile16();
    let dir = std::env::temp_dir().join(format!("cuda-independent-invalid-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(&root).unwrap() {
        let file = entry.unwrap();
        if file.path().extension().is_some_and(|ext| ext == "def") {
            fs::copy(file.path(), dir.join(file.file_name())).unwrap();
        }
    }
    let path = dir.join("interall.def");
    let rows = fs::read_to_string(&path)
        .unwrap()
        .replace("NInterAll 18", "NInterAll 19");
    fs::write(
        path,
        format!("{}\n0 0 1 0 0 0 1 0 nan 0\n", rows.trim_end()),
    )
    .unwrap();
    let result = CanonicalLanczos::from_namelist(
        dir.join("namelist_independent.def"),
        dir.join("initial.def"),
    );
    fs::remove_dir_all(dir).unwrap();
    let err = result.err().expect("invalid physical InterAll term");
    assert!(err.contains("InterAll row 18"), "{err}");
}

#[test]
fn stabilized_streamed_uses_one_row_per_sample() {
    for list in ["namelist.def", "namelist_independent.def"] {
        let data = half_filled_input(list);
        assert_eq!((data.modpara.nsite, data.modpara.nelec), (16, 8));
        let samples = data.modpara.nvmc_sample as usize;
        let model = CanonicalLanczos::prepare(data).unwrap();
        assert!(model.streamed);
        assert_eq!(model.keys, samples);
    }
}

#[test]
fn validates_four_site_input() {
    let mut data = load(&cases()[0]);
    CanonicalLanczos::prepare(data.clone()).unwrap();
    data.modpara.grand_canonical = true;
    assert!(CanonicalLanczos::prepare(data.clone()).is_err());
    data.modpara.grand_canonical = false;
    data.modpara.nvmc_sample = 257;
    assert!(CanonicalLanczos::prepare(data).is_err());
}
#[test]
#[ignore = "CUDA, scaled canonical Power-Lanczos fit and final chain"]
fn stabilized_moments_match_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in cases() {
        let data = load(&case);
        let projection = data.gutzwiller_terms[0].value.re;
        let model = CanonicalLanczos::prepare(data).unwrap();
        let mut diag = Diagnostics::default();
        for _ in 0..2 {
            let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            for k in 0..=case.d {
                let logs = case
                    .expected_powers
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|x| x[k * 3 + 2]);
                let max = logs.fold(f64::NEG_INFINITY, f64::max);
                // Scale out the on-site exponent for the base Pfaffian.
                // H can connect states with different projections, so
                // scale each later vector by its largest C component.
                let mut expanded = vec![f64::NAN; 256 * 12];
                let mut rows = diag.powers.as_chunks::<12>().0.iter();
                for (key, row) in expanded.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                    if (key & 15).count_ones() == 2 && (key >> 4).count_ones() == 2 {
                        *row = *rows.next().unwrap();
                    }
                }
                assert!(rows.next().is_none());
                let scaled = |table: &[f64]| {
                    table
                        .as_chunks::<12>()
                        .0
                        .iter()
                        .enumerate()
                        .filter(|(key, _)| {
                            (key & 15).count_ones() == 2 && (key >> 4).count_ones() == 2
                        })
                        .flat_map(|(key, row)| {
                            let scale = if k == 0 {
                                projection * (key & (key >> 4)).count_ones() as f64
                            } else {
                                max
                            };
                            let mag = (row[3 * k + 2] - scale).exp();
                            [row[3 * k] * mag, row[3 * k + 1] * mag]
                        })
                        .collect::<Vec<_>>()
                };
                check_numeric(
                    &format!("{} power {k}", case.name),
                    &scaled(&expanded),
                    &scaled(&case.expected_powers),
                );
            }
            for (i, (a, b)) in diag
                .trace
                .as_chunks::<3>()
                .0
                .iter()
                .zip(case.trace.as_chunks::<3>().0)
                .enumerate()
            {
                assert_eq!(a, b, "{} sample {i}", case.name);
            }
            case.check_fit(&report, &diag);
        }
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        let report = model.run(&mut engine).unwrap();
        let traffic = raw_exec_counters() - before;
        println!("{} {:?}, {traffic:?}", case.name, start.elapsed());
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (2, 2, 4)
        );
        assert_eq!(
            traffic.download_bytes,
            (16 * diag.matrices.len() + 37 * 8) as u64
        );
        case.check_fit(&report, &diag);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_variable_sampling_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (count, warm, interval, blocks, source) in [
        (
            45,
            0,
            3,
            15,
            include_str!("../../../tests/fixtures/stabilized_809/sampling45.dat"),
        ),
        (
            480,
            100,
            2,
            16,
            include_str!("../../../tests/fixtures/stabilized_809/sampling480.dat"),
        ),
    ] {
        let mut data = load(&cases()[0]);
        data.modpara.nvmc_sample = count;
        data.modpara.nvmc_warmup = warm;
        data.modpara.nvmc_interval = interval;
        let model = CanonicalLanczos::prepare(data).unwrap();
        let mut diag = Diagnostics::default();
        let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
        assert_eq!((report.samples, report.blocks), (count as usize, blocks));
        assert_eq!(diag.trace.len(), 6 * report.samples);
        let s = report.statistics;
        let values = [
            s.energy.re,
            s.energy_se,
            s.variance.re,
            s.variance_se,
            s.energy.im,
            s.variance.im,
            report.tau_int,
            report.effective_samples,
            report.fit.rank as f64,
            report.fit.condition,
            report.fit.residual,
        ];
        let expected: Vec<f64> = source
            .lines()
            .last()
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        check_numeric("C variable schedule", &values, &expected);
        assert_eq!(report.fit.rank, expected[8] as usize);
        eprintln!(
            "{count} samples maximum absolute error {}",
            values
                .iter()
                .zip(expected)
                .map(|(x, y)| (x - y).abs())
                .fold(0f64, f64::max)
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_independent_operators_match_c() {
    check_independent_operators(false, false);
}

#[test]
#[ignore = "requires CUDA; forced streaming of both independent C operators"]
fn stabilized_streamed_independent_operators_match_c() {
    check_independent_operators(true, false);
}

fn check_independent_operators(streamed: bool, pair: bool) {
    use std::{fs, path::Path};
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let input = fixtures.join("lanczos2_809/real");
    let oracle = fixtures.join("stabilized_809");
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (kind, operator) in [("LsTrans", "trans.def"), ("LsInterAll", "interall.def")] {
        let dir = std::env::temp_dir().join(format!(
            "cuda-independent-{kind}-{streamed}-{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        for entry in fs::read_dir(&input).unwrap() {
            let from = entry.unwrap();
            if from.path().is_file() {
                fs::copy(from.path(), dir.join(from.file_name())).unwrap();
            }
        }
        fs::copy(oracle.join("interall.def"), dir.join("interall.def")).unwrap();
        let params = dir.join("modpara.def");
        let controls = fs::read_to_string(&params).unwrap().replace(
            "NLanczosStep    2",
            "NLanczosStep 1\nNLanczosEstimatorMode 1",
        );
        fs::write(params, controls).unwrap();
        let list = dir.join("namelist.def");
        let physical = fs::read_to_string(&list)
            .unwrap()
            .replace("CoulombIntra  coulombintra.def", "InterAll interall.def");
        fs::write(&list, format!("{physical}{kind} {operator}\n")).unwrap();
        let restart = dir.join("zqp_opt.dat");
        let model = if streamed {
            let data = mvmc_core::ExpertInput::parse_namelist(list)
                .unwrap()
                .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
                .unwrap()
                .data;
            CanonicalLanczos::prepare_with_limit(data, 0).unwrap()
        } else {
            CanonicalLanczos::from_namelist(list, restart).unwrap()
        };
        assert_eq!(model.streamed, streamed);
        fs::remove_dir_all(dir).unwrap();
        let expected =
            report_fields(&fs::read_to_string(oracle.join(format!("{kind}.dat"))).unwrap());
        if streamed {
            let trace = fs::read_to_string(oracle.join(format!("{kind}.state")))
                .unwrap()
                .split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect::<Vec<_>>();
            let (report, _) = streamed_replay_mode(&mut engine, &model, 2, &trace, kind, pair);
            check_independent_report(kind, &report, &expected);
            continue;
        }
        for _ in 0..2 {
            let start = std::time::Instant::now();
            let before = raw_exec_counters();
            let report = model.run(&mut engine).unwrap();
            let traffic = raw_exec_counters() - before;
            eprintln!("{kind} {:?} {traffic:?}", start.elapsed());
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (2, 2, 4)
            );
            assert_eq!(traffic.download_bytes, 3368);
            check_independent_report(kind, &report, &expected);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_projected_and_spin_sectors_match_c() {
    use std::{fs, path::Path};
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, input, restart) in [
        ("six", "complex_uhf/hubbard_chain_real/input", "initial.def"),
        ("spin", "lanczos2_809/spin", "zqp_opt.dat"),
        (
            "eight",
            "native13_initialization/inputs/HubbardTetragonal",
            "initial.def",
        ),
    ] {
        let dir = std::env::temp_dir().join(format!("cuda-sector-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for entry in fs::read_dir(fixtures.join(input)).unwrap() {
            let from = entry.unwrap();
            if from.path().is_file() {
                fs::copy(from.path(), dir.join(from.file_name())).unwrap();
            }
        }
        let params = dir.join("modpara.def");
        let mut controls = fs::read_to_string(&params).unwrap();
        let list = dir.join("namelist.def");
        if name != "spin" {
            let lines = fs::read_to_string(&list).unwrap();
            fs::write(
                &list,
                lines
                    .lines()
                    .filter(|l| !l.contains("BodyG"))
                    .collect::<Vec<_>>()
                    .join("\n")
                    + "\n",
            )
            .unwrap();
            controls = controls
                .replace("NVMCCalMode    0", "NVMCCalMode 1")
                .replace("NLanczosMode   0", "NLanczosMode 1");
            controls.push_str("\nNLanczosStep 2\n");
        }
        controls.push_str("NLanczosEstimatorMode 1\n");
        fs::write(params, controls).unwrap();
        let model = CanonicalLanczos::from_namelist(list, dir.join(restart)).unwrap();
        fs::remove_dir_all(dir).unwrap();
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let report = model.run(&mut engine).unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!("{name} {:?} {traffic:?}", start.elapsed());
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (2, 2, 4)
        );
        let mut trace = Diagnostics::default();
        let mut repeat = Diagnostics::default();
        model.execute(&mut engine, None, Some(&mut trace)).unwrap();
        model.execute(&mut engine, None, Some(&mut repeat)).unwrap();
        assert_eq!(trace.trace.len(), 6 * report.samples);
        assert_eq!(trace.trace, repeat.trace);
        assert!(report.streamed_row_terms.is_none());
        let oracle =
            fs::read_to_string(fixtures.join(format!("stabilized_809/{name}.dat"))).unwrap();
        let actual = report.format_report();
        assert!(actual.lines().take(2).eq(oracle.lines().take(2)));
        let fields = |s: &str| {
            s.lines()
                .last()
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let (got, want) = (fields(&actual), fields(&oracle));
        assert_eq!((got.len(), want.len()), (11, 11));
        assert_eq!(report.fit.rank, want[8] as usize);
        check_numeric(name, &got[..9], &want[..9]);
        check_numeric(name, &got[10..], &want[10..]);
        if name == "six" {
            // An absolute perturbation of four eps * lambda_max in the small
            // overlap eigenvalue changes lambda_max/lambda_min by ~4 eps kappa².
            assert!((got[9] - want[9]).abs() <= 4.0 * f64::EPSILON * want[9].powi(2));
        } else {
            check_numeric(name, &got[9..10], &want[9..10]);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_orbital_scales_preserve_c_report_and_streams() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let case = &cases()[0];
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    for scale in ["600", "-600", "-mixed"] {
        let root = fixtures.join("stabilized_809");
        let mut data = mvmc_core::prepare_phys_cal_from_namelist(
            fixtures.join("lanczos2_809/real/namelist.def"),
            root.join(format!("orbitals{scale}.def")),
            "cmp",
            None,
        )
        .unwrap()
        .data;
        data.modpara.lanczos_estimator_mode = 1;
        let model = CanonicalLanczos::prepare(data).unwrap();
        let mut diag = Diagnostics::default();
        let report = model.execute(&mut engine, None, Some(&mut diag)).unwrap();
        let values = report
            .format_report()
            .lines()
            .last()
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        if scale == "-mixed" {
            // Only (0,0) is unscaled. Up/down electrons at sites 2 and 3
            // have a nonzero degree-two product below the subnormal range.
            // Word 204 is the largest balanced key (last compact row).
            let log = diag.powers.as_chunks::<12>().0.last().unwrap()[2];
            assert!(log.is_finite() && log < f64::from_bits(1).ln(), "{log}");
            let expected = std::fs::read_to_string(root.join("orbitals-mixed.state"))
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse::<u64>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(diag.trace, expected);
            let row = std::fs::read_to_string(root.join("orbitals-mixed.dat"))
                .unwrap()
                .lines()
                .last()
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>();
            check_numeric("mixed orbital report", &values, &row);
        } else {
            // The C restart rescaling removes the common factor before sampling.
            assert_eq!(diag.trace, case.trace);
            check_numeric("scaled orbital report", &values, &case.report);
        }
    }
}

#[test]
fn stabilized_rejects_invalid_output_ranges() {
    let mut data = load(&cases()[0]);
    for count in [i64::MIN, -1, 0] {
        data.modpara.n_data_qty_smp = count;
        data.modpara.n_data_idx_start = i64::MIN;
        let bins = crate::stabilized::Bins::new(&data).unwrap();
        assert_eq!(bins.indices().next(), None);
        assert!(bins.single().unwrap_err().contains("no stabilized bins"));
        assert!(bins.execution_seed(Some(1)).is_err());
        assert!(bins.block_layout(7, 0).is_err());
        assert_eq!(bins.block_layout(7, 1).unwrap(), (0, 0));
    }
    data.modpara.n_data_qty_smp = 1;
    data.modpara.n_data_idx_start = i64::MAX;
    let bins = crate::stabilized::Bins::new(&data).unwrap();
    assert!(bins.indices().eq([i64::MAX]));
    assert_eq!(bins.single().unwrap(), bins.seed(i64::MAX));
    data.modpara.n_data_qty_smp = 2;
    data.modpara.n_data_idx_start = i64::MAX;
    assert!(CanonicalLanczos::prepare(data).is_err());
}

#[test]
#[ignore = "CUDA, compact balanced C reports and both sampling streams"]
fn stabilized_compact_sectors_match_c() {
    use std::{fs, path::Path};
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let ten = fixtures.join("native_c_physcal_181/hubbard_chain_lanczos1");
    let spin = fixtures.join("native_c_physcal_181/spin_chain_lanczos1");
    let root = fixtures.join("stabilized_809");
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, electrons, input, restart) in [
        ("spin16", 0, spin.join("inputs"), spin.join("zqp_opt.dat")),
        (
            "spin16-order2",
            0,
            spin.join("inputs"),
            spin.join("zqp_opt.dat"),
        ),
        ("ten", 10, ten.join("inputs"), ten.join("zqp_opt.dat")),
        ("ten-high", 18, ten.join("inputs"), ten.join("zqp_opt.dat")),
        (
            "twelve",
            12,
            fixtures.join("stdface/kagome_hubbard/expected"),
            root.join("twelve.def"),
        ),
        (
            "sixteen",
            4,
            fixtures.join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L16"),
            root.join("sixteen.def"),
        ),
    ] {
        let order = if name == "spin16-order2" { 2 } else { 1 };
        let dir = std::env::temp_dir().join(format!("cuda-sector-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for entry in fs::read_dir(input).unwrap() {
            let from = entry.unwrap();
            if !from.path().is_file() {
                continue;
            }
            fs::copy(from.path(), dir.join(from.file_name())).unwrap();
        }
        let list = dir.join("namelist.def");
        let lines = fs::read_to_string(&list).unwrap();
        fs::write(
            &list,
            lines
                .lines()
                .filter(|l| !l.contains("BodyG") && !(order == 2 && l.contains("CoulombInter")))
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        let params = dir.join("modpara.def");
        let controls = fs::read_to_string(&params)
            .unwrap()
            .lines()
            .map(|line| {
                let key = line.split_whitespace().next().unwrap_or("");
                match key {
                    "NSPGaussLeg" | "NMPTrans" if order == 2 => format!("{key} 1"),
                    "Ncond" => format!("Ncond {electrons}"),
                    "NVMCSample" => "NVMCSample 256".into(),
                    "NVMCCalMode" | "NLanczosMode" => format!("{key} 1"),
                    "NSPGaussLeg" | "NMPTrans" | "NSROptItrStep" | "NSROptItrSmp"
                        if matches!(name, "twelve" | "sixteen") =>
                    {
                        format!("{key} 1")
                    }
                    _ => line.to_owned(),
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(
            params,
            format!("{controls}\nNLanczosStep {order}\nNLanczosEstimatorMode 1\n"),
        )
        .unwrap();
        let setup = std::time::Instant::now();
        let model = CanonicalLanczos::from_namelist(list, restart).unwrap();
        eprintln!("{name} host setup {:?}", setup.elapsed());
        fs::remove_dir_all(dir).unwrap();
        let start = std::time::Instant::now();
        let before = raw_exec_counters();
        let report = model.run(&mut engine).unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!("{name} {:?} {traffic:?}", start.elapsed());
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (2, 2, 4)
        );
        let expected = fs::read_to_string(root.join(format!("{name}.state")))
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), 6 * report.samples);
        for _ in 0..2 {
            let mut diag = Diagnostics::default();
            model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            let rows = match electrons {
                0 => 12870,
                10 => 252 * 252,
                18 => 10 * 10,
                12 => 924 * 924,
                4 => 120 * 120,
                _ => unreachable!(),
            };
            assert_eq!(diag.powers.len(), 12 * rows);
            if electrons == 0 {
                for &[bits, _, _] in diag.trace.as_chunks::<3>().0 {
                    assert_eq!((bits & 65535) ^ (bits >> 16), 65535);
                }
            }
            if name == "sixteen" {
                assert!(diag
                    .trace
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .any(|r| r[0] >= 1 << 31));
            }
            if matches!(electrons, 0 | 18) {
                let moments = fs::read_to_string(root.join(format!("{name}.moments"))).unwrap();
                check_compact_moments(&report, &diag, &moments, order + 1, electrons == 18);
            }
            assert_eq!(diag.trace.len(), expected.len());
            for (k, (got, want)) in diag
                .trace
                .as_chunks::<3>()
                .0
                .iter()
                .zip(expected.as_chunks::<3>().0)
                .enumerate()
            {
                assert_eq!(got, want, "{name} sample {k}");
            }
        }
        let oracle = fs::read_to_string(root.join(format!("{name}.dat"))).unwrap();
        let actual = report.format_report();
        assert!(actual.lines().take(2).eq(oracle.lines().take(2)));
        let want = report_fields(&oracle);
        assert_eq!(report.fit.rank, want[8] as usize);
        let got = report_fields(&actual);
        if matches!(name, "spin16" | "ten-high") {
            // See MOMENTS.md for the measured perturbations of S, H and H².
            // The second moment is on the scale of E² before subtraction.
            let eps = f64::EPSILON * want[9];
            let second = want[0].powi(2);
            check_numeric(name, &got[..2], &want[..2]);
            check_numeric(name, &got[4..6], &want[4..6]);
            for i in [2, 3] {
                assert!((got[i] - want[i]).abs() <= eps * second);
            }
            if name == "spin16" {
                check_numeric(name, &got[6..8], &want[6..8]);
            } else {
                // Nearly cancelling fitted basis terms amplify local-energy
                // roundoff in the normalized autocorrelation and effective count.
                let c = &report.fit.coeff;
                let cancellation = (c[0].norm() + c[1].norm()) / (c[0] + c[1]).norm();
                for i in [6, 7] {
                    assert!((got[i] - want[i]).abs() <= cancellation * eps * want[i]);
                }
            }
            assert!((got[9] - want[9]).abs() <= 4. * eps * want[9]);
            assert!(report.fit.residual < 1e-12);
        } else {
            check_numeric(name, &got, &want);
        }
    }
}

fn check_compact_moments(
    report: &CanonicalReport,
    diag: &Diagnostics,
    moments: &str,
    d: usize,
    endpoint: bool,
) {
    let mut rows = moments.lines();
    let mut read = |tag: &str| {
        let mut fields = rows.next().unwrap().split_whitespace();
        assert_eq!(fields.next(), Some(tag));
        fields
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>()
    };
    if endpoint {
        let endpoint = read("amplitude");
        let key = 511 | (511 << 10);
        assert_eq!(endpoint[0] as usize, key);
        check_numeric(
            "odd spin population orientation",
            &diag.powers[..9],
            &endpoint[1..],
        );
    }
    check_numeric("pilot", &diag.scales, &read("scales"));
    let coeff = report
        .fit
        .coeff
        .iter()
        .flat_map(|z| [z.re, z.im])
        .collect::<Vec<_>>();
    check_numeric("fit", &coeff, &read("coeff"));
    let expected = (0..d * (d + 1) / 2)
        .flat_map(|_| read("moment"))
        .collect::<Vec<_>>();
    assert!(rows.next().is_none());
    check_numeric("moments", &packed_moments(diag, d), &expected);
}

fn streamed_replay(
    engine: &mut CudaEngine,
    model: &CanonicalLanczos,
    d: usize,
    trace: &[u64],
    name: &str,
) -> (CanonicalReport, Diagnostics) {
    streamed_replay_mode(engine, model, d, trace, name, false)
}

fn streamed_replay_mode(
    engine: &mut CudaEngine,
    model: &CanonicalLanczos,
    d: usize,
    trace: &[u64],
    name: &str,
    pair: bool,
) -> (CanonicalReport, Diagnostics) {
    assert!(model.streamed);
    let before = raw_exec_counters();
    let start = std::time::Instant::now();
    let report = model.run(engine).unwrap();
    let traffic = raw_exec_counters() - before;
    eprintln!("streamed {name} {:?} {traffic:?}", start.elapsed());
    // Only block S/K/H² entries and the final report leave the GPU.
    assert_eq!(
        (
            traffic.upload_calls,
            traffic.download_calls,
            traffic.synchronizations
        ),
        (2, 2, 4)
    );
    assert_eq!(
        traffic.download_bytes,
        (16 * 3 * d * d * report.blocks + 37 * 8) as u64
    );
    assert_eq!(model.keys, report.samples);
    let mut diag = Diagnostics::default();
    let replay = if pair {
        model
            .execute_pair(
                engine,
                cuda_devices().unwrap()[1].id(),
                None,
                Some(&mut diag),
            )
            .unwrap()
    } else {
        model.execute(engine, None, Some(&mut diag)).unwrap()
    };
    assert_eq!(diag.powers.len(), 12 * report.samples);
    let width = model.trace_width();
    assert_eq!(trace.len(), 2 * width * report.samples);
    assert_eq!(diag.trace.len(), trace.len());
    for (i, (got, want)) in diag
        .trace
        .chunks_exact(width)
        .zip(trace.chunks_exact(width))
        .enumerate()
    {
        assert_eq!(got, want, "{name} sample {i}: occupation, state, draws");
    }
    check_numeric(
        "repeat",
        &report_fields(&replay.format_report()),
        &report_fields(&report.format_report()),
    );
    (if pair { replay } else { report }, diag)
}

fn report_fields(text: &str) -> Vec<f64> {
    let fields = text
        .lines()
        .last()
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        fields.len(),
        11 + usize::from(text.starts_with("# independent_power_lanczos "))
    );
    fields
}

#[test]
#[ignore = "requires CUDA; forced streaming of the C complex hopping case"]
fn stabilized_streamed_complex_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in cases()
        .iter()
        .filter(|c| matches!(c.name, "complex1" | "opttrans2"))
    {
        check_streamed_complex(&mut engine, case);
    }
}

fn check_streamed_complex(engine: &mut CudaEngine, case: &Case) {
    let model = CanonicalLanczos::prepare_with_limit(load(case), 0).unwrap();
    let (report, diag) = streamed_replay(engine, &model, case.d, &case.trace, case.name);
    // A near-zero Pfaffian can have an arbitrary phase. Compare complex
    // amplitudes on the C pilot scales as used in the moment products.
    let scaled = |row: &[f64]| {
        row.as_chunks::<3>()
            .0
            .iter()
            .zip(&case.scales)
            .flat_map(|(z, scale)| {
                let abs = (z[2] + scale).exp();
                [z[0] * abs, z[1] * abs]
            })
            .collect::<Vec<_>>()
    };
    let actual = diag
        .powers
        .as_chunks::<12>()
        .0
        .iter()
        .flat_map(|row| scaled(row))
        .collect::<Vec<_>>();
    let expected = case
        .trace
        .as_chunks::<3>()
        .0
        .iter()
        .take(report.samples)
        .flat_map(|row| {
            let start = row[0] as usize * 12;
            scaled(&case.expected_powers[start..start + 12])
        })
        .collect::<Vec<_>>();
    check_numeric("sample powers", &actual, &expected);
    case.check_fit(&report, &diag);
}

#[test]
#[ignore = "requires CUDA; streamed 16-site half-filled C chains"]
fn stabilized_streamed_half_filling_matches_c() {
    use std::fs;
    let root = mobile16();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (name, order, list) in [
        ("order1", 1, "namelist.def"),
        ("order2", 2, "namelist.def"),
        ("independent", 1, "namelist_independent.def"),
    ] {
        let read =
            |suffix: &str| fs::read_to_string(root.join(format!("{name}.{suffix}"))).unwrap();
        let mut data = half_filled_input(list);
        let independent = data.independent_lanczos();
        assert_eq!(independent, name == "independent");
        data.modpara.lanczos_step = order as i64;
        let model = CanonicalLanczos::prepare(data).unwrap();
        let trace = read("state")
            .split_whitespace()
            .map(|n| n.parse().unwrap())
            .collect::<Vec<u64>>();
        assert!(trace.as_chunks::<3>().0.iter().any(|row| row[0] >= 1 << 31));
        let (report, diag) = streamed_replay(&mut engine, &model, order + 1, &trace, name);
        let powers = read("powers");
        assert_eq!(powers.lines().count(), 2);
        for (i, row) in [0, report.samples - 1].into_iter().zip(powers.lines()) {
            let mut fields = row.split_whitespace();
            let key = fields.next().unwrap().parse::<u64>().unwrap();
            assert_eq!(key, diag.trace[3 * i]);
            let expected = fields.map(|v| v.parse().unwrap()).collect::<Vec<_>>();
            let start = 12 * i;
            check_numeric(
                "coefficient powers",
                &diag.powers[start..start + 3 * (order + 2 + usize::from(independent))],
                &expected,
            );
        }
        check_compact_moments(&report, &diag, &read("moments"), order + 1, false);
        let actual = report.format_report();
        let expected = read("dat");
        assert!(actual.lines().take(2).eq(expected.lines().take(2)));
        let want = report_fields(&expected);
        assert_eq!(
            report.streamed_row_terms,
            independent.then(|| want[11] as i64)
        );
        assert_eq!(report.fit.rank, want[8] as usize);
        check_numeric(name, &report_fields(&actual), &want);
    }
}

fn check_independent_report(kind: &str, report: &CanonicalReport, expected: &[f64]) {
    check_numeric(kind, &report_fields(&report.format_report()), expected);
    assert!(report.fit.residual < 1e-12);
    assert_eq!(report.fit.rank, expected[8] as usize);
    assert_eq!(report.streamed_row_terms, Some(expected[11] as i64));
}

#[test]
fn stabilized_rejects_noncanonical_update_paths_before_cuda_setup() {
    for path in [1, 4, 5, 6] {
        let mut data = half_filled_input("namelist.def");
        data.modpara.nex_update_path = path;
        if path == 4 {
            data.modpara.nelec -= 1;
        }
        assert!(matches!(CanonicalLanczos::prepare(data), Err(e) if e.contains("NExUpdatePath")));
    }
}

#[test]
fn stabilized_canonical_wide_schedule_accepts_long_intervals() {
    let mut data = load(&cases()[0]);
    data.modpara.nvmc_interval = i64::from(i32::MAX);
    data.modpara.nvmc_warmup = 1 << 24;
    let p = &data.modpara;
    let (warm, interval) = super::stabilized::proposal_schedule(p).unwrap();
    assert_eq!(interval, p.nsite as u64 * i32::MAX as u64);
    assert_eq!(warm, interval << 24);
    CanonicalLanczos::prepare(data.clone()).unwrap();
    data.modpara.nsite = 512;
    data.modpara.nvmc_warmup = i64::from(i32::MAX);
    assert!(super::stabilized::proposal_schedule(&data.modpara).is_err());
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_wide_schedule_transitions_on_device() {
    let source = concat!(
        include_str!("stabilized_chain.cuh"),
        r#"
extern "C" __global__ void schedule_test(unsigned long long warm, unsigned long long interval,
                                        unsigned long long* out) {
  StabilizedSchedule s(warm, interval);
  s.advance();
  out[0] = s.remaining;
  out[1] = s.sample == -1 && !s.measure();
  s.remaining = 1;
  out[2] = !s.measure();
  s.advance();
  out[3] = s.remaining;
  out[4] = s.sample == 0 && !s.measure();
  s.remaining = 1;
  out[5] = s.measure();
  s.advance();
  out[6] = s.remaining;
  out[7] = s.sample;
}
"#
    );
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let warm = 4 * (i32::MAX as u64).pow(2);
    let interval = 4 * i32::MAX as u64;
    let mut result = [0u64; 8];
    with_raw_exec(&mut engine, "stabilized.schedule", |exec| {
        let output = exec.alloc_bytes(8 * 8)?;
        let module = super::load_module(exec, source, &["schedule_test"])?;
        // SAFETY: one lane writes the eight allocated words.
        unsafe {
            exec.launch(
                module.function("schedule_test")?,
                (1, 1, 1),
                1,
                0,
                &[
                    Arg::L(warm as i64),
                    Arg::L(interval as i64),
                    Arg::P(exec.ptr(&output)?),
                ],
            )?;
            exec.download(&mut result, exec.ptr(&output)?)
        }
    })
    .unwrap();
    assert_eq!(result, [warm - 1, 1, 1, interval, 1, 1, interval, 1]);
}

#[test]
fn stabilized_requires_zero_reweight_before_cuda_setup() {
    let mut data = half_filled_input("namelist.def");
    data.modpara.reweight = 0;
    CanonicalLanczos::prepare(data.clone()).unwrap();
    for reweight in [1, 2, -1] {
        data.modpara.reweight = reweight;
        assert!(
            matches!(CanonicalLanczos::prepare(data.clone()), Err(e) if e.contains("reweight"))
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_compact_bootstrap_exhaustion_matches_streamed_and_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809/sparse8");
    let (mut data, _) = mvmc_core::ExpertInput::parse_namelist(root.join("namelist.def"))
        .unwrap()
        .load_fixed_phys_cal(&root.join("initial.def"))
        .unwrap();
    let control = std::fs::read_to_string(root.join("control.dat")).unwrap();
    // There is just one nonzero key. Both seeds give a rank-one fit,
    // but only 5824 finds that key in the independent final bootstrap.
    for limit in [1024, 0] {
        data.modpara.rnd_seed = 3624;
        let failed = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
        assert_eq!(failed.streamed, limit == 0);
        let err = failed.run(&mut engine).err().expect("exhausted starts");
        assert!(err.contains("failed stabilized final chain"), "{err}");
        data.modpara.rnd_seed = 5824;
        let valid = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
        let report = valid.run(&mut engine).unwrap();
        // Rank one with eight equal unit energies and four jackknife blocks.
        crate::numerical_comparison::assert_numeric_text(
            &report.format_report(),
            &control,
            1e-13,
            1e-13,
            &[8],
            "sparse8",
        );
    }
}

#[test]
#[ignore = "requires CUDA for canonical final chains"]
fn stabilized_rejects_unresolved_final_cancellation() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut data = load(&cases()[0]);
    data.coulomb_intra_terms.clear();
    let up = data.transfer_terms[0];
    for order in [1, 2] {
        data.modpara.lanczos_step = order;
        // C 1.5.0 krylov_1160/trans{1,2}.def, fixed up-spin populations.
        data.transfer_terms = (0..4)
            .map(|i| mvmc_expert_parsers::TransferTerm {
                site1: i,
                site2: i,
                value: C::from(if i < order { 1.5 } else { -0.5 }),
                ..up
            })
            .collect();
        for limit in [64, 0] {
            let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
            let mut diag = Diagnostics::default();
            let err = model
                .execute(&mut engine, None, Some(&mut diag))
                .err()
                .expect("unresolved final proposal");
            assert!(err.contains("amplitude failure"), "{err}");
            // Order two also fails, but the first unresolved endpoint can
            // move with rounding of the nearly cancelling coefficients.
            if order == 1 {
                let row: Vec<_> = include_str!("../../../tests/fixtures/krylov_1160/order1.tsv")
                    .lines()
                    .last()
                    .unwrap()
                    .split_whitespace()
                    .collect();
                let expected = [2, 10, 11].map(|i| row[i].parse::<u64>().unwrap());
                let start = diag.trace.len() / 2;
                assert_eq!(&diag.trace[start..start + 3], &expected);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA for C final-state controls"]
fn stabilized_final_status_matches_c_controls() {
    let rows: Vec<Vec<_>> = include_str!("../../../tests/fixtures/krylov_1160/controls.tsv")
        .lines()
        .map(|row| row.split_whitespace().collect())
        .collect();
    let mut values: Vec<f64> = rows
        .iter()
        .flat_map(|r| r[1..4].iter().map(|v| v.parse::<f64>().unwrap()))
        .collect();
    let source = crate::stabilized::canonical_kernel(4).0.into_owned()
        + r#"
extern "C" __global__ void final_status(double* rows) {
    double* row = rows + 3*threadIdx.x;
    KrylovValue v[3];
    for (int i=0;i<3;++i) v[i] = {rc(row[i] == 0. ? 0. : copysign(1.,row[i]),0.),log(fabs(row[i])),log(0.)};
    const rcx coeff[] = {rc(1.,0.),rc(-1.,0.)};
    const double scale[] = {0.,0.};
    KrylovValue p = canonical_combine(v,coeff,scale,2);
    KrylovValue h = canonical_combine(v+1,coeff,scale,2);
    row[0] = rc_zero(p.phase) ? (isfinite(p.log_error) ? 2 : 1) : 0;
    row[1] = rc_zero(h.phase) ? (isfinite(h.log_error) ? 2 : 1) : 0;
    row[2] = isnan(canonical_density(p,h)) ? 5 : 0;
}
"#;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut engine, "stabilized.controls", |exec| {
        let module = crate::load_module(exec, &source, &["final_status"])?;
        let data = exec.alloc_f64(values.len())?;
        let p = exec.ptr(&data)?;
        // SAFETY: each thread replaces one row of three doubles.
        unsafe {
            exec.upload(p, &values)?;
            exec.launch(
                module.function("final_status")?,
                (1, 1, 1),
                rows.len() as u32,
                0,
                &[Arg::P(p)],
            )?;
            exec.download(&mut values, p)
        }
    })
    .unwrap();
    for (row, actual) in rows.iter().zip(values.as_chunks::<3>().0) {
        let expected = [5, 6, 7].map(|i| row[i].parse::<i32>().unwrap());
        let got = actual.map(|v| v as i32);
        // The generated SplitMix draw is always below one. The C probe
        // also exercises invalid caller-supplied draws in its acceptance API.
        if row[0] == "invalid_draw" {
            assert_eq!(got[..2], expected[..2]);
            continue;
        }
        assert_eq!(got, expected, "{}", row[0]);
    }
}
