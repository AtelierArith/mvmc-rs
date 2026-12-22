#[path = "lanczos_tests/compaction.rs"]
mod compaction;
#[path = "lanczos_scaled_tests.rs"]
mod scaled;
use super::*;
use std::{fs, path::PathBuf, time::Instant};
use tenferro_ext::raw_exec::raw_exec_counters;
use tenferro_gpu::cuda::cuda_devices;

use crate::numerical_comparison::{assert_numeric_text, assert_values_close};
use crate::opt::upload;

// Same componentwise bounds as canonical #824. The packed moments sum
// 64 normalized products after log scaling. Near-cancellation needs atol.
const ABS: f64 = 2e-12;
const REL: f64 = 2e-13;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn read(path: impl AsRef<Path>) -> String {
    fs::read_to_string(path).unwrap()
}

fn model(case: &str, namelist: &str, projection: Option<(f64, bool)>) -> Result<GcLanczos, String> {
    let root = fixtures().join("gc_811").join(case);
    let input = ExpertInput::parse_namelist(root.join(namelist))?;
    let param = root.join("initial.def");
    if let Some((log, streamed)) = projection {
        let mut data = input
            .prepare_phys_cal(Some(&param), None, &mvmc_core::SingleProcessReducer)?
            .data;
        data.gutzwiller_terms[0].value = log.into();
        if case == "general" {
            data.transfer_terms.clear();
        }
        GcLanczos::prepare_with_limit(data, if streamed { 0 } else { TABLE_SITES })
    } else {
        GcLanczos::from_input(input, &param)
    }
}

fn check_moments(case: &str, diag: &Diagnostics, fit: &StabilizedFit) {
    let reference = read(fixtures().join(format!("gc_824/{case}.moments")));
    check_moment_text(case, &reference, diag, fit);
}

fn check_moment_text(case: &str, reference: &str, diag: &Diagnostics, fit: &StabilizedFit) {
    let expected = reference.lines().flat_map(|s| {
        s.split_ascii_whitespace()
            .skip(1)
            .map(|v| v.parse().unwrap())
    });
    let mut observed = diag.scales.to_vec();
    for z in &fit.coeff {
        observed.extend([z.re, z.im]);
    }
    let mut total = [C::ZERO; 12];
    for block in diag.matrices.as_chunks::<12>().0 {
        for (v, x) in total.iter_mut().zip(block) {
            *v += x;
        }
    }
    for (ij, ji) in [(0, 0), (2, 1), (3, 3)] {
        for index in [ij, 4 + ij, 4 + ji, 8 + ij] {
            let z = total[index];
            observed.extend([z.re, z.im]);
        }
    }
    assert_values_close(observed, expected, ABS, REL, case);
}

fn check_numbers(case: &str, dir: &Path, report: &GcLanczosReport) {
    let reference = read(dir.join("zvo_gc_pl_number_001.dat"));
    check_number_text(case, &reference, report);
}

fn check_number_text(case: &str, reference: &str, report: &GcLanczosReport) {
    let coeff = |s: &str| {
        s.lines()
            .nth(1)
            .unwrap()
            .split_ascii_whitespace()
            .skip(1)
            .map(|pair| pair.split_once('=').unwrap().1.parse::<f64>().unwrap())
            .collect::<Vec<_>>()
    };
    assert_values_close(
        coeff(&report.number_report),
        coeff(reference),
        ABS,
        REL,
        case,
    );
    let rows = |s: &str| {
        s.lines()
            .enumerate()
            .filter_map(|(i, line)| (i != 1).then_some(line))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_numeric_text(
        &rows(&report.number_report),
        &rows(reference),
        1e-14,
        1e-14,
        &[],
        case,
    );
}

#[test]
fn stabilized_gc_rejects_ordinary_physcal() {
    assert!(model("general", "namelist.def", None).is_err());
}

#[test]
#[ignore = "requires CUDA; C GC Lanczos moments, ordered RNG and projection range"]
fn stabilized_gc_reports_and_splitmix_match_c() {
    check_single(false);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_gc_single_matches_c() {
    check_single(true);
}

fn check_single(pair: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (case, range) in [
        ("general", None),
        ("ap", None),
        ("s1", None),
        ("general", Some(("gc-projection-low", -400.))),
        ("ap", Some(("gc-projection-high", 400.))),
        #[cfg(feature = "gc-refinement")]
        ("s1", Some(("gc-refined-projection-low", -400.))),
    ] {
        let refined = case == "s1" && range.is_some();
        let list = if refined {
            "namelist_refine.def"
        } else {
            "namelist_pl.def"
        };
        let (text, trace, moments, numbers) = if let Some((label, _)) = range {
            let base = fixtures().join(format!("stabilized_range_817/{label}"));
            (
                read(base.with_extension("dat")),
                read(base.with_extension("state")),
                read(base.with_extension("moments")),
                read(base.with_extension("number.dat")),
            )
        } else {
            let dir = fixtures().join(format!("gc_811/{case}/expected_pl"));
            let base = fixtures().join(format!("gc_824/{case}"));
            (
                read(dir.join("zvo_pl_out_001.dat")),
                read(base.with_extension("state")),
                read(base.with_extension("moments")),
                read(dir.join("zvo_gc_pl_number_001.dat")),
            )
        };
        let trace = trace
            .split_ascii_whitespace()
            .map(|v| v.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(trace.len(), 128 * 3);
        let modes: &[bool] = if range.is_some() {
            &[false, true]
        } else {
            &[false]
        };
        for &streamed in modes {
            let input = model(case, list, range.map(|p| (p.1, streamed))).unwrap();
            assert_eq!(input.streamed, streamed);
            for i in 0..2 {
                let mut diag = Diagnostics::default();
                let report = if pair && i == 1 {
                    input
                        .execute_pair(
                            &mut engine,
                            cuda_devices().unwrap()[1].id(),
                            None,
                            Some(&mut diag),
                        )
                        .unwrap()
                } else {
                    input.execute(&mut engine, None, Some(&mut diag)).unwrap()
                };
                for (i, (actual, expected)) in diag
                    .trace
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(trace.as_chunks::<3>().0)
                    .enumerate()
                {
                    assert_eq!(actual, expected, "{case} {range:?} sample {i}");
                }
                assert_eq!(diag.trace.len(), trace.len());
                assert_numeric_text(&report.format_report(), &text, ABS, REL, &[], case);
                check_moment_text(case, &moments, &diag, &report.fit);
                check_number_text(case, &numbers, &report);
                if refined {
                    assert_eq!(report.refinements, 35);
                }
            }
        }
        if range.is_none() {
            let before = raw_exec_counters();
            let t = Instant::now();
            let input = model(case, "namelist_pl.def", None).unwrap();
            let report = input.run(&mut engine).unwrap();
            let traffic = raw_exec_counters() - before;
            eprintln!("GC PL {case} {:?} {traffic:?}", t.elapsed());
            assert_eq!(
                traffic.download_calls,
                2 + report.refinements as u64 + u64::from(report.refinements > 0)
            );
            assert_eq!(
                traffic.download_bytes,
                3824 + (32 * report.refinements) as u64 + u64::from(report.refinements > 0) * 752
            );
            assert_eq!(traffic.upload_calls, 2);
            assert_numeric_text(&report.format_report(), &text, ABS, REL, &[], case);
        }
    }
}

#[test]
#[ignore = "requires CUDA; cancellation requires MPFR as in unrefined mVMC"]
#[cfg(not(feature = "gc-refinement"))]
fn stabilized_gc_reports_unresolved_cancellation() {
    check_refinement(false);
}

#[cfg(not(feature = "gc-refinement"))]
fn check_refinement(streamed: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in ["gc_811/s1", "gc_824/s1x6", "gc_824/ap-accept"] {
        let input = load_case(&fixtures().join(case), "namelist_refine.def", streamed);
        assert_eq!(input.streamed, streamed);
        let error = input.run(&mut engine).err().expect("refinement required");
        assert!(error.contains("GC numeric zero"), "{case}: {error}");
    }
}

#[test]
#[ignore = "requires CUDA and exact GC refinement"]
#[cfg(feature = "gc-refinement")]
fn stabilized_gc_refines_compact_final_proposals() {
    check_refinement(false);
}

#[test]
#[ignore = "requires CUDA; streamed GC cancellation with or without exact refinement"]
fn stabilized_gc_streamed_cancellation() {
    check_refinement(true);
}

#[cfg(feature = "gc-refinement")]
fn check_refinement(streamed: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (case, trace, count, bytes) in [
        ("gc_811/s1", "refine", 24, 5344),
        ("gc_824/s1x6", "s1x6-refine", 7, 4864),
        ("gc_824/ap-accept", "ap-accept", 36, 5728),
    ] {
        let input = load_case(&fixtures().join(case), "namelist_refine.def", streamed);
        assert_eq!(input.streamed, streamed);
        let start = Instant::now();
        let before = raw_exec_counters();
        let report = input.run(&mut engine).unwrap();
        eprintln!(
            "refined {} {:?} {:?}",
            report.refinements,
            start.elapsed(),
            raw_exec_counters() - before
        );
        let traffic = raw_exec_counters() - before;
        assert_eq!(
            (traffic.download_calls, traffic.download_bytes),
            (3 + count as u64, bytes)
        );
        let root = fixtures().join(case).join("expected_refine");
        assert_numeric_text(
            &report.format_report(),
            &read(root.join("zvo_pl_out_001.dat")),
            ABS,
            REL,
            &[],
            "refined",
        );
        check_numbers(case, &root, &report);
        let mut diag = Diagnostics::default();
        input.execute(&mut engine, None, Some(&mut diag)).unwrap();
        let expected = read(fixtures().join(format!("gc_824/{trace}.state")))
            .split_whitespace()
            .map(|n| n.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(diag.trace, expected);
        let requests = read(fixtures().join(format!("gc_824/{trace}.requests")));
        let reference = expected_requests(&requests, input.sites);
        assert_eq!(diag.requests, reference);
        assert_eq!(report.refinements, count);
        if trace == "ap-accept" {
            // The local energy numerator cancels at masks 65 and 66.
            // Four accepted transitions change the key, the rest are self-loops.
            assert!(diag.requests.iter().all(|r| r.3));
            assert_eq!(diag.requests.iter().filter(|r| r.0 != r.1).count(), 4);
            check_moments(trace, &diag, &report.fit);
            // At the first accepted endpoint Psi = 1 and H Psi = H² Psi = 0.
            // Only the fitted constant term contributes to the log magnitude.
            let mut request = vec![0.; input.output_len()];
            request[..3].copy_from_slice(&diag.scales);
            request[33] = f64::from_bits(reference[0].0[0]);
            request[34] = f64::from_bits(reference[0].1[0]);
            request[35] = reference[0].2 as f64 * 2f64.powi(-53);
            let (log, energy) = input.refine(&report.fit, &request).unwrap().unwrap();
            let expected = diag.scales[0] + report.fit.coeff[0].norm().ln();
            assert!((log - expected).abs() < ABS);
            assert!(energy.norm() < ABS);
            continue;
        }
        // An identical nonzero endpoint has probability one even at the
        // largest representable SplitMix uniform. An exact node rejects at zero.
        let mut request = vec![0.; input.output_len()];
        request[..3].copy_from_slice(&diag.scales);
        request[33] = f64::from_bits(reference[0].0[0]);
        request[34] = request[33];
        request[35] = 1. - 2f64.powi(-53);
        let (log, energy) = input.refine(&report.fit, &request).unwrap().unwrap();
        assert!(log.is_finite() && energy.is_finite());
        request[34] = 0.;
        request[35] = 0.;
        assert!(input.refine(&report.fit, &request).unwrap().is_none());
    }
}

#[test]
#[ignore = "requires CUDA, split orbitals in stabilized GC"]
fn stabilized_gc_split_matches_general_c_replay() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let input = model("general", "namelist_split_pl.def", None).unwrap();
    let mut diag = Diagnostics::default();
    let report = input.execute(&mut engine, None, Some(&mut diag)).unwrap();
    let expected = read(fixtures().join("gc_824/general.state"))
        .split_whitespace()
        .map(|s| s.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(diag.trace, expected);
    let dir = fixtures().join("gc_811/general/expected_pl");
    assert_numeric_text(
        &report.format_report(),
        &read(dir.join("zvo_pl_out_001.dat")),
        ABS,
        REL,
        &[],
        "split",
    );
    check_numbers("split", &dir, &report);
}

#[test]
fn stabilized_gc_checks_table_bounds_before_enumeration() {
    let root = fixtures().join("gc_811/general");
    for sites in [0, crate::stabilized::MAX_SITES + 1] {
        let mut data = ExpertInput::parse_namelist(root.join("namelist_pl.def"))
            .unwrap()
            .prepare_phys_cal(
                Some(&root.join("initial.def")),
                None,
                &mvmc_core::SingleProcessReducer,
            )
            .unwrap()
            .data;
        data.modpara.nsite = sites;
        data.modpara.nelec = sites;
        data.modpara.gc_init_nelec = 2;
        let err = GcLanczos::prepare(data)
            .err()
            .expect("unsupported table size");
        assert!(err.contains("1-16383 sites"), "{sites}: {err}");
    }
}

#[test]
#[ignore = "requires CUDA; C GC Lanczos Fock keys, SplitMix draws and block statistics"]
fn stabilized_gc_dynamic_tables_match_c() {
    check_cases(
        &[
            ("general2", 2),
            ("general5", 5),
            ("ap6", 6),
            ("s1x6", 6),
            ("ap10", 10),
        ],
        false,
    );
}

#[test]
#[ignore = "requires CUDA; forced small and automatic 16-site GC streams"]
fn stabilized_gc_streamed_matches_c() {
    check_cases(
        &[
            ("general", 4),
            ("ap", 4),
            ("s1", 4),
            ("general16", 16),
            ("ap16", 16),
        ],
        true,
    );
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_wide_matches_c() {
    check_cases(&[("general24", 24), ("ap24", 24)], true);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_full_word_matches_c() {
    check_cases(&[("general32", 32), ("ap32", 32)], true);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multiword_matches_c() {
    check_cases(&[("ap40", 40), ("general65", 65)], true);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multiword_ap256_matches_c() {
    check_cases(&[("ap256", 256)], true);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multiword_general512_matches_c() {
    check_cases(&[("general512", 512)], true);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multiword_general513_matches_c() {
    check_cases(&[("general513", 513)], true);
}

// Recreate only the regular input index map. The complex restart and all
// measured quantities come from the serial C fixture.
fn general_input(root: &Path, sites: usize) -> PathBuf {
    use std::io::{BufWriter, Write};

    let dir = std::env::temp_dir().join(format!("cuda-general{sites}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "def") {
            fs::copy(&path, dir.join(path.file_name().unwrap())).unwrap();
        }
    }
    let orbitals = 2 * sites;
    let mut table = BufWriter::new(fs::File::create(dir.join("orbitalidx.def")).unwrap());
    let line = "====================";
    writeln!(
        table,
        "{line}\nNOrbitalIdx {}\nComplexType 1\n{line}\n{line}",
        orbitals - 1
    )
    .unwrap();
    for i in 0..orbitals {
        for j in i + 1..orbitals {
            writeln!(
                table,
                "{} {} {} {} {} 1",
                i % sites,
                i / sites,
                j % sites,
                j / sites,
                j - i - 1
            )
            .unwrap();
        }
    }
    for k in 0..orbitals - 1 {
        writeln!(table, "{k} 1").unwrap();
    }
    table.flush().unwrap();
    dir
}

fn check_cases(cases: &[(&str, usize)], streamed: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let root = fixtures().join("gc_824");
    for &(case, sites) in cases {
        let dir = if sites == 4 {
            fixtures().join("gc_811").join(case)
        } else {
            root.join(case)
        };
        let expected = dir.join("expected_pl");
        let text = read(expected.join("zvo_pl_out_001.dat"));
        let trace = read(root.join(format!("{case}.state")))
            .split_whitespace()
            .map(|v| v.parse::<u64>().unwrap())
            .collect::<Vec<_>>();
        let before = raw_exec_counters();
        let start = Instant::now();
        let generated = match case {
            "ap256" => Some(crate::stabilized_tests::cyclic_input(&dir, true, 256)),
            "general512" | "general513" => Some(general_input(&dir, sites)),
            _ => None,
        };
        let input = load_case(
            generated.as_ref().unwrap_or(&dir),
            "namelist_pl.def",
            streamed && sites <= 4,
        );
        if let Some(path) = generated {
            fs::remove_dir_all(path).unwrap();
        }
        assert_eq!(input.streamed, streamed, "{case}");
        assert_eq!(input.sites, sites);
        let width = input.words() + 2;
        assert_eq!(trace.len(), 2 * width * input.samples);
        if sites >= 16 {
            // The dilute 256-site final chain visits the last word.
            // Its coefficient chain also reaches the highest orbital.
            let top = 2 * sites - 1;
            for (stage, chain) in trace.chunks_exact(width * input.samples).enumerate() {
                let rows = chain.chunks_exact(width);
                if matches!(sites, 32 | 40 | 65) {
                    assert!(
                        rows.clone().any(|row| row[..width - 2]
                            .iter()
                            .map(|v| v.count_ones())
                            .sum::<u32>()
                            > 48),
                        "{case}"
                    );
                }
                if sites == 256 && stage == 1 {
                    assert!(rows.into_iter().any(|row| row[7] != 0), "{case}");
                    continue;
                }
                assert!(
                    rows.into_iter()
                        .any(|row| row[top / 64] & (1u64 << (top % 64)) != 0),
                    "{case}"
                );
            }
        } else if sites > 4 {
            assert!(
                trace.as_chunks::<3>().0.iter().any(|row| row[0] > 255),
                "{case}"
            );
        }
        let prepared = start.elapsed();
        let report = input.run(&mut engine).unwrap();
        if sites == 1 {
            assert_eq!(report.fit.rank, if case == "ap1-short" { 1 } else { 2 });
            if case == "ap1-short" {
                let keys = trace
                    .chunks_exact(width)
                    .skip(input.samples)
                    .map(|row| row[0])
                    .collect::<Vec<_>>();
                assert!(keys.contains(&0) && keys.contains(&3));
            }
        }
        let traffic = raw_exec_counters() - before;
        eprintln!(
            "GC PL {case} streamed={streamed} prepare={prepared:?} total={:?} {traffic:?}",
            start.elapsed()
        );
        // Twelve complex sums per block, final report with 2*sites+1
        // histogram bins, and only the refinement mailbox on suspension.
        let report_bytes = 8 * (37 + 2 * sites + 1 + 16 * 3);
        let resumed = usize::from(report.refinements > 0);
        assert_eq!(traffic.upload_calls, 2);
        assert_eq!(
            traffic.upload_bytes,
            (8 * input.model.len() + 2 * 16) as u64
        );
        assert_eq!(traffic.synchronizations, traffic.download_calls + 2);
        if sites >= 16 {
            assert_eq!(report.refinements, 0);
        }
        assert_eq!(
            traffic.download_calls,
            (2 + report.refinements + resumed) as u64
        );
        assert_eq!(
            traffic.download_bytes,
            (16 * 12 * input.blocks
                + report_bytes * (1 + resumed)
                + 16 * (input.words() + 1) * report.refinements) as u64
        );
        for _ in 0..2 {
            let mut diag = Diagnostics::default();
            let replay = input.execute(&mut engine, None, Some(&mut diag)).unwrap();
            assert_eq!(diag.trace.len(), trace.len());
            for (i, (got, want)) in diag
                .trace
                .chunks_exact(width)
                .zip(trace.chunks_exact(width))
                .enumerate()
            {
                assert_eq!(
                    got, want,
                    "{case} sample {i}: key, SplitMix state, draw count"
                );
            }
            check_moments(case, &diag, &replay.fit);
            assert_numeric_text(&replay.format_report(), &text, ABS, REL, &[], case);
            check_numbers(case, &expected, &replay);
        }
        assert_numeric_text(&report.format_report(), &text, ABS, REL, &[], case);
        check_numbers(case, &expected, &report);
    }
}

fn load_case(root: &Path, list: &str, force_stream: bool) -> GcLanczos {
    let input = ExpertInput::parse_namelist(root.join(list)).unwrap();
    let restart = root.join("initial.def");
    if force_stream {
        let data = input
            .prepare_phys_cal(Some(&restart), None, &mvmc_core::SingleProcessReducer)
            .unwrap()
            .data;
        GcLanczos::prepare_with_limit(data, 0).unwrap()
    } else {
        GcLanczos::from_input(input, &restart).unwrap()
    }
}

// Resume immediately before the last save. No proposal or evaluator is
// needed, so any change in the RNG or the two checkpoint keys is observable.
#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_full_word_resume_keeps_all_occupation_and_rng_bits() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for ns in [32usize, 256, 257, 512, 513, 1024, 1025, 4096, 4097, 16_383] {
        let words = ns.div_ceil(32);
        let mut keys = [
            (0..words)
                .map(|w| (1u64 << 63) | (1 << (w % 63)))
                .collect::<Vec<_>>(),
            vec![u64::MAX; words],
        ];
        // Fill every valid bit of a partial last word in both keys.
        let tail = 2 * ns % 64;
        if tail != 0 {
            for key in &mut keys {
                key[words - 1] = (1u64 << tail) - 1;
            }
        }
        let rng = [0xfff8_0000_0000_0001, 12345u64];
        let end = 37 + 2 * ns + 1 + 16 * 3;
        for (index, key) in keys.iter().enumerate() {
            let mut checkpoint = vec![0.; end + CHECKPOINT + 2 * (words - 1)];
            for (w, (&current, &trial)) in keys[0].iter().zip(&keys[1]).enumerate() {
                let i = if w == 0 { 33 } else { 37 + 2 * (w - 1) };
                checkpoint[i] = f64::from_bits(current);
                checkpoint[i + 1] = f64::from_bits(trial);
            }
            let [current, trial] = GcLanczos::request_masks(&checkpoint, words);
            assert_eq!([current, trial], keys);
            for i in 0..2 * (words - 1) {
                checkpoint[end + CHECKPOINT + i] = (i + 1) as f64;
            }
            checkpoint[end + 1..end + 3].copy_from_slice(&rng.map(f64::from_bits));
            // Resume with one proposal remaining after a warm-up beyond
            // binary64's exact integer range. The pending sample is zero.
            checkpoint[end] = f64::from_bits(1);
            let mut trace = vec![0u64; 2 * (words + 2)];
            with_kernel_exec(&mut engine, "gc.pl.resume_test", |exec| {
                let module = crate::load_module(exec, KERNELS)?;
                let model = upload(exec, &[-2., 0.])?;
                let series = exec.alloc_f64(1)?;
                let output = upload(exec, &checkpoint)?;
                let debug = upload(exec, &trace)?;
                // SAFETY: one block resumes a single saved sample. A resumed
                // final step reads only the model header and checkpoint. Table,
                // errors and coefficients are unused until the next proposal.
                unsafe {
                    exec.launch(
                        module.function(final_entry(ns))?,
                        (1, 1, 1),
                        if ns > 256 { 256 } else { 32 },
                        0,
                        &[
                            Arg::P(exec.ptr(&model)?),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::I(ns as i32),
                            Arg::I(1),
                            Arg::L((1_i64 << 54) + 1),
                            Arg::L(1_i64 << 33),
                            Arg::I(1),
                            Arg::L(0),
                            Arg::P(exec.ptr(&series)?),
                            Arg::P(exec.ptr(&output)?),
                            Arg::P(exec.ptr(&debug)?),
                            Arg::I(1),
                            Arg::I(1),
                            Arg::P(0),
                            Arg::I(1 + index as i32),
                            Arg::D(0.),
                            Arg::D(0.),
                            Arg::D(0.),
                            Arg::I(1),
                            Arg::I(checkpoint.len() as i32),
                            Arg::I(0),
                        ],
                    )?;
                    exec.download(&mut trace, exec.ptr(&debug)?)?;
                    exec.download(&mut checkpoint, exec.ptr(&output)?)?;
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(&trace[words + 2..2 * words + 2], key);
            assert_eq!(&trace[2 * words + 2..], &rng);
            let count: u32 = key.iter().map(|v| v.count_ones()).sum();
            assert_eq!(checkpoint[37 + count as usize] as usize, 1);
            for i in 0..2 * (words - 1) {
                assert_eq!(checkpoint[37 + i] as usize, i + 1);
            }
        }
    }
}

fn mpi_data(case: &str, list: &str, samples: i64) -> ExpertModeData {
    let root = fixtures().join("gc_811").join(case);
    let mut data = ExpertInput::parse_namelist(root.join(list))
        .unwrap()
        .prepare_phys_cal(
            Some(&root.join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    data.modpara.nvmc_sample = samples;
    data.modpara.nvmc_warmup = 8;
    data
}

#[test]
fn stabilized_gc_rejects_invalid_chain_layouts() {
    let mut data = mpi_data("ap", "namelist_pl.def", 32);
    for chains in [0, usize::MAX, i32::MAX as usize] {
        assert!(GcLanczos::prepare_chains(data.clone(), TABLE_SITES, chains).is_err());
    }
    data.modpara.nvmc_sample = 11;
    assert!(GcLanczos::prepare_chains(data, TABLE_SITES, 2).is_err());
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multichain_matches_c_mpi() {
    check_grouped(false);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_gc_multichain_matches_c_mpi() {
    check_grouped(true);
}

fn check_grouped(pair: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (case, name, chains) in [
        ("ap", "ap", 2),
        ("general", "general", 2),
        ("s1", "s1x3", 3),
    ] {
        let mut data = mpi_data(case, "namelist_pl.def", 32);
        if pair {
            data.modpara.nsplit_size = 2;
        }
        // Five C ranks in groups of two, including one partial group.
        if case == "s1" {
            data.modpara.nsplit_size = 2;
            assert_eq!(data.modpara.nsp_gauss_leg, 16);
        }
        for limit in [TABLE_SITES, 0] {
            let input = GcLanczos::prepare_chains(data.clone(), limit, chains).unwrap();
            assert_eq!(input.streamed, limit == 0);
            check_mpi(&mut engine, &input, name, pair);
        }
    }
}

fn check_mpi(engine: &mut CudaEngine, input: &GcLanczos, name: &str, pair: bool) -> Diagnostics {
    let base = fixtures().join("gc_824/multichain");
    let expected = |suffix: &str| read(base.join(format!("{name}.{suffix}")));
    let trace = (0..input.chains)
        .map(|c| expected(&format!("{c}.state")))
        .collect::<Vec<_>>()
        .join("\n")
        .split_whitespace()
        .map(|v| v.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    let before = raw_exec_counters();
    let start = Instant::now();
    let report = input.run(engine).unwrap();
    let traffic = raw_exec_counters() - before;
    eprintln!(
        "GC MPI {name} streamed={} {:?} {traffic:?}",
        input.streamed,
        start.elapsed()
    );
    assert_eq!(traffic.upload_calls, 2);
    assert_eq!(
        traffic.download_calls,
        2 + report.refinements as u64 + u64::from(report.refinements > 0)
    );
    assert_eq!(
        traffic.download_bytes,
        (input.blocks * 12 * 16
            + input.output_len() * 8 * (1 + usize::from(report.refinements > 0))
            + (4 + 2 * (input.words() - 1)) * 8 * report.refinements) as u64
    );
    let mut diag = Diagnostics::default();
    let replay = if pair {
        let before = raw_exec_counters();
        let replay = input
            .execute_pair(
                engine,
                cuda_devices().unwrap()[1].id(),
                None,
                Some(&mut diag),
            )
            .unwrap();
        eprintln!(
            "paired {name} root with diagnostics {:?}",
            raw_exec_counters() - before
        );
        replay
    } else {
        input.execute(engine, None, Some(&mut diag)).unwrap()
    };
    let width = input.words() + 2;
    assert_eq!(trace.len(), 2 * input.chains * input.samples * width);
    assert_eq!(diag.trace.len(), trace.len());
    for (i, (got, want)) in diag
        .trace
        .chunks_exact(width)
        .zip(trace.chunks_exact(width))
        .enumerate()
    {
        assert_eq!(
            got,
            want,
            "{name} chain {} sample {}",
            i / (2 * input.samples),
            i % (2 * input.samples)
        );
    }
    check_moments(&format!("multichain/{name}"), &diag, &report.fit);
    for r in [&report, &replay] {
        assert_numeric_text(&r.format_report(), &expected("dat"), ABS, REL, &[8], name);
        check_number_text(name, &expected("number.dat"), r);
    }
    assert_eq!(report.refinements, diag.requests.len());
    diag
}

#[cfg(feature = "gc-refinement")]
fn expected_requests(requests: &str, sites: usize) -> Vec<RefinementRequest> {
    requests
        .lines()
        .map(|line| {
            let mut fields = line.split_whitespace();
            let x = fields.next().unwrap().parse::<u64>().unwrap();
            let y = fields.next().unwrap().parse::<u64>().unwrap();
            let u = fields.next().unwrap().parse::<f64>().unwrap();
            let zero = fields.next().unwrap() == "1";
            if sites == 4 {
                assert_eq!(zero, matches!(y, 0 | 255));
            }
            (
                vec![x],
                vec![y],
                (u * ((1u64 << 53) as f64)) as u64,
                fields.next().unwrap() == "1",
            )
        })
        .collect()
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multichain_refinement_resumes_only_the_requesting_chain() {
    check_grouped_refinement(false);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_gc_multichain_refinement() {
    check_grouped_refinement(true);
}

fn check_grouped_refinement(pair: bool) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut data = mpi_data("s1", "namelist_refine.def", 64);
    data.modpara.nsplit_size = 2;
    for limit in [TABLE_SITES, 0] {
        let input = GcLanczos::prepare_chains(data.clone(), limit, 2).unwrap();
        #[cfg(not(feature = "gc-refinement"))]
        {
            let result = if pair {
                input.execute_pair(&mut engine, cuda_devices().unwrap()[1].id(), None, None)
            } else {
                input.run(&mut engine)
            };
            assert!(matches!(result,Err(e) if e.contains("requires refinement")));
        }
        #[cfg(feature = "gc-refinement")]
        {
            let diag = check_mpi(&mut engine, &input, "refine", pair);
            for chain in 0..2 {
                let text =
                    read(fixtures().join(format!("gc_824/multichain/refine.{chain}.requests")));
                let expected = expected_requests(&text, input.sites);
                assert!(!expected.is_empty());
                let actual = diag
                    .request_chains
                    .iter()
                    .zip(&diag.requests)
                    .filter(|(id, _)| **id == chain)
                    .map(|(_, request)| request.clone())
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_multichain_multiword_matches_c_mpi() {
    check_multiword(false);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_gc_multiword_matches_c_mpi() {
    check_multiword(true);
}

fn check_multiword(pair: bool) {
    let root = fixtures().join("gc_824/general65");
    let input = GcLanczos::from_input_with_chains(
        ExpertInput::parse_namelist(root.join("namelist_pl.def")).unwrap(),
        &root.join("initial.def"),
        2,
    )
    .unwrap();
    assert_eq!(input.words(), 3);
    assert_eq!(input.blocks, 8);
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_mpi(&mut engine, &input, "general65", pair);
}

#[test]
fn stabilized_gc_clock_seed_is_replayable_for_every_bin() {
    let mut data = mpi_data("ap", "namelist_pl.def", 32);
    data.modpara.rnd_seed = -1;
    data.modpara.n_data_qty_smp = 3;
    let model = GcLanczos::prepare_chains(data.clone(), TABLE_SITES, 2).unwrap();
    let seed = model.base_seed();
    data.modpara.rnd_seed = i64::from(seed);
    let fixed = GcLanczos::prepare_chains(data, TABLE_SITES, 2).unwrap();
    for idx in 1..=3 {
        assert_eq!(model.bins.seed(idx), fixed.bins.seed(idx));
        assert_eq!(
            model.bins.seed(idx),
            mvmc_core::lanczos::stabilized_seed(i64::from(seed), idx, false)
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_single_site_matches_c_in_both_evaluators() {
    let inputs = [("ap1-short", 1), ("ap1", 1), ("general1", 1)];
    for streamed in [false, true] {
        check_cases(&inputs, streamed);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_constant_energy_has_full_effective_count() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let root = fixtures().join("gc_824/ap1");
    for u in [-1.2, -1.25] {
        for limit in [0, TABLE_SITES] {
            let mut data = ExpertInput::parse_namelist(root.join("namelist_pl.def"))
                .unwrap()
                .prepare_phys_cal(
                    Some(&root.join("initial.def")),
                    None,
                    &mvmc_core::SingleProcessReducer,
                )
                .unwrap()
                .data;
            data.coulomb_intra_terms[0].value = u;
            let input = GcLanczos::prepare_with_limit(data, limit).unwrap();
            let mut diag = Diagnostics::default();
            let report = input.execute(&mut engine, None, Some(&mut diag)).unwrap();
            // All final states have double occupancy and energy U - 0.5.
            assert_eq!(diag.trace.len(), 128 * 3);
            assert!(diag
                .trace
                .as_chunks::<3>()
                .0
                .iter()
                .skip(64)
                .all(|row| row[0] == 3));
            assert!((report.statistics.energy.re - (u - 0.5)).abs() < ABS);
            assert!((report.effective_samples - 64.).abs() < ABS);
            assert!((report.tau_int - 0.5).abs() < ABS);
        }
    }
}

#[test]
fn stabilized_gc_wide_schedule_checks_only_the_warmup_product() {
    let mut data = mpi_data("ap", "namelist_pl.def", 32);
    assert_eq!(data.modpara.nsite, 4);
    data.modpara.nvmc_interval = i64::from(i32::MAX);
    data.modpara.nvmc_warmup = i64::from(i32::MAX);
    let model = GcLanczos::prepare(data.clone()).unwrap();
    assert_eq!(model.interval, 4 * i32::MAX as u64);
    assert_eq!(model.warm, model.interval * i32::MAX as u64);
    assert!(model.warm.checked_add(32 * model.interval).is_none());
    for (warm, interval) in [(-1, 1), (0, 0), (1, -1)] {
        data.modpara.nvmc_warmup = warm;
        data.modpara.nvmc_interval = interval;
        assert!(GcLanczos::prepare(data.clone()).is_err());
    }
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_gc_indexed_bins_and_traffic() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for chains in [1, 2, 3] {
        let mut data = mpi_data("ap", "namelist_pl.def", 256);
        data.modpara.nsplit_size = 2;
        data.modpara.n_data_qty_smp = 2;
        for limit in [TABLE_SITES, 0] {
            let model = GcLanczos::prepare_chains(data.clone(), limit, chains).unwrap();
            let mut expected = Vec::new();
            model
                .run_bins(&mut engine, |idx, r| {
                    expected.push((idx, r));
                    Ok(())
                })
                .unwrap();
            let mut next = 0;
            eprintln!("indexed chains={chains} streamed={}", model.streamed);
            model
                .run_bins_two_gpu(|idx, r| {
                    let (index, reference) = &expected[next];
                    assert_eq!(*index, idx);
                    assert_numeric_text(
                        &r.format_report(),
                        &reference.format_report(),
                        ABS,
                        REL,
                        &[8],
                        "indexed GC",
                    );
                    check_number_text("indexed GC", &reference.number_report, &r);
                    next += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(next, 2);
        }
    }
}
