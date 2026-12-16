//! GC checks the input-order sum in readdef.c and the compensated sum
//! in classic_krylov_model.c. Neither test implies the other (#1134).
use super::*;

const BIG: f64 = (1u64 << 56) as f64;

fn data(case: &str, list: &str) -> ExpertModeData {
    let root = fixtures().join("gc_811").join(case);
    ExpertInput::parse_namelist(root.join(list))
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
fn stabilized_gc_checks_both_transfer_sums_before_cuda() {
    for limit in [TABLE_SITES, 0] {
        let mut d = data("ap", "namelist_pl.def");
        let i = d
            .transfer_terms
            .iter()
            .position(|t| t.site1 != t.site2)
            .unwrap();
        let t = d.transfer_terms.remove(i);
        let huge = C::new(BIG, BIG);
        for value in [huge, t.value, -huge] {
            d.transfer_terms
                .push(mvmc_expert_parsers::TransferTerm { value, ..t });
        }
        // Only the forward sum loses its residual in input order.
        let error = GcLanczos::prepare_with_limit(d.clone(), limit)
            .err()
            .expect("invalid raw sum");
        assert!(
            error.contains("requires a Hermitian Trans input"),
            "{error}"
        );
        // Both sums now vanish in input order, but compensation recovers
        // the original forward amplitude and twice its reverse.
        let j = d
            .transfer_terms
            .iter()
            .position(|x| x.site1 == t.site2 && x.site2 == t.site1 && x.spin1 == t.spin1)
            .unwrap();
        let reverse = d.transfer_terms.remove(j);
        for value in [huge, reverse.value * 2., -huge] {
            d.transfer_terms
                .push(mvmc_expert_parsers::TransferTerm { value, ..reverse });
        }
        let error = GcLanczos::prepare_with_limit(d, limit)
            .err()
            .expect("invalid compensated sum");
        assert!(error.contains("non-Hermitian stabilized Trans"), "{error}");
    }
}

// All rows are replaced with exact decompositions. Both directions of
// hopping vanish in the raw sum, then recover the C coefficients. Reverse
// the last member of each symmetric pair to exercise canonical orientation.
fn split_rows(d: &mut ExpertModeData) {
    let huge = C::new(BIG, BIG);
    d.transfer_terms = std::mem::take(&mut d.transfer_terms)
        .into_iter()
        .flat_map(|t| {
            [huge, t.value, -huge]
                .map(move |value| mvmc_expert_parsers::TransferTerm { value, ..t })
        })
        .collect();
    let intra = d.coulomb_intra_terms.remove(0);
    for value in [BIG, intra.value, -BIG] {
        d.coulomb_intra_terms
            .push(mvmc_expert_parsers::CoulombIntraTerm { value, ..intra });
    }
    if let Some(t) = d.coulomb_inter_terms.first().copied() {
        for (site1, site2, value) in [(t.site1, t.site2, BIG), (t.site2, t.site1, -BIG)] {
            d.coulomb_inter_terms
                .push(mvmc_expert_parsers::CoulombInterTerm {
                    site1,
                    site2,
                    value,
                });
            d.hund_terms.push(mvmc_expert_parsers::HundTerm {
                site1,
                site2,
                value,
            });
        }
    }
}

#[test]
#[ignore = "requires CUDA, compact and streamed GC with split couplings"]
fn stabilized_gc_compaction_preserves_c_chains() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in ["ap", "general"] {
        let mut d = data(case, "namelist_pl.def");
        split_rows(&mut d);
        let expected = fixtures().join(format!("gc_811/{case}/expected_pl"));
        check_replay(
            &mut engine,
            case,
            d,
            &expected,
            &fixtures().join(format!("gc_824/{case}")),
        );
    }
}

#[test]
#[ignore = "requires CUDA, C GC chains with cancelling diagonal and Hund terms"]
fn stabilized_gc_coincident_diagonal_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in ["ap", "general"] {
        let expected = fixtures().join("krylov_1138").join(case);
        let initial = fixtures().join("gc_811").join(case).join("initial.def");
        let d = ExpertInput::parse_namelist(expected.join("namelist_pl.def"))
            .unwrap()
            .prepare_phys_cal(Some(&initial), None, &mvmc_core::SingleProcessReducer)
            .unwrap()
            .data;
        check_replay(&mut engine, case, d, &expected, &expected.join("trace"));
    }
}

fn check_replay(
    engine: &mut CudaEngine,
    case: &str,
    d: ExpertModeData,
    expected: &Path,
    prefix: &Path,
) {
    let text = read(expected.join("zvo_pl_out_001.dat"));
    let moments = read(prefix.with_extension("moments"));
    let trace = read(prefix.with_extension("state"))
        .split_whitespace()
        .map(|v| v.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    for limit in [TABLE_SITES, 0] {
        let input = GcLanczos::prepare_with_limit(d.clone(), limit).unwrap();
        assert_eq!(input.streamed, limit == 0);
        let mut diag = Diagnostics::default();
        let report = input.execute(engine, None, Some(&mut diag)).unwrap();
        assert_eq!(diag.trace, trace);
        check_moment_text(case, &moments, &diag, &report.fit);
        check_numbers(case, expected, &report);
        let before = raw_exec_counters();
        let t = Instant::now();
        let report = input.run(engine).unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!(
            "{case} streamed={} {:?} {traffic:?}",
            input.streamed,
            t.elapsed()
        );
        assert_eq!(traffic.upload_calls, 2);
        assert_eq!(traffic.download_calls, 2);
        assert_eq!(traffic.download_bytes, 3824);
        assert_eq!(traffic.synchronizations, 4);
        assert_numeric_text(&report.format_report(), &text, ABS, REL, &[], case);
    }
}

#[test]
#[ignore = "requires CUDA, compacted GC rows at cancellation endpoints"]
fn stabilized_gc_compaction_preserves_refinement() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut d = data("s1", "namelist_refine.def");
    split_rows(&mut d);
    for limit in [TABLE_SITES, 0] {
        let input = GcLanczos::prepare_with_limit(d.clone(), limit).unwrap();
        let mut diag = Diagnostics::default();
        let result = input.execute(&mut engine, None, Some(&mut diag));
        #[cfg(not(feature = "gc-refinement"))]
        assert!(result
            .err()
            .expect("refinement required")
            .contains("GC numeric zero"));
        #[cfg(feature = "gc-refinement")]
        {
            let report = result.unwrap();
            let expected = fixtures().join("gc_811/s1/expected_refine");
            assert_numeric_text(
                &report.format_report(),
                &read(expected.join("zvo_pl_out_001.dat")),
                ABS,
                REL,
                &[],
                "s1",
            );
            check_numbers("s1", &expected, &report);
            let requests = read(fixtures().join("gc_824/refine.requests"));
            assert_eq!(diag.requests, expected_requests(&requests, input.sites));
            assert_eq!(report.refinements, 24);
        }
    }
}
