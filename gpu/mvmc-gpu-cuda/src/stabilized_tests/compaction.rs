//! #1133. Replace individual terms in the C fixtures by sums whose
//! residual is lost both in input order and in a naive sorted reduction.
use super::*;
use mvmc_expert_parsers::{CoulombInterTerm, HundTerm};

const BIG: f64 = (1u64 << 56) as f64;

#[test]
fn ordinary_transfers_must_be_hermitian_after_compaction() {
    let [real, complex, ..] = cases();
    for limit in [1024, 0] {
        let reject = |data, expected: &str| {
            let error = CanonicalLanczos::prepare_with_limit(data, limit)
                .err()
                .expect("invalid ordinary model was accepted");
            assert!(error.contains(expected), "{error}");
        };
        let mut data = load(&real);
        data.hund_terms.push(HundTerm {
            site1: -1,
            site2: 0,
            value: 0.,
        });
        reject(data, "site");
        let mut data = load(&real);
        data.coulomb_intra_terms[0].value = f64::INFINITY;
        reject(data, "nonfinite");
        let mut data = load(&complex);
        data.transfer_terms
            .iter_mut()
            .find(|t| t.site1 == t.site2)
            .unwrap()
            .value
            .im = 1.;
        reject(data, "non-Hermitian");
        let mut data = load(&complex);
        data.transfer_terms[0].value.im *= -1.;
        reject(data, "non-Hermitian");
        let mut data = load(&real);
        data.transfer_terms.remove(0);
        reject(data.clone(), "non-Hermitian");
        // Independent Ls operators use their own C model builder. Neither
        // operator should be subject to ordinary transfer compaction.
        data.modpara.lanczos_step = 1;
        data.coulomb_intra_terms.clear();
        data.ls_transfer_terms = data.transfer_terms.clone();
        CanonicalLanczos::prepare_with_limit(data, limit).unwrap();
    }
}

#[test]
#[ignore = "requires CUDA, C Krylov powers and samples with duplicate terms"]
fn compacted_transfers_replay_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for case in cases().iter().take(2) {
        let mut data = load(case);
        let transfer = data.transfer_terms.remove(0);
        let huge = C::new(BIG, if case.name == "complex1" { BIG } else { 0. });
        for value in [huge, transfer.value, -huge] {
            let mut term = transfer;
            term.value = value;
            data.transfer_terms.push(term);
        }
        let intra = data.coulomb_intra_terms.remove(0);
        for value in [BIG, intra.value, -BIG] {
            let mut term = intra;
            term.value = value;
            data.coulomb_intra_terms.push(term);
        }
        // Reversing a site pair leaves each density product unchanged.
        for (site1, site2, value) in [(0, 1, BIG), (1, 0, -BIG)] {
            data.coulomb_inter_terms.push(CoulombInterTerm {
                site1,
                site2,
                value,
            });
            data.hund_terms.push(HundTerm {
                site1,
                site2,
                value,
            });
        }
        check_replay(&mut engine, case, data);
    }
}

// #1137. Each real2 configuration has two down electrons and two
// same-spin pairs. Thus the down diagonal and Hund shifts cancel in C.
#[test]
#[ignore = "requires CUDA, C Krylov replay with cancelling diagonal terms"]
fn coincident_diagonal_replays_c() {
    use mvmc_expert_parsers::{Spin, TransferTerm};
    let [case, ..] = cases();
    let mut data = load(&case);
    let shift = (1u64 << 54) as f64;
    for site1 in 0..4 {
        data.transfer_terms.push(TransferTerm {
            site1,
            site2: site1,
            spin1: Spin::Down,
            spin2: Spin::Down,
            value: C::from(shift),
        });
        for site2 in site1 + 1..4 {
            data.hund_terms.push(HundTerm {
                site1,
                site2,
                value: -shift,
            });
        }
    }
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_replay(&mut engine, &case, data);
}

fn check_replay(engine: &mut CudaEngine, case: &Case, data: mvmc_core::ExpertModeData) {
    for limit in [1024, 0] {
        let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
        assert_eq!(model.streamed, limit == 0);
        let mut diag = Diagnostics::default();
        let report = model.execute(engine, None, Some(&mut diag)).unwrap();
        assert_eq!(diag.trace.len(), case.trace.len());
        for (sample, (got, want)) in diag
            .trace
            .as_chunks::<3>()
            .0
            .iter()
            .zip(case.trace.as_chunks::<3>().0.iter())
            .enumerate()
        {
            assert_eq!(
                got, want,
                "{} sample {sample}: occupation, state, draws",
                case.name
            );
        }
        case.check_fit(&report, &diag);
        let before = raw_exec_counters();
        let start = std::time::Instant::now();
        let report = model.run(engine).unwrap();
        let traffic = raw_exec_counters() - before;
        eprintln!(
            "{} streamed={} {:?} {traffic:?}",
            case.name,
            model.streamed,
            start.elapsed()
        );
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
#[ignore = "requires CUDA, C pure-spin case with duplicate reversed pairs"]
fn compacted_spin_pairs_replay_c() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lanczos2_809/spin");
    let mut data = mvmc_core::prepare_phys_cal_from_namelist(
        root.join("namelist.def"),
        root.join("zqp_opt.dat"),
        "cmp",
        None,
    )
    .unwrap()
    .data;
    data.modpara.lanczos_estimator_mode = 1;
    let exchange = data.exchange_terms.remove(0);
    let hund = data.hund_terms.remove(0);
    // Exchange includes the two spin directions. In both tables the
    // reversed pair contributes to the same compensated sum.
    for sign in [1, 0, -1] {
        let mut x = exchange;
        let mut h = hund;
        if sign == -1 {
            std::mem::swap(&mut x.site1, &mut x.site2);
            std::mem::swap(&mut h.site1, &mut h.site2);
        }
        if sign != 0 {
            x.value = f64::from(sign) * BIG;
            h.value = f64::from(sign) * BIG;
        }
        data.exchange_terms.push(x);
        data.hund_terms.push(h);
    }
    let expected = report_fields(include_str!(
        "../../../../tests/fixtures/stabilized_809/spin.dat"
    ));
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for limit in [1024, 0] {
        let model = CanonicalLanczos::prepare_with_limit(data.clone(), limit).unwrap();
        assert_eq!(model.streamed, limit == 0);
        let report = model.run(&mut engine).unwrap();
        assert_eq!(report.fit.rank, expected[8] as usize);
        check_numeric("C spin", &report_fields(&report.format_report()), &expected);
    }
}
