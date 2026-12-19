use super::audit_support_rows;
use crate::lanczos::support::{
    analyze_support, record_support_sample_real, support_failure_message, SupportDiagnostic,
    SupportMode, SupportSample, SupportStatus,
};
use crate::reducer::SingleProcessReducer;
use crate::thread_reducer::{ThreadComm, ThreadReducer};
use std::sync::Mutex;

const RANKS: usize = 3;

/// 16 rows per rank, different on every rank: a rank alone has too few samples
/// (inconclusive), and the block errors depend on the rank order.
fn rows(rank: usize, mismatch: bool) -> Vec<SupportSample> {
    (0..16)
        .map(|index| {
            let h1 = 1.0 + rank as f64 + 0.125 * index as f64;
            let h2 = h1 * h1 + if mismatch { 4.0 } else { 0.0 };
            record_support_sample_real(&[1.0, h1, h2], 1.0).unwrap()
        })
        .collect()
}

fn all_rows(mismatch: bool) -> Vec<SupportSample> {
    (0..RANKS).flat_map(|rank| rows(rank, mismatch)).collect()
}

/// Per-rank results and the diagnostics the write callback received, by rank.
#[allow(clippy::type_complexity)]
fn audit(
    mismatch: bool,
    mode: SupportMode,
    write: Result<(), String>,
) -> (Vec<Result<(), String>>, Vec<(usize, SupportDiagnostic)>) {
    let comm = ThreadComm::new(RANKS);
    let written = Mutex::new(Vec::new());
    let results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..RANKS)
            .map(|rank| {
                let reducer = ThreadReducer::new(comm.clone(), rank, 0);
                let (written, write) = (&written, write.clone());
                scope.spawn(move || {
                    audit_support_rows(&rows(rank, mismatch), false, mode, &reducer, |d| {
                        written.lock().unwrap().push((rank, *d));
                        write
                    })
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    (results, written.into_inner().unwrap())
}

/// Bitwise through the printed form, which keeps the NaN third anchor comparable.
fn same(a: &SupportDiagnostic, b: &SupportDiagnostic) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

#[test]
fn only_the_root_analyzes_the_rows_of_every_rank_in_rank_order() {
    let expected = analyze_support(&all_rows(false), false);
    assert_eq!(expected.status, SupportStatus::Pass);
    assert_eq!(expected.sample_count, 16 * RANKS);
    let (results, written) = audit(false, SupportMode::Strict, Ok(()));
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(written.len(), 1);
    assert_eq!(written[0].0, 0);
    assert!(same(&written[0].1, &expected), "{:?}", written[0].1);
}

#[test]
fn strict_mismatch_stops_every_rank_with_c_message_on_the_root() {
    let expected = analyze_support(&all_rows(true), false);
    assert_eq!(expected.status, SupportStatus::Mismatch);
    let (results, _) = audit(true, SupportMode::Strict, Ok(()));
    assert_eq!(
        results[0],
        Err(support_failure_message(SupportMode::Strict, &expected))
    );
    for other in &results[1..] {
        assert_eq!(
            other.as_ref().unwrap_err(),
            "Error: power-Lanczos support mismatch on the root rank."
        );
    }
    let (results, written) = audit(true, SupportMode::Experimental, Ok(()));
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(written.len(), 1);
}

#[test]
fn failed_write_on_the_root_is_invalid_on_every_rank() {
    let (results, _) = audit(false, SupportMode::Strict, Err("no space".into()));
    let expected = SupportDiagnostic {
        status: SupportStatus::Invalid,
        ..analyze_support(&all_rows(false), false)
    };
    assert_eq!(
        results[0],
        Err(support_failure_message(SupportMode::Strict, &expected))
    );
    for other in &results[1..] {
        assert_eq!(
            other.as_ref().unwrap_err(),
            "Error: power-Lanczos support invalid on the root rank."
        );
    }
}

#[test]
fn one_rank_audits_its_own_rows() {
    let rows = all_rows(true);
    let expected = analyze_support(&rows, false);
    let result = audit_support_rows(
        &rows,
        false,
        SupportMode::Strict,
        &SingleProcessReducer,
        |d| {
            assert!(same(d, &expected));
            Ok(())
        },
    );
    assert_eq!(
        result,
        Err(support_failure_message(SupportMode::Strict, &expected))
    );
}

#[test]
fn first_step_rank_count_gathers_only_valid_rows_on_the_output_root() {
    let comm = ThreadComm::new(2);
    std::thread::scope(|scope| {
        for rank in 0..2 {
            let reducer = ThreadReducer::new(comm.clone(), rank, 0);
            scope.spawn(move || {
                let mut data = crate::ExpertModeData::new();
                data.modpara.lanczos_mode = 1;
                let mut state = crate::VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, true, false);
                let mut phys = crate::state::PhysicalQuantities::zeros(0, 0, 0);
                // Each rank has a different number of skipped rows. The
                // moment weights are also distinct from the valid count.
                for i in 0..2050 {
                    let weight = if i < 2047 + 2 * rank { 0.5 } else { 0. };
                    phys.lanczos_support
                        .push(record_support_sample_real(&[1., 1., 1.], weight).unwrap());
                }
                state.phys_quantities = Some(phys);
                super::check_lanczos_support(&data, &mut state, 0, None, false, &reducer).unwrap();
                let count = state.phys_quantities.unwrap().lanczos_sample_count;
                assert_eq!(count, if rank == 0 { 4096 } else { 0 });
            });
        }
    });
}
