//! See tests/fixtures/krylov_1160 for the diagnostic C executable.
use super::*;
use bounded::Bounded;
use mvmc_expert_parsers::{Spin, TransferTerm};

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

#[test]
fn stabilized_final_distinguishes_nodes_and_cancellation() {
    let input = std::fs::read_to_string(root().join("krylov_1160/controls.tsv")).unwrap();
    for line in input.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let value = |t: &str| Amplitude::new(C::from(t.parse::<f64>().unwrap()), 0.);
        let coeff = [value("1"), value("-1")];
        let basis = [1, 2, 3].map(|i| Bounded::pfaffian(value(f[i]), 0));
        let u = f[4].parse::<f64>().unwrap();
        let trial = bounded::combine(&basis, &coeff).unwrap();
        let decision = trial.accept(value("2"), u);
        match f[7] {
            "0" => assert_eq!(decision.unwrap().0, f[8] == "1", "{line}"),
            "1" => assert!(decision.err().unwrap().contains("invalid"), "{line}"),
            "5" => assert!(
                decision.err().unwrap().contains("amplitude failure"),
                "{line}"
            ),
            _ => panic!("unknown status {line}"),
        }
    }
}

struct Step {
    masks: [u64; 2],
    rng: [Rng; 3],
    uniform: f64,
    failed: bool,
}
thread_local! {static STEPS:std::cell::RefCell<Option<Vec<Step>>>=const{std::cell::RefCell::new(None)};}

pub(super) fn record(x: &[usize], y: &[usize], rng: [Rng; 3], uniform: f64, failed: bool) {
    STEPS.with_borrow_mut(|rows| {
        if let Some(rows) = rows {
            let masks = [x, y].map(|labels| labels.iter().fold(0u64, |m, i| m | (1 << i)));
            rows.push(Step {
                masks,
                rng,
                uniform,
                failed,
            });
        }
    });
}

#[test]
fn stabilized_final_cancellation_replays_c_draws() {
    let root = root();
    let base = root.join("lanczos2_809/real");
    let mut prepared = crate::prepare_phys_cal_from_namelist(
        base.join("namelist.def"),
        base.join("zqp_opt.dat"),
        "real",
        None,
    )
    .unwrap();
    let d = &mut prepared.data;
    d.modpara.lanczos_estimator_mode = 1;
    d.modpara.lanczos_step = 1;
    d.coulomb_intra_terms.clear();
    d.transfer_terms = (0..4)
        .map(|i| TransferTerm {
            site1: i,
            spin1: Spin::Up,
            site2: i,
            spin2: Spin::Up,
            value: if i == 0 { 1.5.into() } else { (-0.5).into() },
        })
        .collect();
    STEPS.with_borrow_mut(|s| *s = Some(Vec::new()));
    let result = crate::run::vmc_phys_cal_with_reducer_and_callback(
        prepared,
        None,
        &crate::SingleProcessReducer,
        None,
    );
    assert!(result.err().unwrap().contains("amplitude failure"));
    let rows = STEPS.with_borrow_mut(|s| s.take().unwrap());
    let expected = std::fs::read_to_string(root.join("krylov_1160/order1.tsv")).unwrap();
    assert_eq!(rows.len(), expected.lines().count());
    for (row, line) in rows.iter().zip(expected.lines()) {
        let f: Vec<_> = line.split_whitespace().collect();
        let get = |i: usize| f[i].parse::<u64>().unwrap();
        assert_eq!(row.masks, [get(2), get(3)]);
        for (rng, i) in row.rng.into_iter().zip([0, 8, 10]) {
            assert_eq!([rng.0, rng.1], [get(i), get(i + 1)]);
        }
        // Exact 53-bit SplitMix variate, independent of computed amplitudes.
        assert_eq!(row.uniform, f[4].parse::<f64>().unwrap());
        assert_eq!(row.failed, get(7) == 5);
    }
}
