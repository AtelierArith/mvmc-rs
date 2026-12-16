//! C independent final evaluation and RNG checks, including failed attempts.
use super::*;

struct Evaluation {
    mask: u64,
    rng: Rng,
    uniform: Option<f64>,
    node: bool,
    nonfinite: bool,
}

thread_local! {
    static TRACE: std::cell::RefCell<Option<Vec<Evaluation>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn record(x: &[usize], rng: Rng, trial: FinalValue, uniform: Option<f64>) {
    TRACE.with_borrow_mut(|rows| {
        if let Some(rows) = rows {
            rows.push(Evaluation {
                mask: x.iter().fold(0, |m, i| m | (1 << i)),
                rng,
                uniform,
                node: matches!(trial,FinalValue::Resolved(a,_) if a.is_zero()),
                nonfinite: matches!(trial, FinalValue::IndependentNonfinite),
            });
        }
    });
}

#[test]
fn stabilized_independent_cancellation_matches_c_final_draws() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let cancellation = ["scaled", "mixed", "clean", "hollow", "resolved", "same"];
    let merges = ["split", "spectator", "zero", "directed"];
    for (fixture, name) in cancellation
        .into_iter()
        .map(|n| ("krylov_1165", n))
        .chain(merges.into_iter().map(|n| ("krylov_1166", n)))
    {
        let dir = root.join(fixture).join(name);
        let prepared = crate::prepare_phys_cal_from_namelist(
            dir.join("namelist.def"),
            root.join("lanczos2_809/real/zqp_opt.dat"),
            "real",
            None,
        )
        .unwrap();
        TRACE.with_borrow_mut(|t| *t = Some(Vec::new()));
        let result = crate::run::vmc_phys_cal_with_reducer_and_callback(
            prepared,
            None,
            &crate::SingleProcessReducer,
            None,
        );
        let rows = TRACE.with_borrow_mut(|t| t.take().unwrap());
        let status = std::fs::read_to_string(dir.join("status.txt")).unwrap();
        if status.trim() == "1" {
            assert_eq!(
                result.err().as_deref(),
                Some(independent::NONFINITE),
                "{name}"
            );
        } else {
            result.unwrap();
        }
        let expected = std::fs::read_to_string(dir.join("trace.tsv")).unwrap();
        assert_eq!(
            rows.len(),
            expected
                .lines()
                .last()
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap(),
            "{name}"
        );
        for line in expected.lines() {
            let f: Vec<_> = line.split_whitespace().collect();
            let get = |i: usize| f[i].parse::<u64>().unwrap();
            let row = &rows[get(0) as usize - 1];
            assert_eq!(
                [row.mask, row.rng.0, row.rng.1],
                [get(1), get(10), get(11)],
                "{name} {line}"
            );
            assert_eq!(row.node, get(13) == 1, "{name} {line}");
            assert_eq!(row.nonfinite, get(12) == 6, "{name} {line}");
            // Exact 53-bit SplitMix conversion, absent during bootstrap.
            assert_eq!(
                row.uniform,
                (f[9] == "step").then(|| f[14].parse::<f64>().unwrap()),
                "{name} {line}"
            );
        }
    }
}

#[test]
fn stabilized_independent_groups_before_pauli_filter_and_compensates_after() {
    use mvmc_expert_parsers::{InterAllTerm, Spin, TransferTerm};
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 4;
    let hop = |site1, value: f64| TransferTerm {
        site1,
        site2: 0,
        spin1: Spin::Up,
        spin2: Spin::Up,
        value: value.into(),
    };
    let large = 2f64.powi(54);
    // H′ also contains the same hop gated by the occupation of site 1.
    data.ls_transfer_terms = vec![hop(2, large), hop(0, 2.), hop(2, -large), hop(2, 1.5)];
    data.ls_inter_all_terms.push(InterAllTerm {
        site0: 2,
        spin0: 0,
        site1: 0,
        spin1: 0,
        site2: 1,
        spin2: 0,
        site3: 1,
        spin3: 0,
        value: 1.5.into(),
        is_complex: false,
    });
    let rows = IndependentRows::new(&data);
    // Unsigned bit order of the input coefficients after the Trans minus.
    let packed: Vec<_> = rows.terms().map(|(first, _, w)| (first, w.re)).collect();
    assert_eq!(
        packed,
        [
            (true, -2.),
            (true, large),
            (false, -1.5),
            (false, -large),
            (false, 1.5)
        ]
    );
    for (other, expected) in [(1, 1), (3, 2)] {
        let mut count = 0;
        rows.visit_row(&[0, other, 4, 5], |y, w| {
            if count == 0 {
                assert_eq!(y, [0, other, 4, 5]);
                assert!((w + C::from(2.)).norm() < 1e-14);
            } else {
                assert_eq!(y, [2, 3, 4, 5]);
                assert!((w + C::from(1.5)).norm() < 1e-14);
            }
            count += 1;
        })
        .unwrap();
        assert_eq!(count, expected);
    }
    // Positive terms sort together. Intermediate overflow is a hard failure.
    data.ls_transfer_terms = vec![hop(2, -f64::MAX), hop(2, f64::MAX), hop(2, -f64::MAX)];
    assert!(IndependentRows::new(&data)
        .visit_row(&[0, 3, 4, 5], |_, _| panic!())
        .is_err());
}
