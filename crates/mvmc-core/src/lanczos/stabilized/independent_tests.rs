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
    for name in ["scaled", "mixed", "clean", "hollow", "resolved", "same"] {
        let dir = root.join("krylov_1165").join(name);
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
