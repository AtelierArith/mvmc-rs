//! C v1.5.0 classic_krylov_model.c, tested before any exclusion by occupancy.
use mvmc_core::lanczos::{visit_canonical_terms, ClassicDiagonal, ClassicHamiltonian};
use mvmc_expert_parsers::{
    CoulombInterTerm, CoulombIntraTerm, ExchangeTerm, ExpertModeData, HundTerm, Spin, TransferTerm,
};
use num_complex::Complex64 as C;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical;

type Term = (Vec<usize>, C);

fn check_model(name: &str, data: &mut ExpertModeData, status: &str, expected: Vec<Term>) {
    let mut model = match ClassicHamiltonian::new(data) {
        Ok(m) => {
            assert_eq!(status, "ok", "{name}");
            m
        }
        Err(message) => {
            assert_ne!(status, "ok", "{name}: {message}");
            assert!(
                message.to_lowercase().replace('-', "").contains(status),
                "{name}: {message}"
            );
            return;
        }
    };
    let original = data.transfer_terms.clone();
    model.swap_terms(data);
    let mut actual = Vec::new();
    visit_canonical_terms(data, false, |pairs, z| {
        actual.push((
            pairs.iter().flat_map(|&(i, j)| [i, j]).collect::<Vec<_>>(),
            z,
        ));
    });
    // Reinsert the diagonal transfers moved to the sorted diagonal table
    // to compare the original model order before bounded row evaluation.
    let diagonal = ClassicDiagonal::new(data);
    for (index, t) in data.transfer_terms.iter().enumerate() {
        if t.site1 == t.site2 {
            let orbital = t.site1 as usize + 4 * t.spin1.as_code() as usize;
            let &(i, j, weight) = diagonal
                .terms()
                .iter()
                .find(|&&(i, j, _)| i == orbital && j == orbital)
                .unwrap();
            actual.insert(index, (vec![i, j], C::from(weight)));
        }
    }
    // Expand the density products in C spin order.
    let mut exchange = actual.split_off(data.transfer_terms.len());
    for t in &data.coulomb_intra_terms {
        let i = t.site as usize;
        actual.push((vec![i, i, i + 4, i + 4], C::from(t.value)));
    }
    for t in &data.coulomb_inter_terms {
        for s in [0, 4] {
            for u in [0, 4] {
                let (i, j) = (t.site1 as usize + s, t.site2 as usize + u);
                actual.push((vec![i, i, j, j], C::from(t.value)));
            }
        }
    }
    for t in &data.hund_terms {
        for s in [0, 4] {
            let (i, j) = (t.site1 as usize + s, t.site2 as usize + s);
            actual.push((vec![i, i, j, j], C::from(-t.value)));
        }
    }
    actual.append(&mut exchange);
    assert_eq!(actual.len(), expected.len(), "{name}");
    for ((a, x), (b, y)) in actual.into_iter().zip(expected) {
        assert_eq!(a, b, "{name}");
        // Small dyadic coefficients after compensated cancellation.
        numerical::assert_close(x.re, y.re, 2e-15, 2e-15, name);
        numerical::assert_close(x.im, y.im, 2e-15, 2e-15, name);
    }
    model.swap_terms(data);
    assert_eq!(
        data.transfer_terms, original,
        "raw input must survive repeated bins"
    );
}

#[test]
fn stabilized_classic_model_matches_c() {
    let mut lines = include_str!("../../../tests/fixtures/krylov_1133/models.tsv").lines();
    while let Some(header) = lines.next() {
        let h: Vec<_> = header.split_whitespace().collect();
        assert_eq!(h[0], "case");
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.nelec = if h[2] == "gc" { 0 } else { 2 };
        data.modpara.grand_canonical = h[2] == "gc";
        data.modpara.nex_update_path = if h[2] == "spin" { 2 } else { 0 };
        data.modpara.nlocspin = if h[2] == "spin" { 4 } else { 0 };
        let mut expected = Vec::new();
        for row in lines.by_ref() {
            let f: Vec<_> = row.split_whitespace().collect();
            let i = |k: usize| f[k].parse::<i64>().unwrap();
            let x = |k: usize| f[k].parse::<f64>().unwrap();
            match f[0] {
                "trans" => data.transfer_terms.push(TransferTerm {
                    site1: i(1),
                    spin1: Spin::from_code(i(2)).unwrap(),
                    site2: i(3),
                    spin2: Spin::from_code(i(4)).unwrap(),
                    value: C::new(x(5), x(6)),
                }),
                "intra" => data.coulomb_intra_terms.push(CoulombIntraTerm {
                    site: i(1),
                    value: x(2),
                }),
                "inter" => data.coulomb_inter_terms.push(CoulombInterTerm {
                    site1: i(1),
                    site2: i(2),
                    value: x(3),
                }),
                "hund" => data.hund_terms.push(HundTerm {
                    site1: i(1),
                    site2: i(2),
                    value: x(3),
                }),
                "exchange" => data.exchange_terms.push(ExchangeTerm {
                    site1: i(1),
                    site2: i(2),
                    value: x(3),
                }),
                "term" => expected.push((
                    f[3..].iter().map(|s| s.parse().unwrap()).collect(),
                    C::new(x(1), x(2)),
                )),
                "end" => break,
                _ => panic!("{row}"),
            }
        }
        check_model(h[1], &mut data, h[3], expected);
    }
}
