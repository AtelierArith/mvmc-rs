//! C 1.5.0 bounded_krylov_engine.c orders destinations by unsigned words.
use mvmc_core::{
    gc::visit_stabilized_rows, qp::init_qp_weight, ExpertModeData, VmcOptimizationState,
};
use mvmc_expert_parsers::{Spin, TransferTerm};

fn setup(n: usize) -> (ExpertModeData, VmcOptimizationState) {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = n as i64;
    data.modpara.grand_canonical = true;
    data.modpara.nmp_trans = 1;
    data.modpara.nsp_gauss_leg = 1;
    data.para_qp_trans = vec![1.0.into()];
    data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::filled(n, 0));
    data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(n, 1));
    init_qp_weight(&mut data);
    let state = VmcOptimizationState::zeros(n, 1, 0, 1, 1, 1, true, false);
    (data, state)
}

#[test]
fn stabilized_gc_rejects_nonfinite_active_hop_before_callback() {
    let (mut data, state) = setup(2);
    for _ in 0..2 {
        data.transfer_terms.push(TransferTerm {
            site1: 1,
            spin1: Spin::Up,
            site2: 0,
            spin2: Spin::Up,
            value: f64::MAX.into(),
        });
    }
    let err = visit_stabilized_rows(&data, &state, [vec![0, 2]], |_, _, _| panic!()).unwrap_err();
    assert!(err.contains("nonfinite GC Krylov transfer"), "{err}");
}

#[test]
fn stabilized_gc_rows_follow_c_destination_words_and_signs() {
    for (n, source) in [(4usize, vec![1, 2, 5, 6]), (67, vec![1, 64, 69, 132])] {
        let (mut data, state) = setup(n);
        let spin = |i| if i < n { Spin::Up } else { Spin::Down };
        let mut expected = Vec::new();
        for line in include_str!("../../../tests/fixtures/krylov_1140/order.tsv").lines() {
            let mut fields = line.split_whitespace();
            if fields.next().unwrap().parse::<usize>().unwrap() != n {
                continue;
            }
            let from = fields.next().unwrap().parse::<usize>().unwrap();
            let to = fields.next().unwrap().parse::<usize>().unwrap();
            let sign = fields.next().unwrap().parse::<f64>().unwrap();
            let words = fields
                .map(|w| w.parse::<u64>().unwrap())
                .collect::<Vec<_>>();
            expected.push((words, sign));
            // Direct visitors can receive duplicate, uncompacted transfers.
            // The two directed input values give -Trans = +1 in the C probe.
            for value in [-1.5, 0.5] {
                data.transfer_terms.push(TransferTerm {
                    site1: (to % n) as i64,
                    spin1: spin(to),
                    site2: (from % n) as i64,
                    spin2: spin(from),
                    value: value.into(),
                });
            }
        }
        data.transfer_terms.reverse();
        assert_eq!(expected.len(), if n == 4 { 9 } else { 15 });
        visit_stabilized_rows(&data, &state, [source], |_, _, row| {
            assert_eq!(row.len(), expected.len());
            for ((labels, weight), (words, sign)) in row.into_iter().zip(&expected) {
                let mut actual = vec![0u64; (2 * n).div_ceil(64)];
                for i in labels {
                    actual[i / 64] |= 1 << (i % 64);
                }
                assert_eq!(&actual, words, "sites={n}");
                assert!(
                    (weight.re - sign).abs() <= f64::EPSILON && weight.im.abs() <= f64::EPSILON
                );
            }
        })
        .unwrap();
    }
}
