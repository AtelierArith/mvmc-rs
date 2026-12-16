//! Fixed-sector bounded C 1.5.0 rows after applying all fermionic signs.
use mvmc_core::lanczos::ClassicHamiltonian;
use mvmc_expert_parsers::{CoulombInterTerm, ExchangeTerm, ExpertModeData, Spin, TransferTerm};
use num_complex::Complex64 as C;

fn words(fields: &[&str]) -> Vec<u64> {
    fields.iter().map(|v| v.parse().unwrap()).collect()
}

pub type Case = (ExpertModeData, Vec<u64>, Vec<(Vec<u64>, C)>);
pub fn cases() -> Vec<Case> {
    let mut lines = include_str!("../../../../tests/fixtures/krylov_1142/order.tsv").lines();
    let mut cases = Vec::new();
    while let Some(header) = lines.next() {
        let h: Vec<_> = header.split_whitespace().collect();
        assert_eq!(h[0], "case");
        let n: usize = h[2].parse().unwrap();
        let source = words(&h[3..]);
        let mut data = ExpertModeData::new();
        data.modpara.nsite = n as i64;
        data.modpara.nelec = (n / 2) as i64;
        if h[1] == "spin" {
            data.modpara.nex_update_path = 2;
            data.modpara.nlocspin = n as i64;
        }
        let mut expected = Vec::new();
        for line in lines.by_ref() {
            let f: Vec<_> = line.split_whitespace().collect();
            let site = |k: usize| f[k].parse().unwrap();
            let value = |k: usize| f[k].parse().unwrap();
            match f[0] {
                "trans" => data.transfer_terms.push(TransferTerm {
                    site1: site(1),
                    spin1: Spin::from_code(site(2)).unwrap(),
                    site2: site(3),
                    spin2: Spin::from_code(site(4)).unwrap(),
                    value: C::new(value(5), value(6)),
                }),
                "inter" => data.coulomb_inter_terms.push(CoulombInterTerm {
                    site1: site(1),
                    site2: site(2),
                    value: value(3),
                }),
                "exchange" => data.exchange_terms.push(ExchangeTerm {
                    site1: site(1),
                    site2: site(2),
                    value: value(3),
                }),
                "row" => expected.push((words(&f[3..]), C::new(value(1), value(2)))),
                "end" => break,
                _ => panic!("{line}"),
            }
        }
        ClassicHamiltonian::new(&data)
            .unwrap()
            .swap_terms(&mut data);
        cases.push((data, source, expected));
    }
    cases
}
