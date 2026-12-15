//! Independent C 1.5.0 chains exercising the highest occupied bit.
use super::*;

fn model_and_trace(
    name: &str,
    ns: usize,
    ne: usize,
) -> (CanonicalLanczos, Vec<u64>, std::path::PathBuf) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809")
        .join(name);
    let data = mvmc_core::ExpertInput::parse_namelist(root.join("namelist.def"))
        .unwrap()
        .prepare_phys_cal(
            Some(&root.join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    assert_eq!(
        (data.modpara.nsite, data.modpara.nelec),
        (ns as i64, ne as i64)
    );
    let spin = data.modpara.nex_update_path == 2;
    assert_eq!(spin, name == "spin32");
    let model = CanonicalLanczos::prepare(data).unwrap();
    assert!(model.streamed);
    let trace = std::fs::read_to_string(root.join("order1.state"))
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(trace.len(), 6 * model.keys);
    let full = (1u64 << ns) - 1;
    for chain in trace.chunks_exact(3 * model.keys) {
        let rows = chain.as_chunks::<3>().0;
        assert!(rows.iter().any(|row| row[0] & (1 << (2 * ns - 1)) != 0));
        for &[key, _, _] in rows {
            assert_eq!(key & !(full | (full << ns)), 0);
            assert_eq!((key >> ns).count_ones(), ne as u32);
            assert_eq!((key & full).count_ones(), ne as u32);
            if spin {
                assert_eq!(key >> ns, full ^ (key & full));
            }
        }
    }
    (model, trace, root)
}

#[test]
fn stabilized_wide_streams_both_directions_of_high_bit_hopping_and_exchange() {
    for (name, ns, ne) in [
        ("mobile24", 24, 12),
        ("mobile32", 32, 16),
        ("dense32", 32, 26),
        ("spin32", 32, 16),
    ] {
        let (model, trace, _) = model_and_trace(name, ns, ne);
        assert_eq!(model.keys, 16);
        let low = 1 << ns;
        let high = 1 << (2 * ns - 1);
        let ends = low | high;
        let first = trace[0] & ends;
        assert!(first == low || first == high, "{name}");
        assert_eq!(trace[3 * (model.keys - 1)] & ends, first ^ ends, "{name}");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_mobile24_matches_c() {
    check_wide("mobile24", 24, 12);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_mobile32_matches_c() {
    check_wide("mobile32", 32, 16);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_dense32_matches_c() {
    check_wide("dense32", 32, 26);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_spin32_matches_c() {
    check_wide("spin32", 32, 16);
}

fn check_wide(name: &str, ns: usize, ne: usize) {
    let (model, trace, root) = model_and_trace(name, ns, ne);
    let read =
        |suffix: &str| std::fs::read_to_string(root.join(format!("order1.{suffix}"))).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (report, diag) = streamed_replay(&mut engine, &model, 2, &trace, name);
    let powers = read("powers");
    assert_eq!(powers.lines().count(), 2);
    for (i, row) in [0, report.samples - 1].into_iter().zip(powers.lines()) {
        let mut fields = row.split_whitespace();
        let key = fields.next().unwrap().parse::<u64>().unwrap();
        assert_eq!(key, diag.trace[3 * i]);
        let expected = fields.map(|v| v.parse().unwrap()).collect::<Vec<_>>();
        check_numeric(
            &format!("{name} coefficient powers"),
            &diag.powers[12 * i..12 * i + 9],
            &expected,
        );
    }
    check_compact_moments(&report, &diag, &read("moments"), 2, false);
    let actual = report.format_report();
    let expected = read("dat");
    assert!(actual.lines().take(2).eq(expected.lines().take(2)));
    let want = report_fields(&expected);
    assert_eq!(report.fit.rank, want[8] as usize);
    check_numeric(name, &report_fields(&actual), &want);
}
