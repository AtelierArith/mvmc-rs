//! C 1.5.0 reference for mobile down spins at both ends of a 48-bit mask.
use super::*;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809/mobile24")
}

fn model() -> CanonicalLanczos {
    let data = mvmc_core::ExpertInput::parse_namelist(root().join("namelist.def"))
        .unwrap()
        .prepare_phys_cal(
            Some(&root().join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    assert_eq!((data.modpara.nsite, data.modpara.nelec), (24, 12));
    CanonicalLanczos::prepare(data).unwrap()
}

fn read(suffix: &str) -> String {
    std::fs::read_to_string(root().join(format!("order1.{suffix}"))).unwrap()
}

fn trace() -> Vec<u64> {
    read("state")
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect()
}

#[test]
fn stabilized_mobile24_streams_both_directions_of_high_bit_hopping() {
    let model = model();
    assert!(model.streamed);
    assert_eq!(model.keys, 16);
    let trace = trace();
    assert_eq!(trace.len(), 6 * model.keys);
    for &[key, _, _] in trace.as_chunks::<3>().0 {
        assert_eq!(key >> 48, 0);
        assert_eq!((key >> 24).count_ones(), 12);
        assert_eq!((key & ((1 << 24) - 1)).count_ones(), 12);
    }
    // Both endpoint power snapshots have an allowed down-spin hop.
    // The occupied endpoint switches from site 0 to site 23.
    let ends = (1 << 24) | (1 << 47);
    assert_eq!(trace[0] & ends, 1 << 24);
    assert_eq!(trace[3 * (model.keys - 1)] & ends, 1 << 47);
}

#[test]
#[ignore = "requires CUDA; streamed 24-site half-filled C chains"]
fn stabilized_mobile24_matches_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (report, diag) = streamed_replay(&mut engine, &model(), 2, &trace(), "mobile24");
    let powers = read("powers");
    assert_eq!(powers.lines().count(), 2);
    for (i, row) in [0, report.samples - 1].into_iter().zip(powers.lines()) {
        let mut fields = row.split_whitespace();
        let key = fields.next().unwrap().parse::<u64>().unwrap();
        assert_eq!(key, diag.trace[3 * i]);
        let expected = fields.map(|v| v.parse().unwrap()).collect::<Vec<_>>();
        check_numeric(
            "mobile24 coefficient powers",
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
    check_numeric("mobile24", &report_fields(&actual), &want);
}
