//! C 1.5.0 first-order reference for occupations crossing bit 31 (#1055).
use super::*;

#[test]
#[ignore = "requires CUDA, compact and streamed 20-site pure spin chains"]
fn stabilized_spin20_matches_c() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809/spin20");
    let data = mvmc_core::ExpertInput::parse_namelist(root.join("namelist.def"))
        .unwrap()
        .prepare_phys_cal(
            Some(&root.join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    let read =
        |suffix: &str| std::fs::read_to_string(root.join(format!("order1.{suffix}"))).unwrap();
    let trace = read("state")
        .split_whitespace()
        .map(|v| v.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    let samples = data.modpara.nvmc_sample as usize;
    assert_eq!(trace.len(), 6 * samples);
    let full = (1_u64 << 20) - 1;
    for chain in trace.chunks_exact(3 * samples) {
        let rows = chain.as_chunks::<3>().0;
        assert!(rows.iter().any(|row| row[0] & (1 << 39) != 0));
        for &[bits, _, _] in rows {
            let up = bits & full;
            assert_eq!(up.count_ones(), 10);
            assert_eq!(bits >> 20, full ^ up);
        }
    }

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for streamed in [false, true] {
        let model = if streamed {
            CanonicalLanczos::prepare_with_limit(data.clone(), 0).unwrap()
        } else {
            CanonicalLanczos::prepare(data.clone()).unwrap()
        };
        assert_eq!(model.streamed, streamed);
        let (report, diag) = if streamed {
            streamed_replay(&mut engine, &model, 2, &trace, "spin20")
        } else {
            let before = raw_exec_counters();
            let report = model.run(&mut engine).unwrap();
            let traffic = raw_exec_counters() - before;
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (2, 2, 4)
            );
            let mut diag = Diagnostics::default();
            model.execute(&mut engine, None, Some(&mut diag)).unwrap();
            assert_eq!(diag.powers.len(), 12 * 184_756);
            assert_eq!(diag.trace, trace, "compact spin20 occupation, state, draws");
            (report, diag)
        };
        let powers = read("powers");
        assert_eq!(powers.lines().count(), 2);
        for (sample, line) in [0, samples - 1].into_iter().zip(powers.lines()) {
            let mut fields = line.split_whitespace();
            let bits = fields.next().unwrap().parse::<u64>().unwrap();
            assert_eq!(bits, diag.trace[3 * sample]);
            // Compact rows are the balanced up masks in increasing order.
            let row = if streamed {
                sample
            } else {
                (0..(bits & full)).filter(|m| m.count_ones() == 10).count()
            };
            let want = fields.map(|v| v.parse().unwrap()).collect::<Vec<_>>();
            check_numeric("spin20 powers", &diag.powers[12 * row..12 * row + 9], &want);
        }
        check_compact_moments(&report, &diag, &read("moments"), 2, false);
        let actual = report.format_report();
        let expected = read("dat");
        assert!(actual.lines().take(2).eq(expected.lines().take(2)));
        let want = report_fields(&expected);
        assert_eq!(report.fit.rank, want[8] as usize);
        check_numeric("spin20 report", &report_fields(&actual), &want);
    }
}
