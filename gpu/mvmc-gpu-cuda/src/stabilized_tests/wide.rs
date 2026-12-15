//! Independent C 1.5.0 chains exercising the highest occupied bit.
use super::*;

// Build only the regular input index table, never the expected results.
// The C fixture uses a single translation-invariant parameter per distance.
pub(crate) fn cyclic_input(root: &std::path::Path, complex: bool) -> std::path::PathBuf {
    use std::{fs, io::Write};
    let dir = std::env::temp_dir().join(format!("cuda-cyclic256-{complex}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(root).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().is_some_and(|ext| ext == "def") {
            fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    let mut table = std::io::BufWriter::new(fs::File::create(dir.join("orbitalidx.def")).unwrap());
    writeln!(table,"====================\nNOrbitalIdx 256\nComplexType {}\n====================\n====================",u8::from(complex)).unwrap();
    for i in 0..256 {
        for j in 0..256 {
            writeln!(table, "{i} {j} {} 1", (j + 256 - i) % 256).unwrap();
        }
    }
    for i in 0..256 {
        writeln!(table, "{i} 1").unwrap();
    }
    table.flush().unwrap();
    dir
}

fn occupied(row: &[u64], i: usize) -> bool {
    row[i / 64] & (1u64 << (i % 64)) != 0
}

fn model_and_trace(
    name: &str,
    ns: usize,
    ne: usize,
) -> (CanonicalLanczos, Vec<u64>, std::path::PathBuf) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809")
        .join(name);
    let generated = (ns == 256).then(|| cyclic_input(&root, false));
    let input = generated.as_ref().unwrap_or(&root);
    let data = mvmc_core::ExpertInput::parse_namelist(input.join("namelist.def"))
        .unwrap()
        .prepare_phys_cal(
            Some(&root.join("initial.def")),
            None,
            &mvmc_core::SingleProcessReducer,
        )
        .unwrap()
        .data;
    if let Some(dir) = generated {
        std::fs::remove_dir_all(dir).unwrap();
    }
    assert_eq!(
        (data.modpara.nsite, data.modpara.nelec),
        (ns as i64, ne as i64)
    );
    let spin = data.modpara.nex_update_path == 2;
    assert_eq!(spin, name.starts_with("spin"));
    let model = CanonicalLanczos::prepare(data).unwrap();
    assert!(model.streamed);
    let trace = std::fs::read_to_string(root.join("order1.state"))
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    let width = model.trace_width();
    assert_eq!(trace.len(), 2 * width * model.keys);
    for chain in trace.chunks_exact(width * model.keys) {
        assert!(chain
            .chunks_exact(width)
            .any(|row| occupied(row, 2 * ns - 1)));
        for row in chain.chunks_exact(width) {
            assert!((2 * ns..64 * (width - 2)).all(|i| !occupied(row, i)));
            for offset in [0, ns] {
                assert_eq!((0..ns).filter(|&i| occupied(row, i + offset)).count(), ne);
            }
            if spin {
                assert!((0..ns).all(|i| occupied(row, i) != occupied(row, ns + i)));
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
        ("spin64", 64, 32),
        ("mobile65", 65, 32),
    ] {
        let (model, trace, _) = model_and_trace(name, ns, ne);
        let last = &trace[model.trace_width() * (model.keys - 1)..];
        assert_ne!(occupied(&trace, ns), occupied(&trace, 2 * ns - 1), "{name}");
        for i in [ns, 2 * ns - 1] {
            assert_ne!(occupied(&trace, i), occupied(last, i), "{name}");
        }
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

#[test]
#[ignore = "requires CUDA"]
fn stabilized_spin64_matches_c() {
    check_wide("spin64", 64, 32);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_mobile65_matches_c() {
    check_wide("mobile65", 65, 32);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_mobile256_matches_c() {
    check_wide("mobile256", 256, 8);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_half256_matches_c() {
    check_wide("half256", 256, 128);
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
        let width = model.trace_width();
        for w in 0..width - 2 {
            let key = fields.next().unwrap().parse::<u64>().unwrap();
            assert_eq!(key, diag.trace[width * i + w]);
        }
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
