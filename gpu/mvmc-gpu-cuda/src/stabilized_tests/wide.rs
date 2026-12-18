//! Independent C 1.5.0 chains exercising the highest occupied bit.
use super::*;

// Build only the regular input index table, never the expected results.
// The C fixture uses a single translation-invariant parameter per distance.
pub(crate) fn cyclic_input(root: &std::path::Path, complex: bool, ns: usize) -> std::path::PathBuf {
    use std::{fs, io::Write};
    let dir =
        std::env::temp_dir().join(format!("cuda-cyclic{ns}-{complex}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(root).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().is_some_and(|ext| ext == "def") {
            fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    let mut table = std::io::BufWriter::new(fs::File::create(dir.join("orbitalidx.def")).unwrap());
    writeln!(table,"====================\nNOrbitalIdx {ns}\nComplexType {}\n====================\n====================",u8::from(complex)).unwrap();
    for i in 0..ns {
        for j in 0..ns {
            writeln!(table, "{i} {j} {} 1", (j + ns - i) % ns).unwrap();
        }
    }
    for i in 0..ns {
        writeln!(table, "{i} 1").unwrap();
    }
    table.flush().unwrap();
    dir
}

fn occupied(row: &[u64], i: usize) -> bool {
    row[i / 64] & (1u64 << (i % 64)) != 0
}

pub(super) fn wide_input(root: &std::path::Path, ns: usize) -> mvmc_core::ExpertModeData {
    let generated = (ns >= 256).then(|| cyclic_input(root, false, ns));
    let input = generated.as_deref().unwrap_or(root);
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
    data
}

fn model_and_trace(
    name: &str,
    ns: usize,
    ne: usize,
) -> (CanonicalLanczos, Vec<u64>, std::path::PathBuf) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stabilized_809")
        .join(name);
    let data = wide_input(&root, ns);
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
fn stabilized_mobile512_matches_c() {
    check_wide("mobile512", 512, 8);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_mobile513_matches_c() {
    check_wide("mobile513", 513, 8);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_half256_matches_c() {
    check_wide("half256", 256, 128);
}

fn check_wide(name: &str, ns: usize, ne: usize) {
    check_wide_mode(name, ns, ne, false);
}
fn check_wide_mode(name: &str, ns: usize, ne: usize, pair: bool) {
    let (model, trace, root) = model_and_trace(name, ns, ne);
    let read =
        |suffix: &str| std::fs::read_to_string(root.join(format!("order1.{suffix}"))).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (report, diag) = streamed_replay_mode(&mut engine, &model, 2, &trace, name, pair);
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
    let got = report_fields(&actual);
    if name == "half256" {
        check_half_jackknife(&diag, &read("blocks"), &got, &want);
        check_numeric(name, &got[..3], &want[..3]);
        check_numeric(name, &got[4..], &want[4..]);
    } else {
        check_numeric(name, &got, &want);
    }
}

// Independent closed form for this real rank-two fixture only. Quantify
// propagation of the measured block differences through the jackknife.
fn half_leave(blocks: &[[f64; 12]]) -> [f64; 4] {
    std::array::from_fn(|omit| {
        let [s, h, _, m, t, k, adj, n, u, l, _, p] =
            std::array::from_fn(|i| blocks.iter().map(|b| b[i]).sum::<f64>() - blocks[omit][i]);
        // Smaller root of det(H - E S) and the ratio c1/c0.
        let z = (k + adj) * 0.5;
        let a = s * u - t * t;
        let b = 2. * t * z - s * l - u * h;
        let c = h * l - z * z;
        let e = (-b - (b * b - 4. * a * c).sqrt()) / (2. * a);
        let r = -(h - e * s) / (z - e * t);
        (m + 2. * n * r + p * r * r) / (s + 2. * t * r + u * r * r)
    })
}

fn check_half_jackknife(diag: &Diagnostics, text: &str, got: &[f64], want: &[f64]) {
    let rows = |tag| {
        text.lines()
            .filter_map(move |row| row.strip_prefix(tag))
            .map(|line| {
                line.split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            })
    };
    let reference: Vec<[f64; 12]> = rows("block ").map(|v| v.try_into().unwrap()).collect();
    let leave: Vec<_> = rows("leave ").collect();
    assert_eq!(diag.matrices.len(), 48);
    assert!(diag
        .matrices
        .iter()
        .all(|z| z.im.abs() <= 256. * f64::EPSILON));
    let device: Vec<[f64; 12]> = diag
        .matrices
        .as_chunks::<12>()
        .0
        .iter()
        .map(|m| {
            // Packed upper S, K, K†, H² in C order.
            [0, 4, 4, 8, 2, 6, 5, 10, 3, 7, 7, 11].map(|i| m[i].re)
        })
        .collect();
    assert_eq!((device.len(), reference.len(), leave.len()), (4, 4, 4));
    for (a, b) in device.iter().flatten().zip(reference.iter().flatten()) {
        // One binary64 ulp at the first log amplitude (~354).
        assert!((a - b).abs() <= 256. * f64::EPSILON);
    }
    let c = half_leave(&reference);
    check_numeric(
        "C leave-one-out",
        &c,
        &leave.iter().map(|v| v[0]).collect::<Vec<_>>(),
    );
    let error = |x: [f64; 4], report: &[f64]| {
        let mean = x.iter().sum::<f64>() / 4.;
        let var = 0.75 * x.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
        var.sqrt().hypot(2. * report[0] * report[1])
    };
    let shift = error(half_leave(&device), got) - error(c, want);
    // Keep an absolute C comparison as well as the original bound on
    // the residual after accounting for the independently predicted shift.
    assert!(leave.iter().all(|v| v[2] < 1e-12));
    let condition = leave.iter().map(|v| v[1]).fold(0., f64::max);
    assert!((got[3] - want[3]).abs() <= 256. * f64::EPSILON * condition);
    check_numeric("variance SE propagation", &[got[3] - want[3]], &[shift]);
}

#[cfg(feature = "two-gpu-tests")]
#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_stabilized_single_streamed_chain_matches_c() {
    check_independent_operators(true, true);
    for (name, ns, ne) in [
        ("mobile24", 24, 12),
        ("spin32", 32, 16),
        ("mobile65", 65, 32),
    ] {
        check_wide_mode(name, ns, ne, true);
    }
}
