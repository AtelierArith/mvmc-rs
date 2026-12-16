//! C power_lanczos_stabilized.c scale_pilot, including empty chains.
use super::*;

#[test]
#[ignore = "requires CUDA to combine resident pilot statistics"]
fn stabilized_multichain_pilot_matches_c() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/krylov_1183/pilot.tsv");
    let source = crate::stabilized::canonical_kernel(4).0.into_owned()
        + r#"
extern "C" __global__ void pilot_probe(const double* logs, int count, int powers, double* out) {
  const int chain = blockIdx.x;
  double* row = out + 9*chain;
  KrylovPilot pilot = {};
  for (int i = 0; i < count; ++i) {
    const double log2abs = logs[chain*count+i];
    if (isfinite(log2abs)) pilot.add({rc(1.,0.), 0.5*log2abs});
  }
  row[3] = 11.; // GC particle count
  row[8] = 17.; // following output
  for (int k = 0; k < powers; ++k) {
    // Guard against overlap across powers and contamination of an empty sum.
    if (k == 1) KrylovPilot{}.save(row, k);
    else pilot.save(row, k);
  }
}
"#;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let mut f = line.split_whitespace();
        let name = f.next().unwrap();
        let samples = f.next().unwrap().parse::<usize>().unwrap();
        let chains = f.next().unwrap().parse::<usize>().unwrap();
        let expected = f.next().unwrap().parse::<f64>().unwrap();
        let logs = f.map(|v| v.parse::<f64>().unwrap()).collect::<Vec<_>>();
        assert_eq!(logs.len(), samples * chains);
        for powers in [3, 4] {
            let mut actual = vec![0.; 9 * chains];
            with_raw_exec(&mut engine, "stabilized.pilot_probe", |exec| {
                let module = crate::load_module(
                    exec,
                    &source,
                    &["pilot_probe", "combine_stabilized_pilot"],
                )?;
                let x = exec.alloc_f64(logs.len())?;
                let out = exec.alloc_f64(actual.len())?;
                // SAFETY: one block per chain reads a contiguous row. The
                // second launch has one lane per power and stride nine.
                unsafe {
                    exec.upload(exec.ptr(&x)?, &logs)?;
                    exec.launch(
                        module.function("pilot_probe")?,
                        (chains as u32, 1, 1),
                        1,
                        0,
                        &[
                            Arg::P(exec.ptr(&x)?),
                            Arg::I(samples as i32),
                            Arg::I(powers),
                            Arg::P(exec.ptr(&out)?),
                        ],
                    )?;
                    exec.launch(
                        module.function("combine_stabilized_pilot")?,
                        (1, 1, 1),
                        32,
                        0,
                        &[
                            Arg::P(exec.ptr(&out)?),
                            Arg::I(chains as i32),
                            Arg::I(samples as i32),
                            Arg::I(9),
                            Arg::I(powers),
                        ],
                    )?;
                    exec.download(&mut actual, exec.ptr(&out)?)
                }
            })
            .unwrap();
            for row in actual.as_chunks::<9>().0 {
                for (k, &value) in row.iter().enumerate() {
                    let want = match k {
                        1 | 4..=7 => 0.,
                        3 if powers == 3 => 11.,
                        8 => 17.,
                        _ => expected,
                    };
                    // Two relative rounding units for exp/log differences.
                    assert!(
                        (value - want).abs() <= 2. * f64::EPSILON * want.abs().max(1.),
                        "{name} {powers} powers slot {k}: {value} vs {want}"
                    );
                }
            }
        }
    }
}
