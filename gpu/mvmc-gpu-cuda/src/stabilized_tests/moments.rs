//! Cancellation in C v1.5.0 per-chain matrix blocks (#1174).
use super::*;

#[test]
#[ignore = "requires CUDA to exercise resident block sums"]
fn stabilized_block_cancellation_matches_c() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/krylov_1174/products.tsv");
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for line in std::fs::read_to_string(fixtures).unwrap().lines() {
        let mut fields = line.split_whitespace();
        inputs.push(match fields.next().unwrap() {
            "canonical" => 3.,
            "gc" => 1.,
            "independent" => 2.,
            mode => panic!("unexpected C fixture mode {mode}"),
        });
        let numbers: Vec<f64> = fields.map(|v| v.parse().unwrap()).collect();
        assert_eq!(numbers.len(), 8);
        inputs.extend_from_slice(&numbers[..6]);
        expected.extend_from_slice(&numbers[6..]);
    }
    assert!(!expected.is_empty());
    let source = crate::stabilized::canonical_kernel(4).0.into_owned()
        + r#"
extern "C" __global__ void block_probe(const double* input, rcx* output, int n) {
  // Supply precomputed products in the second factor with unit first
  // factor and zero log scales. No log/exp round trip before cancellation.
  for (int r = 0; r < n; ++r) {
    const double* p = input + 7*r;
    const int d = p[0] == 3. ? 3 : 2;
    const int shift = p[0] == 2. ? 2 : 1;
    KrylovValue table[12] = {};
    double scales[4] = {}, guide[3] = {};
    for (int k = 0; k < 3; ++k) {
      table[4*k].phase = rc(1.,0.);
      table[4*k+1+shift].phase = rc(p[1+2*k],p[2+2*k]);
    }
    rcx block[27];
    canonical_moments(3, 3, d, nullptr, table, scales, guide, block, shift);
    output[r] = block[d*d+d]; // K(0,1), column-major
  }
}
"#;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut actual = vec![0.; expected.len()];
    with_raw_exec(&mut engine, "stabilized.block_sums", |exec| {
        let module = crate::load_module(exec, &source, &["block_probe"])?;
        let input = exec.alloc_f64(inputs.len())?;
        let output = exec.alloc_f64(actual.len())?;
        // SAFETY: the single thread reads seven doubles and writes two per row.
        unsafe {
            exec.upload(exec.ptr(&input)?, &inputs)?;
            exec.launch(
                module.function("block_probe")?,
                (1, 1, 1),
                1,
                0,
                &[
                    Arg::P(exec.ptr(&input)?),
                    Arg::P(exec.ptr(&output)?),
                    Arg::I((actual.len() / 2) as i32),
                ],
            )?;
            exec.download(&mut actual, exec.ptr(&output)?)
        }
    })
    .unwrap();
    for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        // Four roundoffs at the result scale, including the 2^-60 residual.
        let tolerance = 4. * f64::EPSILON * b.abs().max(2f64.powi(-60));
        assert!((a - b).abs() <= tolerance, "entry {i}: {a} vs {b}");
    }
}
