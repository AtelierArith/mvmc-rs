//! Compare the actual packed CUDA strings after Pauli exclusions and signs
//! with C bounded Krylov destinations, including the three-word spin case.
use super::*;
use mvmc_core::lanczos::{ClassicDiagonal, ClassicRows};
use num_complex::Complex64 as C;
use tenferro_gpu::cuda::cuda_devices;

#[path = "../../../../crates/mvmc-core/tests/support/issue1142.rs"]
mod fixture;

#[test]
#[ignore = "requires CUDA, ordered classic destination probe"]
fn stabilized_streamed_destinations_match_c() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let source = canonical_kernel(66).0.into_owned()
        + r#"
extern "C" __global__ void destinations(const double* p, double* out, int ns) {
  CanonicalBits x = {};
  for (int i = 0; i < 2*ns; ++i) if (p[i]) x.flip(i);
  p += 2*ns;
  const int n = int(*p++);
  double projection, diagonal;
  streamed_potential_words(p + 6*n, ns, x.word, projection, diagonal);
  int count = 0;
  for (int i = 0; i < n; ++i, p += 6) {
    CanonicalBits y = x;
    rcx w = rc(diagonal, 0.);
    if (p[0] && !streamed_term(p, y, w)) continue;
    if (rc_zero(w)) continue;
    double* row = out + 1 + 8*count++;
    for (int j = 0; j < 3; ++j) {
      row[2*j] = unsigned(y.word[j]);
      row[2*j+1] = unsigned(y.word[j] >> 32);
    }
    row[6] = w.re;
    row[7] = w.im;
  }
  out[0] = count;
}
"#;
    for (data, key, expected) in fixture::cases() {
        let ns = data.modpara.nsite as usize;
        assert!(ns <= 66);
        let mut packed: Vec<f64> = (0..2 * ns)
            .map(|i| ((key[i / 64] >> (i % 64)) & 1) as f64)
            .collect();
        let rows = ClassicRows::new(&data);
        let count = pack_strings(&data, ns, false, Some(&rows), &mut packed).unwrap();
        potential::pack(&data, &mut packed, ClassicDiagonal::new(&data).terms()).unwrap();
        let mut actual = vec![0.; 1 + 8 * count];
        with_raw_exec(&mut engine, "stabilized.order", |exec| {
            let module = crate::load_module(exec, &source, &["destinations"])?;
            let input = exec.alloc_f64(packed.len())?;
            let output = exec.alloc_f64(actual.len())?;
            // SAFETY: a single thread emits the count and at most one
            // eight-double record per packed operator, including the diagonal.
            unsafe {
                exec.upload(exec.ptr(&input)?, &packed)?;
                exec.launch(
                    module.function("destinations")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[
                        Arg::P(exec.ptr(&input)?),
                        Arg::P(exec.ptr(&output)?),
                        Arg::I(ns as i32),
                    ],
                )?;
                exec.download(&mut actual, exec.ptr(&output)?)
            }
        })
        .unwrap();
        assert_eq!(actual[0] as usize, expected.len());
        for (row, (target, z)) in actual[1..].as_chunks::<8>().0.iter().zip(expected) {
            for (i, &word) in target.iter().enumerate() {
                assert_eq!(row[2 * i] as u64 | ((row[2 * i + 1] as u64) << 32), word);
            }
            // Dyadic coefficients and crossing signs only.
            assert!((C::new(row[6], row[7]) - z).norm() <= 8. * f64::EPSILON);
        }
    }
}
