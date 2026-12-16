//! Exercise the same shared cache that serves the streamed Lanczos traversal.
use super::*;

#[test]
#[ignore = "requires CUDA, streamed Krylov cache"]
fn streamed_cache_respects_full_keys_and_power_depth() {
    let source = crate::stabilized::canonical_kernel(66).0.into_owned()
        + r#"
__device__ bool matches_column(const StreamedColumn& column, int degree, int tag) {
  // No arithmetic in the cache. Allow one unit roundoff at the test scale.
  for (int k = 0; k <= degree; ++k) {
    const KrylovValue& v = column.x[k];
    if (!(fabs(v.phase.re - (k&1 ? 0. : 1.)) <= 2.3e-16 &&
          fabs(v.phase.im - (k&1 ? -1. : 0.)) <= 2.3e-16 &&
          fabs(v.log_abs - (tag+k)) <= 8e-15 &&
          fabs(v.log_error + (tag+k)) <= 8e-15)) return false;
  }
  return true;
}

__device__ StreamedColumn tagged_column(int tag) {
  StreamedColumn value = {};
  for (int k = 0; k < 4; ++k)
    value.x[k] = {k&1 ? rc(0.,-1.) : rc(1.,0.), double(tag+k), -double(tag+k)};
  return value;
}

extern "C" __global__ void probe_streamed_cache(double* result) {
  __shared__ StreamedCache cache;
  cache.clear();
  CanonicalBits empty = {};
  StreamedColumn out = {};
  result[0] = cache.get(empty, 0, out);
  const StreamedColumn a = tagged_column(10), b = tagged_column(20);
  cache.put(empty, 0, a);
  result[1] = cache.get(empty, 0, out) && matches_column(out, 0, 10);
  result[2] = cache.get(empty, 1, out);
  cache.put(empty, 3, a);
  cache.put(empty, 1, a);
  result[3] = cache.get(empty, 3, out) && matches_column(out, 3, 10);
  result[4] = cache.get(empty, 2, out) && matches_column(out, 2, 10);

  // More distinct upper words than slots guarantees a collision. Keep
  // words zero and one identical, with bit 63 occupied in both.
  CanonicalBits x = {}, y = {};
  x.flip(63);
  x.flip(127);
  y = x;
  constexpr int slots = StreamedCache::slots;
  int seen[slots] = {};
  for (int i = 1; i <= slots+1; ++i) {
    y.word[2] = i;
    const int index = StreamedCache::index(y);
    if (seen[index]) {
      x.word[2] = seen[index];
      break;
    }
    seen[index] = i;
  }
  result[5] = x.word[2] && x.word[2] != y.word[2] &&
              StreamedCache::index(x) == StreamedCache::index(y);
  cache.put(x, 3, a);
  result[6] = cache.get(y, 0, out);
  cache.put(y, 1, b);
  result[7] = cache.get(x, 0, out);
  result[8] = cache.get(y, 1, out) && matches_column(out, 1, 20);
  result[9] = cache.get(y, 2, out);
  cache.clear();
  result[10] = cache.get(y, 0, out);
  cache.put(x, 1, a);
  result[11] = cache.image(x, out) == -1;
  cache.put(x, 3, a, 42);
  cache.put(x, 1, b);
  result[12] = cache.image(x, out) == 42 && matches_column(out, 3, 10);
  result[13] = cache.image(y, out) == -1;
  cache.put(y, 3, b, 0);
  result[14] = cache.image(y, out) == 0 && matches_column(out, 3, 20);
  cache.clear();
  result[15] = cache.image(y, out) == -1;
}
"#;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut flags = [0.; 16];
    with_raw_exec(&mut engine, "stabilized.cache", |exec| {
        let module = crate::load_module(exec, &source, &["probe_streamed_cache"])?;
        let output = exec.alloc_f64(flags.len())?;
        // SAFETY: only thread zero operates on this block's cache. It writes
        // sixteen Boolean flags into the equally sized output allocation.
        unsafe {
            exec.launch(
                module.function("probe_streamed_cache")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&output)?)],
            )?;
            exec.download(&mut flags, exec.ptr(&output)?)
        }
    })
    .unwrap();
    assert_eq!(
        flags.map(|flag| flag != 0.),
        [
            false, true, false, true, true, true, false, false, true, false, false, true, true,
            true, true, true
        ]
    );
}
