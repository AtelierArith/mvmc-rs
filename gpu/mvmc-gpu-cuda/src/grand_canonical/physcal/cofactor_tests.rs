//! Compare the paired GC derivative path with explicit two-label deletions.
use super::{upload, with_kernel_exec, Arg, CudaEngine, SOURCE, THREADS};
use num_complex::Complex64 as C;
use std::time::Instant;
use tenferro_gpu::cuda::cuda_devices;

const PROBE: &str = r#"
extern "C" __global__ void gc_cofactor_probe(const rcx* x, const int* labels, rcx* a, rcx* work,
    int* status, int n, int paired) {
  if (paired) {
    rc_gather(a, labels, n, -1, -1, x, 0, n);
    const bool ok = gc_inverse_cofactors(a, work, n, x, labels, 0, n);
    if (threadIdx.x == 0) *status = ok;
    return;
  }
  const int m = n - 2;
  rcx* vec = a + n*n;
  for (int i = 0; i < n; ++i) {
    for (int j = i+1; j < n; ++j) {
      rc_gather(a, labels, n, i, j, x, 0, n);
      const rcx pf = rc_block_pfaffian(a, m, vec, vec + m);
      if (threadIdx.x == 0) work[i + j*n] = ((i+j)&1) ? pf : rc_neg(pf);
      __syncthreads();
    }
  }
}
"#;

// Large entries pair opposite halves and force pivot permutations. The small
// dense perturbation has row sum < 0.12 for n <= 32. Isolate the first pair
// to force an exact zero or a tiny pivot without making its minor vanish.
fn plane(n: usize, isolated: Option<f64>) -> Vec<C> {
    let mut x = vec![C::ZERO; n * n];
    for j in 1..n {
        for i in 0..j {
            let z = if let Some(pivot) = isolated.filter(|_| i == 0 || i == n / 2 || j == n / 2) {
                C::new(if i == 0 && j == n / 2 { pivot } else { 0. }, 0.)
            } else if j == i + n / 2 {
                C::new(1., (i + 1) as f64 / n as f64)
            } else {
                C::new(
                    ((i * 7 + j * 3) % 11) as f64 - 5.,
                    ((i * 5 + j) % 9) as f64 - 4.,
                ) / 2048.
            };
            x[i + n * j] = z;
            x[j + n * i] = -z;
        }
    }
    x
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gc_inverse_cofactors_match_signed_minors() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let source = format!("{SOURCE}\n{PROBE}");
    with_kernel_exec(&mut engine, "test.gc.cofactors", |exec| {
        let kernel = "gc_cofactor_probe";
        let module = crate::load_module(exec, &source, &[kernel])?;
        for (n, pivot) in [
            (8, None),
            (10, None),
            (16, None),
            (32, None),
            (10, Some(0.)),
            (10, Some(1e-20)),
        ] {
            let x = plane(n, pivot);
            let labels: Vec<i32> = (0..n as i32).collect();
            let ids = upload(exec, &labels)?;
            let input = upload(exec, &x)?;
            let a = exec.alloc_f64(2 * (n * n + 2 * n))?;
            let work = exec.alloc_f64(2 * (n * n + n))?;
            let status = exec.alloc_bytes(4)?;
            // SAFETY: work has room for n*n complex entries plus scratch.
            // Minors fill only the upper triangle. Initialize the remaining slots.
            unsafe {
                exec.zero_bytes(exec.ptr(&work)?, 16 * n * n)?;
            }
            let launch = |paired: bool| {
                // SAFETY: one full block owns both complex workspaces, all
                // inputs are square even planes, and the status is one i32.
                unsafe {
                    exec.launch(
                        module.function(kernel)?,
                        (1, 1, 1),
                        THREADS,
                        0,
                        &[
                            Arg::P(exec.ptr(&input)?),
                            Arg::P(exec.ptr(&ids)?),
                            Arg::P(exec.ptr(&a)?),
                            Arg::P(exec.ptr(&work)?),
                            Arg::P(exec.ptr(&status)?),
                            Arg::I(n as i32),
                            Arg::I(i32::from(paired)),
                        ],
                    )
                }
            };
            let mut ok = [-1i32];
            let mut actual = vec![C::ZERO; n * n];
            let mut expected = actual.clone();
            launch(true)?;
            // SAFETY: status and work have room for these downloads. Only
            // the upper triangle of a successful factorization is compared.
            unsafe {
                exec.download(&mut ok, exec.ptr(&status)?)?;
                exec.download(&mut actual, exec.ptr(&work)?)?;
                launch(false)?;
                exec.download(&mut expected, exec.ptr(&work)?)?;
            }
            exec.synchronize()?;
            assert_eq!(ok[0], i32::from(pivot.is_none()), "n={n} pivot={pivot:?}");
            if pivot.is_some() {
                assert!(expected[n * (n / 2)].norm() >= 0.5);
                continue;
            }
            for j in 1..n {
                for i in 0..j {
                    let got = actual[i + j * n];
                    let want = expected[i + j * n];
                    // Independent elimination orders on well-conditioned
                    // planes. Allow a quadratic rounding budget and an
                    // absolute floor for small off-pair minors.
                    let tol = 8. * f64::EPSILON * (n * n) as f64;
                    assert!(
                        (got - want).norm() <= tol * (1. + want.norm()),
                        "n={n} ({i},{j}) {got} vs {want}"
                    );
                }
            }
            if n >= 16 {
                // Both routes are warm. Include launches and one stream
                // wait, excluding compilation, allocation and transfers.
                for paired in [false, true] {
                    let start = Instant::now();
                    for _ in 0..10 {
                        launch(paired)?;
                    }
                    exec.synchronize()?;
                    eprintln!(
                        "GC cofactors n={n} paired={paired} mean={:?}",
                        start.elapsed() / 10
                    );
                }
            }
        }
        Ok(())
    })
    .unwrap();
}
