use mvmc_gpu::{
    pfaffian_inverse_batched,
    testkit::{random_planes, TestScalar},
    Backend, PfScalar, PlaneStatus,
};
use num_complex::Complex64;
use tenferro_ext::raw_exec::{with_raw_exec, Arg};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

#[path = "pfaffian_extreme_tests.rs"]
mod extreme;

const SOURCE: &str = concat!(
    include_str!("pfaffian_panel.cuh"),
    "\n",
    include_str!("resident_dense.cuh"),
    "\n",
    include_str!("resident_complex.cuh"),
    "\n",
    include_str!("pfaffian_inverse_panel.cuh"),
    "\n",
    include_str!("pfaffian_batched.cu"),
    r#"
extern "C" __global__ void pfinv_reference_f64(double* a,double* w,double* out,double* pf,int* st,int n) {
  PfinvRealPanelOps::reference(a,w,out,pf,st,n);
}
extern "C" __global__ void pfinv_reference_c64(rcx* a,rcx* w,rcx* out,rcx* pf,int* st,int n) {
  PfinvComplexPanelOps::reference(a,w,out,pf,st,n);
}
// Exercise the sampling fallback on one 2x2 or 4x4 plane per walker.
extern "C" __global__ void refactor_small(rcx* a,rcx* w,rcx* out,rcx* pf,int* valid,int n) {
  __shared__ rcx work[16], vec[8];
  const int rs[] = {0, 1, 2, 3};
  const int q = blockIdx.x, base = q*n*n;
  rc_refactor_walker(out+base,pf+q,valid+q,rs,a+base,n,1,n,w+base,work,vec);
}
extern "C" __global__ void pivot_probe(rcx* a,rcx*,rcx*,rcx*,int* st,int n) {
  const int q = blockIdx.x;
  const int pivot = rc_block_argmax(a+q*n*n,0,n);
  if (threadIdx.x == 0) st[q] = pivot;
}
"#
);

#[test]
fn full_rebuild_geometry_keeps_panel_and_reference_within_shared_limit() {
    for n in (2..=super::MAX_N).step_by(2) {
        for lanes in [1, 2] {
            let (nt, shared) = super::launch_geometry(n, 8, lanes);
            assert_eq!(nt % 32, 0);
            assert!(shared <= 48 * 1024, "n={n} lanes={lanes} shared={shared}");
            if n >= 64 {
                assert!(shared as usize >= 20 * n * lanes + 4 * n);
            }
        }
    }
}

fn rebuild(
    engine: &mut CudaEngine,
    kernel: &str,
    input: &[f64],
    n: usize,
    lanes: usize,
) -> (Vec<f64>, Vec<f64>, Vec<i32>) {
    let count = input.len() / (n * n * lanes);
    with_raw_exec(engine, "pfaffian.rebuild.probe", |exec| {
        let module = crate::load_module(exec, SOURCE, &[kernel])?;
        let a = exec.alloc_f64(input.len())?;
        let w = exec.alloc_f64(input.len())?;
        let out = exec.alloc_f64(input.len())?;
        let pf = exec.alloc_f64(count * lanes)?;
        let status = exec.alloc_bytes(count * 4)?;
        let mut host = (
            vec![0.0; input.len()],
            vec![0.0; count * lanes],
            vec![0i32; count],
        );
        let (nt, shared) = super::launch_geometry(n, 8, lanes);
        unsafe {
            exec.upload(exec.ptr(&a)?, input)?;
            exec.launch(
                module.function(kernel)?,
                (count as u32, 1, 1),
                nt,
                shared,
                &[
                    Arg::P(exec.ptr(&a)?),
                    Arg::P(exec.ptr(&w)?),
                    Arg::P(exec.ptr(&out)?),
                    Arg::P(exec.ptr(&pf)?),
                    Arg::P(exec.ptr(&status)?),
                    Arg::I(n as i32),
                ],
            )?;
            exec.download(&mut host.0, exec.ptr(&out)?)?;
            exec.download(&mut host.1, exec.ptr(&pf)?)?;
            exec.download(&mut host.2, exec.ptr(&status)?)?;
        }
        Ok(host)
    })
    .unwrap()
}

fn check<T: PfScalar + TestScalar>(engine: &mut CudaEngine, kernel: &str) {
    for n in [24, 26, 64, 128, 130, 256] {
        let count = 5;
        let mut input = random_planes::<T>(n, count, 731 + n as u64);
        input[4 * n * n..].fill(T::zero_value());
        let expected = pfaffian_inverse_batched(&Backend::CpuPfapack, &input, n, count, 1).unwrap();
        let lanes = T::lanes();
        let (actual, pf, status) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, lanes);
        let to_complex =
            |data: &[f64]| Complex64::new(data[0], if lanes == 2 { data[1] } else { 0.0 });
        let expected_pf = T::as_f64_lanes(&expected.pf);
        let expected_inv = T::as_f64_lanes(&expected.inv);
        let input = T::as_f64_lanes(&input);
        for plane in 0..count {
            let code = match expected.status[plane] {
                PlaneStatus::Ok => 0,
                PlaneStatus::ZeroPivot { row } => row as i32,
                PlaneStatus::NonFinite => -1,
            };
            assert_eq!(status[plane], code, "n={n} lanes={lanes} plane={plane}");
            let p = to_complex(&pf[plane * lanes..]);
            let e = to_complex(&expected_pf[plane * lanes..]);
            assert!(
                (p - e).norm() <= 1e-10 * e.norm().max(1.0),
                "n={n} plane={plane} Pf {p} vs {e}"
            );
            let base = plane * n * n * lanes;
            let entry =
                |data: &[f64], i: usize, j: usize| to_complex(&data[base + (i + j * n) * lanes..]);
            if code != 0 {
                assert!(actual[base..base + n * n * lanes].iter().all(|&x| x == 0.0));
                continue;
            }
            let mut norm_a = 0.0f64;
            let mut norm_inv = 0.0f64;
            let mut residual = 0.0f64;
            let mut difference = 0.0f64;
            for i in 0..n {
                norm_a = norm_a.max((0..n).map(|j| entry(input, i, j).norm()).sum());
                norm_inv = norm_inv.max((0..n).map(|j| entry(expected_inv, i, j).norm()).sum());
                let mut row = 0.0;
                for j in 0..n {
                    let mut r = -Complex64::new(f64::from(i == j), 0.0);
                    for k in 0..n {
                        r += entry(input, i, k) * entry(&actual, k, j);
                    }
                    row += r.norm();
                    difference =
                        difference.max((entry(&actual, i, j) - entry(expected_inv, i, j)).norm());
                }
                residual = residual.max(row);
            }
            // Backward residual and conditioning-scaled forward comparison
            // against independent C-order upper LTL, for n-term dot products.
            let bound = 64.0 * f64::EPSILON * n as f64;
            assert!(
                residual / (norm_a * norm_inv) <= bound,
                "n={n} plane={plane} residual={residual:e}"
            );
            assert!(
                difference <= bound * (norm_a * norm_inv).max(1.0) * norm_inv,
                "n={n} plane={plane} inverse difference={difference:e}"
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA; restore original input after paired inverse overflow"]
fn paired_inverse_overflow_restores_reference_input() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let n = 64;
    // A tridiagonal prefix with a=1e-308, b=2, d=1e308:
    // Pf=a*d ~= 1; inv01=-1/a, inv03=-b/(a*d), inv23=-1/d.
    // Every exact inverse entry is finite, but the lower paired L entry
    // -b/a overflows. The reference also has arithmetic-generated NaNs at
    // this scale; preserve its INFO/Pf and output classification rather than
    // claiming stronger extreme-scale accuracy than the retained contract.
    // Unit connecting edges retain the full C tridiagonal INFO contract;
    // disconnected 2x2 blocks can report zero intermediate pivot columns.
    for lanes in [1, 2] {
        let mut input = vec![0.0f64; n * n * lanes];
        let mut expected = vec![0.0f64; n * n * lanes];
        for i in (0..n).step_by(2) {
            let value = if i == 0 {
                1e-308
            } else if i == 2 {
                1e308
            } else {
                1.0
            };
            input[(i + (i + 1) * n) * lanes] = value;
            input[(i + 1 + i * n) * lanes] = -value;
        }
        for i in (1..n - 1).step_by(2) {
            let edge = if i == 1 { 2.0 } else { 1.0 };
            input[(i + (i + 1) * n) * lanes] = edge;
            input[(i + 1 + i * n) * lanes] = -edge;
        }
        // Closed-form tridiagonal inverse: only even-row/odd-column
        // upper entries are nonzero. Form ratios before products to avoid
        // overflow in the independent expected-value calculation itself.
        for i in (0..n).step_by(2) {
            let mut value = -1.0 / input[(i + (i + 1) * n) * lanes];
            for j in ((i + 1)..n).step_by(2) {
                if j > i + 1 {
                    value *= input[(j - 2 + (j - 1) * n) * lanes] / input[(j - 1 + j * n) * lanes];
                }
                expected[(i + j * n) * lanes] = value;
                expected[(j + i * n) * lanes] = -value;
            }
        }
        let mut reference_output = None;
        for reference in [true, false] {
            let kernel = match (lanes, reference) {
                (1, true) => "pfinv_reference_f64",
                (1, false) => "pfinv_f64",
                (_, true) => "pfinv_reference_c64",
                (_, false) => "pfinv_c64",
            };
            let (actual, pf, status) =
                with_raw_exec(&mut engine, "pfaffian.scaled.probe", |exec| {
                    let module = crate::load_module(
                        exec,
                        SOURCE,
                        &[
                            "pfinv_f64",
                            "pfinv_c64",
                            "pfinv_reference_f64",
                            "pfinv_reference_c64",
                        ],
                    )?;
                    let a = exec.alloc_f64(input.len())?;
                    let w = exec.alloc_f64(input.len())?;
                    let out = exec.alloc_f64(input.len())?;
                    let pf = exec.alloc_f64(lanes)?;
                    let status = exec.alloc_bytes(4)?;
                    let mut host = (vec![0.0f64; input.len()], vec![0.0f64; lanes], vec![0i32]);
                    let (nt, shared) = super::launch_geometry(n, 8, lanes);
                    unsafe {
                        exec.upload(exec.ptr(&a)?, &input)?;
                        exec.launch(
                            module.function(kernel)?,
                            (1, 1, 1),
                            nt,
                            shared,
                            &[
                                Arg::P(exec.ptr(&a)?),
                                Arg::P(exec.ptr(&w)?),
                                Arg::P(exec.ptr(&out)?),
                                Arg::P(exec.ptr(&pf)?),
                                Arg::P(exec.ptr(&status)?),
                                Arg::I(n as i32),
                            ],
                        )?;
                        exec.download(&mut host.0, exec.ptr(&out)?)?;
                        exec.download(&mut host.1, exec.ptr(&pf)?)?;
                        exec.download(&mut host.2, exec.ptr(&status)?)?;
                    }
                    Ok(host)
                })
                .unwrap();
            assert_eq!(
                status,
                [0],
                "lanes={lanes} reference={reference}: preserve C-order INFO"
            );
            assert!((pf[0] - 1.0).abs() <= 1e-13);
            if reference {
                reference_output = Some(actual);
                continue;
            }
            let baseline = reference_output.as_ref().unwrap();
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                if baseline[i].is_nan() {
                    assert!(a.is_nan(), "lanes={lanes} NaN class {i}");
                    continue;
                }
                if baseline[i].is_infinite() {
                    assert_eq!(a, baseline[i], "infinity sign {i}");
                    continue;
                }
                assert!(
                    a.is_finite() && (a - e).abs() <= 1e-13 * e.abs().max(1.0),
                    "lanes={lanes} inverse[{i}] {a} vs {e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA; production real/complex full rebuilds against CPU and inverse identities"]
fn full_panel_rebuilds_match_cpu_and_inverse_residuals() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check::<f64>(&mut engine, "pfinv_f64");
    check::<Complex64>(&mut engine, "pfinv_c64");
}

#[test]
#[ignore = "requires CUDA; full-skew C 1.5 separator recovery"]
fn full_skew_rebuild_checks_every_paired_divisor_after_a_separator() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // The n=6 case comes from C v1.5.0 test/full_skew_recovery_unit.c.
    // Larger sizes exercise the panel and optimized LTL launch paths.
    for n in [6, 64, 128, 130] {
        for (kernel, lanes) in [("pfinv_f64", 1), ("pfinv_c64", 2)] {
            let plane_len = n * n * lanes;
            let mut input = vec![0.0; 5 * plane_len];
            let mut pf_expected = Complex64::new(1.0, 0.0);
            let mut inverse_expected = vec![Complex64::new(0.0, 0.0); n * n];
            for (plane, first) in [1.5, 0.0, 1e-310, f64::NAN, 1e308].into_iter().enumerate() {
                for i in (0..n).step_by(2) {
                    let re = match i {
                        0 => first,
                        2 => 2.5,
                        4 => 3.5,
                        _ => 1.0,
                    };
                    let im = if lanes == 2 && i == 2 { 0.25 } else { 0.0 };
                    let upper = (i + (i + 1) * n) * lanes + plane * plane_len;
                    let lower = (i + 1 + i * n) * lanes + plane * plane_len;
                    input[upper] = re;
                    input[lower] = -re;
                    if lanes == 2 {
                        input[upper + 1] = im;
                        input[lower + 1] = -im;
                    }
                    if plane == 0 {
                        let value = Complex64::new(re, im);
                        pf_expected *= value;
                        inverse_expected[i + (i + 1) * n] = -value.inv();
                        inverse_expected[i + 1 + i * n] = value.inv();
                    }
                }
            }
            let (inv, pf, status) = rebuild(&mut engine, kernel, &input, n, lanes);
            assert_eq!(
                status,
                [0, n as i32 - 2, -1, n as i32 - 2, -1],
                "{kernel} n={n}"
            );
            let scalar =
                |data: &[f64]| Complex64::new(data[0], if lanes == 2 { data[1] } else { 0.0 });
            assert!(
                (scalar(&pf) - pf_expected).norm() <= 1e-13,
                "{kernel} n={n}"
            );
            for (entry, expected) in inv[..plane_len].chunks_exact(lanes).zip(inverse_expected) {
                assert!((scalar(entry) - expected).norm() <= 1e-14, "{kernel} n={n}");
            }
            assert!(pf[lanes..].iter().all(|&value| value == 0.0));
            assert!(inv[plane_len..].iter().all(|&value| value == 0.0));
        }
    }
}
