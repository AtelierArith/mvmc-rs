//! Full-skew growth in Julia-mVMC#150, including the n=10 C reproducer.
use super::{cuda_devices, extreme::prepare, rebuild, with_raw_exec, CudaEngine, TestScalar};
use crate::interval::INTERVAL_KERNELS;
use mvmc_gpu::testkit::{check_rank_two_growth, rank_two_growth, rank_two_growth_with_x};
use num_complex::Complex64;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

const H: f64 = 2. / f64::MIN_POSITIVE; // 2^1023

fn check_pf<T: TestScalar>(actual: T, expected: T) {
    // Products of three non-unit pivots, allowing for complex arithmetic.
    assert!((actual - expected).modulus() <= 16. * f64::EPSILON * expected.modulus());
}

fn check_batch<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    kernel: &str,
    view: fn(&[f64]) -> &[T],
) {
    let mut good = Vec::new();
    for connected in [false, true] {
        for h in [1., H, 1.5 * H] {
            good.push(rank_two_growth::<T>(n, connected, h, false));
            if T::COMPLEX {
                good.push(rank_two_growth(n, connected, h, true));
            }
        }
    }
    // At the upper limit, rounding at the exact zeros B24 and B05 can
    // lose a subnormal or produce a huge residual after multiplication.
    let limit = H / 2.;
    // h=3H/4 already gives a finite factorization, yet B05 may retain
    // roundoff of order epsilon before a product of order 2^1022.
    for h in [0.75 * H, H, 1.5 * H] {
        for ulps in [1, 2, 16] {
            let x = f64::from_bits(limit.to_bits() - ulps);
            good.push(rank_two_growth_with_x(n, true, h, true, x));
            if T::COMPLEX {
                good.push(rank_two_growth_with_x(n, true, h, false, x));
            }
        }
    }
    let mut input = Vec::new();
    for (a, _, _) in &good {
        input.extend_from_slice(a);
    }
    // Clearing the final pair gives an immediate zero column. Clearing
    // A01 instead leaves an empty row behind nonfinite factor growth.
    // Neither input should be retried or lose the original diagnostic.
    let (mut empty, _, _) = rank_two_growth::<T>(n, true, 1.5 * H, false);
    for j in 0..n {
        empty[j + (n - 1) * n] = T::zero();
        empty[n - 1 + j * n] = T::zero();
    }
    input.extend(empty);
    // Empty row, inverse cofactor 3h/2 out of range, Pf=2^1024,
    // nonfinite input, lossy input shift, lossy inverse restoration.
    // A15=3*tiny gives |B04|=3*tiny/8. In the scaled inverse this rounds
    // to one subnormal unit, which would disappear on restoration.
    let tiny = f64::from_bits(1);
    let lossy = if T::COMPLEX {
        T::from_pair(0., 5. * tiny)
    } else {
        T::from_pair(5. * tiny, 0.)
    };
    for (i, j, value) in [
        (0, 1, T::zero()),
        (0, 1, T::one()),
        (0, 1, T::from_pair(H / 2., 0.)),
        (0, 3, T::from_pair(f64::NAN, 0.)),
        (0, 3, T::from_pair(f64::INFINITY, 0.)),
        (0, 3, lossy),
        (1, 5, T::from_pair(3. * tiny, 0.)),
    ] {
        let (mut a, _, _) = rank_two_growth::<T>(n, true, 1.5 * H, false);
        a[i + j * n] = value;
        a[j + i * n] = -value;
        input.extend(a);
    }
    // At h=H the computed factor product can round down into range.
    // The forced product 4*|A01| proves overflow at the limit only.
    for h in [H, 1.5 * H] {
        input.extend(rank_two_growth_with_x::<T>(n, true, h, true, limit).0);
    }
    // Rows 1 and 3 both need column 0, so this input is singular.
    let (mut duplicate, _, _) = rank_two_growth::<T>(n, true, 1.5 * H, false);
    duplicate[2 + 3 * n] = T::zero();
    duplicate[3 + 2 * n] = T::zero();
    duplicate[3 * n] = T::one();
    duplicate[3] = -T::one();
    input.extend(duplicate);
    if kernel.starts_with("pfinv_reference") {
        // Only the upper triangle belongs to the LTL input contract.
        for a in input.chunks_exact_mut(n * n) {
            for j in 0..n {
                a[j + j * n..(j + 1) * n].fill(T::from_pair(f64::NAN, f64::NAN));
            }
        }
    }
    let (inv, pf, st) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, T::lanes());
    let (inverse, pf) = (view(&inv), view(&pf));
    for (q, (a, expected_pf, expected_inv)) in good.iter().enumerate() {
        assert_eq!(st[q], 0, "{kernel} n={n} q={q}");
        check_pf(pf[q], *expected_pf);
        check_rank_two_growth(n, a, &inverse[q * n * n..(q + 1) * n * n], expected_inv);
    }
    let q = good.len();
    assert_eq!(st[q], n as i32 - 1, "{kernel} n={n}");
    let last = st.len() - 1;
    assert!(
        st[q + 1..last].iter().all(|&s| s == -1),
        "{kernel} n={n}: {st:?}"
    );
    assert_ne!(st[last], 0, "{kernel} n={n} duplicate partner");
    assert_eq!(pf[q], T::zero());
    assert!(!pf[q + 1].modulus().is_finite());
    check_pf(pf[q + 2], T::from_pair(4., 0.));
    assert!(pf[q + 3..last].iter().all(|x| !x.modulus().is_finite()));
    for (q, plane) in inverse.chunks_exact(n * n).enumerate() {
        if st[q] != 0 {
            assert!(plane.iter().all(|&x| x == T::zero()));
        }
    }
}

#[test]
#[ignore = "requires CUDA for generic, panel and wide blocks"]
fn rank_two_growth_preserves_cofactors_and_plane_status() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 10, 62, 64, 66, 126, 128, 130, 256, 258] {
        let complex: fn(&[f64]) -> &[Complex64] = |x| crate::complex_pairs(x).unwrap();
        check_batch::<f64>(&mut engine, n, "pfinv_f64", |x| x);
        check_batch::<Complex64>(&mut engine, n, "pfinv_c64", complex);
        if n == 10 || n == 64 || n == 130 {
            check_batch::<f64>(&mut engine, n, "pfinv_reference_f64", |x| x);
            check_batch::<Complex64>(&mut engine, n, "pfinv_reference_c64", complex);
        }
        if n >= 128 {
            check_batch::<f64>(&mut engine, n, "pfinv_f64_wide", |x| x);
        }
    }
}

fn check_resident<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    let cases = [
        rank_two_growth::<T>(n, false, 1.5 * H, false),
        rank_two_growth(n, true, 1.5 * H, true),
        rank_two_growth(n, true, 1., false),
    ];
    let planes = cases
        .iter()
        .flat_map(|(a, _, _)| a.iter().copied())
        .collect::<Vec<_>>();
    let resident = prepare(engine, 1, n, &planes, &[T::one(), T::zero(), T::zero()]);
    with_raw_exec(engine, "pfaffian.rebuild.growth", |exec| {
        let module = crate::load_module(exec, INTERVAL_KERNELS)?;
        let s = &resident.sampler;
        // SAFETY: one walker, three planes in the sampler's scalar format.
        unsafe { exec.upload(exec.ptr(&s.rebuild)?, &[1i32])? };
        let before = raw_exec_counters();
        resident.enqueue_rebuild(exec, &module)?;
        assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
        let mut error = [0i32];
        let mut status = [-1i32; 3];
        let mut valid = [0i32; 3];
        let mut inv = vec![T::zero(); planes.len()];
        let mut pf = [T::zero(); 3];
        // SAFETY: status, masks, inverses and Pfaffians have the prepared extents.
        unsafe {
            exec.download(&mut error, exec.ptr(&resident.error)?)?;
            exec.download(&mut status, exec.ptr(&s.pfinv_st)?)?;
            exec.download(&mut valid, exec.ptr(&resident.valid)?)?;
            exec.download(&mut inv, exec.ptr(&s.inv)?)?;
            exec.download(&mut pf, exec.ptr(&s.pf)?)?;
        }
        assert_eq!(error, [0]);
        assert_eq!(status, [0; 3]);
        assert_eq!(valid, [1; 3]);
        for x in &mut inv {
            *x = -*x; // The sampler publishes -A^-1.
        }
        for (q, (a, expected_pf, expected_inv)) in cases.iter().enumerate() {
            check_pf(pf[q], *expected_pf);
            check_rank_two_growth(n, a, &inv[q * n * n..(q + 1) * n * n], expected_inv);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA including the resident real paired fallback"]
fn resident_rank_two_growth_preserves_sampler_sign_without_transfers() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [10, 64, 128, 130] {
        check_resident::<f64>(&mut engine, n);
        check_resident::<Complex64>(&mut engine, n);
    }
}
