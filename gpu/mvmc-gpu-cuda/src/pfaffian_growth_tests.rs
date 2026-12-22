//! Full-skew growth in Julia-mVMC#150 and structural zeros in #152.
use super::{cuda_devices, extreme::prepare, rebuild, with_raw_exec, CudaEngine, TestScalar};
use crate::interval::INTERVAL_KERNELS;
use mvmc_gpu::testkit::{
    check_rank_two_growth, rank_two_growth, rank_two_growth_with_x, small_nonzero_inverse,
};
use num_complex::Complex64;
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

const H: f64 = 2. / f64::MIN_POSITIVE; // 2^1023
pub(super) type Case<T> = (Vec<T>, T, Vec<T>);

pub(super) fn direct_case<T: TestScalar>(n: usize, phased: bool, exponent: i32) -> Case<T> {
    let scale = 2_f64.powi(exponent);
    let x = f64::from_bits(scale.to_bits() - 16);
    rank_two_growth_with_x(n, true, 1.5 * scale, phased, x)
}

fn direct_cases<T: TestScalar>(n: usize, phased: bool) -> Vec<Case<T>> {
    // Julia-mVMC#152. Row 1 forces B05 = B50 = 0, even far from
    // overflow. The panel also loses this zero at x=2 and h=3H/4.
    let mut cases = vec![rank_two_growth(n, true, 0.75 * H, phased)];
    for e in [1, 64, 512, 1022] {
        cases.push(direct_case(n, phased, e));
    }
    // A second nonzero, A15=2^-512, makes |B04|=2^-515. The cofactor
    // bound must reject treating this row as a singleton.
    cases.push(small_nonzero_inverse(n, phased));
    cases
}

pub(super) fn check_pf<T: TestScalar>(actual: T, expected: T) {
    // Products of three non-unit pivots, allowing for complex arithmetic.
    assert!((actual - expected).modulus() <= 16. * f64::EPSILON * expected.modulus());
}

fn check_batch<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    kernel: &str,
    view: fn(&[f64]) -> &[T],
) {
    let mut good = direct_cases::<T>(n, false);
    if T::COMPLEX {
        good.extend(direct_cases(n, true));
    }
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
    // direct_cases covers the 16-ULP case at 3H/4.
    for (h, offsets) in [
        (0.75 * H, &[1, 2][..]),
        (H, &[1, 2, 16]),
        (1.5 * H, &[1, 2, 16]),
    ] {
        for ulps in offsets {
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
#[ignore = "requires CUDA to inspect signed zeros from the paired panel"]
fn rank_two_growth_keeps_mirrored_panel_zero_signs() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let n = 64;
    for (kernel, lanes) in [("pfinv_f64", 1), ("pfinv_c64", 2)] {
        let mut input = vec![0.; n * n * lanes];
        for i in (0..n).step_by(2) {
            input[lanes * (i + (i + 1) * n)] = 1.;
            input[lanes * (i + 1 + i * n)] = -1.;
        }
        let (inverse, _, status) = rebuild(&mut engine, kernel, &input, n, lanes);
        assert_eq!(status, [0]);
        // The panel publishes a single triangle and negates its mirror.
        // The off-block pair is exactly zero even before the correction.
        for lane in 0..lanes {
            let a = inverse[lanes * 2 + lane];
            let b = inverse[lanes * 2 * n + lane];
            assert!(a == 0. && b == 0.);
            assert_ne!(a.is_sign_negative(), b.is_sign_negative(), "{kernel}");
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

fn check_resident<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    cases: &[Case<T>],
    check_paired: bool,
) {
    let planes = cases
        .iter()
        .flat_map(|(a, _, _)| a.iter().copied())
        .collect::<Vec<_>>();
    let mut weights = vec![T::zero(); cases.len()];
    weights[0] = T::one();
    let resident = prepare(engine, 1, n, &planes, &weights);
    with_raw_exec(engine, "pfaffian.rebuild.growth", |exec| {
        let module = crate::load_module(exec, INTERVAL_KERNELS)?;
        let s = &resident.sampler;
        // SAFETY: one walker, one rebuild flag.
        unsafe { exec.upload(exec.ptr(&s.rebuild)?, &[1i32])? };
        let before = raw_exec_counters();
        resident.enqueue_rebuild(exec, &module)?;
        assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
        let mut error = [0i32];
        let mut status = vec![-1i32; cases.len()];
        let mut valid = vec![0i32; cases.len()];
        let mut inv = vec![T::zero(); planes.len()];
        let mut pf = vec![T::zero(); cases.len()];
        let mut fallback = [-1i32];
        // SAFETY: status, masks, inverses and Pfaffians have the prepared extents.
        unsafe {
            exec.download(&mut error, exec.ptr(&resident.error)?)?;
            exec.download(&mut status, exec.ptr(&s.pfinv_st)?)?;
            exec.download(&mut valid, exec.ptr(&resident.valid)?)?;
            exec.download(&mut inv, exec.ptr(&s.inv)?)?;
            exec.download(&mut pf, exec.ptr(&s.pf)?)?;
            if check_paired {
                exec.download(&mut fallback, exec.ptr(&resident.fallback)?)?;
            }
        }
        assert_eq!(error, [0]);
        assert_eq!(status, vec![0; cases.len()]);
        assert_eq!(valid, vec![1; cases.len()]);
        if check_paired {
            assert_eq!(fallback, [0], "n={n}: paired result must be used directly");
        }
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

fn check_growth<T: TestScalar>(engine: &mut CudaEngine, n: usize) {
    let cases = [
        rank_two_growth::<T>(n, false, 1.5 * H, false),
        rank_two_growth(n, true, 1.5 * H, true),
        rank_two_growth(n, true, 1., false),
    ];
    check_resident(engine, n, &cases, false);
}

#[test]
#[ignore = "requires CUDA including the resident real paired fallback"]
fn resident_rank_two_growth_preserves_sampler_sign_without_transfers() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [10, 64, 128, 130] {
        check_growth::<f64>(&mut engine, n);
        check_growth::<Complex64>(&mut engine, n);
    }
}

#[test]
#[ignore = "requires CUDA including the direct resident paired factorization"]
fn resident_rank_two_growth_corrects_only_structural_zeros_without_retry() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [6, 64, 128, 130] {
        let mut real = direct_cases::<f64>(n, false);
        // The Julia paired order exposes the residue after exchanging
        // slots 2 and 5. The permutation flips Pf and permutes both axes
        // of the inverse. Include this case without a failed sibling.
        let (mut a, pf, mut inv) = direct_case::<f64>(n, false, 64);
        for plane in [&mut a, &mut inv] {
            for i in 0..n {
                plane.swap(2 + n * i, 5 + n * i);
            }
            for i in 0..n {
                plane.swap(i + 2 * n, i + 5 * n);
            }
        }
        real.push((a, -pf, inv));
        check_resident(&mut engine, n, &real, n >= 128);
        check_resident(&mut engine, n, &direct_cases::<Complex64>(n, true), false);
    }
}
