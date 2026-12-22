//! CPU backends: the pfapack loop must be bit-identical to calling pfapack per plane; the
//! invariants hold for it and for the tenferro tensor-native formulation; statuses are correct.

use mvmc_gpu::testkit::*;
use mvmc_gpu::{pfaffian_inverse_batched, Backend, BatchedPfaffian, Error, PfScalar, PlaneStatus};
use num_complex::Complex64;
use pfapack::{PivotIndex1Based, SqMat};

/// Direct pfapack call for one plane, independent of the crate's own wrapper.
trait Direct: TestScalar {
    fn direct(a: &mut [Self], n: usize) -> (Self, PlaneStatus);
}

impl Direct for f64 {
    fn direct(a: &mut [f64], n: usize) -> (f64, PlaneStatus) {
        let mut piv = vec![PivotIndex1Based(0); n];
        let mut sm = SqMat::new(&mut *a, n);
        if let Err(row) = pfapack::dsktf2(&mut sm, &mut piv) {
            return (0.0, PlaneStatus::ZeroPivot { row });
        }
        let pf = pfapack::utu2pfa_real(&sm, &piv);
        let mut vt = vec![0.0; n - 1];
        let mut m = vec![0.0; n * n];
        let mut mm = SqMat::new(&mut m, n);
        pfapack::utu2inv_real(&mut sm, &piv, &mut vt, &mut mm);
        (pf, PlaneStatus::Ok)
    }
}

impl Direct for Complex64 {
    fn direct(a: &mut [Complex64], n: usize) -> (Complex64, PlaneStatus) {
        let mut piv = vec![PivotIndex1Based(0); n];
        let mut sm = SqMat::new(&mut *a, n);
        if let Err(row) = pfapack::zsktf2(&mut sm, &mut piv) {
            return (Complex64::new(0.0, 0.0), PlaneStatus::ZeroPivot { row });
        }
        let pf = pfapack::utu2pfa_complex(&sm, &piv);
        let mut vt = vec![Complex64::new(0.0, 0.0); n - 1];
        let mut m = vec![Complex64::new(0.0, 0.0); n * n];
        let mut mm = SqMat::new(&mut m, n);
        pfapack::utu2inv_complex(&mut sm, &piv, &mut vt, &mut mm);
        (pf, PlaneStatus::Ok)
    }
}

fn bits<T: PfScalar>(v: &[T]) -> Vec<u64> {
    T::as_f64_lanes(v).iter().map(|x| x.to_bits()).collect()
}

fn assert_bit_identical<T: Direct>(backend: Backend, n: usize, nqp: usize, batch: usize) {
    let planes = random_planes::<T>(n, nqp * batch, 17 + n as u64);
    let out = pfaffian_inverse_batched(&backend, &planes, n, nqp, batch).unwrap();
    let nn = n * n;
    let mut want_pf = Vec::new();
    let mut want_inv = Vec::new();
    for p in 0..nqp * batch {
        let mut a = planes[p * nn..(p + 1) * nn].to_vec();
        let (pf, st) = T::direct(&mut a, n);
        assert_eq!(st, PlaneStatus::Ok);
        assert_eq!(out.status[p], PlaneStatus::Ok);
        want_pf.push(pf);
        want_inv.extend(a);
    }
    assert_eq!(
        bits(&out.pf),
        bits(&want_pf),
        "pf must be bit-identical ({backend:?}, n={n})"
    );
    assert_eq!(
        bits(&out.inv),
        bits(&want_inv),
        "inv must be bit-identical ({backend:?}, n={n})"
    );
}

#[test]
fn cpu_batched_matches_pfapack_bitwise_real() {
    for n in [2usize, 4, 16, 32] {
        assert_bit_identical::<f64>(Backend::CpuPfapack, n, 3, 2);
    }
}

#[test]
fn cpu_batched_matches_pfapack_bitwise_complex() {
    for n in [2usize, 4, 16, 32] {
        assert_bit_identical::<Complex64>(Backend::CpuPfapack, n, 3, 2);
    }
}

fn check_invariants<T: TestScalar>(backend: Backend, n: usize) {
    let planes = random_planes::<T>(n, 6, 5 + n as u64);
    let out = pfaffian_inverse_batched(&backend, &planes, n, 3, 2).unwrap();
    let inv = invariants(&planes, &out);
    // Gaussian-like skew matrices of side <= 32 have cond ~ 1e1..1e3; n * eps * cond << 1e-9.
    assert!(
        inv.max_identity_residual < 1e-9,
        "{backend:?} n={n}: {}",
        inv.max_identity_residual
    );
    assert!(
        inv.max_skew_defect < 1e-11,
        "{backend:?} n={n}: {}",
        inv.max_skew_defect
    );
    assert!(
        inv.max_pf2_det_rel < 1e-9,
        "{backend:?} n={n}: {}",
        inv.max_pf2_det_rel
    );
}

#[test]
fn cpu_backends_satisfy_pf_squared_det_and_identity_residual() {
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        for n in [2usize, 8, 32] {
            check_invariants::<f64>(backend, n);
            check_invariants::<Complex64>(backend, n);
        }
    }
}

#[test]
fn pfaffian_of_2x2_has_the_sign_of_the_upper_entry() {
    let planes = vec![0.0, -3.0, 3.0, 0.0]; // A[0,1] = 3 (column-major: A[0,1] = data[0 + 1*2])
    let planes = {
        let mut p = planes;
        p[2] = 3.0;
        p[1] = -3.0;
        p
    };
    // pfapack computes pf = A[0,1] with no arithmetic, so it is exact. The tensor-native path
    // computes the same value through tenferro ops; allow a few ulps of |pf| = 3.
    for (backend, tol) in [
        (Backend::CpuPfapack, 0.0),
        (Backend::TenferroNative, 4.0 * f64::EPSILON * 3.0),
    ] {
        let out = pfaffian_inverse_batched(&backend, &planes, 2, 1, 1).unwrap();
        assert_eq!(out.pf.len(), 1);
        assert!(
            (out.pf[0] - 3.0).abs() <= tol,
            "{backend:?}: pf = {}",
            out.pf[0]
        );
        assert_eq!(out.status, vec![PlaneStatus::Ok]);
    }
}

fn statuses<T: TestScalar>(backend: Backend) -> BatchedPfaffian<T> {
    let n = 6;
    let mut planes = random_planes::<T>(n, 4, 99);
    // plane 1: all zero -> zero pivot at the first scanned column.
    planes[n * n..2 * n * n].fill(T::zero());
    // plane 2: NaN entry.
    planes[2 * n * n + 3 * n + 1] = T::from_pair(f64::NAN, f64::NAN);
    pfaffian_inverse_batched(&backend, &planes, n, 2, 2).unwrap()
}

#[test]
fn zero_and_nan_planes_report_status_and_isolate_failures() {
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = statuses::<f64>(backend);
        assert_eq!(out.status[0], PlaneStatus::Ok);
        assert_eq!(
            out.status[1],
            PlaneStatus::ZeroPivot { row: 5 },
            "{backend:?}"
        );
        assert!(matches!(
            out.status[2],
            PlaneStatus::NonFinite | PlaneStatus::ZeroPivot { .. }
        ));
        assert_eq!(out.status[3], PlaneStatus::Ok);
        assert_eq!(out.pf[1], 0.0);
        assert!(out.inv[36..72].iter().all(|&x| x == 0.0));
        assert!(out.pf[0].is_finite() && out.pf[3].is_finite());
        let c = statuses::<Complex64>(backend);
        assert_eq!(c.status[1], PlaneStatus::ZeroPivot { row: 5 });
        assert_eq!(c.status[0], PlaneStatus::Ok);
    }
}

fn check_tridiagonal_overflow(backend: Backend) {
    fn check<T: TestScalar>(backend: Backend, n: usize) {
        let input = tridiagonal_planes::<T>(n);
        let out = pfaffian_inverse_batched(&backend, &input, n, input.len() / (n * n), 1).unwrap();
        check_tridiagonal_inverses(n, &input, &out.inv, &out.pf, &out.status);
    }
    for n in [4, 8, 64, 128, 130] {
        check::<f64>(backend, n);
        check::<Complex64>(backend, n);
    }
}

#[test]
fn tridiagonal_overflow_tensor_distinguishes_intermediates_from_the_inverse() {
    check_tridiagonal_overflow(Backend::TenferroNative);
}

#[test]
fn tridiagonal_overflow_pfapack_distinguishes_intermediates_from_the_inverse() {
    check_tridiagonal_overflow(Backend::CpuPfapack);
}

#[test]
fn an_overflowing_rank_two_coefficient_preserves_other_columns() {
    fn check<T: TestScalar>(backend: Backend, n: usize) {
        let input = rank_two_overflow_planes::<T>(n);
        let out = pfaffian_inverse_batched(&backend, &input, n, 2, 1).unwrap();
        check_rank_two_overflow(n, &out.inv, &out.pf, &out.status);
    }
    for n in [4, 6] {
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            check::<f64>(backend, n);
            check::<Complex64>(backend, n);
        }
    }
}

#[test]
fn mixed_batch_preserves_bounded_pivot_ratios() {
    fn check<T: TestScalar>(backend: Backend, n: usize) {
        let input = bounded_pivot_planes::<T>(n);
        let out = pfaffian_inverse_batched(&backend, &input, n, input.len() / (n * n), 1).unwrap();
        check_bounded_pivots(n, &input, &out.inv, &out.pf, &out.status);
    }
    for n in [4, 8, 64] {
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            check::<f64>(backend, n);
            check::<Complex64>(backend, n);
        }
    }
}

#[test]
fn subnormal_reciprocal_distinguishes_finite_neighbors_in_mixed_batches() {
    use Complex64 as Z;
    // Every other pivot is one. The first and last pairs exercise
    // opposite directions of the skew-tridiagonal recurrence.
    let x = f64::MIN_POSITIVE / 4.;
    let edge = x * 2_f64.powi(-27);
    let pivots = [
        Z::new(x, edge.next_up()),
        Z::new(-edge, x),
        Z::new(edge.next_up(), -x),
        Z::new(-x, edge),
        Z::new(x, 2. * edge),
        Z::ONE,
    ];
    for (n, k) in [(2, 0), (6, 0), (6, 2), (64, 62)] {
        let mut a = vec![Z::ZERO; n * n * pivots.len()];
        for (plane, z) in a.chunks_exact_mut(n * n).zip(pivots) {
            for i in 0..n - 1 {
                let value = if i == k {
                    z
                } else if i % 2 == 0 {
                    Z::ONE
                } else {
                    Z::from(0.5)
                };
                plane[i + (i + 1) * n] = value;
                plane[i + 1 + i * n] = -value;
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &a, n, 3, 2).unwrap();
            for (q, (&z, inv)) in pivots.iter().zip(out.inv.chunks_exact(n * n)).enumerate() {
                let tag = (backend, n, k, q);
                let bound = 4. * f64::EPSILON * z.norm().max(f64::MIN_POSITIVE);
                assert!((out.pf[q] - z).norm() <= bound, "{tag:?}");
                if q == 1 || q == 3 {
                    assert_eq!(out.status[q], PlaneStatus::NonFinite, "{tag:?}");
                    assert!(inv.iter().all(|&v| v == Z::ZERO));
                } else {
                    assert_eq!(out.status[q], PlaneStatus::Ok, "{tag:?}");
                    assert!(inv.iter().all(|v| v.is_finite()));
                    for r in [inv[k + 1 + n * k], -inv[k + n * (k + 1)]] {
                        // The two signed diagonal products of A A^-1.
                        assert!((z * r - Z::ONE).norm() <= 8. * f64::EPSILON, "{tag:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn subnormal_pivot_distinguishes_mixed_quotient_overflow_in_both_backends() {
    use Complex64 as Z;
    // For upper tridiagonal entries z,p,1 the inverse has B10=1/z,
    // B30=p/z. With r=Im(z)/Re(z), the dominant component for p=1±id
    // is 2^1024 (1±dr)/(1+r²). Only the plus sign rounds to infinity.
    let x = f64::MIN_POSITIVE / 4.;
    let z = Z::new(x, (x * 2_f64.powi(-27)).next_up());
    let d = 2_f64.powi(-29);
    let edge = f64::from_bits(0x3cdf_ffff_dfe0_0040);
    let cases = [
        (Z::I, true),
        (Z::new(1., d), false),
        (Z::new(d, 1.), true),
        (-Z::I, true),
        (Z::new(-d, 1.), false),
        (Z::new(1., -d), true),
        (Z::new(1., edge.next_down()), true),
        (Z::new(1., edge), false),
    ];
    let mut input = vec![Z::ZERO; 16 * cases.len()];
    for (plane, (p, _)) in input.as_chunks_mut::<16>().0.iter_mut().zip(cases) {
        for (i, v) in [z, p, Z::ONE].into_iter().enumerate() {
            plane[i + (i + 1) * 4] = v;
            plane[i + 1 + i * 4] = -v;
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &input, 4, 4, 2).unwrap();
        for (q, (p, ok)) in cases.into_iter().enumerate() {
            let b = &out.inv[q * 16..(q + 1) * 16];
            assert!((out.pf[q] - z).norm() <= f64::from_bits(1));
            if ok {
                assert_eq!(out.status[q], PlaneStatus::Ok, "{backend:?} p={p:?}");
                // Multiply back at unit scale to test both signs of each quotient.
                for (r, want) in [(b[1], Z::ONE), (-b[4], Z::ONE), (b[3], p), (-b[12], p)] {
                    assert!(
                        (z * r - want).norm() <= 8. * f64::EPSILON,
                        "{backend:?} p={p:?}"
                    );
                }
            } else {
                assert_eq!(out.status[q], PlaneStatus::NonFinite, "{backend:?} p={p:?}");
                assert!(b.iter().all(|&v| v == Z::ZERO));
            }
        }
    }
}

#[test]
fn subnormal_pivot_keeps_the_reciprocal_product_in_both_triangles() {
    use Complex64 as Z;
    // The integer comparison in NUMERICAL_COMPARISONS gives consecutive
    // finite and overflowing quotients. Rounding 1/z first makes (1/z)*p
    // overflow for both. Reverse the three entries to exercise both sweeps.
    let z = Z::new(
        f64::from_bits(0x000d_1425_b80e_b980),
        f64::from_bits(0x0000_0f9b_ef77_2450),
    );
    let a = f64::from_bits(0x400a_284b_701d_7300);
    let b = f64::from_bits(0x3f8f_37de_ee48_4854);
    let p = Z::new(a, b);
    let overflow = Z::new(a, b.next_up());
    let cases = [
        [z, p, Z::ONE],
        [z, overflow, Z::ONE],
        [Z::ONE, p, z],
        [Z::ONE, overflow, z],
    ];
    let mut input = [Z::ZERO; 64];
    for (plane, entries) in input.as_chunks_mut::<16>().0.iter_mut().zip(cases) {
        for (i, v) in entries.into_iter().enumerate() {
            plane[i + (i + 1) * 4] = v;
            plane[i + 1 + i * 4] = -v;
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &input, 4, 2, 2).unwrap();
        for (q, inv) in out.inv.as_chunks::<16>().0.iter().enumerate() {
            assert!((out.pf[q] - z).norm() <= f64::from_bits(1));
            if q % 2 == 0 {
                assert_eq!(out.status[q], PlaneStatus::Ok, "{backend:?} q={q}");
                // The small component is a cancellation. Test it independently
                // against (Im(p)*X - Re(p)*Y) * 2^1074 / (X² + Y²).
                let expected = -2.1405828022694762e294;
                for r in [inv[3], -inv[12]] {
                    assert!((z * r - p).norm() <= 8. * f64::EPSILON * p.norm());
                    assert!((r.im - expected).abs() <= 8. * f64::EPSILON * expected.abs());
                }
            } else {
                assert_eq!(out.status[q], PlaneStatus::NonFinite, "{backend:?} q={q}");
            }
        }
    }
}

#[test]
fn cpu_pfapack_rejects_overflowing_inverse_with_finite_pfaffian() {
    // Pf = 2^-31, but the reciprocal scale of the paired pivot
    // makes |inv[2,3]| = 2^1031. Preserve Pf and clear the bad plane.
    let p = f64::MIN_POSITIVE / 256.;
    let large = 2_f64.powi(1000);
    let mut a = [0.; 16];
    for (i, j, value) in [(0, 1, large), (0, 2, large), (1, 3, p / 2.), (2, 3, p)] {
        a[i + j * 4] = value;
        a[j + i * 4] = -value;
    }
    let real = pfaffian_inverse_batched(&Backend::CpuPfapack, &a, 4, 1, 1).unwrap();
    let z = a.map(Complex64::from);
    let complex = pfaffian_inverse_batched(&Backend::CpuPfapack, &z, 4, 1, 1).unwrap();
    assert_eq!(real.status, [PlaneStatus::NonFinite]);
    assert_eq!(complex.status, [PlaneStatus::NonFinite]);
    let expected = 2_f64.powi(-31);
    assert!((real.pf[0] - expected).abs() <= 4. * f64::EPSILON * expected);
    assert!((complex.pf[0] - expected).norm() <= 4. * f64::EPSILON * expected);
    assert!(real.inv.iter().all(|&x| x == 0.));
    assert!(complex.inv.iter().all(|&z| z == Complex64::ZERO));
}

#[test]
fn invalid_shapes_are_typed_errors() {
    let data = vec![0.0f64; 16];
    assert!(matches!(
        pfaffian_inverse_batched(&Backend::CpuPfapack, &data, 3, 1, 1),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        pfaffian_inverse_batched(&Backend::CpuPfapack, &data, 4, 2, 1),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        pfaffian_inverse_batched(&Backend::CpuPfapack, &data[..0], 0, 1, 1),
        Err(Error::InvalidShape(_))
    ));
}
