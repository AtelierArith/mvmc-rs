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
fn normal_pivot_keeps_the_last_finite_quotient_in_both_triangles() {
    use Complex64 as Z;
    // p/x = 2^1024. Re(p/w) = 2^1024/(1+(y/x)^2) rounds to infinity
    // at y/x = 2^-27 and below. One step above, it rounds to MAX.
    // A reversal interchanges direct division and the reciprocal product.
    for exponent in [-1022, -1021, -996, -995, -994, -700, -512, -50, -2, -1] {
        let x = 2_f64.powi(exponent);
        let p = 2_f64.powi(exponent + 1024);
        let edge = x * 2_f64.powi(-27);
        let w = Z::new(x, edge.next_up());
        let mut cases = vec![
            (w, Z::from(p), Z::ONE, true),
            (Z::new(x, edge), Z::from(p), Z::ONE, false),
            (-w, Z::from(p), Z::ONE, true),
            (Z::new(edge.next_down(), -x), Z::new(0., p), Z::ONE, false),
            (Z::new(-w.im, x), Z::new(0., p), Z::ONE, true),
            (w, Z::new(0., -p), Z::ONE, true),
        ];
        // With edges w, p*t, t the Pfaffian is w*t and B30 stays p/w.
        // Include non-unit scales where p*t is representable.
        for k in [-20, -8, -2, -1, 1, 2, 8, 20] {
            if exponent + k >= 0 {
                continue;
            }
            let scale = 2_f64.powi(k);
            for t in [Z::from(scale), Z::new(0., -scale)] {
                for y in [edge.next_down(), edge, edge.next_up()] {
                    cases.push((Z::new(x, y), Z::from(p), t, y > edge));
                }
            }
        }
        let mut input = vec![Z::ZERO; 16 * 2 * cases.len()];
        for (q, plane) in input.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let (z, value, t, _) = cases[q / 2];
            let mut edges = [z, value * t, t];
            if q % 2 == 1 {
                edges.reverse();
            }
            for (i, v) in edges.into_iter().enumerate() {
                plane[i + (i + 1) * 4] = v;
                plane[i + 1 + i * 4] = -v;
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, 4, cases.len(), 2).unwrap();
            for (q, inv) in out.inv.as_chunks::<16>().0.iter().enumerate() {
                let (z, value, t, finite) = cases[q / 2];
                let tag = (backend, exponent, q, t);
                let want = z * t;
                assert!(
                    (out.pf[q] - want).norm()
                        <= (f64::EPSILON * want.norm()).max(f64::from_bits(1)),
                    "{tag:?}"
                );
                if !finite {
                    assert_eq!(out.status[q], PlaneStatus::NonFinite, "{tag:?}");
                    assert!(inv.iter().all(|&v| v == Z::ZERO));
                    continue;
                }
                assert_eq!(out.status[q], PlaneStatus::Ok, "{tag:?}");
                for b in [inv[3], -inv[12]] {
                    let peak = b.re.abs().max(b.im.abs());
                    let minor = b.re.abs().min(b.im.abs());
                    let want = f64::MAX * (w.im / x);
                    assert!(
                        (peak - f64::MAX).abs() <= f64::EPSILON * f64::MAX,
                        "{tag:?}"
                    );
                    assert!((minor - want).abs() <= 8. * f64::EPSILON * want, "{tag:?}");
                    assert!((z * b - value).norm() <= 8. * f64::EPSILON * p, "{tag:?}");
                }
            }
        }
    }
}

#[test]
fn normal_pivot_rejects_true_overflow_before_panel_skew_restoration() {
    use Complex64 as Z;
    // Re(p/(w*t)) = (17/4)/(17/16) * 2^1022 = 2^1024 exactly.
    // Rounding 1/w first gives MAX and hides the overflow at n>64,
    // where the upper triangle replaces the lower one. Redistribute
    // the same ratio across three ordinary exponents as well.
    for (n, e, k) in [
        (4, -1022, 0),
        (66, -1022, 0),
        (4, -340, -384),
        (66, -340, -384),
    ] {
        let x = 2_f64.powi(e);
        let w = Z::new(x, x / 4.);
        let t = 2_f64.powi(k);
        let p = Z::new(4.25 - 2_f64.powi(-28), 2_f64.powi(-26)) * 2_f64.powi(1022 + e + k);
        let mut input = vec![Z::ZERO; 2 * n * n];
        for (q, plane) in input.chunks_exact_mut(n * n).enumerate() {
            let edge = if q == 0 {
                p
            } else {
                Z::new(p.re.next_down(), p.im)
            };
            for i in 0..n - 1 {
                let z = match i {
                    0 => Z::from(t),
                    1 => edge,
                    2 => w,
                    _ if i % 2 == 0 => Z::ONE,
                    _ => Z::from(0.5),
                };
                plane[i + (i + 1) * n] = z;
                plane[i + 1 + i * n] = -z;
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, 2, 1).unwrap();
            assert_eq!(
                out.status,
                [PlaneStatus::NonFinite, PlaneStatus::Ok],
                "{backend:?} n={n} e={e} k={k}"
            );
            assert!(out.inv[..n * n].iter().all(|&v| v == Z::ZERO));
            let b = &out.inv[n * n..];
            for v in [b[3], -b[3 * n]] {
                let a = Z::new(p.re.next_down(), p.im);
                assert!((v * w * t - a).norm() <= 8. * f64::EPSILON * a.norm());
            }
        }
    }
}

#[test]
fn complex_product_overflow_in_the_tridiagonal_solve_preserves_finite_sums() {
    use Complex64 as Z;
    // With edges 1, z, 1, r*z*t, t we have Pf=t and B50=r*z².
    // For z=h(1+i·2^-d), h² overflows before subtracting the other
    // real term. The imaginary part really overflows at d=1 and the
    // real part is the exact overflow midpoint at d=27.
    let h = 2_f64.powi(512);
    let cases = [
        (2, Z::ONE, Z::ONE),
        (1, Z::ONE, Z::ONE),
        (2, Z::I, Z::ONE),
        (26, -Z::I, -Z::I),
        (27, Z::ONE, Z::ONE),
        (2, -Z::ONE, Z::from(2.)),
        (2, Z::ONE, Z::from(0.5)),
        (1, Z::ONE, Z::from(2.)),
    ];
    for n in [6, 64, 128] {
        let mut input = vec![Z::ZERO; cases.len() * n * n];
        for (plane, (d, r, t)) in input.chunks_exact_mut(n * n).zip(cases) {
            let z = Z::new(h, h * 2_f64.powi(-d));
            let edges = [Z::ONE, z, Z::ONE, r * z * t, t];
            for i in 0..n - 1 {
                let v = edges.get(i).copied().unwrap_or_else(|| {
                    if i % 2 == 0 {
                        Z::ONE
                    } else {
                        Z::from(0.5)
                    }
                });
                plane[i + (i + 1) * n] = v;
                plane[i + 1 + i * n] = -v;
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, cases.len(), 1).unwrap();
            for (q, (d, r, t)) in cases.into_iter().enumerate() {
                let tag = (backend, n, d, r, t);
                let inv = &out.inv[q * n * n..(q + 1) * n * n];
                assert!(
                    (out.pf[q] - t).norm() <= 4. * f64::EPSILON * t.norm(),
                    "{tag:?}"
                );
                if d == 1 || d == 27 {
                    assert_eq!(out.status[q], PlaneStatus::NonFinite, "{tag:?}");
                    assert!(inv.iter().all(|&v| v == Z::ZERO));
                    continue;
                }
                assert_eq!(out.status[q], PlaneStatus::Ok, "{tag:?}");
                let y = 2_f64.powi(-d);
                let w = Z::new(1., y);
                let square = r * Z::new(2. - 2. * y * y, 4. * y);
                // Scale first so both components can be checked independently.
                for (i, j, scale, expected) in [
                    (3, 0, h, w),
                    (5, 2, h, r * w),
                    (5, 0, 2_f64.powi(1023), square),
                ] {
                    for v in [inv[i + n * j], -inv[j + n * i]] {
                        let err = v / scale - expected;
                        assert!(
                            err.re.abs() <= 8. * f64::EPSILON * expected.re.abs(),
                            "{tag:?}"
                        );
                        assert!(
                            err.im.abs() <= 8. * f64::EPSILON * expected.im.abs(),
                            "{tag:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn tridiagonal_product_resolves_the_overflow_midpoint_before_rounding() {
    use Complex64 as Z;
    let h = 2_f64.powi(512);
    let y = 2_f64.powi(-27);
    let u = 2_f64.powi(-300);
    let p = Z::new(1. + f64::EPSILON, y);
    let tie = Z::new(1. + y, u);
    // B50/h² is the product of these two normalized factors.
    // Rounding the first real term before subtracting the second
    // reverses both of the first two decisions.
    let cases = [
        // Real parts 1 - 2^-105 and 1 - 2^-54 - 2^-104.
        (p, Z::new(1_f64.next_down(), 2. * y), false),
        (p, Z::new(1. - f64::EPSILON, y), true),
        // A contribution of ±2^-600 decides an exact midpoint.
        (tie, Z::new(1. - y, u), true),
        (tie, Z::new(1. - y, -u), false),
    ];
    let mut input = [Z::ZERO; 36 * 4];
    for (a, (p, q, _)) in input.as_chunks_mut::<36>().0.iter_mut().zip(cases) {
        let edges = [Z::ONE, h * p, Z::ONE, h * q, Z::ONE];
        for (i, v) in edges.into_iter().enumerate() {
            a[i + (i + 1) * 6] = v;
            a[i + 1 + i * 6] = -v;
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &input, 6, 2, 2).unwrap();
        for (q, (_, _, finite)) in cases.into_iter().enumerate() {
            let inv = &out.inv[q * 36..(q + 1) * 36];
            if finite {
                assert_eq!(out.status[q], PlaneStatus::Ok, "{backend:?} q={q}");
                for v in [inv[5], -inv[30]] {
                    assert!((v.re - f64::MAX).abs() <= f64::EPSILON * f64::MAX);
                }
            } else {
                assert_eq!(out.status[q], PlaneStatus::NonFinite, "{backend:?} q={q}");
                assert!(inv.iter().all(|&v| v == Z::ZERO));
            }
        }
    }
}

#[test]
fn a_finite_tridiagonal_product_preserves_the_smaller_component() {
    use Complex64 as Z;
    // B50 = -(eps² + 2i) * 2^1022. Both real products round to
    // the same value after division by t. Test both sweeps and make
    // the next entry depend on the recovered smaller component.
    for e in [512, 520] {
        let h = 2_f64.powi(e);
        let p = h * Z::new(1., 1. + f64::EPSILON);
        let q = -h * Z::new(1., 1. - f64::EPSILON);
        let t = Z::from(2_f64.powi(2 * e - 1022));
        let n = 66;
        let mut input = vec![Z::ZERO; 2 * n * n];
        for (plane, edges) in input
            .chunks_exact_mut(n * n)
            .zip([[Z::ONE, p, Z::ONE, q, t], [t, q, Z::ONE, p, Z::ONE]])
        {
            for i in 0..n - 1 {
                let v = edges.get(i).copied().unwrap_or(Z::ONE);
                plane[i + (i + 1) * n] = v;
                plane[i + 1 + i * n] = -v;
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, 2, 1).unwrap();
            assert_eq!(out.status, [PlaneStatus::Ok; 2]);
            for inv in out.inv.chunks_exact(n * n) {
                for i in [5, 7, n - 1] {
                    for v in [inv[i], -inv[i * n]] {
                        let tol = 8. * f64::EPSILON;
                        assert!(
                            (v.re / 2_f64.powi(918) + 1.).abs() <= tol,
                            "{backend:?} {e} {i} {v}"
                        );
                        assert!((v.im / 2_f64.powi(1023) + 1.).abs() <= tol);
                    }
                }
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

#[path = "../../../tests/support/coupled_rank_two.rs"]
mod coupled_rank_two;

#[test]
fn coupled_rank_two_preserves_every_cofactor_in_a_mixed_batch() {
    fn check<T: TestScalar>(backend: Backend, phased: bool) {
        use num_complex::Complex64 as Z;
        let phase = if phased {
            [Z::ONE, Z::I, -Z::ONE, -Z::I, Z::ONE, Z::I]
        } else {
            [Z::ONE; 6]
        };
        let pf_phase: Z = phase.iter().product();
        let factor = |k: usize| phase[k % 6] * phase[k / 6];
        let scalar = |z: Z| T::from_pair(z.re, z.im);
        let cases = coupled_rank_two::cases();
        let input: Vec<_> = cases
            .iter()
            .flat_map(|c| {
                c.input
                    .into_iter()
                    .enumerate()
                    .map(|(k, x)| scalar(factor(k) * x))
            })
            .collect();
        let out = pfaffian_inverse_batched(&backend, &input, 6, 1, cases.len()).unwrap();
        // On A' = P A P, Pf(A') = det(P) Pf(A), B' = P^-1 B P^-1.
        // The phases are exact. Allow 16 eps for each triangular solve.
        let tol = 16. * f64::EPSILON;
        for (q, c) in cases.iter().enumerate() {
            let context = format!("{backend:?} phased={phased} q={q} input={:?}", c.input);
            let status = if c.info == 0 {
                PlaneStatus::Ok
            } else {
                PlaneStatus::ZeroPivot { row: c.info }
            };
            assert_eq!(out.status[q], status, "{context}");
            let pf = if c.info == 0 {
                pf_phase * c.pf
            } else {
                Z::ZERO
            };
            assert!(
                (out.pf[q] - scalar(pf)).modulus() <= tol * pf.norm(),
                "{context}"
            );
            for (k, &v) in c.inverse.iter().enumerate() {
                let want = if c.info == 0 {
                    factor(k).conj() * v
                } else {
                    Z::ZERO
                };
                let got = out.inv[q * 36 + k];
                assert!(
                    (got - scalar(want)).modulus() <= tol * want.norm(),
                    "{context} [{k}] {got:?} vs {want}"
                );
            }
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        check::<f64>(backend, false);
        check::<Complex64>(backend, false);
        check::<Complex64>(backend, true);
    }
}
