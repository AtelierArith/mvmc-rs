//! Tensor-native tenferro backend against the pfapack reference.
//!
//! The LTL factorization keeps pfapack's elementwise operation order, so the real Pfaffian
//! is expected to be bit-identical; the inverse uses a different operation order
//! (batched triangular solve, indexed permutations) and is compared with
//! an explicit tolerance derived from `n * eps * cond`.

use mvmc_gpu::testkit::*;
use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64;

fn compare<T: TestScalar>(n: usize, nqp: usize, batch: usize, seed: u64) -> (f64, f64, bool) {
    let planes = random_planes::<T>(n, nqp * batch, seed);
    let want = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nqp, batch).unwrap();
    let got = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, n, nqp, batch).unwrap();
    assert_eq!(got.status, want.status);
    let mut pf_rel = 0.0f64;
    let mut identical = true;
    for p in 0..nqp * batch {
        let d = (got.pf[p] - want.pf[p]).modulus() / want.pf[p].modulus();
        pf_rel = pf_rel.max(d);
        identical &= T::as_f64_lanes(&got.pf[p..p + 1]) == T::as_f64_lanes(&want.pf[p..p + 1]);
    }
    let inv_rel = {
        let diff: Vec<f64> = T::as_f64_lanes(&got.inv)
            .iter()
            .zip(T::as_f64_lanes(&want.inv))
            .map(|(a, b)| a - b)
            .collect();
        let num = diff.iter().map(|x| x * x).sum::<f64>().sqrt();
        let den = T::as_f64_lanes(&want.inv)
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        num / den
    };
    let inv = invariants(&planes, &got);
    assert!(
        inv.max_identity_residual < 1e-8,
        "residual {}",
        inv.max_identity_residual
    );
    assert!(inv.max_skew_defect < 1e-10, "skew {}", inv.max_skew_defect);
    assert!(
        inv.max_pf2_det_rel < 1e-8,
        "pf2/det {}",
        inv.max_pf2_det_rel
    );
    (pf_rel, inv_rel, identical)
}

#[test]
fn native_real_matches_pfapack() {
    for n in [2usize, 4, 6, 16, 24] {
        let (pf_rel, inv_rel, identical) = compare::<f64>(n, 2, 3, 31 + n as u64);
        eprintln!(
            "real n={n}: pf rel {pf_rel:.2e}, inv rel {inv_rel:.2e}, pf bit-identical {identical}"
        );
        // Same pivots and update order: the Pfaffian agrees to rounding of the final product.
        assert!(pf_rel < 1e-13, "n={n} pf rel {pf_rel}");
        assert!(inv_rel < 1e-10, "n={n} inv rel {inv_rel}");
    }
}

#[test]
fn native_complex_matches_pfapack() {
    for n in [2usize, 4, 6, 16, 24] {
        let (pf_rel, inv_rel, identical) = compare::<Complex64>(n, 2, 3, 77 + n as u64);
        eprintln!("complex n={n}: pf rel {pf_rel:.2e}, inv rel {inv_rel:.2e}, pf bit-identical {identical}");
        assert!(pf_rel < 1e-12, "n={n} pf rel {pf_rel}");
        assert!(inv_rel < 1e-9, "n={n} inv rel {inv_rel}");
    }
}

#[test]
fn native_single_plane_preserves_rank_two_cancellation_order() {
    fn check<T: TestScalar>(z: T) {
        let four = T::from_pair(4., 0.);
        let mut a = [T::zero(); 16];
        for (i, j, value) in [
            (0, 1, T::one()),
            (0, 2, T::one()),
            (0, 3, T::from_pair(-2., 0.)),
            (1, 2, T::from_pair(2., 0.)),
            (1, 3, z),
            (2, 3, four),
        ] {
            a[i + 4 * j] = value;
            a[j + 4 * i] = -value;
        }
        // The first pivot gives A01 = (1 + (-2) * (2 / 4)) - 1 * (z / 4).
        // Grouping the two products first would lose the real part of z / 4.
        // Pf = -z and A^-1[0, 1] = 4 / z. The powers of two scale exactly.
        // Allow eight roundings for the complex division and products.
        let out = pfaffian_inverse_batched(&Backend::TenferroNative, &a, 4, 1, 1).unwrap();
        assert_eq!(out.status, [PlaneStatus::Ok]);
        let tol = 8. * f64::EPSILON;
        assert!((out.pf[0] + z).modulus() <= tol * z.modulus());
        assert!((out.inv[4] * z - four).modulus() <= tol * 4.);
    }
    let tiny = 2_f64.powi(-52);
    check(tiny);
    check(Complex64::new(tiny, 0.));
    check(Complex64::new(tiny, tiny / 2.));
}

#[test]
fn native_reports_zero_pivot_and_isolates_planes() {
    let n = 6;
    let mut planes = random_planes::<f64>(n, 4, 5);
    planes[n * n..2 * n * n].fill(0.0);
    let out = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, n, 2, 2).unwrap();
    let want = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, 2, 2).unwrap();
    assert_eq!(out.status, want.status);
    assert_eq!(out.status[1], PlaneStatus::ZeroPivot { row: 5 });
    assert_eq!(out.pf[1], 0.0);
    assert!(out.inv[n * n..2 * n * n].iter().all(|&x| x == 0.0));
    for p in [0usize, 2, 3] {
        assert_eq!(out.status[p], PlaneStatus::Ok);
        assert!((out.pf[p] - want.pf[p]).abs() <= 1e-13 * want.pf[p].abs());
    }
}

#[test]
fn native_reports_non_finite_plane() {
    let n = 4;
    let mut planes = random_planes::<f64>(n, 2, 8);
    planes[n * n + 2 + 3 * n] = f64::NAN;
    let out = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, n, 2, 1).unwrap();
    assert_eq!(out.status[0], PlaneStatus::Ok);
    assert_ne!(out.status[1], PlaneStatus::Ok);
}

#[test]
fn native_keeps_finite_complex_pfaffians_whose_norm_overflows() {
    // #1380: Pf of a skew tridiagonal is the product of alternating upper
    // entries, here 2^1023 times the last coefficient. In plane 0 only
    // the norm overflows. Plane 2 overflows in the product itself.
    let n = 6;
    let s = 2_f64.powi(341);
    let last = [
        Complex64::new(1.5, -1.5),
        Complex64::ZERO,
        Complex64::new(2., 0.),
        Complex64::new(1., 1.),
    ];
    let mut planes = vec![Complex64::ZERO; last.len() * n * n];
    for (a, &coefficient) in planes.chunks_exact_mut(n * n).zip(&last) {
        for i in 0..n - 1 {
            let entry = if i == n - 2 {
                coefficient * s
            } else {
                s.into()
            };
            a[i + n * (i + 1)] = entry;
            a[i + 1 + n * i] = -entry;
        }
    }
    // Plane 1 has a zero last column. Its first zero pivot must take
    // precedence even though the remaining product contains NaN.
    planes[n * n + n] = Complex64::new(f64::NAN, 0.);
    planes[n * n + 1] = -planes[n * n + n];

    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &planes, n, 2, 2).unwrap();
        assert_eq!(
            out.status,
            [
                PlaneStatus::Ok,
                PlaneStatus::ZeroPivot { row: 5 },
                PlaneStatus::NonFinite,
                PlaneStatus::Ok,
            ],
            "{backend:?}"
        );
        for p in [0, 3] {
            // Compare components separately. Allow two roundings per
            // complex product, including the final multiplication by sign.
            let expected = last[p] * 2_f64.powi(1023);
            let pf = out.pf[p];
            assert!((pf.re - expected.re).abs() <= 8. * f64::EPSILON * expected.re.abs());
            assert!((pf.im - expected.im).abs() <= 8. * f64::EPSILON * expected.im.abs());
            let a = &planes[p * n * n..][..n * n];
            let inv = &out.inv[p * n * n..][..n * n];
            assert!(inv.iter().all(|x| x.is_finite()));
            // Apply the #466 identity residual bound with cond_F < 16.
            // A/s has Frobenius norm <= sqrt(17), and its inverse has
            // at most 12 nonzero entries of modulus <= 1.
            let residual = identity_residual(a, inv, n);
            assert!(
                residual <= 4. * f64::EPSILON * 16.,
                "{backend:?} p={p}: {residual:e}"
            );
        }
        assert!(out.pf[1].norm() <= f64::EPSILON);
        assert!(!out.pf[2].is_finite());
        // Successful inverse entries are O(1/s). Check the masks on that scale.
        assert!(out.inv[n * n..3 * n * n]
            .iter()
            .all(|z| z.norm() <= f64::EPSILON / s));
    }
}

/// Issue #466: the tensor-native inverse must be as stable as pfapack at large `n`.
///
/// The former repeated-squaring expansion of the unit-triangular inverse had an identity
/// residual that grew from 3e-14 at n = 32 to 1e-8 (c64) / 1e-9 (f64) at n = 128 while
/// pfapack stayed at 3e-14: the powers of the multiplier matrix grow exponentially and the
/// factors cancel. Back substitution restores the pfapack behaviour. Bounds, with the
/// Frobenius condition estimate `cond = ||A|| ||A^-1||`:
///
/// * difference to pfapack: `16 n eps cond` (relative, Frobenius), the bound of issue #466;
/// * own identity residual `max |A inv - I|`: a backward-stable inverse has `O(eps cond)`
///   residual; `4 eps cond` is used (measured 1.1e-14 against 2.5e-12 allowed at n = 128).
fn large_n<T: TestScalar>(label: &str) {
    let eps = f64::EPSILON;
    for n in [64usize, 128] {
        let planes = random_planes::<T>(n, 2, 11 + n as u64);
        let want = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, 1, 2).unwrap();
        let got = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, n, 1, 2).unwrap();
        assert_eq!(got.status, want.status);
        for p in 0..2 {
            let a = &planes[p * n * n..(p + 1) * n * n];
            let w = &want.inv[p * n * n..(p + 1) * n * n];
            let g = &got.inv[p * n * n..(p + 1) * n * n];
            let cond = fro(a) * fro(w);
            let diff = T::as_f64_lanes(g)
                .iter()
                .zip(T::as_f64_lanes(w))
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt()
                / fro(w);
            let allowed = 16.0 * n as f64 * eps * cond;
            eprintln!("{label} n={n} p={p}: rel diff {diff:.2e} (allowed {allowed:.2e})");
            assert!(
                diff <= allowed,
                "{label} n={n} p={p}: {diff:e} > {allowed:e}"
            );
            let residual = identity_residual(a, g, n);
            let allowed_residual = 4.0 * eps * cond;
            assert!(
                residual <= allowed_residual,
                "{label} n={n} p={p}: residual {residual:e} > {allowed_residual:e}"
            );
        }
    }
}

#[test]
fn native_inverse_is_stable_at_large_n_real_and_complex() {
    large_n::<f64>("f64");
    large_n::<Complex64>("c64");
}

#[test]
fn native_uses_unit_diagonal_for_shifted_skew_entries() {
    fn check<T: TestScalar>() {
        // The first plane is already skew-tridiagonal. Its shifted
        // factor has diagonal [a, c, b]. The next plane really is singular.
        let mut planes = [T::zero(); 32];
        let a = T::from_pair(2.0, 1.0);
        let b = T::from_pair(-3.0, 2.0);
        let c = T::from_pair(0.5, 0.25);
        planes[9] = c;
        planes[6] = -c;
        planes[4] = a;
        planes[1] = -a;
        planes[14] = b;
        planes[11] = -b;
        let out = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, 4, 1, 2).unwrap();
        assert_eq!(out.status[0], PlaneStatus::Ok);
        assert_eq!(out.status[1], PlaneStatus::ZeroPivot { row: 3 });
        assert!(out.inv[..16].iter().all(|v| v.modulus().is_finite()));
        // At most two divisions and a product in each row recurrence,
        // allowing for both real components of complex arithmetic.
        assert!(identity_residual(&planes[..16], &out.inv[..16], 4) <= 8.0 * f64::EPSILON);
    }
    check::<f64>();
    check::<Complex64>();
}

#[test]
fn native_applies_distinct_row_and_column_permutations_per_plane() {
    fn check<T: TestScalar>() {
        // Relabel the same four-site chain so the first pivot is at row
        // 2, 0 or 1. Leave plane 2 singular between nonsingular neighbours.
        let mut planes = [T::zero(); 64];
        for (plane, order) in [(0, [0, 1, 2, 3]), (1, [1, 2, 0, 3]), (3, [2, 0, 1, 3])] {
            let a = &mut planes[16 * plane..][..16];
            for (edge, pair) in order.windows(2).enumerate() {
                let value = T::from_pair((edge + 1) as f64, 0.5);
                a[pair[0] + 4 * pair[1]] = value;
                a[pair[1] + 4 * pair[0]] = -value;
            }
        }
        let reference = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, 4, 2, 2).unwrap();
        let out = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, 4, 2, 2).unwrap();
        assert_eq!(out.status, reference.status);
        assert_eq!(out.status[2], PlaneStatus::ZeroPivot { row: 3 });
        for plane in [0, 1, 3] {
            assert_eq!(out.status[plane], PlaneStatus::Ok);
            let a = &planes[16 * plane..][..16];
            let inv = &out.inv[16 * plane..][..16];
            let expected = &reference.inv[16 * plane..][..16];
            assert!(inv.iter().all(|v| v.modulus().is_finite()));
            // Apply the existing condition-scaled inverse residual bound
            // from issue #466.
            assert!(identity_residual(a, inv, 4) <= 4.0 * f64::EPSILON * fro(a) * fro(expected));
        }
    }
    check::<f64>();
    check::<Complex64>();
}

fn check_upper_input<T: TestScalar>() {
    // The first pivot swaps rows and columns 0 and 2. A full swap of
    // the input would bring the ignored A[2,1] into A[0,1] (#1388).
    let base = [
        0., -1., -2., -8., 1., 0., -3., -4., 2., 3., 0., -5., 8., 4., 5., 0.,
    ];
    let scales = [1., -2., 4., 0.5].map(|s| T::from_pair(s, 0.5 * s));
    let full = scales.map(|s| base.map(|v| T::from_pair(v, 0.) * s));
    let mut input = full;
    for j in 0..4 {
        for i in j..4 {
            input[0][i + 4 * j] = T::zero();
            input[2][i + 4 * j] = T::from_pair(f64::NAN, f64::NAN);
        }
    }
    // This stale entry used to change the unscaled Pfaffian to 13
    // without reporting a failure. Plane 3 is a fully populated control.
    input[1][2 + 4] = T::from_pair(-2., 0.) * scales[1];
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, input.as_flattened(), 4, 2, 2).unwrap();
        assert_eq!(out.status, [PlaneStatus::Ok; 4], "{backend:?}");
        for (p, s) in scales.into_iter().enumerate() {
            // Pf(s A) = s² (1*5 - 2*4 + 8*3). Allow eight roundings for
            // the dyadic pivot update and the final complex product.
            let expected = T::from_pair(21., 0.) * s * s;
            let tolerance = 8. * f64::EPSILON * expected.modulus();
            assert!(
                (out.pf[p] - expected).modulus() <= tolerance,
                "{backend:?} plane {p}"
            );
            let inv = &out.inv[16 * p..16 * (p + 1)];
            assert!(inv.iter().all(|v| v.modulus().is_finite()));
            // The four-by-four skew inverse has the same six coefficients
            // up to signs and a divisor of 21, so cond_F = 238/21 < 12
            // for every scale. Apply the 4 eps cond bound of #466.
            let residual = identity_residual(&full[p], inv, 4);
            assert!(
                residual <= 4. * f64::EPSILON * 12.,
                "{backend:?} plane {p}: {residual:e}"
            );
        }
    }
}

#[test]
fn upper_input_ignores_lower_and_diagonal_before_real_pivot_swaps() {
    check_upper_input::<f64>();
}

#[test]
fn upper_input_uses_an_ordinary_transpose_for_complex_pivot_swaps() {
    check_upper_input::<Complex64>();
}

#[test]
fn upper_input_preserves_failure_statuses_and_empty_batches() {
    fn check<T: TestScalar>() {
        let ignored = T::from_pair(f64::NAN, f64::NAN);
        let values = [
            T::one(),
            T::zero(),
            T::from_pair(f64::NAN, 0.),
            T::from_pair(f64::INFINITY, 0.),
        ];
        // A skew tridiagonal with upper entries (z, 1, 1) has Pf = z.
        let planes = values.map(|z| {
            let mut a = [ignored; 16];
            a[4] = z;
            a[8..10].copy_from_slice(&[T::zero(), T::one()]);
            a[12..15].copy_from_slice(&[T::zero(), T::zero(), T::one()]);
            a
        });
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, planes.as_flattened(), 4, 2, 2).unwrap();
            assert_eq!(
                out.status,
                [
                    PlaneStatus::Ok,
                    PlaneStatus::ZeroPivot { row: 1 },
                    PlaneStatus::NonFinite,
                    PlaneStatus::NonFinite,
                ],
                "{backend:?}"
            );
            assert!(out.inv[16..].iter().all(|&v| v == T::zero()));
            for (nqp, batch) in [(0, 1), (1, 0), (0, 0)] {
                let out = pfaffian_inverse_batched::<T>(&backend, &[], 4, nqp, batch).unwrap();
                assert!(out.pf.is_empty() && out.inv.is_empty() && out.status.is_empty());
            }
        }
    }
    check::<f64>();
    check::<Complex64>();
}

fn check_empty_gather<T: TestScalar>(n: usize) {
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        for (nqp, batch) in [(0, 2), (3, 0), (0, 0)] {
            let out = pfaffian_inverse_batched::<T>(&backend, &[], n, nqp, batch).unwrap();
            assert_eq!((out.n, out.nqp, out.batch), (n, nqp, batch));
            assert!(out.pf.is_empty() && out.inv.is_empty() && out.status.is_empty());
        }
        // An empty batch still needs a valid matrix side and an empty input.
        assert!(matches!(
            pfaffian_inverse_batched::<T>(&backend, &[], n + 1, 0, 2),
            Err(mvmc_gpu::Error::InvalidShape(_))
        ));
        assert!(matches!(
            pfaffian_inverse_batched(&backend, &[T::one()], n, 3, 0),
            Err(mvmc_gpu::Error::InvalidShape(_))
        ));
    }
}

#[test]
fn empty_batches_at_the_real_gather_threshold() {
    check_empty_gather::<f64>(512);
}

#[test]
fn empty_batches_at_the_complex_gather_threshold() {
    check_empty_gather::<Complex64>(256);
}

#[test]
fn single_shifted_entry_keeps_the_plane_axis_and_complex_phase() {
    fn check<T: TestScalar>() {
        let mut planes = [T::zero(); 12];
        let values = [T::from_pair(2.0, -3.0), T::zero(), T::from_pair(-4.0, 1.0)];
        for (plane, &value) in planes.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
            plane[2] = value;
            plane[1] = -value;
        }
        let out = pfaffian_inverse_batched(&Backend::TenferroNative, &planes, 2, 1, 3).unwrap();
        assert_eq!(
            out.status.as_slice(),
            &[
                PlaneStatus::Ok,
                PlaneStatus::ZeroPivot { row: 1 },
                PlaneStatus::Ok
            ]
        );
        for (i, &expected) in values.iter().enumerate() {
            // One complex product by unity and one division in each inverse row.
            let tol = 8.0 * f64::EPSILON;
            assert!((out.pf[i] - expected).modulus() <= tol * (1.0 + expected.modulus()));
            let range = i * 4..i * 4 + 4;
            if i == 1 {
                assert!(out.inv[range].iter().all(|z| z.modulus() <= tol));
            } else {
                assert!(identity_residual(&planes[range.clone()], &out.inv[range], 2) <= tol);
            }
        }
    }
    check::<f64>();
    check::<Complex64>();
}
