//! Intermediate growth and forced zeros in a full skew solve (#1451, #1454).

use mvmc_gpu::testkit::{
    check_rank_two_growth, rank_two_growth, rank_two_growth_with_x, small_nonzero_inverse,
    TestScalar,
};
use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64;

fn mixed_growth<T: TestScalar>(n: usize, connected: bool, phased: bool) {
    use PlaneStatus::{Ok, ZeroPivot};
    let large = 2_f64.powi(1023);
    let cases = [1., large, 1.5 * large].map(|h| rank_two_growth::<T>(n, connected, h, phased));
    let nn = n * n;
    let mut input = Vec::with_capacity(4 * nn);
    input.extend_from_slice(&cases[0].0);
    let mut singular = cases[2].0.clone();
    for j in 0..n {
        singular[j + (n - 1) * n] = T::zero();
        singular[n - 1 + j * n] = T::zero();
    }
    input.extend(singular);
    input.extend_from_slice(&cases[1].0);
    input.extend_from_slice(&cases[2].0);
    // The retry must also ignore the diagonal and lower triangle.
    for j in 0..n {
        input[3 * nn + j * n + j..3 * nn + (j + 1) * n].fill(T::from_pair(f64::NAN, f64::NAN));
    }
    // The host batch reports even an unpaired separator, as DSKTF2
    // and ZSKTF2 do. The original n=10 case has its separator at row 4.
    let valid = if connected {
        Ok
    } else {
        ZeroPivot { row: n - 6 }
    };
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &input, n, 2, 2).unwrap();
        assert_eq!(
            out.status,
            [valid, ZeroPivot { row: n - 1 }, valid, valid],
            "{backend:?} n={n} connected={connected} phased={phased}"
        );
        for (q, inv) in out.inv.chunks_exact(nn).enumerate() {
            if out.status[q] != Ok {
                assert_eq!(out.pf[q], T::zero());
                assert!(inv.iter().all(|&x| x == T::zero()));
                continue;
            }
            let (a, pf, expected) = &cases[q.saturating_sub(1)];
            // Three non-unit paired pivots and the final sign, allowing
            // both lanes of each complex product to round.
            assert!((out.pf[q] - *pf).modulus() <= 16. * f64::EPSILON * pf.modulus());
            check_rank_two_growth(n, a, inv, expected);
        }
    }
}

#[test]
fn connected_growth_restores_pfaffian_and_inverse_per_plane() {
    for n in [6, 10, 64, 130] {
        mixed_growth::<f64>(n, true, false);
        mixed_growth::<Complex64>(n, true, true);
    }
    mixed_growth::<Complex64>(6, true, false);
}

#[test]
fn growth_preserves_the_first_zero_separator() {
    mixed_growth::<f64>(10, false, false);
    mixed_growth::<Complex64>(10, false, false);
    mixed_growth::<Complex64>(10, false, true);
}

#[test]
fn forced_product_distinguishes_the_finite_limit_from_overflow() {
    fn check<T: TestScalar>(n: usize) {
        use PlaneStatus::{NonFinite, Ok};
        let big = 2_f64.powi(1023);
        let top = 2_f64.powi(1022);
        let mut input = Vec::new();
        // Rows 1 and 3 force A01, A23 and A45. For |A01|=2^1022
        // the exact Pfaffian has one component of magnitude 2^1024.
        // With h=2^1023 its real factorization can round just below
        // overflow. The predecessor of 2^1022 gives exactly MAX.
        for (h, x) in [(1., f64::MAX / 4.), (1., top), (big, top), (1.5 * big, top)] {
            input.extend(rank_two_growth_with_x::<T>(n, true, h, true, x).0);
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, 2, 2).unwrap();
            assert_eq!(
                out.status,
                [Ok, NonFinite, NonFinite, NonFinite],
                "{backend:?}"
            );
            let phase = if T::COMPLEX {
                T::from_pair(0., 1.)
            } else {
                T::one()
            };
            // Three pivot products and the last sign, with complex lanes.
            let expected = phase * T::from_pair(f64::MAX, 0.);
            assert!((out.pf[0] - expected).modulus() <= 8. * f64::EPSILON * f64::MAX);
            assert!(out.pf[1..].iter().all(|x| !x.modulus().is_finite()));
            assert!(out.inv[n * n..].iter().all(|&x| x == T::zero()));
        }
    }
    for n in [6, 10] {
        check::<f64>(n);
        check::<Complex64>(n);
    }
}

fn check_large_first_pair<T: TestScalar>(n: usize, h: f64, below: f64, phased: bool) {
    // Change only A01, to a few representable steps below 2^1022.
    let x = 2_f64.powi(1022) * (1. - below * f64::EPSILON / 2.);
    let (a, pf, expected) = rank_two_growth_with_x::<T>(n, true, h, phased, x);
    let mut input = a.clone();
    if phased {
        for (j, col) in input.chunks_exact_mut(n).enumerate() {
            col[j..].fill(T::from_pair(f64::NAN, f64::NAN));
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &input, n, 1, 1).unwrap();
        assert_eq!(out.status, [PlaneStatus::Ok], "{backend:?} n={n}");
        // Row 1 has only A10. Spurious B05 of order epsilon would
        // make (AB)15 of order 10^291.
        check_rank_two_growth(n, &a, &out.inv, &expected);
        assert!((out.pf[0] - pf).modulus() <= 16. * f64::EPSILON * pf.modulus());
    }
}

#[test]
fn scaled_inverse_keeps_zeros_forced_by_a_single_large_entry() {
    let h = 1.5 * 2_f64.powi(1023);
    for n in [6, 130] {
        for below in [16., 2., 1.] {
            check_large_first_pair::<f64>(n, h, below, false);
            check_large_first_pair::<Complex64>(n, h, below, true);
        }
    }
}

#[test]
fn direct_inverse_keeps_zeros_forced_by_a_single_large_entry() {
    // h + h/2 fits, but a tiny error in a structurally zero entry
    // can still spoil the residual before a retry would be triggered.
    let big = 2_f64.powi(1023);
    for h in [0.75 * big, big] {
        for n in [6, 10, 16, 64, 128, 130] {
            check_large_first_pair::<f64>(n, h, 16., false);
            check_large_first_pair::<Complex64>(n, h, 16., false);
            check_large_first_pair::<Complex64>(n, h, 16., true);
        }
    }
}

#[test]
fn direct_inverse_obeys_singleton_rows_at_ordinary_exponents() {
    fn check<T: TestScalar>(n: usize, phased: bool) {
        let mut cases = Vec::new();
        for e in [1, 64, 512, 1022] {
            // Julia-mVMC#152. Row 1 has only A10. A single rounding
            // error in B05 would make (AB)15 nonzero at any exponent.
            let base = 2_f64.powi(e);
            let x = base * (1. - 8. * f64::EPSILON);
            cases.push(rank_two_growth_with_x::<T>(n, true, 1.5 * base, phased, x));
        }
        // A second nonzero A15 leaves B04 and B40 tiny but nonzero.
        cases.push(small_nonzero_inverse::<T>(n, phased));
        let nn = n * n;
        let mut input = Vec::with_capacity(6 * nn);
        for (a, _, _) in &cases {
            input.extend_from_slice(a);
        }
        input.resize(6 * nn, T::zero());
        // Neither support nor the first zero pivot depends on these entries.
        for plane in input.chunks_exact_mut(nn) {
            for (j, col) in plane.chunks_exact_mut(n).enumerate() {
                col[j..].fill(T::from_pair(f64::NAN, f64::NAN));
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, 2, 3).unwrap();
            let mut status = [PlaneStatus::Ok; 6];
            status[5] = PlaneStatus::ZeroPivot { row: n - 1 };
            assert_eq!(out.status, status, "{backend:?} n={n} phased={phased}");
            for (i, (a, pf, inv)) in cases.iter().enumerate() {
                // Allow pivot products and the phase rotation to round.
                assert!((out.pf[i] - *pf).modulus() <= 16. * f64::EPSILON * pf.modulus());
                let got = &out.inv[i * nn..][..nn];
                check_rank_two_growth(n, a, got, inv);
                if i < 4 {
                    // The singleton rule sets both triangles to exact zero.
                    assert!(got[5 * n] == T::zero() && got[5] == T::zero());
                }
            }
            assert_eq!(out.pf[5], T::zero());
            assert!(out.inv[5 * nn..].iter().all(|x| *x == T::zero()));
        }
    }
    for n in [6, 64, 130] {
        check::<f64>(n, false);
        check::<Complex64>(n, false);
        check::<Complex64>(n, true);
    }
}

#[test]
fn scaled_pfaffian_survives_an_overflowing_inverse() {
    fn check<T: TestScalar>(n: usize, phased: bool) {
        let h = 1.5 * 2_f64.powi(1023);
        // |Pf| = 4x for both planes. The inverse entry |B13| = 1.5 h/x
        // exceeds MAX for x = 1, but fits for the neighbouring x = 2.
        let (mut input, pf, _) = rank_two_growth_with_x::<T>(n, true, h, phased, 1.);
        let (a, next_pf, expected) = rank_two_growth_with_x::<T>(n, true, h, phased, 2.);
        input.extend_from_slice(&a);
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &input, n, 2, 1).unwrap();
            assert_eq!(out.status, [PlaneStatus::NonFinite, PlaneStatus::Ok]);
            // Three pivot products and the final sign in both complex lanes.
            for (&value, want) in out.pf.iter().zip([pf, next_pf]) {
                assert!(
                    (value - want).modulus() <= 16. * f64::EPSILON * want.modulus(),
                    "{backend:?} n={n} pf={value:?} expected={want:?}"
                );
            }
            assert!(out.inv[..n * n].iter().all(|&x| x == T::zero()));
            check_rank_two_growth(n, &a, &out.inv[n * n..], &expected);
        }
    }
    for n in [6, 130] {
        check::<f64>(n, false);
        check::<Complex64>(n, false);
        check::<Complex64>(n, true);
    }
}

#[test]
fn range_retry_rejects_lost_inputs_and_unrepresentable_outputs() {
    fn check<T: TestScalar>() {
        let n = 6;
        let large = 2_f64.powi(1023);
        let (a, _, _) = rank_two_growth::<T>(n, true, 1.5 * large, true);
        let mut input = [
            a.clone(),
            a.clone(),
            a,
            vec![T::zero(); 36],
            vec![T::zero(); 36],
        ];
        // Row 0 needs halving. A03 cannot be halved reversibly.
        input[0][3 * n] = T::from_pair(f64::from_bits(1), 0.);
        input[1][3 * n] = T::from_pair(f64::INFINITY, 0.);
        // A15 is unscaled. Its cofactor contribution to |B04| is
        // |A15|/8, below half a subnormal unit. The scaled inverse
        // rounds twice that value to one unit, lost on restoration.
        input[2][1 + 5 * n] = T::from_pair(f64::from_bits(3), 0.);
        // Unit spectator chain. A01*A23 overflows in plane 3.
        // Plane 4 has Pf = 2^-7 but |B01| = 2^1030.
        for (a, x, y) in [(3, large, 2.), (4, f64::MIN_POSITIVE / 256., large)] {
            for (i, v) in [x, 1., y, 1., 1.].into_iter().enumerate() {
                input[a][i + n * (i + 1)] = T::from_pair(v, 0.);
            }
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out =
                pfaffian_inverse_batched(&backend, &input.concat(), n, input.len(), 1).unwrap();
            assert_eq!(out.status, [PlaneStatus::NonFinite; 5], "{backend:?}");
            assert!(out.inv.iter().all(|&x| x == T::zero()));
            assert!(out.pf[..4].iter().all(|x| !x.modulus().is_finite()));
            let pf = T::from_pair(1. / 128., 0.);
            assert!((out.pf[4] - pf).modulus() <= 4. * f64::EPSILON * pf.modulus());
        }
    }
    check::<f64>();
    check::<Complex64>();
}
