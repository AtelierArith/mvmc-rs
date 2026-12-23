//! A zero separator and a range failure have distinct batch contracts (#1462).
use mvmc_gpu::testkit::TestScalar;
use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64;

fn check<T: TestScalar>() {
    let power = |e| T::from_pair(2_f64.powi(e), 0.);
    let phase = if T::COMPLEX {
        T::from_pair(0., 1.)
    } else {
        -T::one()
    };
    let upper = |s, last, connected| {
        let middle = power(400 * s);
        let edge = if connected { middle } else { T::zero() };
        [phase * power(800 * s), edge, middle, edge, power(last)]
    };
    // Expanding the tridiagonal Pfaffian along row 0 leaves just the
    // product of positions 0, 2 and 4. Reversal preserves this sign.
    let mut reversed = upper(1, -400, true);
    reversed.reverse();
    let cases = [
        (upper(-1, 400, true), PlaneStatus::Ok, phase * power(-800)),
        (
            upper(1, -400, false),
            PlaneStatus::ZeroPivot { row: 4 },
            T::zero(),
        ),
        (upper(1, -400, true), PlaneStatus::Ok, phase * power(800)),
        (upper(1, -176, true), PlaneStatus::NonFinite, T::zero()),
        (
            upper(-1, 126, true),
            PlaneStatus::Ok,
            phase * T::from_pair(f64::from_bits(1), 0.),
        ),
        (reversed, PlaneStatus::Ok, phase * power(800)),
    ];
    let mut a = vec![T::zero(); 36 * cases.len()];
    for (plane, (values, _, _)) in a.as_chunks_mut::<36>().0.iter_mut().zip(cases) {
        for (i, v) in values.into_iter().enumerate() {
            plane[i + (i + 1) * 6] = v;
            plane[i + 1 + i * 6] = -v;
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &a, 6, 3, 2).unwrap();
        for (q, (_, status, expected)) in cases.into_iter().enumerate() {
            let tag = (backend, q);
            assert_eq!(out.status[q], status, "{tag:?}");
            if status == PlaneStatus::NonFinite {
                assert!(!out.pf[q].modulus().is_finite(), "{tag:?}");
            } else {
                // Three binary factors and a sign. Zero tolerance at one
                // subnormal quantum prevents a zero result from passing.
                assert!(
                    (out.pf[q] - expected).modulus() <= 4. * f64::EPSILON * expected.modulus(),
                    "{tag:?}"
                );
            }
            let b = &out.inv[q * 36..][..36];
            if status != PlaneStatus::Ok {
                assert!(b.iter().all(|&x| x == T::zero()));
                continue;
            }
            // All nonzero input and inverse components are powers of two.
            // Each entry of AB has at most two nonzero terms.
            let plane = &a[q * 36..][..36];
            for j in 0..6 {
                for i in 0..6 {
                    let mut residual = if i == j { -T::one() } else { T::zero() };
                    for k in 0..6 {
                        residual = residual + plane[i + 6 * k] * b[k + 6 * j];
                    }
                    assert!(
                        residual.modulus() <= 8. * f64::EPSILON,
                        "{tag:?} i={i} j={j}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_finite_product_can_cross_the_exponent_limits_in_mixed_batches() {
    check::<f64>();
    check::<Complex64>();
}

#[test]
fn an_extreme_plane_preserves_both_lanes_without_changing_its_neighbor() {
    use Complex64 as C;

    let z = C::new(2_f64.powi(800), 2_f64.powi(-800));
    let mut batch = [C::ZERO; 3 * 36];
    for (plane, e) in batch.as_chunks_mut::<36>().0.iter_mut().zip([-400, 0, 400]) {
        let pivots = [
            z,
            C::ONE,
            C::new(0., 2_f64.powi(e)),
            C::ONE,
            C::from(2_f64.powi(-e)),
        ];
        for (i, v) in pivots.into_iter().enumerate() {
            plane[i + (i + 1) * 6] = v;
            plane[i + 1 + i * 6] = -v;
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let out = pfaffian_inverse_batched(&backend, &batch, 6, 3, 1).unwrap();
        for (q, pf) in out.pf.iter().enumerate() {
            assert_eq!(out.status[q], PlaneStatus::Ok, "{backend:?} {q}");
            // Multiplying z by i rotates its two components. A norm-wise
            // tolerance would miss a rounded-away real component.
            assert!(
                (pf.re + z.im).abs() <= 4. * f64::EPSILON * z.im,
                "{backend:?} {q} {pf:?}"
            );
            assert!(
                (pf.im - z.re).abs() <= 4. * f64::EPSILON * z.re,
                "{backend:?} {q} {pf:?}"
            );
        }
    }
}
