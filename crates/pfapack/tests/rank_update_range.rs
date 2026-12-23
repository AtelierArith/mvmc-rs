//! A subnormal rank-two update can precede an ordinary inverse cofactor (#1515).
#[path = "../../../tests/support/rank_update_range.rs"]
mod fixture;
#[cfg(feature = "faer-backend")]
#[path = "../../../tests/support/raised_cofactor.rs"]
mod raised;

use fixture::Ring;
use num_complex::Complex64 as C;
use pfapack::{
    dsktf2, utu2inv_complex, utu2inv_real, utu2pfa_complex, utu2pfa_real, zsktf2, zsktf2_c_compat,
    PivotIndex1Based, SqMat,
};

#[test]
fn keep_a_repaired_subnormal_when_the_next_pivot_amplifies_it_again() {
    // The first numerator is 1.5 * 2^-1074. Division by 1/2 recovers
    // exactly 3 * 2^-1074. Reusing the rounded numerator at the next
    // pivot would give 4 * 2^-474 in one triangle instead of 3 * 2^-474.
    let mut edges = [
        2_f64.powi(537),
        1.5 * 2_f64.powi(-537),
        0.5,
        1.,
        2_f64.powi(-600),
    ];
    for _ in 0..2 {
        let mut data = [0.; 36];
        let mut a = SqMat::new(&mut data, 6);
        for (i, &x) in edges.iter().enumerate() {
            a.set(i, i + 1, x);
        }
        let mut piv = [PivotIndex1Based(0); 6];
        dsktf2(&mut a, &mut piv).unwrap();
        utu2inv_real(
            &mut a,
            &piv,
            &mut [0.; 5],
            &mut SqMat::new(&mut [0.; 36], 6),
        );
        for x in [a.get(5, 0), -a.get(0, 5)] {
            assert!((x * 2_f64.powi(474) - 3.).abs() <= 8. * f64::EPSILON);
        }
        edges.reverse();
    }
}

#[test]
fn a_lost_quotient_can_be_amplified_by_the_next_pivot_or_the_final_product() {
    // The two permutations put the amplification in different stages.
    // In both, deleting 3 and 4 from the original cycle gives B34=1/(2 Pf).
    for p in [[0, 1, 2, 5, 3, 4], [0, 1, 5, 2, 3, 4]] {
        for (left, right, scale) in [
            (573, 500, 1.25),
            (700, 500, 1.),
            (300, 800, 1.),
            (980, 575, 1.25),
        ] {
            // The first case rounds 0.8 minimum subnormal units to one.
            // Swapping the large end moves the loss to a moderate divisor.
            // In the last case even lifting by 511 bits loses precision.
            let g = scale * 2_f64.powi(left);
            let f = 2_f64.powi(right);
            for phase in [C::ONE, C::I, C::new(1., 1.)] {
                let h = phase * 2_f64.powi(-575);
                let mut a = [C::ZERO; 36];
                for (i, x) in [C::from(g), C::ONE, h, 6. * h, C::from(f)]
                    .into_iter()
                    .enumerate()
                {
                    a[p[i] + 6 * p[i + 1]] = x;
                    a[p[i + 1] + 6 * p[i]] = -x;
                }
                a[p[0] + 6 * p[5]] = C::from(-0.5);
                a[p[5] + 6 * p[0]] = C::from(0.5);
                let check = |got: C| {
                    // The difference from Pf = g h f is below 2^-1023 relative.
                    let scaled = got * (scale * 2_f64.powi(left + right - 574)) * phase;
                    assert!(
                        (scaled - C::ONE).norm() <= 16. * f64::EPSILON,
                        "{p:?} {left} {scaled}"
                    );
                };
                let mut pivots = [PivotIndex1Based(0); 6];
                if phase == C::ONE {
                    let mut data = a.map(|x| x.re);
                    let mut m = SqMat::new(&mut data, 6);
                    dsktf2(&mut m, &mut pivots).unwrap();
                    utu2inv_real(
                        &mut m,
                        &pivots,
                        &mut [0.; 5],
                        &mut SqMat::new(&mut [0.; 36], 6),
                    );
                    check(m.get(p[3], p[4]).into());
                    check((-m.get(p[4], p[3])).into());
                }
                let mut m = SqMat::new(&mut a, 6);
                zsktf2(&mut m, &mut pivots).unwrap();
                utu2inv_complex(
                    &mut m,
                    &pivots,
                    &mut [C::ZERO; 5],
                    &mut SqMat::new(&mut [C::ZERO; 36], 6),
                );
                check(m.get(p[3], p[4]));
                check(-m.get(p[4], p[3]));
            }
        }
    }
}

#[test]
fn round_the_subnormal_product_once_for_nonunit_multipliers() {
    // Supply U,T directly. M04 = x, C03 = −1/(2fg), C43 = 0,
    // so B34 = x/(2fg). In minimum subnormal units: 6 * 104857.6
    // rounds to 629146, whereas 6 * round(104857.6) is 629148.
    // The second case checks 1.25 * 102.4 = 128. Rounding the
    // product and the missing fraction separately can give 129.
    let g = 1.25 * 2_f64.powi(256);
    for (power, x, units) in [(800, 6., 629146.), (810, 1.25, 128.)] {
        for phase in [C::ONE, C::I] {
            let mut data = [C::ZERO; 36];
            let mut a = SqMat::new(&mut data, 6);
            let edges = [2_f64.powi(power), 0.5, g, 1., 2_f64.powi(-575)];
            for (i, d) in edges.into_iter().enumerate() {
                a.set(i, i + 1, d.into());
            }
            a.set(0, 5, -phase * x);
            let piv = [1, 2, 3, 4, 5, 6].map(PivotIndex1Based);
            utu2inv_complex(
                &mut a,
                &piv,
                &mut [C::ZERO; 5],
                &mut SqMat::new(&mut [C::ZERO; 36], 6),
            );
            for y in [a.get(3, 4), -a.get(4, 3)] {
                let q = f64::from_bits(1);
                let actual = C::new(y.re / q, y.im / q);
                assert!(
                    (actual - phase * units).norm() <= 16. * f64::EPSILON * units,
                    "{power} {phase} {actual}"
                );
            }
        }
    }
}

#[test]
fn panel_restores_a_tiny_upper_product_before_mirroring_the_lower_triangle() {
    // Supply U and T directly. M = U^-1 has M01 = 2^575. In C = T^-1 M,
    // C03 = 2^-1201 and C13 = 0. Hence (M^T C)13 = 2^-626.
    let n = 66;
    let mut a = vec![0.; n * n];
    let mut m = SqMat::new(&mut a, n);
    for i in (0..n).step_by(2) {
        m.set(i, i + 1, 1.);
    }
    m.set(0, 1, -2_f64.powi(700));
    m.set(1, 2, -0.5);
    m.set(2, 3, -2_f64.powi(500));
    m.set(4, 5, -2_f64.powi(-575));
    m.set(0, 2, -2_f64.powi(575));
    let pivots: Vec<_> = (1..=n).map(|i| PivotIndex1Based(i as u32)).collect();
    utu2inv_real(
        &mut m,
        &pivots,
        &mut vec![0.; n - 1],
        &mut SqMat::new(&mut vec![0.; n * n], n),
    );
    for got in [m.get(1, 3), -m.get(3, 1)] {
        assert!((got * 2_f64.powi(626) - 1.).abs() <= 8. * f64::EPSILON);
    }
}

#[test]
fn split_factorization_publishes_the_original_unscaled_factors() {
    for n in [6, 66] {
        let mut piv = vec![PivotIndex1Based(0); n];
        let shapes = [(501, -575), (498, -578), (700, -575), (1000, -575)]
            .map(|(left, small)| (left, 500, small))
            .into_iter()
            .chain(fixture::wider(n));
        for (left, right, small) in shapes {
            for reversed in [false, true] {
                for phase in [C::ONE, C::I, C::new(1., 1.)] {
                    let ring = Ring {
                        n,
                        left,
                        right,
                        small,
                        phase,
                        reversed,
                    };
                    let original = ring.matrix(true);
                    let mut upper = original.clone();
                    for (j, col) in upper.chunks_exact_mut(n).enumerate() {
                        col[j..].fill(C::new(f64::NAN, f64::NAN));
                    }
                    if phase == C::ONE {
                        let mut buf: Vec<_> = upper.iter().map(|z| z.re).collect();
                        let mut a = SqMat::new(&mut buf, n);
                        let status = dsktf2(&mut a, &mut piv);
                        if reversed && n > 6 && left < 575 {
                            assert_eq!(status, Err(n - 6), "{ring:?}");
                        } else {
                            assert_eq!(status, Ok(()), "{ring:?}");
                        }
                        let pf = utu2pfa_real(&a, &piv);
                        utu2inv_real(
                            &mut a,
                            &piv,
                            &mut vec![0.; n - 1],
                            &mut SqMat::new(&mut vec![0.; n * n], n),
                        );
                        ring.check(&original, pf.into(), |i, j| a.get(i, j).into());
                    }
                    for factor in [zsktf2, zsktf2_c_compat] {
                        let mut buf = upper.clone();
                        let mut a = SqMat::new(&mut buf, n);
                        let status = factor(&mut a, &mut piv);
                        if reversed && n > 6 && left < 575 {
                            assert_eq!(status, Err(n - 6), "{ring:?}");
                        } else {
                            assert_eq!(status, Ok(()), "{ring:?}");
                        }
                        let pf = utu2pfa_complex(&a, &piv);
                        utu2inv_complex(
                            &mut a,
                            &piv,
                            &mut vec![C::ZERO; n - 1],
                            &mut SqMat::new(&mut vec![C::ZERO; n * n], n),
                        );
                        ring.check(&original, pf, |i, j| a.get(i, j));
                    }
                }
            }
        }
    }
}

#[cfg(feature = "faer-backend")]
#[test]
fn combined_workspace_checks_residuals_even_when_individual_terms_overflow() {
    use pfapack::faer_pfaffian::{ComplexPfaffianInverseWorkspace, PfaffianError};
    let mut ws = ComplexPfaffianInverseWorkspace::new(6);
    for phase in [C::ONE, C::I, C::new(1., 1.)] {
        raised::cases(6, phase, |a, i, j, want| {
            let mut out = [C::ZERO; 36];
            // The closed cycles targeting B14 have products larger than
            // MAX in A B, but their cancellation is exact. Other inputs
            // may need the upper solve when C⁻¹ loses a nonzero lane.
            match ws.compute(a, &mut out) {
                Ok(_) => {
                    for got in [out[i + 6 * j], -out[j + 6 * i]] {
                        assert!((got - want).norm() <= 16. * f64::EPSILON * want.norm());
                    }
                }
                Err(PfaffianError::NumericalFailure) if (i, j) != (1, 4) => {}
                Err(e) => panic!("cofactor ({i},{j}), phase {phase}: {e:?}"),
            }
        });
    }
}

#[cfg(feature = "faer-backend")]
#[test]
fn combined_workspace_uses_the_lower_triangle_and_restores_the_cofactor() {
    use pfapack::faer_pfaffian::{ComplexPfaffianInverseWorkspace, RealPfaffianInverseWorkspace};
    for n in [6, 64, 128] {
        let mut real = RealPfaffianInverseWorkspace::new(n);
        let mut complex = ComplexPfaffianInverseWorkspace::new(n);
        let shapes = [501, 700, 1000]
            .map(|left| (left, 500, -575))
            .into_iter()
            .chain(fixture::wider(n));
        for (left, right, small) in shapes {
            for reversed in [false, true] {
                for phase in [C::ONE, C::I] {
                    let ring = Ring {
                        n,
                        left,
                        right,
                        small,
                        phase,
                        reversed,
                    };
                    let original = ring.matrix(false);
                    let mut lower = original.clone();
                    for (j, col) in lower.chunks_exact_mut(n).enumerate() {
                        col[..=j].fill(C::new(f64::NAN, f64::NAN));
                    }
                    if phase == C::ONE {
                        let input: Vec<_> = lower.iter().map(|z| z.re).collect();
                        let mut out = vec![0.; n * n];
                        let pf = real.compute(&input, &mut out).unwrap();
                        ring.check(&original, pf.into(), |i, j| out[i + n * j].into());
                    }
                    let mut out = vec![C::ZERO; n * n];
                    let pf = complex.compute(&lower, &mut out).unwrap();
                    ring.check(&original, pf, |i, j| out[i + n * j]);
                }
            }
        }
    }
}
