#![cfg(feature = "faer-backend")]
use num_complex::Complex64;
use pfapack::faer_pfaffian::{ComplexPfaffianInverseWorkspace, RealPfaffianInverseWorkspace};

#[test]
fn an_inexact_subnormal_panel_multiplier_keeps_the_upper_input_for_retry() {
    use pfapack::faer_pfaffian::PfaffianError;
    for n in [4, 64, 128] {
        let mut provider = RealPfaffianInverseWorkspace::new(n);
        let mut lower = vec![0.; n * n];
        let mut work = lower.clone();
        for (shift, factor) in [(274, 3.), (275, 3.), (400, 1.)] {
            for reversed in [false, true] {
                let x = 2_f64.powi(800);
                let h = 2_f64.powi(-shift);
                let mut leading = [x, factor * h, h];
                if reversed {
                    leading.reverse();
                }
                let mut a = vec![0.; n * n];
                for i in 0..n - 1 {
                    a[i + (i + 1) * n] = leading.get(i).copied().unwrap_or(1.);
                }
                let input = a.clone();
                match provider.rebuild_upper::<false>(&mut a, &mut lower, &mut work, |_| true) {
                    Err(PfaffianError::NumericalFailure) if !reversed && shift != 274 => {
                        assert_eq!(a, input);
                    }
                    Ok(pf) => {
                        // The reverse order and three exact subnormal
                        // quanta (shift=274) need no fallback.
                        let tol = 8. * f64::EPSILON;
                        assert!((pf - x * h).abs() <= tol * (x * h));
                        for v in [a[3], -a[3 * n]] {
                            assert!((v * x - factor).abs() <= tol * factor);
                        }
                    }
                    Err(error) => panic!("n={n} shift={shift} reversed={reversed}: {error:?}"),
                }
            }
        }
    }
}

#[test]
fn colmat_must_not_publish_a_rounded_finite_inverse_on_true_overflow() {
    // Work in units of 2^-1074. The larger component overflows iff
    // x * 2^50 >= (x² + y²) * (1 - 2^-54). Compare integers exactly.
    let x = 1_110_136_026_483_235_u128;
    let mut provider = ComplexPfaffianInverseWorkspace::new(2);
    for y in [132_287_760_220_397_u128, 132_287_760_220_398] {
        let norm = x * x + y * y;
        let finite = norm - (norm >> 54) > x << 50;
        let (x, y) = (f64::from_bits(x as u64), f64::from_bits(y as u64));
        for z in [Complex64::new(x, -y), Complex64::new(y, -x)] {
            let mut a = [Complex64::ZERO, Complex64::ZERO, z, Complex64::ZERO];
            let input = a;
            let mut lower = [Complex64::ZERO; 4];
            let mut work = lower;
            let result = provider.rebuild_upper::<false>(&mut a, &mut lower, &mut work, |_| true);
            if finite {
                assert!((result.unwrap() - z).norm() <= f64::from_bits(1));
                assert!((z * a[1] - Complex64::ONE).norm() <= 8. * f64::EPSILON);
            } else {
                assert!(result.is_err(), "z={z:?}");
                assert_eq!(a, input);
            }
        }
    }
}

#[test]
fn a_second_pivot_can_push_an_ordinary_panel_ratio_over_the_limit() {
    use Complex64 as Z;
    // Each nonzero component lies between 2^-511 and 2^511, but
    // B30 = p/(w*t) has real part 2^1024. Colmat can return MAX.
    let x = 2_f64.powi(-340);
    let w = Z::new(x, x / 4.);
    let p = Z::new(4.25 - 2_f64.powi(-28), 2_f64.powi(-26)) * 2_f64.powi(298);
    let t = Z::from(2_f64.powi(-384));
    for n in [4, 64, 128] {
        let mut provider = ComplexPfaffianInverseWorkspace::new(n);
        let mut lower = vec![Z::ZERO; n * n];
        let mut work = lower.clone();
        for edges in [[w, p, t], [t, p, w]] {
            let mut a = vec![Z::ZERO; n * n];
            for i in 0..n - 1 {
                a[i + (i + 1) * n] = edges.get(i).copied().unwrap_or(Z::ONE);
            }
            let input = a.clone();
            let result = provider.rebuild_upper::<false>(&mut a, &mut lower, &mut work, |_| true);
            assert!(result.is_err(), "n={n} edges={edges:?}");
            assert_eq!(a, input);
        }
    }
}

#[test]
fn a_finite_panel_product_can_lose_a_nonzero_imaginary_component() {
    use Complex64 as Z;
    let h = 2_f64.powi(512);
    let p = h * Z::new(1., 1. + f64::EPSILON);
    let q = -h * Z::new(1., 1. - f64::EPSILON);
    // B50 = (p*q)/(4i) = -2^1023 + i·2^918. The rounded panel
    // multiplication can lose the imaginary part entirely.
    let mut a = [Z::ZERO; 36];
    let edges = [4. * Z::I, q, Z::ONE, p, Z::ONE];
    for (i, edge) in edges.into_iter().enumerate() {
        a[i + (i + 1) * 6] = edge;
    }
    let input = a;
    let mut lower = [Z::ZERO; 36];
    let mut work = lower;
    let mut panel = ComplexPfaffianInverseWorkspace::new(6);
    let result = panel.rebuild_upper::<false>(&mut a, &mut lower, &mut work, |_| true);
    assert!(result.is_err());
    assert_eq!(a, input);
}

#[test]
fn subnormal_reciprocal_can_recover_from_the_original_upper_triangle() {
    use pfapack::faer_pfaffian::PfaffianError;
    use pfapack::{utu2inv_complex, utu2pfa_complex, zsktf2_c_compat, PivotIndex1Based, SqMat};

    let x = f64::MIN_POSITIVE / 4.;
    let z = Complex64::new(x, (x * 2_f64.powi(-27)).next_up());
    for n in [2, 64, 130] {
        let mut a = vec![Complex64::ZERO; n * n];
        for i in 0..n - 1 {
            a[i + (i + 1) * n] = if i == 0 { z } else { Complex64::ONE };
        }
        let input = a.clone();
        let mut lower = vec![Complex64::ZERO; n * n];
        let mut work = lower.clone();
        let mut provider = ComplexPfaffianInverseWorkspace::new(n);
        let pf = match provider.rebuild_upper::<false>(&mut a, &mut lower, &mut work, |_| true) {
            Ok(pf) => pf,
            Err(PfaffianError::NonFiniteInverse | PfaffianError::NumericalFailure) => {
                // colmat 0.37 can round the reciprocal to infinity. The
                // sampler must still own an untouched C-order fallback.
                assert_eq!(a, input);
                let mut mat = SqMat::new(&mut a, n);
                let mut piv = vec![PivotIndex1Based(0); n];
                zsktf2_c_compat(&mut mat, &mut piv).unwrap();
                let pf = utu2pfa_complex(&mat, &piv);
                utu2inv_complex(
                    &mut mat,
                    &piv,
                    &mut lower[..n - 1],
                    &mut SqMat::new(&mut work, n),
                );
                pf
            }
            Err(e) => panic!("unexpected colmat error: {e:?}"),
        };
        assert!((pf - z).norm() <= f64::from_bits(1));
        assert!(a.iter().all(|v| v.is_finite()));
        for r in [a[1], -a[n]] {
            assert!((z * r - Complex64::ONE).norm() <= 8. * f64::EPSILON);
        }
    }
}

#[test]
fn permuted_pairs_have_small_backward_error_across_panels() {
    for n in [4, 8, 26, 64, 130] {
        for seed in 1u64..=3 {
            let mut state = seed;
            let mut draw = || {
                state = state.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                (state >> 11) as f64 / ((1u64 << 53) as f64) - 0.5
            };
            let mut a = vec![Complex64::default(); n * n];
            for j in 0..n {
                for i in j + 1..n {
                    let value = Complex64::new(draw(), draw());
                    a[i + j * n] = value;
                    a[j + i * n] = -value;
                }
            }
            let real: Vec<_> = a.iter().map(|x| x.re).collect();
            let mut inv = vec![Complex64::default(); n * n];
            let mut inv_real = vec![0.0; n * n];
            ComplexPfaffianInverseWorkspace::new(n)
                .compute(&a, &mut inv)
                .unwrap();
            RealPfaffianInverseWorkspace::new(n)
                .compute(&real, &mut inv_real)
                .unwrap();
            let mut norm_a = 0.0f64;
            let mut norm_inv = 0.0f64;
            let mut norm_real_a = 0.0f64;
            let mut norm_real_inv = 0.0f64;
            let mut residual = 0.0f64;
            let mut residual_real = 0.0f64;
            for i in 0..n {
                norm_a = norm_a.max((0..n).map(|j| a[i + j * n].norm()).sum());
                norm_inv = norm_inv.max((0..n).map(|j| inv[i + j * n].norm()).sum());
                norm_real_a = norm_real_a.max((0..n).map(|j| real[i + j * n].abs()).sum());
                norm_real_inv = norm_real_inv.max((0..n).map(|j| inv_real[i + j * n].abs()).sum());
                let mut row = 0.0;
                let mut row_real = 0.0;
                for j in 0..n {
                    let mut r = -Complex64::new(f64::from(i == j), 0.0);
                    let mut rr = -f64::from(i == j);
                    for k in 0..n {
                        r += a[i + k * n] * inv[k + j * n];
                        rr += real[i + k * n] * inv_real[k + j * n];
                    }
                    row += r.norm();
                    row_real += rr.abs();
                }
                residual = residual.max(row);
                residual_real = residual_real.max(row_real);
            }
            // Normwise backward error, not forward accuracy on a possibly
            // ill-conditioned random matrix. The bound covers n-term dots
            // and both triangular factors without concealing conditioning.
            let bound = 64.0 * f64::EPSILON * n as f64;
            assert!(
                residual / (norm_a * norm_inv) <= bound,
                "complex n={n} seed={seed} residual={residual:e}"
            );
            assert!(
                residual_real / (norm_real_a * norm_real_inv) <= bound,
                "real n={n} seed={seed} residual={residual_real:e}"
            );
        }
    }
}
