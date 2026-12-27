use super::*;
use crate::sr::tenferro::CG_TENSOR_MIN;

const LENGTHS: [usize; 2] = [CG_TENSOR_MIN - 1, CG_TENSOR_MIN];

#[test]
fn diag_scale_clamps_after_scaling_and_preserves_c_sign_rule() {
    // C uses dq < 0, so negative zero and NaN both select +eps.
    let e = PRECON_DIAG_EPS;
    let raw = [
        -0.0,
        0.0,
        -e / 4.0,
        e / 4.0,
        -e / 2.0,
        e / 2.0,
        -e,
        e,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ];
    let divisor = prepare_diagonal(&raw, 1.0);
    let mut out = [0.; 11];
    cg_divide(&[e; 11], &divisor, &mut out).unwrap();
    let expected = [1., 1., -1., 1., -1., 1., -0.5, 0.5, -1., 1., 1.];
    for (actual, expected) in out.into_iter().zip(expected) {
        assert!((actual - expected).abs() <= f64::EPSILON);
    }
}

#[test]
fn diag_scale_divides_directly_at_the_overflow_boundary() {
    // Here r / dq rounds to MAX while r * (1 / dq) overflows.
    for n in LENGTHS {
        let mut out = vec![0.; n];
        cg_divide(
            &vec![9.887_312_241_742_736e306; n],
            &vec![0.055; n],
            &mut out,
        )
        .unwrap();
        assert!(out
            .iter()
            .all(|x| (x / f64::MAX - 1.).abs() <= f64::EPSILON));
    }
}

#[test]
fn zero_coefficients_still_multiply_nonfinite_components() {
    for n in LENGTHS {
        let mut direction = vec![-4.; n];
        direction[..2].copy_from_slice(&[f64::INFINITY, f64::NAN]);
        let mut solution = vec![0.; n];
        cg_axpby(0., &direction, 1., &mut solution).unwrap();
        assert!(solution[0].is_nan() && solution[1].is_nan());
        assert!(solution[2].abs() <= f64::EPSILON);
        cg_axpby(1., &vec![3.; n], 0., &mut direction).unwrap();
        assert!(direction[0].is_nan() && direction[1].is_nan());
        assert!((direction[2] - 3.).abs() <= f64::EPSILON);
    }
}

#[test]
fn both_variants_report_breakdown_for_empty_or_nonfinite_inputs() {
    // Exercise the low-level solver directly. The public SR step skips
    // the entire solve on an empty active set, as in C 1.5.0.
    for variant in [CgVariant::Plain, CgVariant::DiagScale] {
        for gradient in [&[][..], &[f64::NAN], &[f64::INFINITY]] {
            let mut op = SampledSrOperator::new(gradient.len(), 0, false);
            let result = op.solve_variant(variant, gradient, 1., 0., 1e-6, 4);
            assert_eq!((result.status, result.iterations), (-1, 0));
        }
    }
}

#[test]
fn concurrent_solves_keep_vectors_and_sampled_products_independent() {
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for (variant, scale, iterations) in
            [(CgVariant::Plain, 1., 2), (CgVariant::DiagScale, 2., 1)]
        {
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for n in LENGTHS {
                    // On the two active axes S = 1.25 * scale^2 * diag(1,4).
                    // DiagScale is exact in one step. The tail stays at zero.
                    let mut op = SampledSrOperator::new(n, 2, false);
                    let square = scale * scale;
                    op.real_samples_mut()[0] = scale;
                    op.real_samples_mut()[n + 1] = 2. * scale;
                    op.diagonal[..2].copy_from_slice(&[square, 4. * square]);
                    let mut gradient = vec![0.; n];
                    gradient[..2].copy_from_slice(&[5., -10.]);
                    for _ in 0..8 {
                        let result = op.solve_variant(variant, &gradient, 1., 0.25, 1e-12, 4);
                        assert_eq!(result.status, iterations);
                        for (x, expected) in result.solution.iter().zip([4., -2.]) {
                            // Two CG steps, with condition number 4.
                            assert!((x * square - expected).abs() < 32. * f64::EPSILON);
                        }
                        assert!(result.solution[2..].iter().all(|x| x.abs() <= f64::EPSILON));
                    }
                }
            });
        }
    });
}
