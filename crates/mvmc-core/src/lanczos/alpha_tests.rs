//! C 1.5.0 CalculateEne and CalculateEneByAlpha, including failures before output.
use super::{energy_by_alpha, lanczos_energy, LanczosEnergyError};
use num_complex::Complex64;

fn compare(actual: f64, expected: &str, case: &str) {
    let reference = expected.parse::<f64>().unwrap();
    // Dyadic rank boundaries and a short, identically ordered scalar
    // calculation. Allow a few ulps in the output of the two divisions.
    let close = if reference.is_nan() {
        actual.is_nan()
    } else if reference.is_infinite() {
        actual.is_infinite() && actual.is_sign_positive() == reference.is_sign_positive()
    } else {
        (actual - reference).abs() <= 8. * f64::EPSILON * reference.abs().max(1.)
    };
    assert!(close, "{case}: {actual} vs C {reference}");
}

#[test]
fn first_step_solver_matches_c_rank_cutoff_and_candidate_selection() {
    let cases = include_str!("../../../../tests/fixtures/krylov_1151/solve.tsv");
    for line in cases.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let mut moments = [Complex64::ZERO; 16];
        for (index, value) in [2, 3, 10, 11, 15].into_iter().zip(&f[2..7]) {
            // Both C wrappers read only the real parts of these entries.
            moments[index] = Complex64::new(value.parse().unwrap(), 2.);
        }
        let result = lanczos_energy(&moments, f[1].parse().unwrap());
        if f[7] == "err" {
            let error = result.expect_err(line);
            match f[0] {
                "negative_discriminant" | "neg_support" => {
                    assert_eq!(error, LanczosEnergyError::NegativeDiscriminant, "{line}")
                }
                "norm_support" => assert_eq!(error, LanczosEnergyError::NormTooSmall, "{line}"),
                "floor" | "above_sixteen" | "two_chains" | "rank_one" => {
                    assert_eq!(error, LanczosEnergyError::SingularEquation, "{line}")
                }
                _ => {}
            }
        } else {
            assert_eq!(f[7], "ok");
            let estimate = result.expect(line);
            compare(estimate.alpha, f[9], line);
            compare(estimate.energy, f[10], line);
            compare(estimate.variance, f[11], line);
        }
    }
}

#[test]
fn first_step_candidate_matches_c_norm_and_variance_rules() {
    for line in include_str!("../../../../tests/fixtures/krylov_1151/alpha.tsv").lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let x = |i: usize| f[i].parse::<f64>().unwrap();
        let result = energy_by_alpha(x(1), x(2), x(3), x(4), x(5), x(6));
        if f[7] == "err" {
            result.expect_err(line);
        } else {
            assert_eq!(f[7], "ok");
            let (energy, variance) = result.expect(line);
            compare(energy, f[8], line);
            compare(variance, f[9], line);
        }
    }
}
