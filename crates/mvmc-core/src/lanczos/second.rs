//! Second-step power Lanczos estimator (mVMC v1.5.0 physcal_lanczos2.c).
//! Center local powers before accumulating the 4x4 Gram matrix. The resulting
//! 3x3 generalized eigenproblem has its own residual shift and diagonal scaling.

use super::support::format_c_space_e18 as e18;
use crate::tenferro_engine::SerialEngine;
use num_complex::Complex64 as C;
use std::fmt::Write;
use tenferro_runtime::CoreOps;
use tenferro_tensor::TypedTensorView;

type Moment = [C; 16];
type Matrix = [C; 9];
type Vector = [C; 3];
const INVALID: &str = "invalid Lanczos2 solver argument";
const NONFINITE: &str = "Lanczos2 moment or transformed matrix is not finite";
const INVALID_M00: &str = "Lanczos2 M[0,0] or energy shift is invalid";
const NONPOSITIVE: &str = "Lanczos2 shifted overlap has a non-positive diagonal";
const LAPACK_FAILURE: &str = "Lanczos2 generalized eigensolver failed";
const NORM_FAILURE: &str = "Lanczos2 coefficient has non-positive overlap norm";

#[derive(Debug)]
struct SolveFailure(&'static str, i32);

impl From<&'static str> for SolveFailure {
    fn from(reason: &'static str) -> Self {
        Self(reason, 0)
    }
}

/// Row k of the column-major binomial transform expands (H - shift)^k in powers of H.
fn transform(shift: f64) -> [f64; 16] {
    let mut t = [
        1., 1., 1., 1., 0., 1., 2., 3., 0., 0., 1., 3., 0., 0., 0., 1.,
    ];
    for k in 0..4 {
        for j in 0..=k {
            t[k + 4 * j] *= (-shift).powf((k - j) as f64);
        }
    }
    t
}

/// Column-major unnormalized sums over valid local samples. Every MPI rank uses the same
/// external shift, even ranks that contributed no valid samples.
pub(crate) fn moments(samples: &[([C; 4], f64)], shift: f64, real: bool) -> Result<Moment, String> {
    if !shift.is_finite() {
        return Err(NONFINITE.into());
    }
    let t = transform(shift);
    let mut sums = [C::ZERO; 16];
    for (powers, weight) in samples {
        let mut shifted = [C::ZERO; 4];
        for (k, z) in shifted.iter_mut().enumerate() {
            for j in 0..=k {
                let c = t[k + 4 * j];
                z.re = c.mul_add(powers[j].re, z.re);
                if !real {
                    z.im = c.mul_add(powers[j].im, z.im);
                }
            }
            if !z.is_finite() {
                return Err(NONFINITE.into());
            }
        }
        if !weight.is_finite() {
            return Err(INVALID.into());
        }
        for a in 0..4 {
            for b in 0..4 {
                let term = if real {
                    C::from(*weight * shifted[a].re * shifted[b].re)
                } else {
                    *weight * shifted[a].conj() * shifted[b]
                };
                let sum = &mut sums[a + 4 * b];
                *sum += term;
                if !sum.is_finite() {
                    return Err(NONFINITE.into());
                }
            }
        }
    }
    Ok(sums)
}

fn project(m: &Moment) -> Result<(Moment, f64), SolveFailure> {
    let mut maximum = 0.0f64;
    let mut scale = f64::MIN_POSITIVE;
    let mut projected = [C::ZERO; 16];
    for (i, &z) in m.iter().enumerate() {
        if !z.is_finite() {
            return Err(NONFINITE.into());
        }
        let other = m[4 * (i % 4) + i / 4].conj();
        maximum = maximum.max((z - other).norm());
        scale = scale.max(z.norm());
        projected[i] = 0.5 * (z + other);
    }
    Ok((projected, maximum / scale))
}

/// Normalize each antidiagonal separately so large higher moments cannot
/// conceal a disagreement between lower powers.
fn hankel_residual(m: &Moment) -> f64 {
    let mut residual = 0.0f64;
    for order in 0usize..=6 {
        let rows = order.saturating_sub(3)..=order.min(3);
        let mut maximum = 0.0f64;
        let mut scale = f64::MIN_POSITIVE;
        for a in rows.clone() {
            let b = order - a;
            let z = m[a + 4 * b];
            scale = scale
                .max((m[5 * a].norm() * m[5 * b].norm()).sqrt())
                .max(z.norm());
            for c in rows.clone() {
                maximum = maximum.max((z - m[c + 4 * (order - c)]).norm());
            }
        }
        residual = residual.max(maximum / scale);
    }
    residual
}

/// Form T[a,j] M[j,k] T[b,k] with axes [a,b,j,k]. Two GEMMs would
/// reassociate the terms before the overlap-positivity and rank checks.
fn shift_moment(
    engine: &mut SerialEngine,
    t: &[f64; 16],
    m: &Moment,
) -> Result<Moment, SolveFailure> {
    engine
        .exec(|engine| {
            let t = t.map(C::from);
            let left = TypedTensorView::from_col_major(&[4, 1, 4, 1], &t)?;
            let middle = TypedTensorView::from_col_major(&[1, 1, 4, 4], m)?;
            let right = TypedTensorView::from_col_major(&[1, 4, 1, 4], &t)?;
            let terms = left.mul(&middle, engine)?.mul(&right, engine)?;
            let data = terms.host_data()?;
            let mut shifted = [C::ZERO; 16];
            for j in 0..4 {
                for k in 0..4 {
                    let offset = 16 * (j + 4 * k);
                    for (i, z) in shifted.iter_mut().enumerate() {
                        *z += data[offset + i];
                    }
                }
            }
            Ok(shifted)
        })
        .map_err(|_| SolveFailure("Lanczos2 moment transform failed", 0))
}

/// Column-major overlap, Hamiltonian and H² in the basis 1, H, H².
fn matrices(m: &Moment) -> [Matrix; 3] {
    let mut matrices = [[C::ZERO; 9]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let i = a + 4 * b;
            let entry = a + 3 * b;
            matrices[0][entry] = m[i];
            matrices[1][entry] = 0.5 * (m[i + 4] + m[i + 1]);
            matrices[2][entry] = m[i + 5];
        }
    }
    for matrix in &mut matrices {
        for a in 0..3 {
            matrix[4 * a].im = 0.;
            for b in a + 1..3 {
                let z = 0.5 * (matrix[a + 3 * b] + matrix[b + 3 * a].conj());
                matrix[a + 3 * b] = z;
                matrix[b + 3 * a] = z.conj();
            }
        }
    }
    matrices
}

fn lowest_eigenpair(
    h: &Matrix,
    s: &Matrix,
    epsilon: f64,
    real: bool,
) -> Result<(f64, Vector), i32> {
    use colmat::{
        linalg::solvers::{LltError, SelfAdjointGevdError},
        MatRef, Par, Side,
    };

    let mut b = *s;
    for i in 0..3 {
        b[4 * i] += epsilon;
    }
    // Both triangles have already been projected to Hermitian form. Colmat
    // reads the lower triangle and returns eigenpairs in increasing order.
    macro_rules! solve {
        ($a:expr, $b:expr) => {{
            let a = MatRef::from_column_major_slice($a, 3, 3);
            let b = MatRef::from_column_major_slice($b, 3, 3);
            match a.self_adjoint_generalized_eigen(b, Par::Seq) {
                Ok(eigen) => Ok((eigen.values()[0],
                    std::array::from_fn(|i| C::from(eigen.U()[(i, 0)])))),
                Err(SelfAdjointGevdError::NoConvergence) => Err(1),
                Err(SelfAdjointGevdError::NonPositiveDefinite) => {
                    // The generalized solver discards the pivot. Recover it
                    // only on failure for C's INFO = n + one-based pivot.
                    match b.llt(Side::Lower, Par::Seq) {
                        Err(LltError::NonPositivePivot { index }) => Err(4 + index as i32),
                        Ok(_) => unreachable!("identical overlap factorization succeeded"),
                    }
                }
            }
        }};
    }
    if real {
        let x = h.map(|z| z.re);
        let y = b.map(|z| z.re);
        solve!(&x, &y)
    } else {
        solve!(h, &b)
    }
}

/// Undo a change of polynomial basis, in the same triangular sum order as C.
fn restore_basis(t: &[f64; 16], c: &Vector) -> Vector {
    std::array::from_fn(|j| {
        let mut z = C::ZERO;
        for a in j..3 {
            z += t[a + 4 * j] * c[a];
        }
        z
    })
}

fn quadratic(engine: &mut SerialEngine, c: &Vector, m: &Matrix) -> Result<C, SolveFailure> {
    engine
        .exec(|engine| {
            let bra = TypedTensorView::from_col_major(&[3, 1], c)?.conj(engine)?;
            let matrix = TypedTensorView::from_col_major(&[3, 3], m)?;
            let ket = TypedTensorView::from_col_major(&[1, 3], c)?;
            let terms = bra.mul(&matrix, engine)?.mul(&ket, engine)?;
            let data = terms.host_data()?;
            // C accumulates across each row first, even for the overlap norm.
            let mut sum = C::ZERO;
            for a in 0..3 {
                for b in 0..3 {
                    sum += data[a + 3 * b];
                }
            }
            Ok(sum)
        })
        .map_err(|_| SolveFailure("Lanczos2 quadratic form failed", 0))
}

/// Rotate the first largest coefficient to the positive real axis.
fn orient(c: &mut Vector) -> Result<f64, SolveFailure> {
    let mut maximum = 0.;
    let mut largest = C::ZERO;
    for &z in c.iter() {
        if !z.is_finite() {
            return Err(NONFINITE.into());
        }
        if z.norm() > maximum {
            maximum = z.norm();
            largest = z;
        }
    }
    if maximum <= 0. || !maximum.is_finite() {
        return Err(NORM_FAILURE.into());
    }
    let phase = largest.conj() / maximum;
    for z in c {
        *z *= phase;
    }
    Ok(maximum)
}

struct Estimate {
    energy: f64,
    variance_ratio: f64,
    coefficients: Vector,
    alpha: [C; 2],
    flags: u8,
    epsilon: f64,
    shift: f64,
    antihermitian: f64,
    hankel: f64,
}

fn solve(m: &Moment, basis_shift: f64, real: bool) -> Result<Estimate, SolveFailure> {
    if !basis_shift.is_finite() {
        return Err(INVALID.into());
    }
    let (projected, antihermitian) = project(m)?;
    let hankel = hankel_residual(&projected);
    let shift = projected[4].re / projected[0].re;
    if projected[0].re <= 0. || !projected[0].re.is_finite() || !shift.is_finite() {
        return Err(INVALID_M00.into());
    }
    let t = transform(shift);
    let mut engine = SerialEngine::new();
    let [mut s, mut h, _] = matrices(&shift_moment(&mut engine, &t, &projected)?);
    let mut scale = [0.; 3];
    for a in 0..3 {
        let diagonal = s[4 * a].re;
        if diagonal <= 0. || !diagonal.is_finite() {
            return Err(NONPOSITIVE.into());
        }
        scale[a] = 1. / diagonal.sqrt();
    }
    let mut maximum_diagonal = 1.0f64;
    for a in 0..3 {
        for b in 0..3 {
            for m in [&mut s, &mut h] {
                let z = &mut m[a + 3 * b];
                *z = scale[a] * *z * scale[b];
                if !z.is_finite() {
                    return Err(NONFINITE.into());
                }
            }
        }
        maximum_diagonal = maximum_diagonal.max(s[4 * a].re);
    }
    let mut epsilon = 0.;
    let mut flags = 0;
    let mut eigen = lowest_eigenpair(&h, &s, epsilon, real);
    // INFO > n means the overlap Cholesky failed. Only this status
    // permits the single diagonal regularization retry in mVMC.
    if matches!(eigen, Err(info) if info > 3) {
        epsilon = maximum_diagonal * 1e-12;
        flags |= 1;
        eigen = lowest_eigenpair(&h, &s, epsilon, real);
    }
    let (lambda, mut c) = eigen.map_err(|info| SolveFailure(LAPACK_FAILURE, info))?;
    for a in 0..3 {
        c[a] *= scale[a];
    }
    c = restore_basis(&t, &c);
    let [overlap, hamiltonian, h2] = matrices(&projected);
    let norm = quadratic(&mut engine, &c, &overlap)?;
    if !norm.is_finite() || norm.re <= 0. {
        return Err(NORM_FAILURE.into());
    }
    let length = norm.re.sqrt();
    for z in &mut c {
        *z /= length;
    }
    orient(&mut c)?;
    let energy = quadratic(&mut engine, &c, &hamiltonian)?.re;
    let second = quadratic(&mut engine, &c, &h2)?.re;
    if !lambda.is_finite() || !energy.is_finite() || !second.is_finite() {
        return Err(NONFINITE.into());
    }
    let square = energy * energy;
    let mut variance = second - square;
    if variance < 0. && variance.abs() <= 128. * f64::EPSILON * second.abs().max(square).max(1.) {
        variance = 0.;
    }
    if !variance.is_finite() {
        return Err(NONFINITE.into());
    }

    // RestoreExternalShift always uses complex arithmetic, including for
    // real runs. Its undefined-alpha slots are zero and carry flag 2.
    c = restore_basis(&transform(basis_shift), &c);
    let maximum = orient(&mut c)?;
    let energy = energy + basis_shift;
    let shift = shift + basis_shift;
    if !energy.is_finite() || !shift.is_finite() {
        return Err(NONFINITE.into());
    }
    let variance_ratio = if energy * energy > f64::MIN_POSITIVE {
        variance / (energy * energy)
    } else {
        f64::NAN
    };
    let mut alpha = [C::ZERO; 2];
    if c[0].norm() > 64. * f64::EPSILON * maximum.max(f64::MIN_POSITIVE) {
        alpha = [
            crate::c_complex::divide(c[1], c[0]),
            crate::c_complex::divide(c[2], c[0]),
        ];
    } else {
        flags |= 2;
    }
    Ok(Estimate {
        energy,
        variance_ratio,
        coefficients: c,
        alpha,
        flags,
        epsilon,
        shift,
        antihermitian,
        hankel,
    })
}

fn solution(moment: &Moment, shift: f64, real: bool) -> Result<(Moment, Estimate), String> {
    let m = if real {
        moment.map(|z| C::from(z.re))
    } else {
        *moment
    };
    let result = solve(&m, shift, real).map_err(|SolveFailure(reason, info)| {
        format!("Error: Lanczos2 output failed: {reason} (LAPACK info={info}).")
    })?;
    Ok((m, result))
}

/// Output-free runs still stop on the same failed solve as C.
pub(crate) fn validate_solution(moment: &Moment, shift: f64, real: bool) -> Result<(), String> {
    solution(moment, shift, real).map(|_| ())
}

/// Solve the second-step generalized eigenproblem and format C's
/// `ls2_out` and `ls2_moment` files, in that order. Supply normalized
/// column-major Gram moments of the powers of `H - shift`.
pub fn output(moment: &Moment, shift: f64, real: bool) -> Result<(String, String), String> {
    let (m, result) = solution(moment, shift, real)?;
    let mut out = String::from(concat!(
        "# mVMC ls2_out v1 E sigma2_over_E2 c0_re c0_im c1_re c1_im c2_re c2_im ",
        "alpha1_re alpha1_im alpha2_re alpha2_im solve_flag epsilon shift ",
        "antihermitian_residual hankel_residual\n"
    ));
    write!(out, "{} {}", e18(result.energy), e18(result.variance_ratio)).unwrap();
    for z in result.coefficients.into_iter().chain(result.alpha) {
        write!(out, " {} {}", e18(z.re), e18(z.im)).unwrap();
    }
    writeln!(
        out,
        " {} {} {} {} {}",
        result.flags,
        e18(result.epsilon),
        e18(result.shift),
        e18(result.antihermitian),
        e18(result.hankel)
    )
    .unwrap();
    let mut table = format!("# mVMC ls2_moment v2 basis_shift={}", e18(shift));
    for i in 0..16 {
        write!(table, " M{}{}_re M{}{}_im", i / 4, i % 4, i / 4, i % 4).unwrap();
    }
    table.push('\n');
    // C writes the rows in the order named in the header.
    for i in 0..16 {
        if i != 0 {
            table.push(' ');
        }
        let z = m[i / 4 + 4 * (i % 4)];
        write!(table, "{} {}", e18(z.re), e18(z.im)).unwrap();
    }
    table.push('\n');
    Ok((out, table))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_products_keep_the_bra_and_transform_axes_distinct() {
        let mut engine = SerialEngine::new();
        // A single M[1,2] selects column 1 on the left and column 2 on the right.
        let mut m = [C::ZERO; 16];
        m[9] = C::new(2., -1.);
        let shifted = shift_moment(&mut engine, &transform(2.), &m).unwrap();
        let left = [0., 1., -4., 12.];
        let right = [0., 0., 1., -6.];
        for (i, &value) in shifted.iter().enumerate() {
            let expected = m[9] * left[i % 4] * right[i / 4];
            // Small integral inputs, two products and no cancellation.
            assert!((value - expected).norm() <= 4. * f64::EPSILON * expected.norm().max(1.));
        }
        let c = [C::new(1., 2.), C::new(-3., 1.), C::ONE];
        let mut a = [C::ZERO; 9];
        a[3] = C::new(2., 1.);
        // (1-2i)(2+i)(-3+i) = -9+13i.
        let q = quadratic(&mut engine, &c, &a).unwrap();
        assert!((q - C::new(-9., 13.)).norm() < 1e-14);
    }

    // Analytic spectra and tolerances from v1.5.0 test/lanczos2_solver_unit.c.
    fn eigenstate((x, w): (f64, f64)) -> ([C; 4], f64) {
        ([1., x, x * x, x * x * x].map(C::from), w)
    }

    #[test]
    fn solve_c_moment_tables_independently_of_sampling() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lanczos2_809");
        for kind in ["real", "complex"] {
            let dir = root.join(kind).join("expected");
            let read = |name| std::fs::read_to_string(dir.join(name)).unwrap();
            let table = read("zvo_ls2_moment_001.dat");
            let reference = read("zvo_ls2_out_001.dat");
            let shift = table
                .split_once("basis_shift=")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap()
                .parse()
                .unwrap();
            let values = |s: &str| {
                s.lines()
                    .nth(1)
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            };
            let raw = values(&table);
            let m = std::array::from_fn(|i| {
                let entry = 4 * (i % 4) + i / 4;
                C::new(raw[2 * entry], raw[2 * entry + 1])
            });
            let (actual, serialized) = output(&m, shift, kind == "real").unwrap();
            assert_eq!(serialized.lines().next(), table.lines().next());
            for (i, (x, y)) in values(&serialized).into_iter().zip(raw).enumerate() {
                // The recorded decimal data round-trip through binary64 parsing.
                assert!(
                    (x - y).abs() <= f64::EPSILON * y.abs(),
                    "{kind} serialized moment column {i}: {x} vs {y}"
                );
            }
            assert_eq!(actual.lines().next(), reference.lines().next());
            let got = values(&actual);
            let want = values(&reference);
            assert_eq!(got.len(), want.len());
            // Three-dimensional eigenvectors and quadratic forms
            // on the same input, using the C exact-spectrum tolerance.
            for (i, (x, y)) in got.iter().zip(want).enumerate() {
                assert!(
                    (x - y).abs() <= 2e-13 * y.abs().max(1.),
                    "{kind} column {i}: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn exact_three_state_polynomial_and_file_layout() {
        let samples = [(-2., 0.2), (1., 0.3), (4., 0.5)].map(eigenstate);
        for real in [true, false] {
            let m = moments(&samples, 1.9, real).unwrap();
            let r = solve(&m, 1.9, real).unwrap();
            assert_eq!(r.flags, 0);
            assert!((r.shift - 1.9).abs() < 2e-14);
            assert!((r.energy + 2.).abs() < 2e-13);
            assert!(r.variance_ratio.abs() < 5e-14);
            // Roots 1 and 4 eliminate the two excited states.
            assert!((r.alpha[0] + 1.25).norm() < 2.5e-13);
            assert!((r.alpha[1] - 0.25).norm() < 2e-13);
            assert!(r.coefficients[1].re > 0.);
            let (out, table) = output(&m, 1.9, real).unwrap();
            assert!(out.starts_with("# mVMC ls2_out v1 E sigma2_over_E2 "));
            assert!(table.starts_with("# mVMC ls2_moment v2 basis_shift= "));
            assert_eq!(out.lines().nth(1).unwrap().split_whitespace().count(), 17);
            assert_eq!(table.lines().nth(1).unwrap().split_whitespace().count(), 32);
        }
    }

    #[test]
    fn shifted_complex_gram_conjugates_the_bra() {
        let x = [C::ONE, C::new(1., 2.), C::new(-3., 0.5), C::new(2., -1.)];
        let m = moments(&[(x, 0.5)], 1., false).unwrap();
        // Shifted powers are 1, 2i, -4-3.5i, 13+3.5i.
        assert!((m[9] - C::new(-3.5, 4.)).norm() < 1e-15);
        assert!((m[6] - m[9].conj()).norm() < 1e-15);
        assert!((m[12] - C::new(6.5, 1.75)).norm() < 1e-15);
    }

    #[test]
    fn overlap_failure_identifies_the_first_nonpositive_pivot() {
        for real in [true, false] {
            for pivot in 0..3 {
                let mut overlap = [C::ZERO; 9];
                for j in 0..pivot {
                    overlap[4 * j] = C::ONE;
                }
                let info = lowest_eigenpair(&[C::ZERO; 9], &overlap, 0., real).unwrap_err();
                assert_eq!(info, 4 + pivot as i32);
            }
        }
    }

    #[test]
    fn rank_two_spectrum_requires_one_regularization_retry() {
        let samples = [(-2., 0.5), (4., 0.5)].map(eigenstate);
        let m = moments(&samples, 0., true).unwrap();
        let result = solve(&m, 0., true).unwrap();
        assert_eq!(result.flags & 1, 1);
        assert!((result.epsilon - 1e-12).abs() < 1e-26);
        assert!((result.energy + 2.).abs() < 4e-11);
    }

    #[test]
    fn undefined_alpha_uses_restored_zero_slots() {
        // The ground-state polynomial vanishes at 0 and 1, so c0 = 0
        // in the original basis despite being nonzero in the shifted one.
        let samples = [(-1., 0.25), (0., 0.5), (1., 0.25)].map(eigenstate);
        let m = moments(&samples, 0.5, true).unwrap();
        let r = solve(&m, 0.5, true).unwrap();
        assert_eq!(r.flags, 2);
        assert!(r.alpha.iter().all(|z| z.norm() < f64::EPSILON));
    }

    #[test]
    fn solver_rejects_invalid_moments_and_nonpositive_norm() {
        let rho = 1. + 5e-13;
        let m = [
            1., 0., rho, 2., 0., 1., 0., -1., rho, 0., 1., 0., 2., -1., 0., 1.,
        ]
        .map(C::from);
        for (input, reason) in [
            (m, NORM_FAILURE),
            ([C::ZERO; 16], INVALID_M00),
            ([C::ONE; 16], NONPOSITIVE),
        ] {
            assert_eq!(
                output(&input, 0., true).unwrap_err(),
                format!("Error: Lanczos2 output failed: {reason} (LAPACK info=0).")
            );
        }
        let mut indefinite = m;
        indefinite[2] = C::from(2.);
        indefinite[8] = C::from(2.);
        assert_eq!(
            output(&indefinite, 0., false).unwrap_err(),
            format!("Error: Lanczos2 output failed: {LAPACK_FAILURE} (LAPACK info=6).")
        );
        for real in [true, false] {
            let bad = [C::from(f64::MAX); 4];
            assert_eq!(moments(&[(bad, 2.)], 0., real).unwrap_err(), NONFINITE);
        }
    }
}
