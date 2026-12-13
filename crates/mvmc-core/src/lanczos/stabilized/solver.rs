//! Equilibrated Hermitian generalized eigenproblem (krylov_gevp_solver.c).
use tenferro_linalg::{EighOptions, LinalgOps, Uplo};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{Conj, DotGeneralConfig, DotGeneralOptions, TypedTensorView};

use super::{C, EPS};
use crate::tenferro_engine::SerialEngine;

pub(super) struct Solution {
    pub coeff: Vec<C>,
    pub second: C,
    pub rank: usize,
    pub condition: f64,
    pub residual: f64,
}

fn eig(engine: &mut SerialEngine, a: &[C], n: usize) -> Result<(Vec<f64>, Vec<C>), String> {
    assert!((1..=3).contains(&n) && a.len() == n * n);
    let (values, vectors) = engine
        .exec(|engine| {
            let a = TypedTensorView::from_col_major(&[n, n], a)?;
            let result = a.eigh_with(&EighOptions::default().uplo(Uplo::Upper), engine)?;
            Ok((
                result.values.host_data()?.to_vec(),
                result.vectors.host_data()?.to_vec(),
            ))
        })
        .map_err(|error| format!("Lanczos eigensolver failed: {error}"))?;
    if !values.iter().all(|v| v.is_finite()) {
        return Err("Lanczos eigensolver returned nonfinite eigenvalues".into());
    }
    Ok((values, vectors))
}
fn norm(v: &[C]) -> f64 {
    v.iter().fold(0f64, |s, z| s.hypot(z.norm()))
}
fn contract_axis(lhs: usize, rhs: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [lhs].into_iter().collect(),
        rhs_contracting_dims: [rhs].into_iter().collect(),
        lhs_batch_dims: [].into_iter().collect(),
        rhs_batch_dims: [].into_iter().collect(),
    }
}

pub(super) fn solve(engine: &mut SerialEngine, m: &[C], n: usize) -> Result<Solution, String> {
    let (s, rest) = m.split_at(n * n);
    let (raw, h2) = rest.split_at(n * n);
    let mut delta = Vec::new();
    let mut h = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = raw[i + j * n];
            let b = raw[j + i * n].conj();
            delta.push(a - b);
            h.push((a + b) * 0.5);
        }
    }
    if norm(&delta) > 0.25 * norm(raw) {
        return Err("Lanczos anti-Hermitian input exceeds 0.25".into());
    }
    let mut scale = Vec::new();
    for i in 0..n {
        let d = s[i + i * n].re;
        if d <= 0. || !d.is_finite() {
            return Err("nonpositive Lanczos overlap diagonal".into());
        }
        scale.push(1. / d.sqrt());
    }
    let overlap: Vec<_> = s
        .iter()
        .enumerate()
        .map(|(k, z)| *z * scale[k % n] * scale[k / n])
        .collect();
    let (ev, u) = eig(engine, &overlap, n)?;
    let squared: Vec<_> = h2
        .iter()
        .enumerate()
        .map(|(k, z)| *z * scale[k % n] * scale[k / n])
        .collect();
    let (spectrum, _) = eig(engine, &squared, n)?;
    let magnitude = spectrum.iter().map(|x| x.abs()).fold(0., f64::max);
    if spectrum[0] < -1e-10 * magnitude {
        return Err("indefinite Lanczos Hamiltonian-squared matrix".into());
    }
    let top = ev[n - 1];
    if top <= 0. || ev[0] < -1e-10 * top {
        return Err("indefinite Lanczos overlap".into());
    }
    let start = ev.partition_point(|&d| d <= EPS * top);
    let rank = n - start;
    let basis: Vec<_> = (start..n)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| u[i + n * j] / ev[j].sqrt() * scale[i])
        .collect();
    let basis = TypedTensorView::from_col_major(&[n, rank], &basis)
        .map_err(|error| format!("invalid Lanczos basis: {error}"))?;
    let conjugate_bra = DotGeneralOptions::default().lhs(Conj::Yes);
    let projected = engine
        .exec(|engine| {
            let h = TypedTensorView::from_col_major(&[n, n], &h)?;
            let hb = h.dot_general(&basis, contract_axis(1, 0), engine)?;
            basis.dot_general_with(&hb, contract_axis(0, 0), &conjugate_bra, engine)
        })
        .map_err(|error| format!("Lanczos subspace projection failed: {error}"))?;
    let projected = projected.host_data().map_err(|error| error.to_string())?;
    let (_, vectors) = eig(engine, projected, rank)?;
    // For these tiny vector products, broadcasting and reducing avoids the
    // first-use CPU GEMV setup while keeping the products on the same engine.
    let mut coeff = engine
        .exec(|engine| {
            let ground = TypedTensorView::from_col_major(&[1, rank], &vectors[..rank])?;
            let coeff = basis.mul(&ground, engine)?.reduce_sum(Some(&[1]), engine)?;
            Ok(coeff.host_data()?.to_vec())
        })
        .map_err(|error| format!("Lanczos backtransform failed: {error}"))?;
    let pivot = (0..n)
        .reduce(|i, j| {
            if coeff[j].norm() > coeff[i].norm() {
                j
            } else {
                i
            }
        })
        .unwrap();
    let phase = coeff[pivot].conj() / coeff[pivot].norm() / norm(&coeff);
    for c in &mut coeff {
        *c *= phase;
    }
    let (sc, hc, denom, energy, second) = engine
        .exec(|engine| {
            let c = TypedTensorView::from_col_major(&[1, n], &coeff)?;
            let bra = TypedTensorView::from_col_major(&[n], &coeff)?.conj(engine)?;
            let mut form = |a: &[C]| {
                let a = TypedTensorView::from_col_major(&[n, n], a)?;
                let ac = a.mul(&c, engine)?.reduce_sum(Some(&[1]), engine)?;
                let result = bra.mul(&ac, engine)?.reduce_sum(None, engine)?;
                Ok::<_, tenferro_tensor::Error>((ac, result.host_data()?[0]))
            };
            let (sc, denom) = form(s)?;
            let (hc, numerator) = form(&h)?;
            let (_, second) = form(h2)?;
            Ok((sc, hc, denom, (numerator / denom).re, second / denom))
        })
        .map_err(|error| format!("Lanczos quadratic form failed: {error}"))?;
    // Bound cancellation in c*H²c - E² as in finalize_result.
    let scale_form = |a: &[C]| {
        a.iter()
            .enumerate()
            .map(|(k, z)| coeff[k % n].norm() * (z.norm() / denom.re) * coeff[k / n].norm())
            .sum::<f64>()
    };
    let ops = (16 * n * n + 16) as f64 * f64::EPSILON;
    let gamma = ops / (1. - ops);
    let sn = scale_form(s);
    let roundoff = gamma
        * (scale_form(h2)
            + 2. * energy.abs() * scale_form(&h)
            + (second.re.abs() + 2. * energy * energy) * sn)
        / (1. - gamma * sn);
    let variance = second.re - energy * energy;
    if variance < -1e-10 * second.re.abs().max(energy * energy)
        && (gamma * sn >= 0.25 || variance < -roundoff)
    {
        return Err("negative Lanczos coefficient variance".into());
    }
    let hc = hc.host_data().map_err(|error| error.to_string())?;
    let sc = sc.host_data().map_err(|error| error.to_string())?;
    let r: Vec<_> = hc.iter().zip(sc).map(|(x, y)| *x - energy * *y).collect();
    let residual =
        norm(&r) / ((norm(&h) + energy.abs() * norm(s)) * norm(&coeff)).max(f64::MIN_POSITIVE);
    if !second.is_finite() || denom.re <= 0. || !residual.is_finite() || residual > 1e-10 {
        return Err("invalid Lanczos normalization or GEVP residual".into());
    }
    Ok(Solution {
        coeff,
        second,
        rank,
        condition: top / ev[start],
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_backtransform_fixes_the_phase_of_the_largest_coefficient() {
        // The leading two sites have H = I - 4vv† and H² = I + 8vv†,
        // for v = (3, 4i)/5. The last site has energy 4.
        let overlap = [
            C::ONE,
            C::ZERO,
            C::ZERO,
            C::ZERO,
            C::ONE,
            C::ZERO,
            C::ZERO,
            C::ZERO,
            C::ONE,
        ];
        let block = |a: f64, b: f64, c: f64, d: f64| {
            [
                C::from(a),
                -c * C::I,
                C::ZERO,
                c * C::I,
                C::from(b),
                C::ZERO,
                C::ZERO,
                C::ZERO,
                C::from(d),
            ]
        };
        let h = block(-11. / 25., -39. / 25., 48. / 25., 4.);
        let h2 = block(97. / 25., 153. / 25., -96. / 25., 16.);
        let fit = solve(&mut SerialEngine::new(), &[overlap, h, h2].concat(), 3).unwrap();
        assert_eq!(fit.rank, 3);
        let tol = 32. * f64::EPSILON;
        for (actual, expected) in fit
            .coeff
            .into_iter()
            .zip([-0.6 * C::I, C::from(0.8), C::ZERO])
        {
            assert!((actual - expected).norm() < tol);
        }
        assert!((fit.second - C::from(9.)).norm() < tol * 9.);
        assert!(fit.residual < tol);
    }

    #[test]
    fn equilibrated_rank_cutoff_preserves_the_complex_eigenspace() {
        let mut engine = SerialEngine::new();
        for (gap, rank) in [(EPS, 1), (4.0 * EPS, 2)] {
            // Equilibrated overlap eigenvalues are gap and 2-gap. H = -2*S,
            // H² = 4*S gives an exact physical eigenvalue in either retained rank.
            let off = C::new(0., 1. - gap);
            let overlap = [C::ONE, off.conj(), off, C::ONE];
            let moments = [overlap, overlap.map(|z| -2. * z), overlap.map(|z| 4. * z)].concat();
            let fit = solve(&mut engine, &moments, 2).unwrap();
            assert_eq!(fit.rank, rank);
            assert!((fit.second - C::from(4.)).norm() < 32. * f64::EPSILON);
            assert!(fit.residual < 1e-12);
        }
    }
}
