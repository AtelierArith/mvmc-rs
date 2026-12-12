//! Equilibrated Hermitian generalized eigenproblem (krylov_gevp_solver.c).
use super::{C, EPS};

pub(super) struct Solution {
    pub coeff: Vec<C>,
    pub second: C,
    pub rank: usize,
    pub condition: f64,
    pub residual: f64,
}

fn eig(a: &mut [C], n: usize) -> Result<Vec<f64>, String> {
    let mut info = 0;
    let mut ev = vec![0.; n];
    assert!((1..=3).contains(&n) && a.len() == n * n);
    // SAFETY: column-major n by n, work >= 2*n-1 and rwork >= 3*n-2.
    unsafe {
        lapack::zheev(
            b'V',
            b'U',
            n as i32,
            a,
            n as i32,
            &mut ev,
            &mut [C::ZERO; 6],
            6,
            &mut [0.; 9],
            &mut info,
        );
    }
    if info != 0 || !ev.iter().all(|v| v.is_finite()) {
        return Err(format!("Lanczos eigensolver failed ({info})"));
    }
    Ok(ev)
}
fn norm(v: &[C]) -> f64 {
    v.iter().fold(0f64, |s, z| s.hypot(z.norm()))
}
fn apply(a: &[C], v: &[C]) -> Vec<C> {
    (0..v.len())
        .map(|i| {
            v.iter()
                .enumerate()
                .map(|(j, z)| a[i + j * v.len()] * z)
                .sum()
        })
        .collect()
}
pub(super) fn dot(a: &[C], b: &[C]) -> C {
    a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
}

pub(super) fn solve(m: &[C], n: usize) -> Result<Solution, String> {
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
    let mut u: Vec<_> = s
        .iter()
        .enumerate()
        .map(|(k, z)| *z * scale[k % n] * scale[k / n])
        .collect();
    let ev = eig(&mut u, n)?;
    let mut squared: Vec<_> = h2
        .iter()
        .enumerate()
        .map(|(k, z)| *z * scale[k % n] * scale[k / n])
        .collect();
    let spectrum = eig(&mut squared, n)?;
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
    let basis: Vec<Vec<_>> = (start..n)
        .map(|j| {
            (0..n)
                .map(|i| u[i + n * j] / ev[j].sqrt() * scale[i])
                .collect()
        })
        .collect();
    let mut projected = Vec::new();
    for b in &basis {
        let hb = apply(&h, b);
        projected.extend(basis.iter().map(|v| dot(v, &hb)));
    }
    eig(&mut projected, rank)?;
    let mut coeff = vec![C::ZERO; n];
    for (v, c) in basis.iter().zip(projected) {
        for (x, y) in coeff.iter_mut().zip(v) {
            *x += c * y;
        }
    }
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
    let sc = apply(s, &coeff);
    let hc = apply(&h, &coeff);
    let denom = dot(&coeff, &sc);
    let energy = (dot(&coeff, &hc) / denom).re;
    let second = dot(&coeff, &apply(h2, &coeff)) / denom;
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
    let r: Vec<_> = hc.iter().zip(sc).map(|(x, y)| *x - energy * y).collect();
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
