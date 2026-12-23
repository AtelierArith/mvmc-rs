//! The rank-two multiplier after equilibrating a unit phase (#1515, #1521).
use num_complex::Complex64 as Z;

/// Scaling row and column 3 multiplies X, p and the Pfaffian by the
/// same power of two. In either orientation the surviving term is
/// ±q. A rounded reciprocal can miss it even for integer p and Y.
pub fn cases(p: Z, exponent: i32) -> Vec<([Z; 6], Z)> {
    let h = Z::from(2f64.powi(-24));
    let scale = 2f64.powi(exponent);
    let q = Z::new(1., 4.);
    let mut result = Vec::new();
    for phase in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
        let x = phase * scale;
        let y = phase.conj() * q * p;
        for d in [Z::ZERO, h, -h] {
            let pivot = scale * p;
            result.push(([d - q, Z::ZERO, x, y, Z::ZERO, pivot], d * pivot));
            result.push(([d + q, y, Z::ZERO, Z::ZERO, x, pivot], d * pivot));
        }
    }
    result
}

/// Permuting a binary axis can exchange the pivot with an update
/// factor. The last ordering hides a zero at A13.
pub fn permuted_cases(p: Z, exponent: i32, fp32: bool) -> Vec<([Z; 6], Z)> {
    let q = Z::new(1., 4.);
    let h = 2_f64.powi(if fp32 { -11 } else { -24 });
    let adjacent_steps = |v: f64| {
        let (lo, hi) = if fp32 {
            let x = v as f32;
            (f64::from(x.next_down()), f64::from(x.next_up()))
        } else {
            (v.next_down(), v.next_up())
        };
        (lo - v, hi - v)
    };
    let y = p * q;
    let mut cases = Vec::new();
    let g = 2_f64.powi(exponent);
    let (q_lo, q_hi) = adjacent_steps(q.re);
    let (y_lo, y_hi) = adjacent_steps(y.re);
    let (g_lo, g_hi) = adjacent_steps(g);
    // Perturb A01, q or y independently. In all three orderings
    // Pf = g (e - p d) + t y. Include one step on either side.
    for (d, e, t) in [
        (0., 0., 0.),
        (h, 0., 0.),
        (-h, 0., 0.),
        (q_lo, 0., 0.),
        (q_hi, 0., 0.),
        (0., y_lo, 0.),
        (0., y_hi, 0.),
        (0., 0., g_lo),
        (0., 0., g_hi),
        (0., 0., g * h),
        (0., 0., -g * h),
    ] {
        let (x, r, s) = (Z::from(g + t), q + d, y + e);
        let pf = (Z::from(e) - p * d) * g + y * t;
        cases.push(([-x, r, -Z::ONE, Z::ZERO, p * g, -s], pf));
        cases.push(([s, -p * g, Z::ONE, Z::ZERO, -r, x], pf));
        cases.push(([-p * g, Z::ONE, s, x, Z::ZERO, r], pf));
    }
    cases
}
