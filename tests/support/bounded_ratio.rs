//! Isolated updates with a tiny complex pivot (#1521).

use num_complex::Complex64 as Z;

/// In both orientations X*Y = p*q, so Pf = d*p. The first family has
/// X/p = 1/2. For the mixed pivot (5+19i)*t even (X/p)*Y rounds before
/// cancelling q. At 16t only Y/p overflows, as in the normal-input
/// control. In the final family both divisions are finite.
pub fn cases() -> Vec<([Z; 6], f64, bool)> {
    let normal = f64::MIN_POSITIVE;
    let t = normal / 256.;
    let h = Z::from(-2_f64.powi(-10));
    let step = 2_f64.powi(-24);
    let p = Z::new(5., 19.);
    let b = Z::new(1., 12.);
    let q = Z::new(1., 4.);
    // Move both operands through the normal range boundary. A normal
    // pivot can still leave X subnormal and Y/p out of range.
    let boundary = (-10..=8).flat_map(|exp| {
        let x = Z::from(normal * 2f64.powi(exp));
        [p, b]
            .into_iter()
            .flat_map(move |pivot| [Z::ONE, q].map(|r| (x, pivot * r, pivot * x, r, step, true)))
    });
    let mut result = Vec::new();
    for (x, y, pivot, q, step, overflow) in [
        (Z::I * (16. * t), 2. * h, Z::I * (32. * t), h, step, true),
        (Z::new(t, t), Z::new(-16., 55.), p * t, q, step, true),
        (
            Z::from(normal),
            Z::from(16.),
            Z::from(4. * normal),
            Z::from(4.),
            2.,
            false,
        ),
        (
            Z::I * 2_f64.powi(-1001),
            2. * h,
            Z::I * 2_f64.powi(-1000),
            h,
            step,
            false,
        ),
    ]
    .into_iter()
    .chain(boundary)
    {
        for (c, b, u, v, e) in [(-q, Z::ZERO, x, y, Z::ZERO), (q, y, Z::ZERO, Z::ZERO, x)] {
            for a in [
                c.re,
                c.re + step,
                c.re - step,
                c.re.next_up(),
                c.re.next_down(),
            ] {
                // Y/(d*p) overflows for either one-ulp perturbation.
                // Even a rounded Pf=0 must not turn into a zero pivot.
                let d = a - c.re;
                let fails = d != 0. && (overflow || d.abs() < step);
                result.push(([Z::new(a, c.im), b, u, v, e, pivot], d, fails));
            }
        }
    }
    result
}
