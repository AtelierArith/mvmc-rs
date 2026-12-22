//! Float64 complex division following Julia 1.13.1 Base/complex.jl.
//!
//! Julia's scaled division and num_complex's norm-squared formula can round
//! differently even for a real denominator. Green ratios require the former.
//! For a divisor with two subnormal components, retain the rounding
//! residual that separates the largest finite answer from overflow (#1458).
//! MIT: Copyright (c) 2009-2025 Jeff Bezanson, Stefan Karpinski, Viral B. Shah,
//! and other Julia contributors. Full notice: crates/mvmc-expert-parsers/LICENSE-julia-math.
use num_complex::Complex64;

fn component(a: f64, b: f64, c: f64, d: f64, r: f64, t: f64) -> f64 {
    if r != 0.0 {
        let br = b * r;
        if br != 0.0 {
            (a + br) * t
        } else {
            a * t + (b * t) * r
        }
    } else {
        (a + d * (b / c)) * t
    }
}

fn unscaled(a: f64, b: f64, c: f64, d: f64) -> Complex64 {
    let (a, b, c, d, swapped) = if d.abs() <= c.abs() {
        (a, b, c, d, false)
    } else {
        (b, a, d, c, true)
    };
    let r = d / c;
    let t = 1.0 / (c + d * r);
    let p = component(a, b, c, d, r, t);
    let q = component(b, -a, c, d, r, t);
    Complex64::new(p, if swapped { -q } else { q })
}

/// Correct the range decision for a quotient near the binary64 limit (#1458).
/// Otherwise leave the caller's ordinary division or reciprocal product intact.
#[inline]
pub fn subnormal_quotient(z: Complex64, w: Complex64) -> Option<Complex64> {
    if w.re.is_subnormal() && w.im.is_subnormal() && z.is_finite() {
        // For two nonzero subnormals, 2^-1074 <= |w| < sqrt(2) * 2^-1022.
        // Outside this window overflow is either impossible or unavoidable.
        if (f64::EPSILON / 4.0..=8.0).contains(&z.re.abs().max(z.im.abs())) {
            return Some(scaled_quotient(z, w));
        }
    }
    None
}

/// For a signed real or imaginary unit `u` and a two-component subnormal
/// pivot, return the exact divisor `w/u`. The next tridiagonal product
/// `(u/w)*p` can then use the same range correction as `p/(w/u)`.
#[inline]
pub fn subnormal_unit_divisor(u: Complex64, w: Complex64) -> Option<Complex64> {
    if w.re.is_subnormal() && w.im.is_subnormal() {
        if u.re.abs() == 1. && u.im == 0. {
            return Some(w * u.re);
        }
        if u.re == 0. && u.im.abs() == 1. {
            return Some(Complex64::new(w.im * u.im, -w.re * u.im));
        }
    }
    None
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let r = sum - a;
    (sum, (a - (sum - r)) + (b - r))
}

// Near a tie, even the corrected quotient can round to the wrong side
// of 4 - 2^-52, the overflow midpoint before the final 2^1022 scaling.
// Compare a*x + b*y with (4 - 2^-52)*(x^2 + y^2) exactly. The caller
// chooses the signs of a,b so that the numerator is positive.
#[cold]
fn overflows(a: f64, b: f64, x: f64, y: f64) -> bool {
    // x,y are multiples of 2^-52. The larger of a,b has magnitude at
    // least 2^-54, so its product is a multiple of 2^-158. The threshold
    // is a multiple of 2^-156. A smaller term below 2^-160 can therefore
    // only break a tie. Retain its sign while avoiding product underflow.
    let sticky = |v: f64| {
        const MIN: f64 = f64::from_bits((1023 - 160) << 52);
        if v != 0. && v.abs() < MIN {
            MIN.copysign(v)
        } else {
            v
        }
    };
    let mut expansion = [0.; 12];
    for (i, (u, v)) in [
        (sticky(a), x),
        (sticky(b), y),
        (-4. * x, x),
        (-4. * y, y),
        (f64::EPSILON * x, x),
        (f64::EPSILON * y, y),
    ]
    .into_iter()
    .enumerate()
    {
        let product = u * v;
        // Grow an exact expansion in increasing order of magnitude.
        for (j, mut term) in [u.mul_add(v, -product), product].into_iter().enumerate() {
            let len = 2 * i + j;
            for part in &mut expansion[..len] {
                (term, *part) = two_sum(term, *part);
            }
            expansion[len] = term;
        }
    }
    // The exact midpoint rounds to infinity.
    expansion
        .iter()
        .rev()
        .find(|&&v| v != 0.)
        .is_none_or(|&v| v > 0.)
}

// Scaling by 2^1022 puts each nonzero subnormal in [2^-52, 1). Recover
// the low parts of both the numerator and the squared norm. Multiplication
// by a rounded reciprocal can miss a true overflow even when 1/w is finite.
#[cold]
fn scaled_quotient(z: Complex64, w: Complex64) -> Complex64 {
    fn dot(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
        // TwoSum handles either product order and opposite signs.
        let (p, q) = (a * x, b * y);
        let (sum, low) = two_sum(p, q);
        (sum, low + (a.mul_add(x, -p) + b.mul_add(y, -q)))
    }
    const SCALE: f64 = 1. / f64::MIN_POSITIVE;
    let x = w.re * SCALE;
    let y = w.im * SCALE;
    let (norm, error) = dot(x, y, x, y);
    let quotient = |a, b| {
        let (sum, low) = dot(a, b, x, y);
        let q = sum / norm;
        let corrected = q + ((-q).mul_add(norm, sum) + (low - q * error)) / norm;
        if corrected.abs() == 4. || corrected.abs() == 4_f64.next_down() {
            let sign = corrected.signum();
            if overflows(a * sign, b * sign, x, y) {
                return f64::INFINITY.copysign(corrected);
            }
            return f64::MAX.copysign(corrected);
        }
        corrected * SCALE
    };
    Complex64::new(quotient(z.re, z.im), quotient(z.im, -z.re))
}

/// Julia's scaled complex division with the subnormal range correction.
pub fn divide(z: Complex64, w: Complex64) -> Complex64 {
    let (mut a, mut b, mut c, mut d) = (z.re, z.im, w.re, w.im);
    let ab = if a.abs() >= b.abs() { a.abs() } else { b.abs() };
    let cd = if c.abs() >= d.abs() { c.abs() } else { d.abs() };
    if c.is_infinite() || d.is_infinite() {
        let sign = |x: f64| if x == 0.0 { x } else { x.signum() };
        return if a.is_finite() && b.is_finite() {
            Complex64::new(0.0 * sign(a) * sign(c), -0.0 * sign(b) * sign(d))
        } else {
            Complex64::new(f64::NAN, f64::NAN)
        };
    }
    let halfov = 0.5 * f64::MAX;
    let twouneps = f64::MIN_POSITIVE * 2.0 / f64::EPSILON;
    if ab >= halfov || ab <= twouneps || cd >= halfov || cd <= twouneps {
        let bs = 2.0 / (f64::EPSILON * f64::EPSILON);
        let mut s = 1.0;
        if ab >= halfov {
            a *= 0.5;
            b *= 0.5;
            s *= 2.0;
        } else if ab <= twouneps {
            a *= bs;
            b *= bs;
            s /= bs;
        }
        if cd >= halfov {
            c *= 0.5;
            d *= 0.5;
            s *= 0.5;
        } else if cd <= twouneps {
            if let Some(q) = subnormal_quotient(z, w) {
                return q;
            }
            c *= bs;
            d *= bs;
            s *= bs;
        }
        unscaled(a, b, c, d) * s
    } else {
        unscaled(a, b, c, d)
    }
}

/// Julia's ComplexF64 reciprocal with the subnormal range correction.
pub fn reciprocal(w: Complex64) -> Complex64 {
    let (mut c, mut d) = (w.re, w.im);
    let (absc, absd) = (c.abs(), d.abs());
    let (cd, dc) = if absc > absd {
        (absc, absd)
    } else {
        (absd, absc)
    };
    if (f64::MIN_POSITIVE / 2.0).sqrt() <= cd && cd <= (f64::MAX / 2.0).sqrt() {
        let norm = cd.mul_add(cd, dc * dc);
        return Complex64::new(c / norm, -d / norm);
    }
    if c.is_infinite() || d.is_infinite() {
        return Complex64::new(0.0_f64.copysign(c), (-0.0_f64).copysign(-d));
    }
    let bs = 2.0 / (f64::EPSILON * f64::EPSILON);
    let mut scale = 1.0;
    if cd >= f64::MAX / 2.0 {
        c *= 0.5;
        d *= 0.5;
        scale = 0.5;
    } else if cd <= 2.0 * f64::MIN_POSITIVE / f64::EPSILON {
        if c.is_subnormal() && d.is_subnormal() {
            return scaled_quotient(Complex64::ONE, w);
        }
        c *= bs;
        d *= bs;
        scale = bs;
    }
    let robust = |c: f64, d: f64| {
        let r = d / c;
        let z = d.mul_add(r, c);
        (1.0 / z, -r / z)
    };
    let (p, q) = if absd <= absc {
        robust(c, d)
    } else {
        let (q, p) = robust(-d, -c);
        (p, q)
    };
    Complex64::new(p * scale, q * scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subnormal_quotient_resolves_the_overflow_midpoint_and_both_neighbors() {
        use Complex64 as Z;
        let x = f64::MIN_POSITIVE / 4.;
        let y = (x * 2_f64.powi(-27)).next_up();
        // At x=y and p=1+i*(1-2^-53) the real quotient is exactly
        // 2^1024*(1-2^-54). For y near 2^-1051 use the integer test
        // in NUMERICAL_COMPARISONS to select consecutive numerators.
        for (z, edge) in [
            (Z::new(x, x), 1_f64.next_down()),
            (Z::new(x, y), f64::from_bits(0x3cdf_ffff_dfe0_0040)),
        ] {
            for b in [edge.next_down(), edge, edge.next_up()] {
                for p in [Z::new(1., b), Z::new(-b, 1.), Z::new(-1., -b)] {
                    let q = divide(p, z);
                    assert_eq!(q.is_finite(), b < edge, "z={z:?} p={p:?}");
                    if q.is_finite() {
                        assert!((z * q - p).norm() <= 8. * f64::EPSILON);
                    }
                }
            }
        }
        // The smallest nonzero component contributes only its sign to
        // the range comparison. Neither sign changes a finite reciprocal.
        let tiny = f64::from_bits(1);
        for p in [Z::new(1., tiny), Z::new(1., -tiny)] {
            assert!(divide(p, Z::new(x, y)).is_finite());
        }
    }

    #[test]
    fn subnormal_quotient_corrects_mixed_numerators_only_near_the_overflow_range() {
        use Complex64 as Z;
        let x = f64::MIN_POSITIVE / 4.;
        let z = Z::new(x, (x * 2_f64.powi(-27)).next_up());
        let d = 2_f64.powi(-29);
        // Rotating either input by i preserves the peak magnitude.
        for w in [z, Z::new(-z.im, z.re)] {
            for p in [Z::I, -Z::I, Z::new(1., -d), Z::new(d, 1.)] {
                let q = divide(p, w);
                assert!(q.is_finite(), "p={p:?} w={w:?}");
                assert!((w * q - p).norm() <= 8. * f64::EPSILON);
            }
            for p in [Z::new(1., d), Z::new(-d, 1.)] {
                let q = divide(p, w);
                assert!(q.re.is_infinite() || q.im.is_infinite(), "p={p:?} w={w:?}");
            }
        }
        for p in [Z::ZERO, Z::from(f64::EPSILON / 8.), Z::from(9.)] {
            assert!(subnormal_quotient(p, z).is_none());
        }
        for w in [Z::from(x), Z::new(x, f64::MIN_POSITIVE)] {
            assert!(subnormal_quotient(Z::I, w).is_none());
        }
    }

    #[test]
    fn subnormal_reciprocal_keeps_the_last_finite_component() {
        // The dominant component is 2^1024 / (1 + (y/x)^2).
        // At y/x = 2^-27 this rounds to infinity. The next subnormal
        // y instead rounds to MAX, and doubling y gives MAX.next_down().
        let x = f64::MIN_POSITIVE / 4.;
        let edge = x * 2_f64.powi(-27);
        for (y, expected) in [
            (edge.next_down(), f64::INFINITY),
            (edge, f64::INFINITY),
            (edge.next_up(), f64::MAX),
            (2. * edge, f64::MAX.next_down()),
        ] {
            for re in [x, -x] {
                for z in [Complex64::new(re, y), Complex64::new(-y, re)] {
                    for r in [
                        reciprocal(z),
                        divide(Complex64::ONE, z),
                        -divide(-Complex64::ONE, z),
                    ] {
                        let peak = r.re.abs().max(r.im.abs());
                        if expected.is_infinite() {
                            assert!(peak.is_infinite(), "z={z:?} r={r:?}");
                        } else {
                            assert!((peak - expected).abs() <= f64::EPSILON * expected);
                            // Four products and two additions at unit scale.
                            assert!((z * r - Complex64::ONE).norm() <= 8. * f64::EPSILON);
                        }
                    }
                }
            }
        }
    }
}
