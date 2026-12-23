//! Float64 complex division following Julia 1.13.1 Base/complex.jl.
//!
//! Julia's scaled division and num_complex's norm-squared formula can round
//! differently even for a real denominator. Green ratios require the former.
//! At the top of the binary64 range, retain the rounding residual that
//! separates the largest finite component from overflow (#1458, #1514).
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

/// A tridiagonal edge can amplify an otherwise finite reciprocal to the
/// overflow boundary. Include unit numerators even when every edge is small.
#[inline]
pub fn needs_range_check(pivot: Complex64, max_edge: f64) -> bool {
    let largest = pivot.re.abs().max(pivot.im.abs());
    largest < f64::MIN_POSITIVE * max_edge.max(1.) && pivot.re != 0. && pivot.im != 0.
}

// For max(|Re z|, |Im z|) < 2^511 and max(|Re w|, |Im w|) >= 2^-511
// the exponent gap is at most 1021. No range correction is possible.
const LARGE: f64 = f64::from_bits((1023 + 511) << 52);
const SMALL: f64 = f64::from_bits((1023 - 511) << 52);

/// Correct complex division only where rounding could change the range
/// decision. Preserve the caller's ordinary arithmetic everywhere else.
#[inline]
pub fn range_quotient(z: Complex64, w: Complex64) -> Option<Complex64> {
    if z.re.abs() < LARGE && z.im.abs() < LARGE && (w.re.abs() >= SMALL || w.im.abs() >= SMALL) {
        return None;
    }
    check_quotient(z, w)
}

#[cold]
fn check_quotient(z: Complex64, w: Complex64) -> Option<Complex64> {
    let ab = z.re.abs().max(z.im.abs());
    let cd = w.re.abs().max(w.im.abs());
    let near_limit = if cd < f64::MIN_POSITIVE {
        // Keep the two-subnormal window from #1458.
        (f64::EPSILON / 4.0..=8.0).contains(&ab)
    } else {
        // For d = floor(log2(cd)), divide w by 2^d. A quotient
        // near 2^1024 requires 2 <= ab / 2^(d+1022) < 16, since each
        // component of a complex product is a sum of two real terms.
        let exponent = |v: f64| (v.to_bits() >> 52) as i32;
        (1023..=1025).contains(&(exponent(ab) - exponent(cd)))
    };
    (near_limit && w.re != 0. && w.im != 0. && z.is_finite() && w.is_finite())
        .then(|| scaled_quotient(z, w))
}

/// Return w/u exactly for a signed real or imaginary unit u. The next
/// tridiagonal product (u/w)*p can then be evaluated as p/(w/u).
#[inline]
pub fn unit_divisor(u: Complex64, w: Complex64) -> Option<Complex64> {
    if u.re.abs() == 1. && u.im == 0. {
        return Some(w * u.re);
    }
    if u.re == 0. && u.im.abs() == 1. {
        return Some(Complex64::new(w.im * u.im, -w.re * u.im));
    }
    None
}

/// For a zero RHS, (u/w)*p/t = (p/t)/(w/u). A binary scale t can
/// expose rounding in the previous reciprocal or hide an intermediate
/// overflow. Require a binary axis pivot and an exact p/t in both
/// components. Keep the original division for unit t and two-subnormal
/// w (#1458).
#[inline]
pub fn binary_step(divisor: Complex64, edge: Complex64, pivot: Complex64) -> Option<Complex64> {
    fn axis_power(z: Complex64) -> Option<(f64, bool)> {
        let (v, imaginary) = if z.im == 0. {
            (z.re, false)
        } else if z.re == 0. {
            (z.im, true)
        } else {
            return None;
        };
        let bits = v.abs().to_bits();
        let power = if v.is_normal() {
            bits & ((1_u64 << 52) - 1) == 0
        } else {
            v.is_subnormal() && bits.is_power_of_two()
        };
        power.then_some((v, imaginary))
    }
    if divisor.re == 0.
        || divisor.im == 0.
        || divisor.re.abs().max(divisor.im.abs()) < f64::MIN_POSITIVE
    {
        return None;
    }
    let (t, imaginary) = axis_power(pivot)?;
    if t.abs() == 1. {
        return None;
    }
    // A mixed numerator can round to MAX in one sweep and overflow
    // in the other. The upper result alone survives panel restoration.
    // Scaling back by the same power detects a lost subnormal lane.
    let q = edge / t;
    if !q.is_finite() || q * t != edge {
        return None;
    }
    let ratio = if imaginary {
        Complex64::new(q.im, -q.re)
    } else {
        q
    };
    range_quotient(ratio, divisor)
}

pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let r = sum - a;
    (sum, (a - (sum - r)) + (b - r))
}

// Compare a short sum of products with zero, including the exact tie.
// Inputs are scaled so both products and FMA residuals fit.
fn nonnegative<const N: usize>(products: [(f64, f64); N]) -> bool {
    let mut slots = [[0.; 2]; N];
    let expansion = slots.as_flattened_mut();
    for (i, (u, v)) in products.into_iter().enumerate() {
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

fn dot(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    // TwoSum handles either product order and opposite signs.
    let (p, q) = (a * x, b * y);
    let (sum, low) = two_sum(p, q);
    (sum, low + (a.mul_add(x, -p) + b.mul_add(y, -q)))
}

// (a*x + b*y) * 2^power for a failed tridiagonal product. The four
// inputs are finite and nonzero. Relative to the larger exponent the
// leading product is a multiple of 2^-106, so a second term smaller
// than 2^-128 can only decide the sign of a rounding tie.
#[cold]
pub(crate) fn binary_dot(a: f64, b: f64, x: f64, y: f64, power: i32) -> f64 {
    let (a, ea) = libm::frexp(a);
    let (b, eb) = libm::frexp(b);
    let (x, ex) = libm::frexp(x);
    let (y, ey) = libm::frexp(y);
    let common = (ea + ex).max(eb + ey);
    let x = libm::scalbn(x, (ea + ex - common).max(-128));
    let y = libm::scalbn(y, (eb + ey - common).max(-128));
    let (sum, low) = dot(a, b, x, y);
    let exponent = common + power;
    let result = libm::scalbn(sum + low, exponent);
    if result.abs() < f64::MAX {
        return result;
    }
    // Compare against 2^1024 * (1 - 2^-54) before rounding the sum.
    let sign = result.signum();
    let limit = libm::scalbn(1., 1024 - exponent);
    if nonnegative([
        (sign * a, x),
        (sign * b, y),
        (-limit, 1.),
        (limit, f64::EPSILON / 4.),
    ]) {
        sign * f64::INFINITY
    } else {
        sign * f64::MAX
    }
}

// Near a tie, even the corrected quotient can round to the wrong side
// of 4 - 2^-52, the overflow midpoint before the final 2^1022 scaling.
// Compare a*x + b*y with (4 - 2^-52)*(x^2 + y^2) exactly. The caller
// chooses the signs of a,b so that the numerator is positive.
#[cold]
fn overflows(a: f64, b: f64, x: f64, y: f64, scale: f64) -> bool {
    // If one normalized divisor component is below 2^-110, the other
    // lies in [1,2) in magnitude. For this component x, (4-2^-52)*x
    // has at least 54 significant bits. Its distance to a binary64
    // numerator is at least 2^-104, larger than the dropped contribution.
    let significant = |v: f64| {
        if v.abs() < f64::from_bits((1023 - 110) << 52) {
            0.
        } else {
            v
        }
    };
    let (x, y) = (significant(x), significant(y));
    // The retained x,y are multiples of 2^-162. The threshold is a
    // multiple of 2^-376. A numerator below 2^-384 can only break a
    // tie. Keep its sign even when normalizing it would round to zero.
    let sticky = |v: f64| {
        const MIN: f64 = f64::from_bits((1023 - 384) << 52);
        if v != 0. {
            (v * scale).abs().max(MIN).copysign(v)
        } else {
            v
        }
    };
    nonnegative([
        (sticky(a), x),
        (sticky(b), y),
        (-4. * x, x),
        (-4. * y, y),
        (f64::EPSILON * x, x),
        (f64::EPSILON * y, y),
    ])
}

// Normalize the largest divisor component into [1,2) for a normal
// pivot, or [2^-52,1) for a subnormal one. Keep 256 extra exponent
// bits in the dot products so that the minor quotient survives even
// with a tiny divisor component next to a large numerator.
#[cold]
fn scaled_quotient(z: Complex64, w: Complex64) -> Complex64 {
    const PAD: f64 = f64::from_bits((1023 + 256) << 52);
    let exponent = w.re.abs().max(w.im.abs()).to_bits() >> 52;
    let scale = f64::from_bits((1024 - exponent.max(1)) << 52);
    let normalize = scale / f64::MIN_POSITIVE;
    let x = w.re * normalize;
    let y = w.im * normalize;
    let (norm, error) = dot(x, y, x, y);
    let quotient = |a, b| {
        let (sum, low) = dot(a * (scale * PAD), b * (scale * PAD), x, y);
        let q = sum / norm;
        let corrected = q + ((-q).mul_add(norm, sum) + (low - q * error)) / norm;
        if corrected.abs() == 4. * PAD || corrected.abs() == 4_f64.next_down() * PAD {
            let sign = corrected.signum();
            if overflows(a * sign, b * sign, x, y, scale) {
                return f64::INFINITY.copysign(corrected);
            }
            return f64::MAX.copysign(corrected);
        }
        corrected * ((1. / f64::MIN_POSITIVE) / PAD)
    };
    Complex64::new(quotient(z.re, z.im), quotient(z.im, -z.re))
}

/// Julia's scaled complex division with the overflow boundary correction.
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
    if ab >= LARGE || ab <= twouneps || cd >= halfov || cd <= SMALL {
        if let Some(q) = check_quotient(z, w) {
            return q;
        }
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
    fn binary_step_requires_exact_scaling_and_a_normal_pivot_at_the_limit() {
        use Complex64 as Z;
        let x = f64::MIN_POSITIVE;
        let w = Z::new(x, (x * 2_f64.powi(-27)).next_up());
        let edge = Z::ONE;
        let t = Z::new(0., -0.25);
        let q = binary_step(w, edge, t).unwrap();
        assert!(q.is_finite());
        assert!((w * q - 4. * Z::I).norm() <= 8. * f64::EPSILON);
        for (w, p, t) in [
            (w, Z::new(8., f64::from_bits(1)), Z::from(2.)),
            (w, edge, Z::from(0.25_f64.next_down())),
            (w, Z::from(4.), Z::I),
            (w / 4., edge / 4., t),
            (Z::from(x), edge, t),
            (Z::new(0.5, 0.25), edge, t),
        ] {
            assert!(binary_step(w, p, t).is_none(), "{w:?} {p:?} {t:?}");
        }
    }

    #[test]
    fn normal_pivot_distinguishes_the_exact_midpoint_and_neighboring_numerators() {
        // For z = p + ib and w = x + ix, Re(z/w) = (p+b)/(2x).
        // The middle b hits 2^1024 (1 - 2^-54) exactly, so rounds up.
        for exponent in [-1022, -1021, -995, -700, -512, -2, -1] {
            let x = 2_f64.powi(exponent);
            let p = 2_f64.powi(exponent + 1024);
            let edge = p.next_down();
            let w = Complex64::new(x, x);
            for b in [edge.next_down(), edge, edge.next_up()] {
                let q = divide(Complex64::new(p, b), w);
                if b < edge {
                    assert!((q.re - f64::MAX).abs() <= f64::EPSILON * f64::MAX);
                    let expected = -2_f64.powi(971);
                    assert!((q.im - expected).abs() <= f64::EPSILON * expected.abs());
                } else {
                    assert!(q.re.is_infinite(), "e={exponent}, b={b:e}, q={q:?}");
                }
            }
        }
    }

    #[test]
    fn normal_pivot_keeps_a_subnormal_divisor_component_in_the_small_quotient() {
        let tiny = f64::from_bits(1);
        let a = 1.25 * 2_f64.powi(1023);
        // Before rounding, Im(a/(1+i*tiny)) = -a*tiny/(1+tiny^2).
        // A dot product without exponent headroom would round 2.5*tiny.
        let q = divide(Complex64::from(a), Complex64::new(1., tiny));
        let expected = -1.25 * 2_f64.powi(-51);
        assert!((q.re - a).abs() <= f64::EPSILON * a);
        assert!((q.im - expected).abs() <= f64::EPSILON * expected.abs());
    }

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
            assert!(range_quotient(p, z).is_none());
        }
        for w in [Z::from(x), Z::new(x, f64::MIN_POSITIVE)] {
            assert!(range_quotient(Z::I, w).is_none());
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
