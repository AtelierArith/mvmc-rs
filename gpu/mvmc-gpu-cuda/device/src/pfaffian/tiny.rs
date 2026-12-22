//! Complex quotients near the upper limit of binary64 (#1455, #1458).
//!
//! With two subnormal components in the divisor, rounding either the
//! squared norm or a reciprocal first can change a finite quotient into
//! infinity or vice versa. Use exact residuals only on this rare path.

use super::*;

pub(crate) trait Pivot: Sized + core::ops::Mul<Output = Self> {
    #[inline(always)]
    fn tiny(self) -> bool {
        false
    }

    #[inline(always)]
    fn pivot_product(self, edge: Self, _unit: Self, _pivot: Self) -> Self {
        self * edge
    }
}

impl Pivot for f32 {}
impl Pivot for f64 {}
impl Pivot for Complex<f32> {}

impl Pivot for Complex {
    #[inline(always)]
    fn tiny(self) -> bool {
        self.re.abs() < f64::MIN_POSITIVE
            && self.im.abs() < f64::MIN_POSITIVE
            && self.re != 0.0
            && self.im != 0.0
    }

    #[inline(always)]
    fn pivot_product(self, edge: Self, unit: Self, pivot: Self) -> Self {
        // Recover edge / (pivot / unit) instead of rounding twice when
        // the previous solve numerator was a signed unit.
        if pivot.tiny() && self.finite() && near_limit(edge) {
            if unit.re.abs() == 1.0 && unit.im == 0.0 {
                return edge / rc(pivot.re * unit.re, pivot.im * unit.re);
            }
            if unit.re == 0.0 && unit.im.abs() == 1.0 {
                return edge / rc(pivot.im * unit.im, -pivot.re * unit.im);
            }
        }
        self * edge
    }
}

#[inline(always)]
pub(super) fn near_limit(a: Complex) -> bool {
    // Below 2^-54 overflow is impossible. Above 8 at least one component
    // must overflow. Check both components before taking their maximum.
    a.re.abs() <= 8.0 && a.im.abs() <= 8.0 && a.max_component() >= f64::EPSILON * 0.25
}

#[derive(Clone, Copy)]
struct Sum {
    value: f64,
    error: f64,
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> Sum {
    let value = a + b;
    let r = value - a;
    Sum {
        value,
        error: (a - (value - r)) + (b - r),
    }
}

#[inline(always)]
fn dot(a: f64, b: f64, x: f64, y: f64) -> Sum {
    let p = a * x;
    let q = b * y;
    let sum = two_sum(p, q);
    Sum {
        value: sum.value,
        error: sum.error + (fma(a, x, -p) + fma(b, y, -q)),
    }
}

#[inline(always)]
fn sticky(v: f64) -> f64 {
    // The larger coefficient is at least 2^-54 and x,y are multiples of
    // 2^-52. Its product is a multiple of 2^-158. The threshold is a
    // multiple of 2^-156. Below 2^-160 only the sign can break a tie.
    let floor = ldexp(1.0, -160);
    if v != 0.0 && v.abs() < floor {
        copysign(floor, v)
    } else {
        v
    }
}

/// Exact comparison of a*x + b*y with (4 - 2^-52)*(x*x + y*y).
/// Accumulate six pairs of product and residual as a nonoverlapping
/// expansion. Only the largest nonzero component decides its sign.
#[inline(never)]
fn rounds_to_infinity(a: f64, b: f64, x: f64, y: f64) -> bool {
    let mut expansion = [0.0; 12];
    for i in 0..6 {
        let v = if i & 1 == 0 { x } else { y };
        let u = match i {
            0 => sticky(a),
            1 => sticky(b),
            2 | 3 => -4.0 * v,
            _ => f64::EPSILON * v,
        };
        let product = u * v;
        for j in 0..2 {
            let mut term = if j == 0 { fma(u, v, -product) } else { product };
            let len = 2 * i + j;
            for part in expansion.iter_mut().take(len) {
                let sum = two_sum(term, *part);
                *part = sum.error;
                term = sum.value;
            }
            expansion[len] = term;
        }
    }
    for value in expansion.into_iter().rev() {
        if value != 0.0 {
            return value > 0.0;
        }
    }
    true // The midpoint rounds to infinity.
}

#[inline(always)]
fn component(a: f64, b: f64, x: f64, y: f64, norm: Sum) -> f64 {
    let sum = dot(a, b, x, y);
    let q = sum.value / norm.value;
    let corrected =
        q + (fma(-q, norm.value, sum.value) + (sum.error - q * norm.error)) / norm.value;
    if corrected.abs() == 4.0 || corrected.abs() == 4.0_f64.next_down() {
        let sign = copysign(1.0, corrected);
        let overflow = rounds_to_infinity(a * sign, b * sign, x, y);
        copysign(if overflow { f64::INFINITY } else { f64::MAX }, corrected)
    } else {
        corrected / f64::MIN_POSITIVE
    }
}

#[inline(never)]
pub(super) fn quotient(a: Complex, b: Complex) -> Complex {
    let scale = 1.0 / f64::MIN_POSITIVE;
    let x = b.re * scale;
    let y = b.im * scale;
    let norm = dot(x, y, x, y);
    rc(
        component(a.re, a.im, x, y, norm),
        component(a.im, -a.re, x, y, norm),
    )
}
