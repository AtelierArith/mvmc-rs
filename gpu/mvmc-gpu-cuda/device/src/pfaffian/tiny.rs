//! Complex quotients near the upper limit of binary64 (#1455, #1458, #1514).
//!
//! An edge can amplify a normal pivot's reciprocal to the same boundary
//! as a subnormal pivot. Product residuals also certify a cancelling
//! two-product numerator in an isolated rank-two update (#1521).

use super::*;

pub(crate) trait Pivot: Sized + core::ops::Mul<Output = Self> {
    #[inline(always)]
    fn tiny(self) -> bool {
        false
    }

    #[inline(always)]
    fn pivot_product(
        self,
        edge: Self,
        _unit: Self,
        _pivot: Self,
        _rhs: Self,
        _next: Self,
    ) -> (Self, Option<Self>) {
        (self * edge, None)
    }
}

impl Pivot for f32 {}
impl Pivot for f64 {}
impl Pivot for Complex<f32> {
    #[inline(always)]
    fn pivot_product(
        self,
        edge: Self,
        unit: Self,
        pivot: Self,
        rhs: Self,
        next: Self,
    ) -> (Self, Option<Self>) {
        let p = amplified_product(self, edge, unit, pivot, rhs);
        let corrected = if at_product_limit(p, rhs, next) {
            let widen = |z: Self| rc(f64::from(z.re), f64::from(z.im));
            wide_product::<true>(widen(self), widen(edge), widen(next)).map(|z| Self {
                re: z.re as f32,
                im: z.im as f32,
            })
        } else {
            None
        };
        (p, corrected)
    }
}

impl Pivot for Complex {
    #[inline(always)]
    fn tiny(self) -> bool {
        self.re.abs() < f64::MIN_POSITIVE
            && self.im.abs() < f64::MIN_POSITIVE
            && self.re != 0.0
            && self.im != 0.0
    }

    #[inline(always)]
    fn pivot_product(
        self,
        edge: Self,
        unit: Self,
        pivot: Self,
        rhs: Self,
        next: Self,
    ) -> (Self, Option<Self>) {
        let p = amplified_product(self, edge, unit, pivot, rhs);
        // A normal denominator near the quotient limit implies
        // |edge/pivot|_inf >= 2^1021. Allow three more exponent bits
        // for the reciprocal, rotation and final power-of-two divisor.
        // Neither NaNs nor tiny pivots use this short circuit.
        const LIMIT: f64 = f64::from_bits((1023 + 1018) << 52);
        let threshold = LIMIT * next.max_component().min(1.);
        if p.re.abs() < threshold
            && p.im.abs() < threshold
            && pivot.max_component() >= f64::MIN_POSITIVE
        {
            (p, None)
        } else {
            boundary_product(self, edge, unit, pivot, rhs, next)
        }
    }
}

/// The previous quotient can underflow before a large edge restores
/// it to normal range. Keep the original numerator through the adjacent
/// solve step. For a zero RHS the multiplication can precede division.
#[inline(always)]
fn amplified_product<T: PfScalar>(previous: T, edge: T, unit: T, pivot: T, rhs: T) -> T {
    let min_normal = T::Real::MIN_NORMAL.into();
    if !unit.is_zero()
        && previous.max_component() < min_normal
        && rhs.is_zero()
        && edge.max_component() > 1.
    {
        let numerator = unit * edge;
        if numerator.finite()
            && numerator.max_component() >= min_normal
            && pivot.finite()
            && !pivot.is_zero()
        {
            let restored = numerator / pivot;
            if restored.finite() {
                return restored;
            }
        }
    }
    previous * edge
}

#[inline(never)]
fn boundary_product(
    previous: Complex,
    edge: Complex,
    unit: Complex,
    pivot: Complex,
    rhs: Complex,
    next: Complex,
) -> (Complex, Option<Complex>) {
    // For a signed unit numerator, pivot / unit is exact. Carry
    // the *unrounded* divisor through the adjacent solve step.
    if !pivot.axial() && unit.axial() && unit.max_component() == 1. && previous.finite() {
        let d = if unit.im == 0. {
            rc(pivot.re * unit.re, pivot.im * unit.re)
        } else {
            rc(pivot.im * unit.im, -pivot.re * unit.im)
        };
        let combined = if rc_zero(rhs)
            && next.axial()
            && next.max_component() != 1.
            && d.max_component() >= f64::MIN_POSITIVE
        {
            binary_step(edge, next, d)
        } else {
            None
        };
        let product = if near_limit(edge, d) {
            let q = quotient(edge, d);
            // The corrected quotient establishes true overflow when
            // only a unit rotation remains. Replaying a *rounded*
            // reciprocal in this case could turn failure into success.
            // An ordinary product can overflow just one of its four
            // multiplications and must still be eligible for retry.
            if !q.finite() && rc_zero(rhs) && next.axial() && next.max_component() == 1. {
                return (q, Some(q / next));
            }
            q
        } else {
            previous * edge
        };
        return (product, combined);
    }
    let p = previous * edge;
    let corrected = if at_product_limit(p, rhs, next) {
        wide_product::<false>(previous, edge, next)
    } else {
        None
    };
    (p, corrected)
}

#[inline(always)]
fn power(x: f64) -> bool {
    product::split(x).0 == 0.5
}

/// Divide the edge by an axial power of two before taking the complex
/// quotient. Require an exact round trip of both lanes. This avoids a
/// rounded intermediate reciprocal and a spurious intermediate overflow.
#[inline(never)]
fn binary_step(edge: Complex, next: Complex, divisor: Complex) -> Option<Complex> {
    if !power(next.max_component()) {
        return None;
    }
    let q = if next.im == 0. {
        rc(edge.re / next.re, edge.im / next.re)
    } else {
        rc(edge.im / next.im, -edge.re / next.im)
    };
    if near_limit(q, divisor) && q * next == edge {
        Some(quotient(q, divisor))
    } else {
        None
    }
}

#[inline(always)]
pub(super) fn near_limit(a: Complex, b: Complex) -> bool {
    // The larger exponent can be found without comparing FP64 values.
    // Include subnormal divisors in the independent low-end test.
    let exponent = |x: f64| ((x.to_bits() >> 52) as i32) & 2047;
    let rank = |z: Complex| max(exponent(z.re), exponent(z.im));
    let cd = rank(b);
    let near = if cd == 0 {
        (f64::EPSILON * 0.25..=8.).contains(&a.max_component())
    } else {
        (1023..=1025).contains(&(rank(a) - cd))
    };
    near && !b.axial() && a.finite() && b.finite()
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

/// Exact component of A B + X Y. Reject a lost bit anywhere in
/// the residual, including the final correction. Separate arguments
/// avoid placing a variable-indexed array in CUDA local memory.
#[inline(never)]
fn exact_four(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> Option<f64> {
    let combine = |a, b| {
        let s = two_sum(a, b);
        (s.error == 0.).then_some(s.value)
    };
    let mut value = 0.;
    let mut tail = 0.;
    let mut add = |(u, v): (f64, f64)| {
        if u == 0. || v == 0. {
            return Some(());
        }
        let p = u * v;
        if !p.is_finite() || p == 0. {
            return None;
        }
        let error = fma(u, v, -p);
        // The bottom bit of a 106-bit product can fall below a
        // subnormal. Raising even the smallest nonzero rounded product
        // by 106 bits makes its residual representable. Reject a lost
        // bit instead of mistaking underflow for exact cancellation.
        if p.abs() < f64::MIN_POSITIVE * (1_u64 << (f64::MANTISSA_DIGITS + 1)) as f64 {
            const LIFT: f64 = (1_u128 << (2 * f64::MANTISSA_DIGITS)) as f64;
            if error * LIFT != fma(u * LIFT, v, -p * LIFT) {
                return None;
            }
        }
        let sum = two_sum(value, p);
        tail = combine(tail, error)?;
        tail = combine(tail, sum.error)?;
        value = sum.value;
        Some(())
    };
    add(a)?;
    add(b)?;
    add(c)?;
    add(d)?;
    combine(value, tail)
}

#[inline(always)]
pub(super) fn exact_pair(a: Complex, b: Complex, x: Complex, y: Complex) -> Option<Complex> {
    let re = exact_four((a.re, b.re), (-a.im, b.im), (x.re, y.re), (-x.im, y.im))?;
    let im = exact_four((a.re, b.im), (a.im, b.re), (x.re, y.im), (x.im, y.re))?;
    Some(rc(re, im))
}

#[inline(always)]
pub(super) fn exact_dot(a: Complex, b: Complex) -> Option<f64> {
    exact_four((a.re, b.re), (a.im, b.im), (0., 0.), (0., 0.))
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
fn sticky(v: f64, scale: f64) -> f64 {
    // The retained x,y are multiples of 2^-162. The threshold is a
    // multiple of 2^-376. Below 2^-384 only the sign can break a tie,
    // even if scaling the small numerator component rounds it to zero.
    if v != 0.0 {
        copysign((v * scale).abs().max(f64::from_bits((1023 - 384) << 52)), v)
    } else {
        v
    }
}

/// Exact comparison of a*x + b*y with (4 - 2^-52)*(x*x + y*y).
/// Accumulate six pairs of product and residual as a nonoverlapping
/// expansion. Only the largest nonzero component decides its sign.
#[inline(never)]
fn rounds_to_infinity(a: f64, b: f64, x: f64, y: f64, scale: f64) -> bool {
    // If one normalized component is below 2^-110, the other lies in
    // [1,2) in magnitude. Its product with (4 - 2^-52) differs from any
    // binary64 numerator by at least 2^-104, exceeding the dropped term.
    let significant = |v: f64| {
        if v.abs() < f64::from_bits((1023 - 110) << 52) {
            0.0
        } else {
            v
        }
    };
    let (x, y) = (significant(x), significant(y));
    reaches_limit::<6>([
        (sticky(a, scale), x),
        (sticky(b, scale), y),
        (-4. * x, x),
        (-4. * y, y),
        (f64::EPSILON * x, x),
        (f64::EPSILON * y, y),
    ])
}

/// Exact sign of up to six signed products, including a last-bit tie.
#[inline(never)]
fn reaches_limit<const N: usize>(terms: [(f64, f64); N]) -> bool {
    let mut expansion = [0.0; 12];
    for (i, (u, v)) in terms.into_iter().enumerate() {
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
fn component(a: f64, b: f64, x: f64, y: f64, norm: Sum, scale: f64) -> f64 {
    // Keep a small quotient component alive through the dot product
    // even when the other component is at the overflow midpoint.
    const PAD: f64 = f64::from_bits((1023 + 256) << 52);
    let sum = dot(a * (scale * PAD), b * (scale * PAD), x, y);
    let q = sum.value / norm.value;
    let corrected =
        q + (fma(-q, norm.value, sum.value) + (sum.error - q * norm.error)) / norm.value;
    if corrected.abs() == 4.0 * PAD || corrected.abs() == 4.0_f64.next_down() * PAD {
        let sign = copysign(1.0, corrected);
        let overflow = rounds_to_infinity(a * sign, b * sign, x, y, scale);
        copysign(if overflow { f64::INFINITY } else { f64::MAX }, corrected)
    } else {
        corrected * ((1.0 / f64::MIN_POSITIVE) / PAD)
    }
}

#[inline(never)]
pub(super) fn quotient(a: Complex, b: Complex) -> Complex {
    // near_limit bounds the biased exponent of the divisor by 1023.
    // Keep the original 2^1022 normalization for two subnormals.
    let exponent = b.max_component().to_bits() >> 52;
    let scale = f64::from_bits((1024 - exponent.max(1)) << 52);
    let normalize = scale / f64::MIN_POSITIVE;
    let x = b.re * normalize;
    let y = b.im * normalize;
    let norm = dot(x, y, x, y);
    rc(
        component(a.re, a.im, x, y, norm, scale),
        component(a.im, -a.re, x, y, norm, scale),
    )
}

/// Even if the *result* of multiplying complex numbers fits, an
/// individual real product can overflow. Also inspect the last binade
/// in case a rounded product has just missed true overflow.
#[inline(always)]
fn at_product_limit<T: PfScalar>(p: T, rhs: T, next: T) -> bool {
    let limit = f64::from_bits(((T::Real::MAX_EXPONENT + 1021) as u64) << 52);
    (!p.finite() || p.max_component() >= limit * next.max_component().min(1.))
        && rhs == T::ZERO
        && next.axial()
}

#[inline(never)]
fn wide_product<const SINGLE: bool>(p: Complex, q: Complex, t: Complex) -> Option<Complex> {
    if !power(t.max_component()) || !p.finite() || !q.finite() || p.axial() || q.axial() {
        return None;
    }
    let shift = product::split(t.max_component()).1 - 1;
    let re = product_component::<SINGLE>(p.re, -p.im, q.re, q.im, shift);
    let im = product_component::<SINGLE>(p.re, p.im, q.im, q.re, shift);
    Some(match t.quarter_turns() {
        0 => rc(re, im),
        1 => rc(im, -re),
        2 => rc(-re, -im),
        _ => rc(-im, re),
    })
}

/// (a*x+b*y) / 2^shift, with a separate scale for each component.
/// The two products of normalized nonzero lanes each carry at most
/// 106 bits. Beyond 128 bits of separation only the sign of the
/// smaller product can affect a rounding tie.
#[inline(never)]
fn product_component<const SINGLE: bool>(a: f64, b: f64, x: f64, y: f64, shift: i32) -> f64 {
    let (a, ea) = product::split(a);
    let (b, eb) = product::split(b);
    let (x, ex) = product::split(x);
    let (y, ey) = product::split(y);
    let e = max(ea + ex, eb + ey);
    let a = ldexp(a, max(-128, ea + ex - e));
    let b = ldexp(b, max(-128, eb + ey - e));
    let sum = dot(a, b, x, y);
    let e = e - shift;
    let value = ldexp(sum.value + sum.error, e);
    let (top, precision, largest) = if SINGLE {
        (f32::MAX_EXP, 24, f64::from(f32::MAX))
    } else {
        (f64::MAX_EXP, 53, f64::MAX)
    };
    if value.abs() < largest || e > top + 110 {
        return value;
    }
    let sign = copysign(1., value);
    let bound = ldexp(1., top - e);
    let overflow = reaches_limit::<4>([
        (a * sign, x),
        (b * sign, y),
        (-bound, 1.),
        (ldexp(bound, -precision - 1), 1.),
    ]);
    copysign(if overflow { f64::INFINITY } else { largest }, value)
}
