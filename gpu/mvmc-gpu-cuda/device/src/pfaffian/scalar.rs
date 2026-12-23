//! Scalar layouts and arithmetic shared by resident and batched factorizations.

use super::*;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// Adjacent real and imaginary components, as in the packed host arrays.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Complex<R = f64> {
    pub(crate) re: R,
    pub(crate) im: R,
}

impl<R: Add<Output = R>> Add for Complex<R> {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }
}

impl<R: Sub<Output = R>> Sub for Complex<R> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }
}

impl<R: Neg<Output = R>> Neg for Complex<R> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<R> Mul for Complex<R>
where
    R: Copy + Add<Output = R> + Sub<Output = R> + Mul<Output = R>,
{
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        // Each product is rounded before the final addition or subtraction.
        Self {
            re: self.re * b.re - self.im * b.im,
            im: self.re * b.im + self.im * b.re,
        }
    }
}

impl Div for Complex<f32> {
    type Output = Self;
    #[inline(always)]
    fn div(self, b: Self) -> Self {
        // Smith division for the single-precision batch.
        if b.re.abs() >= b.im.abs() {
            let r = b.im / b.re;
            let d = b.re + b.im * r;
            Self {
                re: (self.re + self.im * r) / d,
                im: (self.im - self.re * r) / d,
            }
        } else {
            let r = b.re / b.im;
            let d = b.re * r + b.im;
            Self {
                re: (self.re * r + self.im) / d,
                im: (self.im * r - self.re) / d,
            }
        }
    }
}

impl Div for Complex {
    type Output = Self;
    #[inline(always)]
    fn div(self, b: Self) -> Self {
        rc_div(self, b)
    }
}

#[inline(always)]
pub(crate) const fn rc(re: f64, im: f64) -> Complex {
    Complex { re, im }
}

#[inline(always)]
pub(crate) fn rc_add(a: Complex, b: Complex) -> Complex {
    a + b
}

#[inline(always)]
pub(crate) fn rc_sub(a: Complex, b: Complex) -> Complex {
    a - b
}

#[inline(always)]
pub(crate) fn rc_neg(a: Complex) -> Complex {
    -a
}

#[inline(always)]
pub(crate) fn rc_conj(a: Complex) -> Complex {
    rc(a.re, -a.im)
}

#[inline(always)]
pub(crate) fn rc_mul(a: Complex, b: Complex) -> Complex {
    a * b
}

#[inline(always)]
pub(crate) fn rc_scale(a: Complex, s: f64) -> Complex {
    rc(a.re * s, a.im * s)
}

// Each Smith term is bounded by an input component since |r| <= 1.
// A sum can overflow even for a representable quotient. Halve both sides
// only when that happens, preserving ordinary rounding (#1383).
#[inline(always)]
fn rc_smith_result(mut x: Complex, mut y: Complex, u: f64, v: f64) -> Complex {
    let mut re = x.re + y.re;
    let mut im = x.im - y.im;
    let mut d = u + v;
    if d.is_infinite() || re.is_infinite() || im.is_infinite() {
        x = rc_scale(x, 0.5);
        y = rc_scale(y, 0.5);
        re = x.re + y.re;
        im = x.im - y.im;
        d = u * 0.5 + v * 0.5;
    }
    rc(re / d, im / d)
}

#[inline(always)]
pub(crate) fn rc_div(a: Complex, b: Complex) -> Complex {
    if tiny::near_limit(a, b) {
        return tiny::quotient(a, b);
    }
    if b.re.abs() >= b.im.abs() {
        let r = b.im / b.re;
        rc_smith_result(a, rc_scale(rc(a.im, a.re), r), b.re, b.im * r)
    } else {
        let r = b.re / b.im;
        rc_smith_result(rc_scale(a, r), rc(a.im, a.re), b.re * r, b.im)
    }
}

#[inline(always)]
pub(crate) fn rc_abs1(a: Complex) -> f64 {
    a.re.abs() + a.im.abs()
}

#[inline(always)]
pub(crate) fn rc_abs(a: Complex) -> f64 {
    hypot(a.re, a.im)
}

#[inline(always)]
pub(crate) fn rc_finite(a: Complex) -> bool {
    a.re.is_finite() && a.im.is_finite()
}

#[inline(always)]
pub(crate) fn rc_zero(a: Complex) -> bool {
    a.re == 0.0 && a.im == 0.0
}

/// Cached log(|ip| + 1e-100). If a finite pair's norm overflows, the
/// additive floor is below one ulp and halving makes the norm representable.
#[inline(always)]
pub(crate) fn rc_log_ip(ip: Complex) -> f64 {
    let magnitude = rc_abs(ip);
    if magnitude.is_infinite() && rc_finite(ip) {
        log(rc_abs(rc_scale(ip, 0.5))) + log(2.0)
    } else {
        log(magnitude + 1e-100)
    }
}

/// Fixed-order sum with the result broadcast to the entire warp.
#[inline(always)]
pub(crate) unsafe fn rc_warp_sum(mut x: Complex) -> Complex {
    for lane in 0..5 {
        let d = 16 >> lane;
        x.re += shfl_down(x.re, d);
        x.im += shfl_down(x.im, d);
    }
    rc(shfl(x.re, 0), shfl(x.im, 0))
}

/// Keep the pivot scores in the input precision, including in shared memory.
pub(crate) trait PfReal: Copy + PartialOrd + Into<f64> {
    const ZERO: Self;
    const BELOW: Self;
    const INFINITY: Self;
    const MIN_NORMAL: Self;
    const MAX_EXPONENT: i32;
    fn nan(self) -> bool;
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum IsolatedRange {
    #[default]
    Unresolved,
    Overflow,
    Singular,
}

pub(crate) trait PfScalar:
    Copy
    + PartialEq
    + Pivot
    + PivotProduct
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    type Real: PfReal;
    const ZERO: Self;
    const ONE: Self;
    fn from_real(value: f64) -> Self;
    fn wide(self) -> Complex;
    fn score(self) -> Self::Real;
    fn max_component(self) -> f64;
    #[inline(always)]
    fn min_nonzero_component(self) -> f64 {
        self.max_component()
    }
    fn nonzero_below(self, limit: f64) -> bool;
    fn axial(self) -> bool;
    fn quarter_turns(self) -> i32;
    fn from_axis(value: f64, imaginary: bool) -> Self;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == Self::ZERO
    }
    #[inline(always)]
    fn binary_axis(self) -> bool {
        let k = self.max_component();
        self.axial()
            && k.is_finite()
            && k >= ldexp(1., 2 - Self::Real::MAX_EXPONENT)
            && k.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - 1
    }
    #[inline(always)]
    fn product_in_range(self, term: Self) -> bool {
        self.axial()
            || (term.finite()
                && !term.axial()
                && !term.nonzero_below(ldexp(1., 2 - Self::Real::MAX_EXPONENT)))
    }
    #[inline(always)]
    fn isolated_pair(x: Self, y: Self, z: Self, w: Self) -> Option<Complex> {
        tiny::exact_pair(x.wide(), y.wide(), z.wide(), w.wide())
    }

    #[inline(always)]
    fn isolated_range(self, _x: Self, _y: Self, _z: Self, _w: Self) -> IsolatedRange {
        IsolatedRange::Unresolved
    }

    #[inline(always)]
    fn isolated_ratio(self, _pivot: Self, _binary: bool) -> Option<Self> {
        None
    }
    #[inline(always)]
    fn reflected_update(self, _x: Self, _y: Self, _pivot: Self) -> Option<Self> {
        None
    }
    fn lost_component(self, scaled: Self) -> bool;
    fn clear_residue(self) -> Self;
    fn finite(self) -> bool;
}

macro_rules! scalar_types {
    ($real:ty) => {
        impl PfReal for $real {
            const ZERO: Self = 0.0;
            const BELOW: Self = -1.0;
            const INFINITY: Self = Self::INFINITY;
            const MIN_NORMAL: Self = Self::MIN_POSITIVE;
            const MAX_EXPONENT: i32 = Self::MAX_EXP;
            #[inline(always)]
            fn nan(self) -> bool {
                self.is_nan()
            }
        }
        impl PfScalar for $real {
            type Real = $real;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            #[inline(always)]
            fn wide(self) -> Complex {
                rc(self as f64, 0.)
            }
            #[inline(always)]
            fn from_real(value: f64) -> Self {
                value as $real
            }
            #[inline(always)]
            fn score(self) -> Self::Real {
                self.abs()
            }
            #[inline(always)]
            fn max_component(self) -> f64 {
                self.abs() as f64
            }
            #[inline(always)]
            fn nonzero_below(self, limit: f64) -> bool {
                self != 0.0 && self.max_component() < limit
            }
            #[inline(always)]
            fn axial(self) -> bool {
                true
            }
            #[inline(always)]
            fn quarter_turns(self) -> i32 {
                if self < 0.0 {
                    2
                } else {
                    0
                }
            }
            #[inline(always)]
            fn from_axis(value: f64, _imaginary: bool) -> Self {
                value as $real
            }
            #[inline(always)]
            fn lost_component(self, scaled: Self) -> bool {
                self != 0.0 && scaled == 0.0
            }
            #[inline(always)]
            fn clear_residue(self) -> Self {
                if self == 0.0 {
                    self
                } else {
                    0.0
                }
            }
            #[inline(always)]
            fn finite(self) -> bool {
                self.is_finite()
            }
        }
        impl Complex<$real> {
            // At this magnitude even the last bit of the product can be
            // represented by the residual. Smaller nonzero products need
            // a separate underflow proof and stay on the ordinary path.
            #[inline(always)]
            fn exact_product(a: $real, b: $real, rounded: $real) -> bool {
                let digits = <$real>::MANTISSA_DIGITS;
                a == 0.
                    || b == 0.
                    || (rounded.abs() >= <$real>::MIN_POSITIVE * (1_u64 << (digits + 1)) as $real
                        && core::intrinsics::fma(a, b, -rounded) == 0.)
            }

            #[inline(always)]
            fn exact_sum(a: $real, b: $real, expected: $real) -> bool {
                // FastTwoSum with the larger operand first.
                let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
                a + b == expected && expected - large == small
            }

            #[inline(always)]
            fn normal_norm(self) -> bool {
                (self.re * self.re + self.im * self.im).is_normal()
            }

            // The caller has proved a binary scale or a zero remainder.
            #[inline(always)]
            fn exact_shift(self, z: Self) -> Option<Self> {
                let (s, w) = if self.im == 0.0 {
                    (self.re, z)
                } else {
                    (
                        self.im,
                        Self {
                            re: -z.im,
                            im: z.re,
                        },
                    )
                };
                let r = Self {
                    re: w.re * s,
                    im: w.im * s,
                };
                (Self::exact_product(w.re, s, r.re) && Self::exact_product(w.im, s, r.im))
                    .then_some(r)
            }

            #[inline(always)]
            fn binary_remainder(self, other: Self) -> Option<Self> {
                let d = self + other;
                ((d.is_zero() || d.binary_axis())
                    && Self::exact_sum(self.re, other.re, d.re)
                    && Self::exact_sum(self.im, other.im, d.im))
                .then_some(d)
            }

            #[inline(always)]
            fn complex_ratio(self, p: Self, norm: $real) -> Option<Self> {
                // Projection is just a guess. Prove p*q = self in real
                // arithmetic, not just after rounding the complex product.
                let q = Self {
                    re: (self.re * p.re + self.im * p.im) / norm,
                    im: (self.im * p.re - self.re * p.im) / norm,
                };
                if !q.re.is_normal() || !q.im.is_normal() {
                    return None;
                }
                let [rr, ii, ri, ir] = [p.re * q.re, p.im * q.im, p.re * q.im, p.im * q.re];
                (Self::exact_sum(rr, -ii, self.re)
                    && Self::exact_sum(ri, ir, self.im)
                    && Self::exact_product(p.re, q.re, rr)
                    && Self::exact_product(p.im, q.im, ii)
                    && Self::exact_product(p.re, q.im, ri)
                    && Self::exact_product(p.im, q.re, ir))
                .then_some(q)
            }
        }
        impl PfScalar for Complex<$real> {
            type Real = $real;
            const ZERO: Self = Self { re: 0.0, im: 0.0 };
            const ONE: Self = Self { re: 1.0, im: 0.0 };
            #[inline(always)]
            fn wide(self) -> Complex {
                rc(self.re as f64, self.im as f64)
            }
            #[inline(always)]
            fn from_real(value: f64) -> Self {
                Self {
                    re: value as $real,
                    im: 0.0,
                }
            }
            #[inline(always)]
            fn score(self) -> Self::Real {
                self.re.abs() + self.im.abs()
            }
            #[inline(always)]
            fn is_zero(self) -> bool {
                // Ignore only the sign bits. Preserve subnormals and NaNs
                // while keeping the inner update off the FP64 compare units.
                (self.re.to_bits() | self.im.to_bits()) << 1 == 0
            }
            // Each quartet cofactor is an opposite edge, up to
            // sign. A rounded subnormal pivot can hide true overflow.
            // Use the exact original numerator before choosing a solve.
            #[inline(never)]
            fn isolated_range(self, x: Self, y: Self, z: Self, w: Self) -> IsolatedRange {
                let wide = Self::wide;
                let Some(pf) = Self::isolated_pair(x, y, z, w) else {
                    return IsolatedRange::Unresolved;
                };
                if pf.is_zero() {
                    return IsolatedRange::Singular;
                }
                let over = |v: Self| {
                    if v.max_component() * (<$real>::MIN_POSITIVE as f64) < pf.max_component() {
                        return false;
                    }
                    let q = wide(v) / pf;
                    !(q.re as $real).is_finite() || !(q.im as $real).is_finite()
                };
                if over(self) || over(x) || over(y) || over(z) || over(w) {
                    IsolatedRange::Overflow
                } else {
                    IsolatedRange::Unresolved
                }
            }

            #[inline(always)]
            fn isolated_ratio(self, pivot: Self, binary: bool) -> Option<Self> {
                // The projected ratio is only a candidate. Both original
                // lanes must match exactly. Leave extreme pivots on the
                // scaled path. See pfapack::ltl::IsolatedRank2.
                let num = self.re.abs().max(self.im.abs());
                let norm = pivot.re * pivot.re + pivot.im * pivot.im;
                if !num.is_normal() || !norm.is_normal() {
                    return None;
                }
                let scale = num / pivot.re.abs().max(pivot.im.abs());
                if !scale.is_normal() {
                    return None;
                }
                let q = Self {
                    re: pivot.re * scale,
                    im: pivot.im * scale,
                };
                let rotated = Self {
                    re: -q.im,
                    im: q.re,
                };
                let axis = if self == q {
                    Self::from_real(scale as f64)
                } else if self == -q {
                    Self::from_real(-scale as f64)
                } else if self == rotated {
                    Self::from_axis(scale as f64, true)
                } else if self == -rotated {
                    Self::from_axis(-scale as f64, true)
                } else if binary {
                    // The remaining factor is a binary shift and rotation.
                    return self.complex_ratio(pivot, norm);
                } else {
                    return None;
                };
                // Require a reversible binary shift or a vanishing fused
                // residual where the least possible bit stays in range.
                let digits = <$real>::MANTISSA_DIGITS;
                if scale.to_bits().trailing_zeros() >= digits - 1 {
                    let reversible =
                        scale >= 1. || (q.re / scale == pivot.re && q.im / scale == pivot.im);
                    return reversible.then_some(axis);
                }
                (Self::exact_product(pivot.re, scale, q.re)
                    && Self::exact_product(pivot.im, scale, q.im))
                .then_some(axis)
            }
            // Reversal can put the exact ratio on the other side of the
            // isolated update C + X Y/P. As in pfapack::ltl::ratios,
            // certify the small remainder before the only rounded divide.
            #[inline(never)]
            fn reflected_update(self, x: Self, y: Self, p: Self) -> Option<Self> {
                if !self.finite() || !x.finite() || !y.finite() || !p.finite() || p.is_zero() {
                    return None;
                }
                // A permutation or a one-ULP change of an axial factor
                // can defeat both ratio proofs. If C P + X Y is exact,
                // divide it directly. This path never squares the pivot.
                let widen = Self::wide;
                if let Some(v) = tiny::exact_pair(widen(self), widen(p), widen(x), widen(y)) {
                    let z = Self {
                        re: v.re as $real,
                        im: v.im as $real,
                    };
                    if widen(z) == v {
                        if z.is_zero() {
                            return Some(z);
                        }
                        let value = z / p;
                        // A subnormal quotient can still have a finite
                        // reciprocal. The unrounded cofactor test handles
                        // the upper limit independently of this rounding.
                        if value.finite() && !value.is_zero() {
                            return Some(value);
                        }
                    }
                }
                if !self.normal_norm() || !x.normal_norm() || !y.normal_norm() || !p.normal_norm() {
                    return None;
                }
                let (num, den) = if x.binary_axis() {
                    // Q = Y/C gives C (P + X Q)/P.
                    let q = y.isolated_ratio(self, true)?;
                    let d = p.binary_remainder(x.exact_shift(q)?)?;
                    (d.exact_shift(self)?, p)
                } else if self.binary_axis() {
                    // Q = P/Y gives (C Q + X)/Q.
                    let q = p.isolated_ratio(y, true)?;
                    if !q.normal_norm() {
                        return None;
                    }
                    (self.exact_shift(q)?.binary_remainder(x)?, q)
                } else {
                    return None;
                };
                if num.is_zero() {
                    return Some(<Self as PfScalar>::ZERO);
                }
                if !num.normal_norm() {
                    return None;
                }
                let value = num / den;
                value.normal_norm().then_some(value)
            }
            #[inline(always)]
            fn max_component(self) -> f64 {
                self.re.abs().max(self.im.abs()) as f64
            }
            #[inline(always)]
            fn min_nonzero_component(self) -> f64 {
                if self.axial() {
                    self.max_component()
                } else {
                    self.re.abs().min(self.im.abs()) as f64
                }
            }
            #[inline(always)]
            fn nonzero_below(self, limit: f64) -> bool {
                self.re.nonzero_below(limit) || self.im.nonzero_below(limit)
            }
            #[inline(always)]
            fn axial(self) -> bool {
                self.re == 0.0 || self.im == 0.0
            }
            #[inline(always)]
            fn quarter_turns(self) -> i32 {
                if self.re == 0.0 {
                    1 + self.im.quarter_turns()
                } else {
                    self.re.quarter_turns()
                }
            }
            #[inline(always)]
            fn from_axis(value: f64, imaginary: bool) -> Self {
                if imaginary {
                    Self {
                        re: 0.0,
                        im: value as $real,
                    }
                } else {
                    Self::from_real(value)
                }
            }
            #[inline(always)]
            fn lost_component(self, scaled: Self) -> bool {
                self.re.lost_component(scaled.re) || self.im.lost_component(scaled.im)
            }
            #[inline(always)]
            fn clear_residue(self) -> Self {
                Self {
                    re: self.re.clear_residue(),
                    im: self.im.clear_residue(),
                }
            }
            #[inline(always)]
            fn finite(self) -> bool {
                self.re.is_finite() & self.im.is_finite()
            }
        }
    };
}
scalar_types!(f32);
scalar_types!(f64);

/// The samplers and paired panel solve use double precision.
pub(crate) trait ResidentScalar: PfScalar<Real = f64> {
    const NAN: Self;
    const COMPLEX: bool;
    fn half(self) -> Self;
    fn skew_inverse(self, transpose: Self) -> Self;
    unsafe fn phase(self, log_scale: *mut f64) -> Self;
}

/// The components are finite. When only their difference overflows,
/// halve each input before subtracting (opposite values of 2^1023).
#[inline(always)]
fn skew_component(x: f64, y: f64) -> f64 {
    let d = x - y;
    if d.is_infinite() {
        -(x * 0.5 - y * 0.5)
    } else {
        -(d * 0.5)
    }
}

impl ResidentScalar for f64 {
    const NAN: Self = f64::NAN;
    const COMPLEX: bool = false;
    #[inline(always)]
    fn half(self) -> Self {
        0.5 * self
    }
    #[inline(always)]
    fn skew_inverse(self, transpose: Self) -> Self {
        skew_component(self, transpose)
    }
    #[inline(always)]
    unsafe fn phase(self, _: *mut f64) -> Self {
        self
    }
}

impl ResidentScalar for Complex {
    const NAN: Self = rc(f64::NAN, f64::NAN);
    const COMPLEX: bool = true;
    #[inline(always)]
    fn half(self) -> Self {
        rc_scale(self, 0.5)
    }
    #[inline(always)]
    fn skew_inverse(self, transpose: Self) -> Self {
        rc(
            skew_component(self.re, transpose.re),
            skew_component(self.im, transpose.im),
        )
    }

    #[inline(always)]
    unsafe fn phase(mut self, log_scale: *mut f64) -> Self {
        // A finite pivot can have an unrepresentable norm (#1391). Halve
        // both components and restore the factor in log space.
        let mut a = rc_abs(self);
        if a.is_infinite() && rc_finite(self) {
            self = self.half();
            a = rc_abs(self);
            *log_scale += log(a) + log(2.0);
        } else {
            *log_scale += log(a);
        }
        rc(self.re / a, self.im / a)
    }
}
