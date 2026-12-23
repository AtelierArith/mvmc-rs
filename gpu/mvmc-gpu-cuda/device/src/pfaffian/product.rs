//! A pivot product can leave binary64's range and return on a later
//! pivot (#1455, #1464). A tridiagonal solve can likewise magnify the
//! low bits of a product through a later division (#1467). The two
//! components carry independent exponents so a large real part cannot
//! erase a small imaginary part or vice versa.

use super::*;

#[derive(Clone, Copy, Default)]
pub(crate) struct PfScale {
    re: i32,
    im: i32,
}

pub(crate) trait PivotProduct:
    Sized + core::ops::Mul<Output = Self> + core::ops::Div<Output = Self>
{
    #[inline(always)]
    fn pf_product(self, pivot: Self, _scale: &mut PfScale, _last: bool) -> Self {
        self * pivot
    }

    /// Divide a tridiagonal solve numerator, keeping the original operands
    /// available when a small divisor would magnify lost product bits.
    #[inline(always)]
    fn inverse_step(self, _rhs: Self, _previous: Self, _edge: Self, divisor: Self) -> Self {
        self / divisor
    }
}

// A reversible shift may still shrink an intermediate product
// of binary32 pivots. Reuse the binary64 exponent accumulator when
// the prefix leaves the normal range.
impl PivotProduct for f32 {
    #[inline(always)]
    fn pf_product(self, pivot: Self, scale: &mut PfScale, last: bool) -> Self {
        let z = self * pivot;
        if (scale.re == 0 && (last || z.is_normal())) || !self.is_finite() || !pivot.is_finite() {
            return z;
        }
        let p = recover_real(self.into(), pivot.into(), scale.re, last);
        scale.re = p.exponent;
        p.value as f32
    }
    #[inline(always)]
    fn inverse_step(self, rhs: Self, x: Self, y: Self, d: Self) -> Self {
        if self.abs() < f32::MIN_POSITIVE && d != 0. && d.abs() < 1. && small_product(x, y) {
            // The binary64 range contains every product of two finite
            // binary32 operands and the result of the following division.
            ((f64::from(rhs) + f64::from(x) * f64::from(y)) / f64::from(d)) as f32
        } else {
            self / d
        }
    }
}

#[inline(always)]
fn small_product(x: f32, y: f32) -> bool {
    x != 0. && y != 0. && (x * y).abs() < f32::MIN_POSITIVE
}

impl PivotProduct for Complex<f32> {
    #[inline(always)]
    fn pf_product(self, y: Self, scale: &mut PfScale, last: bool) -> Self {
        let z = self * y;
        if (scale.re == 0
            && scale.im == 0
            && z.finite()
            && (z.re.is_normal() || (self.re == 0. && y.im == 0.) || (self.im == 0. && y.re == 0.))
            && (z.im.is_normal() || (self.im == 0. && y.im == 0.) || (self.re == 0. && y.re == 0.)))
            || !self.finite()
            || !y.finite()
        {
            return z;
        }
        let a = component(
            self.re.into(),
            y.re.into(),
            -f64::from(self.im),
            y.im.into(),
            *scale,
            last,
        );
        let b = component(
            self.re.into(),
            y.im.into(),
            self.im.into(),
            y.re.into(),
            *scale,
            last,
        );
        scale.re = a.exponent;
        scale.im = b.exponent;
        Self {
            re: a.value as f32,
            im: b.value as f32,
        }
    }

    #[inline(always)]
    fn inverse_step(self, rhs: Self, x: Self, y: Self, d: Self) -> Self {
        let re = self.re.abs() < f32::MIN_POSITIVE
            && (small_product(x.re, y.re) || small_product(x.im, y.im));
        let im = self.im.abs() < f32::MIN_POSITIVE
            && (small_product(x.re, y.im) || small_product(x.im, y.re));
        let ordinary = self / d;
        let wide = |v: Self| rc(v.re.into(), v.im.into());
        if (re || im) && d.max_component() < 1. && !d.is_zero() && self.finite() {
            let q = wide(rhs) + wide(x) * wide(y);
            let num = rc(
                if re { q.re } else { self.re.into() },
                if im { q.im } else { self.im.into() },
            );
            let z = num / wide(d);
            Self {
                re: if (re && d.re != 0.) || (im && d.im != 0.) {
                    z.re as f32
                } else {
                    ordinary.re
                },
                im: if (re && d.im != 0.) || (im && d.re != 0.) {
                    z.im as f32
                } else {
                    ordinary.im
                },
            }
        } else if !ordinary.finite() && self.finite() && d.finite() && !d.is_zero() {
            // A Smith numerator may overflow before the denominator
            // reduces it. A true overflow survives the final conversion.
            let value = wide(self) / wide(d);
            Self {
                re: value.re as f32,
                im: value.im as f32,
            }
        } else {
            ordinary
        }
    }
}

/// Decompose a finite component into a signed fraction and a power of two.
/// Normalize a subnormal once, avoiding a recursive frexp call on device.
#[inline(always)]
pub(super) fn split(mut x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (x, 0);
    }
    let mut adjustment = 0;
    if x.abs() < f64::MIN_POSITIVE {
        x *= 18_014_398_509_481_984.0; // 2^54
        adjustment = -54;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1022 + adjustment;
    let fraction = (bits & !(0x7ff << 52)) | (1022 << 52);
    (f64::from_bits(fraction), exponent)
}

#[derive(Clone, Copy)]
struct Term {
    value: f64,
    exponent: i32,
}

#[inline(always)]
fn term(x: f64, y: f64, scale: i32) -> Term {
    let (mx, ex) = split(x);
    let (my, ey) = split(y);
    Term {
        value: mx * my,
        exponent: scale + ex + ey,
    }
}

// Keep normalization and ldexp out of the ordinary pivot loop. Inlining
// them makes ptxas spill registers in the 256-thread FP64 kernel on sm_86.
#[inline(never)]
fn recover_real(x: f64, y: f64, scale: i32, last: bool) -> Term {
    let mut p = term(x, y, scale);
    if last {
        p.value = ldexp(p.value, p.exponent);
    }
    p
}

impl PivotProduct for f64 {
    #[inline(always)]
    fn pf_product(self, pivot: Self, scale: &mut PfScale, last: bool) -> Self {
        let product = self * pivot;
        if scale.re == 0 && (last || product.is_normal()) {
            return product;
        }
        if !self.is_finite() || !pivot.is_finite() {
            return product;
        }
        let p = recover_real(self, pivot, scale.re, last);
        scale.re = p.exponent;
        p.value
    }

    #[inline(always)]
    fn inverse_step(self, rhs: Self, previous: Self, edge: Self, divisor: Self) -> Self {
        if self.abs() < f64::MIN_POSITIVE
            && divisor.abs() < 1.0
            && divisor != 0.0
            && tiny_product(previous, edge)
        {
            // Both nonzero multiplicands are smaller than 2^53. The unrounded
            // numerator fits after a common shift, even with a nonzero RHS.
            // Below 2^-512 we can also normalize two minimum subnormals.
            let shift = if divisor.abs() < ldexp(1.0, -512) {
                767
            } else {
                511
            };
            let s = ldexp(1.0, shift);
            ((rhs * s) * s + (previous * s) * (edge * s)) / ((divisor * s) * s)
        } else {
            self / divisor
        }
    }
}

#[inline(always)]
fn tiny_product(x: f64, y: f64) -> bool {
    x != 0.0 && y != 0.0 && (x * y).abs() < f64::MIN_POSITIVE
}

/// Align two separately rounded products for a single component. A zero
/// has no exponent and cannot shift a nonzero term out of range.
#[inline(always)]
fn sum(a: Term, b: Term, last: bool) -> Term {
    let exponent = if a.value == 0.0 {
        b.exponent
    } else if b.value == 0.0 {
        a.exponent
    } else {
        max(a.exponent, b.exponent)
    };
    let value = ldexp(a.value, a.exponent - exponent) + ldexp(b.value, b.exponent - exponent);
    let exponent = if value == 0.0 { 0 } else { exponent };
    Term {
        value: if last { ldexp(value, exponent) } else { value },
        exponent,
    }
}

// Keep the range repair off the common path. The two terms share no
// temporaries across real and imaginary component evaluation.
#[inline(never)]
fn component(x: f64, y: f64, z: f64, w: f64, scale: PfScale, last: bool) -> Term {
    sum(term(x, y, scale.re), term(z, w, scale.im), last)
}

impl PivotProduct for Complex {
    #[inline(always)]
    fn pf_product(self, y: Self, scale: &mut PfScale, last: bool) -> Self {
        let x = self;
        if scale.re == 0 && scale.im == 0 {
            let product = x * y;
            // A zero from two axial pivots can be proved exact. Otherwise
            // even a nonzero subnormal prefix must retain its low bits.
            let exact_re = (x.re == 0.0 && y.im == 0.0) || (x.im == 0.0 && y.re == 0.0);
            let exact_im = (x.re == 0.0 && y.re == 0.0) || (x.im == 0.0 && y.im == 0.0);
            if product.finite()
                && (product.re.abs() >= f64::MIN_POSITIVE || exact_re)
                && (product.im.abs() >= f64::MIN_POSITIVE || exact_im)
            {
                return product;
            }
        }
        if !x.finite() || !y.finite() {
            return x * y;
        }
        let re = component(x.re, y.re, -x.im, y.im, *scale, last);
        let im = component(x.re, y.im, x.im, y.re, *scale, last);
        scale.re = re.exponent;
        scale.im = im.exponent;
        rc(re.value, im.value)
    }

    #[inline(always)]
    fn inverse_step(self, rhs: Self, x: Self, y: Self, divisor: Self) -> Self {
        // A normal imaginary part cannot certify the real part, or vice
        // versa. In particular 3 * 2^-1075 rounds to 4 * 2^-1075 even
        // when the other component of the same product is normal (#1467).
        let re = self.re.abs() < f64::MIN_POSITIVE
            && (tiny_product(x.re, y.re) || tiny_product(x.im, y.im));
        let im = self.im.abs() < f64::MIN_POSITIVE
            && (tiny_product(x.re, y.im) || tiny_product(x.im, y.re));
        if (re || im) && divisor.max_component() < 1.0 && !rc_zero(divisor) && self.finite() {
            recover_step(self, rhs, x, y, divisor, re, im)
        } else {
            self / divisor
        }
    }
}

/// Re-evaluate just one component of rhs + x*y. If it was already exact,
/// retain the ordinary numerator and the original Smith division.
#[inline(always)]
fn restore_lane(
    lost: bool,
    value: f64,
    rhs: f64,
    (a, b): (f64, f64),
    (c, d): (f64, f64),
) -> (Term, bool) {
    if lost {
        let product = component(a, b, c, d, PfScale::default(), false);
        let corrected = sum(term(rhs, 1.0, 0), product, false);
        if ldexp(value, -corrected.exponent) != corrected.value {
            return (corrected, true);
        }
    }
    (Term { value, exponent: 0 }, false)
}

/// Divide by d using the independently scaled numerator and |d|^2.
/// Retain the Smith result for any unaffected component.
#[inline(never)]
fn recover_step(
    numerator: Complex,
    rhs: Complex,
    x: Complex,
    y: Complex,
    d: Complex,
    re: bool,
    im: bool,
) -> Complex {
    let ordinary = numerator / d;
    let (r, changed_re) = restore_lane(re, numerator.re, rhs.re, (x.re, y.re), (-x.im, y.im));
    let (i, changed_im) = restore_lane(im, numerator.im, rhs.im, (x.re, y.im), (x.im, y.re));
    let norm = component(d.re, d.re, d.im, d.im, PfScale::default(), false);
    let scale = PfScale {
        re: r.exponent,
        im: i.exponent,
    };
    let lane = |u, v, unchanged| {
        if (!changed_re || u == 0.0) && (!changed_im || v == 0.0) {
            unchanged
        } else {
            let n = component(r.value, u, i.value, v, scale, false);
            ldexp(n.value / norm.value, n.exponent - norm.exponent)
        }
    };
    rc(
        lane(d.re, d.im, ordinary.re),
        lane(-d.im, d.re, ordinary.im),
    )
}

#[inline(always)]
pub(super) unsafe fn edge<T: Copy>(a: *const T, n: i32, i: i32, j: i32) -> T {
    *a.at(min(i, j) + max(i, j) * n)
}

/// A true Pfaffian of 2^1024 can round down to a finite value during
/// elimination (#1451). A single neighbor forces a pair in every perfect
/// matching. If this exhausts the graph and all chosen entries are axial,
/// summing the exponents gives a lower bound on one component.
///
/// With EXACT, also certify the finite side of this boundary when at most
/// one edge has a nontrivial significand. Write the answer to the start
/// of the same scratch after the last use of the degree counts.
#[inline(never)]
unsafe fn forced_product<T: PfScalar, const EXACT: bool>(
    a: *const T,
    n: i32,
    degree: *mut i32,
    answer: *mut T,
) -> bool {
    for i in 0..n {
        *degree.at(i) = 0;
    }
    for j in 1..n {
        for i in 0..j {
            let x = *a.at(i + j * n);
            // A resident solve also reads the lower triangle. An exact
            // result must not hide a nonfinite pivot there.
            if !x.finite() || (EXACT && !(*a.at(j + i * n)).finite()) {
                return false;
            }
            if x.max_component() != 0.0 {
                *degree.at(i) += 1;
                *degree.at(j) += 1;
            }
        }
    }
    let mut exponent = 0;
    let mut fraction = 0.5;
    let mut phase = 0;
    for _ in 0..n / 2 {
        let mut i = 0;
        while i < n && *degree.at(i) != 1 {
            i += 1;
        }
        if i == n {
            return false;
        }
        let mut j = 0;
        while j < n && (j == i || *degree.at(j) == 0 || edge(a, n, i, j).max_component() == 0.0) {
            j += 1;
        }
        if j == n {
            return false;
        }
        let x = edge(a, n, i, j);
        let magnitude = x.max_component();
        if !x.axial() || magnitude < f64::MIN_POSITIVE {
            return false;
        }
        let (m, e) = split(magnitude);
        exponent += e - 1;
        if EXACT {
            if m != 0.5 {
                fraction = if fraction == 0.5 { m } else { 0.0 };
            }
            phase += x.quarter_turns();
        }
        *degree.at(i) = 0;
        *degree.at(j) = 0;
        for k in 0..n {
            if *degree.at(k) == 0 {
                continue;
            }
            // Crossing a still active index in the matching reverses sign.
            if EXACT && k > min(i, j) && k < max(i, j) {
                phase += 2;
            }
            if edge(a, n, j, k).max_component() != 0.0 {
                *degree.at(k) -= 1;
            }
        }
    }
    if EXACT && fraction != 0.0 && exponent == f64::MAX_EXP - 1 {
        let v = ldexp(
            if phase & 2 != 0 { -fraction } else { fraction },
            f64::MAX_EXP,
        );
        *answer = T::from_axis(v, phase & 1 != 0);
        return true;
    }
    if exponent >= f64::MAX_EXP {
        if EXACT {
            *answer = T::from_real(f64::NAN);
        }
        return true;
    }
    false
}

/// The batched fallback borrows the inverse permutation before it is
/// initialized. Only the upper triangle is guaranteed available.
#[inline(always)]
pub(super) unsafe fn forced_overflow<T: PfScalar>(a: *const T, n: i32, degree: *mut i32) -> bool {
    forced_product::<T, false>(a, n, degree, core::ptr::null_mut())
}

#[inline(never)]
unsafe fn certify<T: ResidentScalar>(a: *const T, n: i32, u: *mut T) -> bool {
    if n < 4 {
        return false;
    }
    let mut singleton = false;
    for i in block_range(0, n) {
        let mut degree = 0;
        for j in 0..n {
            if i != j && edge(a, n, i, j).max_component() != 0.0 {
                degree += 1;
                if degree == 2 {
                    break;
                }
            }
        }
        singleton |= degree == 1;
    }
    if !sync_or(singleton) {
        return false;
    }
    // n/2 forced pairs can reach exponent 1023 only if some entry has
    // exponent at least ceil(2046/n). SAFETY: n >= 4 here.
    let side = unsafe { core::num::NonZeroU32::new_unchecked(n as u32) };
    let bound = ldexp(1.0, ((2046 + n - 1) as u32 / side) as i32);
    let mut large = false;
    for i in block_range(n, n * n) {
        large |= (*a.at(i)).max_component() >= bound;
    }
    if !sync_or(large) {
        return false;
    }
    // The non-factorizing solve supplies n unused, double-aligned
    // scalars here. The degree counts fit within the first 4n bytes.
    let known = tid() == 0 && forced_product::<T, true>(a, n, u.cast(), u);
    sync_or(known)
}

#[inline(always)]
pub(super) unsafe fn extreme<T: ResidentScalar>(a: *const T, n: i32, u: *mut T) -> Option<T> {
    if !certify(a, n, u) {
        return None;
    }
    let result = *u;
    sync();
    Some(result)
}
