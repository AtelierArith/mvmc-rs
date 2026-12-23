//! A pivot product can leave binary64's range and return on a later
//! pivot (#1455, #1464). Only the multiplying lane carries the exponents.
//! The two components have independent scales, so a large real part
//! cannot erase a small imaginary part or vice versa.

use super::*;

#[derive(Clone, Copy, Default)]
pub(crate) struct PfScale {
    re: i32,
    im: i32,
}

pub(crate) trait PivotProduct: Sized + core::ops::Mul<Output = Self> {
    #[inline(always)]
    fn pf_product(self, pivot: Self, _scale: &mut PfScale, _last: bool) -> Self {
        self * pivot
    }
}

impl PivotProduct for f32 {}
impl PivotProduct for Complex<f32> {}

/// Decompose a finite component into a signed fraction and a power of two.
/// Normalize a subnormal once, avoiding a recursive frexp call on device.
#[inline(always)]
fn split(mut x: f64) -> (f64, i32) {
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
}

#[inline(always)]
unsafe fn edge<T: Copy>(a: *const T, n: i32, i: i32, j: i32) -> T {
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
