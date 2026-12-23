//! Carry exceptional exponents in paired and tridiagonal products (#1462, #1514).
//! The ordinary product, sign and ordering belong to the calling solver.

use super::ScaleScalar;

#[derive(Clone, Copy, Default)]
pub(crate) struct PivotScale {
    re: i64,
    im: i64,
}

// A zero lane is safe if both contributing terms are structurally zero.
// In particular an all-real complex solve stays on the ordinary path.
#[inline]
fn ordinary<T: ScaleScalar>(x: T, y: T, product: T) -> bool {
    let [a, b] = x.scale_components();
    let [c, d] = y.scale_components();
    let [re, im] = product.scale_components();
    (re.is_normal() || (a == 0. || c == 0.) && (b == 0. || d == 0.))
        && (im.is_normal() || (a == 0. || d == 0.) && (b == 0. || c == 0.))
}

impl PivotScale {
    #[inline]
    pub(crate) fn multiply<T: ScaleScalar + std::ops::MulAssign>(
        &mut self,
        x: T,
        y: T,
        last: bool,
    ) -> T {
        let mut product = x;
        product *= y;
        if self.re == 0 && self.im == 0 && ordinary(x, y, product) {
            return product;
        }
        self.recover(x, y, product, last)
    }

    // As in the resident sampler, form each of the four real products
    // separately. Sharing an exponent across the complex lanes could
    // erase the smaller one before a later pivot brings it back.
    #[cold]
    fn recover<T: ScaleScalar>(&mut self, x: T, y: T, product: T, last: bool) -> T {
        let [a, b] = x.scale_components();
        let [c, d] = y.scale_components();
        if ![a, b, c, d].into_iter().all(f64::is_finite) {
            return product;
        }
        let (re, im) = (self.re, self.im);
        let r = align(term(a, c, re), term(-b, d, im), &mut self.re, last);
        let i = align(term(a, d, re), term(b, c, im), &mut self.im, last);
        T::from_parts(r, i)
    }
}

/// Retry a zero-RHS tridiagonal entry `previous * edge / pivot` after
/// an overflow or at the largest exponent. A term such as `a*c` can
/// overflow before subtracting `b*d`, or rounding the two separately
/// can erase the smaller lane. A binary axis pivot shifts the exponent
/// and permutes the signs and lanes. Return true overflow as infinity.
/// An exact quotient from the previous signed unit must take precedence.
#[cold]
pub fn recover_tridiagonal_product<T: ScaleScalar>(previous: T, edge: T, pivot: T) -> Option<T> {
    let [a, b] = previous.scale_components();
    let [c, d] = edge.scale_components();
    if !(previous.large_product_factor() || edge.large_product_factor())
        || ![a, b, c, d].into_iter().all(|v| v != 0. && v.is_finite())
    {
        return None;
    }
    let [x, y] = pivot.scale_components();
    let (value, exponent) = libm::frexp(if x == 0. { y } else { x });
    if (x != 0. && y != 0.) || value.abs() != 0.5 {
        return None;
    }
    let power = 1 - exponent;
    let r = crate::julia_complex::binary_dot(a, -b, c, d, power);
    let i = crate::julia_complex::binary_dot(a, b, d, c, power);
    let q = if x == 0. {
        T::from_parts(i, -r)
    } else {
        T::from_parts(r, i)
    };
    Some(if value < 0. { -q } else { q })
}

pub(super) fn term(x: f64, y: f64, scale: i64) -> (f64, i64) {
    let (x, ex) = libm::frexp(x);
    let (y, ey) = libm::frexp(y);
    (x * y, scale + i64::from(ex + ey))
}

pub(super) fn align((x, ex): (f64, i64), (y, ey): (f64, i64), scale: &mut i64, last: bool) -> f64 {
    // A zero term has no exponent. Align only to a nonzero product.
    let e = if x == 0. {
        ey
    } else if y == 0. {
        ex
    } else {
        ex.max(ey)
    };
    // The exponent can span many factors. A shift beyond twice the
    // binary64 range is equivalent to a shift of that size.
    let shift = |v, power: i64| libm::scalbn(v, power.clamp(-4096, 4096) as i32);
    let sum = shift(x, ex - e) + shift(y, ey - e);
    *scale = if sum == 0. || last { 0 } else { e };
    if last {
        shift(sum, e)
    } else {
        sum
    }
}

/// Row-wise exponent carry for a batch of ordered paired products.
/// The caller keeps its native tensor multiplications. This allocates
/// only if a plane encounters an exceptional intermediate result.
#[derive(Default)]
pub struct PivotProducts {
    scales: Vec<PivotScale>,
}

impl PivotProducts {
    /// Correct a row of products `previous * factors` in place. Call once
    /// per paired pivot with the same plane count, in order, setting
    /// `last` on the final row to publish the values and reset the carry.
    pub fn correct_row<T: ScaleScalar>(
        &mut self,
        previous: &[T],
        factors: &[T],
        products: &mut [T],
        last: bool,
    ) {
        let count = products.len();
        assert_eq!(previous.len(), count);
        assert_eq!(factors.len(), count);
        for (i, out) in products.iter_mut().enumerate() {
            let (x, y) = (previous[i], factors[i]);
            if (self.scales.is_empty() || (self.scales[i].re == 0 && self.scales[i].im == 0))
                && ordinary(x, y, *out)
            {
                continue;
            }
            if self.scales.is_empty() {
                self.scales.resize(count, PivotScale::default());
            }
            *out = self.scales[i].recover(x, y, *out, last);
        }
        if last {
            self.scales.clear();
        }
    }
}
