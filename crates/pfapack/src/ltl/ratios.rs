//! Exact one-term updates shared by the scalar and tensor upper solvers.

use num_complex::Complex64 as Z;

/// Prove an exact real or imaginary ratio from the original
/// operands. The quotient of rounded complex numbers cannot prove this
/// identity. The caller checks that the pivot's squared norm is normal.
#[inline]
fn axis_ratio(y: Z, p: Z) -> Option<Z> {
    let major = |z: Z| z.re.abs().max(z.im.abs());
    let num = major(y);
    if !num.is_normal() {
        return None;
    }
    let den = major(p);
    let scale = num / den;
    if !scale.is_normal() {
        return None;
    }
    let q = p * scale;
    let rotated = Z::new(-q.im, q.re);
    let ratio = if y == q {
        Z::from(scale)
    } else if y == -q {
        Z::from(-scale)
    } else if y == rotated {
        Z::new(0., scale)
    } else if y == -rotated {
        Z::new(0., -scale)
    } else {
        return None;
    };
    // Matching two rounded products alone is insufficient. For binary
    // shifts the inverse shift must recover both original components.
    if scale.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - 1 {
        return (scale >= 1. || q / scale == p).then_some(ratio);
    }
    // A product of two binary64 operands has at most 106 bits. Above
    // this bound even its last bit (including a carry to the next binade)
    // fits in the subnormal range, so a nonzero residual cannot round away.
    let exact = |lane: f64, rounded: f64| {
        lane == 0.
            || (rounded.abs() >= f64::MIN_POSITIVE * (1_u64 << 54) as f64
                && lane.mul_add(scale, -rounded) == 0.)
    };
    (exact(p.re, q.re) && exact(p.im, q.im)).then_some(ratio)
}

/// Corrections for a complex skew update X Yᵀ/p − Y Xᵀ/p (#1475, #1478).
///
/// Check each entry independently. If both products contribute,
/// their common rounding may be needed to cancel.
pub struct IsolatedRank2<'a> {
    x: &'a [Z],
    y: &'a [Z],
    pivot: Z,
}

impl<'a> IsolatedRank2<'a> {
    /// Return a correction only for a plane with a possible isolated
    /// contribution. Leave extreme pivots to the range recovery paths.
    #[inline]
    pub fn new(x: &'a [Z], y: &'a [Z], pivot: Z) -> Option<Self> {
        if x.len() < 2
            || x.len() != y.len()
            || !(x.contains(&Z::ZERO) || y.contains(&Z::ZERO))
            || !pivot.norm_sqr().is_normal()
            || x.iter().all(|v| *v == Z::ZERO)
            || !y.iter().any(|&v| axis_ratio(v, pivot).is_some())
        {
            return None;
        }
        Some(Self { x, y, pivot })
    }

    /// Repair only the nonzero term when the other one is provably zero.
    /// Keep nonfinite diagnostics and the signs of already exact zeros.
    #[inline]
    pub fn products(&self, i: usize, j: usize, add: Z, sub: Z) -> (Z, Z) {
        let (xi, xj) = (self.x[i], self.x[j]);
        let (yi, yj) = (self.y[i], self.y[j]);
        let replace = |x: Z, y: Z, value: Z| {
            if value.is_finite() {
                if let Some(ratio) = axis_ratio(y, self.pivot) {
                    let exact = x * ratio;
                    if exact != value {
                        return exact;
                    }
                }
            }
            value
        };
        match (
            xi != Z::ZERO && yj != Z::ZERO,
            yi != Z::ZERO && xj != Z::ZERO,
        ) {
            (true, false) => (replace(xi, yj, add), sub),
            (false, true) => (add, replace(xj, yi, sub)),
            _ => (add, sub),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructing_a_rounded_lane_does_not_prove_an_exact_ratio() {
        // 1.5 * (1 + 2^-52) rounds up by half an ulp. The major lane
        // still gives a ratio of 1.5 and both rounded products match.
        let p = Z::new(2., 1_f64.next_up());
        assert!(axis_ratio(p * 1.5, p).is_none());
        // The smaller lane would lose a bit in the downward shift.
        let p = Z::new(2., f64::from_bits(1));
        assert!(axis_ratio(p * 0.5, p).is_none());
        assert!(axis_ratio(Z::new(3., 1.5), Z::new(2., 1.)).is_some());
    }
}
