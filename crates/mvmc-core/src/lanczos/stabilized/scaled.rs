//! Complex amplitudes with a separate natural-log scale.
use super::C;
use pfapack::{PivotIndex1Based, SqMat};

#[derive(Clone, Copy, Default)]
pub(crate) struct Amplitude {
    value: C,
    scale: f64,
}

impl Amplitude {
    pub(crate) const ZERO: Self = Self {
        value: C::ZERO,
        scale: 0.,
    };

    pub(crate) fn new(value: C, scale: f64) -> Self {
        if value == C::ZERO && scale.is_finite() {
            return Self::ZERO;
        }
        let max = value.re.abs().max(value.im.abs());
        if value.is_finite() && !(1e-100..=1e100).contains(&max) && max > 0. {
            Self {
                value: value / max,
                scale: scale + max.ln(),
            }
        } else {
            Self { value, scale }
        }
    }

    pub(crate) fn is_zero(self) -> bool {
        self.value == C::ZERO && self.scale.is_finite()
    }

    pub(crate) fn is_finite(self) -> bool {
        self.value.is_finite() && self.scale.is_finite()
    }

    pub(crate) fn log_abs(self) -> f64 {
        self.value.norm().ln() + self.scale
    }

    pub(crate) fn project(self, log: f64) -> Self {
        // Use the ordinary product when safely within range. In the tails,
        // retain the projection scale until the sampling weight is applied.
        if log.abs() <= 100. * std::f64::consts::LN_10 {
            Self::new(self.value * log.exp(), self.scale)
        } else {
            Self::new(self.value, self.scale + log)
        }
    }

    pub(crate) fn multiply(self, rhs: C) -> Self {
        self.multiply_scaled(Self::new(rhs, 0.))
    }

    pub(crate) fn multiply_scaled(self, rhs: Self) -> Self {
        Self::new(self.value * rhs.value, self.scale + rhs.scale)
    }

    pub(crate) fn add(&mut self, rhs: Self) {
        if self.is_zero() {
            *self = rhs;
        } else if !rhs.is_zero() {
            if self.scale == rhs.scale {
                *self = Self::new(self.value + rhs.value, self.scale);
                return;
            }
            let scale = self.scale.max(rhs.scale);
            *self = Self::new(
                self.value * (self.scale - scale).exp() + rhs.value * (rhs.scale - scale).exp(),
                scale,
            );
        }
    }

    pub(crate) fn materialize(self, log: f64) -> C {
        super::rescale(self.value, self.scale + log)
    }

    pub(crate) fn as_complex(self) -> C {
        if self.scale == 0. {
            self.value
        } else {
            self.materialize(0.)
        }
    }

    #[cfg(feature = "gc-refinement")]
    pub(crate) fn parts(self) -> (C, f64) {
        (self.value, self.scale)
    }

    pub(crate) fn ratio(self, rhs: Self) -> C {
        let value = self.value / rhs.value;
        let scale = self.scale - rhs.scale;
        if scale == 0. {
            value
        } else {
            super::rescale(value, scale)
        }
    }

    pub(crate) fn pfaffian(matrix: &mut [C], n: usize) -> Self {
        let mut pivots = vec![PivotIndex1Based(0); n];
        let mut matrix = SqMat::new(matrix, n);
        if pfapack::ltl::zsktf2_partial(&mut matrix, &mut pivots).is_err() {
            return Self::ZERO;
        }
        // Match the occupied-block orientation used by gc::wave::factor.
        let mut negative = !(n / 2).is_multiple_of(2);
        let mut result = Self::new(C::ONE, 0.);
        for i in (0..n).step_by(2) {
            result = result.multiply(matrix.get(i, i + 1));
        }
        for (i, p) in pivots.iter().enumerate() {
            negative ^= p.0 as usize != i + 1;
        }
        if negative {
            result.value = -result.value;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pfaffian_pivot_product_retains_sign_and_phase_at_both_exponent_extremes() {
        for scale in [1e-170_f64, 1e160] {
            let mut block = [C::ZERO; 16];
            let a = C::new(scale, 0.);
            let b = C::new(0., scale);
            // The (0,2)(1,3) term is -a*b.
            block[8] = a;
            block[2] = -a;
            block[13] = b;
            block[7] = -b;
            let value = Amplitude::pfaffian(&mut block, 4);
            assert!(!value.is_zero());
            assert!((value.materialize(-2. * scale.ln()) - C::new(0., -1.)).norm() < 4e-13);
        }
    }
}
