//! Error disks for canonical and grand-canonical bounded Krylov powers.
//! The coefficients of H and the fitted polynomial are exact inputs.
//! C absolute_pfaffian.c adds 32 eps per finite product (line 1560)
//! and another 32 eps times the sum of magnitudes per row (line 1678).
//! Tenferro 0.14 handles the dense fit. Its reductions have no contract
//! for ordered componentwise compensation, including the magnitude sum
//! that decides whether the center is resolved. The independent physical
//! H stream uses a different complex-norm rule in independent.rs.
use super::{hamiltonian::add_real, log_add, Amplitude, FinalValue, C};

pub(super) const ROUND: f64 = 32. * f64::EPSILON;

#[derive(Clone, Copy)]
pub(crate) struct Bounded {
    pub value: Amplitude,
    pub(super) log_error: f64,
}

impl Bounded {
    pub const ZERO: Self = Self {
        value: Amplitude::ZERO,
        log_error: f64::NEG_INFINITY,
    };

    pub fn pfaffian(value: Amplitude, pairs: usize) -> Self {
        // One multiplication for each exact Pfaffian pivot.
        Self {
            value,
            log_error: value.log_abs() + (pairs as f64 * ROUND).ln(),
        }
    }

    pub fn project(mut self, log: f64) -> Result<Self, String> {
        // classic_krylov_amplitude.c skips the identity projection.
        if log != 0. {
            self.value = self.value.project(log);
            self.log_error += log;
            self.log_error = log_add(self.log_error, self.value.log_abs() + ROUND.ln());
        }
        self.checked()
    }

    pub(super) fn unresolved(self) -> bool {
        self.log_error.is_finite() && self.value.log_abs() <= self.log_error
    }

    fn checked(self) -> Result<Self, String> {
        if !self.value.is_finite() || self.log_error.is_nan() || self.log_error == f64::INFINITY {
            return Err("nonfinite Krylov amplitude".into());
        }
        Ok(self)
    }
}

// absolute_pfaffian.c:1593–1697 first finds one common log magnitude.
// Keep the first nonzero term inline so a single QP or destination needs
// neither a heap allocation nor a phase/log round trip.
#[derive(Clone)]
pub(crate) struct OrderedSum {
    first: Bounded,
    rest: Vec<Bounded>,
    zero_error: f64,
}

impl OrderedSum {
    pub const EMPTY: Self = Self {
        first: Bounded::ZERO,
        rest: Vec::new(),
        zero_error: f64::NEG_INFINITY,
    };

    pub fn add_weight(&mut self, child: Bounded, weight: C) {
        self.add(child, Amplitude::new(weight, 0.));
    }

    fn add(&mut self, child: Bounded, coefficient: Amplitude) {
        if coefficient.is_zero() {
            return;
        }
        let inherited = child.log_error + coefficient.log_abs();
        if child.value.is_zero() {
            // Numeric zeros contribute their radius even with no center.
            self.zero_error = log_add(self.zero_error, inherited);
            return;
        }
        let value = child.value.multiply_scaled(coefficient);
        let term = Bounded {
            value,
            log_error: log_add(inherited, value.log_abs() + ROUND.ln()),
        };
        if self.first.value.is_zero() {
            self.first = term;
        } else {
            self.rest.push(term);
        }
    }

    fn center(self) -> Bounded {
        if self.rest.is_empty() {
            let error = log_add(self.zero_error, self.first.log_error);
            return Bounded {
                value: self.first.value,
                log_error: log_add(error, self.first.value.log_abs() + ROUND.ln()),
            };
        }

        // Subtract a shared projection exponent before aligning the
        // magnitudes. Otherwise adding and then subtracting an exponent
        // near 1000 would round away low bits of the relative logs.
        let terms = std::iter::once(&self.first).chain(&self.rest);
        let shift = terms
            .clone()
            .map(|t| t.value.parts().1)
            .fold(f64::NEG_INFINITY, f64::max);
        let relative = |v: Amplitude| {
            let (raw, exponent) = v.parts();
            raw.norm().ln() + (exponent - shift)
        };
        let mut error = self.zero_error;
        let scale = terms.clone().fold(f64::NEG_INFINITY, |max, term| {
            error = log_add(error, term.log_error);
            max.max(relative(term.value))
        });
        let (mut sum, mut correction) = (C::ZERO, C::ZERO);
        let (mut mass, mut mass_correction) = (0., 0.);
        for term in terms {
            let magnitude = (relative(term.value) - scale).exp();
            let (raw, _) = term.value.parts();
            let z = (raw / raw.norm()) * magnitude;
            add_real(&mut sum.re, &mut correction.re, z.re);
            add_real(&mut sum.im, &mut correction.im, z.im);
            add_real(&mut mass, &mut mass_correction, magnitude);
        }
        Bounded {
            value: Amplitude::new((sum + correction) * scale.exp(), shift),
            log_error: log_add(
                error,
                shift + scale + (ROUND * (mass + mass_correction)).ln(),
            ),
        }
    }

    pub fn finish(self) -> Result<Bounded, String> {
        let mut result = self.center().checked()?;
        if result.unresolved() {
            // Carry a disk centered at zero, including the discarded center.
            result.log_error = log_add(result.log_error, result.value.log_abs());
            result.value = Amplitude::ZERO;
        }
        Ok(result)
    }
}

pub(super) fn sum(values: &[Bounded], coeff: &[Amplitude]) -> Result<Bounded, String> {
    let mut total = OrderedSum::EMPTY;
    for (&value, &factor) in values.iter().zip(coeff) {
        total.add(value, factor);
    }
    total.finish()
}

pub(crate) fn combine(
    values: &[Bounded],
    coeff: &[Amplitude],
    failure: &'static str,
) -> Result<FinalValue, String> {
    let amp = sum(values, coeff)?;
    let h = sum(&values[1..], coeff)?;
    if amp.unresolved() || (!amp.value.is_zero() && h.unresolved()) {
        return Ok(FinalValue::NumericZero(failure));
    }
    Ok(FinalValue::Resolved(amp.value, h.value.ratio(amp.value)))
}
