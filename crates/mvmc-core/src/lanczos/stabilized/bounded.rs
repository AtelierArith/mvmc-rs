//! Error disks for classic canonical bounded Krylov powers.
//! The coefficients of H and the fitted polynomial are exact inputs.
//! C absolute_pfaffian.c adds 32 eps per finite product (line 1560)
//! and another 32 eps times the sum of magnitudes per row (line 1678).
use super::{log_add, Amplitude, FinalValue, C};

pub(super) const ROUND: f64 = 32. * f64::EPSILON;

#[derive(Clone, Copy)]
pub(super) struct Bounded {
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

    pub fn add(&mut self, child: Self, coefficient: Amplitude) {
        if coefficient.is_zero() {
            return;
        }
        let term = child.value.multiply_scaled(coefficient);
        self.value.add(term);
        self.log_error = log_add(
            self.log_error,
            log_add(
                child.log_error + coefficient.log_abs(),
                term.log_abs() + (2. * ROUND).ln(),
            ),
        );
    }

    pub fn add_weight(&mut self, child: Self, weight: C) {
        self.add(child, Amplitude::new(weight, 0.));
    }

    pub fn project(&mut self, log: f64) {
        // classic_krylov_amplitude.c skips the identity projection.
        if log != 0. {
            self.value = self.value.project(log);
            self.log_error += log;
            self.log_error = log_add(self.log_error, self.value.log_abs() + ROUND.ln());
        }
    }

    pub(super) fn unresolved(self) -> bool {
        self.log_error.is_finite() && self.value.log_abs() <= self.log_error
    }

    pub fn finish(&mut self) -> Result<(), String> {
        if !self.value.is_finite() || self.log_error.is_nan() || self.log_error == f64::INFINITY {
            return Err("nonfinite classic Krylov amplitude".into());
        }
        if self.unresolved() {
            // Carry a disk centered at zero, including the discarded center.
            self.log_error = log_add(self.log_error, self.value.log_abs());
            self.value = Amplitude::ZERO;
        }
        Ok(())
    }
}

pub(super) fn sum(values: &[Bounded], coeff: &[Amplitude]) -> Result<Bounded, String> {
    let mut total = Bounded::ZERO;
    for (&value, &factor) in values.iter().zip(coeff) {
        total.add(value, factor);
    }
    total.finish()?;
    Ok(total)
}

pub(super) fn combine(values: &[Bounded], coeff: &[Amplitude]) -> Result<FinalValue, String> {
    let amp = sum(values, coeff)?;
    let h = sum(&values[1..], coeff)?;
    if amp.unresolved() || (!amp.value.is_zero() && h.unresolved()) {
        return Ok(FinalValue::NumericZero(
            "stabilized power-Lanczos failed: amplitude failure",
        ));
    }
    Ok(FinalValue::Resolved(amp.value, h.value.ratio(amp.value)))
}
