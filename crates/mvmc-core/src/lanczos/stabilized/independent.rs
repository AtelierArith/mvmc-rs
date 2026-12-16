//! C 1.5.0 power_lanczos_independent.c uses a bounded H′ basis and a
//! streaming H image. Physical terms keep their input order and multiplicity.
use super::{
    bounded::{self, Bounded, ROUND},
    canonical::Canonical,
    log_add, visit_canonical_row, Amplitude, FinalValue, C,
};

pub(super) const NONFINITE: &str = "independent power-Lanczos failed: nonfinite value";

struct Stream {
    sum: C,
    correction: C,
    scale: f64,
    log_error: f64,
}

impl Stream {
    const EMPTY: Self = Self {
        sum: C::ZERO,
        correction: C::ZERO,
        scale: f64::NEG_INFINITY,
        log_error: f64::NEG_INFINITY,
    };

    // accumulator_add, lines 146–184. The radius is additive even if a
    // child's central value was discarded in the bounded H′ calculation.
    fn add(&mut self, child: Bounded, weight: C) {
        let magnitude = weight.norm();
        let scale = magnitude.ln();
        self.log_error = log_add(self.log_error, child.log_error + scale);
        if child.value.is_zero() {
            return;
        }
        let (raw, _) = child.value.parts();
        let phase = (weight / magnitude) * (raw / raw.norm());
        let log_abs = child.value.log_abs() + scale;
        self.log_error = log_add(self.log_error, log_abs + ROUND.ln());
        if log_abs > self.scale {
            let factor = (self.scale - log_abs).exp();
            self.sum *= factor;
            self.correction *= factor;
            self.scale = log_abs;
        }
        let term = phase * (log_abs - self.scale).exp();
        let next = self.sum + term;
        self.correction += if self.sum.norm() >= term.norm() {
            (self.sum - next) + term
        } else {
            (term - next) + self.sum
        };
        self.sum = next;
    }

    // accumulator_finish keeps even a small nonzero center until the
    // fitted combination. A stream with no contributions has no radius.
    fn finish(self) -> Bounded {
        let raw = self.sum + self.correction;
        let mut result = Bounded {
            value: Amplitude::ZERO,
            log_error: self.log_error,
        };
        if raw != C::ZERO {
            result.value = Amplitude::new(raw, self.scale);
            result.log_error = log_add(
                result.log_error,
                result.value.log_abs() + (128. * f64::EPSILON).ln(),
            );
        }
        result
    }
}

pub(super) fn basis(model: &Canonical<'_>, x: &[usize]) -> Result<[Bounded; 2], String> {
    let base = |y: &[usize]| model.powers(y, 0).expect("order zero has no Hamiltonian")[0];
    let mut psi = base(x);
    psi.finish()?;
    let mut image = Bounded::ZERO;
    model
        .prime
        .as_ref()
        .expect("independent H′")
        .visit_row(x, |y, w| image.add_weight(base(y), w))?;
    image.finish()?;
    Ok([psi, image])
}

pub(super) fn image(model: &Canonical<'_>, x: &[usize]) -> Result<([Bounded; 2], usize), String> {
    let mut r = [Stream::EMPTY, Stream::EMPTY];
    let mut status = Ok(());
    let count = visit_canonical_row(model.data, x, false, |y, w| {
        if status.is_err() {
            return;
        }
        match basis(model, y) {
            Ok(values) => {
                for (stream, value) in r.iter_mut().zip(values) {
                    stream.add(value, w);
                }
            }
            Err(e) => status = Err(e),
        }
    });
    status?;
    Ok((r.map(Stream::finish), 2 * count))
}

pub(super) fn final_value(
    model: &Canonical<'_>,
    x: &[usize],
    coeff: &[Amplitude],
) -> Result<FinalValue, String> {
    let q = basis(model, x)?;
    let (r, _) = image(model, x)?;
    let amp = bounded::sum(&q, coeff)?;
    let image = bounded::sum(&r, coeff)?;
    // Lines 832–845 and independent_driver.c:358. Both absent and
    // unresolved Phi are nodes. Only an absent H Phi gives zero energy.
    if amp.value.is_zero() {
        return Ok(FinalValue::Resolved(Amplitude::ZERO, C::ZERO));
    }
    if image.unresolved() {
        return Ok(FinalValue::IndependentNonfinite);
    }
    Ok(FinalValue::Resolved(
        amp.value,
        image.value.ratio(amp.value),
    ))
}
