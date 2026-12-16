//! C 1.5.0 power_lanczos_independent.c uses a bounded H′ basis and a
//! streaming H image. Physical terms keep their input order and multiplicity.
use super::{
    bounded::{self, Bounded, OrderedSum, ROUND},
    canonical::Canonical,
    log_add, visit_canonical_row, Amplitude, FinalValue, C,
};

pub(super) const NONFINITE: &str = "independent power-Lanczos failed: nonfinite value";

pub(super) fn add_complex(sum: &mut C, correction: &mut C, value: C) {
    let next = *sum + value;
    *correction += if sum.norm() >= value.norm() {
        (*sum - next) + value
    } else {
        (value - next) + *sum
    };
    *sum = next;
}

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
        add_complex(&mut self.sum, &mut self.correction, term);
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
    let psi = model.powers(x, 0)?[0];
    let mut image = OrderedSum::EMPTY;
    let mut status = Ok(());
    model
        .prime
        .as_ref()
        .expect("independent H′")
        .visit_row(x, |y, w| {
            if status.is_ok() {
                status = model.powers(y, 0).map(|base| image.add_weight(base[0], w));
            }
        })?;
    status?;
    Ok([psi, image.finish()?])
}

// Julia-mVMC #140. The C stream can attach an error disk to a zero
// operator row. Only discard it if a single destination factors out
// and every addition of its signed coefficients is exact.
#[derive(Default)]
struct RowSum {
    destination: Option<Vec<usize>>,
    weight: C,
}

impl RowSum {
    fn add(&mut self, y: &[usize], w: C) -> bool {
        let first = self.destination.get_or_insert_with(|| y.to_vec());
        if first != y {
            return false;
        }
        // Knuth TwoSum, component by component. A lost low part is
        // disqualifying even when subsequent terms round the sum to zero.
        let next = self.weight + w;
        let b = next - self.weight;
        let a = next - b;
        let residual = (self.weight - a) + (w - b);
        self.weight = next;
        next.is_finite() && residual == C::ZERO
    }
}

pub(super) fn image(
    model: &Canonical<'_>,
    x: &[usize],
    final_chain: bool,
) -> Result<([Bounded; 2], usize), String> {
    let mut exact = final_chain;
    let mut row = RowSum::default();
    let mut r = [Stream::EMPTY, Stream::EMPTY];
    let mut status = Ok(());
    let count = visit_canonical_row(model.data, x, false, |y, w| {
        if status.is_err() {
            return;
        }
        exact = exact && row.add(y, w);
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
    let values = if exact && row.weight == C::ZERO {
        [Bounded::ZERO; 2]
    } else {
        r.map(Stream::finish)
    };
    Ok((values, 2 * count))
}

pub(super) fn final_value(
    model: &Canonical<'_>,
    x: &[usize],
    coeff: &[Amplitude],
) -> Result<FinalValue, String> {
    let q = basis(model, x)?;
    let (r, _) = image(model, x, true)?;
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

#[test]
fn stabilized_exact_row_requires_one_destination_and_no_lost_bits() {
    let mut row = RowSum::default();
    assert!(row.add(&[1], C::new(1., -1.)));
    assert!(!row.add(&[2], C::new(-1., 1.)));
    for w in [C::from(2f64.powi(-54)), C::new(0., -2f64.powi(-54))] {
        let mut row = RowSum::default();
        assert!(row.add(&[1], C::new(1., -1.)));
        assert!(!row.add(&[1], w));
    }
}
