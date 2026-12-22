//! Scaled power-Lanczos amplitudes and measurements. Keep each phase
//! with its log magnitude through all products. Canonical amplitudes
//! carry a fourth double, GC keeps its error disks in a separate array.

use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Value<B> {
    pub(crate) phase: Complex,
    pub(crate) log_abs: f64,
    pub(crate) log_error: B,
}

pub(crate) type Bare = Value<()>;
pub(crate) type Bounded = Value<f64>;
const _: () = {
    assert!(core::mem::size_of::<Bare>() == 3 * 8);
    assert!(core::mem::size_of::<Bounded>() == 4 * 8);
};

impl Bare {
    pub(crate) fn new(phase: Complex, log_abs: f64) -> Self {
        Self {
            phase,
            log_abs,
            log_error: (),
        }
    }

    fn with_error(self, log_error: f64) -> Bounded {
        Bounded {
            phase: self.phase,
            log_abs: self.log_abs,
            log_error,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Pilot {
    peak: f64,
    sum: f64,
}

impl Pilot {
    #[inline(never)]
    pub(crate) fn add<B>(&mut self, value: Value<B>) {
        if rc_zero(value.phase) {
            return;
        }
        let t = 2. * value.log_abs;
        if self.sum == 0. || t > self.peak {
            self.sum = if self.sum == 0. {
                1.
            } else {
                self.sum * exp(self.peak - t) + 1.
            };
            self.peak = t;
        } else {
            self.sum += exp(t - self.peak);
        }
    }

    // Future energy slots hold the sums until combine_stabilized_pilot.
    // Slot 3 also stores the GC particle count.
    pub(crate) unsafe fn save(&self, output: *mut f64, k: i32) {
        *output.at(k) = if self.sum == 0. {
            f64::NEG_INFINITY
        } else {
            self.peak
        };
        *output.at(4 + k) = self.sum;
    }

    pub(crate) fn scale(&self, samples: i32) -> f64 {
        if self.sum == 0. {
            0.
        } else {
            -0.5 * (self.peak + log(self.sum) - log(samples as f64))
        }
    }
}

#[inline(never)]
pub(crate) unsafe fn guide<B: Copy>(
    x: *const Value<B>,
    d: i32,
    scale: *const f64,
    independent: bool,
) -> f64 {
    // A null scale selects the pilot. Its small prefactor on Psi
    // applies only in that phase. The floor is positive even at a node.
    const EPS: f64 = 1. / (1u64 << 40) as f64;
    let mut g = log(if !scale.is_null() && !independent {
        EPS * (d + 1) as f64
    } else {
        EPS
    });
    for k in 0..=d {
        let v = *x.at(k);
        if rc_zero(v.phase) {
            continue;
        }
        let t = if scale.is_null() {
            2. * v.log_abs + if k == 0 { log(EPS) } else { 0. }
        } else {
            2. * (v.log_abs + *scale.at(k))
        };
        g = fmax(g, t) + log1p(exp(-(t - g).abs()));
    }
    g
}

#[inline(always)]
pub(crate) fn residual(a: f64, b: f64, next: f64) -> f64 {
    if a.abs() >= b.abs() {
        (a - next) + b
    } else {
        (b - next) + a
    }
}

/// Compensate each chain's block before reducing across chains.
/// krylov_streaming_statistics.c compares components separately.
/// power_lanczos_independent_driver.c compares the complex norms.
#[derive(Clone, Copy, Default)]
pub(crate) struct BlockSum {
    sum: Complex,
    correction: Complex,
}

impl BlockSum {
    pub(crate) fn add(&mut self, term: Complex, independent: bool) {
        let next = self.sum + term;
        let delta = if independent {
            if rc_abs(self.sum) >= rc_abs(term) {
                (self.sum - next) + term
            } else {
                (term - next) + self.sum
            }
        } else {
            rc(
                residual(self.sum.re, term.re, next.re),
                residual(self.sum.im, term.im, next.im),
            )
        };
        self.correction = self.correction + delta;
        self.sum = next;
    }

    pub(crate) fn value(&self) -> Complex {
        self.sum + self.correction
    }
}

// Normalize each term before exp. An unweighted outer product can
// overflow even for bounded moments. H shifts basis indices by one.
pub(crate) unsafe fn moment<B: Copy>(
    x: *const Value<B>,
    scale: *const f64,
    guide: f64,
    i: i32,
    j: i32,
    kind: i32,
    shift: i32,
) -> Complex {
    let a = i + shift * i32::from(kind == 2);
    let b = j + shift * i32::from(kind != 0);
    let left = *x.at(a);
    let right = *x.at(b);
    if rc_zero(left.phase) || rc_zero(right.phase) {
        return rc(0., 0.);
    }
    let adjust = match (shift, kind) {
        (1, 1) => *scale.at(j) - *scale.at(j + 1),
        (1, 2) => *scale.at(i) - *scale.at(i + 1) + *scale.at(j) - *scale.at(j + 1),
        _ => 0.,
    };
    let z = if shift == 2 {
        left.log_abs + right.log_abs - guide
    } else {
        (left.log_abs + *scale.at(a)) + (right.log_abs + *scale.at(b)) + adjust - guide
    };
    rc_scale(rc_conj(left.phase), exp(z)) * right.phase
}

// Streamed rows cannot be revisited without recomputing their children.
// Keep both compensated terms at the running maximum, even when the
// uncorrected subtotal cancels.
#[derive(Clone, Copy)]
pub(crate) struct KrylovSum {
    center: BlockSum,
    peak: f64,
}

impl Default for KrylovSum {
    fn default() -> Self {
        Self {
            center: BlockSum::default(),
            peak: f64::NEG_INFINITY,
        }
    }
}

impl KrylovSum {
    #[inline(never)]
    pub(crate) fn add<B>(&mut self, x: Value<B>, coeff: Complex, scale: f64, independent: bool) {
        if rc_zero(coeff) || rc_zero(x.phase) {
            return;
        }
        let mag = rc_abs(coeff);
        let t = x.log_abs + (scale + log(mag));
        let term = x.phase * rc(coeff.re / mag, coeff.im / mag);
        if t > self.peak {
            let factor = exp(self.peak - t);
            self.center.sum = rc_scale(self.center.sum, factor);
            self.center.correction = rc_scale(self.center.correction, factor);
            self.peak = t;
        }
        self.center
            .add(rc_scale(term, exp(t - self.peak)), independent);
    }

    pub(crate) fn value(&self) -> Bare {
        let sum = self.center.value();
        if rc_zero(sum) {
            return Bare::new(sum, f64::NEG_INFINITY);
        }
        let mag = rc_abs(sum);
        Bare::new(rc(sum.re / mag, sum.im / mag), self.peak + log(mag))
    }
}

// C 1.5.0 absolute_pfaffian.c charges 32 unit epsilons per product
// and ordered sum. A zero center can still have a finite error radius.
pub(crate) const KRYLOV_ROUND: f64 = 32. * f64::EPSILON;

#[inline(never)]
pub(crate) fn radius_sum(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        fmax(a, b) + log1p(exp(-(a - b).abs()))
    }
}

#[derive(Clone, Copy)]
pub(super) struct CanonicalSum<const IMAGE: bool = false> {
    center: KrylovSum,
    error: f64,
}

impl<const IMAGE: bool> Default for CanonicalSum<IMAGE> {
    fn default() -> Self {
        Self {
            center: KrylovSum::default(),
            error: f64::NEG_INFINITY,
        }
    }
}

impl<const IMAGE: bool> CanonicalSum<IMAGE> {
    #[inline(never)]
    pub(super) fn add(&mut self, x: Bounded, weight: Complex, scale: f64) {
        if rc_zero(weight) {
            return;
        }
        if IMAGE {
            // power_lanczos_independent.c:147-214. The physical images
            // H Psi and H H' Psi retain the radius after cancellation.
            let w = log(rc_abs(weight)) + scale;
            self.error = radius_sum(
                self.error,
                w + radius_sum(x.log_error, x.log_abs + log(KRYLOV_ROUND)),
            );
            self.center.add(x, weight, scale, true);
        } else {
            self.center.add(x, weight, scale, false);
            let w = scale + log(rc_abs(weight));
            let term = radius_sum(x.log_error, x.log_abs + log(2. * KRYLOV_ROUND));
            self.error = radius_sum(self.error, term + w);
        }
    }

    #[inline(never)]
    pub(super) fn value(&self) -> Bounded {
        let mut x = self.center.value().with_error(self.error);
        if IMAGE {
            x.log_error = radius_sum(self.error, x.log_abs + log(4. * KRYLOV_ROUND));
        } else if self.error.is_finite() && x.log_abs <= self.error {
            x.log_error = radius_sum(self.error, x.log_abs);
            x.phase = rc(0., 0.);
            x.log_abs = f64::NEG_INFINITY;
        }
        x
    }
}

impl Bounded {
    pub(super) const NODE: Self = Self {
        phase: rc(0., 0.),
        log_abs: f64::NEG_INFINITY,
        log_error: f64::NEG_INFINITY,
    };

    pub(super) fn project(&mut self, projection: f64) {
        if projection != 0. {
            self.log_error =
                radius_sum(self.log_error, self.log_abs + log(KRYLOV_ROUND)) + projection;
            self.log_abs += projection;
        }
    }

    // -inf denotes a structural node. NaN denotes an unresolved trial.
    // The bootstrap retries both. A proposal at the latter stops the chain.
    pub(super) fn density(self, h: Self, independent: bool) -> f64 {
        if rc_zero(self.phase) {
            if !independent && self.log_error.is_finite() {
                f64::NAN
            } else {
                f64::NEG_INFINITY
            }
        } else if rc_zero(h.phase) && h.log_error.is_finite() {
            f64::NAN
        } else {
            2. * self.log_abs
        }
    }
}

#[inline(never)]
pub(super) unsafe fn combine(
    x: *const Bounded,
    coeff: *const Complex,
    scale: *const f64,
    d: i32,
) -> Bounded {
    let mut sum = CanonicalSum::<false>::default();
    for k in 0..d {
        sum.add(*x.at(k), *coeff.at(k), *scale.at(k));
    }
    sum.value()
}

/// Julia-mVMC #140. Certify an identically vanishing physical row only
/// when every string has one destination and every component add is exact.
pub(super) struct ExactRow<Key> {
    dest: Option<Key>,
    total: Complex,
    exact: bool,
}

impl<Key: Copy + PartialEq> ExactRow<Key> {
    pub(super) fn new() -> Self {
        Self {
            dest: None,
            total: rc(0., 0.),
            exact: true,
        }
    }

    #[inline(never)]
    pub(super) fn add(&mut self, key: Key, weight: Complex) {
        fn component(a: &mut f64, b: f64) -> bool {
            let s = *a + b;
            let y = s - *a;
            let residual = (*a - (s - y)) + (b - y);
            *a = s;
            s.is_finite() && residual == 0.
        }
        self.exact &= *self.dest.get_or_insert(key) == key;
        self.exact &= component(&mut self.total.re, weight.re);
        self.exact &= component(&mut self.total.im, weight.im);
    }

    pub(super) fn zero(&self) -> bool {
        self.dest.is_some() && self.exact && rc_zero(self.total)
    }
}
