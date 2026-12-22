//! RBM ratios for the real and complex samplers (C 1.5.0 rbm.c).
//!
//! The model packs charge, spin and general physical counters in the first
//! 4 * ns indices. The next two groups of nh indices are neuron families and
//! biases. Each neuron then has 2 * ns coupling slots. Negative indices
//! mean absent. Generic neurons have unit weight and need no device storage.

use super::*;

#[inline(always)]
pub(crate) unsafe fn resident_rbm_family(rbm: *const i32, ns: i32, h: i32) -> i32 {
    *rbm.at(4 * ns + h)
}

#[inline(always)]
pub(crate) unsafe fn resident_rbm_coupling(
    rbm: *const i32,
    ns: i32,
    nh: i32,
    h: i32,
) -> *const i32 {
    rbm.at(4 * ns + 2 * nh).at(h as usize * 2 * ns as usize)
}

/// Both scalar types use the same ordered counter updates. Each neuron
/// contributes one log ratio so the final reduction can be parallel.
pub(crate) trait Field: Copy {
    const ZERO: Self;
    fn real(self) -> f64;
    fn plus(self, rhs: Self) -> Self;
    fn minus(self, rhs: Self) -> Self;
    fn scaled(self, multiplier: f64) -> Self;
    fn log_cosh_ratio(self, old: Self) -> Self;
}

impl Field for f64 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn real(self) -> f64 {
        self
    }
    #[inline(always)]
    fn plus(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn minus(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn scaled(self, multiplier: f64) -> Self {
        self * multiplier
    }
    #[inline(always)]
    fn log_cosh_ratio(self, old: Self) -> Self {
        let a = self.abs();
        let b = old.abs();
        let factor = (1.0 + exp(-2.0 * a)) / (1.0 + exp(-2.0 * b));
        (a - b) + log(factor)
    }
}

#[inline(always)]
fn factor(z: Complex) -> Complex {
    let a = exp(-2.0 * z.re);
    rc(1.0 + a * cos(-2.0 * z.im), a * sin(-2.0 * z.im))
}

impl Field for Complex {
    const ZERO: Self = Complex { re: 0.0, im: 0.0 };
    #[inline(always)]
    fn real(self) -> f64 {
        self.re
    }
    #[inline(always)]
    fn plus(self, rhs: Self) -> Self {
        rc_add(self, rhs)
    }
    #[inline(always)]
    fn minus(self, rhs: Self) -> Self {
        rc_sub(self, rhs)
    }
    #[inline(always)]
    fn scaled(self, multiplier: f64) -> Self {
        rc_scale(self, multiplier)
    }
    #[inline(always)]
    fn log_cosh_ratio(self, old: Self) -> Self {
        // LogRBMRatio folds the fields to a nonnegative real part. Only
        // exp(delta) uses the phase, so separate principal logs are valid.
        let a = if self.re <= 0.0 { rc_neg(self) } else { self };
        let b = if old.re <= 0.0 { rc_neg(old) } else { old };
        let ratio = rc_div(factor(a), factor(b));
        rc_add(
            rc_sub(a, b),
            rc(log(rc_abs(ratio)), atan2(ratio.im, ratio.re)),
        )
    }
}

#[inline(always)]
pub(crate) fn resident_rbm_log_cosh_ratio<T: Field>(new: T, old: T) -> T {
    new.log_cosh_ratio(old)
}

/// MakeRBMCnt accumulates the couplings separately, in site order, and
/// adds the sum to the hidden bias only once.
#[inline(always)]
pub(crate) unsafe fn resident_rbm_make<T: Field>(
    rbm: *const i32,
    wt: *const T,
    occ: impl Occupation,
    ns: i32,
    nh: i32,
    h: i32,
) -> T {
    let family = resident_rbm_family(rbm, ns, h);
    let bias = *rbm.at(4 * ns + nh + h);
    let coupling = resident_rbm_coupling(rbm, ns, nh, h);
    let mut theta = T::ZERO;
    if bias >= 0 {
        theta = theta.plus(*wt.at(bias));
    }
    if *coupling >= 0 {
        let mut sum = T::ZERO;
        let width = if family == 2 { 2 * ns } else { ns };
        for rs in 0..width {
            let x = match family {
                0 => occ.get(rs, 0) + occ.get(rs, 1) - 1,
                1 => occ.get(rs, 0) - occ.get(rs, 1),
                _ => {
                    let spin = i32::from(rs >= ns);
                    2 * occ.get(rs - spin * ns, spin) - 1
                }
            };
            sum = sum.plus((*wt.at(*coupling.at(rs))).scaled(f64::from(x)));
        }
        theta = theta.plus(sum);
    }
    theta
}

/// UpdateRBMCnt subtracts the source coupling before adding the destination.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn resident_rbm_hop<T: Field>(
    rbm: *const i32,
    wt: *const T,
    ns: i32,
    nh: i32,
    h: i32,
    theta: T,
    from: i32,
    to: i32,
    spin: i32,
) -> T {
    if from == to {
        return theta;
    }
    let coupling = resident_rbm_coupling(rbm, ns, nh, h);
    if *coupling < 0 {
        return theta;
    }
    let (offset, scale) = match resident_rbm_family(rbm, ns, h) {
        2 => (spin * ns, 2.0),
        1 => (0, f64::from(1 - 2 * spin)),
        _ => (0, 1.0),
    };
    let weight = |r: i32| (*wt.at(*coupling.at(r + offset))).scaled(scale);
    theta.minus(weight(from)).plus(weight(to))
}

/// At most two hops, each with charge, spin and general counters for two
/// endpoints. Merge shared counters and accumulate in C parameter order.
#[inline(always)]
pub(crate) unsafe fn resident_rbm_phys_delta<T: Field>(
    rbm: *const i32,
    wt: *const T,
    ns: i32,
    from: *const i32,
    to: *const i32,
    spin: *const i32,
    hops: i32,
) -> T {
    let mut changes = [(-1, 0); 12];
    let mut count = 0;
    let mut add = |index: i32, change: i32| {
        if index < 0 {
            return;
        }
        for (i, d) in &mut changes {
            if *i == index {
                *d += change;
                return;
            }
            if *i < 0 {
                *i = index;
                *d = change;
                count += 1;
                return;
            }
        }
    };
    for k in 0..hops {
        let a = *from.at(k);
        let b = *to.at(k);
        if a == b {
            continue;
        }
        let s = *spin.at(k);
        add(*rbm.at(a), -1);
        add(*rbm.at(b), 1);
        add(*rbm.at(ns + a), 2 * s - 1);
        add(*rbm.at(ns + b), 1 - 2 * s);
        add(*rbm.at(2 * ns + a + s * ns), -2);
        add(*rbm.at(2 * ns + b + s * ns), 2);
    }
    let mut z = T::ZERO;
    let mut last = -1;
    for _ in 0..count {
        let mut best = (i32::MAX, 0);
        for &(i, d) in changes.iter().take(count) {
            if i > last && i < best.0 {
                best = (i, d);
            }
        }
        last = best.0;
        if best.1 != 0 {
            z = z.plus((*wt.at(last)).scaled(f64::from(best.1)));
        }
    }
    z
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn resident_rbm_hidden_delta<T: Field>(
    rbm: *const i32,
    wt: *const T,
    theta: *const T,
    ns: i32,
    nh: i32,
    from: *const i32,
    to: *const i32,
    spin: *const i32,
    hops: i32,
    first: i32,
    stride: i32,
) -> T {
    let mut z = T::ZERO;
    let mut h = first;
    while h < nh {
        let old = *theta.at(h);
        let mut new = old;
        for k in 0..hops {
            new = resident_rbm_hop(rbm, wt, ns, nh, h, new, *from.at(k), *to.at(k), *spin.at(k));
        }
        z = z.plus(new.log_cosh_ratio(old));
        h += stride;
    }
    z
}
