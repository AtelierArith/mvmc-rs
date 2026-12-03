//! Metropolis accept/reject logic shared by production samplers.
//!
//! Port target: the repeated acceptance block in `vmc_make_sample!`
//! (`vmc_sampling.jl`):
//!
//! ```text
//! x = log_proj_ratio(...)
//! if use_rbm
//!     x += real(log_rbm_ratio(...))
//! end
//! w = exp(2.0 * real(x + log_ip_new - log_ip_old))
//! if !isfinite(w)
//!     w = -1.0
//! end
//! r_metro = rng_real2(rng)
//! accept if w > r_metro
//! ```
//!
//! Julia adds the exponent left to right. mVMC 1.4.0 does so only in its complex normal
//! sampler; its real and complex FSZ samplers subtract the two log amplitudes first. The
//! caller passes the order of its C sampler as an [`ExponentOrder`] (#744).
//!
//! The production sampler supplies candidate generation, projection/RBM counters,
//! Pfaffian updates and accepted/rejected configuration handling.

use num_complex::Complex64;
#[cfg(test)]
use sfmt19937::Sfmt19937Rng;

/// Result of a Metropolis decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetropolisDecision {
    /// Acceptance weight `w = exp(2*real(delta))`, or `-1.0` if non-finite.
    pub weight: f64,
    /// Draw from `genrand_real2()` used for the comparison.
    pub draw: f64,
    /// True iff `weight > draw`.
    pub accepted: bool,
}

/// Where the two log amplitudes enter the Metropolis exponent (#744).
///
/// Both orders start from the same `x = log_proj_delta + re(log_rbm_delta)`. They are the
/// same quantity summed in a different order, so they differ only by rounding, but a
/// proposal whose weight is within rounding of the uniform draw can be accepted by one and
/// rejected by the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExponentOrder {
    /// `2 * re((x + logIpNew) - logIpOld)`, left to right. C `VMCMakeSample`
    /// (`vmcmake.c:203`, `:287`, `:361`), where `x` is `double complex`.
    LeftToRight,
    /// `2 * (x + re(logIpNew - logIpOld))`. C `VMCMakeSample_real`
    /// (`vmcmake_real.c:185`, `:260`, `:330`) and `VMCMakeSample_fsz`
    /// (`vmcmake_fsz.c:238`, `:312`, `:374`).
    LogRatioFirst,
}

/// Order of the real normal sampler (`HostEngine`), C `VMCMakeSample_real`.
pub const REAL_SAMPLER_ORDER: ExponentOrder = ExponentOrder::LogRatioFirst;
/// Order of the complex FSZ sampler (`vmc_make_sample_fsz`), C `VMCMakeSample_fsz`.
pub const COMPLEX_FSZ_SAMPLER_ORDER: ExponentOrder = ExponentOrder::LogRatioFirst;
/// Order of the complex normal sampler (`vmc_make_sample`), C `VMCMakeSample`. The
/// `one_move` scaffolds follow it too.
pub const COMPLEX_SAMPLER_ORDER: ExponentOrder = ExponentOrder::LeftToRight;

/// Compute the upstream Metropolis acceptance weight.
///
/// `log_proj_delta` is real-valued. `log_rbm_delta` is complex in the
/// upstream but only its real part is included in `x`. `log_ip_new` and
/// `log_ip_old` are the complex projected inner-product logs. `order` is the
/// order of the caller's C sampler.
pub fn metropolis_weight(
    order: ExponentOrder,
    log_proj_delta: f64,
    log_rbm_delta: Complex64,
    log_ip_new: Complex64,
    log_ip_old: Complex64,
) -> f64 {
    let x = log_proj_delta + log_rbm_delta.re;
    let exponent = match order {
        ExponentOrder::LeftToRight => 2.0 * ((x + log_ip_new.re) - log_ip_old.re),
        // The real part of the complex difference is the difference of the real parts.
        ExponentOrder::LogRatioFirst => 2.0 * (x + (log_ip_new.re - log_ip_old.re)),
    };
    let weight = mvmc_expert_parsers::utils::c_math::exp(exponent);
    if weight.is_finite() {
        weight
    } else {
        -1.0
    }
}

/// Compute [`metropolis_weight`], draw `genrand_real2()`, and return
/// the comparison result. The RNG draw order matches Julia's
/// `r_metro = rng_real2(rng)` exactly.
pub fn metropolis_decision(
    order: ExponentOrder,
    log_proj_delta: f64,
    log_rbm_delta: Complex64,
    log_ip_new: Complex64,
    log_ip_old: Complex64,
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> MetropolisDecision {
    let weight = metropolis_weight(order, log_proj_delta, log_rbm_delta, log_ip_new, log_ip_old);
    let draw = crate::sampling::driver::trace::draw_real2(rng);
    crate::sampling::driver::trace::record_decision(weight, draw);
    // genrand_real2 is an exact dyadic conversion of this consumed u32.
    // Recording it does not draw again or infer a count from RNG snapshots.
    crate::sampling::driver::trace::record(
        7,
        &[i64::from(weight > draw), (draw * 4294967296.0) as i64],
    );
    MetropolisDecision {
        weight,
        draw,
        accepted: weight > draw,
    }
}

/// The decision of the real sampler while the sampler repair is on (#743; C
/// `vmcmake_real.c` of `98478590`).
///
/// It draws `genrand_real2()` once, as the ordinary decision does, and decides in log
/// space with C's parentheses ([`repair_log_accept`](crate::sampling::repair::repair_log_accept)).
/// `projection_ratio` is C's `x`, the projection log ratio plus the real RBM log ratio.
/// Returns the decision, whose `weight` is clipped to `-1` when non-finite, and C's
/// unclipped `w` for the drift diagnostics. The trace records the same events as
/// [`metropolis_decision`], with the log-space result as the accept flag.
pub fn repair_metropolis_decision(
    old_log: f64,
    proposed_log: f64,
    projection_ratio: f64,
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> (MetropolisDecision, f64) {
    let ratio =
        crate::sampling::repair::real_acceptance_ratio(old_log, proposed_log, projection_ratio);
    let weight = if ratio.is_finite() { ratio } else { -1.0 };
    let draw = crate::sampling::driver::trace::draw_real2(rng);
    let accepted =
        crate::sampling::repair::repair_log_accept(old_log, proposed_log, projection_ratio, draw);
    crate::sampling::driver::trace::record_decision(weight, draw);
    crate::sampling::driver::trace::record(7, &[i64::from(accepted), (draw * 4294967296.0) as i64]);
    (
        MetropolisDecision {
            weight,
            draw,
            accepted,
        },
        ratio,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_expert_parsers::utils::c_math::exp;

    /// A generator that returns one fixed word, so `genrand_real2` gives `word / 2^32`.
    struct FixedWordRng {
        word: u32,
        consumed: u128,
    }

    impl crate::sampling::rng::SamplingRng for FixedWordRng {
        fn gen_rand32(&mut self) -> u32 {
            self.consumed += 1;
            self.word
        }
        fn words_consumed(&self) -> u128 {
            self.consumed
        }
        fn dump_rand32(&self, out: &mut [u32]) {
            out.fill(self.word);
        }
    }

    /// The C expressions, written out with C's parentheses. `x` is the real term of the
    /// sampler (projection, plus the RBM real part where Rust adds it).
    fn c_real_weight(x: f64, new: f64, old: f64) -> f64 {
        // vmcmake_real.c:185: w = exp(2.0 * (x + (logIpNew - logIpOld)));
        exp(2.0 * (x + (new - old)))
    }
    fn c_fsz_weight(x: f64, new: Complex64, old: Complex64) -> f64 {
        // vmcmake_fsz.c:238: w = exp(2.0*(x+creal(logIpNew-logIpOld)));
        exp(2.0 * (x + (new - old).re))
    }
    fn c_complex_weight(x: f64, new: Complex64, old: Complex64) -> f64 {
        // vmcmake.c:203: w = exp(2.0*(creal(x+logIpNew-logIpOld))); x is double complex.
        exp(2.0 * (Complex64::new(x, 0.0) + new - old).re)
    }

    /// `x = -0.5` and `logIpNew = logIpOld = 1e16` (the example of #744). Subtracting the
    /// logs first gives `exp(-1)`; left to right, `-0.5 + 1e16` rounds to `1e16` and the
    /// exponent becomes 0.
    const X: f64 = -0.5;
    const BIG: Complex64 = Complex64::new(1.0e16, 0.0);
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);

    #[test]
    fn the_two_orders_differ_on_cancelling_large_logs() {
        let first = metropolis_weight(ExponentOrder::LogRatioFirst, X, ZERO, BIG, BIG);
        let left = metropolis_weight(ExponentOrder::LeftToRight, X, ZERO, BIG, BIG);
        // Same operations as the C transcriptions, so the values are bit-equal.
        assert_eq!(first, exp(-1.0));
        assert_eq!(left, 1.0);
    }

    #[test]
    fn left_to_right_order_keeps_the_complex_normal_c_sum() {
        // (1e16 + (-1e16)) - (-1) = 1 left to right; subtracting first loses the 1.
        let new = Complex64::new(-1.0e16, 0.0);
        let old = Complex64::new(-1.0, 0.0);
        let left = metropolis_weight(ExponentOrder::LeftToRight, 1.0e16, ZERO, new, old);
        let first = metropolis_weight(ExponentOrder::LogRatioFirst, 1.0e16, ZERO, new, old);
        assert_eq!(left, exp(2.0));
        assert_eq!(left, c_complex_weight(1.0e16, new, old));
        assert_eq!(first, 1.0);
    }

    #[test]
    fn rbm_real_part_joins_x_before_the_log_amplitudes() {
        // x = proj + re(rbm) in both orders; the imaginary part of the RBM ratio is ignored.
        let rbm = Complex64::new(0.25, 7.0);
        let new = Complex64::new(3.0, 1.0);
        let old = Complex64::new(2.5, -4.0);
        let x = -0.75 + rbm.re;
        assert_eq!(
            metropolis_weight(ExponentOrder::LogRatioFirst, -0.75, rbm, new, old),
            c_fsz_weight(x, new, old)
        );
        assert_eq!(
            metropolis_weight(ExponentOrder::LeftToRight, -0.75, rbm, new, old),
            c_complex_weight(x, new, old)
        );
    }

    /// For each sampler, the fixed input of #744 with a draw of 0.5 is accepted or rejected
    /// as its C sampler decides, with one draw.
    #[test]
    fn each_sampler_decides_the_cancelling_input_as_its_c_sampler() {
        let half = 1u32 << 31; // genrand_real2 = 0.5 exactly
        let cases = [
            (
                "real normal",
                REAL_SAMPLER_ORDER,
                c_real_weight(X, BIG.re, BIG.re),
            ),
            (
                "complex FSZ",
                COMPLEX_FSZ_SAMPLER_ORDER,
                c_fsz_weight(X, BIG, BIG),
            ),
            (
                "complex normal",
                COMPLEX_SAMPLER_ORDER,
                c_complex_weight(X, BIG, BIG),
            ),
        ];
        for (sampler, order, c_weight) in cases {
            let mut rng = FixedWordRng {
                word: half,
                consumed: 0,
            };
            let decision = metropolis_decision(order, X, ZERO, BIG, BIG, &mut rng);
            assert_eq!(decision.draw, 0.5, "{sampler}");
            assert_eq!(decision.weight, c_weight, "{sampler}");
            assert_eq!(decision.accepted, c_weight > 0.5, "{sampler}");
            assert_eq!(rng.consumed, 1, "{sampler}: one draw per proposal");
        }
        // C rejects in the real and FSZ samplers (w = exp(-1)) and accepts in the complex
        // normal sampler (w = 1).
        assert!(c_real_weight(X, BIG.re, BIG.re) < 0.5);
        assert!(c_complex_weight(X, BIG, BIG) > 0.5);
    }

    #[test]
    fn nonfinite_weight_is_rejected() {
        for order in [ExponentOrder::LeftToRight, ExponentOrder::LogRatioFirst] {
            let w = metropolis_weight(order, 1.0e308, ZERO, ZERO, ZERO);
            assert_eq!(w, -1.0);
        }
    }

    #[test]
    fn decision_draws_from_sfmt_real2() {
        let mut rng = Sfmt19937Rng::new(42);
        let decision =
            metropolis_decision(ExponentOrder::LeftToRight, 0.0, ZERO, ZERO, ZERO, &mut rng);
        assert_eq!(decision.weight, 1.0);
        assert!(decision.draw >= 0.0 && decision.draw < 1.0);
        assert!(decision.accepted);
    }
}
