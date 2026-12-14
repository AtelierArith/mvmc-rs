//! mVMC 1.5.0 near_zero_guide.c and the per-bin vmccal.c diagnostics.
use crate::reducer::Reducer;
use mvmc_expert_parsers::ExpertModeData;
use std::ops::Range;

/// P = sum Re(w_q) pf_q and A = sum |Re(w_q) pf_q|. Sampling reduces
/// both in one operation, measurement uses all QPs on the measuring rank.
pub(crate) fn sums(data: &ExpertModeData, pf: &[f64], range: Range<usize>) -> [f64; 2] {
    let mut totals = [0.0; 2];
    if let Some(weights) = &data.qp_weights {
        for (weight, pf_q) in weights
            .qp_full_weight
            .iter()
            .zip(pf)
            .take(range.end)
            .skip(range.start)
        {
            let term = weight.re * pf_q;
            totals[0] += term;
            totals[1] += term.abs();
        }
    }
    totals
}

pub(crate) fn log_guide([p, a]: [f64; 2], eps: f64) -> f64 {
    p.abs().max(eps.sqrt() * a).ln()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GuideStats {
    pub samples: f64,
    floored: f64,
    exact_zero: f64,
    pub skipped: f64,
    sum_w: f64,
    sum_w2: f64,
    min_w: f64,
    max_ratio: f64,
}

impl Default for GuideStats {
    fn default() -> Self {
        Self {
            samples: 0.0,
            floored: 0.0,
            exact_zero: 0.0,
            skipped: 0.0,
            sum_w: 0.0,
            sum_w2: 0.0,
            min_w: f64::INFINITY,
            max_ratio: 0.0,
        }
    }
}

impl GuideStats {
    /// Count a valid refactor before the separate energy and LSLQ checks.
    pub fn weight(
        &mut self,
        [p, a]: [f64; 2],
        eps: f64,
        log_proj: f64,
        stored: f64,
    ) -> Option<f64> {
        let abs = p.abs();
        if abs < eps.sqrt() * a {
            self.floored += 1.0;
        }
        if abs == 0.0 {
            self.exact_zero += 1.0;
            self.min_w = 0.0;
            return None;
        }
        let w = (2.0 * (abs.ln() + log_proj) - stored).exp();
        if !w.is_finite() || w == 0.0 {
            self.skipped += 1.0;
            return None;
        }
        self.sum_w += w;
        self.sum_w2 += w * w;
        self.min_w = self.min_w.min(w);
        self.max_ratio = self.max_ratio.max(a / abs);
        Some(w)
    }

    /// WeightAverageNearZeroGuide sums six fields. Only the output rank
    /// consumes the extrema so gather those two scalars to that rank.
    pub fn reduce<R: Reducer + ?Sized>(&mut self, reducer: &R) -> Result<(), String> {
        if reducer.reduction_size() <= 1 {
            return Ok(());
        }
        let mut totals = [
            self.samples,
            self.floored,
            self.exact_zero,
            self.skipped,
            self.sum_w,
            self.sum_w2,
        ];
        reducer.allreduce_sum_f64(&mut totals);
        [
            self.samples,
            self.floored,
            self.exact_zero,
            self.skipped,
            self.sum_w,
            self.sum_w2,
        ] = totals;
        if let Some(extrema) = reducer.gather_f64_to_root(&[self.min_w, self.max_ratio])? {
            for &[minimum, maximum] in extrema.as_chunks::<2>().0 {
                self.min_w = self.min_w.min(minimum);
                self.max_ratio = self.max_ratio.max(maximum);
            }
        }
        Ok(())
    }

    pub fn diagnostic(self, eps: f64) -> String {
        use super::support::format_c_space_e18 as field;
        if self.exact_zero != 0.0 || self.skipped != 0.0 {
            eprintln!("warning: near-zero guide bin has {:.0} exact-zero and {:.0} numerical-skip samples; do not use its Lanczos moments", self.exact_zero, self.skipped);
        }
        format!(
            "{}  {:.0}  {:.0}  {:.0}  {:.0} {} {} {} {}\n",
            field(eps),
            self.samples,
            self.floored,
            self.exact_zero,
            self.skipped,
            field(self.sum_w),
            field(self.sum_w2),
            field(self.min_w),
            field(self.max_ratio)
        )
    }
}

/// Format a device-reduced bin with the same extrema, counters and warning
/// as the CPU path. Fields follow the eight columns after epsilon in nzguide.
pub fn format_guide_diagnostic(eps: f64, fields: [f64; 8]) -> String {
    let [samples, floored, exact_zero, skipped, sum_w, sum_w2, min_w, max_ratio] = fields;
    GuideStats {
        samples,
        floored,
        exact_zero,
        skipped,
        sum_w,
        sum_w2,
        min_w,
        max_ratio,
    }
    .diagnostic(eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_comparison::assert_close;

    #[test]
    fn cancellation_is_sampleable_but_has_zero_measurement_weight() {
        let mut stats = GuideStats::default();
        assert_close(
            log_guide([0.0, 2.0], 1e-6),
            0.002_f64.ln(),
            1e-15,
            0.0,
            "P=0, A=2",
        );
        assert_eq!(log_guide([0.0, 0.0], 1e-6), f64::NEG_INFINITY);
        assert!(stats.weight([0.0, 2.0], 1e-6, 0.0, 0.0).is_none());
        assert!(stats.weight([1.0, 1.0], 1e-6, 0.0, 1e4).is_none());
        assert_eq!(
            (stats.floored, stats.exact_zero, stats.skipped),
            (1.0, 1.0, 1.0)
        );
        assert_eq!(stats.min_w, 0.0);
    }

    #[test]
    fn guide_weight_corrects_for_the_sampling_floor_and_projection() {
        let mut stats = GuideStats::default();
        let stored = 2.0 * (0.7 + log_guide([-0.25, 1.0], 0.25));
        let w = stats.weight([-0.25, 1.0], 0.25, 0.7, stored).unwrap();
        assert_close(w, 0.25, 1e-15, 0.0, "P²/(eps*A²)");
        assert_close(stats.max_ratio, 4.0, 1e-15, 0.0, "A/|P|");
        assert_close(stats.sum_w2, 0.0625, 1e-15, 0.0, "sum squared weights");
    }
}
