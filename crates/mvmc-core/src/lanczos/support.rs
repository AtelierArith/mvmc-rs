//! Support audit of the first and second Lanczos steps (#743, #809).
//!
//! C mVMC 1.5.0 `physcal_lanczos2.c:61-402` provides the same recording,
//! analysis and diagnostic format for both steps. Step two additionally
//! requires the third-power anchor and its block error.
//!
//! The Lanczos estimate splits `<psi|A B|psi>` into a bra and a ket part. Both splits
//! agree only if the omitted configurations do not contribute; for a state with nodes
//! the estimate stays biased with infinitely many samples
//! (`extern/mVMC-develop/doc/en/source/algorithm.rst`, lines 331-341). The audit
//! compares `M02 = <F0* F2>` with `M11 = <F1* F1>` (and, for a second step,
//! `M03` with `M12`) using block standard errors. It checks a necessary condition only.
//!
//! Each sample is a row of [`SUPPORT_SAMPLE_WIDTH`] doubles, the layout C gathers over
//! MPI in rank order. Arithmetic follows C: a real factor scales both parts of a
//! complex value, complex products are `(ac - bd, ad + bc)`, a complex value divided by
//! a real one divides both parts, and moduli are `hypot`.

use mvmc_expert_parsers::utils::c_math;
use num_complex::Complex64;

/// C `POWER_LANCZOS_SUPPORT_SAMPLE_WIDTH`: doubles per recorded sample.
pub const SUPPORT_SAMPLE_WIDTH: usize = 10;
/// C `POWER_LANCZOS_SUPPORT_MIN_SAMPLES`: fewer valid samples are inconclusive.
pub const SUPPORT_MIN_SAMPLES: usize = 32;
/// C `POWER_LANCZOS_SUPPORT_MAX_BLOCKS`: at most this many blocks of at least 8 samples.
pub const SUPPORT_MAX_BLOCKS: usize = 16;
/// C `POWER_LANCZOS_SUPPORT_RELATIVE_TOLERANCE`: the smallest relative difference that
/// can be a mismatch.
pub const SUPPORT_RELATIVE_TOLERANCE: f64 = 1.0e-8;
/// C `POWER_LANCZOS_SUPPORT_SCORE_TOLERANCE`: block standard errors for a mismatch.
pub const SUPPORT_SCORE_TOLERANCE: f64 = 4.5;
/// C `POWER_LANCZOS_SUPPORT_UNRESOLVED_RELATIVE_TOLERANCE`: a relative difference this
/// large that is not significant is inconclusive, not a pass.
pub const SUPPORT_UNRESOLVED_RELATIVE_TOLERANCE: f64 = 0.5;

const VALID: usize = 0;
const WEIGHT: usize = 1;
const M02: usize = 2;
const M11: usize = 4;
const M03: usize = 6;
const M12: usize = 8;

/// One recorded sample: valid flag, weight, then `M02`, `M11`, `M03`, `M12` as
/// real and imaginary parts. A zero row (zero weight) is not counted.
pub type SupportSample = [f64; SUPPORT_SAMPLE_WIDTH];

/// Why a sample cannot be recorded (C `Lanczos2SolveStatus`); C stops the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportSampleError {
    /// Not 3 or 4 powers, or a negative or non-finite weight.
    InvalidArgument,
    /// A power or a weighted product is not finite.
    NonfiniteMoment,
}

impl SupportSampleError {
    /// C `Lanczos2SolveError`.
    pub fn c_message(self) -> &'static str {
        match self {
            Self::InvalidArgument => "invalid Lanczos2 solver argument",
            Self::NonfiniteMoment => "Lanczos2 moment or transformed matrix is not finite",
        }
    }
}

impl std::fmt::Display for SupportSampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.c_message())
    }
}

impl std::error::Error for SupportSampleError {}

/// The result of the audit (C `PowerLanczosSupportStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportStatus {
    /// The compared moments agree within the block errors.
    Pass,
    /// A difference of at least `1e-8` relative and 4.5 block standard errors.
    Mismatch,
    /// Too few samples, or a large relative difference that is not significant.
    Inconclusive,
    /// Invalid or non-finite data.
    Invalid,
}

impl SupportStatus {
    /// C `PowerLanczosSupportStatusName`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Mismatch => "mismatch",
            Self::Inconclusive => "inconclusive",
            Self::Invalid => "invalid",
        }
    }

    /// C enum value, broadcast from rank 0.
    pub fn c_code(self) -> i32 {
        match self {
            Self::Pass => 0,
            Self::Mismatch => 1,
            Self::Inconclusive => 2,
            Self::Invalid => 3,
        }
    }

    /// Status of a broadcast [`SupportStatus::c_code`].
    pub fn from_c_code(code: i64) -> Option<Self> {
        [
            Self::Pass,
            Self::Mismatch,
            Self::Inconclusive,
            Self::Invalid,
        ]
        .into_iter()
        .find(|status| i64::from(status.c_code()) == code)
    }
}

/// `NLanczosSupportMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportMode {
    /// `0`, the default: any result other than pass stops the run before the solve.
    Strict,
    /// `1`: warn and continue.
    Experimental,
}

impl SupportMode {
    /// The `NLanczosSupportMode` value, or `None` for any value C rejects.
    pub fn from_modpara(value: i64) -> Option<Self> {
        match value {
            0 => Some(Self::Strict),
            1 => Some(Self::Experimental),
            _ => None,
        }
    }

    /// The `mode=` field of `zvo_ls_support_NNN.dat`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Experimental => "experimental",
        }
    }
}

/// The `quality=` field of `zvo_ls_support_NNN.dat`.
pub fn support_quality(status: SupportStatus, mode: SupportMode) -> &'static str {
    match (status, mode) {
        (SupportStatus::Pass, _) => "support-check-passed-not-proof",
        (_, SupportMode::Experimental) => "biased-diagnostic-only",
        (_, SupportMode::Strict) => "invalid-biased-estimator",
    }
}

/// C `"% .18e"` as glibc prints it, including ` nan`/`-nan` (the sign bit of the NaN)
/// and ` inf`/`-inf`. `crate::io::CDouble` prints a NaN as `NaN`.
pub fn format_c_space_e18(value: f64) -> String {
    if value.is_nan() {
        return if value.is_sign_negative() {
            "-nan"
        } else {
            " nan"
        }
        .to_owned();
    }
    crate::io::format_c_double(value)
}

/// C `"%.6e"` as glibc prints it (`nan`, `-nan`, `inf`, `-inf`; two exponent digits).
pub fn format_c_e6(value: f64) -> String {
    crate::io::format_c_e(value, 6)
}

/// The contents of `zvo_ls_support_NNN.dat` (develop `WritePowerLanczosSupportDiagnostic`,
/// physcal_lanczos2.c:356-402): a header with the step, mode, result and quality, the
/// column names, and one row of values.
pub fn format_support_diagnostic(step: i64, mode: SupportMode, d: &SupportDiagnostic) -> String {
    let values = [
        d.total_weight,
        d.effective_sample_count,
        d.m02.re,
        d.m02.im,
        d.m11.re,
        d.m11.im,
        d.delta2.re,
        d.delta2.im,
        d.relative_difference2,
        d.standard_error2,
        d.score2,
        d.m03.re,
        d.m03.im,
        d.m12.re,
        d.m12.im,
        d.delta3.re,
        d.delta3.im,
        d.relative_difference3,
        d.standard_error3,
        d.score3,
    ];
    let mut out = format!(
        "# mVMC power_lanczos_support v1 step={step} mode={} result={} quality={} \
         scope=necessary-not-sufficient\n\
         # sample_count block_count total_weight effective_sample_count \
         M02_re M02_im M11_re M11_im delta2_re delta2_im \
         relative_difference2 standard_error2 score2 \
         M03_re M03_im M12_re M12_im delta3_re delta3_im \
         relative_difference3 standard_error3 score3\n\
         {} {}",
        mode.name(),
        d.status.name(),
        support_quality(d.status, mode),
        d.sample_count,
        d.block_count,
    );
    for value in values {
        out.push(' ');
        out.push_str(&format_c_space_e18(value));
    }
    out.push('\n');
    out
}

/// The message C prints on rank 0 when the audit does not pass (average.c:107-118),
/// without the newline: `Error` in strict mode, `Warning` in experimental mode.
pub fn support_failure_message(mode: SupportMode, d: &SupportDiagnostic) -> String {
    format!(
        "{}: power-Lanczos support {}: M02-M11=({},{}), score={}, M03-M12=({},{}), \
         score={}, samples={}.",
        match mode {
            SupportMode::Strict => "Error",
            SupportMode::Experimental => "Warning",
        },
        d.status.name(),
        format_c_e6(d.delta2.re),
        format_c_e6(d.delta2.im),
        format_c_e6(d.score2),
        format_c_e6(d.delta3.re),
        format_c_e6(d.delta3.im),
        format_c_e6(d.score3),
        d.sample_count,
    )
}

/// C `PowerLanczosSupportDiagnostic`: the audit result and the values written to
/// `zvo_ls_support_NNN.dat`. Fields not reached before an early return keep their
/// cleared values (zero counts, NaN statistics), as in C.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupportDiagnostic {
    /// Result.
    pub status: SupportStatus,
    /// Whether the second-step anchors `M03`, `M12` are compared.
    pub has_third_anchor: bool,
    /// Valid samples.
    pub sample_count: usize,
    /// Blocks used for the standard errors.
    pub block_count: usize,
    /// Sum of the valid weights.
    pub total_weight: f64,
    /// `(sum w)^2 / sum w^2`.
    pub effective_sample_count: f64,
    /// Weighted mean of `F0* F2`.
    pub m02: Complex64,
    /// Weighted mean of `F1* F1`.
    pub m11: Complex64,
    /// Weighted mean of `F0* F3` (NaN without a third anchor).
    pub m03: Complex64,
    /// Weighted mean of `F1* F2` (NaN without a third anchor).
    pub m12: Complex64,
    /// `M02 - M11`.
    pub delta2: Complex64,
    /// `M03 - M12`.
    pub delta3: Complex64,
    /// `|delta2| / max(|M02|, |M11|)`.
    pub relative_difference2: f64,
    /// `|delta3| / max(|M03|, |M12|)`.
    pub relative_difference3: f64,
    /// Block standard error of `delta2`.
    pub standard_error2: f64,
    /// Block standard error of `delta3`.
    pub standard_error3: f64,
    /// `|delta2|` in block standard errors (with a rounding floor).
    pub score2: f64,
    /// `|delta3|` in block standard errors (with a rounding floor).
    pub score3: f64,
}

impl SupportDiagnostic {
    /// C `ClearSupportDiagnostic`.
    fn cleared(has_third_anchor: bool) -> Self {
        let nan = Complex64::new(f64::NAN, f64::NAN);
        Self {
            status: SupportStatus::Invalid,
            has_third_anchor,
            sample_count: 0,
            block_count: 0,
            total_weight: 0.0,
            effective_sample_count: 0.0,
            m02: nan,
            m11: nan,
            m03: nan,
            m12: nan,
            delta2: nan,
            delta3: nan,
            relative_difference2: f64::NAN,
            relative_difference3: f64::NAN,
            standard_error2: f64::NAN,
            standard_error3: f64::NAN,
            score2: f64::NAN,
            score3: f64::NAN,
        }
    }
}

/// C `!(value > 0.0)`: also true for NaN.
fn not_positive(value: f64) -> bool {
    value.is_nan() || value <= 0.0
}

fn finite(value: Complex64) -> bool {
    value.re.is_finite() && value.im.is_finite()
}

/// C `cabs`.
fn modulus(value: Complex64) -> f64 {
    c_math::hypot(value.re, value.im)
}

/// C `weight * conj(value)`: a real factor scales both parts.
fn weighted_conjugate(weight: f64, value: Complex64) -> Complex64 {
    Complex64::new(weight * value.re, weight * -value.im)
}

fn sample_value(sample: &SupportSample, index: usize) -> Complex64 {
    Complex64::new(sample[index], sample[index + 1])
}

/// C `RecordPowerLanczosSupportSampleComplex`: the row of one sample with weight
/// `weight` and local powers `power` (`F0, F1, F2` and, for a second step, `F3`).
///
/// A zero weight gives a zero row, which is not counted. For the first Lanczos step
/// the powers are `lslq[0]`, `lslq[1]` and `lslq[3]` (C `vmccal.c`
/// `RecordPowerLanczosSupportLSLQSample`).
pub fn record_support_sample_complex(
    power: &[Complex64],
    weight: f64,
) -> Result<SupportSample, SupportSampleError> {
    if !(power.len() == 3 || power.len() == 4) || !weight.is_finite() || weight < 0.0 {
        return Err(SupportSampleError::InvalidArgument);
    }
    if weight == 0.0 {
        return Ok([0.0; SUPPORT_SAMPLE_WIDTH]);
    }
    if !power.iter().copied().all(finite) {
        return Err(SupportSampleError::NonfiniteMoment);
    }
    let zero = Complex64::new(0.0, 0.0);
    let m02 = weighted_conjugate(weight, power[0]) * power[2];
    let m11 = weighted_conjugate(weight, power[1]) * power[1];
    let (m03, m12) = if power.len() == 4 {
        (
            weighted_conjugate(weight, power[0]) * power[3],
            weighted_conjugate(weight, power[1]) * power[2],
        )
    } else {
        (zero, zero)
    };
    if ![m02, m11, m03, m12].into_iter().all(finite) {
        return Err(SupportSampleError::NonfiniteMoment);
    }
    Ok([
        1.0, weight, m02.re, m02.im, m11.re, m11.im, m03.re, m03.im, m12.re, m12.im,
    ])
}

/// C `RecordPowerLanczosSupportSampleReal`: the real powers as complex values with a
/// zero imaginary part, then [`record_support_sample_complex`].
pub fn record_support_sample_real(
    power: &[f64],
    weight: f64,
) -> Result<SupportSample, SupportSampleError> {
    let mut complex = [Complex64::new(0.0, 0.0); 5];
    let count = power.len().min(complex.len());
    for (slot, &value) in complex.iter_mut().zip(power) {
        *slot = Complex64::new(value, 0.0);
    }
    record_support_sample_complex(&complex[..count], weight)
}

/// C `RelativeResidual`.
fn relative_residual(numerator: f64, scale: f64) -> f64 {
    numerator / scale.max(f64::MIN_POSITIVE)
}

/// C `ComplexBlockStandardError`.
fn complex_block_standard_error(values: &[Complex64]) -> f64 {
    let count = values.len();
    if count < 2 {
        return f64::NAN;
    }
    let mut mean = Complex64::new(0.0, 0.0);
    for &value in values {
        mean += value;
    }
    mean /= count as f64;
    let mut sum_squared = 0.0;
    for &value in values {
        let residual = modulus(value - mean);
        sum_squared += residual * residual;
    }
    (sum_squared / (count as f64 * (count - 1) as f64)).sqrt()
}

/// C `AnalyzePowerLanczosSupport` over the gathered rows, in rank-major order.
///
/// Valid rows are split, in order, into `min(n / 8, 16)` blocks; row `i` of the `n`
/// valid ones goes to block `i * blocks / n`. A row flag other than 0 or 1, a
/// non-finite field or a non-positive weight in a valid row makes the result invalid.
pub fn analyze_support<'a, I>(samples: I, has_third_anchor: bool) -> SupportDiagnostic
where
    I: IntoIterator<Item = &'a SupportSample>,
    I::IntoIter: Clone,
{
    let samples = samples.into_iter();
    let mut d = SupportDiagnostic::cleared(has_third_anchor);
    if samples.clone().next().is_none() {
        return d;
    }
    let mut valid_count = 0_usize;
    for sample in samples.clone() {
        if sample[VALID] == 0.0 {
            continue;
        }
        if sample[VALID] != 1.0 {
            return d;
        }
        if !sample[WEIGHT..].iter().all(|value| value.is_finite()) {
            return d;
        }
        if not_positive(sample[WEIGHT]) {
            return d;
        }
        valid_count += 1;
    }
    d.sample_count = valid_count;
    if valid_count < SUPPORT_MIN_SAMPLES {
        d.status = SupportStatus::Inconclusive;
        return d;
    }
    let block_count = (valid_count / 8).min(SUPPORT_MAX_BLOCKS);
    if block_count < 4 {
        d.status = SupportStatus::Inconclusive;
        return d;
    }
    d.block_count = block_count;

    let mut totals = [Complex64::ZERO; 4];
    let mut block_weight = [0.0_f64; SUPPORT_MAX_BLOCKS];
    // One contiguous column per block, in the same order as the device sums.
    let mut blocks = [[Complex64::ZERO; 4]; SUPPORT_MAX_BLOCKS];
    let (mut sum_weight, mut sum_weight_squared) = (0.0_f64, 0.0_f64);
    let mut valid_index = 0_usize;
    for sample in samples {
        if sample[VALID] == 0.0 {
            continue;
        }
        let weight = sample[WEIGHT];
        let block = (valid_index * block_count / valid_count).min(block_count - 1);
        sum_weight += weight;
        sum_weight_squared += weight * weight;
        let moments = [M02, M11, M03, M12].map(|k| sample_value(sample, k));
        for (total, value) in totals.iter_mut().zip(moments) {
            *total += value;
        }
        block_weight[block] += weight;
        for (sum, value) in blocks[block].iter_mut().zip(moments) {
            *sum += value;
        }
        valid_index += 1;
    }
    finish_support(
        d,
        sum_weight,
        sum_weight_squared,
        totals,
        &block_weight,
        &blocks[..block_count],
    )
}

/// Analyze device sums of unit-weight rows in the ordinal partition of
/// [`analyze_support`]. Supply M02, M11 for the first step and append M03,
/// M12 for the second step. All sums use the original, unshifted powers.
pub fn analyze_unit_support_blocks<T: Copy + Into<Complex64>, const N: usize>(
    samples: usize,
    totals: [T; N],
    blocks: &[[T; N]],
) -> SupportDiagnostic {
    if samples == 0 {
        return SupportDiagnostic::cleared(N == 4);
    }
    let count = (samples / 8).min(SUPPORT_MAX_BLOCKS);
    let start = |b: usize| (b as u128 * samples as u128).div_ceil(count as u128);
    let mut weights = [0.; SUPPORT_MAX_BLOCKS];
    for (b, weight) in weights[..count].iter_mut().enumerate() {
        *weight = (start(b + 1) - start(b)) as f64;
    }
    analyze_weighted_support_blocks(samples, [samples as f64; 2], totals, blocks, &weights)
}

/// Analyze M02, M11 and optional M03, M12 device sums with positive weights.
/// Exclude zero and skipped rows before partitioning by valid ordinal.
/// The weight pair contains the sum and the sum of squares. The device
/// supplies one column per block in a compact `[N, block_count]` table.
pub fn analyze_weighted_support_blocks<T: Copy + Into<Complex64>, const N: usize>(
    samples: usize,
    weight_sums: [f64; 2],
    totals: [T; N],
    blocks: &[[T; N]],
    weights: &[f64; SUPPORT_MAX_BLOCKS],
) -> SupportDiagnostic {
    let mut d = SupportDiagnostic::cleared(N == 4);
    if !matches!(N, 2 | 4) || !totals.into_iter().all(|x| finite(x.into())) {
        return d;
    }
    d.sample_count = samples;
    if samples < SUPPORT_MIN_SAMPLES {
        d.status = SupportStatus::Inconclusive;
        return d;
    }
    let count = (samples / 8).min(SUPPORT_MAX_BLOCKS);
    if blocks.len() != count {
        return d;
    }
    d.block_count = count;
    finish_support(d, weight_sums[0], weight_sums[1], totals, weights, blocks)
}

fn finish_support<T: Copy + Into<Complex64>, const N: usize>(
    mut d: SupportDiagnostic,
    sum_weight: f64,
    sum_weight_squared: f64,
    totals: [T; N],
    block_weight: &[f64; SUPPORT_MAX_BLOCKS],
    blocks: &[[T; N]],
) -> SupportDiagnostic {
    // The first step omits M03 and M12. Promote just the current column.
    let moments = |column: [T; N]| {
        let mut values = [Complex64::ZERO; 4];
        for (value, sum) in values.iter_mut().zip(column) {
            *value = sum.into();
        }
        values
    };
    let [total_m02, total_m11, total_m03, total_m12] = moments(totals);
    let block_count = d.block_count;
    let zero = Complex64::ZERO;
    if !sum_weight.is_finite()
        || !sum_weight_squared.is_finite()
        || not_positive(sum_weight)
        || not_positive(sum_weight_squared)
        || ![total_m02, total_m11, total_m03, total_m12]
            .into_iter()
            .all(finite)
    {
        return d;
    }
    d.total_weight = sum_weight;
    d.effective_sample_count = sum_weight * sum_weight / sum_weight_squared;
    d.m02 = total_m02 / sum_weight;
    d.m11 = total_m11 / sum_weight;
    d.m03 = total_m03 / sum_weight;
    d.m12 = total_m12 / sum_weight;
    d.delta2 = d.m02 - d.m11;
    d.delta3 = d.m03 - d.m12;
    d.relative_difference2 =
        relative_residual(modulus(d.delta2), modulus(d.m02).max(modulus(d.m11)));
    d.relative_difference3 =
        relative_residual(modulus(d.delta3), modulus(d.m03).max(modulus(d.m12)));
    if !d.effective_sample_count.is_finite()
        || ![d.m02, d.m11, d.m03, d.m12, d.delta2, d.delta3]
            .into_iter()
            .all(finite)
        || !d.relative_difference2.is_finite()
        || !d.relative_difference3.is_finite()
    {
        return d;
    }

    let mut block_delta2 = [zero; SUPPORT_MAX_BLOCKS];
    let mut block_delta3 = [zero; SUPPORT_MAX_BLOCKS];
    for (block, &column) in blocks.iter().enumerate() {
        let values = moments(column);
        if not_positive(block_weight[block]) || !values.into_iter().all(finite) {
            return d;
        }
        let [m02, m11, m03, m12] = values;
        block_delta2[block] = (m02 - m11) / block_weight[block];
        block_delta3[block] = (m03 - m12) / block_weight[block];
    }
    d.standard_error2 = complex_block_standard_error(&block_delta2[..block_count]);
    d.standard_error3 = complex_block_standard_error(&block_delta3[..block_count]);
    if !d.standard_error2.is_finite() || !d.standard_error3.is_finite() {
        return d;
    }
    let scale2 = modulus(d.m02).max(modulus(d.m11));
    let scale3 = modulus(d.m03).max(modulus(d.m12));
    let floor2 = 256.0 * f64::EPSILON * scale2.max(1.0);
    let floor3 = 256.0 * f64::EPSILON * scale3.max(1.0);
    d.score2 = modulus(d.delta2) / d.standard_error2.max(floor2);
    d.score3 = modulus(d.delta3) / d.standard_error3.max(floor3);
    if !d.score2.is_finite() || !d.score3.is_finite() {
        return d;
    }
    let mismatch2 =
        d.relative_difference2 >= SUPPORT_RELATIVE_TOLERANCE && d.score2 >= SUPPORT_SCORE_TOLERANCE;
    let mismatch3 = d.has_third_anchor
        && d.relative_difference3 >= SUPPORT_RELATIVE_TOLERANCE
        && d.score3 >= SUPPORT_SCORE_TOLERANCE;
    let unresolved2 = d.relative_difference2 >= SUPPORT_UNRESOLVED_RELATIVE_TOLERANCE
        && d.score2 < SUPPORT_SCORE_TOLERANCE;
    let unresolved3 = d.has_third_anchor
        && d.relative_difference3 >= SUPPORT_UNRESOLVED_RELATIVE_TOLERANCE
        && d.score3 < SUPPORT_SCORE_TOLERANCE;
    d.status = if mismatch2 || mismatch3 {
        SupportStatus::Mismatch
    } else if unresolved2 || unresolved3 {
        SupportStatus::Inconclusive
    } else {
        SupportStatus::Pass
    };
    if !d.has_third_anchor {
        let nan = Complex64::new(f64::NAN, f64::NAN);
        d.m03 = nan;
        d.m12 = nan;
        d.delta3 = nan;
        d.relative_difference3 = f64::NAN;
        d.standard_error3 = f64::NAN;
        d.score3 = f64::NAN;
    }
    d
}

#[cfg(test)]
mod tests {
    //! Cases ported from `TestPowerLanczosSupportDiagnostic` in
    //! `extern/mVMC-develop/test/lanczos2_solver_unit.c` (`98478590`), with C's
    //! `1e-15` tolerances, plus the block partition, zero-weight rows and status
    //! boundaries.

    use super::*;
    use crate::numerical_comparison::assert_close;

    /// Expected strings from glibc 2.36 `printf` (Debian 12, aarch64) with `"% .18e"` and
    /// `"%.6e"`, printed on 2026-12-01 by a 9-line C program for these values.
    #[test]
    fn c_formats_match_glibc_printf() {
        let cases = [
            (1.0, " 1.000000000000000000e+00", "1.000000e+00"),
            (-0.0, "-0.000000000000000000e+00", "-0.000000e+00"),
            (12345.678, " 1.234567799999999988e+04", "1.234568e+04"),
            (1e-300, " 1.000000000000000025e-300", "1.000000e-300"),
            (2.5e7, " 2.500000000000000000e+07", "2.500000e+07"),
            (f64::NAN, " nan", "nan"),
            (-f64::NAN, "-nan", "-nan"),
            (f64::INFINITY, " inf", "inf"),
            (f64::NEG_INFINITY, "-inf", "-inf"),
        ];
        for (value, e18, e6) in cases {
            assert_eq!(format_c_space_e18(value), e18, "{value}");
            assert_eq!(format_c_e6(value), e6, "{value}");
        }
    }

    #[test]
    fn complex_device_blocks_preserve_imaginary_support_error() {
        // Four blocks of eight samples. Only Im M02 varies between blocks.
        let rows: Vec<_> = (0..32)
            .map(|i| {
                let h2 = Complex64::new(1., (i / 8) as f64 - 1.);
                record_support_sample_complex(
                    &[Complex64::ONE, Complex64::I, h2, Complex64::ZERO],
                    1.,
                )
                .unwrap()
            })
            .collect();
        let expected = analyze_support(&rows, false);
        let blocks = [-8., 0., 8., 16.].map(|im| [Complex64::new(8., im), Complex64::from(8.)]);
        let got = analyze_unit_support_blocks(
            32,
            [Complex64::new(32., 16.), Complex64::from(32.)],
            &blocks,
        );
        assert_eq!(got.status, expected.status);
        // All inputs and sums are small dyadic values.
        assert_close(got.delta2.im, 0.5, 1e-15, 0., "Im M02");
        assert_close(
            got.standard_error2,
            expected.standard_error2,
            1e-15,
            0.,
            "complex block error",
        );
    }

    #[test]
    fn second_step_device_sums_detect_a_third_anchor_mismatch_on_uneven_blocks() {
        // F1=i, F2=1 gives M02=M11 and M12=-i. Only M03 varies, over
        // blocks of 9, 9, 9 and 8 samples. All raw sums are small integers.
        let rows: Vec<_> = (0..35)
            .map(|i| {
                let h3 = Complex64::new(0., (1 + i * 4 / 35) as f64);
                record_support_sample_complex(
                    &[Complex64::ONE, Complex64::I, Complex64::ONE, h3],
                    1.,
                )
                .unwrap()
            })
            .collect();
        let anchors = |n: f64, im| {
            [
                Complex64::from(n),
                Complex64::from(n),
                Complex64::new(0., im),
                Complex64::new(0., -n),
            ]
        };
        let blocks = [
            anchors(9., 9.),
            anchors(9., 18.),
            anchors(9., 27.),
            anchors(8., 32.),
        ];
        let got = analyze_unit_support_blocks(35, anchors(35., 86.), &blocks);
        let expected = analyze_support(&rows, true);
        assert!(got.has_third_anchor);
        assert_eq!(got.status, SupportStatus::Mismatch);
        assert_eq!(got.status, expected.status);
        assert_close(got.delta2.norm(), 0., 1e-15, 0., "second anchor");
        assert_close(got.delta3.im, 121. / 35., 1e-15, 0., "Im M03-M12");
        assert_close(
            got.standard_error3,
            expected.standard_error3,
            1e-15,
            0.,
            "third anchor block error",
        );
        assert_close(got.score3, expected.score3, 1e-15, 0., "third anchor score");
    }

    #[test]
    fn weighted_device_columns_keep_four_moments_across_five_blocks() {
        // Eight copies of (1, 2, k, 10-k) with weight k in each block k=1..5.
        // Each device column holds (M02, M11, M03, M12). The block differences
        // are k-4 and 10-3k, so the squared standard errors are 1/2 and 9/2.
        let columns = [
            [8., 32., 72., 16.],
            [32., 64., 128., 64.],
            [72., 96., 168., 144.],
            [128., 128., 192., 256.],
            [200., 160., 200., 400.],
        ];
        let mut weights = [0.; SUPPORT_MAX_BLOCKS];
        weights[..5].copy_from_slice(&[8., 16., 24., 32., 40.]);
        let device = analyze_weighted_support_blocks(
            40,
            [120., 440.],
            [440., 480., 760., 880.],
            &columns,
            &weights,
        );
        let rows: Vec<_> = (0..40)
            .map(|i| {
                let k = (i / 8 + 1) as f64;
                record_support_sample_real(&[1., 2., k, 10. - k], k).unwrap()
            })
            .collect();
        for d in [device, analyze_support(&rows, true)] {
            assert_eq!(d.block_count, 5);
            // Exact integer sums followed by division, subtraction and square root.
            let tol = 8. * f64::EPSILON;
            assert_close(d.delta2.re, -1. / 3., tol, 0., "weighted M02-M11");
            assert_close(d.delta3.re, -1., tol, 0., "weighted M03-M12");
            assert_close(d.standard_error2, 0.5_f64.sqrt(), tol, 0., "block error 2");
            assert_close(d.standard_error3, 4.5_f64.sqrt(), tol, 0., "block error 3");
        }
    }

    #[test]
    fn guided_support_uses_valid_row_count_and_individual_block_weights() {
        // Four blocks of eight valid rows. In block b=1..4 each row
        // has weight b, F1=1 and F2=b. The block deltas are 0,1,2,3.
        let mut weights = [0.; SUPPORT_MAX_BLOCKS];
        weights[..4].copy_from_slice(&[8., 16., 24., 32.]);
        let blocks = [[8., 8.], [32., 16.], [72., 24.], [128., 32.]];
        let d = analyze_weighted_support_blocks(32, [80., 240.], [240., 80.], &blocks, &weights);
        assert_eq!((d.sample_count, d.block_count), (32, 4));
        assert_close(d.effective_sample_count, 80. / 3., 1e-15, 0., "guided ESS");
        assert_close(d.delta2.re, 2., 1e-15, 0., "weighted M02-M11");
        assert_close(
            d.standard_error2,
            (5.0_f64 / 12.).sqrt(),
            1e-15,
            0.,
            "weighted block error",
        );
        let empty =
            analyze_weighted_support_blocks(0, [0.; 2], [0.; 2], &[], &[0.; SUPPORT_MAX_BLOCKS]);
        assert_eq!(empty.status, SupportStatus::Inconclusive);
    }

    #[test]
    fn support_file_has_c_header_columns_and_nan_third_anchor() {
        // 40 identical samples: M02 = M11 = 4, a pass with 5 blocks.
        let rows = rows_real(40, |_| vec![1.0, 2.0, 4.0]);
        let d = analyze_support(&rows, false);
        assert_eq!(d.status, SupportStatus::Pass);
        let text = format_support_diagnostic(1, SupportMode::Strict, &d);
        let lines: Vec<&str> = text.lines().collect();
        assert!(text.ends_with('\n'));
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines[0],
            "# mVMC power_lanczos_support v1 step=1 mode=strict result=pass \
             quality=support-check-passed-not-proof scope=necessary-not-sufficient"
        );
        assert_eq!(
            lines[1],
            "# sample_count block_count total_weight effective_sample_count \
             M02_re M02_im M11_re M11_im delta2_re delta2_im \
             relative_difference2 standard_error2 score2 \
             M03_re M03_im M12_re M12_im delta3_re delta3_im \
             relative_difference3 standard_error3 score3"
        );
        // `%zu %d` then single-space-separated `% .18e` fields.
        assert!(
            lines[2].starts_with("40 5  4.000000000000000000e+01  4.000000000000000000e+01 "),
            "{}",
            lines[2]
        );
        let tokens: Vec<&str> = lines[2].split_whitespace().collect();
        assert_eq!(tokens.len(), 22);
        // Without a third anchor every M03/M12 column is NaN (develop writes it so).
        for token in &tokens[13..] {
            assert!(*token == "nan" || *token == "-nan", "{}", lines[2]);
        }
        let experimental = format_support_diagnostic(1, SupportMode::Experimental, &d);
        assert!(experimental.starts_with(
            "# mVMC power_lanczos_support v1 step=1 mode=experimental result=pass \
             quality=support-check-passed-not-proof"
        ));
    }

    #[test]
    fn failure_message_matches_c_average_c_format() {
        let d = analyze_support(&[], false);
        assert_eq!(d.status, SupportStatus::Invalid);
        assert_eq!(
            support_failure_message(SupportMode::Strict, &d),
            "Error: power-Lanczos support invalid: M02-M11=(nan,nan), score=nan, \
             M03-M12=(nan,nan), score=nan, samples=0."
        );
        assert!(support_failure_message(SupportMode::Experimental, &d)
            .starts_with("Warning: power-Lanczos support invalid: "));
        let invalid = format_support_diagnostic(1, SupportMode::Strict, &d);
        assert!(invalid.contains("result=invalid quality=invalid-biased-estimator"));
        let warned = format_support_diagnostic(1, SupportMode::Experimental, &d);
        assert!(warned.contains("result=invalid quality=biased-diagnostic-only"));
    }

    fn rows_real(n: usize, power: impl Fn(usize) -> Vec<f64>) -> Vec<SupportSample> {
        (0..n)
            .map(|i| record_support_sample_real(&power(i), 1.0).expect("finite sample"))
            .collect()
    }

    #[test]
    fn second_step_checks_complex_third_anchor_even_when_second_moments_match() {
        // F1=i, F2=1, F3=i gives M02=M11=1 but M03=i and M12=-i.
        let power = [1.0.into(), Complex64::i(), 1.0.into(), Complex64::i()];
        let sample = record_support_sample_complex(&power, 2.0).unwrap();
        let rows = [sample; 32];
        assert_eq!(analyze_support(&rows, false).status, SupportStatus::Pass);
        let d = analyze_support(&rows, true);
        assert_eq!(d.status, SupportStatus::Mismatch);
        let text = format_support_diagnostic(2, SupportMode::Experimental, &d);
        assert!(text.starts_with("# mVMC power_lanczos_support v1 step=2 mode=experimental result=mismatch quality=biased-diagnostic-only "));
        let row: Vec<f64> = text
            .lines()
            .nth(2)
            .unwrap()
            .split_whitespace()
            .map(|field| field.parse().unwrap())
            .collect();
        // Only powers of two enter these means and the 256-epsilon score floor.
        let expected = [
            0.0,
            1.0,
            0.0,
            -1.0,
            0.0,
            2.0,
            2.0,
            0.0,
            2.0 / (256.0 * f64::EPSILON),
        ];
        crate::numerical_comparison::assert_values_close(
            row[13..].iter().copied(),
            expected,
            1e-15,
            1e-15,
            "step two diagnostic columns",
        );
    }

    #[test]
    fn unresolved_third_anchor_is_inconclusive_only_for_step_two() {
        let rows = rows_real(32, |i| vec![1.0, 0.0, 0.0, if i < 16 { 2.0 } else { -1.0 }]);
        assert_eq!(analyze_support(&rows, false).status, SupportStatus::Pass);
        let d = analyze_support(&rows, true);
        assert_eq!(d.status, SupportStatus::Inconclusive);
        assert_close(d.relative_difference3, 1.0, 1e-15, 0.0, "third anchor");
        assert!(d.score3 < SUPPORT_SCORE_TOLERANCE);
    }

    #[test]
    fn two_state_support_is_a_mismatch() {
        let rows = rows_real(32, |_| vec![1.0, 0.0, 4.0, 0.0]);
        let d = analyze_support(&rows, true);
        assert_eq!(d.status, SupportStatus::Mismatch);
        assert_close(d.m02.re, 4.0, 1e-15, 0.0, "two-state M02");
        assert_close(d.m11.re, 0.0, 1e-15, 0.0, "two-state M11");
        assert_close(
            d.relative_difference2,
            1.0,
            1e-15,
            0.0,
            "two-state relative difference",
        );
        assert_eq!((d.sample_count, d.block_count), (32, 4));
    }

    #[test]
    fn matching_moments_pass() {
        let rows = rows_real(32, |i| {
            vec![1.0, if i % 2 == 0 { 0.0 } else { 2.0 }, 2.0, 2.0]
        });
        let d = analyze_support(&rows, true);
        assert_eq!(d.status, SupportStatus::Pass);
        assert!(modulus(d.delta2) <= 1e-15, "delta2 {:?}", d.delta2);
        assert!(modulus(d.delta3) <= 1e-15, "delta3 {:?}", d.delta3);
        assert_eq!(
            support_quality(d.status, SupportMode::Strict),
            "support-check-passed-not-proof"
        );
    }

    #[test]
    fn complex_support_mismatch() {
        let power = [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 3.0),
            Complex64::new(0.0, 0.0),
        ];
        let rows: Vec<_> = (0..32)
            .map(|_| record_support_sample_complex(&power, 1.0).unwrap())
            .collect();
        let d = analyze_support(&rows, false);
        assert_eq!(d.status, SupportStatus::Mismatch);
        assert!(
            modulus(d.m02 - Complex64::new(0.0, 3.0)) <= 1e-15,
            "M02 {:?}",
            d.m02
        );
        // Without a third anchor its statistics are NaN in the output.
        assert!(d.m03.re.is_nan() && d.delta3.im.is_nan() && d.score3.is_nan());
        assert!(d.relative_difference3.is_nan() && d.standard_error3.is_nan());
    }

    #[test]
    fn large_insignificant_difference_is_inconclusive() {
        let rows = rows_real(32, |i| {
            vec![1.0, 0.0, if i < 16 { 200.0 } else { -100.0 }, 0.0]
        });
        let d = analyze_support(&rows, false);
        assert_eq!(d.status, SupportStatus::Inconclusive);
        assert_close(
            d.relative_difference2,
            1.0,
            1e-15,
            0.0,
            "unresolved relative difference",
        );
        assert!(d.score2 > 0.57 && d.score2 < 0.58, "score {}", d.score2);
        // Block deltas 200, 200, -100, -100: mean 50, se = sqrt(4 * 150^2 / 12).
        assert_close(
            d.standard_error2,
            7500.0_f64.sqrt(),
            0.0,
            4.0 * f64::EPSILON,
            "block error",
        );
        assert_eq!(
            support_quality(d.status, SupportMode::Experimental),
            "biased-diagnostic-only"
        );
        assert_eq!(
            support_quality(d.status, SupportMode::Strict),
            "invalid-biased-estimator"
        );
    }

    #[test]
    fn fewer_than_32_valid_samples_are_inconclusive() {
        let rows = rows_real(32, |i| {
            vec![1.0, if i % 2 == 0 { 0.0 } else { 2.0 }, 2.0, 2.0]
        });
        let short = analyze_support(&rows[..SUPPORT_MIN_SAMPLES - 1], true);
        assert_eq!(short.status, SupportStatus::Inconclusive);
        assert_eq!((short.sample_count, short.block_count), (31, 0));
        assert!(short.m02.re.is_nan() && short.score2.is_nan());
        assert_eq!(analyze_support(&rows, true).status, SupportStatus::Pass);
        // A zero-weight row does not count: 31 valid of 32 rows.
        let mut with_zero = rows[..31].to_vec();
        with_zero.insert(
            5,
            record_support_sample_real(&[1.0, 2.0, 3.0, 4.0], 0.0).unwrap(),
        );
        assert_eq!(
            analyze_support(&with_zero, true).status,
            SupportStatus::Inconclusive
        );
        assert_eq!(analyze_support(&[], true).status, SupportStatus::Invalid);
    }

    #[test]
    fn record_rejects_nonfinite_and_invalid_inputs() {
        let bad = [1.0, f64::NAN, 0.0, 0.0];
        assert_eq!(
            record_support_sample_real(&bad, 1.0),
            Err(SupportSampleError::NonfiniteMoment)
        );
        let zero = record_support_sample_real(&[1.0, 2.0, 3.0, 4.0], 0.0).unwrap();
        assert_eq!(zero, [0.0; SUPPORT_SAMPLE_WIDTH]);
        for weight in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                record_support_sample_real(&[1.0, 2.0, 3.0, 4.0], weight),
                Err(SupportSampleError::InvalidArgument),
                "weight {weight}"
            );
        }
        for len in [0, 1, 2, 5] {
            assert_eq!(
                record_support_sample_real(&vec![1.0; len], 1.0),
                Err(SupportSampleError::InvalidArgument),
                "{len} powers"
            );
        }
        // A finite power whose weighted product overflows.
        assert_eq!(
            record_support_sample_real(&[1e200, 0.0, 1e200], 1.0),
            Err(SupportSampleError::NonfiniteMoment)
        );
        assert_eq!(
            SupportSampleError::NonfiniteMoment.to_string(),
            "Lanczos2 moment or transformed matrix is not finite"
        );
    }

    #[test]
    fn record_stores_weighted_conjugate_products() {
        let power = [
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, -1.0),
            Complex64::new(-2.0, 0.5),
            Complex64::new(0.25, 4.0),
        ];
        let row = record_support_sample_complex(&power, 2.0).unwrap();
        let expect = |a: Complex64, b: Complex64| (a.conj() * 2.0) * b;
        let m02 = expect(power[0], power[2]);
        let m11 = expect(power[1], power[1]);
        let m03 = expect(power[0], power[3]);
        let m12 = expect(power[1], power[2]);
        assert_eq!(
            row,
            [1.0, 2.0, m02.re, m02.im, m11.re, m11.im, m03.re, m03.im, m12.re, m12.im]
        );
        // Three powers: the second-step products are zero.
        let row = record_support_sample_complex(&power[..3], 2.0).unwrap();
        assert_eq!(&row[6..], &[0.0; 4]);
        // The real record is the complex one with zero imaginary parts.
        let real = record_support_sample_real(&[1.5, -2.0, 0.5], 3.0).unwrap();
        let as_complex =
            record_support_sample_complex(&[1.5, -2.0, 0.5].map(|re| Complex64::new(re, 0.0)), 3.0)
                .unwrap();
        assert_eq!(real, as_complex);
        assert_eq!((real[M02], real[M11]), (1.5 * 3.0 * 0.5, -2.0 * 3.0 * -2.0));
    }

    #[test]
    fn aggregate_overflow_is_invalid() {
        let mut row = [0.0; SUPPORT_SAMPLE_WIDTH];
        row[VALID] = 1.0;
        row[WEIGHT] = 1.0;
        row[M02] = f64::MAX / 16.0;
        row[M11] = f64::MAX / 16.0;
        let rows = vec![row; 32];
        let d = analyze_support(&rows, false);
        assert_eq!(d.status, SupportStatus::Invalid);
        assert_eq!((d.sample_count, d.block_count), (32, 4));
    }

    #[test]
    fn malformed_valid_rows_are_invalid() {
        let good = rows_real(32, |i| {
            vec![1.0, if i % 2 == 0 { 0.0 } else { 2.0 }, 2.0, 2.0]
        });
        let corruptions: [(usize, f64); 4] = [
            (VALID, 0.5),
            (WEIGHT, 0.0),
            (WEIGHT, -1.0),
            (M11 + 1, f64::INFINITY),
        ];
        for (field, value) in corruptions {
            let mut rows = good.clone();
            rows[7][field] = value;
            let d = analyze_support(&rows, true);
            assert_eq!(d.status, SupportStatus::Invalid, "field {field} = {value}");
            assert_eq!(d.sample_count, 0, "field {field} = {value}");
        }
    }

    #[test]
    fn valid_rows_are_blocked_in_order_and_zero_rows_are_skipped() {
        // Four blocks of 8 with deltas 10, 11, 12, 13: mean 11.5 and
        // se = sqrt((1.5^2 + 0.5^2 + 0.5^2 + 1.5^2) / 12) = sqrt(5 / 12).
        let rows = rows_real(32, |i| vec![1.0, 0.0, 10.0 + (i / 8) as f64]);
        let d = analyze_support(&rows, false);
        assert_eq!(d.status, SupportStatus::Mismatch);
        assert_eq!(d.block_count, 4);
        assert_close(d.m02.re, 11.5, 0.0, 0.0, "mean M02");
        assert_close(
            d.standard_error2,
            (5.0_f64 / 12.0).sqrt(),
            0.0,
            4.0 * f64::EPSILON,
            "se",
        );
        assert_close(
            d.score2,
            11.5 / (5.0_f64 / 12.0).sqrt(),
            0.0,
            8.0 * f64::EPSILON,
            "score",
        );
        assert_close(
            d.effective_sample_count,
            32.0,
            0.0,
            0.0,
            "effective samples",
        );
        // Zero-weight rows anywhere leave the diagnostic unchanged.
        let zero = record_support_sample_real(&[1.0, 5.0, -7.0], 0.0).unwrap();
        let mut padded = rows.clone();
        for at in [0, 9, 20, 34] {
            padded.insert(at, zero);
        }
        // Compare with the third anchor on: its statistics are then 0, not NaN.
        let with_third = analyze_support(&rows, true);
        assert_eq!(with_third.score3, 0.0);
        assert_eq!(analyze_support(&padded, true), with_third);
        // 33 valid rows: block i * 4 / 33 puts 9 rows in the first block.
        let rows = rows_real(33, |i| vec![1.0, 0.0, if i < 9 { 1.0 } else { 0.0 }]);
        let d = analyze_support(&rows, false);
        assert_eq!(d.block_count, 4);
        // Block deltas 1, 0, 0, 0 only if exactly the first 9 rows form block 0.
        assert_close(
            d.standard_error2,
            (0.75_f64 / 12.0).sqrt(),
            0.0,
            4.0 * f64::EPSILON,
            "se 33",
        );
        // At most 16 blocks.
        let rows = rows_real(200, |i| vec![1.0, 0.0, i as f64]);
        assert_eq!(analyze_support(&rows, false).block_count, 16);
        assert_eq!(analyze_support(&rows[..135], false).block_count, 16);
        assert_eq!(analyze_support(&rows[..127], false).block_count, 15);
    }

    #[test]
    fn rounding_level_differences_pass() {
        // A relative difference below 1e-8 passes however significant it is.
        let rows = rows_real(32, |_| vec![1.0, 1.0, 1.0 + 1e-9]);
        let d = analyze_support(&rows, false);
        assert!(d.relative_difference2 < SUPPORT_RELATIVE_TOLERANCE);
        assert!(d.score2 > SUPPORT_SCORE_TOLERANCE);
        assert_eq!(d.status, SupportStatus::Pass);
    }

    #[test]
    fn status_names_and_modes_follow_c() {
        let names = [
            (SupportStatus::Pass, "pass", 0),
            (SupportStatus::Mismatch, "mismatch", 1),
            (SupportStatus::Inconclusive, "inconclusive", 2),
            (SupportStatus::Invalid, "invalid", 3),
        ];
        for (status, name, code) in names {
            assert_eq!((status.name(), status.c_code()), (name, code));
            assert_eq!(SupportStatus::from_c_code(i64::from(code)), Some(status));
        }
        assert_eq!(SupportStatus::from_c_code(-1), None);
        assert_eq!(SupportStatus::from_c_code(4), None);
        assert_eq!(SupportMode::from_modpara(0), Some(SupportMode::Strict));
        assert_eq!(
            SupportMode::from_modpara(1),
            Some(SupportMode::Experimental)
        );
        assert_eq!(SupportMode::from_modpara(2), None);
        assert_eq!(SupportMode::from_modpara(-1), None);
        assert_eq!(SupportMode::Strict.name(), "strict");
        assert_eq!(SupportMode::Experimental.name(), "experimental");
    }
}
