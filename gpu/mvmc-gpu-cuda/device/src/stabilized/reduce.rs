//! One thread owns a partial across all chains, so reductions write the
//! first row in input order without atomics. The ESS block has at most
//! 256 threads, with an even number of active lanes.

use super::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn combine_stabilized_pilot(
    output: *mut f64,
    chains: i32,
    count: i32,
    stride: i32,
    powers: i32,
) {
    let k = tid();
    if k >= powers {
        return;
    }
    // power_lanczos_stabilized.c:1308-1342 reduces maxima first. Taking
    // a local logarithm loses small chains at large exponents.
    let row = |c: i32| output.at(c as usize * stride as usize);
    let mut peak = f64::NEG_INFINITY;
    for c in 0..chains {
        peak = fmax(peak, *row(c).at(k));
    }
    let mut total = 0.;
    for c in 0..chains {
        let p = row(c);
        if *p.at(k) != f64::NEG_INFINITY {
            total += *p.at(4 + k) * exp(*p.at(k) - peak);
        }
        *p.at(4 + k) = 0.; // Future GC energies accumulate in these slots.
    }
    let samples = chains as f64 * min(count, 256) as f64;
    let scale = if peak == f64::NEG_INFINITY {
        0.
    } else {
        -0.5 * (peak + log(total) - log(samples))
    };
    for c in 0..chains {
        *row(c).at(k) = scale;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn reduce_stabilized(
    values: *mut f64,
    chains: i32,
    length: i32,
    final_phase: i32,
    independent: i32,
) {
    // Preserve the scales. Independent fits use slot 3 for a term count.
    let first = if final_phase == 0 {
        0
    } else if independent != 0 {
        3
    } else {
        4
    };
    for i in block_range(first, length) {
        let mut sum = *values.at(i);
        for c in 1..chains {
            sum += *values.at(c as usize * length as usize + i as usize);
        }
        *values.at(i) = sum;
    }
}

pub(crate) unsafe fn stabilized_ess(count: i32, series: *const f64, mean: f64, result: *mut f64) {
    // A failed bootstrap leaves the series unwritten. All lanes see
    // the same mean, including the negative infinity sentinel.
    if !mean.is_finite() {
        if tid() == 0 {
            *result.at(36) = mean;
        }
        return;
    }
    // Even a constant chain may have accumulated drift (#1086).
    let mut constant = (*series).is_finite();
    let mut i = tid() as i64;
    while i < count as i64 {
        constant &= *series.at(i) == *series;
        i += block_dim() as i64;
    }
    if sync_and(constant) {
        if tid() == 0 {
            *result.at(36) = count as f64;
        }
        return;
    }
    let covariance = shared!(ess_covariance, [f64; 256]).cast::<f64>();
    let done = shared!(ess_done, i32);
    // Geyer's initial positive sequence. Each lane sums one lag in
    // chronological order, with the same divisor at every lag.
    let mut pairs = 0.;
    let mut variance = 0.;
    let mut base = 0i64;
    while base < count as i64 {
        let lag = base + tid() as i64;
        let mut sum = 0.;
        for k in 0..count as i64 - lag {
            sum += (*series.at(k) - mean) * (*series.at(k + lag) - mean);
        }
        *covariance.at(tid()) = sum / count as f64;
        sync();
        if tid() == 0 {
            if base == 0 {
                variance = *covariance;
            }
            *done = i32::from(variance <= 0. || variance.is_nan());
            // For odd counts the missing last lag contributes zero.
            let mut k = 0;
            while *done == 0 && k < block_dim() && base + (k as i64) < count as i64 {
                let p = (*covariance.at(k) + *covariance.at(k + 1)) / variance;
                if p > 0. {
                    pairs += p;
                } else {
                    *done = 1;
                }
                k += 2;
            }
        }
        sync();
        if *done != 0 {
            break;
        }
        base += block_dim() as i64;
    }
    if tid() == 0 {
        *result.at(36) = count as f64 / fmax(1., 2. * pairs - 1.);
    }
}
