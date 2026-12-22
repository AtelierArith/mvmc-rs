//! Dense stochastic reconfiguration and C-order gauge normalization.
use super::*;

/// The dense SR means and restart energy kernels use eight full warps.
/// Only lane zero consumes the final value.
#[inline(always)]
pub(super) unsafe fn sum_256(value: f64) -> f64 {
    let partial = shared!(opt_partial_256, [f64; 8]).cast::<f64>();
    let sum = opt_warp_sum(value);
    if tid() % 32 == 0 {
        *partial.at(tid() / 32) = sum;
    }
    sync();
    if tid() < 32 {
        opt_warp_sum(if tid() < 8 { *partial.at(tid()) } else { 0.0 })
    } else {
        0.0
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_means(
    mean: *mut f64,
    deriv: *const f64,
    energy: *const f64,
    np: i32,
    batch: i32,
    weights: *const f64,
    total: *const f64,
) {
    let p = bid();
    let mut sum = 0.0;
    for w in block_items(batch) {
        if !weights.is_null() && *weights.at(w) == 0.0 {
            continue;
        }
        let value = if p == np {
            *energy.at(w)
        } else {
            *deriv.at(offset(w, np)).at(p)
        };
        sum += if weights.is_null() {
            value
        } else {
            *weights.at(w) * value
        };
    }
    let sum = sum_256(sum);
    if tid() == 0 {
        *mean.at(p) = sum
            / if total.is_null() {
                f64::from(batch)
            } else {
                *total
            };
    }
}

// Julia materializes the mean outer product. The stored Gram product
// has already rounded, so a fused subtraction here would introduce a
// nonzero one-sample variance. Use the same rounding for pruning and SR.
#[inline(always)]
fn covariance(gram: f64, mi: f64, mj: f64, total: f64) -> f64 {
    gram / total - mi * mj
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_variance(
    variance: *mut f64,
    gram: *const f64,
    mean: *const f64,
    np: i32,
    batch: i32,
    total: *const f64,
) {
    let p = thread_index();
    if p < np {
        let divisor = if total.is_null() {
            f64::from(batch)
        } else {
            *total
        };
        *variance.at(p) = covariance(
            *gram.at(offset(p, np)).at(p),
            *mean.at(p),
            *mean.at(p),
            divisor,
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_cutoff(
    cutoff: *mut f64,
    variance: *const f64,
    mean: *const f64,
    history: *mut f64,
    step: i32,
    np: i32,
    threshold: f64,
    gc: i32,
) {
    if tid() != 0 || bid() != 0 {
        return;
    }
    let mut value = if gc != 0 { *variance } else { 0.0 };
    for p in 0..np {
        let v = *variance.at(p);
        value = fmax(value, if gc != 0 { v } else { v.abs() });
    }
    *cutoff = value * threshold;
    *history.at(step) = *mean.at(np);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_system(
    gram: *mut f64,
    rhs: *mut f64,
    ho: *const f64,
    mean: *const f64,
    variance: *const f64,
    cutoff: *const f64,
    flags: *const i32,
    np: i32,
    batch: i32,
    delta: f64,
    dt: f64,
    total: *const f64,
    gc: i32,
) {
    let i = thread_index();
    if i >= np {
        return;
    }
    let divisor = if total.is_null() {
        f64::from(batch)
    } else {
        *total
    };
    // C GC uses stcOptInit and prunes only values strictly below the cutoff.
    let active = |p: i32| {
        *flags.at(p) != 0
            && if gc != 0 {
                *variance.at(p) >= *cutoff
            } else {
                *variance.at(p) > *cutoff
            }
    };
    let enabled = active(i);
    *rhs.at(i) = if enabled {
        -2.0 * dt * covariance(*ho.at(i), *mean.at(np), *mean.at(i), divisor)
    } else {
        0.0
    };
    for j in 0..np {
        let entry = gram.at(offset(j, np)).at(i);
        let s = covariance(*entry, *mean.at(i), *mean.at(j), divisor);
        *entry = if enabled && active(j) {
            if i == j {
                s * (1.0 + delta)
            } else {
                s
            }
        } else if i == j {
            1.0
        } else {
            0.0
        };
    }
}

// Dense GC embeds inactive components as identity rows. Report the compact
// C stcopt.c indices and first maximum without transferring entire vectors.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_sr_info(
    out: *mut f64,
    variance: *const f64,
    cutoff: *const f64,
    flags: *const i32,
    update: *const f64,
    np: i32,
) {
    if tid() != 0 || bid() != 0 {
        return;
    }
    let (mut fixed, mut cut, mut imax) = (0, 0, -1);
    let (mut high, mut low) = (*variance, *variance);
    for i in 0..np {
        let value = *variance.at(i);
        high = fmax(high, value);
        low = fmin(low, value);
        if *flags.at(i) == 0 {
            fixed += 1;
        } else if value < *cutoff {
            cut += 1;
        } else if imax < 0 || (*update.at(imax)).abs() < (*update.at(i)).abs() {
            imax = i;
        }
    }
    *out = f64::from(fixed);
    *out.at(1) = f64::from(cut);
    *out.at(2) = high;
    *out.at(3) = low;
    *out.at(4) = if imax < 0 { 0.0 } else { *update.at(imax) };
    *out.at(5) = f64::from(imax);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_update(
    params: *mut f64,
    update: *const f64,
    info: *const i32,
    error: *mut i32,
    np: i32,
) {
    if *info != 0 || *info.at(1) != 0 {
        if tid() == 0 && bid() == 0 {
            atomic_cas(error, 0, RESIDENT_SR);
        }
        return;
    }
    if atomic_load(error) != 0 {
        return;
    }
    let p = thread_index();
    if p < np {
        let value = *params.at(p) + *update.at(p);
        if value.is_finite() {
            *params.at(p) = value;
        } else {
            atomic_cas(error, 0, RESIDENT_PARAMETERS);
        }
    }
}

// C shiftDH2 and shiftDH4 operate only on real components. Interleaved
// imaginary parameters are left untouched.
#[inline(always)]
unsafe fn shift_dh<const STRIDE: i32>(
    params: *mut f64,
    ng: i32,
    dh_start: i32,
    n2: i32,
    n4: i32,
    shift2: i32,
    shift4: i32,
) {
    let mut g = 0.0;
    if shift2 != 0 {
        for x in 0..2 * n2 {
            let d = params.at(STRIDE * (dh_start + x));
            let mean = (*d + *d.at(STRIDE * 2 * n2) + *d.at(STRIDE * 4 * n2)) / 3.0;
            for b in 0..3 {
                *d.at(STRIDE * 2 * b * n2) -= mean;
            }
            g += mean;
        }
    }
    if shift4 != 0 {
        let mut g4 = 0.0;
        for x in 0..2 * n4 {
            let d = params.at(STRIDE * (dh_start + 6 * n2 + x));
            let mut mean = *d;
            for b in 1..5 {
                mean += *d.at(STRIDE * 2 * b * n4);
            }
            mean /= 5.0;
            for b in 0..5 {
                *d.at(STRIDE * 2 * b * n4) -= mean;
            }
            g4 += mean;
        }
        g += g4;
    }
    if g != 0.0 {
        for p in 0..ng {
            *params.at(STRIDE * p) += g;
        }
    }
}

/// Match the host rescale_amplitudes for each independent gauge block.
/// Only the exceptional path modifies the block before the final product.
#[inline(always)]
unsafe fn gauge_scale<const STRIDE: i32>(
    block: *mut f64,
    count: i32,
    peak: f64,
    target: f64,
) -> f64 {
    let ratio = if peak > 0.0 { target / peak } else { 1.0 };
    if peak.is_finite() && ratio.is_finite() {
        return ratio;
    }
    for i in 0..STRIDE * count {
        if !(*block.at(i)).is_finite() {
            return ratio;
        }
    }
    // Halving finite components bounds hypot by MAX/sqrt(2). A factor of
    // 2^1022 brings even the smallest subnormal up to 2^-52.
    let factor = if peak.is_infinite() {
        0.5
    } else {
        ldexp(1.0, 1022)
    };
    let mut scaled = 0.0;
    for i in 0..count {
        let z = block.at(STRIDE * i);
        *z *= factor;
        let magnitude = if STRIDE == 2 {
            *z.at(1) *= factor;
            hypot(*z, *z.at(1))
        } else {
            (*z).abs()
        };
        scaled = fmax(scaled, magnitude);
    }
    target / scaled
}

// C 1.5 UpdateQPWeight (qp.c:232). QPFix is the fast index. Both samplers
// receive the same signed normalized OptTrans weights.
#[inline(always)]
unsafe fn update_weights<T: Copy + core::ops::Mul<Output = T>>(
    weights: *mut T,
    opt: *const T,
    fix: *const T,
    nopt: i32,
    nfix: i32,
) {
    for i in 0..nopt {
        for j in 0..nfix {
            *weights.at(offset(i, nfix)).at(j) = *opt.at(i) * *fix.at(j);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_peer_weights(
    weights: *mut f64,
    opt: *const f64,
    fix: *const f64,
    nopt: i32,
    nfix: i32,
    error: *const i32,
) {
    if tid() == 0 && bid() == 0 && *error == 0 {
        update_weights(weights, opt, fix, nopt, nfix);
    }
}

// C SyncModifiedParameter (parameter.c:134-176). shiftDH2 and shiftDH4
// move each generator's mean into the Gutzwiller factors before shiftGJ.
// The flags follow C SetFlagShift. Rescale Slater, normalize OptTrans
// separately, then refresh the full QP weights for the next interval.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_gauge(
    params: *mut f64,
    projection: *mut f64,
    np: i32,
    ng: i32,
    nj: i32,
    ncharge: i32,
    n2: i32,
    n4: i32,
    shift: i32,
    shift2: i32,
    shift4: i32,
    error: *const i32,
    rbmw: *mut f64,
    nrbm: i32,
    nopt: i32,
    weights: *mut f64,
    fix: *const f64,
    nfix: i32,
) {
    if tid() != 0 || bid() != 0 || *error != 0 {
        return;
    }
    let gj = ng + ncharge;
    let dh_start = ng + nj;
    let nproj = dh_start + 6 * n2 + 10 * n4;
    let slater = nproj + nrbm;
    let trans = np - nopt;
    shift_dh::<1>(params, ng, dh_start, n2, n4, shift2, shift4);
    let mut average = 0.0;
    if shift != 0 {
        for p in 0..gj {
            average += *params.at(p);
        }
        average /= f64::from(gj);
    }
    // Only Slater is rescaled. Keep the original RBM normalization.
    let mut largest = 0.0;
    for p in slater..trans {
        largest = fmax(largest, (*params.at(p)).abs());
    }
    let scale = gauge_scale::<1>(params.at(slater), trans - slater, largest, 4.0);
    for p in 0..gj {
        *params.at(p) -= average;
    }
    for p in 0..nproj {
        *projection.at(p) = *params.at(p);
    }
    if !rbmw.is_null() {
        for p in 0..nrbm {
            *rbmw.at(p) = *params.at(nproj + p);
        }
    }
    for p in slater..trans {
        *params.at(p) *= scale;
    }
    if nopt != 0 {
        // Leave a zero maximum unscaled to avoid division by zero.
        let opt = params.at(trans);
        let mut xmax = 0.0;
        for i in 0..nopt {
            xmax = fmax(xmax, (*opt.at(i)).abs());
        }
        if xmax > 0.0 {
            let ratio = gauge_scale::<1>(opt, nopt, xmax, 1.0);
            for i in 0..nopt {
                *opt.at(i) *= ratio;
            }
        }
        update_weights(weights, opt, fix, nopt, nfix);
    }
}

// Both devices consume the same post-gauge parameters. The sampler reads
// real projection fields and complex signed QP weights.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn tables_c(
    params: *const f64,
    projection: *mut f64,
    np: i32,
    nproj: i32,
    weights: *mut Complex,
    fix: *const Complex,
    nq: i32,
    nopt: i32,
) {
    if nopt > 0 {
        let opt = params.cast::<Complex>().at(np - nopt);
        update_weights(weights, opt, fix, nopt, nq / nopt);
    }
    for p in 0..nproj {
        *projection.at(p) = *params.at(2 * p);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_peer_tables_c(
    params: *const f64,
    projection: *mut f64,
    np: i32,
    nproj: i32,
    weights: *mut Complex,
    fix: *const Complex,
    nq: i32,
    nopt: i32,
    error: *const i32,
) {
    if tid() == 0 && bid() == 0 && *error == 0 {
        tables_c(params, projection, np, nproj, weights, fix, nq, nopt);
    }
}

// Complex SyncModifiedParameter shifts the real Gutzwiller and charge
// Jastrow components. Slater uses its largest complex magnitude.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_gauge_c(
    params: *mut f64,
    projection: *mut f64,
    np: i32,
    ng: i32,
    nj: i32,
    nproj: i32,
    shift: i32,
    error: *const i32,
    slater_offset: i32,
    weights: *mut Complex,
    opt_trans_fix: *const Complex,
    nq: i32,
    nopt: i32,
    n2: i32,
    n4: i32,
    shift2: i32,
    shift4: i32,
    rbmw: *mut Complex,
    nrbm: i32,
) {
    if tid() != 0 || bid() != 0 || *error != 0 {
        return;
    }
    // The Slater offset includes BackFlow. Copy only the explicit RBM block.
    for p in 0..nrbm {
        *rbmw.at(p) = *params.cast::<Complex>().at(nproj + p);
    }
    let slater_end = np - nopt;
    // nj counts charge Jastrow only. Spin Jastrow precedes DH.
    shift_dh::<2>(params, ng, nproj - 6 * n2 - 10 * n4, n2, n4, shift2, shift4);
    let gj = ng + nj;
    if shift != 0 {
        let mut average = 0.0;
        for p in 0..gj {
            average += *params.at(2 * p);
        }
        average /= f64::from(gj);
        for p in 0..gj {
            *params.at(2 * p) -= average;
        }
    }
    let mut largest = 0.0;
    for p in slater_offset..slater_end {
        let a = hypot(*params.at(2 * p), *params.at(2 * p + 1));
        if a > largest {
            largest = a;
        }
    }
    if largest > 0.0 {
        let ratio = gauge_scale::<2>(
            params.at(2 * slater_offset),
            slater_end - slater_offset,
            largest,
            4.0,
        );
        for p in slater_offset..slater_end {
            *params.at(2 * p) *= ratio;
            *params.at(2 * p + 1) *= ratio;
        }
    }
    if nopt != 0 {
        let opt = params.cast::<Complex>().at(slater_end);
        let mut amplitude = 0.0;
        for i in 0..nopt {
            let z = *opt.at(i);
            amplitude = fmax(amplitude, hypot(z.re, z.im));
        }
        let scale = gauge_scale::<2>(params.at(2 * slater_end), nopt, amplitude, 1.0);
        for i in 0..nopt {
            *opt.at(i) = rc_scale(*opt.at(i), scale);
        }
    }
    tables_c(
        params,
        projection,
        np,
        nproj,
        weights,
        opt_trans_fix,
        nq,
        nopt,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_merge_error(error: *mut i32, peer: *const i32) {
    let code = *peer;
    if code != 0 {
        atomic_cas(error, 0, code);
    }
}
