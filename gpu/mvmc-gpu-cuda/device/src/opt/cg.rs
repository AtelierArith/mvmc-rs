//! Device-resident SR-CG, C 1.5.0 StochasticOptCG (stcopt_cg_impl.c).
//! The host enqueues an upper bound of iterations. A stop flag leaves
//! convergence, iteration counting, breakdown and fallback on the device.
//! Inactive parameters add exact zeros in place of C's compact index list.
//! Products are rounded separately before the corresponding additions.
//!
//! st holds delta, threshold, alpha, <O>·x, 1/Wc and the OO/O Slater ratios.
//! ist holds stop, iterations, limit, active count, current status, first
//! status, fallback indicator and the RescaleSmat indicator. The running
//! status is the iteration count on success or −(iteration+1) on failure.

use super::*;

// Shared with the host. Every supported iteration limit is strictly smaller.
const NO_ACTIVE: i32 = i32::MAX;

#[inline(always)]
unsafe fn block_sum(mut x: f64, scratch: *mut f64) -> f64 {
    x = opt_warp_sum(x);
    let warp = tid() >> 5;
    sync();
    if tid() & 31 == 0 {
        *scratch.at(warp) = x;
    }
    sync();
    if warp == 0 {
        x = if tid() < (block_dim() >> 5) {
            *scratch.at(tid())
        } else {
            0.0
        };
        x = opt_warp_sum(x);
    }
    sync();
    if tid() == 0 {
        *scratch = x;
    }
    sync();
    *scratch
}

/// fmax skips NaN operands. Fold warp maxima in increasing warp order.
#[inline(always)]
unsafe fn block_fmax(mut value: f64, scratch: *mut f64) -> f64 {
    for step in 0..5 {
        value = fmax(value, shfl_down(value, 16 >> step));
    }
    sync();
    if tid() & 31 == 0 {
        *scratch.at(tid() >> 5) = value;
    }
    sync();
    if tid() == 0 {
        let mut peak = *scratch;
        for i in 1..(block_dim() >> 5) {
            peak = fmax(peak, *scratch.at(i));
        }
        *scratch = peak;
    }
    sync();
    let peak = *scratch;
    sync();
    peak
}

#[inline(always)]
unsafe fn block_dot(
    a: *const f64,
    b: *const f64,
    active: *const i32,
    n: i32,
    scratch: *mut f64,
) -> f64 {
    let mut sum = 0.0;
    for i in block_items(n) {
        if *active.at(i) != 0 {
            sum += *a.at(i) * *b.at(i);
        }
    }
    block_sum(sum, scratch)
}

/// One thread per parameter, accumulating samples sequentially.
/// The extra thread computes <H> in the final mean slot.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn accumulate_moments<const WEIGHTED: bool>(
    mean: *mut f64,
    variance: *mut f64,
    ho: *mut f64,
    oodiag: *mut f64,
    deriv: *const f64,
    energy: *const f64,
    np: i32,
    batch: i32,
    lanes: i32,
    weights: *const f64,
    total: *const f64,
) {
    let p = thread_index();
    if p > np {
        return;
    }
    let wc = if WEIGHTED { *total } else { f64::from(batch) };
    // C WeightAverageSROpt uses one shared reciprocal on weighted runs.
    let inv = 1.0 / wc;
    let average = |x: f64| if WEIGHTED { x * inv } else { x / wc };
    if p == np {
        let mut e = 0.0;
        for w in 0..batch {
            if WEIGHTED && *weights.at(w) == 0.0 {
                continue;
            }
            e += if WEIGHTED {
                *weights.at(w) * *energy.at(w)
            } else {
                *energy.at(w)
            };
        }
        *mean.at(np) = average(e);
        return;
    }
    let (mut o, mut oo, mut eo) = (0.0, 0.0, 0.0);
    for w in 0..batch {
        // C 1.5 calculateOO_Store[_real] uses sqrt(w) * stored for the
        // mean, |stored|² for the diagonal and (w * E) * O for HO.
        let weight = if WEIGHTED { *weights.at(w) } else { 1.0 };
        if weight == 0.0 {
            continue;
        }
        let root = sqrt(weight);
        let x = *deriv.at(offset(w, np)).at(p);
        let sx = root * x;
        o += root * sx;
        let mut norm = sx * sx;
        let mut product = weight * *energy.at(w) * x;
        if lanes == 2 {
            // The imaginary term of Re(e O) is added because opt_energy_c
            // already stored −Im(e) in the second half.
            let y = *deriv.at(offset(batch + w, np)).at(p);
            let sy = root * y;
            norm += sy * sy;
            product += weight * *energy.at(batch + w) * y;
        }
        oo += norm;
        eo += product;
    }
    let m = average(o);
    *mean.at(p) = m;
    let diagonal = average(oo);
    *oodiag.at(p) = diagonal;
    *ho.at(p) = average(eo);
    *variance.at(p) = diagonal - m * m;
}

// Keep the unit-weight loop free of masking and square roots.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_moments(
    mean: *mut f64,
    variance: *mut f64,
    ho: *mut f64,
    oodiag: *mut f64,
    deriv: *const f64,
    energy: *const f64,
    np: i32,
    batch: i32,
    lanes: i32,
    weights: *const f64,
    total: *const f64,
) {
    if weights.is_null() {
        accumulate_moments::<false>(
            mean, variance, ho, oodiag, deriv, energy, np, batch, lanes, weights, total,
        );
    } else {
        accumulate_moments::<true>(
            mean, variance, ho, oodiag, deriv, energy, np, batch, lanes, weights, total,
        );
    }
}

/// C get_absmax (stcopt_cg.c:35-46). An empty range returns zero.
/// Starting with |p[start]| and comparing with < preserves only a first NaN.
#[inline(always)]
unsafe fn block_absmax(p: *const f64, start: i32, end: i32, scratch: *mut f64) -> f64 {
    if end <= start {
        return 0.0;
    }
    let mut v = 0.0;
    for i in block_range(start, end) {
        v = fmax(v, (*p.at(i)).abs());
    }
    let peak = block_fmax(v, scratch);
    if (*p.at(start)).is_nan() {
        *p.at(start)
    } else {
        peak
    }
}

// C Rescale4SRCG (stcopt_cg_impl.c:772-875) before OptFlag and the
// diagonal cut. The host handles static early returns. Slater starts
// after NProj + NRBM + NProjBF. OO and O scale independently, while
// the parameters are divided by the O ratio.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_rescale(
    mean: *mut f64,
    variance: *mut f64,
    ho: *mut f64,
    oodiag: *mut f64,
    params: *mut f64,
    st: *mut f64,
    ist: *mut i32,
    nproj: i32,
    slt_start: i32,
    slt_end: i32,
    error: *const i32,
) {
    let scratch = shared!(cg_rescale_scratch, [f64; 32]).cast::<f64>();
    let ratio = shared!(cg_rescale_ratio, [f64; 2]).cast::<f64>();
    let apply = shared!(cg_rescale_apply, i32);
    let proj_max = block_absmax(variance, 0, nproj, scratch);
    let mut slater_max = block_absmax(variance, slt_start, slt_end, scratch);
    if tid() == 0 {
        // C tests strictly less than the threshold. A NaN must propagate.
        // C suppresses scaling only on a strict less-than comparison.
        let below_cutoff = proj_max < 1e-10;
        let enabled = *error == 0 && !below_cutoff;
        if slater_max < 1e-10 {
            slater_max = 1e-10;
        }
        let oo = proj_max / slater_max;
        let o = sqrt(oo);
        *ratio = oo;
        *ratio.at(1) = o;
        *apply = i32::from(enabled);
        *ist.at(7) = i32::from(enabled);
        *st.at(5) = if enabled { oo } else { 1.0 };
        *st.at(6) = if enabled { o } else { 1.0 };
    }
    sync();
    if *apply == 0 {
        return;
    }
    let (oo, o) = (*ratio, *ratio.at(1));
    for p in block_range(slt_start, slt_end) {
        let od = *oodiag.at(p) * oo;
        let m = *mean.at(p) * o;
        *oodiag.at(p) = od;
        *mean.at(p) = m;
        *ho.at(p) *= o;
        *variance.at(p) = od - m * m;
        *params.at(p) /= o;
    }
}

// Scale the stored Slater derivatives for every sample (one block per row).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_rescale_samples(
    deriv: *mut f64,
    st: *const f64,
    ist: *const i32,
    np: i32,
    slt_start: i32,
    slt_end: i32,
) {
    if *ist.at(7) == 0 {
        return;
    }
    let o = *st.at(6);
    let row = deriv.at(offset(bid(), np));
    for p in block_range(slt_start, slt_end) {
        *row.at(p) *= o;
    }
}

/// Plain CG starts with x = 0, d = r = g, delta = r·r and an initial
/// stopping test. DiagScale forms r = g − S x through the operator before
/// cg_diag_init completes the start. Inactive entries of g are exact zeros.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn begin(
    x: *mut f64,
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    diag: i32,
    mut stop: i32,
    scratch: *mut f64,
) {
    let d = vec.at(np);
    let r = vec.at(offset(2, np));
    for p in block_items(np) {
        *x.at(p) = 0.0;
        *r.at(p) = *vec.at(p);
        *d.at(p) = *r.at(p);
    }
    let delta = if diag != 0 {
        0.0
    } else {
        block_dot(r, r, active, np, scratch)
    };
    if tid() == 0 {
        *ist.at(1) = 0;
        *ist.at(4) = 0;
        if diag == 0 {
            *st = delta;
            *trace = delta;
            if stop == 0 && !delta.is_finite() {
                stop = 1;
                *ist.at(4) = -1;
            } else if stop == 0 && delta.abs() < *st.at(1) {
                stop = 1;
            }
        }
        *ist = stop;
    }
}

// C diagonal cut and StochasticOptCG_Init (stcopt_cg_impl.c:127-176,
// 681-751). Initialize the selected variant before entering the loop.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_prepare(
    x: *mut f64,
    vec: *mut f64,
    active: *mut i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    history: *mut f64,
    mean: *const f64,
    variance: *const f64,
    ho: *const f64,
    flags: *const i32,
    np: i32,
    batch: i32,
    weight_sum: *const f64,
    step: i32,
    red_cut: f64,
    step_dt: f64,
    tolerance: f64,
    max_iter: i32,
    error: *const i32,
    diag: i32,
    real_backflow: i32,
) {
    let scratch = shared!(cg_prepare_scratch, [f64; 32]).cast::<f64>();
    let count = shared!(cg_prepare_count, [i32; 32]).cast::<i32>();
    let sdiag = vec.at(offset(4, np));
    let mo = vec.at(offset(5, np));

    // C starts with sDiagElm[0] and compares with >. Only a first NaN
    // propagates. Exclude imaginary padding for real BackFlow parameters.
    let mut peak = f64::NEG_INFINITY;
    for p in block_items(np) {
        if real_backflow == 0 || p & 1 == 0 {
            peak = fmax(peak, *variance.at(p));
        }
    }
    peak = block_fmax(peak, scratch);
    if (*variance).is_nan() {
        peak = *variance;
    }
    let threshold = peak * red_cut;
    let dt = 2.0 * step_dt;
    let energy = *mean.at(np);
    let mut n = 0;
    for p in block_items(np) {
        // Fixed by OptFlag, otherwise cut only when strictly below threshold.
        let below_cutoff = *variance.at(p) < threshold;
        let enabled = *flags.at(p) != 0 && !below_cutoff;
        *active.at(p) = i32::from(enabled);
        n += i32::from(enabled);
        *vec.at(p) = if enabled {
            -dt * (*ho.at(p) - energy * *mean.at(p))
        } else {
            0.0
        };
        *sdiag.at(p) = if enabled { *variance.at(p) } else { 0.0 };
        *mo.at(p) = if enabled { *mean.at(p) } else { 0.0 };
    }
    for step in 0..5 {
        n += shfl_down(n, 16 >> step);
    }
    sync();
    if tid() & 31 == 0 {
        *count.at(tid() >> 5) = n;
    }
    sync();
    if tid() == 0 {
        let mut total = 0;
        for i in 0..(block_dim() >> 5) {
            total += *count.at(i);
        }
        *count = total;
    }
    sync();
    let nsmat = *count;
    if tid() == 0 {
        // stcopt_cg_impl.c:368,492, evaluated left to right.
        *st.at(1) = tolerance * tolerance * f64::from(nsmat) * f64::from(nsmat);
        *st.at(4) = 1.0
            / if weight_sum.is_null() {
                f64::from(batch)
            } else {
                *weight_sum
            };
        *ist.at(2) = if max_iter > 0 { max_iter } else { nsmat };
        *ist.at(3) = nsmat;
        *ist.at(5) = 0;
        *ist.at(6) = 0;
        *history.at(step) = energy;
    }
    sync();
    // An empty active set is an exact no-op, as on the CPU (#682).
    let stop = i32::from(*error != 0 || nsmat == 0);
    begin(x, vec, active, st, ist, trace, np, diag, stop, scratch);
}

// y[w] = Σ v[i] O[i][w]. The extra block computes <O>·v.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_ty(
    y: *mut f64,
    st: *mut f64,
    ist: *const i32,
    deriv: *const f64,
    v: *const f64,
    active: *const i32,
    mo: *const f64,
    np: i32,
    batch: i32,
) {
    if *ist != 0 {
        return;
    }
    let scratch = shared!(cg_ty_scratch, [f64; 32]).cast::<f64>();
    let w = bid();
    if w < batch {
        let row = deriv.at(offset(w, np));
        let sum = block_dot(row, v, active, np, scratch);
        if tid() == 0 {
            *y.at(w) = sum;
        }
    } else {
        let sum = block_dot(mo, v, active, np, scratch);
        if tid() == 0 {
            *st.at(3) = sum;
        }
    }
}

// C operate_by_S (stcopt_cg_impl.c:618-674). Apply the centered covariance
// matrix, then add the diagonal shift.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_oy(
    z: *mut f64,
    st: *const f64,
    ist: *const i32,
    deriv: *const f64,
    y: *const f64,
    v: *const f64,
    active: *const i32,
    mo: *const f64,
    sdiag: *const f64,
    np: i32,
    batch: i32,
    sta_del: f64,
) {
    if *ist != 0 {
        return;
    }
    let p = thread_index();
    if p >= np {
        return;
    }
    if *active.at(p) == 0 {
        *z.at(p) = 0.0;
        return;
    }
    let mut sum = 0.0;
    for w in 0..batch {
        sum += *deriv.at(offset(w, np)).at(p) * *y.at(w);
    }
    let value = *st.at(4) * sum - *st.at(3) * *mo.at(p);
    *z.at(p) = value + *sdiag.at(p) * sta_del * *v.at(p);
}

#[inline(always)]
unsafe fn breakdown(ist: *mut i32) {
    if tid() == 0 {
        *ist.at(4) = -(*ist.at(1) + 1);
        *ist = 1;
    }
}

/// DiagScale preconditioner M_ii = (1 + DSROptStaDel) S_ii. As in
/// stcopt_cg_impl.c:383-389, clamp small or nonfinite entries to ±1e−12.
#[inline(always)]
fn preconditioner(sdiag: f64, factor: f64) -> f64 {
    let dq = factor * sdiag;
    if !dq.is_finite() || dq.abs() < 1e-12 {
        if dq < 0.0 {
            -1e-12
        } else {
            1e-12
        }
    } else {
        dq
    }
}

// Complete the DiagScale start after r = S x. Set r = g − r, d = M⁻¹r
// and delta = r·d before the tests at the head of the loop.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_diag_init(
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    factor: f64,
) {
    if *ist != 0 {
        return;
    }
    let scratch = shared!(cg_diag_scratch, [f64; 32]).cast::<f64>();
    let d = vec.at(np);
    let r = vec.at(offset(2, np));
    let sdiag = vec.at(offset(4, np));
    for p in block_items(np) {
        if *active.at(p) != 0 {
            *r.at(p) = *vec.at(p) - *r.at(p);
            *d.at(p) = *r.at(p) / preconditioner(*sdiag.at(p), factor);
        } else {
            *d.at(p) = 0.0;
        }
    }
    let delta = block_dot(r, d, active, np, scratch);
    if tid() == 0 {
        *st = delta;
        *trace = delta;
        if !delta.is_finite() {
            *ist = 1;
            *ist.at(4) = -1;
        } else if delta.abs() < *st.at(1) {
            *ist = 1;
        }
    }
}

/// Stop before updating x on a small or nonfinite d·q, or a nonfinite alpha.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn alpha_update(
    x: *mut f64,
    d: *const f64,
    q: *const f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    np: i32,
    scratch: *mut f64,
) -> Option<f64> {
    let dq = block_dot(d, q, active, np, scratch);
    let alpha = *st / dq;
    if !dq.is_finite() || dq.abs() < 1e-20 || !alpha.is_finite() {
        breakdown(ist);
        return None;
    }
    for p in block_items(np) {
        if *active.at(p) != 0 {
            *x.at(p) += alpha * *d.at(p);
        }
    }
    if tid() == 0 {
        *st.at(2) = alpha;
    }
    Some(alpha)
}

/// End the current iteration and test the next stopping condition.
/// Plain CG updates delta as beta*delta, while DiagScale takes r·M⁻¹r.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn direction(
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    diag: i32,
    factor: f64,
    scratch: *mut f64,
) {
    let d = vec.at(np);
    let r = vec.at(offset(2, np));
    let q = vec.at(offset(3, np));
    let sdiag = vec.at(offset(4, np));
    let delta = *st;
    if diag != 0 {
        for p in block_items(np) {
            if *active.at(p) != 0 {
                *q.at(p) = *r.at(p) / preconditioner(*sdiag.at(p), factor);
            }
        }
    }
    let z = if diag != 0 { q } else { r };
    let delta_new = block_dot(r, z, active, np, scratch);
    let beta = delta_new / delta;
    if !delta_new.is_finite() || delta.abs() < 1e-20 || !beta.is_finite() {
        breakdown(ist);
        return;
    }
    for p in block_items(np) {
        if *active.at(p) != 0 {
            *d.at(p) = *z.at(p) + beta * *d.at(p);
        }
    }
    if tid() == 0 {
        let next = if diag != 0 { delta_new } else { beta * delta };
        let iter = *ist.at(1) + 1;
        *st = next;
        *ist.at(1) = iter;
        *trace.at(iter) = next;
        if iter >= *ist.at(2) {
            // Check the iteration limit first. C's fabs(NaN) >= threshold is false.
            *ist = 1;
            *ist.at(4) = if next.abs() >= *st.at(1) {
                -(*ist.at(2) + 1)
            } else {
                iter
            };
        } else if !next.is_finite() {
            *ist = 1;
            *ist.at(4) = -(iter + 1);
        } else if next.abs() < *st.at(1) {
            *ist = 1;
            *ist.at(4) = iter;
        }
    }
}

// Ordinary iteration after q = S d. Update r incrementally.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_iterate(
    x: *mut f64,
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    diag: i32,
    factor: f64,
) {
    if *ist != 0 {
        return;
    }
    let scratch = shared!(cg_iterate_scratch, [f64; 32]).cast::<f64>();
    let d = vec.at(np);
    let r = vec.at(offset(2, np));
    let q = vec.at(offset(3, np));
    let Some(alpha) = alpha_update(x, d, q, active, st, ist, np, scratch) else {
        return;
    };
    for p in block_items(np) {
        if *active.at(p) != 0 {
            *r.at(p) -= alpha * *q.at(p);
        }
    }
    direction(vec, active, st, ist, trace, np, diag, factor, scratch);
}

// Every twentieth iteration updates x first. cg_ty/cg_oy form S x,
// then cg_refresh replaces r with g − S x.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_alpha(
    x: *mut f64,
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    np: i32,
) {
    if *ist != 0 {
        return;
    }
    let scratch = shared!(cg_alpha_scratch, [f64; 32]).cast::<f64>();
    let _ = alpha_update(
        x,
        vec.at(np),
        vec.at(offset(3, np)),
        active,
        st,
        ist,
        np,
        scratch,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_refresh(
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    diag: i32,
    factor: f64,
) {
    if *ist != 0 {
        return;
    }
    let scratch = shared!(cg_refresh_scratch, [f64; 32]).cast::<f64>();
    let r = vec.at(offset(2, np));
    for p in block_items(np) {
        if *active.at(p) != 0 {
            *r.at(p) = *vec.at(p) - *r.at(p);
        }
    }
    direction(vec, active, st, ist, trace, np, diag, factor, scratch);
}

// NSRCGFallback reruns only after a negative status. Start the other
// variant with x = 0 and retain the first status for zqp_SRinfo.dat.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_fallback(
    x: *mut f64,
    vec: *mut f64,
    active: *const i32,
    st: *mut f64,
    ist: *mut i32,
    trace: *mut f64,
    np: i32,
    diag: i32,
    error: *const i32,
) {
    let scratch = shared!(cg_fallback_scratch, [f64; 32]).cast::<f64>();
    let run = shared!(cg_fallback_run, i32);
    if tid() == 0 {
        *run = i32::from(*error == 0 && *ist.at(4) < 0);
        if *run != 0 {
            *ist.at(5) = *ist.at(4);
            *ist.at(6) = 1;
        } else {
            *ist = 1;
        }
    }
    sync();
    if *run != 0 {
        begin(x, vec, active, st, ist, trace, np, diag, 0, scratch);
    }
}

// With NSRCGAbortOnFail the final failed solve stops the run. Otherwise
// retain the approximate solution unless an active increment is nonfinite.
// opt_update checks the sticky status before publishing any increments.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cg_finish(
    x: *const f64,
    active: *const i32,
    info: *mut i32,
    ist: *const i32,
    iterations: *mut i32,
    fallback: *mut i32,
    step: i32,
    np: i32,
    error: *mut i32,
    abort_on_fail: i32,
) {
    let bad = shared!(cg_finish_bad, [i32; 32]).cast::<i32>();
    let mut invalid = false;
    for p in block_items(np) {
        invalid |= *active.at(p) != 0 && !(*x.at(p)).is_finite();
    }
    invalid = warp_any(invalid);
    if tid() & 31 == 0 {
        *bad.at(tid() >> 5) = i32::from(invalid);
    }
    sync();
    if tid() != 0 {
        return;
    }
    for i in 1..(block_dim() >> 5) {
        invalid |= *bad.at(i) != 0;
    }
    *info = 0;
    *info.at(1) = 0;
    let ran = *ist.at(6) != 0;
    *iterations.at(step) = if *ist.at(3) == 0 {
        NO_ACTIVE
    } else if ran {
        *ist.at(5)
    } else {
        *ist.at(4)
    };
    *fallback.at(step) = if ran { *ist.at(4) } else { i32::MIN };
    if *ist.at(4) < 0 && abort_on_fail != 0 {
        atomic_cas(error, 0, RESIDENT_CG_FAILED);
    } else if invalid {
        atomic_cas(error, 0, RESIDENT_CG);
    }
}
