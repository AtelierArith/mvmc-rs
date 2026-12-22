//! Recompute detached sample weights before forming weighted observables.
use super::*;

/// vmcmake.c saves the squared log amplitude including the real part of
/// LogWeightRBM. vmccal.c uses the same counters for the new value.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn rbm_log_weight(
    occ: *const i32,
    rbm: *const i32,
    coefficients: *const f64,
    theta: *const f64,
    nh: i32,
    ns: i32,
    lanes: i32,
    w: i32,
) -> f64 {
    if rbm.is_null() {
        return 0.0;
    }
    let x = occ.at(offset(w, 2 * ns));
    let mut z = 0.0;
    for k in 0..4 * ns {
        let index = *rbm.at(k);
        if index < 0 {
            continue;
        }
        let value = if k < ns {
            *x.at(k) + *x.at(k + ns) - 1
        } else if k < 2 * ns {
            *x.at(k - ns) - *x.at(k)
        } else {
            2 * *x.at(k - 2 * ns) - 1
        };
        z += *coefficients.at(index * lanes) * f64::from(value);
    }
    for h in 0..nh {
        let k = (offset(w, nh) + h as usize) * lanes as usize;
        let a = *theta.at(k);
        let b = if lanes == 2 { *theta.at(k + 1) } else { 0.0 };
        z += log(hypot(cosh(a) * cos(b), sinh(a) * sin(b)));
    }
    z
}

// Preserve the sampling inverse, Pfaffians, overlap history and validity
// mask for the next interval. Only detached planes are updated here.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_reweight(
    sample_weights: *mut f64,
    overlaps: *mut f64,
    inverse: *mut f64,
    pf: *const f64,
    status: *const i32,
    qp_weights: *const f64,
    projection_logs: *const f64,
    sampled_log: *const f64,
    error: *const i32,
    n: i32,
    nq: i32,
    lanes: i32,
    ns: i32,
    occ: *const i32,
    rbm: *const i32,
    coefficients: *const f64,
    theta: *const f64,
    nh: i32,
) {
    let w = bid();
    if *error != 0 {
        return;
    }
    if tid() == 0 {
        let mut overlap = rc(0.0, 0.0);
        let mut valid = true;
        for q in 0..nq {
            let plane = offset(w, nq) + q as usize;
            if *status.at(plane) != 0 {
                valid = false;
                break;
            }
            if lanes == 1 {
                overlap.re += *qp_weights.at(q) * *pf.at(plane);
            } else {
                overlap = rc_add(
                    overlap,
                    rc_mul(
                        *qp_weights.cast::<Complex>().at(q),
                        *pf.cast::<Complex>().at(plane),
                    ),
                );
            }
        }
        let projection = *projection_logs.at(w);
        let corr = 2.0 * rbm_log_weight(occ, rbm, coefficients, theta, nh, ns, lanes, w);
        let saved = 2.0 * (projection + *sampled_log.at(w)) + corr;
        let measured = 2.0 * (log(rc_abs(overlap)) + projection) + corr;
        let weight = exp(measured - saved);
        *overlaps.at(w * lanes) = overlap.re;
        if lanes == 2 {
            *overlaps.at(2 * w + 1) = overlap.im;
        }
        *sample_weights.at(w) = if valid && weight.is_finite() {
            weight
        } else {
            0.0
        };
    }
    let entries = offset(n, n) * offset(nq, lanes);
    let table = inverse.at(entries * w as usize);
    for k in block_elements(entries) {
        *table.at(k) = -*table.at(k);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_reweight_total(
    total: *mut f64,
    weights: *const f64,
    walkers: i32,
    error: *mut i32,
    require_positive: i32,
) {
    if tid() != 0 || bid() != 0 || *error != 0 {
        return;
    }
    let mut sum = 0.0;
    for w in 0..walkers {
        sum += *weights.at(w);
    }
    *total = sum;
    if (require_positive != 0 && sum <= 0.0) || !sum.is_finite() {
        atomic_cas(error, 0, RESIDENT_ENERGY);
    }
}

// C stores sqrt(w)*O for OO and HO. Both complex stacks use the same weights.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_scale_sr_samples(
    deriv: *mut f64,
    energy: *mut f64,
    weights: *const f64,
    width: i32,
    walkers: i32,
    error: *const i32,
) {
    if *error != 0 || walkers <= 0 {
        return;
    }
    let row = bid();
    let root = sqrt(*weights.at(row % walkers));
    if tid() == 0 {
        *energy.at(row) = if root == 0.0 {
            0.0
        } else {
            root * *energy.at(row)
        };
    }
    let values = deriv.at(offset(row, width));
    for column in block_items(width) {
        *values.at(column) = if root == 0.0 {
            0.0
        } else {
            root * *values.at(column)
        };
    }
}

// Filter all observable rows together before forming the PhysCal denominator.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_reweight_filter(
    weights: *mut f64,
    values: *const f64,
    coefficients: *const f64,
    terms: i32,
    energies: i32,
    walkers: i32,
    lanes: i32,
    error: *const i32,
) {
    let w = thread_index();
    if w >= walkers || *error != 0 || *weights.at(w) == 0.0 {
        return;
    }
    let mut e = rc(0.0, 0.0);
    for t in 0..energies {
        let k = offset(w, terms) + t as usize;
        if lanes == 1 {
            e.re += *coefficients.at(t) * *values.at(k);
        } else {
            e = rc_add(
                e,
                rc_mul(
                    *coefficients.cast::<Complex>().at(t),
                    *values.cast::<Complex>().at(k),
                ),
            );
        }
    }
    if !(e.re + e.im).is_finite() {
        *weights.at(w) = 0.0;
    }
}
