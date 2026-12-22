//! Complex Green functions and the stacked SR energy vector.
//! Projection uses real coefficients (C LogProjVal and LogProjRatio).
use super::*;

/// C GreenFunc1/2/N conjugate the complete ratio, including the RBM phase.
#[inline(always)]
fn green(newip: Complex, ip: Complex, delta: f64, rbm_log: Option<Complex>) -> Complex {
    let Some(z) = rbm_log else {
        return rc_conj(rc_scale(rc_div(newip, ip), exp(delta)));
    };
    let (sine, cosine) = libm::sincos(z.im);
    let phase = rc(cosine, sine);
    let projection = rc_scale(rc_scale(phase, exp(z.re)), exp(delta));
    rc_conj(rc_div(rc_mul(projection, newip), ip))
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy_terms_c(
    values: *mut Complex,
    ops: *const i32,
    cfg: *const i32,
    occ: *const i32,
    lookup: *const i32,
    overlaps: *const Complex,
    gutz: *const i32,
    jast: *const i32,
    proj: *const f64,
    slater: *const Complex,
    weights: *const Complex,
    inv: *const Complex,
    pf: *const Complex,
    ns: i32,
    ne: i32,
    nq: i32,
    ng: i32,
    nj: i32,
    terms: i32,
    batch: i32,
    error: *const i32,
    valid: *const i32,
    fsz: i32,
    projected_path: i32,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const Complex,
    theta: *const Complex,
    nh: i32,
    sample_weights: *const f64,
) {
    let lane = tid() % 32;
    let index = bid() * (block_dim() / 32) + tid() / 32;
    if terms <= 0 || ns <= 0 || index >= terms * batch || *error != 0 {
        return;
    }
    let (t, w) = (index % terms, index / terms);
    if (!sample_weights.is_null() && *sample_weights.at(w) == 0.0) || !all_valid(valid, w, nq) {
        return;
    }
    let walker = Walker::new(
        w,
        cfg,
        occ,
        lookup,
        gutz,
        jast,
        proj,
        ns,
        ne,
        ng,
        nj,
        dh,
        n2dh,
        n4dh,
        fsz,
        projected_path,
    );
    let op = ops.at(offset(t, 7));
    let Some(moved) = walker.moved(op, lane, values.at(index)) else {
        return;
    };
    let delta = walker.projection.delta(op, lane, walker.fsz, None);
    let ip = walker.updated_overlap(moved, lane, offset(w, nq), nq, slater, weights, inv, pf);
    let rbm_log = rbm_for(rbm, rbmw, theta, nh, w)
        .map(|model| model.log_ratio(op, core::ptr::null(), core::ptr::null(), 2 * ne, ns, lane));
    if lane == 0 {
        *values.at(index) = green(ip, *overlaps.at(w), delta, rbm_log);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy_fallback_c(
    values: *mut Complex,
    ops: *const i32,
    cfg: *const i32,
    occ: *const i32,
    lookup: *const i32,
    overlaps: *const Complex,
    gutz: *const i32,
    jast: *const i32,
    proj: *const f64,
    slater: *const Complex,
    weights: *const Complex,
    valid: *const i32,
    fac: *mut Complex,
    ns: i32,
    ne: i32,
    nq: i32,
    ng: i32,
    nj: i32,
    terms: i32,
    batch: i32,
    error: *const i32,
    fsz: i32,
    bf_data: *const i32,
    bf_params: *const Complex,
    has_nbody: i32,
    sample_weights: *const f64,
    projected_path: i32,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const Complex,
    theta: *const Complex,
    nh: i32,
) {
    let w = bid();
    if w >= batch
        || ns <= 0
        || *error != 0
        || (!sample_weights.is_null() && *sample_weights.at(w) == 0.0)
    {
        return;
    }
    let fast = bf_data.is_null() && all_valid(valid, w, nq);
    if fast && has_nbody == 0 {
        return;
    }
    let walker = Walker::new(
        w,
        cfg,
        occ,
        lookup,
        gutz,
        jast,
        proj,
        ns,
        ne,
        ng,
        nj,
        dh,
        n2dh,
        n4dh,
        fsz,
        projected_path,
    );
    let n = 2 * ne;
    let (rs, vec) = scratch::<Complex>(n);
    let resolution = shared!(opt_full_move_c, Resolution);
    let delta = shared!(opt_full_delta_c, f64);
    let ip = shared!(opt_full_ip_c, Complex);
    let a = fac.at(offset(w, nq) * offset(n, n));
    let rbm = rbm_for(rbm, rbmw, theta, nh, w);
    let payload = ops.at(offset(terms, 7));
    let bf = ResidentBackflow {
        data: bf_data,
        params: bf_params,
        ns,
        fsz: fsz != 0,
    };
    for t in 0..terms {
        let op = ops.at(offset(t, 7));
        if fast && *op.at(6) >= 0 {
            continue;
        }
        let value = values.at(offset(w, terms)).at(t);
        if tid() == 0 {
            *ip = rc(0.0, 0.0);
        }
        let status = walker.prepare(op, payload, rs, None, resolution, delta);
        if status != 0 {
            if tid() == 0 {
                *value = rc(if status > 0 { 1.0 } else { 0.0 }, 0.0);
            }
            sync();
            continue;
        }
        for q in 0..nq {
            if !bf_data.is_null() {
                bf.gather(a, core::ptr::null(), rs, n, -1, -1, q);
            } else {
                rc_gather(a, rs, n, -1, -1, slater, q, 2 * ns);
            }
            let p = rc_block_pfaffian(a, n, vec, vec.at(n));
            if tid() == 0 {
                *ip = rc_add(*ip, rc_mul(*weights.at(q), p));
            }
        }
        if tid() < 32 {
            let rbm_log = rbm.map(|model| model.log_ratio(op, payload, rs, n, ns, tid()));
            if tid() == 0 {
                *value = green(*ip, *overlaps.at(w), *delta, rbm_log);
            }
        }
        sync();
    }
}

// C calham.c. Store e = Σ coefficient_t value_t as E = [Re e; −Im e],
// with both components spanning all samples.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy_c(
    energies: *mut f64,
    values: *const Complex,
    coefficients: *const Complex,
    terms: i32,
    batch: i32,
    error: *mut i32,
    sample_weights: *mut f64,
    samples: i32,
) {
    let w = thread_index();
    if w >= batch
        || atomic_load(error) != 0
        || (!sample_weights.is_null() && *sample_weights.at(w) == 0.0)
    {
        return;
    }
    let mut e = rc(0.0, 0.0);
    for t in 0..terms {
        e = rc_add(
            e,
            rc_mul(*coefficients.at(t), *values.at(offset(w, terms)).at(t)),
        );
    }
    *energies.at(w) = e.re;
    *energies.at(samples + w) = -e.im;
    if !sample_weights.is_null() && !(e.re + e.im).is_finite() {
        *sample_weights.at(w) = 0.0;
    } else if !rc_finite(e) {
        atomic_cas(error, 0, RESIDENT_ENERGY);
    }
}
