//! One block per (walker, plane) for assembly and factorization, then
//! one per walker to commit. A failed resident rebuild retains the previous
//! tables. The host never needs a per-walker readback of the rebuild flags.

use super::*;

/// Assemble −S[rs,rs] in the layout expected by the batched solver. In
/// FSZ mode ne == n because the slots already hold spin-orbital indices.
#[inline(always)]
unsafe fn assemble(
    e: *const i32,
    table: *const f64,
    plane: *mut f64,
    q: i32,
    n: i32,
    ne: i32,
    ns: i32,
) {
    for (k, j, i) in plane_cells(n) {
        let ri = spin_site(e, i, ne, ns);
        let rj = spin_site(e, j, ne, ns);
        *plane.at(k) = -slater(table, q, ri, rj, 2 * ns);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_assemble(
    rec_walker: *const i32,
    ele: *const i32,
    table: *const f64,
    matrix: *mut f64,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
) {
    if nqp <= 0 {
        return;
    }
    let w = *rec_walker.at(bid() / nqp) as usize;
    let e = ele.at(w * n as usize);
    let plane = matrix.at(bid() as usize * n as usize * n as usize);
    assemble(e, table, plane, bid() % nqp, n, ne, nsite);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_commit(
    rec_walker: *const i32,
    output: *const f64,
    factors: *const f64,
    weights: *const f64,
    inv: *mut f64,
    pf: *mut f64,
    logip: *mut f64,
    aw: *mut i32,
    n: i32,
    nqp: i32,
) {
    let item = bid() as usize;
    let w = *rec_walker.at(item) as usize;
    let count = nqp as usize * n as usize * n as usize;
    for i in block_elements(count) {
        *inv.at(w * count + i) = -*output.at(item * count + i);
    }
    let dst = pf.at(w * nqp as usize);
    let src = factors.at(item * nqp as usize);
    for q in block_items(nqp) {
        *dst.at(q) = *src.at(q);
    }
    sync();
    if tid() == 0 {
        *logip.at(w) = log(sampling_magnitude(dst, weights, nqp, 0.0) + 1e-100);
        *aw.at(w) = 0;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_resident_factor(
    rebuild: *const i32,
    error: *const i32,
    ele: *const i32,
    table: *const f64,
    matrix: *mut f64,
    work: *mut f64,
    output: *mut f64,
    factors: *mut f64,
    status: *mut i32,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
    check_initial: i32,
) {
    if nqp <= 0 {
        return;
    }
    let w = bid() / nqp;
    if *error != 0 || *rebuild.at(w) == 0 {
        return;
    }
    let q = bid() % nqp;
    let offset = bid() as usize * n as usize * n as usize;
    let e = ele.at(w as usize * n as usize);
    assemble(e, table, matrix.at(offset), q, n, ne, nsite);
    sync();
    body_f64(matrix, work, output, factors, status, n);
    if check_initial != 0 {
        // A rounded pivot at a node can leave a finite but unusable inverse.
        // Bound the rounding on the diagonal of A A⁻¹ before the initial walk.
        sync();
        let nu = f64::from(n) * (0.5 * f64::EPSILON);
        let gamma = nu / (1.0 - nu);
        let mut bad = false;
        for i in block_items(n) {
            let ri = spin_site(e, i, ne, nsite);
            let mut magnitude = 0.0;
            for j in 0..n {
                let rj = spin_site(e, j, ne, nsite);
                let term =
                    slater(table, q, ri, rj, 2 * nsite) * *output.at(offset + (i * n + j) as usize);
                magnitude += term.abs();
            }
            bad |= !magnitude.is_finite() || gamma * magnitude >= 1.0;
        }
        if sync_or(bad) && tid() == 0 {
            *status.at(bid()) = -1;
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_complex_factor(
    rebuild: *const i32,
    error: *const i32,
    ele: *const i32,
    table: *const Complex,
    matrix: *mut Complex,
    work: *mut Complex,
    output: *mut Complex,
    factors: *mut Complex,
    status: *mut i32,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
    bf_data: *const i32,
    bf_params: *const Complex,
    occ: *const i32,
) {
    if nqp <= 0 {
        return;
    }
    let w = bid() / nqp;
    if *error != 0 || *rebuild.at(w) == 0 {
        return;
    }
    let q = bid() % nqp;
    let a = matrix.at(bid() as usize * n as usize * n as usize);
    let e = ele.at(w as usize * n as usize);
    let bf = ResidentBackflow {
        data: bf_data,
        params: bf_params,
        ns: nsite,
        fsz: ne == n,
    };
    let o = occ.at(w as usize * 2 * nsite as usize);
    for (k, j, i) in plane_cells(n) {
        let ri = spin_site(e, i, ne, nsite);
        let rj = spin_site(e, j, ne, nsite);
        *a.at(k) = if bf_data.is_null() {
            rc_neg(slater(table, q, ri, rj, 2 * nsite))
        } else if j < i {
            bf.upper(o, core::ptr::null(), n, q, rj, ri, -1)
        } else if j > i {
            rc_neg(bf.upper(o, core::ptr::null(), n, q, ri, rj, -1))
        } else {
            rc(0.0, 0.0)
        };
    }
    sync();
    body_c64::<false>(matrix, work, output, factors, status, n);
}

/// Julia's cuda_batched_inverse.jl validity contract. An invalid plane
/// publishes a zero Pfaffian, and callers never read its inverse.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn publish<T: Copy>(
    status: *const i32,
    output: *const T,
    factors: *const T,
    inv: *mut T,
    pf: *mut T,
    valid: *mut i32,
    n: i32,
    nqp: i32,
    neg: impl Fn(T) -> T,
    is_valid: impl Fn(T) -> bool,
) {
    let first = bid() as usize * nqp as usize;
    let base = first * n as usize * n as usize;
    for i in block_elements(nqp as usize * n as usize * n as usize) {
        *inv.at(base + i) = neg(*output.at(base + i));
    }
    for q in block_items(nqp) {
        let index = first + q as usize;
        let value = *factors.at(index);
        *pf.at(index) = value;
        *valid.at(index) = i32::from(*status.at(index) == 0 && is_valid(value));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_resident_commit(
    rebuild: *const i32,
    error: *mut i32,
    status: *const i32,
    output: *const f64,
    factors: *const f64,
    weights: *const f64,
    inv: *mut f64,
    pf: *mut f64,
    logip: *mut f64,
    aw: *mut i32,
    valid: *mut i32,
    n: i32,
    nqp: i32,
    history: *mut f64,
    repair: i32,
    guide_scale: f64,
) {
    let w = bid();
    if *rebuild.at(w) == 0 {
        return;
    }
    let base = w as usize * nqp as usize;
    let plane = factors.at(base);
    let mut good = false;
    let mut log_overlap = 0.0;
    if tid() == 0 {
        let ip = sampling_magnitude(plane, weights, nqp, guide_scale);
        good = ip.is_finite() && ip != 0.0;
        log_overlap = log(ip
            + if repair != 0 || guide_scale > 0.0 {
                0.0
            } else {
                1e-100
            });
        if repair != 0 {
            for q in 0..nqp {
                good &= *status.at(base + q as usize) == 0 && *plane.at(q) != 0.0;
            }
            if good {
                RepairHistory::new(history, w, nqp, false).reset(plane);
            }
        }
        if !good {
            atomic_cas(error, 0, RESIDENT_REBUILD);
        }
    }
    if !sync_or(good) {
        return;
    }
    publish(
        status,
        output,
        factors,
        inv,
        pf,
        valid,
        n,
        nqp,
        |p| -p,
        |p| p.is_finite() && p != 0.0,
    );
    if tid() == 0 {
        *logip.at(w) = log_overlap;
        *aw.at(w) = 0;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_complex_commit(
    rebuild: *const i32,
    error: *mut i32,
    status: *const i32,
    output: *const Complex,
    factors: *const Complex,
    weights: *const Complex,
    inv: *mut Complex,
    pf: *mut Complex,
    logip: *mut f64,
    aw: *mut i32,
    valid: *mut i32,
    n: i32,
    nqp: i32,
    backflow: i32,
) {
    let w = bid();
    if *rebuild.at(w) == 0 {
        return;
    }
    let base = w as usize * nqp as usize;
    let mut good = false;
    let mut log_overlap = 0.0;
    if tid() == 0 {
        let ip = complex::overlap(weights, factors.at(base), nqp);
        good = rc_finite(ip) && !rc_zero(ip);
        if backflow != 0 {
            for q in 0..nqp {
                good &= *status.at(base + q as usize) == 0;
            }
        }
        log_overlap = rc_log_ip(ip);
        if !good {
            atomic_cas(error, 0, RESIDENT_REBUILD);
        }
    }
    if !sync_or(good) {
        return;
    }
    publish(
        status,
        output,
        factors,
        inv,
        pf,
        valid,
        n,
        nqp,
        rc_neg,
        |p| rc_finite(p) && !rc_zero(p),
    );
    if tid() == 0 {
        *logip.at(w) = log_overlap;
        *aw.at(w) = 0;
    }
}

/// A rebuild takes at least nsite + 1 accepts from an empty window. The
/// host can therefore enqueue a bounded schedule. Check its postcondition.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_resident_complete(
    hop_off: *const i32,
    hops: i32,
    error: *mut i32,
    walkers: i32,
) {
    let w = bid() * block_dim() + tid();
    if w < walkers && *hop_off.at(w) < hops {
        atomic_cas(error, 0, RESIDENT_SCHEDULE);
    }
}
