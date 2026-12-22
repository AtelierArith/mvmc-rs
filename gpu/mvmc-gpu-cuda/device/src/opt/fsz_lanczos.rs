//! Detached Lanczos candidate checks for FSZ and BackFlow samples.
use super::*;

/// C lslocgrn_fsz.c checks the rebuild status even though the endpoint
/// product evaluator never needs to divide by intermediate amplitudes.
/// Use detached scratch to preserve the live sampler's inverse. Output
/// 0 = skipped, −1 = rejected, 1 = eligible.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn candidates<T: Ratio>(
    eligible: *mut f64,
    ops: *const i32,
    ele: *const i32,
    lookup: *const i32,
    valid: *const i32,
    slater: *const T,
    inv: *const T,
    pf: *const T,
    qp: *const T,
    overlap: *const T,
    tmp_inv: *mut T,
    tmp_pf: *mut T,
    tmp_valid: *mut i32,
    fac: *mut T,
    work: *mut T,
    ns: i32,
    n: i32,
    nq: i32,
    transfers: i32,
    error: *const i32,
) {
    let w = bid();
    let n2 = 2 * ns;
    if *error != 0 {
        return;
    }
    if !all_valid(valid, w, nq) {
        if tid() == 0 {
            *eligible.at(w) = 0.0;
        }
        return;
    }
    let (rs, vec) = scratch::<T>(n);
    let cfg = ele.at(offset(w, n));
    let map = lookup.at(offset(w, n2));
    let plane = offset(w, nq);
    let base = plane * offset(n, n);
    let rebuild = shared!(opt_fsz_rebuild, i32);
    for t in 0..transfers {
        let op = ops.at(offset(t, 7));
        let dst = *op;
        let slot = *map.at(*op.at(1));
        if slot < 0 || *map.at(dst) >= 0 {
            continue;
        }
        if tid() < 32 {
            // Branch on the bare projected Pfaffian ratio, before Gutzwiller
            // and Jastrow factors. At a node C uses direct two-hop products.
            let mut ip = T::ZERO;
            for q in 0..nq {
                let index = plane + q as usize;
                let row = inv.at(index * offset(n, n) + offset(slot, n));
                let s = slater.at(q as usize * offset(n2, n2)).at(dst);
                let ratio = single_ratio(row, s, cfg, n, n, ns, tid());
                ip = ip + *qp.at(q) * (ratio * *pf.at(index));
            }
            if tid() == 0 {
                *rebuild = i32::from((ip / *overlap.at(w)).magnitude() > 1.0e-12);
            }
        }
        for j in block_items(n) {
            *rs.at(j) = if j == slot { dst } else { *cfg.at(j) };
        }
        sync();
        let needed = *rebuild != 0;
        sync();
        if needed
            && resident_refactor_walker(
                tmp_inv.at(base),
                tmp_pf.at(plane),
                tmp_valid.at(plane),
                rs,
                slater,
                n,
                nq,
                n2,
                fac.at(base),
                work.at(base),
                vec,
                core::ptr::null(),
            ) == 0
        {
            if tid() == 0 {
                *eligible.at(w) = -1.0;
            }
            return;
        }
    }
    if tid() == 0 {
        *eligible.at(w) = 1.0;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_fsz_lanczos_candidates(
    eligible: *mut f64,
    ops: *const i32,
    ele: *const i32,
    lookup: *const i32,
    valid: *const i32,
    slater: *const f64,
    inv: *const f64,
    pf: *const f64,
    qp: *const f64,
    overlap: *const f64,
    tmp_inv: *mut f64,
    tmp_pf: *mut f64,
    tmp_valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    ns: i32,
    n: i32,
    nq: i32,
    transfers: i32,
    error: *const i32,
) {
    candidates(
        eligible, ops, ele, lookup, valid, slater, inv, pf, qp, overlap, tmp_inv, tmp_pf,
        tmp_valid, fac, work, ns, n, nq, transfers, error,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_complex_fsz_lanczos_candidates(
    eligible: *mut f64,
    ops: *const i32,
    ele: *const i32,
    lookup: *const i32,
    valid: *const i32,
    slater: *const Complex,
    inv: *const Complex,
    pf: *const Complex,
    qp: *const Complex,
    overlap: *const Complex,
    tmp_inv: *mut Complex,
    tmp_pf: *mut Complex,
    tmp_valid: *mut i32,
    fac: *mut Complex,
    work: *mut Complex,
    ns: i32,
    n: i32,
    nq: i32,
    transfers: i32,
    error: *const i32,
) {
    candidates(
        eligible, ops, ele, lookup, valid, slater, inv, pf, qp, overlap, tmp_inv, tmp_pf,
        tmp_valid, fac, work, ns, n, nq, transfers, error,
    );
}

// A BackFlow hop changes every occupied matrix entry. Reconstruct the
// bare trial overlap and check the inverse without committing a move.
// C lslocgrn_bf.c and lslocgrn_bf_fsz.c use distinct nodal branches.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_bf_lanczos_candidates(
    eligible: *mut f64,
    ops: *const i32,
    ele: *const i32,
    lookup: *const i32,
    valid: *const i32,
    bf_data: *const i32,
    bf_params: *const Complex,
    qp: *const Complex,
    overlap: *const Complex,
    tmp_inv: *mut Complex,
    tmp_pf: *mut Complex,
    tmp_valid: *mut i32,
    fac: *mut Complex,
    work: *mut Complex,
    ns: i32,
    n: i32,
    nq: i32,
    transfers: i32,
    error: *const i32,
    fsz: i32,
    canonical: i32,
    weights: *const f64,
) {
    let w = bid();
    if *error != 0 {
        return;
    }
    // Reweighting has already checked the detached factorization.
    let weight = if weights.is_null() {
        1.0
    } else {
        *weights.at(w)
    };
    if weight <= 0.0
        || !weight.is_finite()
        || (weights.is_null() && !all_valid(valid, w, nq))
        || (fsz != 0 && !rc_finite(*overlap.at(w)))
    {
        if tid() == 0 {
            *eligible.at(w) = 0.0;
        }
        return;
    }
    if fsz != 0 && rc_zero(*overlap.at(w)) {
        if tid() == 0 {
            *eligible.at(w) = -2.0;
        }
        return;
    }
    let (rs, vec) = scratch::<Complex>(n);
    let bf = ResidentBackflow {
        data: bf_data,
        params: bf_params,
        ns,
        fsz: fsz != 0,
    };
    let cfg = ele.at(offset(w, n));
    let map = lookup.at(offset(w, 2 * ns));
    let split = if fsz != 0 { n } else { n / 2 };
    let plane = offset(w, nq);
    let base = plane * offset(n, n);
    let trial = tmp_pf.at(plane);
    let a = fac.at(base);
    let mut nonfinite = false;
    for t in 0..transfers {
        let op = ops.at(offset(t, 7));
        let dst = *op + *op.at(2) * ns;
        let src = *op.at(1) + *op.at(2) * ns;
        let slot = *map.at(src);
        if slot < 0 || *map.at(dst) >= 0 {
            continue;
        }
        for j in block_items(n) {
            *rs.at(j) = if j == slot {
                dst
            } else {
                *cfg.at(j) + if j >= split { ns } else { 0 }
            };
        }
        sync();
        let mut ip = rc(0.0, 0.0);
        let mut singular = false;
        for q in 0..nq {
            bf.gather(a, core::ptr::null(), rs, n, -1, -1, q);
            let p = rc_block_pfaffian(a, n, vec, vec.at(n));
            if tid() == 0 {
                *trial.at(q) = p;
            }
            singular |= rc_zero(p);
            ip = rc_add(ip, rc_mul(*qp.at(q), p));
        }
        // Only normal canonical BackFlow always rebuilds. At a legacy
        // or FSZ node C instead evaluates direct two-hop products.
        let canonical_bf = fsz == 0 && canonical != 0;
        let rebuild = canonical_bf || rc_abs(rc_div(ip, *overlap.at(w))) > 1.0e-12;
        let ok = !rebuild
            || (!singular
                && bf.refactor(
                    tmp_inv.at(base),
                    trial,
                    trial,
                    tmp_valid.at(plane),
                    core::ptr::null(),
                    rs,
                    n,
                    nq,
                    a,
                    work.at(base),
                    vec,
                ) != 0);
        if !rc_finite(ip) || !ok {
            if tid() == 0 {
                *eligible.at(w) = -1.0;
            }
            return;
        }
        // If invertible planes cancel, the canonical energy divides by
        // zero only on a Pauli-allowed off-diagonal inner hop. A later
        // failed rebuild takes precedence over this vector check.
        if canonical_bf && rc_zero(ip) {
            for u in 0..transfers {
                let inner = ops.at(offset(u, 7));
                let a = *inner + *inner.at(2) * ns;
                let b = *inner.at(1) + *inner.at(2) * ns;
                let empty = a == src || (a != dst && *map.at(a) < 0);
                let filled = b == dst || (b != src && *map.at(b) >= 0);
                if empty && filled {
                    nonfinite = true;
                    break;
                }
            }
        }
    }
    if tid() == 0 {
        *eligible.at(w) = if nonfinite { -3.0 } else { weight };
    }
}
