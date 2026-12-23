//! Test-only entry points exercising the same reductions, panel routines
//! and partial-plane fallbacks as the production callers.

use super::*;
use core::ptr::{null, null_mut};

#[inline(always)]
unsafe fn probe_panel<T: ResidentScalar>(work: *mut T, output: *mut T, n: i32) {
    let tau = dynamic_shared::<T>();
    let value = resident_panel_pfaffian::<T, false>(
        work,
        n,
        tau,
        tau.at(n),
        null_mut(),
        null_mut(),
        null_mut(),
        null_mut(),
    );
    if tid() == 0 {
        *output.at(bid()) = value;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfaffian_panel_probe(
    input: *const f64,
    work: *mut f64,
    output: *mut f64,
    n: i32,
    lanes: i32,
) {
    let size = n * n * lanes;
    let base = i64::from(bid()) * i64::from(size);
    let plane = work.at(base);
    for i in block_range(0, size) {
        *plane.at(i) = *input.at(base).at(i);
    }
    sync();
    if lanes == 1 {
        probe_panel(plane, output, n);
    } else {
        probe_panel(plane.cast::<Complex>(), output.cast::<Complex>(), n);
    }
}

/// One block per plane. Skip the paired implementation to check
/// whether it restores the original input before falling back.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_reference_f64(
    a: *mut f64,
    w: *mut f64,
    out: *mut f64,
    pf: *mut f64,
    status: *mut i32,
    n: i32,
) {
    let plane = Plane::at_block(a, w, out, pf, status, n);
    if n >= 64 && n & 1 == 0 {
        plane.reference::<Wide>();
    } else {
        plane.reference::<Generic>();
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_reference_c64(
    a: *mut Complex,
    w: *mut Complex,
    out: *mut Complex,
    pf: *mut Complex,
    status: *mut i32,
    n: i32,
) {
    Plane::at_block(a, w, out, pf, status, n).reference::<Generic<true>>();
}

/// One 2x2 or 4x4 plane per walker, with identity electron sites.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn refactor_small(
    a: *const Complex,
    w: *mut Complex,
    out: *mut Complex,
    pf: *mut Complex,
    valid: *mut i32,
    n: i32,
) {
    let work = shared!(small_work, [Complex; 16]).cast::<Complex>();
    let vec = shared!(small_vec, [Complex; 8]).cast::<Complex>();
    let sites = [0, 1, 2, 3];
    let q = bid();
    let base = q * n * n;
    rc_refactor_walker(
        out.at(base),
        pf.at(q),
        valid.at(q),
        sites.as_ptr(),
        a.at(base),
        n,
        1,
        n,
        w.at(base),
        work,
        vec,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pivot_probe(
    a: *const Complex,
    _w: *mut Complex,
    _out: *mut Complex,
    _pf: *mut Complex,
    st: *mut i32,
    n: i32,
) {
    let q = bid();
    let pivot = rc_block_argmax(a.at(q * n * n), 0, n);
    if tid() == 0 {
        *st.at(q) = pivot;
    }
}

/// A single block refactors all projection planes for one real walker.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn resident_dense_probe(
    table: *const f64,
    inv: *mut f64,
    pf: *mut f64,
    valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    n: i32,
    count: i32,
) {
    let rs = dynamic_shared::<i32>();
    let vec = rs.at((n + 1) & !1).cast::<f64>();
    for i in block_range(0, n) {
        *rs.at(i) = i;
    }
    sync();
    resident_refactor_walker(
        inv,
        pf,
        valid,
        rs,
        table,
        n,
        count,
        n,
        fac,
        work,
        vec,
        null(),
    );
}

/// Match FSZ Lanczos scratch with site labels followed by two vectors.
/// The real repair probe reserves an additional mask after those vectors.
/// The extra valid slot records the block-wide refactor result.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn refactor_probe<T: ResidentScalar>(
    table: *const T,
    inv: *mut T,
    pf: *mut T,
    valid: *mut i32,
    fac: *mut T,
    work: *mut T,
    n: i32,
    count: i32,
    mode: i32,
    exchange: i32,
) {
    let walker = i64::from(bid());
    let nn = i64::from(n) * i64::from(n);
    let base = walker * i64::from(count);
    let inv = inv.at(base * nn);
    let pf = pf.at(base);
    let valid = valid.at(base + walker);
    let fac = fac.at(walker * nn);
    let work = work.at(walker * nn);
    let rs = dynamic_shared::<i32>();
    let vec = rs.at(n).cast::<T>();
    for i in block_range(0, n) {
        *rs.at(i) = if exchange != 0 && (i == 1 || i == 2) {
            3 - i
        } else {
            i
        };
    }
    let mut mask = null();
    if !T::COMPLEX {
        let slots = vec.at(2 * n).cast::<f64>();
        for q in block_range(0, count) {
            *slots.at(q) = if mode != 3 && q & 1 == 0 { 1.0 } else { 0.0 };
        }
        if mode != 0 {
            mask = slots;
        }
    }
    sync();
    if mode == 2 {
        for q in 0..count {
            resident_gather(fac, rs, n, -1, -1, table, q, n);
            let p = resident_block_pfaffian(fac, n, vec, vec.at(n));
            if tid() == 0 {
                *pf.at(q) = p;
            }
        }
        return;
    }
    let all =
        resident_refactor_walker(inv, pf, valid, rs, table, n, count, n, fac, work, vec, mask);
    let agreed = if !T::COMPLEX && mode == 3 {
        i32::from(sync_and(all != 0))
    } else {
        all
    };
    if tid() == 0 {
        *valid.at(count) = agreed;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn refactor_probe_f64(
    table: *const f64,
    inv: *mut f64,
    pf: *mut f64,
    valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    n: i32,
    count: i32,
    mode: i32,
    exchange: i32,
) {
    refactor_probe(table, inv, pf, valid, fac, work, n, count, mode, exchange);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn refactor_probe_c64(
    table: *const Complex,
    inv: *mut Complex,
    pf: *mut Complex,
    valid: *mut i32,
    fac: *mut Complex,
    work: *mut Complex,
    n: i32,
    count: i32,
    mode: i32,
    exchange: i32,
) {
    refactor_probe(table, inv, pf, valid, fac, work, n, count, mode, exchange);
}
