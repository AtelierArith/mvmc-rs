//! C 1.5 CalculateLS2LocalPower. T includes the minus sign in -Transfer.
//! Products C B A act on the original sample, A first, even if A or B A
//! ends at a node. opt_nbody keeps the electron labels and permutation sign.
use super::lanczos::{diagonal, Moment};
use super::*;
use core::ptr::null;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_triples(
    tile: *mut i32,
    ops: *const i32,
    nd: i32,
    nt: i32,
    ns: i32,
    first: i64,
    count: i32,
) {
    let k = thread_index();
    if k >= count || nt <= 0 {
        return;
    }
    let nt = i64::from(nt);
    let mut t = first + i64::from(k);
    let header = tile.at(7 * k);
    // The C contract admits only transfers or only exchanges in a bin.
    let pairs = *ops.at(offset(nd, 7) + 6);
    *header = 6 * pairs * k;
    *header.at(6) = -3 * pairs;
    let mut payload = tile.at(7 * count + *header);
    for _ in 0..3 {
        let op = ops.at(offset(nd + (t % nt) as i32, 7));
        for p in 0..pairs {
            let pair = op.at(3 * p);
            *payload = *pair + ns * *pair.at(2);
            *payload.at(1) = *pair.at(1) + ns * *pair.at(2);
            payload = payload.at(2);
        }
        t /= nt;
    }
}

// After ls_begin the partial H² is D H + T D. Use it for D(D H + T D).
// Add T D² here, (D T T + T D T + T T D) from each pair tile,
// and T T T from the longer strings. Each lane keeps walker order fixed.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn fold<T: Moment>(
    powers: *mut T,
    values: *const T,
    coeff: *const T,
    ops: *const i32,
    x: *const i32,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    nt: i32,
    degree: i32,
    first: i64,
    count: i32,
    stride: i32,
    w: i32,
) {
    let target = powers.at(offset(w, 3) + 2);
    let density = |op, next| diagonal(x, ns, ops, coeff, intra, inter, nd, op, next);
    let d = if degree == 3 {
        0.0
    } else {
        density(null(), null())
    };
    let mut sum = if degree == 1 {
        rc_scale((*powers.at(offset(w, 3) + 1)).as_complex(), d)
    } else {
        (*target).as_complex()
    };
    let v = values
        .at(offset(w, stride))
        .at(if degree == 1 { nd } else { 0 });
    let nt = i64::from(nt);
    for k in 0..count {
        if nt <= 0 {
            break;
        }
        let t = first + i64::from(k);
        let c = nd + (t % nt) as i32;
        let b = nd + ((t / nt) % nt) as i32;
        let a = nd + (t / nt / nt) as i32;
        let mut term = (*v.at(k)).as_complex();
        if rc_zero(term) {
            continue;
        }
        if degree == 1 {
            let dc = density(ops.at(offset(c, 7)), null());
            term = rc_scale(term, dc * dc);
        } else if degree == 2 {
            let right = ops.at(offset(b, 7));
            let left = ops.at(offset(c, 7));
            let db = density(right, null());
            let dcb = density(right, left);
            term = rc_scale(term, d + db + dcb);
        }
        term = (*coeff.at(c)).as_complex() * term;
        if degree >= 2 {
            term = (*coeff.at(b)).as_complex() * term;
        }
        if degree == 3 {
            term = (*coeff.at(a)).as_complex() * term;
        }
        sum = sum + term;
    }
    *target = T::from_complex(sum);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_third_add(
    powers: *mut f64,
    values: *const f64,
    coeff: *const f64,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    nt: i32,
    degree: i32,
    first: i64,
    count: i32,
    stride: i32,
    walkers: i32,
    complex_mode: i32,
    error: *const i32,
) {
    let w = thread_index();
    if w >= walkers || *error != 0 {
        return;
    }
    let x = occ.at(offset(w, 2 * ns));
    if complex_mode != 0 {
        fold(
            powers.cast::<Complex>(),
            values.cast::<Complex>(),
            coeff.cast::<Complex>(),
            ops,
            x,
            ns,
            intra,
            inter,
            nd,
            nt,
            degree,
            first,
            count,
            stride,
            w,
        );
    } else {
        fold(
            powers, values, coeff, ops, x, ns, intra, inter, nd, nt, degree, first, count, stride,
            w,
        );
    }
}
