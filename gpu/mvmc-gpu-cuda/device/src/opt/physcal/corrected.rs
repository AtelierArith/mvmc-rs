//! First-step Green functions corrected by the local power.
use super::lanczos::{diagonal, for_allowed, Moment};
use super::*;

// Expand H G on the original configuration. H's diagonal acts after G,
// so count the net occupation changes of both pairs, including shared sites.
// For a forbidden G the local ratio is already zero.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_green_begin(
    hg: *mut f64,
    local: *const f64,
    ops: *const i32,
    occ: *const i32,
    coeff: *const f64,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    energy: i32,
    stride: i32,
    greens: i32,
    entries: i32,
    error: *const i32,
    complex_mode: i32,
    weights: *const f64,
) {
    let k = thread_index();
    if *error != 0 || k >= entries || greens <= 0 {
        return;
    }
    let (w, g) = (k / greens, k % greens);
    if !weights.is_null() && *weights.at(w) == 0.0 {
        return;
    }
    let op = ops.at(offset(energy + g, 7));
    let x = occ.at(offset(w, 2 * ns));
    let i = offset(w, stride) + (energy + g) as usize;
    if complex_mode != 0 {
        let d = diagonal(
            x,
            ns,
            ops,
            coeff.cast::<Complex>(),
            intra,
            inter,
            nd,
            op,
            core::ptr::null(),
        );
        *hg.cast::<Complex>().at(k) = rc_scale(*local.cast::<Complex>().at(i), d);
    } else {
        *hg.at(k) =
            diagonal(x, ns, ops, coeff, intra, inter, nd, op, core::ptr::null()) * *local.at(i);
    }
}

// One thread owns a walker and accumulates in Hamiltonian order across tiles.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_green_add(
    hg: *mut f64,
    values: *const f64,
    coeff: *const f64,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    path: i32,
    nd: i32,
    nt: i32,
    greens: i32,
    first: i32,
    count: i32,
    walkers: i32,
    error: *const i32,
    complex_mode: i32,
    weights: *const f64,
) {
    let w = thread_index();
    if *error != 0 || w >= walkers || (!weights.is_null() && *weights.at(w) == 0.0) {
        return;
    }
    let x = occ.at(offset(w, 2 * ns));
    for_allowed(
        x,
        ns,
        path,
        ops,
        nd + nt,
        nt,
        first,
        count,
        |k, row, col| {
            let j = offset(w, greens) + row as usize;
            let i = offset(w, count) + k as usize;
            if complex_mode != 0 {
                let dst = hg.cast::<Complex>().at(j);
                let c = *coeff.cast::<Complex>().at(nd + col);
                *dst = *dst + c * *values.cast::<Complex>().at(i);
            } else {
                *hg.at(j) += *coeff.at(nd + col) * *values.at(i);
            }
        },
    );
}

// Four C blocks per family, rp + 2*rq. TwoBodyGEx selects two one-body
// factors on the same walker before the sum. Only bin totals leave CUDA.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn green_sum<T: Moment>(
    out: *mut T,
    local: *const T,
    hg: *const T,
    powers: *const T,
    indices: *const i32,
    energy: i32,
    stride: i32,
    one: i32,
    two: i32,
    ex: i32,
    walkers: i32,
    window: i32,
    weights: *const f64,
) {
    let j = thread_index();
    let greens = one + two;
    if j >= greens + ex {
        return;
    }
    let factored = j >= greens;
    let (a, b) = if factored {
        let pair = indices.at(2 * (j - greens));
        (*pair, *pair.at(1))
    } else {
        (j, 0)
    };
    let (width, base) = if j < one {
        (one, 0)
    } else if factored {
        (ex, greens)
    } else {
        (two, one)
    };
    let dst = out.at(offset(base, 4)).at(j - base);
    let get = |r| {
        if window != 0 {
            *dst.at(offset(r, width))
        } else {
            <T as Field>::ZERO
        }
    };
    let (mut s0, mut s1, mut s2, mut s3) = (get(0), get(1), get(2), get(3));
    for w in 0..walkers {
        let weight = if weights.is_null() {
            1.0
        } else {
            *weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let g = local.at(offset(w, stride)).at(energy);
        let h = hg.at(offset(w, greens));
        let (mut v, mut u) = if factored {
            (*g.at(b), *h.at(b))
        } else {
            (T::ONE, *powers.at(offset(w, 2)))
        };
        let (mut left, mut moved) = (*g.at(a), *h.at(a));
        if j < one || factored {
            // C lslocgrn.c conjugates left OneBodyG and TwoBodyGEx entries.
            left = T::from_complex(rc_conj(left.as_complex())).scaled(weight);
            moved = T::from_complex(rc_conj(moved.as_complex())).scaled(weight);
        } else {
            // Direct TwoBodyG leaves its left value unchanged. C vmccal.c
            // calculateQCACAQDC weights the power before multiplying.
            v = v.scaled(weight);
            u = u.scaled(weight);
        }
        s0 = s0 + left * v;
        s1 = s1 + left * u;
        s2 = s2 + moved * v;
        s3 = s3 + moved * u;
    }
    *dst = s0;
    *dst.at(width) = s1;
    *dst.at(offset(2, width)) = s2;
    *dst.at(offset(3, width)) = s3;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_green_sum(
    out: *mut f64,
    local: *const f64,
    hg: *const f64,
    powers: *const f64,
    indices: *const i32,
    energy: i32,
    stride: i32,
    one: i32,
    two: i32,
    ex: i32,
    walkers: i32,
    window: i32,
    error: *const i32,
    complex_mode: i32,
    weights: *const f64,
) {
    if *error != 0 {
        return;
    }
    if complex_mode != 0 {
        green_sum(
            out.cast::<Complex>(),
            local.cast::<Complex>(),
            hg.cast::<Complex>(),
            powers.cast::<Complex>(),
            indices,
            energy,
            stride,
            one,
            two,
            ex,
            walkers,
            window,
            weights,
        );
    } else {
        green_sum(
            out, local, hg, powers, indices, energy, stride, one, two, ex, walkers, window, weights,
        );
    }
}
