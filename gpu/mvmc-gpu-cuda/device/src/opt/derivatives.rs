//! Projection, Slater, BackFlow and RBM derivatives for SR.
//!
//! Complex parameters use interleaved real/imaginary columns. C forms real
//! S_ij = Re<O_i* O_j> − Re<O_i> Re<O_j> and g_i = −2 dt (Re<e O_i> −
//! Re<e> Re<O_i>). With D = [Re O; Im O] and E = [Re e; −Im e], DᵀD/W
//! and DᵀE/W give these uncentered moments. Only the first W rows enter
//! Re<O_i>. This lets the same real solvers handle both parameterizations.

use super::*;

/// Julia CSC rows decode to (C column, C row) in the column-major view.
#[inline(always)]
unsafe fn coordinate(xyz: *const i32, k: i32, lookup: *const i32) -> (i32, i32, i32) {
    let entry = xyz.at(offset(k, 3));
    (*lookup.at(*entry.at(1)), *lookup.at(*entry), *entry.at(2))
}

/// For a singular plane, opt_cofactors already stored the exact minor.
#[inline(always)]
unsafe fn cofactor<T: Copy + core::ops::Mul<Output = T>>(
    valid: *const i32,
    pf: *const T,
    inv: *const T,
    plane: usize,
    n: i32,
    k: usize,
) -> T {
    let stored = *inv.at(plane * offset(n, n) + k);
    if *valid.at(plane) != 0 {
        *pf.at(plane) * stored
    } else {
        stored
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_derivatives(
    deriv: *mut f64,
    counts: *const i32,
    lookup: *const i32,
    columns: *const i32,
    xyz: *const i32,
    coeff: *const f64,
    inv: *const f64,
    pf: *const f64,
    weights: *const f64,
    overlaps: *const f64,
    np: i32,
    nproj: i32,
    ns: i32,
    ne: i32,
    nq: i32,
    batch: i32,
    error: *mut i32,
    valid: *const i32,
    nrbm: i32,
    fix: *const f64,
    nfix: i32,
    nopt: i32,
    sample_weights: *const f64,
) {
    let lane = tid() % 32;
    let index = bid() * (block_dim() / 32) + tid() / 32;
    if batch <= 0 || index >= np * batch || warp_failed(error) {
        return;
    }
    let (w, p) = (index % batch, index / batch);
    if !sample_weights.is_null() && *sample_weights.at(w) == 0.0 {
        return;
    }
    let output = deriv.at(offset(w, np)).at(p);
    if p < nproj {
        if lane == 0 {
            *output = f64::from(*counts.at(offset(w, nproj)).at(p));
        }
        return;
    }
    if p < nproj + nrbm {
        return; // opt_rbm_diff writes the RBM block.
    }
    let first = offset(w, nq);
    if p >= np - nopt {
        // C calculateOptTransDiff (vmccal.c:652-665). Divide this sector's
        // fixed-weight Pfaffian sum by the total overlap. An invalid plane
        // contributes Pf = 0.
        if lane == 0 {
            let block = pf.at(first + offset(p - (np - nopt), nfix));
            let mut ip = 0.0;
            for j in 0..nfix {
                ip += *fix.at(j) * *block.at(j);
            }
            let value = ip / *overlaps.at(w);
            *output = value;
            if !value.is_finite() {
                atomic_cas(error, 0, RESIDENT_DERIVATIVES);
            }
        }
        return;
    }

    let n = 2 * ne;
    let lookup = lookup.at(offset(w, 2 * ns));
    let reciprocal = 1.0 / *overlaps.at(w);
    let mut sum = 0.0;
    for k in strided(*columns.at(p) + lane, *columns.at(p + 1), 32) {
        let (i, j, q) = coordinate(xyz, k, lookup);
        if i >= 0 && i < j {
            let minor = cofactor(
                valid,
                pf,
                inv,
                first + q as usize,
                n,
                offset(j, n) + i as usize,
            );
            let numerator = -*weights.at(q) * minor;
            let sensitivity = if reciprocal.is_finite() && reciprocal.abs() >= f64::MIN_POSITIVE {
                numerator * reciprocal
            } else {
                numerator / *overlaps.at(w)
            };
            sum += *coeff.at(k) * sensitivity;
        }
    }
    sum = opt_warp_sum(sum);
    if lane == 0 {
        *output = sum;
        // Diagnose the derivative before SR can turn it into a solve failure.
        if !sum.is_finite() {
            atomic_cas(error, 0, RESIDENT_DERIVATIVES);
        }
    }
}

// C SlaterElmDiff_fcmp. Each parameter contributes the columns O and iO.
// For a projection parameter C explicitly zeros the second column.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_derivatives_c(
    deriv: *mut f64,
    counts: *const i32,
    lookup: *const i32,
    columns: *const i32,
    xyz: *const i32,
    coeff: *const f64,
    inv: *const Complex,
    pf: *const Complex,
    weights: *const Complex,
    overlaps: *const Complex,
    np: i32,
    nproj: i32,
    ns: i32,
    ne: i32,
    nq: i32,
    batch: i32,
    error: *mut i32,
    valid: *const i32,
    bf_data: *const i32,
    bf_params: *const Complex,
    cfg: *const i32,
    occ: *const i32,
    fsz: i32,
    sample_weights: *const f64,
    opt_trans_fix: *const Complex,
    nopt: i32,
    samples: i32,
    nrbm: i32,
    real_input: i32,
) {
    let lane = tid() % 32;
    let index = bid() * (block_dim() / 32) + tid() / 32;
    if batch <= 0 || index >= np * batch || warp_failed(error) {
        return;
    }
    let (w, p) = (index % batch, index / batch);
    if !sample_weights.is_null() && *sample_weights.at(w) == 0.0 {
        return;
    }
    let re = deriv.at(2 * (offset(w, np) + p as usize));
    let im = re.at(2 * offset(samples, np));
    if p < nproj {
        if lane == 0 {
            *re = f64::from(*counts.at(offset(w, nproj)).at(p));
            *im = 0.0;
            *re.at(1) = 0.0;
            *im.at(1) = 0.0;
        }
        return;
    }
    if p < nproj + nrbm {
        return; // opt_rbm_diff writes these entries.
    }

    let n = 2 * ne;
    let first = offset(w, nq);
    let mut sum = rc(0.0, 0.0);
    let sector = nopt > 0 && p >= np - nopt;
    if sector {
        // C calculateOptTransDiff sums in plane order, without conjugation
        // or the variational coefficient of the sector.
        if lane == 0 {
            let nfix = nq / nopt;
            let block = pf.at(first + offset(p - (np - nopt), nfix));
            for j in 0..nfix {
                sum = rc_add(sum, rc_mul(*opt_trans_fix.at(j), *block.at(j)));
            }
        }
    } else if !bf_data.is_null() {
        let bf = ResidentBackflow {
            data: bf_data,
            params: bf_params,
            ns,
            fsz: fsz != 0,
        };
        let e = cfg.at(offset(w, n));
        let o = occ.at(offset(w, 2 * ns));
        let split = if fsz != 0 { n } else { ne };
        let site = |i| *e.at(i) + if i >= split { ns } else { 0 };
        if n > 0 {
            for q in 0..nq {
                for k in strided(lane, n * n, 32) {
                    let (i, j) = (k % n, k / n);
                    if i >= j {
                        continue;
                    }
                    let d = bf.upper(o, core::ptr::null(), n, q, site(i), site(j), p);
                    let minor = cofactor(valid, pf, inv, first + q as usize, n, k as usize);
                    sum = rc_add(sum, rc_mul(rc_mul(*weights.at(q), minor), d));
                }
            }
        }
    } else {
        let lookup = lookup.at(offset(w, 2 * ns));
        for k in strided(*columns.at(p) + lane, *columns.at(p + 1), 32) {
            let (i, j, q) = coordinate(xyz, k, lookup);
            if i >= 0 && i < j {
                let minor = cofactor(
                    valid,
                    pf,
                    inv,
                    first + q as usize,
                    n,
                    offset(j, n) + i as usize,
                );
                sum = rc_add(sum, rc_scale(rc_mul(*weights.at(q), minor), *coeff.at(k)));
            }
        }
    }
    sum = rc_warp_sum(sum);
    if lane == 0 {
        let numerator = if !bf_data.is_null() || sector {
            sum
        } else {
            rc_neg(sum)
        };
        let value = rc_div(numerator, *overlaps.at(w));
        *re = value.re;
        // BackFlow uses complex pairs even for C's real solver. Padding
        // must not introduce variances into the global diagonal cutoff.
        let fixed_imag = real_input != 0 || (!bf_data.is_null() && p == *bf_data);
        *im = if real_input != 0 { 0.0 } else { value.im };
        *re.at(1) = if fixed_imag { 0.0 } else { -value.im };
        *im.at(1) = if fixed_imag { 0.0 } else { value.re };
        if !rc_finite(value) {
            atomic_cas(error, 0, RESIDENT_DERIVATIVES);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_rbm_theta(
    theta: *mut f64,
    occ: *const i32,
    rbm: *const i32,
    rbmw: *const f64,
    ns: i32,
    nh: i32,
    batch: i32,
    error: *const i32,
    complex_mode: i32,
) {
    let k = offset(bid(), block_dim()) + tid() as usize;
    if nh <= 0 || k >= offset(batch, nh) || *error != 0 {
        return;
    }
    let w = k / nh as usize;
    let h = (k % nh as usize) as i32;
    let x = ResidentOcc {
        o: occ.at(w * 2 * ns as usize),
        nsite: ns,
    };
    if complex_mode != 0 {
        *theta.cast::<Complex>().at(k) = resident_rbm_make(rbm, rbmw.cast(), x, ns, nh, h);
    } else {
        *theta.at(k) = resident_rbm_make(rbm, rbmw, x, ns, nh, h);
    }
}

/// Complex tanh scaled by exp(−2|x|) to avoid overflow for strongly
/// polarized hidden fields. The denominator is sinh²(x) + cos²(y).
#[inline(always)]
fn opt_rbm_tanh(z: Complex) -> Complex {
    let scale = exp(-z.re.abs());
    let sh = copysign(-0.5 * expm1(-2.0 * z.re.abs()), z.re);
    let ch = 0.5 * (1.0 + scale * scale);
    let c = scale * cos(z.im);
    let denominator = sh * sh + c * c;
    rc(sh * ch / denominator, scale * sin(z.im) * c / denominator)
}

// C RBMDiff (rbm.c:325-385). One thread per walker preserves the
// accumulation order for tied parameters. Complex SR stacks Re O and
// Im O over all samples and stores iO in the imaginary parameter slot.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_rbm_diff(
    deriv: *mut f64,
    occ: *const i32,
    theta: *const f64,
    rbm: *const i32,
    np: i32,
    nproj: i32,
    nrbm: i32,
    ns: i32,
    nh: i32,
    batch: i32,
    error: *mut i32,
    samples: i32,
    sample_weights: *const f64,
) {
    let w = thread_index();
    if w >= batch
        || atomic_load(error) != 0
        || (!sample_weights.is_null() && *sample_weights.at(w) == 0.0)
    {
        return;
    }
    let stride = if samples != 0 { 2 } else { 1 };
    let re = deriv.at((offset(w, np) + nproj as usize) * stride as usize);
    let im = re.at(offset(samples, np) * 2);
    let x = occ.at(offset(w, 2 * ns));
    for p in 0..nrbm {
        *re.at(stride * p) = 0.0;
        if samples != 0 {
            *im.at(2 * p) = 0.0;
        }
    }
    let add = |p: i32, z: Complex| {
        if p >= 0 {
            *re.at(stride * p) += z.re;
            if samples != 0 {
                *im.at(2 * p) += z.im;
            }
        }
    };
    for r in 0..ns {
        add(*rbm.at(r), rc(f64::from(*x.at(r) + *x.at(r + ns) - 1), 0.0));
        add(
            *rbm.at(ns + r),
            rc(f64::from(*x.at(r) - *x.at(r + ns)), 0.0),
        );
    }
    for rs in 0..2 * ns {
        add(*rbm.at(2 * ns + rs), rc(f64::from(2 * *x.at(rs) - 1), 0.0));
    }
    for h in 0..nh {
        let family = resident_rbm_family(rbm, ns, h);
        let bias = *rbm.at(4 * ns + nh + h);
        let c = resident_rbm_coupling(rbm, ns, nh, h);
        let k = offset(w, nh) + h as usize;
        let t = if samples != 0 {
            opt_rbm_tanh(*theta.cast::<Complex>().at(k))
        } else {
            rc(tanh(*theta.at(k)), 0.0)
        };
        add(bias, t);
        if *c < 0 {
            continue;
        }
        let width = if family == 2 { 2 * ns } else { ns };
        for rs in 0..width {
            let xi = match family {
                0 => *x.at(rs) + *x.at(rs + ns) - 1,
                1 => *x.at(rs) - *x.at(rs + ns),
                _ => 2 * *x.at(rs) - 1,
            };
            add(*c.at(rs), rc_scale(t, f64::from(xi)));
        }
    }
    for p in 0..nrbm {
        if samples != 0 {
            *re.at(2 * p + 1) = -*im.at(2 * p);
            *im.at(2 * p + 1) = *re.at(2 * p);
        }
        if !(*re.at(stride * p)).is_finite() || (samples != 0 && !(*im.at(2 * p)).is_finite()) {
            atomic_cas(error, 0, RESIDENT_DERIVATIVES);
        }
    }
}
