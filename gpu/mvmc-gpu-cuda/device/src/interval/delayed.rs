//! Four-update queue from Julia-mVMC 47452f9, cuda_delayed_sampling.jl.
//! A rank-two update adds v uᵀ − u vᵀ + v eₐᵀ − eₐ vᵀ to the inverse.
//! The unit-vector correction is kept separately. Every return flushes
//! the queue into the spare inverse (factorization output during sampling).

use super::*;

pub(super) const DELAY: i32 = 4;

/// One packet per plane with four u vectors, four v vectors, their inner
/// products and the candidate ratio.
#[inline(always)]
pub(super) fn packet_size(n: i32) -> i32 {
    2 * DELAY * n + 2 * DELAY + 1
}

#[inline(always)]
unsafe fn warp_sum(mut x: f64) -> f64 {
    for distance in [16, 8, 4, 2, 1] {
        x += shfl_down(x, distance);
    }
    shfl(x, 0)
}

/// Accumulate the lower triangle once, negating for an upper entry.
#[inline(always)]
unsafe fn entry(
    inv: *const f64,
    data: *const f64,
    sites: *const i32,
    count: i32,
    col: i32,
    row: i32,
    n: i32,
) -> f64 {
    if col == row {
        return 0.0;
    }
    let c = min(col, row);
    let r = max(col, row);
    let mut value = *inv.at(r as usize + c as usize * n as usize);
    let u = data;
    let v = u.at(DELAY * n);
    for k in 0..count {
        let i = k * n + c;
        let j = k * n + r;
        value = fma(*u.at(i), *v.at(j), fma(-*u.at(j), *v.at(i), value));
        if r == *sites.at(k) {
            value -= *v.at(i);
        }
        if c == *sites.at(k) {
            value += *v.at(j);
        }
    }
    if col < row {
        value
    } else {
        -value
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn ratio(
    inv: *const f64,
    data: *mut f64,
    sites: *const i32,
    count: i32,
    row: *const f64,
    rs: *const i32,
    n: i32,
    n2: i32,
    a: i32,
    lane: i32,
    pf: f64,
    candidate: *mut f64,
) {
    let column = |j| *row.at(*rs.at(j) as usize * n2 as usize);
    let mut ratio = 0.0;
    for j in (lane..n).step_by(32) {
        ratio = fma(
            *inv.at(a as usize * n as usize + j as usize),
            column(j),
            ratio,
        );
    }
    ratio = warp_sum(ratio);
    let u = data;
    let v = u.at(DELAY * n);
    let dots = v.at(DELAY * n);
    for k in 0..count {
        let (mut udot, mut vdot) = (0.0, 0.0);
        for j in (lane..n).step_by(32) {
            let x = column(j);
            udot = fma(*u.at(k * n + j), x, udot);
            vdot = fma(*v.at(k * n + j), x, vdot);
        }
        udot = warp_sum(udot);
        vdot = warp_sum(vdot);
        if lane == 0 {
            udot += column(*sites.at(k));
            *dots.at(2 * k) = udot;
            *dots.at(2 * k + 1) = vdot;
            ratio = fma(*u.at(k * n + a), vdot, fma(-*v.at(k * n + a), udot, ratio));
            if a == *sites.at(k) {
                ratio += vdot;
            }
        }
    }
    if lane == 0 {
        *dots.at(2 * DELAY) = ratio;
        *candidate = -ratio * pf;
    }
}

/// Inactive lanes in the last plane group still take every block barrier.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn update(
    inv: *const f64,
    data: *mut f64,
    sites: *const i32,
    count: i32,
    tab: *const f64,
    qp: i32,
    rs: *const i32,
    n: i32,
    n2: i32,
    a: i32,
    v1: *mut f64,
    v2: *mut f64,
    v3: *mut f64,
    first: i32,
    stride: i32,
    active: bool,
) {
    let u = data;
    let v = u.at(DELAY * n);
    let dots = v.at(DELAY * n);
    if active {
        for j in strided(first, n, stride) {
            *v3.at(j) = slater(tab, qp, *rs.at(a), *rs.at(j), n2);
        }
    }
    sync();
    if active {
        for i in strided(first, n, stride) {
            let mut value = 0.0;
            if i == a {
                value = *dots.at(2 * DELAY);
            } else {
                for j in 0..n {
                    value = fma(
                        -*inv.at(j as usize * n as usize + i as usize),
                        *v3.at(j),
                        value,
                    );
                }
                for k in 0..count {
                    let di = *dots.at(2 * k);
                    let dj = *dots.at(2 * k + 1);
                    value = fma(*u.at(k * n + i), dj, fma(-*v.at(k * n + i), di, value));
                    if i == *sites.at(k) {
                        value += dj;
                    }
                }
            }
            *v1.at(i) = value;
            *v2.at(i) = entry(inv, data, sites, count, a, i, n);
        }
    }
    sync();
    if active {
        let scale = -1.0 / *v1.at(a);
        for i in strided(first, n, stride) {
            *u.at(count * n + i) = *v1.at(i);
            *v.at(count * n + i) = *v2.at(i) * scale;
        }
    }
    sync();
}

pub(super) unsafe fn flush(
    inv: &mut *mut f64,
    alternate: &mut *mut f64,
    data: *const f64,
    sites: *const i32,
    count: i32,
    n: i32,
    nq: i32,
) {
    if count == 0 || n <= 0 {
        return;
    }
    let nn = n as usize * n as usize;
    for e in block_elements(nn * nq as usize) {
        let q = e / nn;
        let k = (e % nn) as i32;
        *alternate.at(e) = entry(
            inv.at(q * nn),
            data.at(q * packet_size(n) as usize),
            sites,
            count,
            k / n,
            k % n,
            n,
        );
    }
    sync();
    core::mem::swap(inv, alternate);
}
