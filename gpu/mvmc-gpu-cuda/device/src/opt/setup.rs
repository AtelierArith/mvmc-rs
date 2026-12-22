//! Walker initialization and the projected Slater and occupation tables.
use super::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_fill(out: *mut i32, value: i32, n: i32) {
    let i = thread_index();
    if i < n {
        *out.at(i) = value;
    }
}

/// Each walker consumes its own fixed-length segment of the random tape.
/// Even a failed bounded draw leaves the cursor at the end of that segment.
struct Draws {
    tape: *const u32,
    cursor: i32,
    length: i32,
    good: bool,
}

impl Draws {
    #[inline(always)]
    unsafe fn bounded(&mut self, bound: i32) -> i32 {
        let bound = bound as u32;
        if bound != 0 {
            let threshold = bound.wrapping_neg() % bound;
            while self.cursor < self.length {
                let word = *self.tape.at(self.cursor);
                self.cursor += 1;
                if word >= threshold {
                    return (word % bound) as i32;
                }
            }
        }
        self.good = false;
        0
    }

    #[inline(always)]
    unsafe fn shuffle(&mut self, sites: *mut i32, count: i32) {
        for k in (2..=count).rev() {
            let j = self.bounded(k);
            swap_cell(sites.at(k - 1), sites.at(j));
        }
    }
}

// Julia initial_configuration_kernel! (cuda_initial_sampling.jl:13-80).
// A uniform label permutation assigns the local-spin sites in site order.
// Each spin then shuffles the same nonlocal pool cumulatively, and fills
// its unassigned labels in order. A null loc still consumes the same words.
//
// FSZ uses C makeInitialSample_fsz. Labels below nup (Ne + 2Sz/2, or Ne
// for 2Sz = -1) are up. Store site + spin*ns in each slot. When nup is ne,
// the draw order agrees with normal sampling.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_initial(
    cfg: *mut i32,
    scratch: *mut i32,
    tape: *const u32,
    pending: *const i32,
    candidate: *mut i32,
    loc: *const i32,
    ns: i32,
    ne: i32,
    batch: i32,
    nup: i32,
    fsz: i32,
    projected_path: i32,
) {
    let w = thread_index();
    if w >= batch || *pending.at(w) == 0 {
        return;
    }
    let n = 2 * ne;
    let words = n + 2 * ns + 16;
    let mut draws = Draws {
        tape: tape.at(offset(w, words)),
        cursor: 0,
        length: words,
        good: true,
    };
    let e = cfg.at(offset(w, n));
    let s = scratch.at(offset(w, n + ns));
    if projected_path != 0 {
        // One site pool for both spin labels. A doublon uses the same site twice.
        let occupied = if projected_path == 6 { ne } else { n };
        for r in 0..ns {
            *s.at(r) = r;
        }
        for a in 0..occupied {
            let j = a + draws.bounded(ns - a);
            *e.at(a) = *s.at(j);
            *s.at(j) = *s.at(a);
        }
        if !draws.good {
            for a in 0..occupied {
                *e.at(a) = a;
            }
        }
        if projected_path == 6 {
            for a in 0..ne {
                *e.at(a + ne) = *e.at(a);
            }
        }
        if fsz != 0 {
            for a in nup..n {
                *e.at(a) += ns;
            }
        }
        *candidate.at(w) = i32::from(draws.good);
        return;
    }

    for a in 0..n {
        *e.at(a) = -1;
        *s.at(a) = a;
    }
    draws.shuffle(s, n);
    let pool = s.at(n);
    let mut local = 0;
    let mut nonlocal = 0;
    for r in 0..ns {
        if !loc.is_null() && *loc.at(r) == 1 {
            // The host checks local <= 2Ne. Keep every address valid regardless.
            if local < n {
                *e.at(*s.at(local)) = r;
            } else {
                draws.good = false;
            }
            local += 1;
        } else {
            *pool.at(nonlocal) = r;
            nonlocal += 1;
        }
    }
    for spin in 0..2 {
        let (lo, hi) = if spin == 0 { (0, nup) } else { (nup, n) };
        let mut unused = 0;
        for a in lo..hi {
            unused += i32::from(*e.at(a) == -1);
        }
        if unused > nonlocal {
            draws.good = false;
        }
        draws.shuffle(pool, nonlocal);
        let mut next = 0;
        for a in lo..hi {
            if *e.at(a) == -1 {
                if next < nonlocal {
                    *e.at(a) = *pool.at(next);
                }
                next += 1;
            }
        }
    }
    if !draws.good {
        for a in 0..n {
            *e.at(a) = if fsz != 0 || a < ne { a } else { a - ne };
        }
    } else if fsz != 0 {
        for a in nup..n {
            *e.at(a) += ns;
        }
    }
    *candidate.at(w) = i32::from(draws.good);
}

#[inline(always)]
unsafe fn publish_initial<T: Copy + core::ops::Neg<Output = T>>(
    out: *const T,
    newpf: *const T,
    inv: *mut T,
    pf: *mut T,
    n: i32,
    nq: i32,
) {
    let size = offset(nq, n) * n as usize;
    let base = bid() as usize * size;
    for k in block_elements(size) {
        *inv.at(base + k) = -*out.at(base + k);
    }
    let plane = offset(bid(), nq);
    for q in block_items(nq) {
        *pf.at(plane).at(q) = *newpf.at(plane).at(q);
    }
}

// Unsuccessful initialization marks the walker for retry.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_initial_commit(
    pending: *mut i32,
    candidate: *const i32,
    status: *const i32,
    out: *const f64,
    newpf: *const f64,
    weights: *const f64,
    logs: *const f64,
    inv: *mut f64,
    pf: *mut f64,
    logip: *mut f64,
    aw: *mut i32,
    remaining: *mut i32,
    n: i32,
    nq: i32,
    guide_scale: f64,
) {
    let w = bid();
    if *pending.at(w) == 0 {
        return;
    }
    let good = shared!(opt_initial_good, i32);
    let ip = shared!(opt_initial_ip, f64);
    if tid() == 0 {
        let plane = offset(w, nq);
        let mut valid = *candidate.at(w) != 0 && (*logs.at(w)).is_finite();
        for q in 0..nq {
            let p = *newpf.at(plane).at(q);
            valid &= *status.at(plane).at(q) == 0 && p.is_finite() && p != 0.0;
        }
        *ip = sampling_magnitude(newpf.at(plane), weights, nq, guide_scale);
        valid &= (*ip).is_finite() && *ip != 0.0;
        *good = i32::from(valid);
        if !valid {
            atomic_add(remaining, 1);
        }
    }
    sync();
    if *good == 0 {
        return;
    }
    publish_initial(out, newpf, inv, pf, n, nq);
    if tid() == 0 {
        *logip.at(w) = log(*ip + if guide_scale > 0.0 { 0.0 } else { 1e-100 });
        *aw.at(w) = 0;
        *pending.at(w) = 0;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_initial_commit_c(
    pending: *mut i32,
    candidate: *const i32,
    status: *const i32,
    out: *const Complex,
    newpf: *const Complex,
    weights: *const Complex,
    logs: *const f64,
    inv: *mut Complex,
    pf: *mut Complex,
    logip: *mut f64,
    aw: *mut i32,
    remaining: *mut i32,
    n: i32,
    nq: i32,
    _guide_scale: f64,
) {
    let w = bid();
    if *pending.at(w) == 0 {
        return;
    }
    let good = shared!(opt_initial_good_c, i32);
    let ip = shared!(opt_initial_ip_c, Complex);
    if tid() == 0 {
        let plane = offset(w, nq);
        let mut valid = *candidate.at(w) != 0 && (*logs.at(w)).is_finite();
        let mut sum = rc(0.0, 0.0);
        for q in 0..nq {
            let p = *newpf.at(plane).at(q);
            valid &= *status.at(plane).at(q) == 0 && rc_finite(p) && !rc_zero(p);
            sum = rc_add(sum, rc_mul(*weights.at(q), p));
        }
        valid &= rc_finite(sum) && !rc_zero(sum);
        *ip = sum;
        *good = i32::from(valid);
        if !valid {
            atomic_add(remaining, 1);
        }
    }
    sync();
    if *good == 0 {
        return;
    }
    publish_initial(out, newpf, inv, pf, n, nq);
    if tid() == 0 {
        *logip.at(w) = rc_log_ip(*ip);
        *aw.at(w) = 0;
        *pending.at(w) = 0;
    }
}

// C UpdateSlaterElm and UpdateSlaterElm_fcmp. The four spin blocks use
// separately rounded products and sums with the same translation tables.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn slater_plane<T: Field + core::ops::Neg<Output = T>>(
    slater: *mut T,
    params: *const T,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    cs: *const f64,
    cc: *const f64,
    ss: *const f64,
    ns: i32,
    nq: i32,
) {
    let k = thread_index();
    if ns <= 0 || k >= ns * ns * nq {
        return;
    }
    let q = (k / ns) / ns;
    let r = k % ns;
    let c = (k / ns) % ns;
    let n2 = 2 * ns;
    let a = (*params.at(*pa.at(k))).scaled(f64::from(*sa.at(k)));
    let b = (*params.at(*pb.at(k))).scaled(f64::from(*sb.at(k)));
    let d = a.minus(b);
    let s = slater.at(offset(q, n2) * n2 as usize);
    *s.at(r + c * n2) = -d.scaled(*cs.at(q));
    *s.at(r + (c + ns) * n2) = a.scaled(*cc.at(q)).plus(b.scaled(*ss.at(q)));
    *s.at(r + ns + c * n2) = (-a.scaled(*ss.at(q))).minus(b.scaled(*cc.at(q)));
    *s.at(r + ns + (c + ns) * n2) = d.scaled(*cs.at(q));
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_slater(
    slater: *mut f64,
    params: *const f64,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    cs: *const f64,
    cc: *const f64,
    ss: *const f64,
    ns: i32,
    nq: i32,
) {
    slater_plane(slater, params, pa, pb, sa, sb, cs, cc, ss, ns, nq);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_slater_c(
    slater: *mut Complex,
    params: *const Complex,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    cs: *const f64,
    cc: *const f64,
    ss: *const f64,
    ns: i32,
    nq: i32,
) {
    slater_plane(slater, params, pa, pb, sa, sb, cs, cc, ss, ns, nq);
}

// C UpdateSlaterElm_fsz (slater_fsz.c:31-106). Each 2ns × 2ns entry is
// F[a] s_a − F[b] s_b with translated orbital indices and signs.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn slater_fsz<T: Field>(
    slater: *mut T,
    params: *const T,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    ns: i32,
    nq: i32,
) {
    let k = thread_index();
    if k < 4 * ns * ns * nq {
        let a = (*params.at(*pa.at(k))).scaled(f64::from(*sa.at(k)));
        let b = (*params.at(*pb.at(k))).scaled(f64::from(*sb.at(k)));
        *slater.at(k) = a.minus(b);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_slater_f(
    slater: *mut f64,
    params: *const f64,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    ns: i32,
    nq: i32,
) {
    slater_fsz(slater, params, pa, pb, sa, sb, ns, nq);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_slater_f_c(
    slater: *mut Complex,
    params: *const Complex,
    pa: *const i32,
    pb: *const i32,
    sa: *const i32,
    sb: *const i32,
    ns: i32,
    nq: i32,
) {
    slater_fsz(slater, params, pa, pb, sa, sb, ns, nq);
}

// Rebuild integer counts and electron-label lookup on device. Split is
// the first slot with a down-spin offset (ne, or n for FSZ).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_counts(
    cfg: *const i32,
    occ: *mut i32,
    lookup: *mut i32,
    counts: *mut i32,
    gutz: *const i32,
    jast: *const i32,
    params: *const f64,
    pf: *const f64,
    weights: *const f64,
    overlaps: *mut f64,
    logs: *mut f64,
    ns: i32,
    ne: i32,
    nq: i32,
    ng: i32,
    nj: i32,
    dh: *const i32,
    n2: i32,
    n4: i32,
    split: i32,
) {
    let w = bid();
    let n = 2 * ne;
    let nproj = ng + nj + 6 * n2 + 10 * n4;
    let o = occ.at(offset(w, 2 * ns));
    let map = lookup.at(offset(w, 2 * ns));
    let cnt = counts.at(offset(w, nproj));
    for r in block_items(2 * ns) {
        *o.at(r) = 0;
        *map.at(r) = -1;
    }
    for p in block_items(nproj) {
        *cnt.at(p) = 0;
    }
    sync();
    let e = cfg.at(offset(w, n));
    for a in block_items(n) {
        let r = *e.at(a) + if a >= split { ns } else { 0 };
        *o.at(r) = 1;
        *map.at(r) = a;
    }
    sync();
    for r in block_items(ns) {
        let up = *o.at(r);
        let down = *o.at(r + ns);
        let index = *gutz.at(r);
        if index >= 0 {
            atomic_add(cnt.at(index), up * down);
        }
        if nj != 0 {
            for s in r + 1..ns {
                let p = *jast.at(r + ns * s);
                if p >= 0 {
                    let charge = (up + down - 1) * (*o.at(s) + *o.at(s + ns) - 1);
                    atomic_add(cnt.at(ng + p), charge);
                }
                if *jast == -2 {
                    let spin = *jast.at(s + ns * r);
                    if spin >= 0 {
                        atomic_add(cnt.at(ng + spin), (up - down) * (*o.at(s) - *o.at(s + ns)));
                    }
                }
            }
        }
    }
    // C MakeProjCnt DH2/DH4 counters. Integer sums are order-independent.
    let occupation = ResidentOcc { o, nsite: ns };
    if ns > 0 {
        for k in block_items((n2 + n4) * ns) {
            let p = resident_dh_index(occupation, dh, n2, n4, ns, ng + nj, k);
            if p >= 0 {
                atomic_add(cnt.at(p), 1);
            }
        }
    }
    sync();
    if tid() == 0 {
        let mut logc = 0.0;
        for p in 0..nproj {
            logc += *params.at(p) * f64::from(*cnt.at(p));
        }
        let mut ip = 0.0;
        for q in 0..nq {
            ip += *weights.at(q) * *pf.at(offset(w, nq)).at(q);
        }
        *logs.at(w) = logc;
        *overlaps.at(w) = ip;
    }
}

// C CalculateIP_fcmp, replacing the scalar overlap after opt_counts.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_overlaps_c(
    overlaps: *mut Complex,
    pf: *const Complex,
    weights: *const Complex,
    nq: i32,
    batch: i32,
) {
    let w = thread_index();
    if w < batch {
        let mut ip = rc(0.0, 0.0);
        for q in 0..nq {
            ip = rc_add(ip, rc_mul(*weights.at(q), *pf.at(offset(w, nq)).at(q)));
        }
        *overlaps.at(w) = ip;
    }
}
