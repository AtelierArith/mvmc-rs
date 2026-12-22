//! Complex normal, FSZ and BackFlow sampling. The proposal tape is shared
//! with the real path. C vmcmake.c and pfupdate.c define the complex
//! projection order and immediate rank-two updates.

use super::*;

/// Each updating warp or the entire block owns one plane at a time.
/// The third temporary holds the Slater row, then the shared reciprocal.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn update<const WARP: bool>(
    inv: *mut Complex,
    pf: *mut Complex,
    table: *const Complex,
    q: i32,
    rs: *const i32,
    n: i32,
    n2: i32,
    slot: i32,
    v1: *mut Complex,
) {
    let (first, stride) = if WARP {
        (tid() % 32, 32)
    } else {
        (tid(), block_dim())
    };
    let items = || strided(first, n, stride);
    let barrier = || if WARP { warp_sync() } else { sync() };
    let v2 = v1.at(n);
    let v3 = v2.at(n);
    let a = *rs.at(slot);
    for j in items() {
        *v3.at(j) = slater(table, q, a, *rs.at(j), n2);
    }
    barrier();
    for i in items() {
        let mut acc = rc(0.0, 0.0);
        for j in 0..n {
            acc = rc_sub(acc, rc_mul(*inv.at(j * n + i), *v3.at(j)));
        }
        *v1.at(i) = acc;
    }
    barrier();
    let reciprocal = if WARP {
        if first == 0 {
            *v3 = rc_div(rc(-1.0, 0.0), *v1.at(slot));
        }
        warp_sync();
        *v3
    } else {
        rc_div(rc(-1.0, 0.0), *v1.at(slot))
    };
    for i in items() {
        *v2.at(i) = rc_mul(*inv.at(slot * n + i), reciprocal);
    }
    if first == 0 {
        *pf = rc_mul(*pf, rc_neg(*v1.at(slot)));
    }
    barrier();
    for i in strided(first / 32, n, stride / 32) {
        let (p, r) = (*v1.at(i), *v2.at(i));
        for j in (first % 32..n).step_by(32) {
            let dst = inv.at(i * n + j);
            let s = *v2.at(j);
            let mut x = rc_add(*dst, rc_sub(rc_mul(p, s), rc_mul(*v1.at(j), r)));
            if j == slot {
                x = rc_sub(x, r);
            }
            if i == slot {
                x = rc_add(x, s);
            }
            *dst = x;
        }
    }
    barrier();
}

#[inline(always)]
pub(super) unsafe fn overlap(weights: *const Complex, pf: *const Complex, nqp: i32) -> Complex {
    let mut ip = rc(0.0, 0.0);
    for q in 0..nqp {
        ip = rc_add(ip, rc_mul(*weights.at(q), *pf.at(q)));
    }
    ip
}

#[inline(always)]
fn usable(value: Complex) -> bool {
    rc_finite(value) && !rc_zero(value)
}

/// The leader publishes its decision after all lanes have read the
/// proposal. The shared region following the vectors is eight words.
#[derive(Clone, Copy)]
struct Decision {
    accept: bool,
    refactor: bool,
    log_new: f64,
}

const _: () = {
    assert!(core::mem::size_of::<Decision>() <= 8 * 4);
    assert!(core::mem::align_of::<Decision>() <= core::mem::align_of::<Complex>());
};
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn sample<const WARP: bool, const SPLIT: bool>(
    ele: *mut i32,
    occ: *mut i32,
    inv: *mut Complex,
    pf: *mut Complex,
    aw: *mut i32,
    logip: *mut f64,
    table: *const Complex,
    weights: *const Complex,
    gutz: *const i32,
    jast: *const i32,
    params: *const f64,
    tape: *const u32,
    total_hops: i32,
    hop_off: *mut i32,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
    ngutz: i32,
    nproj: i32,
    hops_done: *mut i32,
    rebuild: *mut i32,
    accepts: *mut i32,
    total_accepts: *mut i32,
    error: *mut i32,
    valid: *mut i32,
    fac: *mut Complex,
    work: *mut Complex,
    loc: *const i32,
    weighted_moves: i32,
    exchange_fraction: f64,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    fsz: i32,
    spin_free: i32,
    flip_fraction: f64,
    bf_data: *const i32,
    bf_params: *const Complex,
    tape_width: i32,
    projected_path: i32,
    rbm: *const i32,
    rbmw: *const Complex,
    theta: *mut Complex,
    nneuron: i32,
    part: Partition<Complex>,
) {
    let (begin, end) = (part.begin, part.end);
    if !sampling_shape(n, ne, nsite) || block_dim() < 32 {
        return;
    }
    if block_failed(error) {
        if SPLIT && !part.consume {
            part.send(|_| rc(0.0, 0.0));
        }
        return;
    }
    let (first, nt, w) = (tid(), block_dim(), bid());
    let (warp, lane, warps) = (first / 32, first % 32, nt / 32);
    let groups = if WARP { warps } else { 1 };
    let n2 = 2 * nsite;
    let nn = n as usize * n as usize;
    let base = w as usize * nqp as usize;
    let ele = ele.at(w as usize * n as usize);
    let occ = occ.at(w as usize * n2 as usize);
    let inv = inv.at(base * nn);
    let pf = pf.at(base);
    let valid = valid.at(base);
    let fac = fac.at(base * nn);
    let work = work.at(base * nn);
    let fsz = fsz != 0;
    let split = if fsz { n } else { ne };
    let backflow = !bf_data.is_null();
    let bf = ResidentBackflow {
        data: bf_data,
        params: bf_params,
        ns: nsite,
        fsz,
    };
    let paired = projected_path == 6;
    let proposer = Proposer {
        ele,
        occ,
        loc,
        n,
        ne,
        ns: nsite,
        exchange_p: exchange_fraction,
        flip_fraction,
        fsz,
        spin_free: spin_free != 0,
        weighted_moves,
    };
    let projection = Projection {
        occ,
        ns: nsite,
        ng: ngutz,
        nproj,
        gutz,
        jast,
        params,
    };

    let rs = dynamic_shared::<i32>();
    let pfnew = rs.at((n + 1) & !1).cast::<Complex>();
    let scratch = pfnew.at(nqp);
    let movement = scratch.at(3 * n * groups).cast::<Proposal>();
    let decision = movement.cast::<Decision>();
    let mut log_old = *logip.at(w);
    let mut window = *aw.at(w);
    let mut accepted = 0;
    let mut advanced = 0;
    let mut need_rebuild = false;
    let start = if SPLIT { 0 } else { *hop_off.at(w) };
    // Complete the reads above before lane zero writes back. A walker
    // that finished in an earlier round skips every barrier in the loop.
    let mut rank = !sync_or(first == 0 && (0..nqp).any(|q| *valid.at(q) == 0));
    for hop in start..total_hops {
        let tape_slot = w as usize + grid_dim() as usize * hop as usize;
        let t = Tape(tape.at(tape_width as usize * tape_slot));
        if first == 0 {
            *movement = if projected_path != 0 {
                proposer.projected(t, tape_width, projected_path)
            } else {
                proposer.ordinary(t)
            };
        }
        sync();
        let m = *movement;
        if !m.valid {
            if SPLIT && !part.consume {
                part.send(|_| rc(0.0, 0.0));
                return;
            }
            sync();
            advanced += 1;
            continue;
        }
        let (ri, rj) = (orbital_site(m.from, nsite), orbital_site(m.to, nsite));
        if first == 0 {
            m.apply(ele, occ, nsite, fsz, true);
        }
        sync();
        for j in block_items(n) {
            *rs.at(j) = spin_site(ele, j, split, nsite);
        }
        sync();
        if SPLIT && part.consume {
            part.receive(pfnew, nqp);
        } else if backflow || !rank || m.exchange {
            for q in begin..end {
                if backflow {
                    bf.gather(fac, occ, rs, n, -1, -1, q);
                } else {
                    resident_gather(fac, rs, n, -1, -1, table, q, n2);
                }
                let p = resident_block_pfaffian(fac, n, scratch, scratch.at(n));
                if first == 0 {
                    *pfnew.at(q) = p;
                }
            }
            sync();
        } else {
            // C CalculateNewPfM2, one warp per owned plane.
            for q in strided(begin + warp, end, warps) {
                let col = inv.at(q as usize * nn).at(m.slot * n);
                let a = *rs.at(m.slot);
                let mut dot = rc(0.0, 0.0);
                for j in (lane..n).step_by(32) {
                    dot = rc_add(dot, rc_mul(*col.at(j), slater(table, q, a, *rs.at(j), n2)));
                }
                let ratio = rc_warp_sum(dot);
                if lane == 0 {
                    *pfnew.at(q) = rc_neg(rc_mul(ratio, *pf.at(q)));
                }
            }
            sync();
        }
        if SPLIT && !part.consume {
            part.send(|q| *pfnew.at(q));
            if first == 0 {
                m.apply(ele, occ, nsite, fsz, false);
            }
            return;
        }
        let dh_delta = if !dh.is_null() && (paired || (!m.exchange && ri != rj)) {
            projection.dh_change(dh, n2dh, n4dh, m.from, m.to, paired, scratch.cast())
        } else {
            0.0
        };
        let fields = RbmMove {
            rbm,
            weights: rbmw,
            theta: theta.at(w as usize * nneuron as usize),
            ns: nsite,
            nh: nneuron,
            from: [ri, orbital_site(m.pfrom, nsite)],
            to: [rj, orbital_site(m.pto, nsite)],
            spin: [orbital_spin(m.from, nsite), orbital_spin(m.pfrom, nsite)],
            hops: if m.exchange { 2 } else { 1 },
        };
        let rbm_delta = fields.delta(scratch.cast());
        if first == 0 {
            let ip = overlap(weights, pfnew, nqp);
            let log_new = rc_log_ip(ip);
            // A doublon transports two charges. An exchange or a spin
            // flip can change magnetization without changing the charge.
            let proj = if paired {
                projection.pair(ri, rj) + dh_delta
            } else {
                projection.spin(
                    m.from,
                    m.to,
                    m.exchange,
                    m.pair_site(nsite, fsz, weighted_moves),
                ) + if m.exchange || ri == rj {
                    0.0
                } else {
                    projection.hop(ri, rj) + dh_delta
                }
            };
            let logratio = 2.0 * (proj + rbm_delta + log_new - log_old);
            let accepted = usable(ip) && log(t.uniform(m.acceptance_word)) < logratio;
            let singular = accepted
                && (backflow || (rank && !m.exchange))
                && (0..nqp).any(|q| !usable(*pfnew.at(q)));
            let accept = accepted && !(backflow && singular);
            let refactor = accept && (backflow || singular || !rank || m.exchange);
            *decision = Decision {
                accept,
                refactor,
                log_new,
            };
            if !accept {
                m.apply(ele, occ, nsite, fsz, false);
            }
        }
        sync();
        let Decision {
            accept,
            refactor,
            log_new,
        } = *decision;
        let mut stop = false;
        if accept {
            fields.accept();
        }
        if refactor {
            rank = if backflow {
                bf.refactor(inv, pf, pfnew, valid, occ, rs, n, nqp, fac, work, scratch) != 0
            } else {
                rc_refactor_walker(inv, pf, valid, rs, table, n, nqp, n2, fac, work, scratch) != 0
            };
            if first == 0 {
                if backflow && !rank {
                    m.apply(ele, occ, nsite, fsz, false);
                    stop = true;
                } else {
                    let ip = overlap(weights, pf, nqp);
                    accepted += 1;
                    if usable(ip) {
                        log_old = rc_log_ip(ip);
                        window = 0;
                    } else {
                        stop = true;
                    }
                }
                if stop {
                    atomic_cas(error, 0, RESIDENT_REBUILD);
                }
            }
        } else if accept {
            let group = if WARP { warp } else { 0 };
            let vectors = scratch.at(group * 3 * n);
            for q in strided(begin + group, end, groups) {
                update::<WARP>(
                    inv.at(q as usize * nn),
                    pf.at(q),
                    table,
                    q,
                    rs,
                    n,
                    n2,
                    m.slot,
                    vectors,
                );
            }
            if first == 0 {
                log_old = log_new;
                accepted += 1;
                window += 1;
                need_rebuild = window > nsite;
                stop = need_rebuild;
            }
        }
        advanced += 1;
        // The control buffer cannot be reused until all lanes have
        // consumed the decision and finished any per-warp updates.
        if sync_or(stop) {
            break;
        }
    }
    if first == 0 {
        *hop_off.at(w) = start + advanced;
        *hops_done.at(w) = advanced;
        *rebuild.at(w) = i32::from(need_rebuild);
        *accepts.at(w) = accepted;
        *total_accepts.at(w) += accepted;
        *aw.at(w) = window;
        *logip.at(w) = log_old;
    }
}

// Keep the four launch signatures in lockstep. A split launch adds
// only its peer range and phase, after the shared walker arguments.
macro_rules! entry {
    ($name:ident, $warp:literal, $split:literal, |$planes:ident| $part:expr $(, $extra:ident : $ty:ty)*) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            ele: *mut i32,
            occ: *mut i32,
            inv: *mut Complex,
            pf: *mut Complex,
            aw: *mut i32,
            logip: *mut f64,
            slater: *const Complex,
            weights: *const Complex,
            gutz: *const i32,
            jast: *const i32,
            params: *const f64,
            tape: *const u32,
            total_hops: i32,
            hop_off: *mut i32,
            n: i32,
            ne: i32,
            nsite: i32,
            nqp: i32,
            ngutz: i32,
            nproj: i32,
            hops_done: *mut i32,
            rebuild: *mut i32,
            accepts: *mut i32,
            total_accepts: *mut i32,
            error: *mut i32,
            valid: *mut i32,
            fac: *mut Complex,
            work: *mut Complex,
            loc: *const i32,
            weighted_moves: i32,
            exchange_fraction: f64,
            dh: *const i32,
            n2dh: i32,
            n4dh: i32,
            fsz: i32,
            spin_free: i32,
            flip_fraction: f64,
            bf_data: *const i32,
            bf_params: *const Complex,
            tape_width: i32,
            projected_path: i32,
            rbm: *const i32,
            rbmw: *const Complex,
            theta: *mut Complex,
            nneuron: i32,
            $($extra: $ty,)*
        ) {
            let $planes = nqp;
            sample::<$warp, $split>(
                ele,
                occ,
                inv,
                pf,
                aw,
                logip,
                slater,
                weights,
                gutz,
                jast,
                params,
                tape,
                total_hops,
                hop_off,
                n,
                ne,
                nsite,
                nqp,
                ngutz,
                nproj,
                hops_done,
                rebuild,
                accepts,
                total_accepts,
                error,
                valid,
                fac,
                work,
                loc,
                weighted_moves,
                exchange_fraction,
                dh,
                n2dh,
                n4dh,
                fsz,
                spin_free,
                flip_fraction,
                bf_data,
                bf_params,
                tape_width,
                projected_path,
                rbm,
                rbmw,
                theta,
                nneuron,
                $part,
            );
        }
    };
}

entry!(interval_complex_hop, false, false, |nqp| Partition::full(
    nqp
));
entry!(interval_complex_hop_warp, true, false, |nqp| {
    Partition::full(nqp)
});
entry!(
    interval_complex_split_hop,
    false,
    true,
    |_nqp| Partition { candidates, begin: first, end: last, consume: consume!=0 },
    candidates: *mut Complex,
    first: i32,
    last: i32,
    consume: i32
);
entry!(
    interval_complex_split_hop_warp,
    true,
    true,
    |_nqp| Partition { candidates, begin: first, end: last, consume: consume!=0 },
    candidates: *mut Complex,
    first: i32,
    last: i32,
    consume: i32
);
