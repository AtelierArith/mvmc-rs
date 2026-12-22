//! Real interval sampling on a supplied Julia-compatible tape. The caller
//! can request host-scheduled rebuilds or retain all sampler state on device.
//! Each walker owns its own block. The leader proposes and decides, while
//! all threads contribute to updates and factorizations.

use super::*;
use update::Group;

#[derive(Clone, Copy)]
struct Decision {
    accept: bool,
    refactor: bool,
}

// Proposal and decision have disjoint lifetimes in the host's eight-word
// control buffer. The four delayed sites immediately follow those words.
const _: () = {
    assert!(core::mem::size_of::<Proposal>() <= 8 * 4);
    assert!(core::mem::align_of::<Proposal>() <= 4);
    assert!(core::mem::size_of::<Decision>() <= 8 * 4);
    assert!(core::mem::align_of::<Decision>() <= 4);
};

#[inline(always)]
fn accept_move(
    ip: f64,
    log_new: f64,
    log_old: f64,
    proj: f64,
    u: f64,
    repair: bool,
    guided: bool,
) -> bool {
    let h = proj + (log_new - log_old);
    if repair {
        log_old.is_finite()
            && log_new.is_finite()
            && proj.is_finite()
            && !h.is_nan()
            && (h >= 0.0 || u == 0.0 || 0.5 * log(u) < h)
    } else if guided {
        // vmcmake_real.c requires a finite exponential even at u = 0.
        let guided_ratio = exp(2.0 * h);
        guided_ratio.is_finite() && guided_ratio > u
    } else {
        ip.is_finite() && ip != 0.0 && log(u) < 2.0 * (proj + log_new - log_old)
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn sample<const RESIDENT: bool, const SPLIT: bool>(
    ele: *mut i32,
    occ: *mut i32,
    inv: *mut f64,
    pf: *mut f64,
    aw: *mut i32,
    logip: *mut f64,
    table: *const f64,
    weights: *const f64,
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
    qp_groups: i32,
    ngutz: i32,
    nproj: i32,
    hops_done: *mut i32,
    rebuild: *mut i32,
    accepts: *mut i32,
    total_accepts: *mut i32,
    error: *mut i32,
    delayed: *mut f64,
    flush: *mut f64,
    delayed_updates: i32,
    valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    loc: *const i32,
    exchange_fraction: f64,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const f64,
    theta: *mut f64,
    nneuron: i32,
    fsz: i32,
    spin_free: i32,
    flip_fraction: f64,
    projected_words: i32,
    projected_path: i32,
    weighted_moves: i32,
    history: *mut f64,
    repair: i32,
    logging: i32,
    guide_scale: f64,
    part: Partition<f64>,
) {
    if !sampling_shape(n, ne, nsite) || qp_groups <= 0 || qp_groups > block_dim() / 32 {
        return;
    }
    if RESIDENT && block_failed(error) {
        if SPLIT && !part.consume {
            part.send(|_| 0.0);
        }
        return;
    }
    let w = bid();
    let (first, nt) = (tid(), block_dim());
    let warps = nt / 32;
    let n2 = 2 * nsite;
    let nn = n as usize * n as usize;
    let base = w as usize * nqp as usize;
    let ele = ele.at(w as usize * n as usize);
    let occ = occ.at(w as usize * n2 as usize);
    let mut inv = inv.at(base * nn);
    let pf = pf.at(base);
    let valid = if valid.is_null() {
        valid
    } else {
        valid.at(base)
    };
    let fac = fac.at(base * nn);
    let work = work.at(base * nn);
    let recover = RESIDENT && !valid.is_null();
    let loc = if recover { loc } else { core::ptr::null() };
    let projected = projected_words != 0;
    let paired = projected && projected_path == 6;
    let tape_width = if projected { projected_words } else { 5 };
    let fsz = fsz != 0;
    let logging = logging != 0;
    let repair = repair != 0;
    let split = if fsz { n } else { ne };
    let proposer = Proposer {
        ele,
        occ,
        loc,
        n,
        ne,
        ns: nsite,
        exchange_p: if recover { exchange_fraction } else { 0.0 },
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

    // Shared layout matches IntervalGeometry. The candidate Pfaffians
    // and one log are followed by reusable scratch for ratios and updates.
    let rs = dynamic_shared::<i32>();
    let pfnew = rs.at((n + 1) & !1).cast::<f64>();
    let out = pfnew.at(nqp);
    let scratch = out.at(1);
    let vectors = max(min(warps, nqp), 4 * qp_groups);
    let shv = scratch.at(vectors * n);
    let control = shv.at(qp_groups).cast::<i32>();
    let movement = control.cast::<Proposal>();
    let decision = control.cast::<Decision>();
    let sites = control.at(8);
    let stride = nt / qp_groups;
    if stride < 32 {
        return;
    }
    let group = first / stride;
    let v1 = scratch.at(group * 4 * n);
    let g = Group {
        first: first % stride,
        stride,
        v1,
        v2: v1.at(n),
        v3: v1.at(2 * n),
        v4: v1.at(3 * n),
        scalar: shv.at(group),
        table,
        rs,
        n,
        n2,
    };

    let queue = RESIDENT && n >= 128 && delayed_updates != 0 && !delayed.is_null();
    let packet = delayed::packet_size(n) as usize;
    let delay = delayed.at(base * packet);
    let original = inv;
    let mut alternate = flush.at(base * nn);
    let mut pending = 0;
    let hist = RepairHistory::new(history, w, nqp, logging);

    let mut log_old = *logip.at(w);
    let mut window = *aw.at(w);
    let mut accepted = 0;
    let mut advanced = 0;
    let mut need_rebuild = false;
    let (begin, end) = (part.begin, part.end);
    let start = if SPLIT { 0 } else { *hop_off.at(w) };
    // Complete the reads above before lane zero writes back. A walker
    // that finished in an earlier round skips every barrier in the loop.
    let mut rank = !sync_or(first == 0 && recover && (0..nqp).any(|q| *valid.at(q) == 0));
    for hop in start..total_hops {
        let tape_slot = w as usize + grid_dim() as usize * hop as usize;
        let t = Tape(tape.at(tape_width as usize * tape_slot));
        if first == 0 {
            *movement = if projected {
                proposer.projected(t, projected_words, projected_path)
            } else {
                proposer.ordinary(t)
            };
        }
        sync();
        let m = *movement;
        if !m.valid {
            if SPLIT && !part.consume {
                part.send(|_| 0.0);
                return;
            }
            // All readers must finish before the next proposal is written.
            sync();
            advanced += 1;
            continue;
        }

        // Drift repair requires the incremental exchange even for local
        // spins. Ordinary local-spin exchanges use full Pfaffians.
        let fast_exchange = m.exchange && (loc.is_null() || repair);
        let (ri, rj, spin) = (
            orbital_site(m.from, nsite),
            orbital_site(m.to, nsite),
            orbital_spin(m.from, nsite),
        );
        if first == 0 {
            m.apply(ele, occ, nsite, fsz, true);
        }
        sync();
        for j in block_items(n) {
            *rs.at(j) = spin_site(ele, j, split, nsite);
        }
        sync();
        if queue && fast_exchange && pending != 0 {
            delayed::flush(&mut inv, &mut alternate, delay, sites, pending, n, nqp);
            pending = 0;
        }

        if SPLIT && part.consume {
            part.receive(pfnew, nqp);
        } else if RESIDENT && (!rank || (m.exchange && !fast_exchange)) {
            for q in begin..end {
                resident_gather(fac, rs, n, -1, -1, table, q, n2);
                let value = resident_block_pfaffian(fac, n, scratch, scratch.at(n));
                if first == 0 {
                    *pfnew.at(q) = value;
                }
            }
            sync();
        } else if RESIDENT && fast_exchange {
            for q in strided(begin, end, qp_groups).map(|base| base + group) {
                g.exchange_ratio(inv.at(q as usize * nn), q, m, q < end, pf, pfnew);
            }
            sync();
        } else {
            let (lane, warp) = (first % 32, first / 32);
            for q in strided(begin + warp, end, warps) {
                let invq = inv.at(q as usize * nn);
                let row =
                    table.at(q as usize * n2 as usize * n2 as usize + *rs.at(m.slot) as usize);
                if queue {
                    delayed::ratio(
                        invq,
                        delay.at(q as usize * packet),
                        sites,
                        pending,
                        row,
                        rs,
                        n,
                        n2,
                        m.slot,
                        lane,
                        *pf.at(q),
                        pfnew.at(q),
                    );
                } else {
                    // Parallel products, serial increasing-j accumulation.
                    let sc = scratch.at(warp * n);
                    let col = invq.at(m.slot * n);
                    for j in (lane..n).step_by(32) {
                        *sc.at(j) = *col.at(j) * *row.at(*rs.at(j) as usize * n2 as usize);
                    }
                    warp_sync();
                    if lane == 0 {
                        let mut ratio = 0.0;
                        for j in 0..n {
                            ratio += *sc.at(j);
                        }
                        *pfnew.at(q) = -ratio * *pf.at(q);
                    }
                }
                warp_sync();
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

        let dh_delta = if RESIDENT && !dh.is_null() && (!m.exchange || paired) {
            projection.dh_change(dh, n2dh, n4dh, m.from, m.to, paired, scratch)
        } else {
            0.0
        };
        let fields = RbmMove {
            rbm,
            weights: rbmw,
            theta: theta.at(w as usize * nneuron as usize),
            ns: nsite,
            nh: nneuron,
            from: [ri, if paired { ri } else { rj }],
            to: [rj, if paired { rj } else { ri }],
            spin: [spin, 1 - spin],
            hops: if m.exchange { 2 } else { 1 },
        };
        let rbm_delta = fields.delta(scratch);
        if first == 0 {
            let ip = sampling_magnitude(pfnew, weights, nqp, guide_scale);
            let log_new = log(ip
                + if repair || guide_scale > 0.0 {
                    0.0
                } else {
                    1e-100
                });
            let charge = if paired {
                projection.pair(ri, rj) + dh_delta
            } else if m.exchange || ri == rj {
                0.0
            } else {
                projection.hop(ri, rj) + dh_delta
            };
            let magnetization = if RESIDENT && !paired {
                projection.spin(
                    m.from,
                    m.to,
                    m.exchange,
                    m.pair_site(nsite, fsz, weighted_moves),
                )
            } else {
                0.0
            };
            let proj = charge + rbm_delta + magnetization;
            let u = t.uniform(m.acceptance_word);
            let accept = accept_move(ip, log_new, log_old, proj, u, repair, guide_scale > 0.0);
            if logging && (!ip.is_finite() || ip == 0.0) {
                hist.count(5);
            }
            if repair && accept {
                for q in 0..nqp {
                    *hist.old.at(q) = *pf.at(q);
                }
            }
            // A finite nonzero total may still contain a singular sector.
            let singular = accept
                && rank
                && (0..nqp).any(|q| {
                    let p = *pfnew.at(q);
                    !p.is_finite() || p == 0.0
                });
            let refactor = accept && (singular || !rank || (m.exchange && !fast_exchange));
            *decision = Decision { accept, refactor };
            if accept {
                *out = log_new;
            } else {
                m.apply(ele, occ, nsite, fsz, false);
            }
        }
        sync();
        let Decision { accept, refactor } = *decision;
        let mut stop = 0;
        if accept {
            fields.accept();
        }
        if refactor {
            if repair {
                if first == 0 {
                    atomic_cas(error, 0, RESIDENT_REBUILD);
                    stop = 2;
                }
            } else if recover {
                // Queued updates belong to the inverse that is being replaced.
                pending = 0;
                rank = resident_refactor_walker(
                    inv,
                    pf,
                    valid,
                    rs,
                    table,
                    n,
                    nqp,
                    n2,
                    fac,
                    work,
                    scratch,
                    core::ptr::null(),
                ) != 0;
                if first == 0 {
                    let ip = sampling_magnitude(pf, weights, nqp, guide_scale);
                    accepted += 1;
                    if !ip.is_finite() || ip == 0.0 {
                        atomic_cas(error, 0, RESIDENT_REBUILD);
                        stop = 2;
                    } else {
                        log_old = log(ip + if guide_scale > 0.0 { 0.0 } else { 1e-100 });
                        window = 0;
                    }
                }
            } else if first == 0 {
                // The host-scheduled path will refactor this configuration.
                log_old = *out;
                accepted += 1;
                window += 1;
                stop = 1;
            }
        } else if accept {
            for base in strided(begin, end, qp_groups) {
                let q = base + group;
                let active = q < end;
                let invq = inv.at(q as usize * nn);
                if fast_exchange {
                    g.exchange(invq, q, m, active);
                } else if queue {
                    delayed::update(
                        invq,
                        delay.at(q as usize * packet),
                        sites,
                        pending,
                        table,
                        q,
                        rs,
                        n,
                        n2,
                        m.slot,
                        g.v1,
                        g.v2,
                        g.v3,
                        g.first,
                        g.stride,
                        active,
                    );
                } else {
                    g.hop(invq, q, m.slot, active);
                }
                if active && g.first == 0 {
                    // Publish the pivot actually used for the inverse. The
                    // immediate hop contracts a column, the delayed update
                    // uses the proposal ratio. Mixing them breaks near nodes.
                    *pf.at(q) = if fast_exchange || queue {
                        *pfnew.at(q)
                    } else {
                        *pf.at(q) * -*g.v1.at(m.slot)
                    };
                }
            }
            sync();
            if queue && !fast_exchange {
                if first == 0 {
                    *sites.at(pending) = m.slot;
                }
                sync();
                pending += 1;
                if pending == delayed::DELAY {
                    delayed::flush(&mut inv, &mut alternate, delay, sites, pending, n, nqp);
                    pending = 0;
                }
            }

            let mut rebuilt_current = false;
            let mut rollback = false;
            if repair {
                let refresh = sync_or(first == 0 && hist.select(pf, pfnew));
                if refresh {
                    let ok = resident_refactor_walker(
                        inv, pf, valid, rs, table, n, nqp, n2, fac, work, scratch, hist.mask,
                    );
                    if first == 0 {
                        if ok == 0 {
                            stop = 2;
                        }
                        *out = repair::log_ip(pf, weights, nqp);
                    }
                }
                if first == 0 {
                    hist.finish(pf);
                }
                // Only an exact zero after successful direct factorization
                // can trigger a rollback. Re-evaluate before undoing a move.
                if sync_or(first == 0 && stop == 0 && !(*out).is_finite()) {
                    for attempt in 0..2 {
                        if attempt == 1 {
                            if first == 0 {
                                m.apply(ele, occ, nsite, false, false);
                                *rs.at(m.slot) = m.from;
                                if m.exchange {
                                    *rs.at(m.partner) = m.pfrom;
                                }
                            }
                            sync();
                        }
                        let ok = resident_refactor_walker(
                            inv,
                            pf,
                            valid,
                            rs,
                            table,
                            n,
                            nqp,
                            n2,
                            fac,
                            work,
                            scratch,
                            core::ptr::null(),
                        );
                        let mut retry = false;
                        if first == 0 {
                            let direct = repair::log_ip(pf, weights, nqp);
                            retry = ok != 0 && attempt == 0 && direct == f64::NEG_INFINITY;
                            if ok != 0 && direct.is_finite() {
                                hist.reset(pf);
                                window = 0;
                                rebuilt_current = true;
                                hist.count(6 + attempt);
                                *out = direct;
                                if attempt == 1 {
                                    rollback = true;
                                    log_old = direct;
                                }
                            } else if !retry {
                                stop = 2;
                            }
                        }
                        if !sync_or(retry) {
                            break;
                        }
                    }
                }
            }
            if first == 0 {
                if stop == 2 {
                    atomic_cas(error, 0, RESIDENT_REBUILD);
                } else if !rollback {
                    log_old = *out;
                    accepted += 1;
                    if !rebuilt_current {
                        window += 1;
                        if window > nsite {
                            stop = 1;
                        }
                    }
                }
            }
        }
        advanced += 1;
        // Also retires the last reads of the previous control packet.
        if sync_or(stop != 0) {
            need_rebuild = stop == 1;
            break;
        }
    }
    if queue {
        delayed::flush(&mut inv, &mut alternate, delay, sites, pending, n, nqp);
        if inv != original {
            for i in block_elements(nqp as usize * nn) {
                *original.at(i) = *inv.at(i);
            }
            sync();
        }
    }
    if first == 0 {
        *hop_off.at(w) = start + advanced;
        *hops_done.at(w) = advanced;
        *rebuild.at(w) = i32::from(need_rebuild);
        *accepts.at(w) = accepted;
        if RESIDENT {
            *total_accepts.at(w) += accepted;
        }
        *aw.at(w) = window;
        *logip.at(w) = log_old;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn k_interval_hop(
    ele: *mut i32,
    occ: *mut i32,
    inv: *mut f64,
    pf: *mut f64,
    aw: *mut i32,
    logip: *mut f64,
    slater: *const f64,
    weights: *const f64,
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
    qp_groups: i32,
    ngutz: i32,
    nproj: i32,
    exchange_fraction: f64,
    hops_done: *mut i32,
    rebuild: *mut i32,
    accepts: *mut i32,
) {
    if n == 128 {
        sample::<false, false>(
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
            128,
            ne,
            nsite,
            nqp,
            qp_groups,
            ngutz,
            nproj,
            hops_done,
            rebuild,
            accepts,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null(),
            exchange_fraction,
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            0,
            0,
            0.0,
            0,
            0,
            0,
            core::ptr::null_mut(),
            0,
            0,
            0.0,
            Partition::full(nqp),
        );
    } else {
        sample::<false, false>(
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
            qp_groups,
            ngutz,
            nproj,
            hops_done,
            rebuild,
            accepts,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null(),
            exchange_fraction,
            core::ptr::null(),
            0,
            0,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            0,
            0,
            0.0,
            0,
            0,
            0,
            core::ptr::null_mut(),
            0,
            0,
            0.0,
            Partition::full(nqp),
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_resident_hop(
    ele: *mut i32,
    occ: *mut i32,
    inv: *mut f64,
    pf: *mut f64,
    aw: *mut i32,
    logip: *mut f64,
    slater: *const f64,
    weights: *const f64,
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
    qp_groups: i32,
    ngutz: i32,
    nproj: i32,
    hops_done: *mut i32,
    rebuild: *mut i32,
    accepts: *mut i32,
    total_accepts: *mut i32,
    error: *mut i32,
    delayed: *mut f64,
    flush: *mut f64,
    delayed_updates: i32,
    valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    loc: *const i32,
    exchange_fraction: f64,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const f64,
    theta: *mut f64,
    nneuron: i32,
    fsz: i32,
    spin_free: i32,
    flip_fraction: f64,
    projected_words: i32,
    projected_path: i32,
    weighted_moves: i32,
    history: *mut f64,
    repair: i32,
    logging: i32,
    guide_scale: f64,
) {
    if n == 128 && projected_words == 0 {
        sample::<true, false>(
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
            128,
            ne,
            nsite,
            nqp,
            qp_groups,
            ngutz,
            nproj,
            hops_done,
            rebuild,
            accepts,
            total_accepts,
            error,
            delayed,
            flush,
            delayed_updates,
            valid,
            fac,
            work,
            loc,
            exchange_fraction,
            dh,
            n2dh,
            n4dh,
            rbm,
            rbmw,
            theta,
            nneuron,
            fsz,
            spin_free,
            flip_fraction,
            0,
            0,
            weighted_moves,
            history,
            repair,
            logging,
            guide_scale,
            Partition::full(nqp),
        );
    } else {
        sample::<true, false>(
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
            qp_groups,
            ngutz,
            nproj,
            hops_done,
            rebuild,
            accepts,
            total_accepts,
            error,
            delayed,
            flush,
            delayed_updates,
            valid,
            fac,
            work,
            loc,
            exchange_fraction,
            dh,
            n2dh,
            n4dh,
            rbm,
            rbmw,
            theta,
            nneuron,
            fsz,
            spin_free,
            flip_fraction,
            projected_words,
            projected_path,
            weighted_moves,
            history,
            repair,
            logging,
            guide_scale,
            Partition::full(nqp),
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_resident_split_hop(
    ele: *mut i32,
    occ: *mut i32,
    inv: *mut f64,
    pf: *mut f64,
    aw: *mut i32,
    logip: *mut f64,
    slater: *const f64,
    weights: *const f64,
    gutz: *const i32,
    jast: *const i32,
    params: *const f64,
    tape: *const u32,
    hop_off: *mut i32,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
    qp_groups: i32,
    ngutz: i32,
    nproj: i32,
    hops_done: *mut i32,
    rebuild: *mut i32,
    accepts: *mut i32,
    total_accepts: *mut i32,
    error: *mut i32,
    valid: *mut i32,
    fac: *mut f64,
    work: *mut f64,
    loc: *const i32,
    exchange_fraction: f64,
    weighted_moves: i32,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const f64,
    theta: *mut f64,
    nneuron: i32,
    fsz: i32,
    spin_free: i32,
    flip_fraction: f64,
    projected_words: i32,
    projected_path: i32,
    candidates: *mut f64,
    begin: i32,
    end: i32,
    consume: i32,
    guide_scale: f64,
) {
    sample::<true, true>(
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
        1,
        hop_off,
        n,
        ne,
        nsite,
        nqp,
        qp_groups,
        ngutz,
        nproj,
        hops_done,
        rebuild,
        accepts,
        total_accepts,
        error,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        0,
        valid,
        fac,
        work,
        loc,
        exchange_fraction,
        dh,
        n2dh,
        n4dh,
        rbm,
        rbmw,
        theta,
        nneuron,
        fsz,
        spin_free,
        flip_fraction,
        projected_words,
        projected_path,
        weighted_moves,
        core::ptr::null_mut(),
        0,
        0,
        guide_scale,
        Partition {
            candidates,
            begin,
            end,
            consume: consume != 0,
        },
    );
}
