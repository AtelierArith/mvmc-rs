//! Isolated device probes used by the canonical regression tests.

use super::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn replay_stabilized(weights: *const f64, mut trace: *mut u64) {
    // The four-site C run visits all 36 configurations. Supplying its
    // log densities isolates stream and decision parity.
    let seed = (2468u64 << 32) ^ 2 ^ 0x504c_534c_494d_5631;
    let mut bootstrap = StabilizedRng::new(seed, 0, bootstrap_domain(false));
    let mut coeff = StabilizedRng::new(seed, 0, coefficient_domain(false));
    let mut final_rng = StabilizedRng::new(seed, 0, final_domain(false));
    let sector = Sector {
        ns: 4,
        ne: 2,
        local: false,
    };
    let mut occ = sector.initial::<1>(&mut bootstrap);
    for phase in 0..3 {
        let rng = if phase == 2 {
            &mut final_rng
        } else {
            &mut coeff
        };
        if phase == 2 {
            occ = sector.initial(rng);
        }
        let table = weights.at(phase * 256);
        let count = if phase == 0 { 256 } else { 1024 };
        for step in 1..=128 + count {
            let (trial, u) = sector.propose(rng, &occ);
            let current = *table.at(occ.words[0]);
            commit(&mut occ, trial, u, current, *table.at(trial.words[0]));
            if phase != 0 && step > 128 && step % 4 == 0 {
                save_trace(trace, 4, &occ, rng);
                trace = trace.at(3);
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn schedule_test(warm: u64, interval: u64, out: *mut u64) {
    let mut s = Schedule::new(warm, interval);
    s.advance();
    *out = s.remaining;
    *out.at(1) = u64::from(s.sample == -1 && !s.measure());
    s.remaining = 1;
    *out.at(2) = u64::from(!s.measure());
    s.advance();
    *out.at(3) = s.remaining;
    *out.at(4) = u64::from(s.sample == 0 && !s.measure());
    s.remaining = 1;
    *out.at(5) = u64::from(s.measure());
    s.advance();
    *out.at(6) = s.remaining;
    *out.at(7) = s.sample as u64;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pilot_probe(
    logs: *const f64,
    count: i32,
    powers: i32,
    out: *mut f64,
) {
    let row = out.at(9 * bid());
    let mut pilot = Pilot::default();
    for i in 0..count {
        let v = *logs.at(bid() * count + i);
        if v.is_finite() {
            pilot.add(Bare::new(rc(1., 0.), 0.5 * v));
        }
    }
    *row.at(3) = 11.; // GC particle count
    *row.at(8) = 17.; // following output
    for k in 0..powers {
        if k == 1 {
            Pilot::default().save(row, k);
        } else {
            pilot.save(row, k);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn block_probe(input: *const f64, output: *mut Complex, n: i32) {
    for r in 0..n {
        // Unit first factor and zero log scales avoid a log/exp round
        // trip before cancellation in the precomputed second factors.
        let p = input.at(7 * r);
        let d = if *p == 3. { 3 } else { 2 };
        let shift = if *p == 2. { 2 } else { 1 };
        let mut table = [Bounded::default(); 12];
        let scales = [0.; 4];
        let guides = [0.; 3];
        for k in 0..3 {
            table[4 * k].phase = rc(1., 0.);
            table[4 * k + 1 + shift].phase = rc(*p.at(1 + 2 * k), *p.at(2 + 2 * k));
        }
        let mut block = [rc(0., 0.); 27];
        moments(
            3,
            3,
            d,
            null(),
            table.as_ptr(),
            scales.as_ptr(),
            guides.as_ptr(),
            block.as_mut_ptr(),
            shift as i32,
            0,
            -1,
        );
        *output.at(r) = *block.as_ptr().at(d * d + d); // Column-major K(0,1)
    }
    // After the first pair cancels, only the compensation retains the
    // tiny term. Its scale must move with the next pair.
    for k in 0..2 {
        let scale = if k == 0 { -900. } else { 900. };
        let mut sum = KrylovSum::default();
        let unit = rc(0., 1.);
        let one = rc(1., 0.);
        sum.add(Bare::new(unit, scale), one, 0., false);
        sum.add(Bare::new(rc(0., -1.), scale - 42.), one, 0., false);
        sum.add(Bare::new(unit, scale), rc(-1., 0.), 0., false);
        sum.add(Bare::new(unit, scale + 5.), one, 0., false);
        sum.add(Bare::new(unit, scale + 5.), rc(-1., 0.), 0., false);
        let result = sum.value();
        *output.at(n + 2 * k) = result.phase;
        *output.at(n + 2 * k + 1) = rc(result.log_abs, 0.);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn final_status(rows: *mut f64) {
    let row = rows.at(3 * tid());
    let mut v = [Bounded::NODE; 3];
    for (i, value) in v.iter_mut().enumerate() {
        let x = *row.at(i);
        value.phase = rc(if x == 0. { 0. } else { copysign(1., x) }, 0.);
        value.log_abs = log(x.abs());
    }
    let coeff = [rc(1., 0.), rc(-1., 0.)];
    let scale = [0., 0.];
    let p = combine(v.as_ptr(), coeff.as_ptr(), scale.as_ptr(), 2);
    let h = combine(v.as_ptr().at(1), coeff.as_ptr(), scale.as_ptr(), 2);
    let status = |x: Bounded| {
        if !rc_zero(x.phase) {
            0.
        } else if x.log_error.is_finite() {
            2.
        } else {
            1.
        }
    };
    *row = status(p);
    *row.at(1) = status(h);
    *row.at(2) = if p.density(h, false).is_nan() { 5. } else { 0. };
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn potential_probe(
    p: *const f64,
    y: *mut f64,
    ns: i32,
    offset: i32,
) {
    let key = tid();
    let mut bits = Bits::<3>::default();
    for spin in 0..2 {
        for site in 0..ns {
            if key & (1 << (4 * spin + site % 4)) != 0 {
                bits.flip(ns * spin + site);
            }
        }
    }
    let dst = y.at(4 * key);
    (*dst, *dst.at(1)) = potential(p, ns, &bits);
    (*dst.at(2), *dst.at(3)) = potential(p.at(offset), ns, &bits);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn destinations(p: *const f64, out: *mut f64, ns: i32) {
    let mut x = Bits::<3>::default();
    for i in 0..2 * ns {
        if *p.at(i) != 0. {
            x.flip(i);
        }
    }
    let n = *p.at(2 * ns) as i32;
    let ops = p.at(2 * ns + 1);
    let (_, diagonal) = potential(ops.at(6 * n), ns, &x);
    let mut count = 0;
    for i in 0..n {
        let q = ops.at(6 * i);
        let mut y = x;
        let w = if *q == 0. {
            rc(diagonal, 0.)
        } else {
            let Some(w) = term(q, &mut y) else { continue };
            w
        };
        if rc_zero(w) {
            continue;
        }
        let row = out.at(1 + 8 * count);
        count += 1;
        for (j, &word) in y.words.iter().enumerate() {
            *row.at(2 * j) = word as u32 as f64;
            *row.at(2 * j + 1) = (word >> 32) as f64;
        }
        *row.at(6) = w.re;
        *row.at(7) = w.im;
    }
    *out = count as f64;
}

fn tagged_column(tag: i32) -> Column {
    let mut value = Column::default();
    for (k, x) in value.x.iter_mut().enumerate() {
        x.phase = if k & 1 == 0 { rc(1., 0.) } else { rc(0., -1.) };
        x.log_abs = (tag + k as i32) as f64;
        x.log_error = -x.log_abs;
    }
    value
}

fn matches_column(column: Column, degree: usize, tag: i32) -> bool {
    let expected = tagged_column(tag);
    column
        .x
        .iter()
        .zip(expected.x.iter())
        .take(degree + 1)
        .all(|(a, b)| {
            (a.phase.re - b.phase.re).abs() <= 2.3e-16
                && (a.phase.im - b.phase.im).abs() <= 2.3e-16
                && (a.log_abs - b.log_abs).abs() <= 8e-15
                && (a.log_error - b.log_error).abs() <= 8e-15
        })
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn probe_streamed_cache(result: *mut f64) {
    let cache = Cache::new(PlaneScratch::streamed(66, null_mut()), 66);
    cache.clear();
    let empty = Bits::<4>::default();
    let mut out = Column::default();
    let write = |i: i32, v: bool| *result.at(i) = i32::from(v) as f64;
    write(0, cache.get(&empty, 0, &mut out));
    let a = tagged_column(10);
    let b = tagged_column(20);
    cache.put(&empty, 0, a, 0);
    write(
        1,
        cache.get(&empty, 0, &mut out) && matches_column(out, 0, 10),
    );
    write(2, cache.get(&empty, 1, &mut out));
    cache.put(&empty, 3, a, 0);
    cache.put(&empty, 1, a, 0);
    write(
        3,
        cache.get(&empty, 3, &mut out) && matches_column(out, 3, 10),
    );
    write(
        4,
        cache.get(&empty, 2, &mut out) && matches_column(out, 2, 10),
    );

    // Force a collision with identical first two words, including bit 63.
    let mut x = empty;
    x.flip(63);
    x.flip(127);
    let mut y = x;
    let mut seen = [0u64; 8];
    for i in 1..=cache.slots + 1 {
        y.words[2] = i as u64;
        let slot = seen.as_mut_ptr().at(cache.index(&y));
        if *slot != 0 {
            x.words[2] = *slot;
            break;
        }
        *slot = i as u64;
    }
    write(
        5,
        x.words[2] != 0 && x.words[2] != y.words[2] && cache.index(&x) == cache.index(&y),
    );
    cache.put(&x, 3, a, 0);
    write(6, cache.get(&y, 0, &mut out));
    cache.put(&y, 1, b, 0);
    write(7, cache.get(&x, 0, &mut out));
    write(8, cache.get(&y, 1, &mut out) && matches_column(out, 1, 20));
    write(9, cache.get(&y, 2, &mut out));
    cache.clear();
    write(10, cache.get(&y, 0, &mut out));
    cache.put(&x, 1, a, 0);
    write(11, cache.image(&x, &mut out) == -1);
    cache.put(&x, 3, a, 42);
    cache.put(&x, 1, b, 0);
    write(
        12,
        cache.image(&x, &mut out) == 42 && matches_column(out, 3, 10),
    );
    write(13, cache.image(&y, &mut out) == -1);
    cache.put(&y, 3, b, 0);
    write(
        14,
        cache.image(&y, &mut out) == 0 && matches_column(out, 3, 20),
    );
    cache.clear();
    write(15, cache.image(&y, &mut out) == -1);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ramp_ess(result: *mut f64) {
    let series = shared!(probe_series, [f64; 128]).cast::<f64>();
    match bid() {
        1 => {
            if tid() < 64 {
                *series.at(tid()) = -1.7;
            }
            sync();
            stabilized_ess(64, series, -1.7000000000000017, result.at(37));
        }
        2 => {
            if tid() < 8 {
                *series.at(tid()) = if tid() < 4 {
                    -f64::EPSILON
                } else {
                    f64::EPSILON
                };
            }
            sync();
            stabilized_ess(8, series, 0., result.at(74));
        }
        _ => {
            if tid() < 128 {
                *series.at(tid()) = (tid() + 1) as f64;
            }
            sync();
            let mean = broadcast(if tid() == 0 { 64.5 } else { 0. });
            stabilized_ess(128, series, mean, result);
        }
    }
}

// The two probe sizes bracket the shared vector limit. The host
// appends the site count formerly selected at compilation.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dense_endpoint(
    plane: *mut Complex,
    scratch: *mut Complex,
    result: *mut f64,
    sites: i32,
) {
    const BLOCK: [i32; 16] = [0, 2, 1, 4, -2, 0, 2, 2, -1, -2, 0, 1, -4, -2, -1, 0];
    let side = 2 * sites;
    let mut bits = Bits::<33>::default(); // 1025 sites at most
    for i in 0..side {
        if i != 0 && i != sites {
            bits.flip(i);
        }
    }
    for (p, i, j) in plane_cells(side) {
        let a = bits.below(i);
        let b = bits.below(j);
        let v = if side == 1024 {
            if a / 2 == b / 2 {
                8. * (b - a) as f64
            } else {
                0.
            }
        } else if a / 4 == b / 4 {
            BLOCK[((a & 3) * 4 + (b & 3)) as usize] as f64
        } else {
            0.
        };
        *plane.at(p) = rc(v, 0.);
    }
    if tid() == 0 {
        *plane.at(side * side) = rc(1., 0.);
    }
    sync();
    let v = PlaneScratch::streamed(sites, scratch).canonical_base(plane.cast(), 1, sites, &bits);
    if tid() == 0 {
        *result = v.phase.re;
        *result.at(1) = v.phase.im;
        *result.at(2) = v.log_abs;
    }
}
