//! Compact canonical chains. The immutable amplitude table is common
//! to all chains. Trace rows are grouped by chain and then by phase.

use super::*;
use core::num::{NonZeroU32, NonZeroUsize};

pub(super) const RESULT_SIZE: usize = 37;

// Pilot checkpoints have the same width as a trace entry, even when
// the compiled key has capacity for more orbitals than this sector.
pub(super) unsafe fn save_trace<const W: usize>(
    dst: *mut u64,
    ns: i32,
    occ: &Bits<W>,
    rng: &StabilizedRng,
) {
    let n = word_count(ns);
    for w in 0..n {
        *dst.at(w) = *occ.words.as_ptr().at(w);
    }
    *dst.at(n) = rng.state;
    *dst.at(n + 1) = rng.draws;
}

pub(super) unsafe fn save_pilot<const W: usize>(
    dst: *mut u64,
    ns: i32,
    occ: &Bits<W>,
    rng: &StabilizedRng,
    pilot: &[Pilot; 4],
    result: *mut f64,
) {
    save_trace(dst, ns, occ, rng);
    for (k, p) in pilot.iter().enumerate() {
        p.save(result, k as i32);
    }
}

pub(super) unsafe fn restore_pilot<const W: usize>(
    src: *const u64,
    ns: i32,
    rng: &mut StabilizedRng,
) -> Bits<W> {
    let n = word_count(ns);
    let mut occ = Bits::default();
    for w in 0..n {
        *occ.words.as_mut_ptr().at(w) = *src.at(w);
    }
    rng.state = *src.at(n);
    rng.draws = *src.at(n + 1);
    occ
}

// A chain can end inside a global jackknife block. Its final partial
// and the next chain's first partial then share a block index.
pub(super) unsafe fn energy(
    count: i32,
    width: i32,
    sample: i32,
    local: Complex,
    partial: &mut Complex,
    result: *mut f64,
) {
    *partial = *partial + local;
    let global = bid() as usize * count as usize + sample as usize;
    let width = NonZeroUsize::new_unchecked(width as usize);
    if sample + 1 == count || global % width == width.get() - 1 {
        *result.at(4).cast::<Complex>().at(global / width) = *partial;
        *partial = rc(0., 0.);
    }
}

// Column-major S, raw K and H². Keep the full unsymmetrized K for
// the generalized eigenproblem diagnostic. Host checks d=2 or d=3,
// a positive bin width and a complete partition of the sample stream.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn moments(
    count: i32,
    width: i32,
    d: i32,
    samples: *const i32,
    table: *const Bounded,
    scales: *const f64,
    guides: *const f64,
    blocks: *mut Complex,
    shift: i32,
    first_bin: i32,
    end_bin: i32,
) {
    let bins =
        (grid_dim() as usize * count as usize / NonZeroUsize::new_unchecked(width as usize)) as i32;
    let offset = bid() as i64 * count as i64;
    let row = blocks.at(bid() as usize * (bins * 3 * d * d) as usize);
    let last = if end_bin < 0 { bins } else { end_bin };
    let dim = NonZeroU32::new_unchecked(d as u32);
    for idx in block_range(first_bin * 3 * d * d, last * 3 * d * d) {
        let i = (idx as u32 % dim) as i32;
        let j = (idx as u32 / dim % dim) as i32;
        let group = (idx as u32 / dim / dim) as i32;
        let kind = group % 3;
        let bin = group / 3;
        let begin = width as i64 * bin as i64 - offset;
        let end = begin + width as i64;
        let mut part = BlockSum::default();
        for slot in max(0, begin)..min(end, count as i64) {
            let key = if samples.is_null() {
                slot as usize
            } else {
                *samples.at(slot) as usize
            };
            let term = moment(
                table.at(4 * key),
                scales,
                *guides.at(key),
                i,
                j,
                kind,
                shift,
            );
            part.add(term, shift == 2);
        }
        *row.at(idx) = part.value();
    }
}

// Proposals preserve both populations. Use the compact rank for
// lookups and retain the original Fock word in traces.
struct Index {
    ns: i32,
    stride: i32,
    rank: *const f64,
    spin: bool,
}

impl Index {
    unsafe fn row(&self, key: Bits<1>) -> i32 {
        let bits = key.words[0];
        let up = *self.rank.at(bits & ((1u64 << self.ns) - 1)) as i32;
        if self.spin {
            up
        } else {
            up + self.stride * *self.rank.at(bits >> self.ns) as i32
        }
    }
}

// One block per canonical chain. This launch writes the block sums
// used in the shared host tenferro fit.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn measure_stabilized(
    d: i32,
    count: i32,
    warm: u64,
    interval: u64,
    width: i32,
    series: *mut f64,
    ns: i32,
    ne: i32,
    spin: i32,
    stride: i32,
    rank: *const f64,
    seed: u64,
    table: *const Bounded,
    trace: *mut u64,
    scales: *mut f64,
    blocks: *mut Complex,
    rows: *const f64,
    checkpoint: *mut u64,
    pilot_only: i32,
) {
    let sector = Sector {
        ns,
        ne,
        local: spin != 0,
    };
    let keys = if spin != 0 { stride } else { stride * stride };
    let index = Index {
        ns,
        stride,
        rank,
        spin: spin != 0,
    };
    let id = bid() as usize;
    let series = series.at(id * (count as usize + 3 * keys as usize));
    let scales = scales.at(id * RESULT_SIZE);
    let resume = !checkpoint.is_null() && pilot_only == 0;
    let checkpoint = checkpoint.at(id * (word_count(ns) + 2) as usize);
    let guides = series.at(count);
    let samples = series.cast::<i32>();
    let independent = !rows.is_null();
    let mut chain = StabilizedRng::new(seed, id as u64, coefficient_domain(independent));
    if !independent && !resume {
        for key in block_range(0, keys) {
            *guides.at(key) = guide(table.at(4 * key), d, null(), false);
        }
    }
    sync();
    let mut occ = Bits::default();
    if tid() == 0 {
        occ = if resume {
            restore_pilot(checkpoint, ns, &mut chain)
        } else {
            sector.initial(&mut StabilizedRng::new(
                seed,
                id as u64,
                bootstrap_domain(independent),
            ))
        };
        if !independent && !resume {
            let mut pilot = [Pilot::default(); 4];
            let pilot_warm = min(warm, 256) as i32;
            let pilot_size = min(count, 256);
            for step in 0..pilot_warm + pilot_size {
                let (trial, u) = sector.propose(&mut chain, &occ);
                let current = *guides.at(index.row(occ));
                commit(&mut occ, trial, u, current, *guides.at(index.row(trial)));
                if step >= pilot_warm {
                    let x = table.at(4 * index.row(occ));
                    for k in 0..=d {
                        (*pilot.as_mut_ptr().at(k)).add(*x.at(k));
                    }
                }
            }
            if pilot_only != 0 {
                save_pilot(checkpoint, ns, &occ, &chain, &pilot, scales);
            } else {
                for (k, p) in pilot.iter().enumerate() {
                    *scales.at(k) = p.scale(pilot_size);
                }
            }
        }
    }
    if pilot_only != 0 {
        return;
    }
    sync();
    for key in block_range(0, keys) {
        *guides.at(key) = guide(
            table.at(4 * key),
            if independent { 1 } else { d },
            scales,
            independent,
        );
    }
    sync();
    if tid() == 0 {
        let mut step = Schedule::new(warm, interval);
        while step.sample < count {
            let (trial, u) = sector.propose(&mut chain, &occ);
            let current = *guides.at(index.row(occ));
            commit(&mut occ, trial, u, current, *guides.at(index.row(trial)));
            if step.measure() {
                let key = index.row(occ);
                if !trace.is_null() {
                    save_trace(
                        trace.at(6 * id * count as usize + 3 * step.sample as usize),
                        ns,
                        &occ,
                        &chain,
                    );
                }
                *samples.at(step.sample) = key;
                // Two zero log scales for the independent basis. Slot
                // three counts H terms over both physical columns.
                if independent {
                    *scales.at(3) += 2. * (*rows.at(key + 1) - *rows.at(key));
                }
            }
            step.advance();
        }
    }
    sync();
    moments(
        count,
        width,
        d,
        samples,
        table,
        scales,
        guides,
        blocks,
        if independent { 2 } else { 1 },
        0,
        -1,
    );
}

// Only the fitted d-component eigenvector is new. The pilot scales
// and all endpoint amplitudes remain resident across the two launches.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn final_stabilized(
    d: i32,
    count: i32,
    warm: u64,
    interval: u64,
    width: i32,
    series: *mut f64,
    ns: i32,
    ne: i32,
    spin: i32,
    stride: i32,
    rank: *const f64,
    seed: u64,
    table: *const Bounded,
    trace: *mut u64,
    result: *mut f64,
    coeff: *const Complex,
    independent: i32,
    rows: *const f64,
) {
    let sector = Sector {
        ns,
        ne,
        local: spin != 0,
    };
    let keys = if spin != 0 { stride } else { stride * stride };
    let index = Index {
        ns,
        stride,
        rank,
        spin: spin != 0,
    };
    let id = bid() as usize;
    let series = series.at(id * (count as usize + 3 * keys as usize));
    let result = result.at(id * RESULT_SIZE);
    let mut trace = if trace.is_null() {
        trace
    } else {
        trace.at((2 * id + 1) * 3 * count as usize)
    };
    let density = series.at(count);
    let local = density.at(keys).cast::<Complex>();
    let independent = independent != 0;
    let mean = shared!(compact_mean, f64);
    for key in block_range(0, keys) {
        let x = table.at(4 * key);
        let p = combine(x, coeff, result, d);
        let mut h = combine(x.at(if independent { 2 } else { 1 }), coeff, result, d);
        if independent && rc_zero(h.phase) && h.log_error.is_finite() {
            let mut check = ExactRow::new();
            for j in *rows.at(key) as i32..*rows.at(key + 1) as i32 {
                let entry = rows.at(keys + 1 + 3 * j);
                check.add(*entry as i32, rc(*entry.at(1), *entry.at(2)));
            }
            if check.zero() {
                h.log_error = f64::NEG_INFINITY;
            }
        }
        *density.at(key) = p.density(h, independent);
        *local.at(key) = if rc_zero(p.phase) {
            rc(0., 0.)
        } else {
            rc_scale(h.phase / p.phase, exp(h.log_abs - p.log_abs))
        };
    }
    sync();
    if tid() == 0 {
        let mut rng = StabilizedRng::new(seed, id as u64, final_domain(independent));
        let mut occ = Bits::default();
        for _ in 0..1024 {
            occ = sector.initial(&mut rng);
            if (*density.at(index.row(occ))).is_finite() {
                break;
            }
        }
        // On exhaustion no series exists. Broadcast the failure in the
        // shared mean so every lane takes the same branch in ESS.
        let initial = *density.at(index.row(occ));
        let initialized = initial.is_finite();
        let mut sum = if initialized {
            0.
        } else if independent {
            initial
        } else {
            f64::NEG_INFINITY
        };
        if !initialized && !trace.is_null() {
            save_trace(trace, ns, &occ, &rng);
        }
        let mut block = rc(0., 0.);
        let mut step = Schedule::new(warm, interval);
        while initialized && step.sample < count {
            let mut proposed = rng;
            let (trial, u) = sector.propose(&mut proposed, &occ);
            let next = *density.at(index.row(trial));
            if next.is_nan() {
                // C independent proposals consume their draw before
                // evaluation. Classic chains retain the previous RNG.
                if independent {
                    rng = proposed;
                }
                if !trace.is_null() {
                    save_trace(trace, ns, if independent { &trial } else { &occ }, &rng);
                }
                sum = next;
                break;
            }
            rng = proposed;
            let current = *density.at(index.row(occ));
            commit(&mut occ, trial, u, current, next);
            if step.measure() {
                if !trace.is_null() {
                    save_trace(trace, ns, &occ, &rng);
                    trace = trace.at(3);
                }
                let z = *local.at(index.row(occ));
                *series.at(step.sample) = z.re;
                sum += z.re;
                energy(count, width, step.sample, z, &mut block, result);
            }
            step.advance();
        }
        *mean = sum / count as f64;
    }
    sync();
    stabilized_ess(count, series, *mean, result);
}
