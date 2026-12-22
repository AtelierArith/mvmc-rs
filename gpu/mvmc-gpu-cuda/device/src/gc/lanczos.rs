//! Pilot and coefficient chains. Each block owns a report followed by a
//! checkpoint, reused after the pilot by the final refinement protocol.

use super::*;
use core::num::NonZeroUsize;

pub(super) fn checkpoint(output: *mut f64, ns: i32) -> *mut f64 {
    output.at(37 + (2 * ns + 1) + 16 * 3)
}

pub(super) unsafe fn save<const W: usize>(
    dst: *mut u64,
    key: &Bits<W>,
    rng: &StabilizedRng,
    words: i32,
) {
    for w in 0..words {
        *dst.at(w) = *key.words.as_ptr().at(w);
    }
    *dst.at(words) = rng.state;
    *dst.at(words + 1) = rng.draws;
}

pub(super) unsafe fn trace_sample<const W: usize>(
    trace: *mut u64,
    i: i32,
    key: &Bits<W>,
    rng: &StabilizedRng,
    words: i32,
) {
    if !trace.is_null() {
        save(trace.at((words + 2) as usize * i as usize), key, rng, words);
    }
}

fn invalid(v: Bare) -> bool {
    !rc_finite(v.phase) || (!rc_zero(v.phase) && !v.log_abs.is_finite())
}

/// The common scale reduction overwrites slots 0..2. Keep a failed
/// start in the selected-particle slot so a resume cannot read a bad key.
unsafe fn failed(output: *mut f64, blocks: *mut Complex, nblocks: i32, pilot_only: bool) {
    if tid() == 0 {
        *output.at(3) = -1.;
        if pilot_only {
            for k in 0..3 {
                Pilot::default().save(output, k);
            }
        }
    }
    if !pilot_only {
        for j in block_range(0, 12 * nblocks) {
            *blocks.at(j) = rc(f64::NEG_INFINITY, 0.);
        }
    }
}

struct Measurement {
    evaluator: Evaluator,
    table: *mut Bare,
    guides: *mut f64,
    sector: Sector,
    count: i32,
    warm: u64,
    interval: u64,
    seed: u64,
    saved: *mut i32,
    output: *mut f64,
    trace: *mut u64,
    resume: bool,
    pilot_only: bool,
}

impl Measurement {
    unsafe fn density<const W: usize>(
        &self,
        key: &Bits<W>,
        column: &Column,
        scales: *const f64,
    ) -> f64 {
        if self.guides.is_null() {
            guide(column.x.as_ptr(), 2, scales, false)
        } else {
            *self.guides.at(key.words[0])
        }
    }

    #[inline(never)]
    unsafe fn pilot<const W: usize>(
        &self,
        key: &mut Bits<W>,
        current: &mut Column,
        rng: &mut StabilizedRng,
    ) -> bool {
        let words = word_count(self.evaluator.ns);
        let saved = checkpoint(self.output, self.evaluator.ns).cast::<u64>();
        if self.resume {
            // Restore the accepted endpoint without consuming a draw.
            for w in 0..words {
                *key.words.as_mut_ptr().at(w) = *saved.at(w);
            }
            rng.state = *saved.at(words);
            rng.draws = *saved.at(words + 1);
            *current = self.evaluator.read(key);
            return true;
        }

        let model = self.evaluator.model;
        let mut bootstrap = StabilizedRng::new(self.seed, bid() as u64, bootstrap_domain(false));
        let mut initialized = false;
        'sectors: for s in 0..*model.at(2) as i32 {
            let n = *model.at(3 + s) as i32;
            for _ in 0..100 {
                let k = self.sector.start(n, &mut bootstrap);
                *current = self.evaluator.read(&k);
                if self.sector.spin <= 0 || !rc_zero(current.x[0].phase) {
                    if tid() == 0 {
                        *self.output.at(3) = n as f64;
                    }
                    *key = k;
                    initialized = true;
                    break 'sectors;
                }
            }
        }
        if !initialized {
            return false;
        }

        let mut pilot = [Pilot::default(); 3];
        let mut density = self.density(key, current, null());
        let mut bad = !density.is_finite();
        let skip = self.warm.min(256) as i32;
        let length = min(256, self.count);
        for i in 0..skip + length {
            let next = self.sector.propose(key, rng);
            let candidate = self.evaluator.read(&next);
            let trial = self.density(&next, &candidate, null());
            bad |= !trial.is_finite();
            if log(rng.uniform()) < trial - density {
                *key = next;
                *current = candidate;
                density = trial;
            }
            if tid() == 0 && i >= skip {
                for (k, sum) in pilot.iter_mut().enumerate() {
                    bad |= invalid(current.x[k]);
                    sum.add(current.x[k]);
                }
            }
        }
        if tid() == 0 {
            if self.pilot_only {
                save(saved, key, rng, words);
            }
            for (k, sum) in pilot.iter().enumerate() {
                if self.pilot_only {
                    sum.save(self.output, k as i32);
                } else {
                    *self.output.at(k) = sum.scale(length);
                }
            }
        }
        !bad
    }
}

#[inline(never)]
unsafe fn measure<const W: usize>(chain: &Measurement, states: i32) -> bool {
    let mut key = Bits::<W>::default();
    let mut current = Column::default();
    let mut rng = StabilizedRng::new(chain.seed, bid() as u64, coefficient_domain(false));
    // In streamed mode all lanes must visit the same Pfaffian collectives.
    let active = tid() == 0 || chain.evaluator.nq != 0;
    let bad = active && !chain.pilot(&mut key, &mut current, &mut rng);
    if sync_or(bad) {
        return false;
    }
    if chain.pilot_only {
        return true;
    }

    if !chain.guides.is_null() && tid() < states {
        *chain.guides.at(tid()) = guide(chain.table.at(3 * tid()), 2, chain.output, false);
    }
    sync();
    let mut bad = false;
    if active {
        let mut density = chain.density(&key, &current, chain.output);
        let mut step = Schedule::new(chain.warm, chain.interval);
        while step.sample < chain.count {
            let next = chain.sector.propose(&key, &mut rng);
            let candidate = chain.evaluator.read(&next);
            let trial = chain.density(&next, &candidate, chain.output);
            if log(rng.uniform()) < trial - density {
                key = next;
                current = candidate;
                density = trial;
            }
            if tid() == 0 && step.measure() {
                let sample = step.sample;
                if chain.evaluator.nq != 0 {
                    *chain.saved.at(sample) = sample;
                    for (k, &v) in current.x.iter().enumerate() {
                        bad |= invalid(v);
                        *chain.table.at(3 * sample as usize + k) = v;
                    }
                } else {
                    *chain.saved.at(sample) = key.words[0] as i32;
                }
                trace_sample(
                    chain.trace,
                    sample,
                    &key,
                    &rng,
                    word_count(chain.evaluator.ns),
                );
            }
            step.advance();
        }
    }
    !sync_or(bad)
}

fn guide_cache() -> *mut f64 {
    shared!(gc_guide_cache, [f64; 256]).cast()
}

macro_rules! measure_entry {
    ($name:ident, $wide:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            model: *const f64,
            table: *mut Bare,
            ns: i32,
            count: i32,
            warm: u64,
            interval: u64,
            width: i32,
            seed: u64,
            series: *mut f64,
            output: *mut f64,
            blocks: *mut Complex,
            trace: *mut u64,
            nq: i32,
            series_stride: i32,
            output_stride: i32,
            first_chain: i32,
            end_chain: i32,
            first_block: i32,
            end_block: i32,
            pilot_only: i32,
        ) {
            if bid() < first_chain || bid() >= end_chain {
                return;
            }
            let id = bid() as usize;
            let nblocks = (grid_dim() as usize * count as usize
                / NonZeroUsize::new_unchecked(width as usize)) as i32;
            let words = word_count(ns);
            let pilot_only = pilot_only != 0;
            let resume = grid_dim() > 1 && !pilot_only;
            let series = series.at(id * series_stride as usize);
            let output = output.at(id * output_stride as usize);
            let blocks = if pilot_only {
                blocks
            } else {
                blocks.at(id * nblocks as usize * 12)
            };
            let table = if nq == 0 {
                table
            } else {
                table.at(id * count as usize * 3)
            };
            let trace = if trace.is_null() {
                trace
            } else {
                trace.at(2 * id * count as usize * (words + 2) as usize)
            };
            let states = if nq == 0 { 1 << (2 * ns) } else { 0 };
            // Cache the guide if one lane per key fits. Large sectors evaluate
            // visited keys only, independent of the full state count.
            let guides = if nq == 0 && states <= block_dim() {
                guide_cache()
            } else {
                null_mut()
            };
            if !resume && !guides.is_null() && tid() < states {
                *guides.at(tid()) = guide(table.at(3 * tid()), 2, null(), false);
            }
            let mut bad = resume && *output.at(3) < 0.;
            if !resume {
                for k in block_range(0, 3 * states) {
                    bad |= invalid(*table.at(k));
                }
            }
            let saved = series.cast::<i32>();
            let chain = Measurement {
                evaluator: Evaluator {
                    model,
                    ns,
                    nq,
                    scratch: PlaneScratch::streamed(ns, series.at(count).cast()),
                    table,
                    errors: null(),
                    coeff: null(),
                    scales: null(),
                },
                table,
                guides,
                sector: Sector::new(model, ns),
                count,
                warm,
                interval,
                seed,
                saved,
                output,
                trace,
                resume,
                pilot_only,
            };
            if sync_or(bad) || !with_chain_words!($wide, ns, |W| measure::<W>(&chain, states)) {
                failed(output, blocks, nblocks, pilot_only);
                return;
            }
            if pilot_only {
                return;
            }

            // Intersect each global jackknife block with this chain's sample
            // range. Empty intersections write zero for the ordered reduction.
            let offset = id as i64 * count as i64;
            for idx in block_range(first_block * 12, 12 * end_block) {
                let mut part = BlockSum::default();
                let begin = (idx / 12) as i64 * width as i64 - offset;
                let end = begin + width as i64;
                for i in max(begin, 0)..min(end, count as i64) {
                    let k = *saved.at(i);
                    let column = table.at(3 * k as usize);
                    let density = if guides.is_null() {
                        guide(column, 2, output, false)
                    } else {
                        *guides.at(k)
                    };
                    part.add(
                        moment(
                            column,
                            output,
                            density,
                            idx % 2,
                            (idx / 2) % 2,
                            (idx / 4) % 3,
                            1,
                        ),
                        false,
                    );
                }
                *blocks.at(idx) = part.value();
            }
        }
    };
}
measure_entry!(gc_pl_measure, false);
measure_entry!(gc_pl_measure_wide, true);
