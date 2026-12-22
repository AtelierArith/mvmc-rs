//! The streamed path follows one chain per block and cooperates on
//! each Pfaffian. Every lane consumes the same stream. Thread zero
//! computes and broadcasts the acceptance densities.

use super::*;

struct Chain {
    d: i32,
    count: i32,
    warm: u64,
    interval: u64,
    width: i32,
    sector: Sector,
    nq: i32,
    seed: u64,
    planes: *const f64,
    table: *mut Bounded,
    series: *mut f64,
    trace: *mut u64,
    result: *mut f64,
    blocks: *mut Complex,
    coeff: *const Complex,
    checkpoint: *mut u64,
    pilot_only: bool,
    first_bin: i32,
    end_bin: i32,
}

// Compile the contracts separately. Classic chains never evaluate an
// independent physical image or merge H′ destinations.
macro_rules! streamed_entry {
    ($name:ident, $independent:literal, $wide:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            d: i32,
            count: i32,
            warm: u64,
            interval: u64,
            width: i32,
            ns: i32,
            ne: i32,
            nq: i32,
            spin: i32,
            seed: u64,
            planes: *const f64,
            table: *mut Bounded,
            series: *mut f64,
            trace: *mut u64,
            result: *mut f64,
            blocks: *mut Complex,
            coeff: *const Complex,
            checkpoint: *mut u64,
            pilot_only: i32,
            power_stride: u64,
            first: i32,
            end: i32,
            first_bin: i32,
            end_bin: i32,
        ) {
            // Global block indices also select moment and jackknife rows.
            if bid() < first || bid() >= end {
                return;
            }
            let id = bid() as usize;
            let row = (word_count(ns) + 2) as usize;
            let trace = if trace.is_null() {
                trace
            } else {
                trace.at((2 * id + usize::from(!coeff.is_null())) * row * count as usize)
            };
            let checkpoint = if checkpoint.is_null() {
                checkpoint
            } else {
                checkpoint.at(id * row)
            };
            let chain = Chain {
                d,
                count,
                warm,
                interval,
                width,
                sector: Sector {
                    ns,
                    ne,
                    local: spin != 0,
                },
                nq,
                seed,
                planes,
                table: table.cast::<f64>().at(id * power_stride as usize).cast(),
                series: series.at(id * count as usize),
                trace,
                result: result.at(id * RESULT_SIZE),
                blocks,
                coeff,
                checkpoint,
                pilot_only: pilot_only != 0,
                first_bin,
                end_bin,
            };
            // A separate entry keeps the stack for >512 sites out of
            // ordinary chain launches. The host chooses it by site count.
            if $wide {
                chain.run::<512, $independent>();
            } else if ns <= 32 {
                chain.run::<1, $independent>();
            } else {
                chain.run::<16, $independent>();
            }
        }
    };
}

streamed_entry!(streamed_stabilized, false, false);
streamed_entry!(streamed_stabilized_independent, true, false);
streamed_entry!(streamed_stabilized_wide, false, true);
streamed_entry!(streamed_stabilized_independent_wide, true, true);

impl Chain {
    #[inline(never)]
    unsafe fn run<const W: usize, const INDEPENDENT: bool>(&self) {
        let ns = self.sector.ns;
        let id = bid() as usize;
        let h = self
            .planes
            .at(2 * (4 * ns * ns + 1) as usize * self.nq as usize);
        let basis = if INDEPENDENT {
            h.at(1 + 6 * *h as usize)
        } else {
            h
        };
        let scratch = PlaneScratch::streamed(ns, self.table.at(4 * self.count as usize).cast());
        let model = Model {
            planes: self.planes,
            ns,
            nq: self.nq,
            d: self.d,
            h,
            basis,
            potential: basis.at(1 + 6 * *basis as usize),
            scratch,
            cache: Cache::new(scratch, ns),
            term_count: self.result.at(3),
        };
        let lead = tid() == 0;
        if lead {
            model.cache.clear();
        }

        let final_phase = !self.coeff.is_null();
        let resume = !final_phase && !self.checkpoint.is_null() && !self.pilot_only;
        let domain = if final_phase {
            final_domain(INDEPENDENT)
        } else {
            coefficient_domain(INDEPENDENT)
        };
        let mut rng = StabilizedRng::new(self.seed, id as u64, domain);
        let mut bootstrap = StabilizedRng::new(self.seed, id as u64, bootstrap_domain(INDEPENDENT));
        let mut occ = Bits::<W>::default();
        let mut current = Column::default();
        let mut density = 0.;
        let mut trace = self.trace;

        if resume {
            // Rebuild with combined scales without advancing the pilot stream.
            occ = restore_pilot(self.checkpoint, ns, &mut rng);
            current = model.evaluate::<W, INDEPENDENT>(&occ);
            density = current.density(self.d, INDEPENDENT, self.result, null());
        } else {
            let scales = if final_phase || INDEPENDENT {
                self.result as *const f64
            } else {
                null()
            };
            for _ in 0..1024 {
                occ = self.sector.initial(if final_phase {
                    &mut rng
                } else {
                    &mut bootstrap
                });
                current = model.evaluate::<W, INDEPENDENT>(&occ);
                if INDEPENDENT && final_phase {
                    model.image(&occ, &mut current, true);
                }
                density = current.density(self.d, INDEPENDENT, scales, self.coeff);
                if !final_phase || density.is_finite() {
                    break;
                }
            }
        }
        if final_phase && !density.is_finite() {
            if lead {
                *self.result.at(36) = if INDEPENDENT {
                    density
                } else {
                    f64::NEG_INFINITY
                };
                if !trace.is_null() {
                    save_trace(trace, ns, &occ, &rng);
                }
            }
            return;
        }
        if !final_phase && !INDEPENDENT && !resume {
            let mut pilot = [Pilot::default(); 4];
            let skip = min(self.warm, 256) as i32;
            let size = min(self.count, 256);
            for step in 0..skip + size {
                let (trial, u) = self.sector.propose(&mut rng, &occ);
                let next = model.evaluate::<W, false>(&trial);
                let g = next.density(self.d, false, null(), null());
                if commit(&mut occ, trial, u, density, g) {
                    current = next;
                    density = g;
                }
                if lead && step >= skip {
                    for k in 0..=self.d {
                        (*pilot.as_mut_ptr().at(k)).add(*current.x.as_ptr().at(k));
                    }
                }
            }
            if self.pilot_only {
                if lead {
                    save_pilot(self.checkpoint, ns, &occ, &rng, &pilot, self.result);
                }
                return;
            }
            if lead {
                for (k, p) in pilot.iter().enumerate() {
                    *self.result.at(k) = p.scale(size);
                }
            }
            density = current.density(self.d, false, self.result, null());
        }

        let mut block = rc(0., 0.);
        let mut mean = 0.;
        let mut step = Schedule::new(self.warm, self.interval);
        while step.sample < self.count {
            let mut proposed = rng;
            let (trial, u) = self.sector.propose(&mut proposed, &occ);
            let mut next = model.evaluate::<W, INDEPENDENT>(&trial);
            if INDEPENDENT && final_phase {
                model.image(&trial, &mut next, true);
            }
            let g = next.density(self.d, INDEPENDENT, self.result, self.coeff);
            if final_phase && g.is_nan() {
                if INDEPENDENT {
                    rng = proposed;
                }
                if lead {
                    if !trace.is_null() {
                        save_trace(trace, ns, if INDEPENDENT { &trial } else { &occ }, &rng);
                    }
                    *self.result.at(36) = g;
                }
                return;
            }
            rng = proposed;
            if commit(&mut occ, trial, u, density, g) {
                current = next;
                density = g;
            }
            let sample = step.sample;
            let measure = step.measure();
            step.advance();
            if !measure {
                continue;
            }
            if INDEPENDENT && !final_phase {
                let terms = model.image(&occ, &mut current, false);
                if lead {
                    *self.result.at(3) += terms as f64;
                }
            }
            if !lead {
                continue;
            }
            if !trace.is_null() {
                save_trace(trace, ns, &occ, &rng);
                trace = trace.at(word_count(ns) + 2);
            }
            if !final_phase {
                for (k, value) in current.x.iter().enumerate() {
                    *self.table.at(4 * sample as usize + k) = *value;
                }
                *self.series.at(sample) = density;
            } else {
                // A shared chain has identical proposals on both devices.
                // The root keeps the complete series for chronological ESS.
                // Only the owner adds the sample to its jackknife block.
                let width = core::num::NonZeroUsize::new_unchecked(self.width as usize);
                let bin = ((id * self.count as usize + sample as usize) / width) as i32;
                let owned = self.first_bin <= bin && bin < self.end_bin;
                if !owned && self.first_bin != 0 {
                    continue;
                }
                let x = current.x.as_ptr();
                let p = combine(x, self.coeff, self.result, self.d);
                let h = combine(
                    x.at(if INDEPENDENT { 2 } else { 1 }),
                    self.coeff,
                    self.result,
                    self.d,
                );
                let local = rc_scale(h.phase / p.phase, exp(h.log_abs - p.log_abs));
                *self.series.at(sample) = local.re;
                mean += local.re;
                if owned {
                    energy(
                        self.count,
                        self.width,
                        sample,
                        local,
                        &mut block,
                        self.result,
                    );
                }
            }
        }
        sync();
        if final_phase {
            if self.first_bin == 0 {
                stabilized_ess(
                    self.count,
                    self.series,
                    broadcast(mean) / self.count as f64,
                    self.result,
                );
            }
        } else {
            moments(
                self.count,
                self.width,
                self.d,
                null(),
                self.table,
                self.result,
                self.series,
                self.blocks,
                if INDEPENDENT { 2 } else { 1 },
                self.first_bin,
                self.end_bin,
            );
        }
    }
}
