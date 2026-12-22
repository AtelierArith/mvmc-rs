//! Final GC chain, including suspension for host refinement of nodes.

use super::lanczos::{checkpoint, trace_sample};
use super::*;
use core::num::NonZeroUsize;

struct FinalChain {
    evaluator: Evaluator,
    sector: Sector,
    id: usize,
    count: i32,
    warm: u64,
    interval: u64,
    width: NonZeroUsize,
    seed: u64,
    series: *mut f64,
    output: *mut f64,
    trace: *mut u64,
    check_nodes: bool,
    resume: i32,
    refined: Bare,
}

impl FinalChain {
    /// The compact mailbox holds the first mask words. Additional word
    /// pairs borrow histogram slots until the next resume. Use raw words
    /// throughout, including masks with every exponent bit set.
    #[expect(clippy::too_many_arguments)]
    unsafe fn suspend<const W: usize>(
        &self,
        key: &Bits<W>,
        next: &Bits<W>,
        draw: f64,
        step: &Schedule,
        rng: &StabilizedRng,
        mean: f64,
        current: Bare,
    ) {
        let ns = self.evaluator.ns;
        let output = self.output;
        let saved = checkpoint(output, ns);
        *saved.cast::<u64>() = step.remaining;
        *saved.at(1).cast::<u64>() = rng.state;
        *saved.at(2).cast::<u64>() = rng.draws;
        *saved.at(3) = mean;
        *saved.at(4) = current.log_abs;
        *saved.at(5) = current.phase.re;
        *saved.at(6) = current.phase.im;
        for i in 0..3 {
            *saved.at(7 + i) = *output.at(33 + i);
        }
        *saved.at(10) = step.sample as f64;
        *output.at(33).cast::<u64>() = key.words[0];
        *output.at(34).cast::<u64>() = next.words[0];
        for w in 1..word_count(ns) {
            let i = 2 * (w - 1);
            *saved.at(11 + i) = *output.at(37 + i);
            *saved.at(12 + i) = *output.at(38 + i);
            *output.at(37 + i).cast::<u64>() = *key.words.as_ptr().at(w);
            *output.at(38 + i).cast::<u64>() = *next.words.as_ptr().at(w);
        }
        *output.at(35) = draw;
        *output.at(36) = -2.;
    }

    unsafe fn restore<const W: usize>(
        &self,
        key: &mut Bits<W>,
        step: &mut Schedule,
        rng: &mut StabilizedRng,
    ) -> (Bare, f64) {
        let ns = self.evaluator.ns;
        let output = self.output;
        let saved = checkpoint(output, ns);
        step.remaining = *saved.cast::<u64>();
        step.sample = *saved.at(10) as i32;
        rng.state = *saved.at(1).cast::<u64>();
        rng.draws = *saved.at(2).cast::<u64>();
        let mean = *saved.at(3);
        let accepted = self.resume == 2;
        key.words[0] = *output.at(33 + accepted as i32).cast::<u64>();
        for w in 1..word_count(ns) {
            *key.words.as_mut_ptr().at(w) =
                *output.at(37 + 2 * (w - 1) + accepted as i32).cast::<u64>();
        }
        let current = if accepted {
            self.refined
        } else {
            Bare::new(rc(*saved.at(5), *saved.at(6)), *saved.at(4))
        };
        // Read the entire mailbox before thread zero restores the bins.
        if self.evaluator.nq != 0 {
            sync();
        }
        if tid() == 0 {
            for i in 0..3 {
                *output.at(33 + i) = *saved.at(7 + i);
            }
            for i in 0..2 * (word_count(ns) - 1) {
                *output.at(37 + i) = *saved.at(11 + i);
            }
        }
        (current, mean)
    }

    unsafe fn record<const W: usize>(
        &self,
        sample: i32,
        key: &Bits<W>,
        rng: &StabilizedRng,
        energy: Complex,
    ) {
        let ns = self.evaluator.ns;
        let block = (self.id * self.count as usize + sample as usize) / self.width;
        let n = key.count();
        let numbers = self.output.at(37 + 2 * ns + 1).at(3 * block);
        *self.series.at(sample) = energy.re;
        *self.output.at(4 + 2 * block) += energy.re;
        *self.output.at(5 + 2 * block) += energy.im;
        *self.output.at(37 + n) += 1.;
        *numbers += 1.;
        *numbers.at(1) += n as f64;
        *numbers.at(2) += (n * n) as f64;
        trace_sample(self.trace, sample, key, rng, word_count(ns));
    }
}

#[inline(never)]
unsafe fn final_chain<const W: usize>(chain: &FinalChain) -> f64 {
    let lead = tid() == 0;
    let mut rng = StabilizedRng::new(chain.seed, chain.id as u64, final_domain(false));
    let mut step = Schedule::new(chain.warm, chain.interval);
    let mut key = Bits::<W>::default();
    let mut resume = chain.resume != 0;
    let (mut current, mut mean) = if resume {
        chain.restore(&mut key, &mut step, &mut rng)
    } else {
        let mut start = None;
        for attempt in 0..1024 {
            let k = if attempt & 1 != 0 {
                chain.sector.uniform(&mut rng)
            } else {
                chain.sector.start(*chain.output.at(3) as i32, &mut rng)
            };
            let column = chain.evaluator.read(&k);
            let trial = column.x[0];
            if column.error[0] == 0. && trial.log_abs.is_finite() && rc_finite(trial.phase) {
                key = k;
                start = Some(trial);
                break;
            }
        }
        let Some(start) = start else {
            if lead {
                *chain.output.at(36) = -1.;
            }
            return 0.;
        };
        (start, 0.)
    };
    if lead {
        *chain.output.at(36) = 0.;
    }
    while step.sample < chain.count {
        if resume {
            // Consume the host decision for the interrupted step, including
            // its save, without drawing again.
            resume = false;
        } else {
            let next = chain.sector.propose(&key, &mut rng);
            let draw = rng.uniform();
            let column = chain.evaluator.read(&next);
            let trial = column.x[0];
            if column.error[0] != 0.
                || !rc_finite(trial.phase)
                || (chain.check_nodes && trial.log_abs == f64::NEG_INFINITY)
            {
                if lead {
                    chain.suspend(&key, &next, draw, &step, &rng, mean, current);
                }
                break;
            }
            if log(draw) < 2. * (trial.log_abs - current.log_abs) {
                key = next;
                current = trial;
            }
        }
        if lead && step.measure() {
            chain.record(step.sample, &key, &rng, current.phase);
            mean += current.phase.re;
        }
        step.advance();
    }
    mean / chain.count as f64
}

fn final_mean() -> *mut f64 {
    shared!(gc_final_mean, f64)
}

// Three log scales, selected initial N, up to 16 complex block energies,
// ESS, 2*ns+1 histogram bins and 16 number triples precede the checkpoint.
macro_rules! final_chain_entry {
    ($name:ident, $wide:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            model: *const f64,
            table: *const Bare,
            errors: *const f64,
            ns: i32,
            count: i32,
            warm: u64,
            interval: u64,
            width: i32,
            seed: u64,
            series: *mut f64,
            output: *mut f64,
            trace: *mut u64,
            check_nodes: i32,
            nq: i32,
            coeff: *const Complex,
            resume: i32,
            refined_log: f64,
            refined_re: f64,
            refined_im: f64,
            series_stride: i32,
            output_stride: i32,
            first_chain: i32,
        ) {
            // A resumed block retains its original chain number and sample range.
            let id = first_chain as usize + bid() as usize;
            let series = series.at(id * series_stride as usize);
            let output = output.at(id * output_stride as usize);
            let mean = final_mean();
            if tid() == 0 || nq != 0 {
                let table = if nq == 0 {
                    table
                } else {
                    table.at(id * count as usize * 3)
                };
                let trace = if trace.is_null() {
                    trace
                } else {
                    trace.at((2 * id + 1) * count as usize * (word_count(ns) + 2) as usize)
                };
                let chain = FinalChain {
                    evaluator: Evaluator {
                        model,
                        ns,
                        nq,
                        scratch: PlaneScratch::streamed(ns, series.at(count).cast()),
                        table,
                        errors,
                        coeff,
                        scales: output,
                    },
                    sector: Sector::new(model, ns),
                    id,
                    count,
                    warm,
                    interval,
                    width: NonZeroUsize::new_unchecked(width as usize),
                    seed,
                    series,
                    output,
                    trace,
                    check_nodes: check_nodes != 0,
                    resume,
                    refined: Bare::new(rc(refined_re, refined_im), refined_log),
                };
                let average = with_chain_words!($wide, ns, |W| final_chain::<W>(&chain));
                if tid() == 0 {
                    *mean = average;
                }
            }
            // Broadcast the status before ESS repurposes the slot.
            if sync_or(tid() == 0 && *output.at(36) < 0.) {
                return;
            }
            stabilized_ess(count, series, *mean, output);
        }
    };
}
final_chain_entry!(gc_pl_final, false);
final_chain_entry!(gc_pl_final_wide, true);

/// Per-chain rows contain live checkpoints. A separate report keeps
/// resumption from clobbering another chain's mailbox or histogram.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_pl_reduce_final(
    rows: *mut f64,
    chains: i32,
    stride: i32,
    length: i32,
) {
    let row = |c: i32| rows.at(c as usize * stride as usize);
    let report = row(chains);
    let pending = shared!(gc_pending, i32);
    if tid() == 0 {
        let mut source = -1;
        for c in 0..chains {
            let status = *row(c).at(36);
            if status == -2. {
                if source < 0 {
                    source = c;
                }
            } else if status <= 0. || !status.is_finite() {
                source = -2;
                break;
            }
        }
        *pending = source;
    }
    sync();
    let source = *pending;
    if source == -2 {
        if tid() == 0 {
            *report.at(36) = -1.;
        }
        return;
    }
    for i in block_range(0, length) {
        if source >= 0 {
            // Encode -(chain+2) without growing the single-chain transfer.
            if i == 36 {
                *report.at(i) = -2. - source as f64;
            } else {
                *report.at(i).cast::<u64>() = *row(source).at(i).cast::<u64>();
            }
        } else {
            let mut sum = *rows.at(i);
            if i >= 4 {
                for c in 1..chains {
                    sum += *row(c).at(i);
                }
            }
            *report.at(i) = sum;
        }
    }
}
