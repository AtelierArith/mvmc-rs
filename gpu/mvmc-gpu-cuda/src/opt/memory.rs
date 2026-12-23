//! Lower bound on simultaneously live buffers before walker allocation (#741).
use super::{enqueue_raw_exec, with_cuda_engine, Engine, IntervalGeometry, Model};
use crate::interval::resident::{projected_width, tape_hops};

#[derive(Clone, Copy)]
pub(super) enum BinPhase {
    Single,
    /// Both states must fit before allocating the live sampler.
    Combined(usize),
    /// The live sampler is already charged against CUDA free memory.
    Shard(usize),
}

impl BinPhase {
    fn local(self, global: usize) -> usize {
        match self {
            Self::Shard(rank) => mvmc_core::parallel::partition_range(global, 2, rank).len(),
            _ => global,
        }
    }
}

pub(super) enum Run {
    Opt,
    /// Both live samplers exchange proposals. Only the root forms derivatives.
    SplitOpt {
        rank: usize,
    },
    Measurement,
    /// Global count and the allocations still to be made on this device.
    Bin {
        walkers: usize,
        phase: BinPhase,
    },
}

impl Run {
    pub(super) fn derivatives(&self) -> bool {
        matches!(self, Self::Opt | Self::SplitOpt { rank: 0 })
    }

    /// The public entry point uses NSplitSize to select a runner. Inside a
    /// runner the worker role determines which kernels can actually launch.
    /// Detached measurement shards never exchange proposals.
    pub(super) fn split_hops(&self) -> bool {
        matches!(
            self,
            Self::SplitOpt { .. }
                | Self::Bin {
                    phase: BinPhase::Combined(_),
                    ..
                }
        )
    }
}

struct BinBudget<'a> {
    model: &'a Model,
    walkers: usize,
    windows: usize,
    phase: BinPhase,
}

struct Budget {
    fixed: u128,
    walker: u128,
    hops: usize,
    words: usize,
}

impl Budget {
    fn new(
        g: IntervalGeometry,
        m: &Model,
        derivatives: bool,
        hops: usize,
        windows: usize,
    ) -> Result<Self, String> {
        let n = g.n as u128;
        let ns = g.nsite as u128;
        let q = g.nqp as u128;
        let lanes = m.lanes() as u128;
        let sr = if derivatives {
            m.sr_dimension() as u128
        } else {
            0
        };
        let mut fixed = if m.backflow.is_empty() {
            8 * q * 4 * ns * ns * lanes
        } else {
            8
        };
        if m.restart_steps != 0 {
            fixed += super::restart::bytes(m.np, m.restart_steps)?;
            fixed += 8 * m.sr_dimension() as u128 * m.history_steps as u128;
        }
        if m.data.modpara.nsrcg == 0 {
            fixed += 8 * sr * sr;
        }
        // IntervalSampler: inverse, occupied plane and two inversion buffers,
        // plus two Pfaffians, status and validity flags per plane.
        let mut walker = q * (8 * lanes * (4 * n * n + 2) + 8);
        if n >= 128 && !m.complex {
            walker += 8 * q * (8 * n + 9);
        }
        if !m.rbm.is_empty() {
            // ResidentInterval::set_rbm keeps the index table, a separate
            // copy of the coefficients and at least one field per walker.
            fixed += 4 * m.rbm.len() as u128 + 8 * lanes * m.nrbm as u128;
            walker += 8 * lanes * m.nneuron.max(1) as u128;
        }
        if m.repair.enabled || m.repair.logging {
            fixed += 64;
            walker += if m.data.backflow.is_some() { 8 } else { 32 * q };
        }
        // Electron list, occupancy, lookup, projection counts, initialization
        // tape and scratch. Derivative rows and energy terms live alongside.
        walker += 4 * (n + 2 * ns + 2 * ns + g.nproj as u128 + (n + 2 * ns + 16) + (n + ns));
        // PhysCal reuses one sample buffer. Guided support rows span the
        // entire bin, with separate sampled logs and weights for one window.
        if !derivatives && m.data.modpara.lanczos_guide_eps > 0. {
            walker += 8 * (2 + 3 * windows as u128);
        }
        if !derivatives && m.data.modpara.lanczos_step == 2 {
            // H, H², H³ for this window and complex rows until the global shift.
            walker += 8 * 3 * (lanes + 2 * windows as u128);
            fixed += 8 * super::physcal::SECOND_OUTPUT as u128;
        }
        if !derivatives && m.data.modpara.lanczos_mode == 2 {
            // HG for each one-body and direct operator, four bin sums
            // per output and two one-body indices per factored operator.
            let greens = (m.data.green_one_terms.len() + m.data.green_two_terms.len()) as u128;
            let ex = m.data.green_two_ex_indices.len() as u128;
            walker += 8 * greens;
            fixed += 32 * (greens + ex) + 8 * ex;
        }
        if m.data.modpara.reweight == 1 {
            walker += 4 * q; // Detached per-plane mask.
            fixed += 8; // Wc.
            if !derivatives && m.data.modpara.lanczos_mode != 0 {
                fixed += 8;
                walker += 8 * (1 + (2 + lanes) * windows as u128);
            }
        }
        let samples = if derivatives { windows as u128 } else { 1 };
        walker += 8
            * (m.energies.len() as u128
                + samples * ((sr + 1) * lanes + u128::from(m.data.modpara.reweight == 1)));
        let words = if m.projected_path == 0 {
            5
        } else {
            projected_width(g, m.projected_path, m.fsz, m.spin_free)?
        };
        Ok(Self {
            fixed,
            walker,
            hops,
            words,
        })
    }

    fn include_cg(&mut self, layout: &super::cg::Layout) {
        let (fixed, walker) = layout.bytes();
        self.fixed += fixed;
        self.walker += walker;
    }

    fn per_walker(&self, count: usize) -> Result<u128, String> {
        let capacity = tape_hops(count, self.hops, self.words)?;
        Ok(self.walker + 4 * self.words as u128 * capacity as u128)
    }

    fn required(&self, count: usize, phase: BinPhase) -> Result<u128, String> {
        let mut bytes = self.fixed + count as u128 * self.per_walker(count)?;
        if let BinPhase::Combined(rank) = phase {
            // The detached state replicates the full tables, with only its
            // partition of walkers and no warmup or interval proposal tape.
            let local = BinPhase::Shard(rank).local(count);
            bytes += self.fixed + local as u128 * self.walker;
        }
        Ok(bytes)
    }

    fn check(
        &self,
        g: IntervalGeometry,
        free: usize,
        bin: Option<BinBudget<'_>>,
    ) -> Result<(), String> {
        let mut count = g.walkers;
        let required = self.required(count, bin.as_ref().map_or(BinPhase::Single, |b| b.phase))?;
        if required <= free as u128 {
            return Ok(());
        }
        if let Some(BinBudget {
            model,
            walkers,
            windows,
            phase,
        }) = bin
        {
            let samples = walkers.checked_mul(windows).ok_or("bin sample overflow")?;
            let best = largest_divisor(
                samples,
                walkers,
                model.data.modpara.nsplit_size == 2,
                |global, steps| {
                    let local = phase.local(global);
                    let candidate = Self::new(
                        IntervalGeometry {
                            walkers: local,
                            ..g
                        },
                        model,
                        false,
                        self.hops,
                        steps,
                    )?;
                    Ok(candidate.required(local, phase)? <= free as u128)
                },
            )?;
            return Err(format!("CUDA out of memory: {walkers} walkers ({count} local), {} electrons, QP planes={} require at least {required} bytes, {free} bytes free. Largest smaller --walkers divisor of NVMCSample={samples} within this device budget: {best} (additional workspaces excluded)", g.n,g.nqp));
        }
        let mut cost = self.per_walker(count)?;
        let available = (free as u128).saturating_sub(self.fixed);
        // Tape capacity per walker increases in steps as count decreases.
        // Total bytes can fall at a step, so a binary search would be wrong.
        // Each quotient excludes all larger counts at the current or higher cost.
        while count as u128 * cost > available {
            count = (available / cost) as usize;
            if count == 0 {
                break;
            }
            cost = self.per_walker(count)?;
        }
        Err(format!(
            "CUDA out of memory: {} walkers, {} electrons, QP planes={} require at least \
             {required} bytes, {free} bytes free. Largest smaller walker count within this \
             budget: {count} (additional workspaces excluded)",
            g.walkers, g.n, g.nqp
        ))
    }
}

// Only on OOM. Each divisor changes both proposal tape capacity and the
// number of windows retained by guided, second-step and reweighted bins.
fn largest_divisor(
    samples: usize,
    walkers: usize,
    split: bool,
    mut fits: impl FnMut(usize, usize) -> Result<bool, String>,
) -> Result<usize, String> {
    let mut best = 0;
    let minimum = 1 + usize::from(split);
    for d in 1..=samples.isqrt().min(walkers - 1) {
        if !samples.is_multiple_of(d) {
            continue;
        }
        for n in [d, samples / d] {
            let steps = samples / n;
            if n >= minimum
                && n > best
                && n < walkers
                && steps <= i32::MAX as usize
                && fits(n, steps)?
            {
                best = n;
            }
        }
    }
    Ok(best)
}

/// The resident path keeps a cuBLAS handle for the lifetime of each engine.
/// Charge it before measuring both the cold baseline and the walker budget.
pub(super) fn free_bytes<B: Engine + ?Sized>(backend: &mut B) -> Result<usize, String> {
    with_cuda_engine(backend, |cuda| {
        // SAFETY: opening this scope creates the cached handle. No work is queued.
        unsafe { enqueue_raw_exec(cuda, "mvmc.resident.memory", |_| Ok(())) }?;
        crate::device_free_bytes(cuda)
    })
    .ok_or("mvmc.resident.memory: CUDA execution session required")?
    .map_err(|e| e.to_string())
}

pub(super) fn preflight<B: Engine + ?Sized>(
    backend: &mut B,
    g: IntervalGeometry,
    m: &Model,
    run: Run,
    hops: usize,
    cg: Option<&super::cg::Layout>,
    windows: usize,
) -> Result<(), String> {
    let mut budget = Budget::new(g, m, run.derivatives(), hops, windows)?;
    if let Some(layout) = cg {
        budget.include_cg(layout);
    }
    let free = free_bytes(backend)?;
    let bin = match run {
        Run::Bin { walkers, phase } => Some(BinBudget {
            model: m,
            walkers,
            windows,
            phase,
        }),
        _ => None,
    };
    budget.check(g, free, bin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::{cuda_devices, CudaEngine, OptConfig, State};
    use std::path::Path;
    use tenferro_ext::raw_exec::raw_exec_counters;

    fn geometry(walkers: usize) -> IntervalGeometry {
        IntervalGeometry {
            walkers,
            n: 256,
            ne: 128,
            nsite: 256,
            nqp: 32,
            ngutz: 1,
            nproj: 3,
        }
    }

    #[test]
    fn only_live_split_workers_need_both_hop_entries() {
        let bin = |phase| Run::Bin { walkers: 8, phase };
        assert!(Run::Opt.derivatives());
        assert!(!Run::Opt.split_hops());
        assert!(!Run::Measurement.derivatives());
        assert!(!Run::Measurement.split_hops());
        assert!(!bin(BinPhase::Single).split_hops());
        for rank in 0..2 {
            let opt = Run::SplitOpt { rank };
            assert_eq!(opt.derivatives(), rank == 0);
            assert!(opt.split_hops());
            assert!(bin(BinPhase::Combined(rank)).split_hops());
            assert!(!bin(BinPhase::Shard(rank)).split_hops());
        }
    }

    #[test]
    fn memory_limit_matches_exhaustive_search_across_tape_steps() {
        let g = geometry(500);
        for hops in [0, 1, 256] {
            let budget = Budget {
                fixed: 100,
                walker: 65536,
                hops,
                words: 65541,
            };
            let required = |w: usize| budget.fixed + w as u128 * budget.per_walker(w).unwrap();
            let need = required(g.walkers) as usize;
            budget.check(g, need, None).unwrap();
            for free in [0, 100, 1 << 25, 1 << 26, need - 1] {
                if free >= need {
                    budget.check(g, free, None).unwrap();
                    continue;
                }
                let count = (1..g.walkers)
                    .rev()
                    .find(|&w| required(w) <= free as u128)
                    .unwrap_or(0);
                let error = budget.check(g, free, None).unwrap_err();
                assert!(error.contains(&format!("budget: {count} (")), "{error}");
                assert!(error.contains(&format!("{need} bytes, {free} bytes free")));
            }
        }
    }

    fn model(config: &OptConfig) -> Model {
        let input = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L128/namelist.def");
        Model::prepare(&input, config).unwrap()
    }

    #[test]
    fn memory_indexed_bins_recompute_windows_and_local_ownership() {
        let mut m = model(&OptConfig::default());
        m.data.modpara.lanczos_guide_eps = 0.125;
        let samples = 120;
        let walkers = 60;
        use BinPhase::*;
        for (split, phase) in [
            (1, Single),
            (2, Combined(0)),
            (2, Combined(1)),
            (2, Shard(0)),
            (2, Shard(1)),
        ] {
            m.data.modpara.nsplit_size = split;
            let local = |w: usize| match phase {
                Single | Combined(_) => w,
                Shard(0) => w / 2,
                _ => w.div_ceil(2),
            };
            let required = |w: usize| {
                let n = local(w);
                let budget = Budget::new(geometry(n), &m, false, 100_000, samples / w).unwrap();
                let mut total = budget.fixed + n as u128 * budget.per_walker(n).unwrap();
                if let Combined(rank) = phase {
                    let size = (w + rank) / 2;
                    let shard = Budget::new(geometry(size), &m, false, 0, samples / w).unwrap();
                    total += shard.fixed + size as u128 * shard.per_walker(size).unwrap();
                }
                total
            };
            let g = geometry(local(walkers));
            let budget = Budget::new(g, &m, false, 100_000, 2).unwrap();
            for cap in [2, 3, 5, 8, 15, 20, 24, 30] {
                for free in [required(cap) - 1, required(cap)] {
                    let expected = (split as usize..walkers)
                        .rev()
                        .find(|&n| samples % n == 0 && required(n) <= free)
                        .unwrap_or(0);
                    let error = budget
                        .check(
                            g,
                            free as usize,
                            Some(BinBudget {
                                model: &m,
                                walkers,
                                windows: 2,
                                phase,
                            }),
                        )
                        .unwrap_err();
                    assert!(
                        error.contains(&format!("device budget: {expected} (")),
                        "{error}"
                    );
                }
            }
        }
        assert_eq!(
            largest_divisor(24_000, 24_000, false, |n, _| Ok(n <= 2872)).unwrap(),
            2400
        );
    }

    #[test]
    fn memory_accounts_for_rbm_tables_weights_and_hidden_fields() {
        let mut m = model(&OptConfig::default());
        for complex in [false, true] {
            m.complex = complex;
            m.rbm.clear();
            let base = Budget::new(geometry(64), &m, false, 0, 1).unwrap();
            m.nrbm = 5;
            let bytes = if complex { 16 } else { 8 };
            for h in [0usize, 4097] {
                m.nneuron = h;
                m.rbm.resize(4 * m.ns + (2 + 2 * m.ns) * h, -1);
                let actual = Budget::new(geometry(64), &m, false, 0, 1).unwrap();
                assert_eq!(
                    actual.fixed - base.fixed,
                    4 * m.rbm.len() as u128 + 5 * bytes
                );
                assert_eq!(actual.walker - base.walker, bytes * h.max(1) as u128);
            }
        }
    }

    #[test]
    fn memory_accounts_for_complex_planes_and_real_delayed_updates() {
        let mut m = model(&OptConfig::default());
        let one = Budget::new(geometry(2000), &m, true, 256, 1).unwrap();
        let many = Budget::new(geometry(2000), &m, true, 256, 24).unwrap();
        assert_eq!(many.fixed, one.fixed);
        assert_eq!(
            many.walker - one.walker,
            23 * 8 * (m.sr_dimension() as u128 + 1)
        );
        let g = geometry(768);
        let real = Budget::new(g, &m, false, 0, 1).unwrap();
        assert!(real.walker >= 32 * 256 * 256 * 32);
        m.data.modpara.lanczos_guide_eps = 0.125;
        let guided = Budget::new(g, &m, false, 0, 8).unwrap();
        assert_eq!(guided.walker - real.walker, 8 * (2 + 3 * 8));
        m.data.modpara.lanczos_guide_eps = 0.;
        m.complex = true;
        let complex = Budget::new(g, &m, false, 0, 1).unwrap();
        assert_eq!(
            complex.walker - real.walker,
            32 * 8 * (4 * 256 * 256 + 2 - (8 * 256 + 9)) + 8
        );
        assert_eq!(complex.fixed - real.fixed, 8 * 32 * 512 * 512);
    }

    #[test]
    fn memory_cg_tracks_vectors_traces_windows_and_step_status() {
        let config = OptConfig {
            nsteps: 7,
            samples_per_walker: 3,
            ..Default::default()
        };
        for (complex, input_complex) in [(false, false), (true, true), (true, false)] {
            let mut m = if input_complex {
                Model::prepare(
                    &Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/fixtures/complex/hubbard_complex_L16/namelist.def"),
                    &config,
                )
                .unwrap()
            } else {
                model(&config)
            };
            m.data.modpara.nsrcg = 2;
            m.complex = complex;
            let lanes = if complex { 2u128 } else { 1 };
            let components = lanes * m.np as u128;
            for (max_iter, fallback) in [(0, false), (123, true)] {
                m.data.modpara.nsr_opt_cg_max_iter = max_iter;
                m.data.modpara.nsrcg_fallback = fallback;
                let limit = if max_iter > 0 {
                    123
                } else if input_complex {
                    components
                } else {
                    m.np as u128
                };
                let layout = super::super::cg::Layout::new(&m, &config).unwrap();
                let traces = if fallback { 2 } else { 1 };
                let g = geometry(64);
                let mut budget = Budget::new(g, &m, true, 0, 3).unwrap();
                let before = (budget.fixed, budget.walker);
                budget.include_cg(&layout);
                assert_eq!(
                    (budget.fixed - before.0, budget.walker - before.1),
                    (
                        60 * components + 96 + 8 * 7 + 8 * traces * (limit + 1),
                        8 * lanes * 3
                    )
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn memory_preflight_stops_before_walker_uploads() {
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let config = OptConfig {
            walkers: Some(500_000),
            nsteps: 1,
            ..Default::default()
        };
        for derivatives in [false, true] {
            let m = model(&config);
            let before = raw_exec_counters();
            let error = State::prepare_with_derivatives(&mut backend, m, &config, derivatives)
                .err()
                .unwrap();
            let traffic = raw_exec_counters() - before;
            assert!(
                error.contains("CUDA out of memory: 500000 walkers, 128 electrons"),
                "{error}"
            );
            assert!(error.contains("bytes free"));
            assert_eq!(
                (
                    traffic.upload_calls,
                    traffic.download_calls,
                    traffic.synchronizations
                ),
                (0, 0, 0)
            );
        }
    }
}
