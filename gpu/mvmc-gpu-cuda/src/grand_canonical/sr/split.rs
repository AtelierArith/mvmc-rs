//! The peer advances its own RNG and walker replica, then sends its C
//! SplitLoop columns before either scaling or centering the observables.
use super::super::physcal::{split::pool, Chain};
use super::*;
use mvmc_core::state::VmcOptimizationState;
use sfmt19937::Sfmt19937Rng;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use tenferro_ext::raw_exec::{at8, raw_exec_counters, DeviceExchange};
use tenferro_gpu::cuda::CudaDeviceId;

type Bin = (Vec<f64>, f64);
type Links = [DeviceExchange; 2];

pub(super) struct Worker {
    pub sr: Dense,
    chain: Chain,
}

impl Worker {
    pub fn new(
        backend: &mut CudaEngine,
        plan: &Plan,
        data: &ExpertModeData,
        mut replay: Option<Sfmt19937Rng>,
    ) -> std::result::Result<Self, String> {
        let free =
            crate::device_free_bytes(backend).map_err(|e| format!("GC memory preflight: {e}"))?;
        with_kernel_exec(backend, "gc.sr.init", |exec| {
            let chain = plan.chain(exec, free, data, replay.as_mut())?;
            Ok(Self {
                sr: Dense::new(exec, data, plan.walkers)?,
                chain,
            })
        })
        .map_err(|e| e.to_string())
    }

    pub fn sample(
        &mut self,
        backend: &mut CudaEngine,
        plan: &Plan,
        data: &ExpertModeData,
        state: &VmcOptimizationState,
        step: usize,
        group: Option<(usize, Links)>,
    ) -> std::result::Result<Bin, String> {
        with_kernel_exec(backend, "gc.sr.sample", |exec| {
            let gather = group.map(|(rank, [proposal, rows])| {
                self.chain.group = Some((rank, proposal));
                (rank, rows)
            });
            let bin = plan.run_inner(
                exec,
                data,
                &state.slater_matrix.slater_elm,
                &mut self.chain,
                step != 0,
                Some(&self.sr),
                |_, _, _, _| Ok(()),
            )?;
            if let Some((rank, rows)) = gather {
                self.sr.gather(exec, rank, rows)?;
            }
            Ok(bin)
        })
        .map_err(|e| format!("GC sample step {step}: {}", crate::cuda_error(e)))
    }
}

impl Dense {
    pub(super) fn gather(
        &self,
        exec: &RawExec<'_, '_>,
        rank: usize,
        endpoint: DeviceExchange,
    ) -> Result<()> {
        let rows = mvmc_core::parallel::partition_range(self.samples, 2, 1);
        if rows.is_empty() {
            return Ok(());
        }
        let count = 1 + rows.len() * (2 * (self.dim + 1) + usize::from(self.weights.is_some()));
        let packet = exec.alloc_f64(count)?;
        let base = exec.ptr(&packet)?;
        let mut link = if rank == 0 {
            endpoint.bind(exec, 0..8, 8..8 * count)?
        } else {
            endpoint.bind(exec, 8..8 * count, 0..8)?
        };
        // The root sends one acknowledgement word. Stack real then
        // imaginary columns in the same order used by both SrProducts.
        let copy = || -> Result<()> {
            let mut offset = 1;
            let mut block = |buffer: &DeviceBuffer, start: usize, len: usize| -> Result<()> {
                let local = at8(exec.ptr(buffer)?, start);
                let packed = at8(base, offset);
                offset += len;
                let (dst, src) = if rank == 0 {
                    (local, packed)
                } else {
                    (packed, local)
                };
                // SAFETY: rows is a suffix of each samples-wide block.
                // Dense::dimension bounds both derivative stacks and the
                // packet has exactly two stacks plus optional weights.
                unsafe { exec.copy_device(dst, src, 8 * len) }
            };
            for lane in [0, self.samples] {
                let start = lane + rows.start;
                block(&self.derivatives, start * self.dim, rows.len() * self.dim)?;
                block(&self.energy, start, rows.len())?;
            }
            if let Some((weights, _)) = &self.weights {
                block(weights, rows.start, rows.len())?;
            }
            debug_assert_eq!(offset, count);
            Ok(())
        };
        if rank == 1 {
            copy()?;
        } else {
            // SAFETY: the first word belongs to the root.
            unsafe {
                exec.zero_bytes(base, 8)?;
            }
        }
        link.exchange(&packet)?;
        if rank == 0 {
            copy()?;
        }
        link.finish()
    }
}

struct Request {
    links: Links,
    parameters: Option<Vec<Complex64>>,
}

pub(super) struct Peer {
    send: SyncSender<Request>,
    results: Receiver<Bin>,
    pub parameters: Option<Vec<Complex64>>,
}

impl Peer {
    pub fn start(&mut self) -> std::result::Result<Links, String> {
        let [a, b] = DeviceExchange::pair();
        let [c, d] = DeviceExchange::pair();
        self.send
            .send(Request {
                links: [b, d],
                parameters: self.parameters.take(),
            })
            .map_err(|_| "GC SR peer unavailable")?;
        Ok([a, c])
    }

    pub fn finish(
        &self,
        backend: &mut CudaEngine,
        sr: &Dense,
        local: Bin,
    ) -> std::result::Result<Bin, String> {
        let bin = pool(local, self.results.recv().map_err(|_| "GC SR peer failed")?)?;
        sr.center(backend, bin.1)?;
        Ok(bin)
    }
}

impl Dense {
    pub(super) fn center(
        &self,
        backend: &mut CudaEngine,
        weight: f64,
    ) -> std::result::Result<(), String> {
        with_kernel_exec(backend, "gc.sr.center", |exec| {
            // Both run_inner calls already checked their device status.
            let ok = exec.alloc_bytes(4)?;
            // SAFETY: zero the single i32 status word.
            unsafe {
                exec.zero_bytes(exec.ptr(&ok)?, 4)?;
            }
            if let Some((_, total)) = &self.weights {
                // SAFETY: total holds one f64 and the pooled sum is positive.
                unsafe {
                    exec.upload(exec.ptr(total)?, &[weight])?;
                }
            }
            self.means(exec, &ok)
        })
        .map_err(|e| e.to_string())
    }
}

pub(super) fn with_peer(
    device: CudaDeviceId,
    plan: &Plan,
    mut data: ExpertModeData,
    replay: Option<Sfmt19937Rng>,
    root: impl FnOnce(Peer) -> std::result::Result<GcSrStep, String>,
) -> std::result::Result<GcSrStep, String> {
    std::thread::scope(|scope| {
        let (send, requests) = sync_channel::<Request>(0);
        let (reply, results) = sync_channel(0);
        let thread = scope.spawn(move || -> std::result::Result<(), String> {
            let mut backend = CudaEngine::open(device).map_err(|e| e.to_string())?;
            let mut state = plan.initial_state(&mut data);
            let mut worker = Worker::new(&mut backend, plan, &data, replay)?;
            for (step, req) in requests.into_iter().enumerate() {
                if let Some(params) = req.parameters {
                    mvmc_core::unpack_parameters(&mut data, &params).map_err(|e| e.to_string())?;
                    refresh(&mut data, &mut state);
                }
                let before = raw_exec_counters();
                let bin = worker.sample(
                    &mut backend,
                    plan,
                    &data,
                    &state,
                    step,
                    Some((1, req.links)),
                )?;
                if std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
                    eprintln!(
                        "GC SR step={step} rank=1 total={:?}",
                        raw_exec_counters() - before
                    );
                }
                if reply.send(bin).is_err() {
                    break;
                }
            }
            Ok(())
        });
        // The root owns both channel ends until it returns. Dropping them
        // also releases a peer waiting for the next parameter vector.
        let result = root(Peer {
            send,
            results,
            parameters: None,
        });
        crate::split_result(result, thread.join(), "GC SR peer panicked")
    })
}
