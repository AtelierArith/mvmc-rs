//! Split stabilized GC using the canonical two-device DMA and fit channels.
use super::*;
use std::sync::mpsc;
use tenferro_ext::raw_exec::{raw_exec_counters, DeviceExchange, RawExec};
use tenferro_gpu::cuda::CudaDeviceId;

pub(super) enum Handoff {
    Root(mpsc::Sender<bool>),
    Peer(mpsc::Receiver<bool>),
}

pub(super) struct Rank {
    pub worker: Worker,
    pub handoff: Handoff,
}

impl Rank {
    // The final aggregate follows the live chain rows. Exclude it from
    // both the pilot all-gather and the final checkpoint gather.
    pub fn rows(
        &mut self,
        exec: &RawExec<'_, '_>,
        buffer: &DeviceBuffer,
        chains: usize,
        stride: usize,
        pilot: bool,
    ) -> tenferro_tensor::Result<()> {
        let cut = mvmc_core::parallel::partition_range(chains, 2, 1).start;
        self.worker.exchange_ranges(
            exec,
            buffer,
            0..if pilot { 8 * cut * stride } else { 8 },
            8 * cut * stride..8 * chains * stride,
        )
    }
}

impl GcLanczos {
    /// Evaluate stabilized bins with two matching CUDA devices.
    pub fn run_bins_two_gpu(
        &self,
        mut write: impl FnMut(i64, GcLanczosReport) -> Result<(), String>,
    ) -> Result<(), String> {
        let [root, peer] = crate::opt::matching_devices(0)?;
        let mut engine = CudaEngine::open(root).map_err(|e| e.to_string())?;
        for index in self.bins.indices() {
            let report = self
                .execute_pair(&mut engine, peer, Some(index), None)
                .map_err(|e| format!("GC stabilized bin {index}: {e}"))?;
            write(index, report)?;
        }
        Ok(())
    }

    pub(super) fn execute_pair(
        &self,
        engine: &mut CudaEngine,
        second: CudaDeviceId,
        index: Option<i64>,
        diag: Option<&mut Diagnostics>,
    ) -> Result<GcLanczosReport, String> {
        let [root, peer] = DeviceExchange::pair();
        let (tx, rx) = mpsc::channel();
        let (request, receive) = mpsc::channel();
        let trace = self.chains > 1 && diag.is_some();
        let metrics = std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some();
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                let mut engine = CudaEngine::open(second).map_err(|e| e.to_string())?;
                let mut debug = Diagnostics::default();
                let before = raw_exec_counters();
                let peer_report = self.execute_worker(
                    &mut engine,
                    index,
                    trace.then_some(&mut debug),
                    Some(Rank {
                        worker: Worker {
                            side: FitChannel::Peer(rx),
                            link: Some(peer),
                        },
                        handoff: Handoff::Peer(receive),
                    }),
                );
                if metrics {
                    eprintln!("GC stabilized peer {:?}", raw_exec_counters() - before);
                }
                peer_report
            });
            let before = raw_exec_counters();
            let report = self.execute_worker(
                engine,
                index,
                diag,
                Some(Rank {
                    worker: Worker {
                        side: FitChannel::Root(tx),
                        link: Some(root),
                    },
                    handoff: Handoff::Root(request),
                }),
            );
            if metrics {
                eprintln!("GC stabilized root {:?}", raw_exec_counters() - before);
            }
            let other = handle.join().map_err(|_| "GC stabilized peer panicked")?;
            let report = report?;
            other?;
            Ok(report.expect("root returns the bin report"))
        })
    }
}
