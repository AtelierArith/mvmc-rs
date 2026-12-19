//! Two-device canonical endpoint evaluation. Shard by occupation so every
//! projection sum keeps its exact term order and absolute error recurrence.
use super::*;
use tenferro_ext::raw_exec::{DeviceBuffer, DeviceExchange, RawExec, RawModule};
use tenferro_gpu::cuda::CudaDeviceId;

use num_complex::Complex64;
use std::sync::mpsc;

pub(crate) enum FitChannel {
    Root(mpsc::Sender<Vec<Complex64>>),
    Peer(mpsc::Receiver<Vec<Complex64>>),
}

pub(crate) struct Worker {
    pub side: FitChannel,
    pub link: Option<DeviceExchange>,
}

impl Worker {
    pub fn is_peer(&self) -> bool {
        matches!(self.side, FitChannel::Peer(_))
    }

    // Keep chain rows in global order. Only pilots need both halves on both
    // devices. The other phases gather at the root for ordered reduction.
    pub fn exchange(
        &mut self,
        exec: &RawExec<'_, '_>,
        buffer: &DeviceBuffer,
        pilot: bool,
        chains: usize,
    ) -> tenferro_tensor::Result<()> {
        let cut = mvmc_core::parallel::partition_range(chains, 2, 1).start;
        let high = cut * (buffer.byte_len() / chains)..buffer.byte_len();
        let low = 0..if pilot { high.start } else { 8 };
        self.exchange_ranges(exec, buffer, low, high)
    }

    // In one-chain replay each GPU already holds the full trajectory. Only
    // the peer's upper jackknife blocks are needed for the final energies.
    pub fn energies(
        &mut self,
        exec: &RawExec<'_, '_>,
        buffer: &DeviceBuffer,
        blocks: usize,
    ) -> tenferro_tensor::Result<()> {
        let upper = mvmc_core::parallel::partition_range(blocks, 2, 1);
        let energy = |i| 8 * (4 + 2 * i);
        self.exchange_ranges(exec, buffer, 0..8, energy(upper.start)..energy(upper.end))
    }

    pub(crate) fn exchange_ranges(
        &mut self,
        exec: &RawExec<'_, '_>,
        buffer: &DeviceBuffer,
        low: std::ops::Range<usize>,
        high: std::ops::Range<usize>,
    ) -> tenferro_tensor::Result<()> {
        let (send, recv) = if self.is_peer() {
            (high, low)
        } else {
            (low, high)
        };
        let mut bound = self.link.take().unwrap().bind(exec, send, recv)?;
        bound.exchange(buffer)?;
        if std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
            eprintln!(
                "stabilized streamed peer={} {:?}",
                self.is_peer(),
                bound.metrics()
            );
        }
        self.link = Some(bound.finish_into_endpoint()?);
        Ok(())
    }
}

impl CanonicalLanczos {
    /// Run all indexed bins with two matching visible GPUs and one fit per bin.
    pub fn run_bins_two_gpu(
        &self,
        mut write: impl FnMut(i64, CanonicalReport) -> Result<(), String>,
    ) -> Result<(), String> {
        let [first, second] = crate::opt::matching_devices(0)?;
        let mut engine = CudaEngine::open(first).map_err(|e| e.to_string())?;
        for index in self.bins.indices() {
            let report = self
                .execute_pair(&mut engine, second, Some(index), None)
                .map_err(|e| format!("stabilized bin {index}: {e}"))?;
            write(index, report)?;
        }
        Ok(())
    }

    pub(crate) fn execute_pair(
        &self,
        engine: &mut CudaEngine,
        second: CudaDeviceId,
        index: Option<i64>,
        diagnostics: Option<&mut Diagnostics>,
    ) -> Result<CanonicalReport, String> {
        if !self.streamed && self.keys < 2 {
            return Err(
                "two-device canonical Lanczos requires at least two occupation keys".into(),
            );
        }
        let trace = diagnostics.is_some() && self.chains > 1;
        let (tx, rx) = mpsc::channel();
        let [root, peer] = DeviceExchange::pair();
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let mut engine = CudaEngine::open(second).map_err(|e| e.to_string())?;
                if self.streamed {
                    let mut diag = Diagnostics::default();
                    return self
                        .execute_worker(
                            &mut engine,
                            index,
                            trace.then_some(&mut diag),
                            Some(Worker {
                                side: FitChannel::Peer(rx),
                                link: Some(peer),
                            }),
                        )
                        .map(|_| ());
                }
                let (source, _) = canonical_kernel(self.ns);
                with_raw_exec(&mut engine, "stabilized.peer", |exec| {
                    let module = crate::load_module(exec, &source, KERNELS)?;
                    // SAFETY: self lives through the synchronizing raw scope.
                    let model = unsafe { exec.upload_f64(&self.packed)? };
                    let powers = exec.alloc_f64(self.keys * 16)?;
                    self.build_table(exec, &module, &model, &powers, Some((1, peer)))
                })
                .map_err(crate::cuda_error)
            });
            let result = self.execute_worker(
                engine,
                index,
                diagnostics,
                Some(Worker {
                    side: FitChannel::Root(tx),
                    link: Some(root),
                }),
            );
            crate::split_result(result, worker.join(), "stabilized peer panicked")
                .map(Option::unwrap)
        })
    }

    pub(super) fn build_table(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule<'_>,
        model: &DeviceBuffer,
        powers: &DeviceBuffer,
        split: Option<(usize, DeviceExchange)>,
    ) -> tenferro_tensor::Result<()> {
        let range = split.as_ref().map_or(0..self.keys, |(rank, _)| {
            mvmc_core::parallel::partition_range(self.keys, 2, *rank)
        });
        // SAFETY: one warp writes four bounded values in each assigned
        // key. The model stores the masks directly after the inverse map.
        unsafe {
            exec.launch(
                module.function("stabilized_base")?,
                (range.len() as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(exec.ptr(model)?),
                    Arg::I(self.nq),
                    Arg::I(self.ns),
                    Arg::I(self.stride),
                    Arg::I(self.spin.into()),
                    Arg::P(exec.ptr(model)? + 8 * (self.index_offset + (1 << self.ns)) as u64),
                    Arg::P(exec.ptr(powers)?),
                    Arg::I(range.start as i32),
                ],
            )?;
        }
        if let Some((rank, endpoint)) = split {
            // Only the root needs a complete table. Return one initialized
            // scalar for the reverse leg of the duplex exchange.
            let high = mvmc_core::parallel::partition_range(self.keys, 2, 1);
            let rows = high.start * 128..high.end * 128;
            let (send, receive) = if rank == 0 {
                (0..8, rows)
            } else {
                (rows, 0..8)
            };
            let mut link = endpoint.bind(exec, send, receive)?;
            link.exchange(powers)?;
            if std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
                eprintln!("stabilized rank={rank} {:?}", link.metrics());
            }
            link.finish()?;
        }
        Ok(())
    }
}
