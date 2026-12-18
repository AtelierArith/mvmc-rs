//! Two-device fixed-particle PhysCal (#1242). Each rank owns a contiguous
//! range of proposal planes. The ranks keep identical walker labels, weights
//! and random streams. Only the owning rank's inverse is current between
//! rebuilds. Measurement must therefore use a separate full-plane shard.
use super::*;
#[cfg(all(test, feature = "two-gpu-tests"))]
use crate::opt::partition::sample;
use mvmc_core::parallel::partition_range;
use std::{ops::Range, sync::mpsc::sync_channel};
use tenferro_ext::raw_exec::DeviceExchange;

#[cfg(all(test, feature = "two-gpu-tests"))]
mod backflow;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod bf_pl_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod bf_pl_reject;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod bf_pl_tape;
#[cfg(all(test, feature = "two-gpu-tests"))]
pub(in crate::opt) mod bf_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod corrected_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod dh;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod filtered;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod fsz;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod fsz_complex;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod fsz_pl_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod fsz_pl_reject;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod fsz_pl_tape;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod guide_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod guide_tape;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod local;
mod measure;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod one_spin;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod pl_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod projected;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod second_c;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod second_records;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod second_tape;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod tape_tests;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod tests;

fn validate(model: &Model, config: &OptConfig) -> Result<usize, String> {
    State::checked_geometry(model, config)?;
    let walkers = partition::validate(model, config)?;
    if model.data.modpara.lanczos_mode != 0
        && walkers
            .checked_mul(config.nsteps)
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("GPU Lanczos sample capacity exceeded".into());
    }
    Ok(walkers)
}

pub(super) fn run(
    model: Model,
    config: OptConfig,
    bins: usize,
    output: &Path,
    binary: bool,
) -> Result<usize, String> {
    let walkers = validate(&model, &config)?;
    if bins == 0 {
        return Ok(0);
    }
    let [root_device, peer_device] = partition::devices(&config)?;
    // The channels carry a fresh stream link and one compact measurement
    // per bin. Disconnecting either channel also unblocks a failed peer.
    let (send_link, receive_link) = sync_channel(0);
    let (send_result, receive_result) = sync_channel(0);
    let peer_config = config.clone();
    let peer_model = model.clone();

    std::thread::scope(|scope| {
        let peer = scope.spawn(move || -> Result<(), String> {
            let mut engine = CudaEngine::open(peer_device).map_err(|e| e.to_string())?;
            let mut worker = Worker::new(&mut engine, peer_model, &peer_config, 1, walkers)?;
            for bin in 0..bins {
                // The root can stop after a global support or alpha failure.
                // Channel closure cancels later bins without a second error.
                let Ok(endpoint) = receive_link.recv() else {
                    return Ok(());
                };
                let values = worker.bin(&mut engine, endpoint, bin)?;
                send_result
                    .send(values)
                    .map_err(|_| "root stopped during bin")?;
            }
            Ok(())
        });
        let root = (move || -> Result<(), String> {
            let mut engine = CudaEngine::open(root_device).map_err(|e| e.to_string())?;
            let mut worker = Worker::new(&mut engine, model, &config, 0, walkers)?;
            for bin in 0..bins {
                let [local, remote] = DeviceExchange::pair();
                send_link
                    .send(remote)
                    .map_err(|_| "peer stopped before bin")?;
                let mut values = worker.bin(&mut engine, local, bin)?;
                let other = receive_result
                    .recv()
                    .map_err(|_| "peer stopped during bin")?;
                worker.shard.combine(&mut values, &other)?;
                worker
                    .shard
                    .write(&worker.live, &values, bin, output, binary)?;
            }
            Ok(())
        })();
        let other = peer.join().map_err(|_| "CUDA peer worker panicked")?;
        match (root, other) {
            (Err(a), Err(b)) => Err(format!("NSplitSize=2 root: {a}, peer: {b}")),
            (Err(e), _) | (_, Err(e)) => Err(e),
            _ => Ok(bins),
        }
    })
}

struct Worker {
    live: State,
    shard: measure::Shard,
    owned: Range<usize>,
    packet: DeviceBuffer,
}

impl Worker {
    fn new(
        engine: &mut CudaEngine,
        model: Model,
        config: &OptConfig,
        rank: usize,
        walkers: usize,
    ) -> Result<Self, String> {
        let owned = if model.nq == 1 {
            0..1
        } else {
            partition_range(model.nq, 2, rank)
        };
        let mut live = State::prepare_with_derivatives(engine, model, config, false)?;
        live.resident.delayed_updates = false;
        live.initialize(engine)?;
        let packet = with_raw_exec(engine, "split.packet", |exec| {
            let planes = if live.model.nq == 1 { 0 } else { live.model.nq };
            exec.alloc_f64(planes * walkers * live.model.lanes())
        })
        .map_err(|e| e.to_string())?;
        let shard = measure::Shard::prepare(engine, live.model.clone(), config, rank, walkers)?;
        Ok(Self {
            live,
            shard,
            owned,
            packet,
        })
    }

    fn bin(
        &mut self,
        engine: &mut CudaEngine,
        endpoint: DeviceExchange,
        bin: usize,
    ) -> Result<Vec<f64>, String> {
        self.bin_with_tape(engine, endpoint, bin, None)
    }

    fn bin_with_tape(
        &mut self,
        engine: &mut CudaEngine,
        endpoint: DeviceExchange,
        bin: usize,
        mut supplied: Option<&[u32]>,
    ) -> Result<Vec<f64>, String> {
        use tenferro_ext::raw_exec::raw_exec_counters;
        let before = raw_exec_counters();
        let (values, metrics) = with_raw_exec(engine, "mvmc.physcal.split", |exec| {
            let mut link =
                partition::bind(exec, &self.live.resident, endpoint, self.owned.clone())?;
            for window in 0..self.live.steps {
                let warmup = if bin == 0 && window == 0 {
                    self.live.warmup
                } else {
                    0
                };
                partition::advance(
                    exec,
                    &mut self.live.resident,
                    &mut link,
                    self.owned.clone(),
                    &self.packet,
                    [warmup, self.live.interval],
                    &mut supplied,
                )?;
                self.shard.enqueue(exec, &self.live, window)?;
            }
            let metrics = link.metrics();
            self.shard
                .pool_support(exec, link.finish_into_endpoint()?)?;
            Ok((self.shard.download(exec)?, metrics))
        })
        .map_err(|e| format!("PhysCal split bin {bin}: {e}"))?;
        if std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
            eprintln!(
                "split bin={bin} qp={:?} {metrics:?} total={:?}",
                self.owned,
                raw_exec_counters() - before
            );
        }
        Ok(values)
    }
}

#[cfg(all(test, feature = "two-gpu-tests"))]
pub(super) mod windows;
