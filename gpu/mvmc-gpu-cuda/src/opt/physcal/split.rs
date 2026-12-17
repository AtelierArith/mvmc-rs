//! Two-device fixed-particle PhysCal (#1242). Each rank owns a contiguous
//! range of proposal planes. The ranks keep identical walker labels, weights
//! and random streams. Only the owning rank's inverse is current between
//! rebuilds. Measurement must therefore use a separate full-plane shard.
use super::*;
use mvmc_core::parallel::partition_range;
use std::{ops::Range, sync::mpsc::sync_channel};
use tenferro_ext::raw_exec::{DeviceExchange, ExchangeMetrics};

mod measure;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod tape_tests;
#[cfg(all(test, feature = "two-gpu-tests"))]
mod tests;

fn validate(model: &Model, config: &OptConfig) -> Result<usize, String> {
    let (walkers, _, _) = State::sampling_lengths(model, config)?;
    let p = &model.data.modpara;
    if config.nsteps != 1 || walkers < 2 || model.nq < 2 {
        return Err(
            "NSplitSize=2 requires at least two QP planes and --walkers=NVMCSample >= 2".into(),
        );
    }
    if model.complex
        || model.fsz
        || model.nopt != 0
        || model.nrbm != 0
        || model.n2 + model.n4 != 0
        || model.localspins.contains(&1)
        || model.weighted_moves != 0
        || !matches!(p.nex_update_path, 0 | 1)
        || p.lanczos_mode != 0
        || p.reweight != 0
        || !model.data.twist.is_empty()
        || model.repair.enabled
        || model.repair.logging
    {
        return Err("NSplitSize=2 supports ordinary real normal-orbital --c-bins with path 0 or 1, without local spins, update weights, OptTrans, DH, RBM, Twist or reweighting".into());
    }
    walkers
        .checked_mul(model.nq)
        .and_then(|v| v.checked_mul(8))
        .ok_or("NSplitSize=2 projection exchange size overflow")?;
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
    let devices = cuda_devices().map_err(|e| e.to_string())?;
    let devices = devices
        .get(config.device..)
        .and_then(|s| s.get(..2))
        .ok_or("NSplitSize=2 requires two visible CUDA devices")?;
    if devices[0].uuid() == devices[1].uuid()
        || devices[0].compute_capability() != devices[1].compute_capability()
    {
        return Err(
            "NSplitSize=2 requires distinct CUDA devices of the same compute capability".into(),
        );
    }
    // The channels carry a fresh stream link and one compact measurement
    // per bin. Disconnecting either channel also unblocks a failed peer.
    let (send_link, receive_link) = sync_channel(0);
    let (send_result, receive_result) = sync_channel(0);
    let peer_config = config.clone();
    let peer_model = model.clone();
    let peer_device = devices[1].id();
    std::thread::scope(|scope| {
        let peer = scope.spawn(move || -> Result<(), String> {
            let mut engine = CudaEngine::open(peer_device).map_err(|e| e.to_string())?;
            let mut worker = Worker::new(&mut engine, peer_model, &peer_config, 1, walkers)?;
            for bin in 0..bins {
                let endpoint = receive_link.recv().map_err(|_| "root stopped before bin")?;
                let values = worker.bin(&mut engine, endpoint, bin)?;
                send_result
                    .send(values)
                    .map_err(|_| "root stopped during bin")?;
            }
            Ok(())
        });
        let root = (move || -> Result<(), String> {
            let mut engine = CudaEngine::open(devices[0].id()).map_err(|e| e.to_string())?;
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
        let owned = partition_range(model.nq, 2, rank);
        let mut live = State::prepare_with_derivatives(engine, model, config, false)?;
        live.resident.delayed_updates = false;
        live.initialize(engine)?;
        let packet = with_raw_exec(engine, "split.packet", |exec| {
            exec.alloc_f64(live.model.nq * walkers)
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
        use tenferro_ext::raw_exec::raw_exec_counters;
        let before = raw_exec_counters();
        let (values, metrics) = with_raw_exec(engine, "mvmc.physcal.split", |exec| {
            let lengths = [
                if bin == 0 { self.live.warmup } else { 0 },
                self.live.interval,
            ];
            let metrics = sample(
                exec,
                &mut self.live.resident,
                endpoint,
                self.owned.clone(),
                &self.packet,
                lengths,
                None,
            )?;
            // Match the refresh boundary of ordinary resident PhysCal. All
            // ranks rebuild all planes on the same positions at this point.
            let m = &self.live.model;
            if m.nj != m.ncharge || m.data.modpara.nsp_gauss_leg > 1 {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                self.live.rebuild_all(exec, &module)?;
            }
            self.shard.enqueue(exec, &self.live)?;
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

fn sample(
    exec: &RawExec<'_, '_>,
    live: &mut ResidentInterval,
    endpoint: DeviceExchange,
    owned: Range<usize>,
    packet: &DeviceBuffer,
    lengths: [usize; 2],
    supplied: Option<&[u32]>,
) -> tenferro_tensor::Result<ExchangeMetrics> {
    let g = live.sampler.geom;
    let other = if owned.start == 0 {
        owned.end..g.nqp
    } else {
        0..owned.start
    };
    let bytes = |q: Range<usize>| q.start * g.walkers * 8..q.end * g.walkers * 8;
    let mut link = endpoint.bind(exec, bytes(owned.clone()), bytes(other))?;
    let mut words = supplied;
    for hops in lengths {
        if hops == 0 {
            live.enqueue_random(exec, 0)?;
            continue;
        }
        let mut done = 0;
        while done < hops {
            let chunk = (hops - done).min(live.split_tape_capacity());
            let input = words.map(|all| {
                let (head, tail) = all.split_at(5 * g.walkers * chunk);
                words = Some(tail);
                head
            });
            live.fill_split_tape(exec, chunk, input)?;
            for offset in 0..chunk {
                live.enqueue_split_hop(
                    exec,
                    offset,
                    owned.clone(),
                    packet,
                    false,
                    done + offset == 0,
                )?;
                link.exchange(packet)?;
                live.enqueue_split_hop(exec, offset, owned.clone(), packet, true, false)?;
            }
            done += chunk;
        }
    }
    let metrics = link.metrics();
    link.finish()?;
    Ok(metrics)
}
