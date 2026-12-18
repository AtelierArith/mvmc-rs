//! Two-device direct Opt. Each sampler owns a plane range. Each observation
//! shard instead owns a walker range. Only the root owns the global SR solve.
use super::*;
use mvmc_core::parallel::partition_range;
use tenferro_ext::raw_exec::{raw_exec_counters, DeviceExchange, ExchangeMetrics};
use tenferro_tensor::Result as TensorResult;

mod broadcast;
mod measure;

/// Mirror the RBM block after the post-gauge parameter vector arrives
/// on the peer or a detached observation state (C RBM = Para + NProj).
fn refresh_rbm_weights(exec: &RawExec<'_, '_>, state: &State) -> TensorResult<()> {
    let Some(rbm) = &state.resident.rbm else {
        return Ok(());
    };
    let params = &state.buffers.parameters;
    let lanes = state.model.lanes();
    let offset = state.model.nproj * lanes;
    let bytes = rbm.weights.byte_len();
    if state.model.nproj + state.model.nrbm > state.model.np
        || bytes != state.model.nrbm * lanes * size_of::<f64>()
        || params.byte_len() != state.model.np * lanes * size_of::<f64>()
    {
        return Err(gpu_error("split Opt RBM parameter layout mismatch"));
    }
    // SAFETY: the checked coefficient block fits both buffers and
    // its full-vector copy precedes this operation on the same stream.
    unsafe {
        exec.copy_device(
            exec.ptr(&rbm.weights)?,
            tenferro_ext::raw_exec::at8(exec.ptr(params)?, offset),
            bytes,
        )
    }
}

struct Links {
    sampling: DeviceExchange,
    observations: DeviceExchange,
    parameters: DeviceExchange,
}

impl Links {
    fn pair() -> [Self; 2] {
        let [a, b] = DeviceExchange::pair();
        let [c, d] = DeviceExchange::pair();
        let [e, f] = DeviceExchange::pair();
        [
            Self {
                sampling: a,
                observations: c,
                parameters: e,
            },
            Self {
                sampling: b,
                observations: d,
                parameters: f,
            },
        ]
    }
}

pub(super) fn run(model: Model, config: OptConfig) -> Result<OptResult, String> {
    if model.data.backflow.is_some() {
        return Err("NSplitSize=2 Opt does not support BackFlow".into());
    }
    let walkers = partition::validate(&model, &config)?;
    let p = &model.data.modpara;
    if p.vmc_calc_mode != 0 || p.nsrcg != 0 || config.nsteps == 0 {
        return Err("NSplitSize=2 Opt requires NVMCCalMode=0, NSRCG=0, and positive steps".into());
    }
    State::checked_geometry(&model, &config)?;
    let [root_id, peer_id] = partition::devices(&config)?;
    let mut replica = model.clone();
    replica.restart_steps = 0;
    let (send, receive) = std::sync::mpsc::sync_channel(0);
    std::thread::scope(|scope| {
        let cfg = &config;
        let peer = scope.spawn(move || -> Result<(), String> {
            let mut engine = CudaEngine::open(peer_id).map_err(|e| e.to_string())?;
            let mut worker = Worker::new(&mut engine, replica, cfg, 1, walkers)?;
            for step in 0..cfg.nsteps {
                let links = receive.recv().map_err(|_| "root stopped before Opt step")?;
                worker
                    .step(&mut engine, links, step)
                    .map_err(|e| format!("peer step {step}: {e}"))?;
            }
            // A failed final refresh has no next gather to notify the root.
            with_raw_exec(&mut engine, "mvmc.opt.split.status", |exec| {
                let mut status = [0i32];
                // SAFETY: the sampler owns a single sticky device status word.
                unsafe {
                    exec.download(&mut status, exec.ptr(&worker.live.resident.error)?)?;
                }
                if let Some(failure) = ResidentFailure::from_status(status[0]) {
                    return Err(gpu_error(format!("GPU Opt peer failed: {failure}")));
                }
                Ok(())
            })
            .map_err(|e| e.to_string())
        });
        // Move the sender inside the closure so every failure disconnects the
        // peer before joining it, including during setup and between steps.
        let root = (move || -> Result<OptResult, String> {
            let mut engine = CudaEngine::open(root_id).map_err(|e| e.to_string())?;
            let mut worker = Worker::new(&mut engine, model, cfg, 0, walkers)?;
            for step in 0..cfg.nsteps {
                let [local, remote] = Links::pair();
                send.send(remote)
                    .map_err(|_| "peer stopped before Opt step")?;
                worker
                    .step(&mut engine, local, step)
                    .map_err(|e| format!("root step {step}: {e}"))?;
            }
            worker.live.result(&mut engine)
        })();
        match (root, peer.join().map_err(|_| "CUDA Opt peer panicked")?) {
            (Err(a), Err(b)) => Err(format!("NSplitSize=2 root: {a}, peer: {b}")),
            (Err(e), _) | (_, Err(e)) => Err(e),
            (Ok(result), Ok(())) => Ok(result),
        }
    })
}

struct Worker {
    live: State,
    shard: measure::Shard,
    packet: DeviceBuffer,
    broadcast: broadcast::Broadcast,
    rank: usize,
    windows: usize,
}

impl Worker {
    fn new(
        engine: &mut CudaEngine,
        model: Model,
        config: &OptConfig,
        rank: usize,
        walkers: usize,
    ) -> Result<Self, String> {
        // Only the root retains the full step's derivative and energy columns.
        let mut local = config.clone();
        if rank != 0 {
            local.samples_per_walker = 1;
        }
        let mut live = State::prepare_with_derivatives(engine, model, &local, rank == 0)?;
        live.resident.delayed_updates = false;
        live.initialize(engine)?;
        let packet = with_raw_exec(engine, "mvmc.opt.split.packet", |exec| {
            exec.alloc_f64(live.model.nq * walkers * live.model.lanes())
        })
        .map_err(|e| e.to_string())?;
        let shard = measure::Shard::prepare(engine, live.model.clone(), config, rank, walkers)?;
        let broadcast = broadcast::Broadcast::prepare(engine, &live, rank)?;
        Ok(Self {
            live,
            shard,
            packet,
            broadcast,
            rank,
            windows: config.samples_per_walker,
        })
    }

    fn observe(
        &mut self,
        engine: &mut CudaEngine,
        sampling: DeviceExchange,
        observations: DeviceExchange,
        step: usize,
        mut supplied: Option<&[u32]>,
    ) -> TensorResult<(ExchangeMetrics, ExchangeMetrics)> {
        with_raw_exec(engine, "mvmc.opt.split.observe", |exec| {
            let live = &mut self.live;
            let owned = partition_range(live.model.nq, 2, self.rank);
            let mut proposals = partition::bind(exec, &live.resident, sampling, owned.clone())?;
            let mut columns = self.shard.bind(exec, observations)?;
            let walkers = live.resident.sampler.geom.walkers;
            for window in 0..self.windows {
                let warmup = if step == 0 && window == 0 {
                    live.warmup
                } else {
                    0
                };
                partition::advance(
                    exec,
                    &mut live.resident,
                    &mut proposals,
                    owned.clone(),
                    &self.packet,
                    [warmup, live.interval],
                    &mut supplied,
                )?;
                self.shard
                    .gather(exec, live, &mut columns, window * walkers)?;
            }
            let traffic = (proposals.metrics(), columns.metrics());
            proposals.finish()?;
            columns.finish()?;
            if self.rank == 0 {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                // All windows and both ranks now share one physical sample order.
                live.finish_all_weights(exec, &module, true)?;
                live.capture_energy(exec, &module, step)?;
                live.direct_means(exec, &module)?;
            }
            Ok(traffic)
        })
    }

    fn update(
        &self,
        engine: &mut CudaEngine,
        parameters: DeviceExchange,
        step: usize,
    ) -> TensorResult<ExchangeMetrics> {
        with_raw_exec(engine, "mvmc.opt.split.update", |exec| {
            if self.rank == 0 {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                self.live.finish_direct(exec, &module, step)?;
            }
            self.broadcast.send(exec, &self.live, parameters)
        })
    }

    fn step(&mut self, engine: &mut CudaEngine, links: Links, step: usize) -> TensorResult<()> {
        let before = raw_exec_counters();
        let (proposals, columns) =
            self.observe(engine, links.sampling, links.observations, step, None)?;
        if self.rank == 0 {
            self.live.tensor_products(engine)?;
        }
        let parameters = self.update(engine, links.parameters, step)?;
        if std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some() {
            eprintln!("split Opt rank={} step={step} sampling={proposals:?} gather={columns:?} broadcast={parameters:?} total={:?}",self.rank,raw_exec_counters()-before);
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "two-gpu-tests"))]
mod tests;

#[cfg(all(test, feature = "two-gpu-tests"))]
mod stages;

#[cfg(all(test, feature = "two-gpu-tests"))]
mod weighted;
