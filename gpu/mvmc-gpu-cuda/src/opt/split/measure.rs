//! C VMCMainCal evaluates a contiguous range of saved samples with all QPs.
//! Gather raw O and E in sample order so the root can use its usual tenferro
//! contractions and one global normalization, including for uneven ranges.
use super::*;
use mvmc_core::parallel::partition_range;
use tenferro_ext::raw_exec::{at, at8, DevPtr, ExchangeLink};

pub(super) struct Shard {
    state: State,
    rank: usize,
    walkers: usize,
    first: usize,
    packet: DeviceBuffer,
}

impl Shard {
    pub(super) fn prepare(
        engine: &mut CudaEngine,
        mut model: Model,
        config: &OptConfig,
        rank: usize,
        walkers: usize,
    ) -> Result<Self, String> {
        if rank >= 2 || walkers < 2 {
            return Err("split Opt requires two nonempty sample ranges".into());
        }
        let range = partition_range(walkers, 2, rank);
        let local = OptConfig {
            walkers: Some(range.len()),
            nsteps: 1,
            samples_per_walker: 1,
            warmup: Some(0),
            interval: Some(0),
            ..config.clone()
        };
        // Only the root live state solves SR and records restart windows.
        // Allocate just the O columns in addition to the observation buffers,
        // avoiding a second square Gram matrix and Cholesky workspace.
        model.restart_steps = 0;
        let mut state = State::prepare_with_derivatives(engine, model, &local, false)?;
        let width = state.model.sr_dimension();
        let lanes = state.model.lanes();
        let peer_rows = partition_range(walkers, 2, 1).len();
        // Two i32 statuses followed by FP64 O1, E1 and optional filtered weights.
        // The root sends only its status. Its samples stay on the device.
        let bytes = (lanes * (width + 1) + usize::from(state.buffers.reweight.is_some()))
            .checked_mul(peer_rows)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or("split Opt observation packet size overflow")?;
        let (derivatives, packet) = with_raw_exec(engine, "mvmc.opt.split.measure", |exec| {
            Ok((
                exec.alloc_f64(width * lanes * range.len())?,
                exec.alloc_bytes(bytes)?,
            ))
        })
        .map_err(|error| error.to_string())?;
        state.buffers.derivatives = derivatives;
        Ok(Self {
            state,
            rank,
            walkers,
            first: range.start,
            packet,
        })
    }

    /// Reuse the same pinned slots and events for all windows in this SR step.
    pub(super) fn bind<'a, 'r, 's>(
        &self,
        exec: &'a RawExec<'r, 's>,
        endpoint: DeviceExchange,
    ) -> TensorResult<ExchangeLink<'a, 'r, 's>> {
        let left = 0..size_of::<i32>();
        let right = left.end..self.packet.byte_len();
        if self.rank == 0 {
            endpoint.bind(exec, left, right)
        } else {
            endpoint.bind(exec, right, left)
        }
    }

    pub(super) fn gather(
        &mut self,
        exec: &RawExec<'_, '_>,
        live: &State,
        link: &mut ExchangeLink<'_, '_, '_>,
        start: usize,
    ) -> TensorResult<()> {
        let shard = &self.state;
        let source = &live.resident.sampler;
        let target = &shard.resident.sampler;
        let width = shard.model.sr_dimension();
        let lanes = shard.model.lanes();
        let root = self.rank == 0;
        // Only the root holds all windows. The peer reuses one local packet.
        let end = start
            .checked_add(self.walkers)
            .ok_or_else(|| gpu_error("split Opt sample offset overflow"))?;
        if !start.is_multiple_of(self.walkers)
            || source.geom.walkers != self.walkers
            || source.geom.n != target.geom.n
            || source.geom.nsite != target.geom.nsite
            || source.geom.nproj != target.geom.nproj
            || live.model.fsz != shard.model.fsz
            || live.model.lanes() != lanes
            || live.model.sr_dimension() != width
            || source.weights.byte_len() != target.weights.byte_len()
            || live.buffers.parameters.byte_len() != shard.buffers.parameters.byte_len()
            || (root
                && (end > live.samples
                    || live.buffers.derivatives.byte_len() != 8 * lanes * width * live.samples
                    || live.buffers.local_energy.byte_len() != 8 * lanes * live.samples))
        {
            return Err(gpu_error("split Opt observation geometry mismatch"));
        }

        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        let b = &shard.buffers;
        let status = exec.ptr(&shard.resident.error)?;
        let error = exec.ptr(&live.resident.error)?;
        // SAFETY: both states belong to this device. The shard range lies
        // within the replicated walker-major i32 labels. FSZ labels carry
        // their own spin offsets even after a spin flip. The model and its
        // projection table have the same layout on both states.
        unsafe {
            exec.copy_device(status, error, size_of::<i32>())?;
            exec.copy_device(
                exec.ptr(&target.ele)?,
                at(exec.ptr(&source.ele)?, self.first * target.geom.n),
                target.ele.byte_len(),
            )?;
            exec.copy_device(
                exec.ptr(&b.parameters)?,
                exec.ptr(&live.buffers.parameters)?,
                b.parameters.byte_len(),
            )?;
            // The detached state starts with the original input weights.
            // Refresh once per SR step after the preceding gauge broadcast.
            if start == 0 && shard.model.nopt > 0 {
                exec.copy_device(
                    exec.ptr(&target.weights)?,
                    exec.ptr(&source.weights)?,
                    source.weights.byte_len(),
                )?;
            }
            if target.geom.nproj != 0 {
                exec.copy_device(
                    exec.ptr(&target.params)?,
                    exec.ptr(&source.params)?,
                    target.params.byte_len(),
                )?;
            }
        }
        if start == 0 {
            refresh_rbm_weights(exec, shard)?;
        }
        partition::copy_rbm_theta(exec, live, shard, self.first)?;
        // Each live rank updated only its own QP range. Reweighting already
        // factors every plane in detached scratch during observe_rows. A
        // committed rebuild here would erase the sampled log amplitude.
        shard.slater(exec, &module)?;
        shard.copy_sampled_logs(exec, live, self.first)?;
        if b.reweight.is_none() {
            shard.rebuild_all(exec, &module)?;
        }
        shard.observe_rows(exec, &module)?;

        let packet = exec.ptr(&self.packet)?;
        let peer_rows = partition_range(self.walkers, 2, 1).len();
        let peer_o = at8(packet, 1);
        let peer_e = at8(peer_o, width * lanes * peer_rows);
        let peer_weights = at8(peer_e, lanes * peer_rows);
        // The complex SR kernels stack [Re O; Im O] and [Re E; -Im E].
        // The stride between halves changes from the shard's sample count
        // to the full ensemble across all windows. Keep weights scalar.
        let store = |o: DevPtr, e: DevPtr, first: usize, rows: usize| -> TensorResult<()> {
            let dst_o = exec.ptr(&live.buffers.derivatives)?;
            let dst_e = exec.ptr(&live.buffers.local_energy)?;
            for lane in 0..lanes {
                let dst = lane * live.samples + first;
                let src = lane * rows;
                // SAFETY: the checked window spans both contiguous ranges.
                // Each source is a complete shard or its packed peer copy.
                unsafe {
                    exec.copy_device(
                        at8(dst_o, dst * width),
                        at8(o, src * width),
                        8 * rows * width,
                    )?;
                    exec.copy_device(at8(dst_e, dst), at8(e, src), 8 * rows)?;
                }
            }
            Ok(())
        };
        // SAFETY: the packet fits all lanes of O and E and any scalar weights.
        // Rank 0 fills this window's prefix directly. The packet holds the exact
        // rank 1 suffix after two status words, including any odd walker.
        unsafe {
            exec.copy_device(at(packet, self.rank), status, size_of::<i32>())?;
            let o = exec.ptr(&b.derivatives)?;
            let e = exec.ptr(&b.local_energy)?;
            if root {
                store(o, e, start, shard.samples)?;
            } else {
                exec.copy_device(peer_o, o, b.derivatives.byte_len())?;
                exec.copy_device(peer_e, e, b.local_energy.byte_len())?;
            }
            // One weight per sample, after the local energy validity filter.
            // The checked root range spans this window and both shard lengths.
            if let (Some(local), Some(full)) = (&b.reweight, &live.buffers.reweight) {
                let dst = if root {
                    at8(exec.ptr(&full.weights)?, start)
                } else {
                    peer_weights
                };
                exec.copy_device(dst, exec.ptr(&local.weights)?, local.weights.byte_len())?;
            }
        }
        link.exchange(&self.packet)?;
        // SAFETY: the exchange orders packet reads on this stream. The root
        // arrays span both ranges. Restart energy and E² use the same full
        // local_energy table as the global SR right-hand side.
        unsafe {
            if root {
                let suffix = start + shard.samples;
                store(peer_o, peer_e, suffix, peer_rows)?;
                if let Some(full) = &live.buffers.reweight {
                    exec.copy_device(
                        at8(exec.ptr(&full.weights)?, suffix),
                        peer_weights,
                        8 * peer_rows,
                    )?;
                }
            }
            exec.copy_device(error, status, size_of::<i32>())?;
            exec.launch(
                module.function("opt_merge_error")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(error), Arg::P(at(packet, 1 - self.rank))],
            )?;
        }
        Ok(())
    }
}
