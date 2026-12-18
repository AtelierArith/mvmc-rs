//! Publish the single global SR update after root's gauge normalization.
//! The packet is [np real or complex parameters, root i32 status, peer i32 status].
//! Only the root sends parameters. Both workers retain their first failure.

use super::*;
use tenferro_ext::raw_exec::{DeviceExchange, ExchangeMetrics};

pub(super) struct Broadcast {
    packet: DeviceBuffer,
    root: bool,
}

impl Broadcast {
    pub(super) fn prepare(
        engine: &mut CudaEngine,
        live: &State,
        rank: usize,
    ) -> Result<Self, String> {
        let model = &live.model;
        if rank > 1
            || live.buffers.parameters.byte_len() != size_of_val(model.parameters.as_slice())
        {
            return Err("invalid two-device Opt broadcast geometry".into());
        }
        let bytes = live
            .buffers
            .parameters
            .byte_len()
            .checked_add(size_of::<[i32; 2]>())
            .ok_or("split Opt broadcast size overflow")?;
        let packet = with_raw_exec(engine, "mvmc.opt.split.broadcast", |exec| {
            exec.alloc_bytes(bytes)
        })
        .map_err(|e| e.to_string())?;
        Ok(Self {
            packet,
            root: rank == 0,
        })
    }

    pub(super) fn send(
        &self,
        exec: &RawExec<'_, '_>,
        live: &State,
        endpoint: DeviceExchange,
    ) -> tenferro_tensor::Result<ExchangeMetrics> {
        let params = &live.buffers.parameters;
        let projection = &live.resident.sampler.params;
        let bytes = params.byte_len();
        let prefix = live.model.nproj * size_of::<f64>();
        let status = size_of::<i32>();
        let end = self.packet.byte_len();
        if end - 2 * status != bytes || prefix > bytes || prefix > projection.byte_len() {
            return Err(gpu_error("split Opt broadcast parameter layout mismatch"));
        }

        let mid = end - status;
        let (send, receive, local, remote) = if self.root {
            (0..mid, mid..end, bytes, mid)
        } else {
            (mid..end, 0..mid, mid, bytes)
        };
        let mut link = endpoint.bind(exec, send, receive)?;
        let base = exec.ptr(&self.packet)?;
        let error = exec.ptr(&live.resident.error)?;
        let parameters = exec.ptr(params)?;
        // SAFETY: the checked byte layout has room for the entire FP64
        // parameter vector and two aligned i32 status words. The exchange
        // reads only the locally populated range, on this same stream.
        unsafe {
            if self.root {
                exec.copy_device(base, parameters, bytes)?;
            }
            exec.copy_device(base + local as u64, error, status)?;
        }
        link.exchange(&self.packet)?;

        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        // SAFETY: the exchange orders the remote word and parameter writes
        // before these reads. opt_merge_error uses a sticky atomicCAS.
        // Validated projection lengths skip the zero-length sentinel.
        unsafe {
            exec.launch(
                module.function("opt_merge_error")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(error), Arg::P(base + remote as u64)],
            )?;
            if !self.root {
                exec.copy_device(parameters, base, bytes)?;
                let m = &live.model;
                if m.complex {
                    // The interleaved parameter vector is already normalized.
                    // Only its real projection lanes enter the sampler.
                    exec.launch(
                        module.function("opt_peer_tables_c")?,
                        (1, 1, 1),
                        1,
                        0,
                        &[
                            Arg::P(parameters),
                            Arg::P(exec.ptr(projection)?),
                            i(m.np),
                            i(m.nproj),
                            Arg::P(exec.ptr(&live.resident.sampler.weights)?),
                            if m.nopt == 0 {
                                Arg::P(0)
                            } else {
                                Arg::P(exec.ptr(&live.buffers.fix)?)
                            },
                            i(m.nq),
                            i(m.nopt),
                            Arg::P(error),
                        ],
                    )?;
                } else if prefix != 0 {
                    exec.copy_device(exec.ptr(projection)?, base, prefix)?;
                }
                // The model validates np >= nopt and nq == nopt * nfix.
                // Reuse the gauge kernel's signed product on the same stream
                // without transferring an expanded plane table.
                if !m.complex && m.nopt > 0 {
                    exec.launch(
                        module.function("opt_peer_weights")?,
                        (1, 1, 1),
                        1,
                        0,
                        &[
                            Arg::P(exec.ptr(&live.resident.sampler.weights)?),
                            Arg::P(tenferro_ext::raw_exec::at8(parameters, m.np - m.nopt)),
                            Arg::P(exec.ptr(&live.buffers.fix)?),
                            i(m.nopt),
                            i(m.fix.len()),
                            Arg::P(error),
                        ],
                    )?;
                }
            }
        }
        if !self.root {
            // Match the tail of State::apply_update without applying the
            // gauge twice. Keep the configurations and XORWOW stream intact.
            refresh_rbm_weights(exec, live)?;
            live.rbm_theta(exec, &module)?;
            live.slater(exec, &module)?;
            live.rebuild_all(exec, &module)?;
        }
        // A failure during the peer rebuild is latched for the next gather
        // or the peer's terminal status check on the final step.
        let metrics = link.metrics();
        link.finish()?;
        Ok(metrics)
    }
}
