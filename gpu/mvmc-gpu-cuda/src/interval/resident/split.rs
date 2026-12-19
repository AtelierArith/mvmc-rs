//! Two-device fixed-particle sampling. Only the owned inverse/Pfaffian
//! planes are current between full rebuilds. Measurements must refactor
//! the saved labels separately, using every plane.
use super::*;
use std::ops::Range;

pub(super) struct ComplexHop<'a> {
    pub(super) tape: u64,
    pub(super) exchange: &'a DeviceBuffer,
    pub(super) owned: Range<usize>,
    pub(super) consume: bool,
}

impl ResidentInterval {
    /// Use the same cuRAND fill sizes and packet order as enqueue_random.
    /// A supplied chunk bypasses the generator for deterministic comparisons.
    pub(crate) fn fill_split_tape(
        &mut self,
        exec: &RawExec<'_, '_>,
        hops: usize,
        supplied: Option<&[u32]>,
    ) -> tenferro_tensor::Result<()> {
        let (stride, capacity) = self.tape_geometry();
        if hops == 0 || hops > capacity {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "invalid tape chunk length",
            ));
        }
        let words = hops * stride;
        if let Some(data) = supplied {
            if data.len() != words {
                return Err(tenferro_tensor::Error::unsupported(
                    "split sampler",
                    "incorrect supplied tape length",
                ));
            }
            // SAFETY: a whole number of bounded packets.
            unsafe { exec.upload(exec.ptr(self.tape().0)?, data) }
        } else {
            self.fill_random_tape(exec, words)
        }
    }

    /// Produce an owned slice of candidates, or consume all slices after
    /// transport. Both phases replay the same hop offset within the fill.
    /// Reset aggregate acceptance counts on the first producer of an interval.
    pub(crate) fn enqueue_split_hop(
        &self,
        exec: &RawExec<'_, '_>,
        offset: usize,
        owned: Range<usize>,
        exchange: &DeviceBuffer,
        consume: bool,
        reset_accepts: bool,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        // BackFlow uses the complex kernel even for real inputs. Its producer
        // restores labels and occupations after evaluating the owned planes.
        // On acceptance the consumer refactors every plane on each device
        // before publishing the new inverse and Pfaffian tables.
        if (self.backflow.is_some() && !s.complex)
            || self.repair.enabled
            || self.repair.logging
            || (self.guide_scale != 0. && (s.complex || self.fsz || self.rbm.is_some()))
            || self.delayed_updates
        {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "requires immediate updates without repair, complex storage for BackFlow, \
                 and real normal orbitals without RBM for guided sampling",
            ));
        }
        let (stride, capacity) = self.tape_geometry();
        if owned.is_empty()
            || owned.end > g.nqp
            || (owned.start != 0 && owned.end != g.nqp)
            || offset >= capacity
            || exchange.byte_len() != g.walkers * g.nqp * 8 * (1 + usize::from(s.complex))
        {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "invalid owned planes, tape offset or candidate buffer",
            ));
        }
        let module = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        let tape = exec.ptr(self.tape().0)? + (offset * stride * size_of::<u32>()) as u64;
        if s.complex {
            return self.enqueue_complex_hops(
                exec,
                &module,
                1,
                1,
                reset_accepts,
                Some(ComplexHop {
                    tape,
                    exchange,
                    owned,
                    consume,
                }),
            );
        }
        let (threads, groups, shared) = launch_geometry(g);
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        let [rbm, rbmw, theta, nneuron] = self.rbm_args(exec)?;
        // SAFETY: one validated tape packet per walker and two contiguous
        // [local planes, walkers] slices. The caller orders both transports between
        // phases on the execution stream. All remaining buffers and the
        // launch geometry match the ordinary resident sampler.
        unsafe {
            if reset_accepts && !consume {
                exec.zero_bytes(exec.ptr(&self.total_accepts)?, g.walkers * 4)?;
            }
            exec.launch(
                module.function("interval_resident_split_hop")?,
                (g.walkers as u32, 1, 1),
                threads,
                shared,
                &[
                    p(&s.ele)?,
                    p(&s.occ)?,
                    p(&s.inv)?,
                    p(&s.pf)?,
                    p(&s.aw)?,
                    p(&s.logip)?,
                    p(&s.slater)?,
                    p(&s.weights)?,
                    p(&s.gutz)?,
                    p(&s.jast)?,
                    p(&s.params)?,
                    Arg::P(tape),
                    p(&s.hop_off)?,
                    i(g.n),
                    i(g.ne),
                    i(g.nsite),
                    i(g.nqp),
                    i(groups),
                    i(g.ngutz),
                    i(g.nproj),
                    p(&s.hops_done)?,
                    p(&s.rebuild)?,
                    p(&s.accepts)?,
                    p(&self.total_accepts)?,
                    p(&self.error)?,
                    p(&self.valid)?,
                    p(&s.planes)?,
                    p(&s.pfinv_w)?,
                    self.localspin_ptr(exec)?,
                    Arg::D(self.exchange_fraction),
                    Arg::I(self.weighted_moves),
                    self.dh_ptr(exec)?,
                    i(self.dh_tables.0),
                    i(self.dh_tables.1),
                    rbm,
                    rbmw,
                    theta,
                    nneuron,
                    Arg::I(i32::from(self.fsz)),
                    Arg::I(i32::from(self.spin_free)),
                    Arg::D(self.flip_fraction),
                    i(self.projected_tape.as_ref().map_or(0, |t| t.words_per_move)),
                    Arg::I(self.projected_tape.as_ref().map_or(0, |t| t.path)),
                    p(exchange)?,
                    i(owned.start),
                    i(owned.end),
                    Arg::I(consume.into()),
                    Arg::D(self.guide_scale),
                ],
            )?;
        }
        if consume {
            // Every block wrote the rebuild mask. The same full refresh is
            // scheduled on both ranks without inspecting it on the host.
            self.enqueue_rebuild(exec, &module)?;
        }
        Ok(())
    }
}
