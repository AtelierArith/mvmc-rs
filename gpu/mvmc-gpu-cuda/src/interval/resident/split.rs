//! Two-device ordinary real PhysCal. Only the owned inverse/Pfaffian
//! planes are current between full rebuilds. Measurements must refactor
//! the saved labels separately, using every plane.
use super::*;
use std::ops::Range;

impl ResidentInterval {
    /// Number of complete five-word proposal packets per walker in one fill.
    pub(crate) fn split_tape_capacity(&self) -> usize {
        self.sampler.tape.byte_len() / (5 * 4 * self.sampler.geom.walkers)
    }

    /// Use the same cuRAND fill sizes and packet order as enqueue_random.
    /// A supplied chunk bypasses the generator for deterministic comparisons.
    pub(crate) fn fill_split_tape(
        &mut self,
        exec: &RawExec<'_, '_>,
        hops: usize,
        supplied: Option<&[u32]>,
    ) -> tenferro_tensor::Result<()> {
        if hops == 0 || hops > self.split_tape_capacity() {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "invalid tape chunk length",
            ));
        }
        let words = hops * self.sampler.geom.walkers * 5;
        let tape = &mut self.sampler.tape;
        if let Some(data) = supplied {
            if data.len() != words {
                return Err(tenferro_tensor::Error::unsupported(
                    "split sampler",
                    "incorrect supplied tape length",
                ));
            }
            // SAFETY: a whole number of bounded five-word packets.
            unsafe { exec.upload(exec.ptr(tape)?, data) }
        } else {
            self.rng.fill_u32(exec, tape, words)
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
        if s.complex
            || self.fsz
            || self.projected_tape.is_some()
            || self.backflow.is_some()
            || self.repair.enabled
            || self.repair.logging
            || self.guide_scale != 0.
            || self.delayed_updates
        {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "requires ordinary real normal immediate updates",
            ));
        }
        if owned.is_empty()
            || owned.end > g.nqp
            || offset >= self.split_tape_capacity()
            || exchange.byte_len() != g.walkers * g.nqp * 8
        {
            return Err(tenferro_tensor::Error::unsupported(
                "split sampler",
                "invalid owned planes, tape offset or candidate buffer",
            ));
        }
        let module = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        let (threads, groups, shared) = launch_geometry(g);
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        let [rbm, rbmw, theta, nneuron] = self.rbm_args(exec)?;
        let tape = exec.ptr(&s.tape)? + (offset * g.walkers * 5 * 4) as u64;
        // SAFETY: one validated tape packet per walker and one full
        // [plane][walker] buffer. The caller orders both transports between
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
                    p(exchange)?,
                    i(owned.start),
                    i(owned.end),
                    Arg::I(consume.into()),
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
