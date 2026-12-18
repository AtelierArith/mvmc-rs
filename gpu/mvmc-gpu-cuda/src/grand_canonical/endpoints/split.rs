//! Plane-major packets keep the complete projection order on both devices.
use super::*;
use mvmc_core::parallel::partition_range;
use tenferro_ext::raw_exec::{DeviceExchange, ExchangeLink, RawModule};

pub(in crate::grand_canonical) struct Split<'a, 'r, 's> {
    link: ExchangeLink<'a, 'r, 's>,
    packet: DeviceBuffer,
    walkers: i32,
    planes: i32,
    first: i32,
    end: i32,
    factor: Function<'a, 's>,
    reduce: Function<'a, 's>,
}

impl<'a, 'r, 's> Split<'a, 'r, 's> {
    pub(in crate::grand_canonical) fn new(
        exec: &'a RawExec<'r, 's>,
        m: &GeneralGcEndpoints,
        walkers: usize,
        rank: usize,
        endpoint: DeviceExchange,
        module: &'a RawModule<'s>,
    ) -> Result<Option<Self>> {
        if rank > 1 || m.planes < 1 || walkers != m.walkers as usize {
            return Err(invalid("invalid GC projection partition"));
        }
        // A single plane has no peer slice. Both replicas can evaluate
        // it directly and still partition the saved measurements.
        if m.planes == 1 {
            return Ok(None);
        }
        let planes = m.planes as usize;
        let owned = partition_range(planes, 2, rank);
        let stride = 2 * size_of::<Complex64>() * walkers;
        let size = stride
            .checked_mul(planes)
            .ok_or_else(|| invalid("GC plane packet too large"))?;
        let packet = exec.alloc_f64(size / size_of::<f64>())?;
        let bytes = |r| {
            let range = partition_range(planes, 2, r);
            range.start * stride..range.end * stride
        };
        Ok(Some(Self {
            link: endpoint.bind(exec, bytes(rank), bytes(1 - rank))?,
            packet,
            walkers: m.walkers,
            planes: m.planes,
            first: owned.start as i32,
            end: owned.end as i32,
            factor: module.function("gc_split_planes")?,
            reduce: module.function("gc_split_reduce")?,
        }))
    }

    pub(in crate::grand_canonical) fn evaluate(
        &mut self,
        exec: &RawExec<'_, '_>,
        state: &GeneralGcWalkers,
        m: &GeneralGcEndpoints,
    ) -> Result<()> {
        if state.walkers != self.walkers
            || m.walkers != self.walkers
            || state.orbitals != m.orbitals
            || m.planes != self.planes
        {
            return Err(invalid("GC split endpoint workspace dimensions mismatch"));
        }
        let p = |buffer| exec.ptr(buffer).map(Arg::P);
        let grid = (self.walkers as u32, 1, 1);
        // SAFETY: each walker owns one scratch plane. Each owned plane
        // has two complex packet entries per walker. The stream waits for
        // the peer slice before reading the complete packet and filling
        // the same five endpoint fields as gc_general_endpoints.
        unsafe {
            exec.launch(
                self.factor,
                grid,
                THREADS,
                0,
                &[
                    p(&state.current)?,
                    p(&state.candidate)?,
                    p(&m.slater)?,
                    p(&m.scratch)?,
                    p(&self.packet)?,
                    Arg::I(m.orbitals),
                    Arg::I(self.first),
                    Arg::I(self.end),
                ],
            )?;
            self.link.exchange(&self.packet)?;
            exec.launch(
                self.reduce,
                grid,
                THREADS,
                0,
                &[
                    p(&state.current)?,
                    p(&state.candidate)?,
                    p(&self.packet)?,
                    p(&m.terms)?,
                    p(&m.parameters)?,
                    p(&m.difference)?,
                    p(&m.endpoints)?,
                    Arg::I(m.orbitals),
                    Arg::I(m.nterms),
                    Arg::I(m.nproj),
                    Arg::I(m.spin_offset),
                    p(&m.weights)?,
                    Arg::I(m.planes),
                    Arg::I(i32::from(m.empty_zero)),
                    Arg::I(m.spin),
                    Arg::I(i32::from(m.triplet)),
                ],
            )
        }
    }

    pub(in crate::grand_canonical) fn finish(self) -> Result<()> {
        self.link.finish()
    }
}
