//! Each rank exchanges one contiguous [endpoint, local planes, walkers] slice.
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
        let cut = if self.first == 0 {
            self.end
        } else {
            self.first
        };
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
                    Arg::I(cut),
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

#[test]
#[ignore = "requires CUDA for the GC endpoint packet before reduction"]
fn split_endpoint_pairs_keep_each_walkers_planes_together() {
    use crate::numerical_comparison::assert_close;
    use tenferro_ext::raw_exec::with_raw_exec;
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    // Each 2x2 Pfaffian equals its tagged Slater entry. The up-spin
    // position selects the endpoint, the down-spin position the walker.
    let mut host = SlaterElmFlat::<Complex64>::zeros(5, 2);
    let mut expected = vec![];
    for rank in 0..2 {
        for w in 0..2 {
            for q in partition_range(5, 2, rank) {
                for side in 0..2 {
                    let z = Complex64::new((q + 1) as f64, (2 * w + side) as f64);
                    host.set(q, side, 2 + w, z);
                    host.set(q, 2 + w, side, -z);
                    expected.push(z);
                }
            }
        }
    }
    let mut gpu = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut gpu, "gc.split.packet", |exec| {
        let from = GeneralGcWalkers::new(exec, 2, &[&[0, 2], &[0, 3]])?;
        let to = GeneralGcWalkers::new(exec, 2, &[&[1, 2], &[1, 3]])?;
        let matrix = exec.alloc_f64(2 * host.len())?;
        let scratch = exec.alloc_f64(2 * 2 * 4 * (4 + 2))?;
        let packet = exec.alloc_f64(2 * expected.len())?;
        let module = crate::load_module(exec, &["gc_split_planes"])?;
        let p = |b| exec.ptr(b).map(Arg::P);
        // SAFETY: each walker has four orbitals, one complex 4x4 scratch
        // plane plus two vectors and two complex entries per projection.
        unsafe {
            exec.upload(exec.ptr(&matrix)?, host.as_slice())?;
            for rank in 0..2 {
                let owned = partition_range(5, 2, rank);
                exec.launch(
                    module.function("gc_split_planes")?,
                    (2, 1, 1),
                    THREADS,
                    0,
                    &[
                        p(from.current())?,
                        p(to.current())?,
                        p(&matrix)?,
                        p(&scratch)?,
                        p(&packet)?,
                        Arg::I(4),
                        Arg::I(owned.start as i32),
                        Arg::I(owned.end as i32),
                    ],
                )?;
            }
        }
        let lanes = exec.download_f64(&packet, 2 * expected.len())?;
        let values = crate::complex_pairs(&lanes)?;
        // A single complex pivot with unit initial product.
        for (actual, target) in values.iter().zip(expected) {
            assert_close(
                (*actual - target).norm(),
                0.,
                4. * f64::EPSILON,
                0.,
                "GC packet",
            );
        }
        Ok(())
    })
    .unwrap();
}
