//! Common resident two-device sampling contract for Opt and PhysCal.
use super::*;
use std::ops::Range;
use tenferro_ext::raw_exec::{at, at8, DeviceExchange, ExchangeLink};
use tenferro_gpu::cuda::CudaDeviceId;

pub(super) fn validate(model: &Model, config: &OptConfig) -> Result<usize, String> {
    let (walkers, _, _) = State::sampling_lengths(model, config)?;
    let p = &model.data.modpara;
    if walkers < 2 || model.nq == 0 {
        return Err("NSplitSize=2 requires walkers >= 2 and at least one QP plane".into());
    }
    // Model preparation already checks the orbital, update path and local
    // spin combination. Both ranks use the same proposal and decision rules.
    if model.repair.enabled || model.repair.logging {
        return Err("NSplitSize=2 excludes sampler repair and drift logging".into());
    }
    if p.lanczos_guide_eps != 0.
        && (p.lanczos_mode != 1 || model.complex || model.nrbm != 0 || p.reweight != 0)
    {
        return Err(
            "NSplitSize=2 guided Lanczos requires real mode 1 without RBM or reweighting".into(),
        );
    }
    if p.lanczos_mode != 0
        && (p.vmc_calc_mode != 1
            || !matches!(p.lanczos_mode, 1 | 2)
            || !matches!(p.lanczos_step, 1 | 2)
            || (p.lanczos_step == 2
                && (p.lanczos_mode != 1
                    || !(p.nex_update_path == 0 || (p.nex_update_path == 2 && model.nq == 1))
                    || model.fsz
                    || model.data.backflow.is_some()
                    || p.reweight != 0
                    || p.lanczos_guide_eps != 0.))
            || p.lanczos_estimator_mode != 0
            || ((model.fsz || model.data.backflow.is_some()) && p.lanczos_mode != 1))
    {
        return Err("NSplitSize=2 Lanczos requires classical PhysCal. Step 1 requires mode 1 for BackFlow or general orbitals and mode 1 or 2 otherwise. Step 2 requires normal hopping or single-plane pure-spin exchange in mode 1 without BackFlow, reweighting or guide weights".into());
    }
    walkers
        .checked_mul(model.nq)
        .and_then(|v| v.checked_mul(8 * model.lanes()))
        .ok_or("NSplitSize=2 projection exchange size overflow")?;
    Ok(walkers)
}

/// Both samplers evaluate a lone plane locally. The observation shards
/// still partition walkers and share one reduction or SR solve.
pub(super) fn planes(nq: usize, rank: usize) -> Range<usize> {
    if nq == 1 {
        0..1
    } else {
        mvmc_core::parallel::partition_range(nq, 2, rank)
    }
}

pub(super) fn packet(
    engine: &mut CudaEngine,
    model: &Model,
    walkers: usize,
) -> Result<DeviceBuffer, String> {
    let count = if model.nq == 1 { 0 } else { model.nq };
    with_raw_exec(engine, "split.packet", |exec| {
        exec.alloc_f64(count * walkers * model.lanes())
    })
    .map_err(|e| e.to_string())
}

/// Copy the contiguous C sample range before factoring the detached state.
/// FSZ positions already include the spin offset. BackFlow also reads the
/// spin occupations while gathering the matrix, before opt_counts runs.
pub(super) fn copy_configuration(
    exec: &RawExec<'_, '_>,
    live: &State,
    shard: &State,
    first: usize,
) -> tenferro_tensor::Result<()> {
    let source = &live.resident.sampler;
    let target = &shard.resident.sampler;
    let g = target.geom;
    if first > source.geom.walkers
        || g.walkers > source.geom.walkers - first
        || source.geom.n != g.n
        || source.geom.nsite != g.nsite
        || live.model.fsz != shard.model.fsz
        || live.resident.backflow.is_some() != shard.resident.backflow.is_some()
    {
        return Err(gpu_error("invalid split configuration range or layout"));
    }
    // SAFETY: the checked range spans complete walker rows. The sampler
    // allocates n position and 2*nsite occupation i32 entries per walker.
    unsafe {
        exec.copy_device(
            exec.ptr(&target.ele)?,
            at(exec.ptr(&source.ele)?, first * g.n),
            target.ele.byte_len(),
        )?;
        if live.resident.backflow.is_some() {
            exec.copy_device(
                exec.ptr(&target.occ)?,
                at(exec.ptr(&source.occ)?, first * 2 * g.nsite),
                target.occ.byte_len(),
            )?;
        }
    }
    Ok(())
}

/// C saves the incremental RBM fields together with each configuration.
/// Preserve that history when measuring a contiguous walker range on this GPU.
pub(super) fn copy_rbm_theta(
    exec: &RawExec<'_, '_>,
    live: &State,
    shard: &State,
    first: usize,
) -> tenferro_tensor::Result<()> {
    let (source, target) = match (&live.resident.rbm, &shard.resident.rbm) {
        (None, None) => return Ok(()),
        (Some(a), Some(b))
            if a.nneuron == b.nneuron && live.model.lanes() == shard.model.lanes() =>
        {
            (a, b)
        }
        _ => return Err(gpu_error("split RBM field geometry mismatch")),
    };
    // Physical-only RBMs allocate a sentinel which is never initialized.
    if source.nneuron == 0 {
        return Ok(());
    }
    let walkers = live.resident.sampler.geom.walkers;
    let local = shard.resident.sampler.geom.walkers;
    if first > walkers || local > walkers - first {
        return Err(gpu_error("invalid split RBM walker range"));
    }
    // SAFETY: set_rbm stores one or two FP64 lanes per walker and neuron.
    // The checked range contains exactly local rows.
    unsafe {
        exec.copy_device(
            exec.ptr(&target.theta)?,
            at8(
                exec.ptr(&source.theta)?,
                first * source.nneuron * live.model.lanes(),
            ),
            target.theta.byte_len(),
        )
    }
}

pub(super) fn devices(config: &OptConfig) -> Result<[CudaDeviceId; 2], String> {
    matching_devices(config.device)
}

pub(crate) fn matching_devices(first: usize) -> Result<[CudaDeviceId; 2], String> {
    let devices = cuda_devices().map_err(|e| e.to_string())?;
    let devices = devices
        .get(first..)
        .and_then(|s| s.get(..2))
        .ok_or("NSplitSize=2 requires two visible CUDA devices")?;
    if devices[0].uuid() == devices[1].uuid()
        || devices[0].compute_capability() != devices[1].compute_capability()
    {
        return Err(
            "NSplitSize=2 requires distinct CUDA devices of the same compute capability".into(),
        );
    }

    Ok([devices[0].id(), devices[1].id()])
}

#[cfg(all(test, feature = "two-gpu-tests"))]
pub(super) fn sample(
    exec: &RawExec<'_, '_>,
    live: &mut ResidentInterval,
    endpoint: DeviceExchange,
    owned: Range<usize>,
    packet: &DeviceBuffer,
    lengths: [usize; 2],
    mut supplied: Option<&[u32]>,
) -> tenferro_tensor::Result<tenferro_ext::raw_exec::ExchangeMetrics> {
    let mut link = bind(exec, live, endpoint, owned.clone())?;
    advance(exec, live, &mut link, owned, packet, lengths, &mut supplied)?;
    let metrics = link.metrics();
    link.finish()?;
    Ok(metrics)
}

// With one plane, both replicas can advance locally with the ordinary
// sampler. Keep the endpoint available for the bin reduction.
pub(super) enum Proposals<'a, 'r, 's> {
    Local(DeviceExchange),
    Shared(ExchangeLink<'a, 'r, 's>),
}

impl Proposals<'_, '_, '_> {
    pub(super) fn metrics(&self) -> tenferro_ext::raw_exec::ExchangeMetrics {
        match self {
            Self::Local(_) => Default::default(),
            Self::Shared(link) => link.metrics(),
        }
    }

    pub(super) fn finish_into_endpoint(self) -> tenferro_tensor::Result<DeviceExchange> {
        match self {
            Self::Local(endpoint) => Ok(endpoint),
            Self::Shared(link) => link.finish_into_endpoint(),
        }
    }

    pub(super) fn finish(self) -> tenferro_tensor::Result<()> {
        self.finish_into_endpoint().map(drop)
    }
}

pub(super) fn bind<'a, 'r, 's>(
    exec: &'a RawExec<'r, 's>,
    live: &ResidentInterval,
    endpoint: DeviceExchange,
    owned: Range<usize>,
) -> tenferro_tensor::Result<Proposals<'a, 'r, 's>> {
    let g = live.sampler.geom;
    if g.nqp == 1 {
        return Ok(Proposals::Local(endpoint));
    }
    let other = if owned.start == 0 {
        owned.end..g.nqp
    } else {
        0..owned.start
    };
    let stride = g.walkers * (1 + usize::from(live.sampler.complex)) * size_of::<f64>();
    let bytes = |q: Range<usize>| q.start * stride..q.end * stride;
    endpoint
        .bind(exec, bytes(owned), bytes(other))
        .map(Proposals::Shared)
}

// Reuse the same stream-ordered slots across all windows of a step.
pub(super) fn advance(
    exec: &RawExec<'_, '_>,
    live: &mut ResidentInterval,
    link: &mut Proposals<'_, '_, '_>,
    owned: Range<usize>,
    packet: &DeviceBuffer,
    lengths: [usize; 2],
    words: &mut Option<&[u32]>,
) -> tenferro_tensor::Result<()> {
    let (stride, capacity) = live.tape_geometry();
    check_tape(lengths, stride, capacity, words.as_deref())?;
    for hops in lengths {
        if hops == 0 {
            live.enqueue_random(exec, 0)?;
            continue;
        }
        let mut done = 0;
        while done < hops {
            let chunk = (hops - done).min(capacity);
            let input = words.map(|all| {
                let (head, tail) = all.split_at(stride * chunk);
                *words = Some(tail);
                head
            });
            live.fill_split_tape(exec, chunk, input)?;
            let Proposals::Shared(link) = link else {
                live.enqueue_hops_chunk(exec, chunk, done == 0)?;
                done += chunk;
                continue;
            };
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
    Ok(())
}

// Check both phases before drawing or submitting the first exchange. A
// supplied tape can also contain later observation windows.
fn check_tape(
    lengths: [usize; 2],
    stride: usize,
    capacity: usize,
    words: Option<&[u32]>,
) -> tenferro_tensor::Result<()> {
    if lengths != [0, 0] && capacity == 0 {
        return Err(gpu_error("split sampler has no room for a complete hop"));
    }
    if let Some(words) = words {
        let needed = lengths[0]
            .checked_add(lengths[1])
            .and_then(|n| n.checked_mul(stride))
            .ok_or_else(|| gpu_error("split tape size overflow"))?;
        if words.len() < needed {
            return Err(gpu_error("incomplete supplied split tape"));
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "two-gpu-tests")]
fn two_gpu_projected_tape_bounds() {
    // Four-site path 5 uses 22 words per walker. Two-hop chunks split
    // a three-hop interval, leaving the next window untouched.
    let words = [0; 22 * 3 * 5];
    let stride = 22 * 3;
    check_tape([1, 3], stride, 2, Some(&words)).unwrap();
    assert!(check_tape([1, 3], stride, 2, Some(&words[..4 * stride - 1])).is_err());
    assert!(check_tape([1, usize::MAX], stride, 2, Some(&words)).is_err());
    assert!(check_tape([0, 1], stride, 0, None).is_err());
    check_tape([0, 0], stride, 0, None).unwrap();
}
