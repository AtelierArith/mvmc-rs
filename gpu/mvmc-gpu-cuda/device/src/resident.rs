//! Constants and device functions shared by sampling, Opt and PhysCal.

use crate::*;

mod backflow;
mod occupation;
mod rbm;
pub(crate) use backflow::ResidentBackflow;
pub(crate) use occupation::*;
pub(crate) use rbm::*;

/// C near_zero_guide.c. Both sums use the same rounded terms. A projected
/// node can be sampled when the individual planes do not vanish. Keep a
/// nonfinite overlap visible to the caller.
#[inline(always)]
pub(crate) unsafe fn sampling_magnitude(
    pf: *const f64,
    weights: *const f64,
    nq: i32,
    sqrt_eps: f64,
) -> f64 {
    let mut ip = 0.0;
    let mut total = 0.0;
    for q in 0..nq {
        let term = *weights.at(q) * *pf.at(q);
        ip += term;
        if sqrt_eps > 0.0 {
            total += term.abs();
        }
    }
    if sqrt_eps > 0.0 && ip.is_finite() {
        fmax(ip.abs(), sqrt_eps * total)
    } else {
        ip.abs()
    }
}

/// One block per walker. Each rank sends a contiguous column-major slice
/// [local planes, walkers], with no padding even for odd numbers of planes.
#[inline(always)]
pub(crate) unsafe fn split_owned_slot(q: i32, begin: i32, end: i32) -> usize {
    begin as usize * grid_dim() as usize
        + (end - begin) as usize * bid() as usize
        + (q - begin) as usize
}

/// Read in global projection order after receiving the peer slice.
#[inline(always)]
pub(crate) unsafe fn split_plane_slot(q: i32, cut: i32, planes: i32) -> usize {
    if q < cut {
        split_owned_slot(q, 0, cut)
    } else {
        split_owned_slot(q, cut, planes)
    }
}
