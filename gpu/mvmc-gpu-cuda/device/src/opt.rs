//! Resident Opt and PhysCal kernels. Sampling, derivative assembly,
//! optimization and measurement share the runner's CUDA stream.

use crate::*;

mod cg;
mod complex;
mod derivatives;
mod energy;
mod fsz_lanczos;
mod moves;
mod nbody;
mod physcal;
mod restart;
mod reweight;
mod setup;
mod update;

use energy::*;
use moves::*;
use update::*;

/// Widen before addressing a walker row or projection plane.
#[inline(always)]
fn offset(row: i32, width: i32) -> usize {
    row as usize * width as usize
}

#[inline(always)]
fn thread_index() -> i32 {
    bid() * block_dim() + tid()
}

#[inline(always)]
unsafe fn opt_warp_sum(mut value: f64) -> f64 {
    for step in 0..5 {
        let delta = 16 >> step;
        value += shfl_down(value, delta);
    }
    shfl(value, 0)
}

// C IsSectorStateAllowed. Test the final state after every pair in an
// operator has acted, including both halves of a spin exchange.
#[inline(always)]
fn opt_sector_site(path: i32, up: i32, down: i32) -> bool {
    if path == 6 {
        up == down
    } else {
        path == 0 || up == 0 || down == 0
    }
}
/// Check a sticky status before any shuffle with a full warp mask.
/// Another warp may flag an error as this one starts.
#[inline(always)]
unsafe fn warp_failed(error: *const i32) -> bool {
    warp_any(tid() % 32 == 0 && atomic_load(error) != 0)
}
