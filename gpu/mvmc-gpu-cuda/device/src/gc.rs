//! Grand-canonical proposal, measurement and power-Lanczos kernels.
//!
//! A walker's row holds its particle count, ordered labels and occupation
//! mask. The host allocates one scratch matrix plus two vectors per walker.
//! All lanes cooperate on the same plane. The lead lane consumes its
//! amplitude and updates the per-walker results.

use crate::stabilized::math::{exp, log};
use crate::stabilized::*;
use crate::*;
use core::{
    num::NonZeroU32,
    ptr::{null, null_mut},
};

mod endpoints;
mod final_chain;
mod krylov;
mod lanczos;
mod moves;
mod physcal;
mod probes;
mod rows;
mod sampling;
mod sector;
mod sr;

use endpoints::*;
use krylov::*;
use moves::*;
use rows::*;
use sector::Sector;
use sr::*;

#[inline(always)]
fn thread_index() -> usize {
    bid() as usize * block_dim() as usize + tid() as usize
}

#[inline(always)]
fn row_offset(walker: usize, width: i32) -> usize {
    walker * (1 + 2 * width as usize)
}

#[inline(always)]
fn plane_offset(walker: usize, width: i32) -> usize {
    walker * width as usize * (width as usize + 2)
}

/// Public kernel signatures are the same for all widths. The host
/// chooses the wide entry above 512 sites, so its per-thread storage
/// does not determine the stack size of smaller launches.
macro_rules! dispatch_bits {
    ($wide:literal, $ns:expr, $f:ident, $($arg:expr),* $(,)?) => {
        if $wide {
            $f::<512>($($arg),*)
        } else if $ns <= 32 {
            $f::<1>($($arg),*)
        } else {
            $f::<16>($($arg),*)
        }
    };
}
pub(super) use dispatch_bits;
