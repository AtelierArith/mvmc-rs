//! Canonical and grand-canonical stabilized power-Lanczos operations.
//!
//! The host validates sector dimensions, packed term indices, launch
//! widths and strides. Blocks own independent chains. Only lane zero
//! accumulates streamed amplitudes and updates its chain's checkpoint.
use crate::*;
use core::ptr::{null, null_mut};
use math::{exp, log, log1p};

// Keep libm and the larger accumulation helpers out of line. The PTX
// otherwise repeats each transcendental polynomial for every power,
// occupation width and phase, making the driver's first JIT very slow.
pub(crate) mod math {
    #[inline(never)]
    pub(crate) fn log(x: f64) -> f64 {
        libm::log(x)
    }

    #[inline(never)]
    pub(crate) fn log1p(x: f64) -> f64 {
        libm::log1p(x)
    }

    #[inline(never)]
    pub(crate) fn exp(x: f64) -> f64 {
        libm::exp(x)
    }
}

mod amplitudes;
mod bits;
mod cache;
mod chain;
mod measure;
mod moments;
mod potential;
mod probes;
mod reduce;
mod streamed;
mod traversal;
mod width;

pub(crate) use amplitudes::*;
pub(crate) use bits::*;
use cache::*;
pub(crate) use chain::*;
use measure::*;
pub(crate) use moments::*;
pub(crate) use potential::*;
pub(crate) use reduce::*;
use traversal::*;
pub(crate) use width::with_chain_words;
