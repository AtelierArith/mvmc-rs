//! Compile the production arithmetic probes in isolation for cold-cache
//! and alternate-image checks. The full module also exports them.

#![no_std]
#![feature(abi_ptx, stdarch_nvptx, core_intrinsics)]
#![allow(internal_features)]

#[path = "../../device/src/probes.rs"]
mod probes;
