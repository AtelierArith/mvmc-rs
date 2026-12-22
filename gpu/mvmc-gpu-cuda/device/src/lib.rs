//! Rust entry points for the device-resident mVMC runners.
//!
//! The host module validates sizes and owns the input, output and workspace
//! allocations until the stream has retired their last use. Kernel arguments
//! are statically laid out scalars and raw pointers. A thread may only access
//! its assigned elements between the corresponding warp or block barriers.
//!
//! Helpers marked with a too_many_arguments expectation take the scalar
//! dimensions and addresses directly. This keeps their arguments in the
//! same order as the flat launch or device call without packing them into
//! a per-thread scratch allocation.
#![no_std]
#![feature(
    abi_ptx,
    stdarch_nvptx,
    asm_experimental_arch,
    core_intrinsics,
    link_llvm_intrinsics
)]
#![allow(internal_features)]

mod address;
mod gc;
mod interval;
mod opt;
mod pfaffian;
mod probes;
mod ptx;
mod resident;
mod stabilized;
mod status;
pub(crate) use address::*;
pub(crate) use pfaffian::*;
pub(crate) use ptx::*;
pub(crate) use resident::*;
pub(crate) use status::*;

/// Sticky status words can be set by another block during a launch.
/// The relaxed access is only a stop flag, not a publication fence.
#[inline(always)]
pub(crate) unsafe fn atomic_load(ptr: *const i32) -> i32 {
    use core::sync::atomic::{AtomicI32, Ordering};
    AtomicI32::from_ptr(ptr.cast_mut()).load(Ordering::Relaxed)
}

/// A branch guarding a block barrier must be uniform even when another
/// block sets the failure flag while this block is entering the kernel.
#[inline(always)]
pub(crate) unsafe fn block_failed(error: *const i32) -> bool {
    sync_or(tid() == 0 && atomic_load(error) != 0)
}
pub(crate) use core::cmp::{max, min};
pub(crate) use libm::{
    atan2, copysign, cos, cosh, exp, expm1, fmax, fmin, hypot, ldexp, log, pow, sin, sinh, tanh,
};

// A panic is a programming error. Signal the driver rather than looping
// indefinitely or allowing peers to read a partially computed result.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { core::arch::nvptx::trap() }
}
