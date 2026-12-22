//! Block and warp operations shared by the device kernels.
//!
//! All launches are one-dimensional. A block barrier must be reached by
//! every live thread in the block. Warp operations use the full 32-lane
//! mask, so callers must keep all lanes in that warp participating.

use core::arch::{asm, global_asm, nvptx};
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering::Relaxed};

#[inline(always)]
pub(crate) fn tid() -> i32 {
    unsafe { nvptx::_thread_idx_x() as i32 }
}

#[inline(always)]
pub(crate) fn bid() -> i32 {
    unsafe { nvptx::_block_idx_x() as i32 }
}

#[inline(always)]
pub(crate) fn block_dim() -> i32 {
    unsafe { nvptx::_block_dim_x() as i32 }
}

#[inline(always)]
pub(crate) fn grid_dim() -> i32 {
    unsafe { nvptx::_grid_dim_x() as i32 }
}

/// The CTA size is positive by construction. Keep the explicit stride
/// for warp reductions, where changing lane ownership changes rounding.
#[inline(always)]
pub(crate) fn strided<T: Copy + Ord + core::ops::Add<Output = T>>(
    mut index: T,
    end: T,
    stride: T,
) -> impl Iterator<Item = T> {
    core::iter::from_fn(move || {
        if index >= end {
            return None;
        }
        let current = index;
        index = index + stride;
        Some(current)
    })
}

#[inline(always)]
pub(crate) fn block_items(end: i32) -> impl Iterator<Item = i32> {
    block_range(0, end)
}

#[inline(always)]
pub(crate) fn block_elements(end: usize) -> impl Iterator<Item = usize> {
    strided(tid() as usize, end, block_dim() as usize)
}

/// Indices in a block-distributed half-open interval.
#[inline(always)]
pub(crate) fn block_range(start: i32, end: i32) -> impl Iterator<Item = i32> {
    strided(start + tid(), end, block_dim())
}

// The NVVM intrinsics keep the synchronization and warp convergence
// semantics visible to LLVM. They lower directly to PTX instructions.
unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.nvvm.barrier0.or"]
    fn block_or(predicate: i32) -> i32;
    #[link_name = "llvm.nvvm.barrier0.and"]
    fn block_and(predicate: i32) -> i32;
    #[link_name = "llvm.nvvm.bar.warp.sync"]
    fn warp_barrier(mask: u32);
    #[link_name = "llvm.nvvm.vote.any.sync"]
    fn vote_any(mask: u32, predicate: bool) -> bool;
    #[link_name = "llvm.nvvm.shfl.sync.down.i32"]
    fn shuffle_down(mask: u32, word: u32, delta: i32, clamp: i32) -> u32;
    #[link_name = "llvm.nvvm.shfl.sync.idx.i32"]
    fn shuffle_idx(mask: u32, word: u32, source: i32, clamp: i32) -> u32;
}

#[inline(always)]
pub(crate) unsafe fn sync() {
    nvptx::_syncthreads();
}

#[inline(always)]
pub(crate) unsafe fn sync_or(predicate: bool) -> bool {
    block_or(predicate as i32) != 0
}

#[inline(always)]
pub(crate) unsafe fn sync_and(predicate: bool) -> bool {
    block_and(predicate as i32) != 0
}

#[inline(always)]
pub(crate) unsafe fn warp_sync() {
    warp_barrier(u32::MAX);
}

#[inline(always)]
pub(crate) unsafe fn warp_any(predicate: bool) -> bool {
    vote_any(u32::MAX, predicate)
}

/// A warp shuffle moves 32-bit words. Move both halves of a double from
/// the same lane, preserving the sign, exponent and payload exactly.
pub(crate) trait Shuffle {
    fn map_words(self, shuffle: impl Fn(u32) -> u32) -> Self;
}

impl Shuffle for u32 {
    #[inline(always)]
    fn map_words(self, shuffle: impl Fn(u32) -> u32) -> Self {
        shuffle(self)
    }
}

impl Shuffle for i32 {
    #[inline(always)]
    fn map_words(self, shuffle: impl Fn(u32) -> u32) -> Self {
        shuffle(self as u32) as i32
    }
}

impl Shuffle for f32 {
    #[inline(always)]
    fn map_words(self, shuffle: impl Fn(u32) -> u32) -> Self {
        Self::from_bits(shuffle(self.to_bits()))
    }
}

impl Shuffle for f64 {
    #[inline(always)]
    fn map_words(self, shuffle: impl Fn(u32) -> u32) -> Self {
        let bits = self.to_bits();
        let lo = shuffle(bits as u32);
        let hi = shuffle((bits >> 32) as u32);
        Self::from_bits(u64::from(lo) | (u64::from(hi) << 32))
    }
}

#[inline(always)]
pub(crate) unsafe fn shfl_down<T: Shuffle>(x: T, delta: i32) -> T {
    x.map_words(|word| shuffle_down(u32::MAX, word, delta, 31))
}

#[inline(always)]
pub(crate) unsafe fn shfl<T: Shuffle>(x: T, source: i32) -> T {
    x.map_words(|word| shuffle_idx(u32::MAX, word, source, 31))
}

// Rust pointers are generic. Give each PTX shared object a name and use
// cvta to form a generic address. The host provides the dynamic byte count.
global_asm!(".extern .shared .align 16 .b8 mvmc_dynamic[];");

#[inline(always)]
pub(crate) fn dynamic_shared<T>() -> *mut T {
    const { assert!(core::mem::align_of::<T>() <= 16) };
    let address: u64;
    unsafe {
        asm!("cvta.shared.u64 {}, mvmc_dynamic;", out(reg64) address, options(nostack, pure, nomem));
    }
    address as *mut T
}

/// Declare a per-block object. Use a distinct name in the entire module,
/// and a concrete scalar or array type. The pointer is initially uninitialized.
/// Write the required entries and synchronize before any peer reads them.
macro_rules! shared {
    ($name:ident, $ty:ty) => {{
        mod storage {
            #[allow(unused_imports)]
            use super::*;
            core::arch::global_asm!(
                concat!(".shared .align {align} .b8 mvmc_", stringify!($name), "[{size}];"),
                align = const core::mem::align_of::<$ty>(),
                size = const core::mem::size_of::<$ty>(),
            );
        }
        let address: u64;
        unsafe {
            core::arch::asm!(
                concat!("cvta.shared.u64 {}, mvmc_", stringify!($name), ";"),
                out(reg64) address,
                options(nostack, pure, nomem)
            );
        }
        address as *mut $ty
    }};
}
pub(crate) use shared;

// CUDA counter updates are relaxed read-modify-writes. The caller owns an
// aligned initialized word and keeps non-atomic accesses across a barrier.
pub(crate) trait AtomicAdd: Copy {
    unsafe fn fetch_add(ptr: *mut Self, value: Self) -> Self;
}

macro_rules! atomic_add_impl {
    ($ty:ty, $atomic:ty) => {
        impl AtomicAdd for $ty {
            #[inline(always)]
            unsafe fn fetch_add(ptr: *mut Self, value: Self) -> Self {
                <$atomic>::from_ptr(ptr).fetch_add(value, Relaxed)
            }
        }
    };
}
atomic_add_impl!(i32, AtomicI32);
atomic_add_impl!(u32, AtomicU32);
atomic_add_impl!(u64, AtomicU64);

#[inline(always)]
pub(crate) unsafe fn atomic_add<T: AtomicAdd>(ptr: *mut T, value: T) -> T {
    T::fetch_add(ptr, value)
}

#[inline(always)]
pub(crate) unsafe fn atomic_sub(ptr: *mut i32, value: i32) -> i32 {
    AtomicI32::from_ptr(ptr).fetch_sub(value, Relaxed)
}

#[inline(always)]
pub(crate) unsafe fn atomic_or(ptr: *mut i32, value: i32) -> i32 {
    AtomicI32::from_ptr(ptr).fetch_or(value, Relaxed)
}

#[inline(always)]
pub(crate) unsafe fn atomic_cas(ptr: *mut i32, expected: i32, value: i32) -> i32 {
    AtomicI32::from_ptr(ptr)
        .compare_exchange(expected, value, Relaxed, Relaxed)
        .unwrap_or_else(|observed| observed)
}

#[inline(always)]
pub(crate) fn fma(x: f64, y: f64, z: f64) -> f64 {
    core::intrinsics::fma(x, y, z)
}

#[inline(always)]
pub(crate) fn sqrt(x: f64) -> f64 {
    core::intrinsics::sqrt(x)
}
