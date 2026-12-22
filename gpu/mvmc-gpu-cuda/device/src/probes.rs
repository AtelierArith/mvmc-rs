//! Arithmetic policy and module lifetime probes.

use core::arch::nvptx::{_block_idx_x, _thread_idx_x};

// (1 + 2^-30) * (1 - 2^-30) - 1 distinguishes ordinary Rust operations
// (zero) from an explicit fused multiply-add (-2^-60). Read the operands
// at run time so the test observes the driver JIT as well as rustc.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn fmad_probe(input: *const f64, out: *mut f64) {
    if _block_idx_x() == 0 && _thread_idx_x() == 0 {
        *out = *input * *input.add(1) + *input.add(2);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn fused_probe(input: *const f64, out: *mut f64) {
    if _block_idx_x() == 0 && _thread_idx_x() == 0 {
        *out = core::intrinsics::fma(*input, *input.add(1), *input.add(2));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn retain_test_module() {}
