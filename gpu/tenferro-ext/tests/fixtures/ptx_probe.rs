//! Minimal Rust device module compiled only by the explicit CUDA loader test.
#![no_std]
#![feature(abi_ptx)]

#[no_mangle]
pub unsafe extern "ptx-kernel" fn add_args(out: *mut f64, a: i32, b: i64, c: f32, d: f64) {
    *out += a as f64 + b as f64 + c as f64 + d;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn no_args() {}
