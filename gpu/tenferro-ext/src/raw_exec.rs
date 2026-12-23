//! Single-stream CUDA execution for device-resident workloads (`cuda` feature).
//!
//! [`with_raw_exec`] opens a tenferro raw session. The session enqueues Rust PTX
//! kernels, cuBLAS calls, and copies on the engine's stream. The helper waits
//! for the stream before returning.
//!
//! Engines keep weights and scratch resident in tenferro-owned tensors.
//! [`DeviceBuffer`] records the logical length for the raw kernel ABI.
//! Each session validates the allocation domain when borrowing its address.
//! Propagate tenferro errors directly so callers can inspect the requested byte
//! count and the CUDA cause of a refused allocation.
//! Tenferro orders deallocation after work on the same stream. Addresses are passed
//! to kernels as 64-bit scalars, which is ABI-identical to a pointer parameter.
//!
//! [`RawExec::module`] loads PTX directly through the CUDA driver. The engine's
//! tenferro [`Session::resource`] store retains the images and the cuBLAS and
//! cuSOLVER handles across scopes. For enqueue-only scopes, a reusable stream
//! event protects kernel execution through engine teardown or resource clearing.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use cudarc::cublas::{result as cublas, sys as cublas_sys};
use cudarc::driver::{result as driver, sys as driver_sys};
use tenferro_gpu::cuda::raw::{with_cuda_engine, Session};
use tenferro_gpu::cuda::{CudaRuntime, CudaRuntimeIdentity};
use tenferro_tensor::{
    DotGeneralConfig, Engine, Error, Tensor, TensorDot, TensorRead, TensorScalar, TensorWrite,
    TypedTensor,
};

mod exchange;
pub use exchange::{DeviceExchange, ExchangeLink, ExchangeMetrics};
mod ptx;
pub use ptx::{Function, FunctionAttributes, ModuleCacheStats, RawModule};
mod rng;
pub use rng::DeviceRng;
mod f64_linalg;
mod status;
mod upload;

const DOWNLOAD_F64: &str = "RawExec::download_f64";
const DOWNLOAD_I32: &str = "RawExec::download_i32";

/// Traffic issued through `RawExec` on the calling host thread. These counters do
/// not include transfers or implicit barriers inside CUDA libraries or the provider.
/// Take snapshots around a workload; no process-global reset or contended atomics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawExecCounters {
    pub upload_calls: u64,
    pub upload_bytes: u64,
    pub download_calls: u64,
    pub download_bytes: u64,
    pub synchronizations: u64,
    pub scopes: u64,
}

impl std::ops::Sub for RawExecCounters {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            upload_calls: self.upload_calls - rhs.upload_calls,
            upload_bytes: self.upload_bytes - rhs.upload_bytes,
            download_calls: self.download_calls - rhs.download_calls,
            download_bytes: self.download_bytes - rhs.download_bytes,
            synchronizations: self.synchronizations - rhs.synchronizations,
            scopes: self.scopes - rhs.scopes,
        }
    }
}

thread_local! {
    static COUNTERS: Cell<RawExecCounters> = Cell::new(RawExecCounters::default());
}

/// Snapshot of explicit raw-execution traffic on this thread.
pub fn raw_exec_counters() -> RawExecCounters {
    COUNTERS.with(Cell::get)
}

fn count(f: impl FnOnce(&mut RawExecCounters)) {
    COUNTERS.with(|cell| {
        let mut counters = cell.get();
        f(&mut counters);
        cell.set(counters);
    });
}

/// A device address (bytes).
pub type DevPtr = u64;

/// Byte address of float `index` after `base`.
#[inline]
pub fn at(base: DevPtr, index: usize) -> DevPtr {
    base + 4 * index as u64
}

/// Byte address of `f64` element `index` after `base`.
#[inline]
pub fn at8(base: DevPtr, index: usize) -> DevPtr {
    base + 8 * index as u64
}

fn backend(op: &'static str, message: impl Into<String>) -> tenferro_tensor::Error {
    tenferro_tensor::Error::unsupported(op, message.into())
}

/// Raw driver calls outside tenferro's allocator have the same error contract.
/// Only an explicit allocation has a known requested size.
fn driver_error(
    op: &'static str,
    error: driver::DriverError,
    bytes: Option<usize>,
) -> tenferro_tensor::Error {
    if error.0 == driver_sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
        tenferro_tensor::Error::out_of_memory(op, bytes, error)
    } else {
        tenferro_tensor::Error::runtime_state_source(op, error)
    }
}

fn current_context() -> tenferro_tensor::Result<driver_sys::CUcontext> {
    const OP: &str = "tenferro-ext::raw_exec::cuCtxGetCurrent";
    driver::ctx::get_current()
        .map_err(|error| driver_error(OP, error, None))?
        .ok_or_else(|| Error::runtime_state(OP, "no current CUDA context"))
}

// A nested session on another device temporarily changes the calling
// thread's context. Tenferro holds the runtime's non-reentrant submission
// lock here, so with_current_context cannot reactivate the outer session.
fn require_current(owner: driver_sys::CUcontext, op: &'static str) -> tenferro_tensor::Result<()> {
    if current_context()? != owner {
        return Err(Error::runtime_state(
            op,
            "the owning CUDA context is not current",
        ));
    }
    Ok(())
}

/// Resident tensor storage with the logical byte length seen by kernels.
pub struct DeviceBuffer {
    storage: Tensor,
    bytes: usize,
    layout: BufferLayout,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferLayout {
    // The i32 backing is only for alignment. Raw payloads can include
    // uninitialized padding, even when their byte count is a multiple of four.
    Bytes,
    Vector,
    // Only an explicitly shaped FP64 buffer is a contraction operand.
    Contraction,
}

impl DeviceBuffer {
    fn vector<T: TensorScalar>(storage: TypedTensor<T>, bytes: usize) -> Self {
        Self {
            storage: Tensor::from_typed(storage),
            bytes,
            layout: BufferLayout::Vector,
        }
    }

    fn bytes(storage: TypedTensor<i32>, bytes: usize) -> Self {
        Self {
            storage: Tensor::from_typed(storage),
            bytes,
            layout: BufferLayout::Bytes,
        }
    }

    fn shaped_f64(storage: TypedTensor<f64>) -> Self {
        Self {
            bytes: size_of::<f64>() * storage.n_elements(),
            storage: Tensor::from_typed(storage),
            layout: BufferLayout::Contraction,
        }
    }

    fn f64_tensor(&self) -> tenferro_tensor::Result<&Tensor> {
        (self.layout == BufferLayout::Contraction)
            .then_some(&self.storage)
            .ok_or_else(|| backend("DeviceBuffer::f64_tensor", "FP64 resident tensor required"))
    }

    fn f64_tensor_mut(&mut self) -> tenferro_tensor::Result<&mut Tensor> {
        (self.layout == BufferLayout::Contraction)
            .then_some(&mut self.storage)
            .ok_or_else(|| {
                backend(
                    "DeviceBuffer::f64_tensor_mut",
                    "FP64 resident tensor required",
                )
            })
    }

    // Owned TypedTensor storage is compact column-major. Only initialized
    // numerical allocations can be exported, never an aligned byte buffer.
    fn full<T: TensorScalar>(
        &self,
        len: usize,
        op: &'static str,
    ) -> tenferro_tensor::Result<&TypedTensor<T>> {
        let tensor = self
            .storage
            .as_typed::<T>()
            .filter(|_| self.layout != BufferLayout::Bytes)
            .ok_or_else(|| {
                Error::invalid_argument(
                    op,
                    "buffer",
                    format!("typed {:?} storage required", T::dtype()),
                )
            })?;
        if len == 0
            || tensor.n_elements() != len
            || len.checked_mul(size_of::<T>()) != Some(self.bytes)
        {
            return Err(Error::invalid_argument(
                op,
                "len",
                format!(
                    "requested {len} {:?} elements, need a full nonempty result \
                     ({} elements, {} logical bytes)",
                    T::dtype(),
                    tensor.n_elements(),
                    self.bytes,
                ),
            ));
        }
        Ok(tensor)
    }

    /// Number of f32 elements.
    pub fn len(&self) -> usize {
        self.bytes / std::mem::size_of::<f32>()
    }

    /// Logical size in bytes, excluding padding used by the tensor backing.
    pub fn byte_len(&self) -> usize {
        self.bytes
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

impl std::fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("bytes", &self.bytes)
            .finish()
    }
}

#[cfg(test)]
mod buffer_tests {
    use super::*;

    #[test]
    fn raw_lengths_exclude_padding_and_sentinels() {
        // Host tensors exercise the same consuming constructors without CUDA.
        let words = TypedTensor::from_vec_col_major(vec![2], vec![0_i32; 2]).unwrap();
        let bytes = DeviceBuffer::bytes(words, 5);
        assert_eq!(bytes.byte_len(), 5);
        assert_eq!(bytes.len(), 1);
        assert_eq!(bytes.storage.as_typed::<i32>().unwrap().shape(), &[2]);
        let sentinel = TypedTensor::from_vec_col_major(vec![1], vec![0_f32]).unwrap();
        let sentinel = DeviceBuffer::vector(sentinel, 0);
        assert!(sentinel.is_empty());
        assert_eq!(sentinel.storage.as_typed::<f32>().unwrap().shape(), &[1]);
        for mut buffer in [bytes, sentinel] {
            assert!(buffer.f64_tensor().is_err());
            assert!(buffer.f64_tensor_mut().is_err());
        }
    }

    #[test]
    fn full_f64_results_check_logical_and_physical_extents_before_transfer() {
        let storage = || TypedTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
        let exact = DeviceBuffer::vector(storage(), 16);
        assert_eq!(exact.full::<f64>(2, DOWNLOAD_F64).unwrap().shape(), &[2]);
        assert!(exact.f64_tensor().is_err());
        for len in [0, 1, 3, usize::MAX] {
            assert!(exact.full::<f64>(len, DOWNLOAD_F64).is_err());
        }
        let padded = DeviceBuffer::vector(storage(), 8);
        assert!(padded.full::<f64>(1, DOWNLOAD_F64).is_err());
        assert!(padded.full::<f64>(2, DOWNLOAD_F64).is_err());
        let sentinel = DeviceBuffer::vector(
            TypedTensor::from_vec_col_major([1], vec![0_f64]).unwrap(),
            0,
        );
        assert!(sentinel.full::<f64>(0, DOWNLOAD_F64).is_err());
        assert!(sentinel.full::<f64>(1, DOWNLOAD_F64).is_err());
        let empty = DeviceBuffer::shaped_f64(TypedTensor::from_vec_col_major([0], vec![]).unwrap());
        assert!(empty.full::<f64>(0, DOWNLOAD_F64).is_err());
        let other = DeviceBuffer::vector(
            TypedTensor::from_vec_col_major([2], vec![0_f32; 2]).unwrap(),
            8,
        );
        assert!(other.full::<f64>(1, DOWNLOAD_F64).is_err());
    }

    #[test]
    fn full_i32_results_require_complete_typed_values_even_for_word_aligned_bytes() {
        let words = || TypedTensor::from_vec_col_major([2], vec![i32::MIN, i32::MAX]).unwrap();
        let exact = DeviceBuffer::vector(words(), 8);
        assert_eq!(exact.full::<i32>(2, DOWNLOAD_I32).unwrap().shape(), &[2]);
        for len in [0, 1, 3, usize::MAX] {
            assert!(exact.full::<i32>(len, DOWNLOAD_I32).is_err());
        }
        let sentinel = TypedTensor::from_vec_col_major([1], vec![0_i32]).unwrap();
        let floats = TypedTensor::from_vec_col_major([2], vec![0_f32; 2]).unwrap();
        for buffer in [
            DeviceBuffer::bytes(words(), 8),
            DeviceBuffer::bytes(words(), 5),
            DeviceBuffer::vector(words(), 4),
            DeviceBuffer::vector(sentinel, 0),
            DeviceBuffer::vector(floats, 8),
        ] {
            for len in [0, 1, 2] {
                assert!(buffer.full::<i32>(len, DOWNLOAD_I32).is_err());
            }
        }
    }

    #[test]
    fn only_explicit_shapes_are_contraction_operands() {
        let vector = || TypedTensor::from_vec_col_major(vec![1], vec![0_f64]).unwrap();
        for bytes in [0, size_of::<f64>()] {
            let mut raw = DeviceBuffer::vector(vector(), bytes);
            assert_eq!(raw.byte_len(), bytes);
            assert!(raw.f64_tensor().is_err());
            assert!(raw.f64_tensor_mut().is_err());
        }
        let mut shaped = DeviceBuffer::shaped_f64(vector());
        assert_eq!(shaped.f64_tensor().unwrap().shape(), &[1]);
        assert_eq!(shaped.f64_tensor_mut().unwrap().shape(), &[1]);
        let data = vec![0_f64; 6];
        let original = data.as_ptr();
        let matrix = TypedTensor::from_vec_col_major(vec![2, 3], data).unwrap();
        let shaped = DeviceBuffer::shaped_f64(matrix);
        assert_eq!(shaped.byte_len(), 6 * size_of::<f64>());
        assert_eq!(
            shaped.full::<f64>(6, DOWNLOAD_F64).unwrap().shape(),
            &[2, 3]
        );
        let tensor = shaped.f64_tensor().unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.as_slice::<f64>().unwrap().as_ptr(), original);
    }
}

// The engine can migrate to another worker. Retain the runtime itself
// because its stream and context must still exist when the engine drops
// its vendor resources or explicitly clears them.
struct Blas {
    handle: cublas_sys::cublasHandle_t,
    runtime: CudaRuntime,
}

// SAFETY: the handle is private to one engine. The engine serializes raw
// sessions and only the active session can access the handle. Final release
// activates the owning context, including on a different host thread.
unsafe impl Send for Blas {}
unsafe impl Sync for Blas {}

impl Drop for Blas {
    fn drop(&mut self) {
        let _ = self
            .runtime
            .with_current_context("raw_exec::blas_drop", || {
                // SAFETY: last owner, with the creation context current.
                unsafe { cublas::destroy_handle(self.handle) }
            });
    }
}

/// cuBLAS transpose flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Use the matrix as stored (column-major).
    N,
    /// Use its transpose.
    T,
}

impl Op {
    fn sys(self) -> cublas_sys::cublasOperation_t {
        match self {
            Op::N => cublas_sys::cublasOperation_t::CUBLAS_OP_N,
            Op::T => cublas_sys::cublasOperation_t::CUBLAS_OP_T,
        }
    }
}

/// A kernel argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    /// A device address.
    P(DevPtr),
    /// A 32-bit signed integer.
    I(i32),
    /// A 64-bit signed integer.
    L(i64),
    /// A 32-bit float.
    F(f32),
    /// A 64-bit float.
    D(f64),
}

/// The execution context of one raw scope (see the module docs).
pub struct RawExec<'r, 's> {
    raw: &'r Session<'s>,
    uploads: upload::HostUploads,
    modules: RefCell<Vec<ptx::StaticModule<'s>>>,
    pending_kernels: Cell<bool>,
    identity: CudaRuntimeIdentity,
    context: driver_sys::CUcontext,
    stream: u64,
    runtime: &'r CudaRuntime,
    blas: Option<Arc<Blas>>,
}

impl<'r, 's> RawExec<'r, 's> {
    /// CUDA stream handle, valid only inside this raw scope.
    /// Raw sessions require exclusive use of the stream. In particular,
    /// never start concurrent graph capture through an exported handle.
    pub fn stream_handle(&self) -> u64 {
        self.stream
    }

    // A captured copy or release could be replayed after the host allocation
    // is freed. This applies to the session's pinned download staging as well.
    fn transfer_stream(&self, op: &'static str) -> tenferro_tensor::Result<driver_sys::CUstream> {
        let stream = self.stream as driver_sys::CUstream;
        // SAFETY: the tenferro raw session owns this stream throughout the call.
        let status = unsafe { driver::stream::is_capturing(stream) }
            .map_err(|error| driver_error("cuStreamIsCapturing", error, None))?;
        if status != driver_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::unsupported(
                op,
                "operation cannot be captured in a CUDA graph",
            ));
        }
        Ok(stream)
    }

    /// Allocate a zero-filled dense f32 buffer.
    pub fn alloc(&self, floats: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        self.alloc_vector::<f32>(floats)
    }

    /// Allocate a zero-filled dense f64 buffer.
    pub fn alloc_f64(&self, n: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        self.alloc_vector::<f64>(n)
    }

    /// Allocate an initialized i32 vector. Use [`Self::alloc_bytes`] for
    /// opaque data such as RNG tapes and structs containing padding.
    pub fn alloc_i32(&self, n: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        // A captured zero fill would leave the vector uninitialized until replay.
        self.transfer_stream("RawExec::alloc_i32")?;
        self.alloc_vector::<i32>(n)
    }

    fn alloc_vector<T: TensorScalar>(&self, n: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self.raw.alloc_output::<T>(&[n.max(1)])?;
        Ok(DeviceBuffer::vector(storage, size_of::<T>() * n))
    }

    /// Create a dense FP64 buffer from a complete host slice. Only publish the
    /// tensor after the stream has accepted a write covering every element.
    /// The host slice can be reused as soon as this call returns. Reject
    /// stream capture before allocating, even for the empty sentinel.
    pub fn upload_f64(&self, values: &[f64]) -> tenferro_tensor::Result<DeviceBuffer> {
        self.upload_vector(values)
    }

    /// Create a dense i32 vector from a full host slice with the same source
    /// lifetime and stream capture rules as [`Self::upload_f64`].
    pub fn upload_i32(&self, values: &[i32]) -> tenferro_tensor::Result<DeviceBuffer> {
        self.upload_vector(values)
    }

    fn upload_vector<T: TensorScalar>(
        &self,
        values: &[T],
    ) -> tenferro_tensor::Result<DeviceBuffer> {
        let stream = self.transfer_stream(upload::OP)?;
        if values.is_empty() {
            // The logical length is zero, but kernels still get a non-null
            // initialized sentinel. No host transfer is needed.
            return self.alloc_vector::<T>(0);
        }
        let output = self.raw.alloc_output_uninit::<T>(&[values.len()])?;
        // SAFETY: values supplies one initialized scalar for each element
        // of the exact-sized output allocation. The copy and all subsequent
        // uses are ordered on this session's stream. On submission failure
        // the uninitialized output is dropped without exposing its storage.
        let storage = unsafe {
            self.submit_upload(output.raw_ptr() as DevPtr, values, stream)?;
            output.assume_init()?
        };
        Ok(DeviceBuffer::vector(storage, std::mem::size_of_val(values)))
    }

    pub fn alloc_f64_tensor(&self, shape: &[usize]) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self.raw.alloc_output::<f64>(shape)?;
        Ok(DeviceBuffer::shaped_f64(storage))
    }

    /// Allocate zero-filled storage for a byte-oriented kernel argument.
    ///
    /// Tenferro lacks a byte or u32 tensor, so use aligned i32 words as
    /// storage. In particular the cuRAND tape uses those words without any
    /// numeric conversion. Round up the allocation while reporting only its
    /// logical size. A zero-length argument still gets a non-null sentinel.
    pub fn alloc_bytes(&self, nbytes: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self.raw.alloc_output::<i32>(&[nbytes.div_ceil(4).max(1)])?;
        Ok(DeviceBuffer::bytes(storage, nbytes))
    }

    /// The device address of `buffer`, valid for use on this scope's stream.
    /// Writes through this pointer must preserve initialization of numerical
    /// tensors. Use [`Self::alloc_bytes`] for structs with padding or raw bytes.
    pub fn ptr(&self, buffer: &DeviceBuffer) -> tenferro_tensor::Result<DevPtr> {
        let raw = self.raw;
        let storage = &buffer.storage;
        let pointer = if let Some(tensor) = storage.as_typed::<f64>() {
            raw.tensor_mut(tensor)?.raw_ptr()
        } else if let Some(tensor) = storage.as_typed::<f32>() {
            raw.tensor_mut(tensor)?.raw_ptr()
        } else if let Some(tensor) = storage.as_typed::<i32>() {
            raw.tensor_mut(tensor)?.raw_ptr()
        } else {
            return Err(backend("RawExec::ptr", "unsupported resident tensor dtype"));
        };
        Ok(pointer as DevPtr)
    }

    /// Read a complete nonempty FP64 result on this session's stream.
    /// Tenferro validates the allocation domain, stages the copy in reusable
    /// pinned memory and waits once. The returned vector is column-major.
    /// Reject graph capture before staging. Use [`Self::download`] for
    /// subranges, sentinels or caller-owned output.
    pub fn download_f64(
        &self,
        buffer: &DeviceBuffer,
        len: usize,
    ) -> tenferro_tensor::Result<Vec<f64>> {
        self.download_full(buffer, len, DOWNLOAD_F64)
    }

    /// Read a complete nonempty i32 vector from [`Self::alloc_i32`] or
    /// [`Self::upload_i32`]. Reject raw byte storage even for aligned lengths.
    /// Synchronization and capture restrictions match [`Self::download_f64`].
    pub fn download_i32(
        &self,
        buffer: &DeviceBuffer,
        len: usize,
    ) -> tenferro_tensor::Result<Vec<i32>> {
        self.download_full(buffer, len, DOWNLOAD_I32)
    }

    fn download_full<T: TensorScalar>(
        &self,
        buffer: &DeviceBuffer,
        len: usize,
        op: &'static str,
    ) -> tenferro_tensor::Result<Vec<T>> {
        let source = buffer.full::<T>(len, op)?;
        self.transfer_stream(op)?;
        let tensor = self.raw.download_tensor(source, op)?;
        count(|c| {
            c.download_calls += 1;
            c.download_bytes += buffer.byte_len() as u64;
            c.synchronizations += 1;
        });
        self.completed();
        // The session already returned a column-major host tensor. Export
        // only its vector so there is no second allocation for the shape.
        tensor.into_host_vec().map_err(|e| e.into_parts().1)
    }

    /// Copy `src` into `out` after all enqueued work and wait for it.
    ///
    /// # Safety
    ///
    /// `src` must hold at least `out.len()` elements. Graph capture is unsupported.
    pub unsafe fn download<T: Copy>(
        &self,
        out: &mut [T],
        src: DevPtr,
    ) -> tenferro_tensor::Result<()> {
        if !out.is_empty() {
            // SAFETY: forwarded caller contract.
            unsafe { driver::memcpy_dtoh_async(out, src, self.stream as driver_sys::CUstream) }
                .map_err(|error| driver_error("tenferro-ext::raw_exec::download", error, None))?;
            count(|c| {
                c.download_calls += 1;
                c.download_bytes += std::mem::size_of_val(out) as u64;
            });
        }
        self.synchronize()
    }

    /// Fill `floats` floats at `dst` with zero bytes, in stream order.
    ///
    /// # Safety
    ///
    /// `dst` must have room for `floats` floats.
    pub unsafe fn zero(&self, dst: DevPtr, floats: usize) -> tenferro_tensor::Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { self.zero_bytes(dst, 4 * floats) }
    }

    /// Fill `nbytes` bytes at `dst` with zero, in stream order.
    ///
    /// # Safety
    ///
    /// `dst` must have room for `nbytes` bytes.
    pub unsafe fn zero_bytes(&self, dst: DevPtr, nbytes: usize) -> tenferro_tensor::Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: forwarded caller contract.
        unsafe { driver::memset_d8_async(dst, 0, nbytes, self.stream as driver_sys::CUstream) }
            .map_err(|error| driver_error("tenferro-ext::raw_exec::zero", error, None))
    }

    /// Enqueue a device-to-device copy on the engine's stream.
    ///
    /// # Safety
    /// Both non-overlapping ranges must belong to this context, cover `nbytes`,
    /// and remain alive until the scope synchronizes.
    pub unsafe fn copy_device(
        &self,
        dst: DevPtr,
        src: DevPtr,
        nbytes: usize,
    ) -> tenferro_tensor::Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        // SAFETY: the caller supplies live addresses on this session's stream.
        unsafe {
            self.raw.copy_bytes(
                dst as *mut std::ffi::c_void,
                src as *const std::ffi::c_void,
                nbytes,
                "tenferro-ext::raw_exec::copy_device",
            )
        }
    }

    /// Block until every enqueued operation has completed.
    pub fn synchronize(&self) -> tenferro_tensor::Result<()> {
        count(|c| c.synchronizations += 1);
        self.raw.synchronize()?;
        self.completed();
        Ok(())
    }

    // Only a successful wait establishes that all queued work has retired.
    fn completed(&self) {
        self.uploads.completed();
        self.pending_kernels.set(false);
    }
}

impl Drop for RawExec<'_, '_> {
    fn drop(&mut self) {
        // Normally empty after the wait or successful async handoff. Protect
        // queued work even if the submitting closure unwinds.
        let _ = self.defer_uploads();
        let _ = self.defer_kernels();
    }
}

/// Run `f` in one raw scope on the session's CUDA stream (see the module
/// docs). Errors when the session is not a CUDA session.
///
/// The scope attempts a final stream wait on success and error. A submission
/// error takes precedence if both steps fail. Keep all queued operands alive
/// through completion. [`RawExec::upload`] finishes reading its host inputs
/// during the call, independently of that final wait.
pub fn with_raw_exec<B, R>(
    session: &mut B,
    label: &'static str,
    f: impl FnOnce(&mut RawExec<'_, '_>) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R>
where
    B: Engine + ?Sized,
{
    with_raw_exec_impl(session, label, true, true, f)
}

/// Run a kernel-only scope without creating or caching a cuBLAS handle.
pub fn with_kernel_exec<B, R>(
    session: &mut B,
    label: &'static str,
    f: impl FnOnce(&mut RawExec<'_, '_>) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R>
where
    B: Engine + ?Sized,
{
    with_raw_exec_impl(session, label, false, true, f)
}

/// Enqueue raw work and release the engine borrow without waiting for the
/// stream. This allows a public tenferro operation to follow on that stream.
///
/// # Safety
/// The caller must retain every allocation used by queued operations until
/// the same stream completes, including on error. The engine retains the PTX
/// modules until the submitted kernels have completed. Keep the engine's
/// vendor resources until queued BLAS and solver calls finish.
/// [`RawExec::upload`] finishes reading
/// the host source before it returns, even in this non-waiting scope.
pub unsafe fn enqueue_raw_exec<B, R>(
    session: &mut B,
    label: &'static str,
    f: impl FnOnce(&mut RawExec<'_, '_>) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R>
where
    B: Engine + ?Sized,
{
    with_raw_exec_impl(session, label, true, false, f)
}

/// Submit a contraction between shaped resident FP64 buffers.
///
/// All three buffers must belong to the session's CUDA runtime, including
/// zero-element inputs and destinations.
pub fn dot_general_f64_into<B: Engine + ?Sized>(
    session: &mut B,
    lhs: &DeviceBuffer,
    rhs: &DeviceBuffer,
    dot: &DotGeneralConfig,
    out: &mut DeviceBuffer,
) -> tenferro_tensor::Result<()> {
    let lhs = TensorRead::Tensor(lhs.f64_tensor()?);
    let rhs = TensorRead::Tensor(rhs.f64_tensor()?);
    let empty = out.is_empty();
    // A view destination would stage a full product and copy it back on CUDA.
    let out = TensorWrite::Tensor(out.f64_tensor_mut()?);
    with_cuda_engine(session, |cuda| {
        // tenferro 0.15.1 skips the destination check when zero_into has
        // nothing to fill. A foreign allocation must not trigger cuBLAS replay.
        if empty && out.as_read().allocation_domain() != Some(cuda.runtime().allocation_domain_id())
        {
            return Err(Error::runtime_state(
                "dot_general_f64_into",
                "expected an output allocated by this CUDA runtime",
            ));
        }
        cuda.dot_general_read_into(lhs, rhs, dot, out)
    })
    .ok_or_else(|| backend("dot_general_f64_into", "CUDA execution session required"))?
}

fn with_raw_exec_impl<B, R>(
    session: &mut B,
    label: &'static str,
    use_blas: bool,
    wait: bool,
    f: impl FnOnce(&mut RawExec<'_, '_>) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R>
where
    B: Engine + ?Sized,
{
    with_cuda_engine(session, |cuda| {
        let identity = cuda.runtime_identity();
        let runtime = cuda.runtime().clone();
        cuda.with_raw(label, |raw| {
            // SAFETY: the stream handle is used only inside this scope.
            let stream = raw.stream().raw_handle();
            let blas = if use_blas {
                // Clone the owner and release the vendor-store guard before
                // the scope can request a second resource (e.g. cuSOLVER).
                let blas = Arc::clone(&*raw.resource(|| {
                    let handle = cublas::create_handle().map_err(status::blas("cublasCreate"))?;
                    Ok(Arc::new(Blas {
                        handle,
                        runtime: runtime.clone(),
                    }))
                })?);
                // SAFETY: valid handle and the scope's captured stream.
                unsafe { cublas::set_stream(blas.handle, stream as cublas_sys::cudaStream_t) }
                    .map_err(status::blas("cublasSetStream"))?;
                Some(blas)
            } else {
                None
            };
            let mut exec = RawExec {
                raw,
                uploads: Default::default(),
                modules: RefCell::new(Vec::new()),
                pending_kernels: Cell::new(false),
                identity,
                context: current_context()?,
                runtime: &runtime,
                stream,
                blas,
            };
            count(|c| c.scopes += 1);
            let result = f(&mut exec);
            let completed = if wait {
                exec.synchronize()
            } else {
                exec.defer_uploads().and_then(|()| exec.defer_kernels())
            };
            result.and_then(|value| completed.map(|()| value))
        })
    })
    .ok_or_else(|| backend(label, "CUDA execution session required"))?
}

/// Alignment of arena entries (floats; 256 bytes, enough for vector loads
/// and cuBLAS's preferred operand alignment).
pub const ARENA_ALIGN: usize = 64;

/// Round `floats` up to [`ARENA_ALIGN`].
#[inline]
pub fn align(floats: usize) -> usize {
    floats.div_ceil(ARENA_ALIGN) * ARENA_ALIGN
}

/// Host staging of one weight arena: tensors are appended at aligned
/// offsets, then uploaded as one device allocation ([`Self::upload`]).
#[derive(Default)]
pub struct ArenaBuilder {
    data: Vec<f32>,
}

impl ArenaBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `values` and return their float offset.
    pub fn push(&mut self, values: &[f32]) -> usize {
        let offset = self.data.len();
        self.data.extend_from_slice(values);
        self.data.resize(align(self.data.len()), 0.0);
        offset
    }

    /// Append the transpose of column-major `(rows, cols)` `values` (i.e.
    /// store it column-major as `(cols, rows)`) and return its offset.
    pub fn push_transposed(&mut self, values: &[f32], rows: usize, cols: usize) -> usize {
        debug_assert_eq!(values.len(), rows * cols);
        use rayon::prelude::*;
        let offset = self.data.len();
        self.data.resize(offset + rows * cols, 0.0);
        const BLOCK: usize = 64;
        // Each task fills BLOCK destination columns (source rows r0..).
        self.data[offset..]
            .par_chunks_mut(cols * BLOCK)
            .enumerate()
            .for_each(|(block, dst)| {
                let r0 = block * BLOCK;
                let r1 = (r0 + BLOCK).min(rows);
                for c0 in (0..cols).step_by(BLOCK) {
                    for c in c0..(c0 + BLOCK).min(cols) {
                        for r in r0..r1 {
                            dst[c + cols * (r - r0)] = values[r + rows * c];
                        }
                    }
                }
            });
        self.data.resize(align(self.data.len()), 0.0);
        offset
    }

    /// Append parts given row-major `(inp, out_k)` (i.e. column-major
    /// `(out_k, inp)`), stacked along the output axis into one column-major
    /// `(sum out_k, inp)` matrix, and return its offset.
    pub fn push_stacked(&mut self, parts: &[(&[f32], usize)], inp: usize) -> usize {
        let offset = self.data.len();
        let rows: usize = parts.iter().map(|(_, out)| out).sum();
        self.data.reserve(rows * inp);
        for i in 0..inp {
            for (values, out) in parts {
                debug_assert_eq!(values.len(), out * inp);
                self.data.extend_from_slice(&values[i * out..(i + 1) * out]);
            }
        }
        self.data.resize(align(self.data.len()), 0.0);
        offset
    }

    /// The staged floats (aligned padding included).
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Floats staged so far.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether nothing is staged.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Allocate a device buffer and copy the staged data into it.
    pub fn upload(self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<DeviceBuffer> {
        let buffer = exec.alloc(self.data.len())?;
        let ptr = exec.ptr(&buffer)?;
        // SAFETY: the buffer holds exactly `data.len()` ready host floats.
        unsafe { exec.upload(ptr, &self.data)? };
        exec.synchronize()?;
        Ok(buffer)
    }
}
