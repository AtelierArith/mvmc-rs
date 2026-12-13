//! Single-stream CUDA execution for device-resident workloads (`cuda` feature).
//!
//! [`with_raw_exec`] opens a tenferro raw session. The session enqueues NVRTC
//! kernels, cuBLAS calls, and copies on the engine's stream. The helper waits
//! for the stream before returning.
//!
//! Engines keep weights and scratch resident in tenferro-owned tensors.
//! [`DeviceBuffer`] records the logical length for the raw kernel ABI.
//! Each session validates the allocation domain when borrowing its address.
//! Tenferro orders deallocation after work on the same stream. Addresses are passed
//! to kernels as 64-bit scalars, which is ABI-identical to a pointer parameter.
//!
//! Compiled modules are cached on the owning engine. Modules retain the runtime
//! and validate its identity at launch. The legacy cuBLAS handles remain
//! context-bound and are intentionally retained until process exit.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use cudarc::cublas::{result as cublas, sys as cublas_sys};
use cudarc::driver::{result as driver, sys as driver_sys};
use tenferro_gpu::cuda::raw::{with_cuda_engine, Session};
use tenferro_gpu::cuda::{CudaRuntime, CudaRuntimeIdentity};
use tenferro_tensor::{
    DotGeneralConfig, Engine, Tensor, TensorDot, TensorRead, TensorWrite, TypedTensor,
};

mod rng;
pub use rng::DeviceRng;
mod f64_linalg;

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

/// Resident tensor storage with the logical byte length seen by kernels.
pub struct DeviceBuffer {
    storage: BufferStorage,
    bytes: usize,
}

enum BufferStorage {
    F32(TypedTensor<f32>),
    F64(TypedTensor<f64>),
    F64Tensor(Tensor),
    I32(TypedTensor<i32>),
}

impl DeviceBuffer {
    fn f64_tensor(&self) -> tenferro_tensor::Result<&Tensor> {
        match &self.storage {
            BufferStorage::F64Tensor(tensor) => Ok(tensor),
            _ => Err(backend(
                "DeviceBuffer::f64_tensor",
                "FP64 resident tensor required",
            )),
        }
    }

    fn f64_tensor_mut(&mut self) -> tenferro_tensor::Result<&mut Tensor> {
        match &mut self.storage {
            BufferStorage::F64Tensor(tensor) => Ok(tensor),
            _ => Err(backend(
                "DeviceBuffer::f64_tensor_mut",
                "FP64 resident tensor required",
            )),
        }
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

/// Whether NVRTC may contract a separately written `a * b + c` into one fused
/// multiply-add. Explicit `fma()` calls always fuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmad {
    /// `--fmad=false`: every written product and sum is rounded separately, so
    /// the result depends only on the operation order in the source.
    Disabled,
    /// NVRTC's default: the compiler may fuse products and sums.
    Enabled,
}

/// A compiled NVRTC module with its functions by name.
pub struct RawModule {
    runtime: CudaRuntimeIdentity,
    source: usize,
    fmad: Fmad,
    kernels: Vec<&'static str>,
    functions: HashMap<&'static str, Function>,
    module: driver_sys::CUmodule,
    context: driver_sys::CUcontext,
    _runtime: CudaRuntime,
    estimated_bytes: usize,
}

/// A function whose owning module is retained by the caller's `RawModule`.
pub struct Function {
    handle: driver_sys::CUfunction,
    runtime: CudaRuntimeIdentity,
}

// SAFETY: modules and functions are immutable CUDA driver handles. Launches are
// restricted to the owning runtime and serialized by its raw scope. Drop pushes
// the retained runtime's context before unloading the module.
unsafe impl Send for RawModule {}
// SAFETY: immutable access only exposes lookup; the engine serializes launches.
unsafe impl Sync for RawModule {}

impl Drop for RawModule {
    fn drop(&mut self) {
        // The runtime retains the context, and every raw
        // scope synchronizes before its caller may release the last reference.
        unsafe {
            if driver_sys::cuCtxPushCurrent_v2(self.context)
                .result()
                .is_ok()
            {
                let _ = driver::module::unload(self.module);
                let mut previous = std::ptr::null_mut();
                let _ = driver_sys::cuCtxPopCurrent_v2(&mut previous);
            }
        }
    }
}

impl RawModule {
    /// Host PTX size used as an estimate for bounded cache accounting.
    pub fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    /// A function of the module.
    pub fn function(&self, name: &str) -> tenferro_tensor::Result<&Function> {
        self.functions
            .get(name)
            .ok_or_else(|| backend("tenferro-ext::raw_exec", format!("no kernel `{name}`")))
    }
}

thread_local! {
    static BLAS: RefCell<Vec<(CudaRuntimeIdentity, usize)>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct ModuleCache(Vec<Arc<RawModule>>);

const MAX_CACHED_MODULES: usize = 16;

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

/// One strided-batched GEMM operand: base address, leading dimension and
/// batch stride (floats).
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    /// Base device address.
    pub ptr: DevPtr,
    /// Leading dimension (floats).
    pub ld: usize,
    /// Batch stride (floats).
    pub stride: usize,
}

impl Mat {
    /// An operand with leading dimension `ld` and batch stride `stride`.
    pub fn new(ptr: DevPtr, ld: usize, stride: usize) -> Self {
        Self { ptr, ld, stride }
    }
}

/// The execution context of one raw scope (see the module docs).
pub struct RawExec<'r, 's> {
    _raw: &'r Session<'s>,
    runtime: CudaRuntime,
    identity: CudaRuntimeIdentity,
    context: driver_sys::CUcontext,
    stream: u64,
    blas: cublas_sys::cublasHandle_t,
    arch: &'r str,
}

impl<'r, 's> RawExec<'r, 's> {
    /// The NVRTC architecture of this device (`compute_XY`).
    pub fn arch(&self) -> &str {
        self.arch
    }

    /// CUDA stream handle, valid only inside this raw scope.
    pub fn stream_handle(&self) -> u64 {
        self.stream
    }

    /// Borrow the active engine's scope for runtime-owned scratch allocations.
    pub fn raw_session(&self) -> &Session<'s> {
        self._raw
    }

    /// Allocate a zero-filled dense f32 buffer.
    pub fn alloc(&self, floats: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self
            ._raw
            .alloc_output::<f32>(&[floats.max(1)])
            .map_err(|e| backend("tenferro-ext::raw_exec::alloc", e.to_string()))?;
        Ok(DeviceBuffer {
            storage: BufferStorage::F32(storage),
            bytes: 4 * floats,
        })
    }

    /// Allocate a zero-filled dense f64 buffer.
    pub fn alloc_f64(&self, n: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self
            ._raw
            .alloc_output::<f64>(&[n.max(1)])
            .map_err(|e| backend("tenferro-ext::raw_exec::alloc_f64", e.to_string()))?;
        Ok(DeviceBuffer {
            storage: BufferStorage::F64(storage),
            bytes: 8 * n,
        })
    }

    pub fn alloc_f64_tensor(&self, shape: &[usize]) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self
            ._raw
            .alloc_output::<f64>(shape)
            .map_err(|e| backend("tenferro-ext::raw_exec::alloc_f64", e.to_string()))?;
        Ok(DeviceBuffer {
            bytes: 8 * shape.iter().product::<usize>(),
            storage: BufferStorage::F64Tensor(Tensor::from_typed(storage)),
        })
    }

    /// Allocate zero-filled storage for a byte-oriented kernel argument.
    ///
    /// Tenferro 0.13 lacks a byte or u32 tensor, so use aligned i32 words as
    /// storage. In particular the cuRAND tape uses those words without any
    /// numeric conversion. Round up the allocation while reporting only its
    /// logical size. A zero-length argument still gets a non-null sentinel.
    pub fn alloc_bytes(&self, nbytes: usize) -> tenferro_tensor::Result<DeviceBuffer> {
        let storage = self
            ._raw
            .alloc_output::<i32>(&[nbytes.div_ceil(4).max(1)])
            .map_err(|e| backend("tenferro-ext::raw_exec::alloc_bytes", e.to_string()))?;
        Ok(DeviceBuffer {
            storage: BufferStorage::I32(storage),
            bytes: nbytes,
        })
    }

    /// The device address of `buffer`, valid for use on this scope's stream.
    pub fn ptr(&self, buffer: &DeviceBuffer) -> tenferro_tensor::Result<DevPtr> {
        let fail = |error: tenferro_tensor::Error| {
            backend("tenferro-ext::raw_exec::ptr", error.to_string())
        };
        let pointer = match &buffer.storage {
            BufferStorage::F32(tensor) => self._raw.tensor_mut(tensor).map_err(fail)?.raw_ptr(),
            BufferStorage::F64(tensor) => self._raw.tensor_mut(tensor).map_err(fail)?.raw_ptr(),
            BufferStorage::F64Tensor(tensor) => self
                ._raw
                .tensor_mut(tensor.as_typed::<f64>().expect("FP64 storage"))
                .map_err(fail)?
                .raw_ptr(),
            BufferStorage::I32(tensor) => self._raw.tensor_mut(tensor).map_err(fail)?.raw_ptr(),
        };
        Ok(pointer as DevPtr)
    }

    /// Compile and cache a module on the owning engine for
    /// `source` with the listed kernels. `source` must be `'static` (its
    /// address keys the cache). `fmad` states whether NVRTC may contract a
    /// separately written product and sum into one FMA; every caller chooses.
    pub fn module(
        &self,
        source: &'static str,
        kernels: &[&'static str],
        fmad: Fmad,
    ) -> tenferro_tensor::Result<Arc<RawModule>> {
        let runtime = self.identity.clone();
        let key = source.as_ptr() as usize;
        let mut cache = self
            ._raw
            .resource(|| Ok(ModuleCache::default()))
            .map_err(|error| backend("tenferro-ext::raw_exec::module", error.to_string()))?;
        if let Some(module) = cache.0.iter().find(|m| {
            m.runtime == runtime && m.source == key && m.fmad == fmad && m.kernels == kernels
        }) {
            return Ok(Arc::clone(module));
        }
        let mut options = cudarc::nvrtc::CompileOptions::default();
        options
            .options
            .push(format!("--gpu-architecture={}", self.arch));
        options.options.push("--std=c++14".into());
        if fmad == Fmad::Disabled {
            options.options.push("--fmad=false".into());
        }
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(source, options)
            .map_err(|e| backend("raw_exec::module", e.to_string()))?;
        let ptx = std::ffi::CString::new(ptx.to_src())
            .map_err(|e| backend("raw_exec::module", e.to_string()))?;
        let estimated_bytes = ptx.as_bytes().len();
        // SAFETY: the raw scope has made this runtime's CUDA context current.
        let module = unsafe { driver::module::load_data(ptx.as_ptr().cast()) }
            .map_err(|e| backend("raw_exec::module", e.to_string()))?;
        let mut functions = HashMap::new();
        for name in kernels {
            let c_name = std::ffi::CString::new(*name)
                .map_err(|e| backend("raw_exec::module", e.to_string()))?;
            let function = unsafe { driver::module::get_function(module, c_name) };
            match function {
                Ok(function) => {
                    functions.insert(
                        *name,
                        Function {
                            handle: function,
                            runtime: runtime.clone(),
                        },
                    );
                }
                Err(e) => {
                    unsafe {
                        let _ = driver::module::unload(module);
                    }
                    return Err(backend("raw_exec::module", e.to_string()));
                }
            }
        }
        let module = Arc::new(RawModule {
            runtime,
            source: key,
            fmad,
            kernels: kernels.to_vec(),
            functions,
            module,
            context: self.context,
            _runtime: self.runtime.clone(),
            estimated_bytes,
        });
        if cache.0.len() >= MAX_CACHED_MODULES {
            self.synchronize()?;
            cache.0.remove(0);
        }
        cache.0.push(Arc::clone(&module));
        Ok(module)
    }

    /// Enqueue `function` with grid/block geometry and dynamic shared memory.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's parameter list, and every address must
    /// stay valid (and in range for the launch) until the scope synchronizes.
    pub unsafe fn launch(
        &self,
        function: &Function,
        grid: (u32, u32, u32),
        block: u32,
        shared: u32,
        args: &[Arg],
    ) -> tenferro_tensor::Result<()> {
        if block == 0 || block > 1024 || grid.0 > i32::MAX as u32 {
            return Err(backend("raw_exec::launch", "invalid CUDA launch geometry"));
        }
        if function.runtime != self.identity {
            return Err(backend(
                "raw_exec::launch",
                "kernel belongs to a different CUDA runtime",
            ));
        }
        let mut params: Vec<*mut std::ffi::c_void> = args
            .iter()
            .map(|arg| match arg {
                Arg::P(v) => (v as *const u64).cast_mut().cast(),
                Arg::I(v) => (v as *const i32).cast_mut().cast(),
                Arg::L(v) => (v as *const i64).cast_mut().cast(),
                Arg::F(v) => (v as *const f32).cast_mut().cast(),
                Arg::D(v) => (v as *const f64).cast_mut().cast(),
            })
            .collect();
        // SAFETY: forwarded ABI and lifetime contract; CUDA copies parameters on enqueue.
        unsafe {
            driver::launch_kernel(
                function.handle,
                (grid.0.max(1), grid.1.max(1), grid.2.max(1)),
                (block, 1, 1),
                shared,
                self.stream as driver_sys::CUstream,
                &mut params,
            )
        }
        .map_err(|e| backend("raw_exec::launch", e.to_string()))
    }

    /// `C = alpha op(A) op(B) + beta C` for column-major `C` `(m, n)`.
    ///
    /// # Safety
    ///
    /// Operand addresses and leading dimensions must describe in-range device
    /// memory that stays valid until the scope synchronizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        &self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: DevPtr,
        lda: usize,
        b: DevPtr,
        ldb: usize,
        beta: f32,
        c: DevPtr,
        ldc: usize,
    ) -> tenferro_tensor::Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        if self.blas.is_null() {
            return Err(backend("raw_exec::gemm", "scope was opened without cuBLAS"));
        }
        // SAFETY: forwarded caller contract; alpha/beta are host scalars
        // (pointer mode host, the handle default).
        unsafe {
            cublas::sgemm(
                self.blas,
                op_a.sys(),
                op_b.sys(),
                m as i32,
                n as i32,
                k as i32,
                &alpha,
                a as *const f32,
                lda.max(1) as i32,
                b as *const f32,
                ldb.max(1) as i32,
                &beta,
                c as *mut f32,
                ldc.max(1) as i32,
            )
        }
        .map_err(|error| backend("tenferro-ext::raw_exec::gemm", error.to_string()))
    }

    /// Strided-batched [`Self::gemm`].
    ///
    /// # Safety
    ///
    /// As [`Self::gemm`], for every batch member.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_batched(
        &self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: Mat,
        b: Mat,
        beta: f32,
        c: Mat,
        batch: usize,
    ) -> tenferro_tensor::Result<()> {
        if m == 0 || n == 0 || batch == 0 {
            return Ok(());
        }
        if self.blas.is_null() {
            return Err(backend(
                "raw_exec::gemm_batched",
                "scope was opened without cuBLAS",
            ));
        }
        // SAFETY: forwarded caller contract.
        unsafe {
            cublas::sgemm_strided_batched(
                self.blas,
                op_a.sys(),
                op_b.sys(),
                m as i32,
                n as i32,
                k as i32,
                &alpha,
                a.ptr as *const f32,
                a.ld.max(1) as i32,
                a.stride as i64,
                b.ptr as *const f32,
                b.ld.max(1) as i32,
                b.stride as i64,
                &beta,
                c.ptr as *mut f32,
                c.ld.max(1) as i32,
                c.stride as i64,
                batch as i32,
            )
        }
        .map_err(|error| backend("tenferro-ext::raw_exec::gemm_batched", error.to_string()))
    }

    /// Copy host data to `dst` in stream order. Pageable sources are staged
    /// by the driver before this returns, so `data` may be dropped after.
    ///
    /// # Safety
    ///
    /// `dst` must have room for `data`.
    pub unsafe fn upload<T: Copy>(&self, dst: DevPtr, data: &[T]) -> tenferro_tensor::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: forwarded caller contract.
        unsafe { driver::memcpy_htod_async(dst, data, self.stream as driver_sys::CUstream) }
            .map_err(|error| backend("tenferro-ext::raw_exec::upload", error.to_string()))?;
        count(|c| {
            c.upload_calls += 1;
            c.upload_bytes += std::mem::size_of_val(data) as u64;
        });
        Ok(())
    }

    /// Copy `src` into `out` after all enqueued work and wait for it.
    ///
    /// # Safety
    ///
    /// `src` must hold at least `out.len()` elements.
    pub unsafe fn download<T: Copy>(
        &self,
        out: &mut [T],
        src: DevPtr,
    ) -> tenferro_tensor::Result<()> {
        if !out.is_empty() {
            // SAFETY: forwarded caller contract.
            unsafe { driver::memcpy_dtoh_async(out, src, self.stream as driver_sys::CUstream) }
                .map_err(|error| backend("tenferro-ext::raw_exec::download", error.to_string()))?;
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
            .map_err(|error| backend("tenferro-ext::raw_exec::zero", error.to_string()))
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
        unsafe { driver::memcpy_dtod_async(dst, src, nbytes, self.stream as driver_sys::CUstream) }
            .map_err(|error| backend("tenferro-ext::raw_exec::copy_device", error.to_string()))
    }

    /// Block until every enqueued operation has completed.
    pub fn synchronize(&self) -> tenferro_tensor::Result<()> {
        count(|c| c.synchronizations += 1);
        // SAFETY: the stream is the scope's captured tenferro stream.
        unsafe { driver::stream::synchronize(self.stream as driver_sys::CUstream) }
            .map_err(|error| backend("tenferro-ext::raw_exec::synchronize", error.to_string()))
    }
}

/// The NVRTC virtual architecture: `TENFERRO_CUDA_ARCH` when set, else the
/// session device's compute capability.
fn cuda_arch<B: Engine + ?Sized>(
    session: &mut B,
    use_cache: bool,
) -> tenferro_tensor::Result<String> {
    if let Ok(arch) = std::env::var("TENFERRO_CUDA_ARCH") {
        if !arch.is_empty() {
            return Ok(arch);
        }
    }
    thread_local! {
        static ARCH: RefCell<Vec<(CudaRuntimeIdentity, String)>> = const { RefCell::new(Vec::new()) };
    }
    let (device, identity) = with_cuda_engine(session, |cuda| {
        (cuda.runtime().device_id(), cuda.runtime_identity())
    })
    .ok_or_else(|| backend("tenferro-ext::raw_exec", "CUDA execution session required"))?;
    if let Some(arch) = use_cache
        .then(|| {
            ARCH.with(|cache| {
                cache
                    .borrow()
                    .iter()
                    .find(|(id, _)| *id == identity)
                    .map(|(_, arch)| arch.clone())
            })
        })
        .flatten()
    {
        return Ok(arch);
    }
    let devices = tenferro_gpu::cuda::cuda_devices().map_err(|error| {
        backend(
            "tenferro-ext::raw_exec",
            format!("device discovery: {error}"),
        )
    })?;
    let info = devices
        .iter()
        .find(|info| info.id() == device)
        .ok_or_else(|| backend("tenferro-ext::raw_exec", "session device not discovered"))?;
    let capability = info.compute_capability();
    let arch = format!("compute_{}{}", capability.major, capability.minor);
    if use_cache {
        ARCH.with(|cache| cache.borrow_mut().push((identity, arch.clone())));
    }
    Ok(arch)
}

fn blas_handle(
    identity: CudaRuntimeIdentity,
) -> tenferro_tensor::Result<cublas_sys::cublasHandle_t> {
    if let Some(handle) = BLAS.with(|cache| {
        cache
            .borrow()
            .iter()
            .find(|(id, _)| *id == identity)
            .map(|(_, handle)| *handle)
    }) {
        return Ok(handle as cublas_sys::cublasHandle_t);
    }
    let handle = cublas::create_handle()
        .map_err(|error| backend("tenferro-ext::raw_exec", format!("cublasCreate: {error}")))?;
    BLAS.with(|cache| cache.borrow_mut().push((identity, handle as usize)));
    Ok(handle)
}

/// Run `f` in one raw scope on the session's CUDA stream (see the module
/// docs). Errors when the session is not a CUDA session.
///
/// `f` must leave no work in flight that references memory it does not own
/// past its return: end with [`RawExec::download`] or
/// [`RawExec::synchronize`] (this function synchronizes again on success and
/// on error, so retained buffers may be dropped by the caller afterwards).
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
/// The caller must retain every allocation and module used by the queued
/// operations until the same stream completes, including on error. The
/// closure must not enqueue operations that depend on temporary host memory.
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
pub fn dot_general_f64_into<B: Engine + ?Sized>(
    session: &mut B,
    lhs: &DeviceBuffer,
    rhs: &DeviceBuffer,
    dot: &DotGeneralConfig,
    out: &mut DeviceBuffer,
) -> tenferro_tensor::Result<()> {
    let lhs = TensorRead::Tensor(lhs.f64_tensor()?);
    let rhs = TensorRead::Tensor(rhs.f64_tensor()?);
    let out = TensorWrite::Tensor(out.f64_tensor_mut()?);
    with_cuda_engine(session, |cuda| {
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
    let arch = cuda_arch(session, use_blas)?;
    let result = with_cuda_engine(session, |cuda| {
        let runtime = cuda.runtime().clone();
        let identity = cuda.runtime_identity();
        cuda.with_raw(label, |raw| {
            Ok((|| -> tenferro_tensor::Result<R> {
                // SAFETY: the stream handle is used only inside this scope.
                let stream = raw.stream().raw_handle();
                let blas = if use_blas {
                    let handle = blas_handle(identity.clone())?;
                    // SAFETY: valid handle and the scope's captured stream.
                    unsafe { cublas::set_stream(handle, stream as cublas_sys::cudaStream_t) }
                        .map_err(|error| backend(label, format!("cublasSetStream: {error}")))?;
                    handle
                } else {
                    std::ptr::null_mut()
                };
                let mut context = std::ptr::null_mut();
                // SAFETY: the provider has entered the captured stream's context.
                unsafe { driver_sys::cuCtxGetCurrent(&mut context).result() }
                    .map_err(|error| backend(label, format!("cuCtxGetCurrent: {error}")))?;
                let mut exec = RawExec {
                    _raw: raw,
                    runtime,
                    identity,
                    context,
                    stream,
                    blas,
                    arch: &arch,
                };
                count(|c| c.scopes += 1);
                let result = f(&mut exec);
                if !wait {
                    return result;
                }
                let synced = exec.synchronize();
                match result {
                    Ok(value) => synced.map(|()| value),
                    Err(error) => Err(error),
                }
            })())
        })
        .map_err(|error| backend(label, error.to_string()))?
    })
    .ok_or_else(|| backend(label, "CUDA execution session required"))?;
    result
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
        // SAFETY: the buffer holds exactly `data.len()` floats; pageable
        // uploads are staged before returning, so `data` may be dropped.
        unsafe { exec.upload(ptr, &self.data)? };
        exec.synchronize()?;
        Ok(buffer)
    }
}
