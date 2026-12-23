//! Rust PTX on tenferro's stream. The 0.15.1 raw module API accepts CUDA
//! source for NVRTC. It cannot load PTX produced by the Rust device build.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::CString;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use cudarc::driver::{result as driver, sys};
use tenferro_gpu::cuda::{raw::CudaResourceGuard, CudaRuntime, CudaRuntimeIdentity};
use tenferro_tensor::{Error, Result};

use super::{backend, current_context, driver_error, Arg, RawExec};

const MODULE: &str = "RawExec::module";

// A nested session on another device temporarily changes the calling
// thread's context. Tenferro holds the runtime's non-reentrant submission
// lock here, so with_current_context cannot reactivate the outer session.
fn require_current(owner: sys::CUcontext, op: &'static str) -> Result<()> {
    if current_context()? != owner {
        return Err(Error::runtime_state(
            op,
            "the PTX owner's CUDA context is not current",
        ));
    }
    Ok(())
}

/// CUDA driver attributes of the compiled function on this device. Static
/// shared bytes are additional to the dynamic bytes specified at launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionAttributes {
    pub shared_size_bytes: u32,
    pub max_dynamic_shared_size_bytes: u32,
    pub max_threads_per_block: u32,
    pub num_regs: u32,
    pub local_size_bytes: u32,
}

/// Activity of the engine's PTX cache since initialization or resource clearing.
/// Reusing a static handle within one scope bypasses this cache altogether.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModuleCacheStats {
    pub loads: u64,
    pub hits: u64,
    pub modules: usize,
    pub functions: usize,
}

/// An export list tied to the raw CUDA session that resolved it.
/// The owning engine retains the loaded image even when this handle is dropped.
///
/// ```compile_fail
/// use tenferro_ext::raw_exec::{with_kernel_exec, RawModule};
/// use tenferro_gpu::cuda::CudaEngine;
///
/// fn escape(engine: &mut CudaEngine) -> tenferro_tensor::Result<RawModule<'_>> {
///     with_kernel_exec(engine, "escape", |exec| exec.module("ptx", &["entry"]))
/// }
/// ```
pub struct RawModule<'s> {
    runtime: CudaRuntimeIdentity,
    context: sys::CUcontext,
    functions: Functions,
    // Module use is restricted to the raw scope and its submitting thread.
    _scope: PhantomData<(&'s (), *const ())>,
}

/// A kernel borrowed from a live session's export list.
#[derive(Clone, Copy)]
pub struct Function<'m, 's> {
    module: &'m RawModule<'s>,
    handle: sys::CUfunction,
}

impl<'s> RawModule<'s> {
    /// Look up a kernel requested at module acquisition. Exports requested
    /// by another caller of the same image remain private to that caller.
    pub fn function(&self, name: &str) -> Result<Function<'_, 's>> {
        let handle = self.functions.get(name).copied().ok_or_else(|| {
            Error::invalid_argument(
                MODULE,
                "kernel",
                format!("kernel `{name}` was not requested when loading this module"),
            )
        })?;
        Ok(Function {
            module: self,
            handle,
        })
    }
}

impl Function<'_, '_> {
    /// Query the loaded function with `cuFuncGetAttribute`. This does not
    /// opt into a larger dynamic shared-memory allocation.
    pub fn attributes(&self) -> Result<FunctionAttributes> {
        use sys::CUfunction_attribute_enum::*;
        require_current(self.module.context, "cuFuncGetAttribute")?;
        let get = |attribute| {
            // SAFETY: this function borrows a live handle on its owning session.
            let value = unsafe { driver::function::get_function_attribute(self.handle, attribute) }
                .map_err(|error| driver_error("cuFuncGetAttribute", error, None))?;
            u32::try_from(value).map_err(|_| {
                Error::runtime_state("cuFuncGetAttribute", "negative kernel resource limit")
            })
        };
        Ok(FunctionAttributes {
            shared_size_bytes: get(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            max_dynamic_shared_size_bytes: get(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)?,
            max_threads_per_block: get(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            num_regs: get(CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            local_size_bytes: get(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
        })
    }
}

type Functions = HashMap<Arc<str>, sys::CUfunction>;

struct Image {
    ptx: Cow<'static, str>,
    module: sys::CUmodule,
    functions: Functions,
}

fn validate_kernels(kernels: &[&str]) -> Result<()> {
    for &name in kernels {
        if name.is_empty() || name.contains('\0') {
            return Err(Error::invalid_argument(
                MODULE,
                "kernels",
                "kernel name must be nonempty and contain no NUL bytes",
            ));
        }
    }
    Ok(())
}

fn image_data(ptx: &str) -> Result<CString> {
    if ptx.trim().is_empty() {
        return Err(Error::invalid_argument(MODULE, "ptx", "empty PTX module"));
    }
    CString::new(ptx).map_err(|_| Error::invalid_argument(MODULE, "ptx", "PTX contains a NUL byte"))
}

impl Image {
    fn exports(&mut self, kernels: &[&str], context: sys::CUcontext) -> Result<Functions> {
        let mut selected = Functions::with_capacity(kernels.len());
        for &kernel in kernels {
            if let Some((name, &function)) = self.functions.get_key_value(kernel) {
                selected.insert(Arc::clone(name), function);
                continue;
            }
            require_current(context, MODULE)?;
            let symbol = CString::new(kernel)
                .map_err(|_| Error::invalid_argument(MODULE, "kernels", "invalid kernel name"))?;
            // SAFETY: this engine owns the loaded image and has activated its context.
            let function =
                unsafe { driver::module::get_function(self.module, symbol) }.map_err(|error| {
                    if error.0 == sys::CUresult::CUDA_ERROR_NOT_FOUND {
                        Error::invalid_argument(
                            MODULE,
                            "kernels",
                            format!("kernel entry point `{kernel}` not found in compiled module"),
                        )
                    } else {
                        driver_error("cuModuleGetFunction", error, None)
                    }
                })?;
            let name = Arc::<str>::from(kernel);
            self.functions.insert(Arc::clone(&name), function);
            selected.insert(name, function);
        }
        Ok(selected)
    }
}

struct ModuleCache {
    runtime: CudaRuntime,
    images: Vec<Image>,
    hits: u64,
    completion: Option<sys::CUevent>,
    untracked: bool,
}

// SAFETY: CUDA module, function and event handles may migrate with the engine.
// The cache is private to a single engine. Tenferro serializes access through
// Session::resource and the owning runtime activates its context on teardown.
unsafe impl Send for ModuleCache {}
unsafe impl Sync for ModuleCache {}

impl ModuleCache {
    fn image<'a>(
        &mut self,
        ptx: &'a str,
        context: sys::CUcontext,
        retain: impl FnOnce(&'a str) -> Cow<'static, str>,
    ) -> Result<&mut Image> {
        // Production uses a fixed set of static images. Compare their addresses
        // first to avoid hashing or copying the entire PTX on every raw scope.
        if let Some(index) = self
            .images
            .iter()
            .position(|image| std::ptr::eq(image.ptx.as_ref(), ptx) || image.ptx == ptx)
        {
            self.hits += 1;
            return Ok(&mut self.images[index]);
        }
        require_current(context, MODULE)?;
        let data = image_data(ptx)?;
        let ptx = retain(ptx);
        // SAFETY: the driver reads the NUL-terminated image synchronously
        // while the raw session's context is current.
        let module = unsafe { driver::module::load_data(data.as_ptr().cast()) }
            .map_err(|error| driver_error("cuModuleLoadData", error, None))?;
        let index = self.images.len();
        self.images.push(Image {
            ptx,
            module,
            functions: HashMap::new(),
        });
        Ok(&mut self.images[index])
    }

    fn record(&mut self, stream: sys::CUstream) -> Result<()> {
        // One non-timing event per engine covers every previous submission on
        // this stream. A failed record cannot prove the last kernel completed.
        self.untracked = true;
        let event = match self.completion {
            Some(event) => event,
            None => {
                let event = driver::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)
                    .map_err(|error| driver_error("cuEventCreate", error, None))?;
                self.completion = Some(event);
                event
            }
        };
        // SAFETY: this cache and the current raw scope share one runtime.
        unsafe { driver::event::record(event, stream) }
            .map_err(|error| driver_error("cuEventRecord", error, None))?;
        self.untracked = false;
        Ok(())
    }
}

impl Drop for ModuleCache {
    fn drop(&mut self) {
        if self.images.is_empty() {
            return;
        }
        // Never unload against a foreign context or with unproven completion.
        // This is the only wait for enqueue-only scopes. Keep the runtime
        // alive through the last unload, even after migration to another worker.
        let _ = self
            .runtime
            .with_current_context("raw_exec::module_drop", || {
                if let Some(event) = self.completion {
                    // SAFETY: last owner, with the event's context current.
                    let completed = unsafe { driver::event::synchronize(event) }.is_ok();
                    // SAFETY: no more event submissions are possible.
                    let _ = unsafe { driver::event::destroy(event) };
                    if !completed {
                        return;
                    }
                }
                if !self.untracked {
                    for image in &self.images {
                        // SAFETY: the last launch has retired and this scope owns
                        // the only remaining references to the module.
                        let _ = unsafe { driver::module::unload(image.module) };
                    }
                }
            });
    }
}

pub(super) struct StaticModule<'s> {
    ptx: &'static str,
    kernels: &'static [&'static str],
    module: Rc<RawModule<'s>>,
}

impl<'s> RawExec<'_, 's> {
    fn module_cache(&self) -> Result<CudaResourceGuard<'_, ModuleCache>> {
        self.raw.resource(|| {
            Ok(ModuleCache {
                runtime: self.runtime.clone(),
                images: Vec::new(),
                hits: 0,
                completion: None,
                untracked: false,
            })
        })
    }

    /// Driver loads and hits for this engine. Clearing the engine's vendor
    /// resources drops the cache and resets its counters.
    pub fn module_cache_stats(&self) -> Result<ModuleCacheStats> {
        let cache = self.module_cache()?;
        Ok(ModuleCacheStats {
            loads: cache.images.len() as u64,
            hits: cache.hits,
            modules: cache.images.len(),
            functions: cache.images.iter().map(|image| image.functions.len()).sum(),
        })
    }

    fn resolve<'a>(
        &self,
        ptx: &'a str,
        kernels: &[&str],
        retain: impl FnOnce(&'a str) -> Cow<'static, str>,
    ) -> Result<RawModule<'s>> {
        validate_kernels(kernels)?;
        let mut cache = self.module_cache()?;
        let functions = cache
            .image(ptx, self.context, retain)?
            .exports(kernels, self.context)?;
        Ok(RawModule {
            functions,
            runtime: self.identity.clone(),
            context: self.context,
            _scope: PhantomData,
        })
    }

    /// Load Rust-generated PTX in the current CUDA context and resolve only
    /// the requested entry points. Equal PTX bytes share one loaded image
    /// until the engine clears its vendor resources. Contraction and target
    /// architecture are encoded in the PTX by the device build.
    /// A new image or symbol requires the owning context to be current.
    pub fn module(&self, ptx: &str, kernels: &[&str]) -> Result<RawModule<'s>> {
        self.resolve(ptx, kernels, |source| Cow::Owned(source.to_owned()))
    }

    /// Reuse the same export list within a scope as well as the engine's PTX
    /// image across scopes. Static PTX requires no retained host-side copy.
    pub fn static_module(
        &self,
        ptx: &'static str,
        kernels: &'static [&'static str],
    ) -> Result<Rc<RawModule<'s>>> {
        let mut modules = self.modules.borrow_mut();
        if let Some(entry) = modules.iter().find(|entry| {
            (std::ptr::eq(entry.ptx, ptx) || entry.ptx == ptx)
                && (std::ptr::eq(entry.kernels, kernels) || entry.kernels == kernels)
        }) {
            return Ok(Rc::clone(&entry.module));
        }
        let module = Rc::new(self.resolve(ptx, kernels, Cow::Borrowed)?);
        modules.push(StaticModule {
            ptx,
            kernels,
            module: Rc::clone(&module),
        });
        Ok(module)
    }

    pub(super) fn defer_kernels(&self) -> Result<()> {
        if self.pending_kernels.get() {
            self.module_cache()?.record(self.stream as sys::CUstream)?;
            self.pending_kernels.set(false);
        }
        Ok(())
    }

    /// Enqueue `function` with grid/block geometry and dynamic shared memory.
    ///
    /// # Safety
    ///
    /// `args` must match the kernel's parameter list and every address must
    /// stay valid and in range until the stream completes. The raw session
    /// must have exclusive stream access and its context must be current.
    /// Graph capture is unsupported.
    pub unsafe fn launch(
        &self,
        function: Function<'_, '_>,
        grid: (u32, u32, u32),
        block: u32,
        shared: u32,
        args: &[Arg],
    ) -> Result<()> {
        if block == 0 || block > 1024 || grid.0 > i32::MAX as u32 {
            return Err(backend("raw_exec::launch", "invalid CUDA launch geometry"));
        }
        if function.module.runtime != self.identity {
            return Err(backend(
                "raw_exec::launch",
                "kernel belongs to a different CUDA runtime",
            ));
        }
        let mut params = args
            .iter()
            .map(|arg| match arg {
                Arg::P(v) => (v as *const u64).cast_mut().cast(),
                Arg::I(v) => (v as *const i32).cast_mut().cast(),
                Arg::L(v) => (v as *const i64).cast_mut().cast(),
                Arg::F(v) => (v as *const f32).cast_mut().cast(),
                Arg::D(v) => (v as *const f64).cast_mut().cast(),
            })
            .collect::<Vec<_>>();
        self.pending_kernels.set(true);
        // SAFETY: forwarded ABI and lifetime contract. CUDA copies the
        // parameters on enqueue. The cache retains the image through completion.
        unsafe {
            driver::launch_kernel(
                function.handle,
                (grid.0.max(1), grid.1.max(1), grid.2.max(1)),
                (block, 1, 1),
                shared,
                self.stream as sys::CUstream,
                &mut params,
            )
        }
        .map_err(|error| driver_error("cuLaunchKernel", error, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_tensor::{ErrorKind, ValidationKind};

    #[test]
    fn rejects_empty_or_truncated_inputs_before_loading() {
        let invalid = ErrorKind::Validation(ValidationKind::InvalidArgument);
        for ptx in ["", "    \n", "before\0after"] {
            assert_eq!(image_data(ptx).unwrap_err().kind(), invalid);
        }
        for kernel in ["", "first\0second"] {
            assert_eq!(
                validate_kernels(&["valid", kernel]).unwrap_err().kind(),
                invalid
            );
        }
        assert_eq!(image_data("image").unwrap().as_bytes_with_nul(), b"image\0");
        validate_kernels(&[]).unwrap();
    }
}
