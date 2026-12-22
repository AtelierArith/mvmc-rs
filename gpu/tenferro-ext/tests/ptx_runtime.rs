//! Exercise the Rust device ABI and PTX resource ownership independently of
//! the mVMC kernels. No CUDA toolkit compiler or precompiled test image is used.

use std::rc::Rc;
use tenferro_ext::raw_exec::{
    enqueue_raw_exec, raw_exec_counters, with_kernel_exec, Arg, ModuleCacheStats,
};
use tenferro_gpu::cuda::{CudaDeviceId, CudaEngine};
use tenferro_tensor::{ErrorKind, ValidationKind};

#[path = "../../ptx_test_support.rs"]
mod ptx_test_support;
use ptx_test_support::rust_ptx;

#[test]
#[ignore = "requires CUDA and the nightly Rust nvptx64-nvidia-cuda target"]
fn rust_ptx_survives_enqueue_only_scopes_and_resource_clear() {
    let ptx = rust_ptx();
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let output = with_kernel_exec(&mut engine, "ptx.prepare", |exec| {
        let invalid = ErrorKind::Validation(ValidationKind::InvalidArgument);
        let err = exec.module(ptx, &["bad\0name"]).err().unwrap();
        assert_eq!(err.kind(), invalid);
        assert_eq!(exec.module_cache_stats()?, ModuleCacheStats::default());

        let module = exec.static_module(ptx, &["no_args"])?;
        let again = exec.static_module(ptx, &["no_args"])?;
        assert!(Rc::ptr_eq(&module, &again));
        let kernel = module.function("no_args")?;
        let attrs = kernel.attributes()?;
        assert_eq!(attrs.shared_size_bytes, 0);
        assert!(attrs.max_threads_per_block > 0);
        assert!(attrs.max_dynamic_shared_size_bytes > 0);
        // SAFETY: no_args takes no arguments and touches no memory.
        unsafe { exec.launch(kernel, (1, 1, 1), 1, 0, &[])? };

        let other = exec.static_module(ptx, &["add_args"])?;
        other.function("add_args")?;
        assert!(module.function("add_args").is_err());
        assert!(other.function("no_args").is_err());
        assert_eq!(
            exec.module_cache_stats()?,
            ModuleCacheStats {
                loads: 1,
                hits: 1,
                modules: 1,
                functions: 2,
            }
        );
        let err = exec.module(ptx, &["missing"]).err().unwrap();
        assert_eq!(err.kind(), invalid);
        assert!(err.to_string().contains("missing"));
        exec.alloc_f64(1)
    })
    .unwrap();

    let before = raw_exec_counters();
    for expected_hits in [3, 4] {
        // SAFETY: each call uses one thread and one live FP64 element. The
        // owner and operand outlive both submissions, including on error.
        unsafe {
            enqueue_raw_exec(&mut engine, "ptx.async", |exec| {
                let owned = ptx.to_owned();
                let module = exec.module(&owned, &["add_args"])?;
                drop(owned);
                let stats = exec.module_cache_stats()?;
                assert_eq!((stats.loads, stats.hits), (1, expected_hits));
                let args = [
                    Arg::P(exec.ptr(&output)?),
                    Arg::I(1),
                    Arg::L((1 << 33) + 2),
                    Arg::F(0.25),
                    Arg::D(-8589934592.0),
                ];
                exec.launch(module.function("add_args")?, (1, 1, 1), 1, 0, &args)
            })
        }
        .unwrap();
    }
    assert_eq!((raw_exec_counters() - before).synchronizations, 0);

    // Clearing on another thread must enter the right context and wait for
    // both launches before unloading the image. The operand is still live.
    std::thread::scope(|scope| {
        scope.spawn(|| engine.clear_vendor_resources());
    });
    assert_eq!(engine.vendor_resource_stats().entries, 0);
    let mut result = [0.0_f64];
    with_kernel_exec(&mut engine, "ptx.read", |exec| {
        assert_eq!(exec.module_cache_stats()?, ModuleCacheStats::default());
        exec.module(ptx, &["add_args"])?;
        assert_eq!(exec.module_cache_stats()?.loads, 1);
        // SAFETY: output and result both hold one FP64 element.
        unsafe { exec.download(&mut result, exec.ptr(&output)?) }
    })
    .unwrap();
    // Every addend and partial sum is an exactly representable binary fraction.
    assert!((result[0] - 6.5).abs() <= f64::EPSILON, "{result:?}");
}
