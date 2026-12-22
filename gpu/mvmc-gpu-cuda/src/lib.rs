//! Device-resident CUDA GPU Opt and PhysCal for mvmc-rs (Julia GPU contract).
//!
//! * [`opt::run_gpu_para_opt_from_namelist`] runs the resident walker-ensemble optimizer.
//! * [`physcal::run_gpu_phys_cal_from_namelist`] runs the resident fixed-parameter PhysCal.
//! * [`interval`] holds the batched interval sampler kernels shared by both runners.
//! * [`versions`] queries driver / CUDA / NVRTC / cuBLAS / cuSOLVER versions by `dlopen`.
//!
//! `mvmc-core` provides input parsing, validation, parameter I/O and the Lanczos support audit
//! and stationary-point solver. The CPU C-order
//! runner stays the parity reference and nothing here changes its RNG draw order.

#[cfg(test)]
mod device_tests;
mod dh;
pub mod grand_canonical;
pub mod interval;
#[cfg(test)]
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
pub mod opt;
mod twist;
pub use opt::physcal;
pub mod pfaffian;
pub mod stabilized;
pub mod versions;

use tenferro_ext::raw_exec::{RawExec, RawModule};

/// Borrow the component-first [real, imaginary] lanes of a dense host array.
fn interleaved(values: &[num_complex::Complex64]) -> Result<&[f64], String> {
    tenferro_tensor::TypedTensorView::from_col_major(&[values.len()], values)
        .and_then(|view| view.as_real_view())
        .and_then(|view| view.as_slice())
        .map_err(cuda_error)
}

/// Borrow the complex entries in an interleaved host range. tenferro checks
/// that the entire backing slice contains a whole number of complex scalars.
fn complex_pairs(lanes: &[f64]) -> tenferro_tensor::Result<&[num_complex::Complex64]> {
    tenferro_tensor::TypedTensorView::from_col_major(&[2, lanes.len() / 2], lanes)?
        .as_complex_view()?
        .as_slice()
}

#[test]
fn complex_pairs_borrow_exact_ranges_in_component_order() {
    use num_complex::Complex64 as C;
    let input = [99., 1., -2., -3., -0., f64::INFINITY, f64::NAN, 42.];
    let lanes = &input[1..7];
    let pairs = complex_pairs(lanes).unwrap();
    assert_eq!(pairs.as_ptr(), lanes.as_ptr().cast::<C>());
    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[0], C::new(1., -2.));
    assert_eq!(pairs[1].re, -3.);
    assert!(pairs[1].im.is_sign_negative() && pairs[1].im == 0.);
    assert!(pairs[2].re.is_infinite() && pairs[2].im.is_nan());
    let borrowed = interleaved(pairs).unwrap();
    assert_eq!(borrowed.as_ptr(), lanes.as_ptr());
    assert_eq!(borrowed.len(), lanes.len());
    assert!(complex_pairs(&[]).unwrap().is_empty());
    assert!(interleaved(&[]).unwrap().is_empty());
    assert!(complex_pairs(&lanes[..5]).is_err());
}

/// Keep the allocation size when a split worker returns a string. The device
/// allocator includes it in the cause, but the pinned host driver error omits it.
fn cuda_error(error: tenferro_tensor::Error) -> String {
    let message = error.to_string();
    if let Some(bytes) = error.requested_bytes() {
        let size = format!("{bytes} bytes");
        if !message.contains(&size) {
            return format!("{message} (requested {size})");
        }
    }
    message
}

#[test]
fn split_oom_diagnostic_retains_requested_bytes_and_cause() {
    use tenferro_tensor::Error;
    let allocation = |bytes| {
        Error::out_of_memory(
            "pinned exchange",
            bytes,
            std::io::Error::other("driver exhausted"),
        )
    };
    let error = cuda_error(allocation(Some(4096)));
    assert!(error.contains("pinned exchange"));
    assert!(error.contains("driver exhausted"));
    assert!(error.contains("4096 bytes"));

    let device = Error::out_of_memory(
        "device",
        Some(4096),
        std::io::Error::other("out of device memory while requesting 4096 bytes"),
    );
    for error in [
        allocation(None),
        device,
        Error::runtime_state("worker", "disconnected"),
    ] {
        let original = error.to_string();
        assert_eq!(cuda_error(error), original);
    }
}

/// An allocation failure on either device can disconnect its partner.
/// Keep the original diagnostic even when the partner also returns an error.
fn split_result<T, U>(
    root: Result<T, String>,
    peer: std::thread::Result<Result<U, String>>,
    panic_message: &str,
) -> Result<T, String> {
    match (root, peer.unwrap_or_else(|_| Err(panic_message.into()))) {
        (Err(a), Err(b)) => Err(format!("NSplitSize=2 root: {a}, peer: {b}")),
        (Err(e), _) | (_, Err(e)) => Err(e),
        (Ok(result), Ok(_)) => Ok(result),
    }
}

#[test]
fn split_preserves_both_allocation_and_disconnect_diagnostics() {
    let combine = split_result::<usize, ()>;
    let oom = "out of memory allocating 4096 bytes";
    let closed = "peer disconnected";
    for (root, peer) in [(oom, closed), (closed, oom)] {
        let error = combine(Err(root.into()), Ok(Err(peer.into())), "panic").unwrap_err();
        assert_eq!(error, format!("NSplitSize=2 root: {root}, peer: {peer}"));
    }
    assert_eq!(combine(Ok(2), Ok(Ok(())), "panic"), Ok(2));
    assert_eq!(
        combine(Err(oom.into()), Ok(Ok(())), "panic").unwrap_err(),
        oom
    );
    assert_eq!(
        combine(Ok(2), Ok(Err(oom.into())), "panic").unwrap_err(),
        oom
    );
    assert_eq!(
        combine(Ok(2), Err(Box::new(())), "peer panic").unwrap_err(),
        "peer panic"
    );
}

/// Read the selected device before entering a raw scope. The runtime holds a
/// non-reentrant submission lock in that scope. Budgets use driver-free memory
/// only, without adding the allocator's idle reservations.
fn device_free_bytes(engine: &tenferro_gpu::cuda::CudaEngine) -> tenferro_tensor::Result<usize> {
    let free = engine.runtime().memory_info()?.device_free_bytes;
    usize::try_from(free).map_err(|_| {
        tenferro_tensor::Error::runtime_state("CUDA memory", "free byte count exceeds usize")
    })
}

/// Resolve a single-device seed before initializing SFMT and the resident generator.
/// A negative input selects Unix seconds. An explicit override must fit in UInt32.
/// Callers can pass the result to `ExpertInput::with_seed` to replay the run.
pub fn resolve_resident_seed(rnd_seed: i64, seed_override: Option<i64>) -> Result<u32, String> {
    let seed =
        mvmc_core::resolve_rnd_seed(rnd_seed, seed_override, 0, &mvmc_core::SingleProcessReducer)?;
    u32::try_from(seed).map_err(|_| format!("resident seed {seed} must fit UInt32"))
}

/// The optional GPU workspace builds a single Rust module. Ordinary
/// multiplication and addition round separately. Only explicit fused
/// operations in the device crate may contract them.
static DEVICE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mvmc.ptx"));

/// Resolve the required entry points on the selected tenferro stream.
/// Each engine retains the device image. Identical export lists within a
/// raw scope share a handle without copying the PTX or reloading symbols.
fn load_module<'s>(
    exec: &RawExec<'_, 's>,
    kernels: &'static [&'static str],
) -> tenferro_tensor::Result<std::rc::Rc<RawModule<'s>>> {
    exec.static_module(DEVICE_PTX, kernels)
}

#[cfg(test)]
#[path = "../../ptx_test_support.rs"]
mod ptx_test_support;

#[cfg(test)]
mod fmad_tests {
    use super::{load_module, ptx_test_support::rust_ptx};
    use tenferro_ext::raw_exec::{with_raw_exec, Arg, RawExec, RawModule};
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    #[test]
    #[ignore = "requires CUDA"]
    fn module_artifacts_across_processes() {
        const CHILD: &str = "MVMC_TEST_MODULE_CACHE_CASE";
        if let Ok(case) = std::env::var(CHILD) {
            let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
            // Separate strings exercise equality by contents, even if the
            // engine has already dropped the first scope's export list.
            let ptx = rust_ptx().to_owned();
            let copy = ptx.clone();
            for (scope, image) in [&ptx, &copy].into_iter().enumerate() {
                with_raw_exec(&mut engine, "mvmc.ptx.cache", |exec| {
                    let module = exec.module(image, &["fmad_probe"])?;
                    assert_eq!(probe(exec, &module, "fmad_probe")?, 0.0);
                    let stats = exec.module_cache_stats()?;
                    assert_eq!(stats.loads, 1, "{case} scope {scope}");
                    assert_eq!(stats.hits, scope as u64);
                    assert_eq!(stats.functions, 1);
                    Ok(())
                })
                .unwrap();
            }
            // Only the driver can JIT Rust PTX. Tenferro must not compile
            // an application CUDA source string on any of these paths.
            assert_eq!(engine.runtime().compile_attempts(), 0);
            println!("verified cache case {case}");
            return;
        }

        // Exercise fresh, reused and disabled driver caches in separate
        // processes. The driver does not report its on-disk hit counts.
        let dir = std::env::temp_dir().join(format!(
            "mvmc-ptx-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        for case in ["cold", "warm", "disabled", "disabled"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    "fmad_tests::module_artifacts_across_processes",
                    "--nocapture",
                ])
                .env(CHILD, case)
                .env("CUDA_CACHE_PATH", &dir)
                .env(
                    "CUDA_CACHE_DISABLE",
                    if case == "disabled" { "1" } else { "0" },
                )
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains(&format!("verified cache case {case}")),
                "{case}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn probe<'s>(
        exec: &RawExec<'_, 's>,
        module: &RawModule<'s>,
        entry: &str,
    ) -> tenferro_tensor::Result<f64> {
        let a = 1.0 + f64::powi(2.0, -30);
        let b = 1.0 - f64::powi(2.0, -30);
        let input = exec.alloc_f64(3)?;
        let output = exec.alloc_f64(1)?;
        let mut out = [f64::NAN];
        // SAFETY: Both entry points read three doubles and write one.
        unsafe {
            exec.upload(exec.ptr(&input)?, &[a, b, -1.0])?;
            exec.launch(
                module.function(entry)?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&input)?), Arg::P(exec.ptr(&output)?)],
            )?;
            exec.download(&mut out, exec.ptr(&output)?)?;
        }
        Ok(out[0])
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn production_modules_round_products_separately() {
        let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        // The exact product 1 - 2^-60 rounds to 1. These values probe the
        // instruction choice, with no uncertainty from numerical tolerance.
        let fused = f64::mul_add(1.0 + f64::powi(2.0, -30), 1.0 - f64::powi(2.0, -30), -1.0);
        assert_eq!(fused, -f64::powi(2.0, -60));
        with_raw_exec(&mut engine, "mvmc.fmad.probe", |exec| {
            for (name, kernels) in [
                ("interval", crate::interval::INTERVAL_KERNELS),
                ("opt", crate::opt::KERNELS),
                ("physcal", crate::physcal::PHYS_KERNELS),
            ] {
                let module = load_module(exec, kernels)?;
                assert_eq!(probe(exec, &module, "fmad_probe")?, 0.0, "{name}");
            }
            let control = load_module(exec, &["fused_probe"])?;
            assert_eq!(probe(exec, &control, "fused_probe")?, fused);
            assert_eq!(exec.module_cache_stats()?.loads, 1);
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(test)]
mod stabilized_tests;
