//! Exercise the same shared cache that serves the streamed Lanczos traversal.
use super::*;

#[test]
#[ignore = "requires CUDA, streamed Krylov cache"]
fn streamed_cache_respects_full_keys_and_power_depth() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut flags = [0.; 16];
    with_raw_exec(&mut engine, "stabilized.cache", |exec| {
        let module = crate::load_module(exec, &["probe_streamed_cache"])?;
        let output = exec.alloc_f64(flags.len())?;
        // SAFETY: only thread zero operates on this block's cache. It writes
        // sixteen Boolean flags into the equally sized output allocation.
        unsafe {
            exec.launch(
                module.function("probe_streamed_cache")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&output)?)],
            )?;
            exec.download(&mut flags, exec.ptr(&output)?)
        }
    })
    .unwrap();
    assert_eq!(
        flags.map(|flag| flag != 0.),
        [
            false, true, false, true, true, true, false, false, true, false, false, true, true,
            true, true, true
        ]
    );
}
