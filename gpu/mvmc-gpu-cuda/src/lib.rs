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

use std::sync::Arc;
use tenferro_ext::raw_exec::{Fmad, RawExec, RawModule};

/// Compile (once per thread and runtime) and load a module of this crate.
///
/// Every kernel source here is written for separately rounded products and sums: the batched
/// Pfaffian keeps pfapack's rank-2 update order `(c + x t1) - y t2`, the complex helpers and
/// C-order syncs state "no FMA contraction", and the Julia GPU fused arithmetic is written as
/// explicit `fma()` (which `--fmad=false` keeps). So every module is compiled with
/// [`Fmad::Disabled`] (#763); `fmad_probe` (`fmad_probe.cuh`) checks it on the device.
pub(crate) fn load_module(
    exec: &RawExec<'_, '_>,
    source: &'static str,
    kernels: &[&'static str],
) -> tenferro_tensor::Result<Arc<RawModule>> {
    exec.module(source, kernels, Fmad::Disabled)
}

#[cfg(test)]
mod fmad_tests {
    use super::load_module;
    use tenferro_ext::raw_exec::{with_raw_exec, Arg, Fmad};
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    /// Evaluate `a * b + c` in `fmad_probe` of a module loaded by [`load_module`] (production,
    /// `fmad == None`) or compiled with an explicit control setting.
    fn probe(
        engine: &mut CudaEngine,
        source: &'static str,
        kernels: &[&'static str],
        fmad: Option<Fmad>,
    ) -> f64 {
        let a = 1.0 + f64::powi(2.0, -30);
        let b = 1.0 - f64::powi(2.0, -30);
        with_raw_exec(engine, "mvmc.fmad.probe", |exec| {
            let module = match fmad {
                None => load_module(exec, source, kernels)?,
                Some(fmad) => exec.module(source, kernels, fmad)?,
            };
            let input = exec.alloc_f64(3)?;
            let output = exec.alloc_f64(1)?;
            let mut out = [f64::NAN];
            // SAFETY: `input` holds 3 and `output` 1 f64; one thread reads/writes them.
            unsafe {
                exec.upload(exec.ptr(&input)?, &[a, b, -1.0])?;
                exec.launch(
                    module.function("fmad_probe")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[Arg::P(exec.ptr(&input)?), Arg::P(exec.ptr(&output)?)],
                )?;
                exec.download(&mut out, exec.ptr(&output)?)?;
            }
            Ok(out[0])
        })
        .unwrap()
    }

    #[test]
    #[ignore = "requires CUDA; production NVRTC modules are compiled without FMA contraction"]
    fn production_modules_round_products_separately() {
        let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        // Not a numerical tolerance: (1 + 2^-30)(1 - 2^-30) = 1 - 2^-60 rounds to exactly 1, so
        // a separately rounded `a * b - 1` is exactly 0, while a contracted FMA gives -2^-60.
        let fused = f64::mul_add(1.0 + f64::powi(2.0, -30), 1.0 - f64::powi(2.0, -30), -1.0);
        assert_eq!(fused, -f64::powi(2.0, -60), "host FMA reference");
        for (name, source, kernels) in [
            (
                "interval",
                crate::interval::INTERVAL_MODULE,
                crate::interval::INTERVAL_KERNELS,
            ),
            ("opt", crate::opt::SOURCE, crate::opt::KERNELS),
            (
                "physcal",
                crate::physcal::PHYS_SOURCE,
                crate::physcal::PHYS_KERNELS,
            ),
        ] {
            let value = probe(&mut engine, source, kernels, None);
            assert_eq!(
                value, 0.0,
                "{name} module contracted a*b + c (got {value:e})"
            );
        }
        // Control: the probe does distinguish the two settings.
        let (source, kernels) = (crate::physcal::PHYS_SOURCE, crate::physcal::PHYS_KERNELS);
        let value = probe(&mut engine, source, kernels, Some(Fmad::Enabled));
        assert_eq!(value, fused, "NVRTC default did not contract the probe");
    }
}

#[cfg(test)]
mod stabilized_tests;
