//! Dedicated GC PhysCal CLI. Select the device with CUDA_VISIBLE_DEVICES.
use mvmc_gpu_cuda::grand_canonical::{run_gc_physcal, GcOutput, GcSampling};
use tenferro_ext::raw_exec::raw_exec_counters;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [namelist, initial, output, mode] = args.as_slice() else {
        return Err("usage: mvmc_gc NAMELIST INITIAL OUTPUT WALKERS|--c-replay".into());
    };
    let sampling = if mode == "--c-replay" {
        GcSampling::CReplay
    } else {
        GcSampling::Xorwow {
            walkers: mode.parse()?,
        }
    };
    let device = cuda_devices()?
        .into_iter()
        .next()
        .ok_or("CUDA device unavailable")?;
    let mut backend = CudaEngine::open(device.id())?;
    let before = raw_exec_counters();
    let start = std::time::Instant::now();
    run_gc_physcal(
        &mut backend,
        namelist.as_ref(),
        initial.as_ref(),
        GcOutput {
            directory: output.as_ref(),
            binary: false,
        },
        sampling,
    )?;
    eprintln!(
        "{sampling:?} {:?}, {:?}",
        start.elapsed(),
        raw_exec_counters() - before
    );
    Ok(())
}
