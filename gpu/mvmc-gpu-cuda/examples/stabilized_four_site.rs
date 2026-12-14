//! Run the bounded four-site stabilized estimator on the first visible GPU.
use mvmc_gpu_cuda::stabilized::CanonicalLanczos;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

fn main() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [namelist, restart] = args.as_slice() else {
        return Err("usage: stabilized_four_site namelist.def zqp_opt.dat".into());
    };
    let model = CanonicalLanczos::from_namelist(namelist, restart)?;
    let devices = cuda_devices().map_err(|e| e.to_string())?;
    let device = devices.first().ok_or("no visible CUDA devices")?;
    let mut engine = CudaEngine::open(device.id()).map_err(|e| e.to_string())?;
    let report = model.run(&mut engine)?;
    print!("{}", report.format_report());
    Ok(())
}
