//! Run the bounded four-site stabilized estimator on the first visible GPU.
use mvmc_gpu_cuda::stabilized::FourSiteLanczos;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

fn main() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [namelist, restart] = args.as_slice() else {
        return Err("usage: stabilized_four_site namelist.def zqp_opt.dat".into());
    };
    let model = FourSiteLanczos::from_namelist(namelist, restart)?;
    let devices = cuda_devices().map_err(|e| e.to_string())?;
    let device = devices.first().ok_or("no visible CUDA devices")?;
    let mut engine = CudaEngine::open(device.id()).map_err(|e| e.to_string())?;
    let report = model.run(&mut engine)?;
    let stats = report.statistics;
    let fit = report.fit;
    let samples = report.samples;
    let blocks = report.blocks;
    let (title, label, extra) = if let Some(terms) = report.streamed_row_terms {
        (
            "independent_power_lanczos version=2 basis={Psi,HprimePsi}".to_string(),
            " streamed_row_terms",
            format!(" {terms}"),
        )
    } else {
        (
            format!(
                "stabilized_power_lanczos version=2 order={}",
                fit.coeff.len() - 1
            ),
            "",
            String::new(),
        )
    };
    println!("# {title} chains=1 samples_per_chain={samples} coefficient_samples={samples} final_samples={samples} blocks={blocks}");
    println!("# energy energy_se variance variance_se energy_imag variance_imag tau_int effective_samples retained_rank condition gevp_residual{label}");
    println!(
        "{:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {:.18e} {} {:.18e} {:.18e}{extra}",
        stats.energy.re,
        stats.energy_se,
        stats.variance.re,
        stats.variance_se,
        stats.energy.im,
        stats.variance.im,
        report.tau_int,
        report.effective_samples,
        fit.rank,
        fit.condition,
        fit.residual
    );
    Ok(())
}
