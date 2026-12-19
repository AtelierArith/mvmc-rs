//! PhysCal CLI and window output, kept outside the timed library API.
use mvmc_gpu_cuda::physcal::{
    run_gpu_phys_cal_with_diagnostics, DriftReport, PhysCalConfig, PhysCalResult,
};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HELP: &str =
    "usage: mvmc-cuda resident-physcal NAMELIST PARAMS NEW_OUTPUT_DIR [--seed U32] [--two-gpu] [--green-windows | --c-bins] [-b] [--walkers N | --gc-c-replay | --chains N | --mpi-ranks N]
For ordinary and classical Lanczos fixed-particle inputs --c-bins writes indexed output
(out, var, requested Greens, Twist and per-bin Lanczos results) with NVMCSample configurations per bin.
Add -b to --c-bins or ordinary GC to replace each text var file with a C 1.5.0 varbin record.
NSplitSize=2 uses two visible GPUs for ordinary real or complex --c-bins.
Classical NLanczosMode=1 or 2 on two GPUs supports the first step for real or complex normal
orbitals without BackFlow or sampler repair. Reweighting is supported.
Classical step 2 supports real or complex normal hopping on path 0
or single-plane pure-spin exchange on path 2 in mode 1
without BackFlow, reweighting or guide weights.
Positive DLanczosGuideEps requires real mode 1 without RBM or reweighting.
General orbitals support classical first-step mode 1 on path 0 with diagonal and
Transfer terms, without Twist, OptTrans, RBM, reweighting or guide weights.
BackFlow supports first-step mode 1 with diagonal and Transfer terms for both orbital families.
BackFlow uses one spin-quadrature point and excludes RBM, projected moves and FSZ reweighting.
Normal orbitals support paths 0-2 and 4-6. General orbitals support paths 0-5.
Both require at least two walkers dividing NVMCSample. With one projection
plane, both GPUs sample locally and split the measurements.
Twist uses the Lattice site coordinates and writes one indexed file per bin.
With reweight=1, the bin uses the total weight across both devices.
Mixed local spins allow paths 1 and 2, plus 3 for KondoGC. Pure spins require 2.
Real RBM requires path 0 or 1. DH2 and DH4 are supported.
OptTrans weights are fixed at their input values for these indexed bins.
--walkers defaults to NVMCSample and must divide it. Without --c-bins each
resident window measures one configuration per walker.
Ordinary grand-canonical inputs use XORWOW with NVMCSample samples per indexed bin and
NVMCSample walkers by default. --walkers must divide NVMCSample.
For a single C reference stream use --gc-c-replay instead.
NSplitSize=2 shares the ordinary GC ensemble across two matching GPUs,
splitting proposal planes and saved observations. GC dense SR requires one device.
Warmup and interval each allow up to 2147483647 proposals per walker.
Canonical sampler matrices use 32 bytes × electrons² × planes per walker
(64 bytes for complex mode). The startup check reports a lower bound.
Ordinary proposals use 20 bytes per walker in a reusable 64 MiB tape
(or one ensemble hop if larger). Projected packets have variable widths.
Outputs: energy.dat, energy_imag.dat, energy_second_moment.dat, energy_windows.dat,
green_one.dat, green_two.dat, green_two_ex.dat, their _imag.dat sidecars,
optional green_n_body.dat (real imaginary), sampling.txt, and twist.dat when requested.
Normal BackFlow writes GPU drift summaries to sampler_drift_gpu.dat by default for
first-step Lanczos with NSplitSize=1. Set MVMC_SAMPLER_DRIFT_LOG=0 or 1 to override.
With --c-bins, sampler and BackFlow summaries use zero-based bin ordinals.
Real first-step NLanczosMode=1,2 (including spin and Kondo systems) exports HEAD_ls_{support,qqqq,out}_NNN.dat.
NLanczosStep=2 supports path 0 hopping and path 2 pure-spin exchange (NQPFull=1).
It writes HEAD_ls_support_NNN.dat
and HEAD_ls2_{moment,out}_NNN.dat.
Real general orbitals support mode 1 on path 0 with diagonal and Transfer terms.
Mode 2 also writes HEAD_ls_{cisajs,cisajscktalt,cisajscktaltex}_NNN.dat.
Positive DLanczosGuideEps writes HEAD_nzguide_NNN.dat after the support audit.
NLanczosEstimatorMode=1 writes HEAD_pl_out_NNN.dat for balanced bins (2+ sites)
or grand-canonical bins (1+ sites), which also write HEAD_gc_pl_number_NNN.dat.
Indexing permits at most 16383 sites. Plane count and available memory can limit this further.
For stabilized Lanczos in either ensemble, --chains N runs N independent chains per stage
on one GPU (default 1). Alternatively, --mpi-ranks N uses ceil(N / NSplitSize) chains
on the same GPU without launching MPI. N and NSplitSize must be positive 32-bit integers.
Each chain contributes NVMCSample samples per bin. The chains share one coefficient fit.
--two-gpu distributes stabilized measurements over two matching GPUs.
It requires NSplitSize=2 and excludes --c-bins. Streamed sectors split chains
or jackknife blocks within a single replicated chain.
Nonpositive NDataQtySmp validates inputs without running bins or writing reports.
For all inputs, --seed U32 overrides RndSeed before preparation. Without an
override, a negative RndSeed selects a time-based seed and prints it for reuse.
Stabilized inputs exclude --walkers, --green-windows and --gc-c-replay.
--green-windows also exports window/operator/real/imaginary Green rows.";

pub(super) fn run(args: &[OsString]) -> Result<(), String> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let mut paths = Vec::new();
    let mut walkers = None;
    let mut chains = None;
    let mut mpi_ranks = None;
    let mut seed = None;
    let mut replay = false;
    let mut window_greens = false;
    let mut c_bins = false;
    let mut binary = false;
    let mut two_gpu = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--seed") => {
                if seed.is_some() {
                    return Err("--seed may only be specified once".into());
                }
                seed = Some(
                    iter.next()
                        .and_then(|v| v.to_str())
                        .and_then(|s| s.parse::<u32>().ok())
                        .ok_or("--seed requires an unsigned 32-bit integer")?,
                );
            }
            Some("--two-gpu") => two_gpu = true,
            Some("--green-windows") => window_greens = true,
            Some("--c-bins") => c_bins = true,
            Some("-b") => binary = true,
            Some("--gc-c-replay") => replay = true,
            Some(flag @ ("--walkers" | "--chains" | "--mpi-ranks")) => {
                let count = match flag {
                    "--chains" => &mut chains,
                    "--mpi-ranks" => &mut mpi_ranks,
                    _ => &mut walkers,
                };
                if count.is_some() {
                    return Err(format!("{flag} may only be specified once"));
                }
                let n = iter
                    .next()
                    .and_then(|v| v.to_str())
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| format!("{flag} requires a positive integer"))?;
                *count = Some(n);
            }
            Some(s) if s.starts_with("--") => return Err(HELP.into()),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    if chains.is_some() && mpi_ranks.is_some() {
        return Err("choose either --chains or --mpi-ranks".into());
    }
    if paths.len() != 3 {
        return Err(HELP.into());
    }
    if paths[2].exists() {
        return Err(format!("output already exists: {}", paths[2].display()));
    }
    let input = mvmc_core::ExpertInput::parse_namelist(&paths[0])?;
    let seed = super::cli_seed(input.data().modpara.rnd_seed, seed.map(i64::from))?;
    let input = input.with_seed(seed);
    let controls = &input.data().modpara;
    let stabilized = controls.lanczos_estimator_mode == 1 && controls.lanczos_mode != 0;
    let ordinary_gc = controls.grand_canonical && controls.lanczos_mode == 0;
    if binary && !(c_bins || ordinary_gc) {
        return Err("-b requires --c-bins or ordinary grand-canonical PhysCal".into());
    }
    if two_gpu && (!stabilized || controls.nsplit_size != 2 || c_bins) {
        return Err(
            "--two-gpu requires stabilized Lanczos with NSplitSize=2 and excludes --c-bins".into(),
        );
    }
    if !stabilized && (chains.is_some() || mpi_ranks.is_some()) {
        let flag = if chains.is_some() {
            "--chains"
        } else {
            "--mpi-ranks"
        };
        return Err(format!("{flag} requires stabilized Lanczos PhysCal"));
    }
    if c_bins {
        if replay || chains.is_some() || mpi_ranks.is_some() {
            return Err("--c-bins excludes --gc-c-replay, --chains and --mpi-ranks".into());
        }
        let samples = controls.nvmc_sample;
        let written = mvmc_gpu_cuda::physcal::run_gpu_phys_cal_bins(
            input,
            PhysCalConfig {
                opt_para: Some(paths[1].clone()),
                walkers,
                window_greens,
                ..Default::default()
            },
            &paths[2],
            binary,
        )?;
        if written > 0 {
            println!("Completed {written} indexed PhysCal bins of {samples} samples");
        }
        return Ok(());
    }
    if ordinary_gc {
        use mvmc_gpu_cuda::grand_canonical::{run_gc_physcal_input, GcOutput, GcSampling};
        if window_greens || (replay && walkers.is_some()) {
            return Err(
                "GC PhysCal excludes Green windows and combining --walkers with --gc-c-replay"
                    .into(),
            );
        }
        let prefix = &controls.c_data_file_head;
        if !prefix.is_empty() && Path::new(prefix).file_name() != Some(prefix.as_ref()) {
            return Err("CDataFileHead must be a file prefix within the output directory".into());
        }
        let sampling = if replay {
            GcSampling::CReplay
        } else {
            GcSampling::Xorwow {
                walkers: walkers.unwrap_or(
                    usize::try_from(controls.nvmc_sample).map_err(|_| "invalid GC sample count")?,
                ),
            }
        };
        return run_gc_physcal_input(
            input,
            &paths[1],
            GcOutput {
                directory: &paths[2],
                binary,
            },
            sampling,
            0,
        );
    }
    if replay {
        return Err("--gc-c-replay requires ordinary grand-canonical PhysCal".into());
    }
    if stabilized {
        use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
        if walkers.is_some() {
            return Err("stabilized PhysCal does not accept --walkers".into());
        }
        if window_greens {
            return Err("stabilized PhysCal does not produce Green windows".into());
        }
        let count = if let Some(ranks) = mpi_ranks {
            mvmc_core::lanczos::StabilizedFit::chain_count(ranks, controls.nsplit_size)?
        } else {
            chains.unwrap_or(1)
        };
        let head = controls.c_data_file_head.clone();
        let first = controls.n_data_idx_start;
        if !head.is_empty() && Path::new(&head).file_name() != Some(head.as_ref()) {
            return Err("CDataFileHead must be a file prefix within the output directory".into());
        }
        let write = |idx: i64, text: String, numbers: Option<String>| -> Result<(), String> {
            if idx == first {
                fs::create_dir(&paths[2]).map_err(|e| e.to_string())?;
            }
            fs::write(paths[2].join(format!("{head}_pl_out_{idx:03}.dat")), text)
                .map_err(|e| e.to_string())?;
            if let Some(text) = numbers {
                fs::write(
                    paths[2].join(format!("{head}_gc_pl_number_{idx:03}.dat")),
                    text,
                )
                .map_err(|e| e.to_string())?;
            }
            Ok(())
        };
        let empty = controls.n_data_qty_smp <= 0;
        let open = || -> Result<Option<CudaEngine>, String> {
            if empty {
                return Ok(None);
            }
            let devices = cuda_devices().map_err(|e| e.to_string())?;
            let id = devices.first().ok_or("no visible CUDA devices")?.id();
            CudaEngine::open(id).map(Some).map_err(|e| e.to_string())
        };
        if controls.grand_canonical {
            let model = mvmc_gpu_cuda::grand_canonical::GcLanczos::from_input_with_chains(
                input, &paths[1], count,
            )?;
            if two_gpu && !empty {
                return model.run_bins_two_gpu(|idx, r| {
                    write(idx, r.format_report(), Some(r.number_report))
                });
            }
            let Some(mut engine) = open()? else {
                return Ok(());
            };
            return model.run_bins(&mut engine, |idx, r| {
                write(idx, r.format_report(), Some(r.number_report))
            });
        }
        let model = mvmc_gpu_cuda::stabilized::CanonicalLanczos::from_input_with_chains(
            input, &paths[1], count,
        )?;
        if two_gpu && !empty {
            return model.run_bins_two_gpu(|idx, r| write(idx, r.format_report(), None));
        }
        let Some(mut engine) = open()? else {
            return Ok(());
        };
        return model.run_bins(&mut engine, |idx, r| write(idx, r.format_report(), None));
    }
    let head = if controls.c_data_file_head.is_empty() {
        "zvo".to_owned()
    } else {
        controls.c_data_file_head.clone()
    };
    if controls.lanczos_mode != 0 && Path::new(&head).file_name() != Some(head.as_ref()) {
        return Err("CDataFileHead must be a file prefix within the output directory".into());
    }
    let labels = (controls.lanczos_mode == 2).then(|| GreenLabels {
        one: input.data().green_one_terms.clone(),
        two: input.data().green_two_terms.clone(),
    });
    let mut support = None;
    let mut drift = None;
    let mut ordinary = None;
    let run = run_gpu_phys_cal_with_diagnostics(
        input,
        PhysCalConfig {
            opt_para: Some(paths[1].clone()),
            walkers,
            window_greens,
            ..Default::default()
        },
        |index, text, guide| {
            support = Some((index, text.to_owned(), guide.map(str::to_owned)));
            Ok(())
        },
        |summary| drift = Some(summary),
        |bin| ordinary = Some(bin),
    );
    if let Err(error) = &run {
        write_lanczos_failure(
            &paths[2],
            &head,
            support,
            drift,
            ordinary.as_ref(),
            labels.is_some(),
            error,
        )
        .map_err(|e| e.to_string())?;
    }
    let Some(result) = run? else {
        return Ok(());
    };
    write_result(&paths[2], &result, &head, labels.as_ref()).map_err(|e| e.to_string())?;
    println!(
        "Completed resident PhysCal: {} walkers, {} windows; energy={:.17e}",
        result.walkers, result.nsamples, result.energy
    );
    Ok(())
}

struct GreenLabels {
    one: Vec<mvmc_expert_parsers::GreenOneTerm>,
    two: Vec<mvmc_expert_parsers::GreenTwoTerm>,
}

fn write_lanczos_failure(
    output: &Path,
    head: &str,
    support: Option<(i64, String, Option<String>)>,
    drift: Option<DriftReport>,
    ordinary: Option<&PhysCalResult>,
    corrected: bool,
    error: &str,
) -> std::io::Result<()> {
    if drift.is_none() && support.is_none() {
        return Ok(());
    }
    if let Some(bin) = ordinary {
        write_result(output, bin, head, None)?;
    } else {
        fs::create_dir(output)?;
        if let Some(summary) = drift {
            summary.write_window(output)?;
        }
    }
    // Rejection counts can invalidate the bin before the support audit.
    let Some((index, support, guide)) = support else {
        return Ok(());
    };
    fs::write(
        output.join(format!("{head}_ls_support_{index:03}.dat")),
        support,
    )?;
    if let Some(line) = guide {
        fs::write(output.join(format!("{head}_nzguide_{index:03}.dat")), line)?;
    }
    if error == mvmc_core::io::LANCZOS_ALPHA_FAILURE {
        mvmc_core::io::output_lanczos_alpha_failure(output, head, index, corrected)?;
    }
    Ok(())
}

fn write_result(
    output: &Path,
    result: &PhysCalResult,
    head: &str,
    labels: Option<&GreenLabels>,
) -> std::io::Result<()> {
    fs::create_dir(output)?;
    if let Some(summary) = result.backflow_drift {
        DriftReport::Backflow(summary).write_window(output)?;
    } else if let Some(counts) = result.sampler_drift {
        DriftReport::Sampler(counts).write_window(output)?;
    }
    if let Some(ls) = &result.second {
        ls.write_report(output, head)?;
    }
    if let Some(ls) = &result.lanczos {
        if ls.corrected.is_some() && labels.is_none() {
            return Err(std::io::Error::other("missing Lanczos operator labels"));
        }
        ls.write_report(
            output,
            head,
            labels.map_or(&[], |x| &x.one),
            labels.map_or(&[], |x| &x.two),
        )?;
    }
    for (name, values) in [
        ("energy.dat", std::slice::from_ref(&result.energy)),
        ("energy_imag.dat", std::slice::from_ref(&result.energy_imag)),
        (
            "energy_second_moment.dat",
            std::slice::from_ref(&result.energy_second_moment),
        ),
        ("green_one.dat", result.green_one.as_slice()),
        ("green_one_imag.dat", result.green_one_imag.as_slice()),
        ("green_two.dat", result.green_two.as_slice()),
        ("green_two_imag.dat", result.green_two_imag.as_slice()),
        ("green_two_ex.dat", result.green_two_ex.as_slice()),
        ("green_two_ex_imag.dat", result.green_two_ex_imag.as_slice()),
    ] {
        let mut file = BufWriter::new(File::create(output.join(name))?);
        for v in values {
            writeln!(file, "{v:.17e}")?;
        }
        file.flush()?;
    }
    if !result.green_n_body.is_empty() {
        let mut file = BufWriter::new(File::create(output.join("green_n_body.dat"))?);
        for (re, im) in result.green_n_body.iter().zip(&result.green_n_body_imag) {
            writeln!(file, "{re:.17e} {im:.17e}")?;
        }
        file.flush()?;
    }
    if !result.twist.is_empty() {
        let mut file = BufWriter::new(File::create(output.join("twist.dat"))?);
        for value in &result.twist {
            writeln!(file, "{}", mvmc_core::io::format_twist_row(*value))?;
        }
        file.flush()?;
    }
    let mut file = BufWriter::new(File::create(output.join("energy_windows.dat"))?);
    writeln!(
        file,
        "# window energy_real energy_imag energy_second_moment"
    )?;
    for (window, e) in result.energy_windows.iter().enumerate() {
        writeln!(
            file,
            "{window} {:.17e} {:.17e} {:.17e}",
            e.energy, e.energy_imag, e.energy_second_moment
        )?;
    }
    file.flush()?;
    if let Some(windows) = &result.green_windows {
        for kind in 0..(3 + usize::from(!result.green_n_body.is_empty())) {
            let name = [
                "green_one_windows.dat",
                "green_two_windows.dat",
                "green_two_ex_windows.dat",
                "green_n_body_windows.dat",
            ][kind];
            let mut file = BufWriter::new(File::create(output.join(name))?);
            writeln!(file, "# window operator real imaginary")?;
            for (window, g) in windows.iter().enumerate() {
                let (re, im) = [
                    (&g.green_one, &g.green_one_imag),
                    (&g.green_two, &g.green_two_imag),
                    (&g.green_two_ex, &g.green_two_ex_imag),
                    (&g.green_n_body, &g.green_n_body_imag),
                ][kind];
                for (row, (&re, &im)) in re.iter().zip(im).enumerate() {
                    writeln!(file, "{window} {row} {re:.17e} {im:.17e}")?;
                }
            }
            file.flush()?;
        }
    }
    fs::write(output.join("sampling.txt"), format!(
        "walkers {}\nwindows {}\nwarmup {}\ninterval {}\nseed {}\nrng cuRAND XORWOW\nwindow_greens {}\nenergy_second_moment mean_abs_local_energy_squared\n",
        result.walkers,result.nsamples,result.warmup,result.interval,result.seed,result.green_windows.is_some()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_gpu_cuda::physcal::{BackflowDrift, EnergyWindow, GreenWindow};

    fn copy_real_lanczos_input(work: &Path) {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/lanczos2_809/real");
        copy_fixture_files(&fixture, work);
    }

    fn ordinary_bin_input(dir: &Path, qty: i64) -> Vec<OsString> {
        copy_real_lanczos_input(dir);
        let controls = dir.join("modpara.def");
        let text = fs::read_to_string(&controls)
            .unwrap()
            .replace("NLanczosMode    1", "NLanczosMode    0")
            .replace("NLanczosStep    2", "NLanczosStep    1")
            .replace("NDataIdxStart  1", "NDataIdxStart  7")
            .replace("NDataQtySmp    1", &format!("NDataQtySmp    {qty}"))
            .replace("NVMCSample      256", "NVMCSample      16");
        fs::write(controls, text).unwrap();
        let list = dir.join("namelist.def");
        let green =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs");
        for file in ["greenone.def", "greentwo.def"] {
            fs::copy(green.join(file), dir.join(file)).unwrap();
        }
        let text = fs::read_to_string(&list).unwrap();
        fs::write(
            &list,
            format!("{text}\nOneBodyG greenone.def\nTwoBodyG greentwo.def\n"),
        )
        .unwrap();
        vec![
            list.into(),
            dir.join("zqp_opt.dat").into(),
            dir.join("out").into(),
            "--c-bins".into(),
            "--walkers".into(),
            "4".into(),
        ]
    }

    #[test]
    fn ordinary_c_bins_validate_empty_input_without_cuda() {
        for qty in [0, -1] {
            let dir =
                std::env::temp_dir().join(format!("gpu-bins-empty-{}-{qty}", std::process::id()));
            let mut args = ordinary_bin_input(&dir, qty);
            run(&args).unwrap();
            args.push("-b".into());
            run(&args).unwrap();
            let mut no_bins = args.clone();
            no_bins.remove(3);
            assert!(run(&no_bins).unwrap_err().contains("-b requires --c-bins"));
            args.push("--green-windows".into());
            assert!(run(&args).unwrap_err().contains("--green-windows"));
            args.pop();
            args[5] = "3".into();
            assert!(run(&args).unwrap_err().contains("divisor"));
            args[5] = "4".into();
            fs::remove_file(dir.join("zqp_opt.dat")).unwrap();
            assert!(run(&args).is_err());
            assert!(!dir.join("out").exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn binary_requires_c_bins_or_ordinary_gc_before_sampling() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let out = std::env::temp_dir().join(format!("gpu-binary-invalid-{}", std::process::id()));
        for list in [
            "gc_811/ap/namelist_pl.def",
            "stabilized_809/sparse8/namelist.def",
            "gc_811/ap/namelist.def",
        ] {
            let mut args = vec![
                root.join(list).into(),
                "params".into(),
                out.clone().into(),
                "-b".into(),
            ];
            if list != "gc_811/ap/namelist.def" {
                assert!(run(&args).unwrap_err().contains("-b requires --c-bins"));
            }
            args.push("--c-bins".into());
            let error = run(&args).unwrap_err();
            assert!(error.contains("fixed-particle"), "{error}");
            assert!(!out.exists());
        }
    }

    const BINARY_CASES: [(&str, i32); 2] =
        [("hubbard_chain_dh_real", 35), ("heisenberg_chain_cmp", 14)];

    fn check_binary_bins(out: &Path, case: &str, n: i32) {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../tests/fixtures/varbin_1235/{case}.dat"));
        let expected = fs::read(fixture).unwrap();
        for idx in ["007", "008"] {
            let bytes = fs::read(out.join(format!("zvo_varbin_{idx}.dat"))).unwrap();
            assert!(!out.join(format!("zvo_var_{idx}.dat")).exists());
            assert_eq!(bytes.len(), 8 + n as usize * 16);
            assert_eq!(&bytes[..4], &n.to_ne_bytes());
            assert_eq!(&bytes[4..8], &1_i32.to_ne_bytes());
            // C and Rust rescale the fixed Slater vector before output.
            // Allow rounding of hypot, the reciprocal and the final product.
            assert_eq!(bytes.len(), expected.len());
            for (actual, field) in bytes[8..]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(expected[8..].as_chunks::<8>().0)
            {
                let got = f64::from_ne_bytes(*actual);
                let want = f64::from_le_bytes(*field);
                assert!(
                    (got - want).abs() <= 4. * f64::EPSILON * want.abs(),
                    "{case} {idx}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn binary_bin_writer_matches_native_parameters_without_cuda() {
        use mvmc_core::state::{PhysicalQuantities, VmcOptimizationState};
        for (case, n) in BINARY_CASES {
            let input = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/native_c_physcal_181")
                .join(case);
            let (mut data, _) =
                mvmc_core::ExpertInput::parse_namelist(input.join("inputs/namelist.def"))
                    .unwrap()
                    .into_parts();
            mvmc_core::read_opt_para_file(&mut data, input.join("zqp_opt.dat")).unwrap();
            mvmc_core::sync::sync_modified_parameter_local(&mut data, false);
            let mut report = VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false);
            report.phys_quantities = Some(PhysicalQuantities::zeros(0, 0, 0));
            let out = std::env::temp_dir().join(format!("gpu-host-{case}-{}", std::process::id()));
            for bin in 0..2 {
                mvmc_core::io::output_phys_observables(&data, &report, bin, &out, true).unwrap();
            }
            check_binary_bins(&out, case, n);
            fs::remove_dir_all(out).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA for indexed real and complex PhysCal"]
    fn indexed_binary_bins_match_native_parameters_and_preserve_reports() {
        for (case, n) in BINARY_CASES {
            let input = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/native_c_physcal_181")
                .join(case);
            let root =
                std::env::temp_dir().join(format!("gpu-binary-{case}-{}", std::process::id()));
            let text = root.join("text");
            let binary = root.join("binary");
            let mut args = vec![
                input.join("inputs/namelist.def").into(),
                input.join("zqp_opt.dat").into(),
                text.clone().into(),
                "--c-bins".into(),
                "--walkers".into(),
                "25".into(),
            ];
            run(&args).unwrap();
            args[2] = binary.clone().into();
            args.push("-b".into());
            run(&args).unwrap();
            check_binary_bins(&binary, case, n);
            for idx in [7, 8] {
                assert!(text.join(format!("zvo_var_{idx:03}.dat")).is_file());
                assert!(!text.join(format!("zvo_varbin_{idx:03}.dat")).exists());
                for suffix in ["out", "cisajs", "cisajscktalt", "cisajscktaltex"] {
                    let expected = bin_numbers(&text, suffix, idx);
                    let actual = bin_numbers(&binary, suffix, idx);
                    assert!(!expected.is_empty());
                    assert_eq!(actual.len(), expected.len());
                    // Both runs share the seed, walker count and reduction order.
                    for (x, y) in actual.into_iter().zip(expected) {
                        assert!((x - y).abs() <= f64::EPSILON * y.abs().max(1.));
                    }
                }
            }
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA; C bin indices, counts, continuous XORWOW and Green rows"]
    fn ordinary_c_bins_match_contiguous_resident_windows() {
        use mvmc_gpu_cuda::physcal::run_gpu_phys_cal_from_namelist;
        let dir = std::env::temp_dir().join(format!("gpu-bins-{}", std::process::id()));
        let mut args = ordinary_bin_input(&dir, 3);
        let read = |path| {
            fs::read_to_string(path)
                .unwrap()
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    line.split_ascii_whitespace()
                        .map(|s| s.parse::<f64>().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        for walkers in [4, 16] {
            let width = 16 / walkers;
            let reference = run_gpu_phys_cal_from_namelist(
                &args[0],
                PhysCalConfig {
                    walkers: Some(walkers),
                    nsamples: Some(3 * width),
                    window_greens: true,
                    opt_para: Some(dir.join("zqp_opt.dat")),
                    ..Default::default()
                },
            )
            .unwrap();
            args[5] = walkers.to_string().into();
            for repeat in 0..2 {
                let out = dir.join(format!("out-{walkers}-{repeat}"));
                args[2] = out.clone().into();
                run(&args).unwrap();
                assert_eq!(fs::read_dir(&out).unwrap().count(), 12);
                for bin in 0..3 {
                    let file = |suffix: &str| out.join(format!("zvo_{suffix}_{:03}.dat", 7 + bin));
                    assert!(file("var").is_file());
                    let range = bin * width..(bin + 1) * width;
                    let es = &reference.energy_windows[range.clone()];
                    let gs = &reference.green_windows.as_ref().unwrap()[range];
                    // Same reduction tree and order, plus C text formatting.
                    let check = |x: f64, sum: f64| {
                        let expected = sum / width as f64;
                        assert!(
                            (x - expected).abs() <= 16. * f64::EPSILON * expected.abs().max(1.),
                            "{x} vs {expected}"
                        );
                    };
                    let energy = read(file("out"));
                    assert_eq!(energy.len(), 1);
                    check(energy[0][0], es.iter().map(|e| e.energy).sum());
                    check(energy[0][1], es.iter().map(|e| e.energy_imag).sum());
                    check(
                        energy[0][2],
                        es.iter().map(|e| e.energy_second_moment).sum(),
                    );
                    for (name, labels, terms) in [
                        ("cisajs", 4, "greenone.def"),
                        ("cisajscktalt", 8, "greentwo.def"),
                    ] {
                        let rows = read(file(name));
                        let input = fs::read_to_string(dir.join(terms)).unwrap();
                        assert_eq!(rows.len(), input.lines().skip(5).count());
                        for (j, (row, label)) in rows.iter().zip(input.lines().skip(5)).enumerate()
                        {
                            let ids: Vec<i64> = label
                                .split_ascii_whitespace()
                                .map(|s| s.parse().unwrap())
                                .collect();
                            assert_eq!(
                                row[..labels].iter().map(|v| *v as i64).collect::<Vec<_>>(),
                                ids
                            );
                            check(
                                row[labels],
                                gs.iter()
                                    .map(|g| {
                                        if labels == 4 {
                                            g.green_one[j]
                                        } else {
                                            g.green_two[j]
                                        }
                                    })
                                    .sum(),
                            );
                            check(row[labels + 1], 0.);
                        }
                    }
                }
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn physcal_cli_rejects_missing_declared_overlay() {
        let work = std::env::temp_dir().join(format!("gpu-missing-overlay-{}", std::process::id()));
        copy_real_lanczos_input(&work);
        let list = work.join("namelist.def");
        let text = fs::read_to_string(&list).unwrap();
        fs::write(&list, format!("{text}\nInGutzwiller absent.def\n")).unwrap();
        let err = run(&[
            list.into(),
            work.join("zqp_opt.dat").into(),
            work.join("out").into(),
            "--walkers".into(),
            "16".into(),
        ])
        .unwrap_err();
        fs::remove_dir_all(work).unwrap();
        assert!(
            err.contains("InGutzwiller") && err.contains("absent.def"),
            "{err}"
        );
    }

    fn bin_numbers(dir: &Path, suffix: &str, idx: i64) -> Vec<f64> {
        fs::read_to_string(dir.join(format!("zvo_{suffix}_{idx:03}.dat")))
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .flat_map(str::split_whitespace)
            .map(|v| v.parse().unwrap())
            .collect()
    }

    #[test]
    #[ignore = "requires CUDA; reported two-bin Lanczos fixture and continuous XORWOW"]
    fn lanczos_c_bins_preserve_indices_and_stream() {
        use mvmc_gpu_cuda::physcal::run_gpu_phys_cal_from_namelist;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/native_c_physcal_181/hubbard_lanczos1");
        let list = dir.join("inputs/namelist.def");
        let params = dir.join("zqp_opt.dat");
        for walkers in [100, 25] {
            let width = 100 / walkers;
            let pooled = run_gpu_phys_cal_from_namelist(
                &list,
                PhysCalConfig {
                    walkers: Some(walkers),
                    nsamples: Some(2 * width),
                    opt_para: Some(params.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut previous: Option<Vec<f64>> = None;
            for repeat in 0..2 {
                let out = std::env::temp_dir()
                    .join(format!("ls-bins-{walkers}-{repeat}-{}", std::process::id()));
                run(&[
                    list.clone().into(),
                    params.clone().into(),
                    out.clone().into(),
                    "--c-bins".into(),
                    "--walkers".into(),
                    walkers.to_string().into(),
                ])
                .unwrap();
                let mut current = Vec::new();
                for (idx, windows) in (7..=8).zip(pooled.energy_windows.chunks_exact(width)) {
                    assert_eq!(bin_numbers(&out, "ls_support", idx)[0] as usize, 100);
                    let energy = bin_numbers(&out, "out", idx)[0];
                    let expected = windows.iter().map(|w| w.energy).sum::<f64>() / width as f64;
                    // Identical walkers, with only a short ordered sum over windows.
                    assert!((energy - expected).abs() <= 1e-13 * (1. + expected.abs()));
                    let moments = bin_numbers(&out, "ls_qqqq", idx);
                    assert_eq!(moments.len(), 16);
                    current.extend(moments);
                    current.extend(bin_numbers(&out, "ls_out", idx));
                }
                if let Some(last) = previous {
                    for (&x, y) in current.iter().zip(last) {
                        assert!((x - y).abs() <= 1e-13 * (1. + x.abs()));
                    }
                }
                previous = Some(current);
                fs::remove_dir_all(out).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; corrected Green, guide, BackFlow and second-step bin reductions"]
    fn lanczos_c_bins_reuse_audited_window_reductions() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (tag, fixture, walkers, files) in [
            (
                "corrected",
                "guide_809",
                256,
                &[
                    "ls_qqqq",
                    "ls_out",
                    "ls_cisajs",
                    "ls_cisajscktalt",
                    "ls_cisajscktaltex",
                ][..],
            ),
            ("repair", "lanczos2_809/real", 256, &["ls_qqqq", "ls_out"]),
            ("guide", "guide_809", 256, &["ls_qqqq", "ls_out", "nzguide"]),
            (
                "backflow",
                "backflow_805/inputs",
                64,
                &["ls_qqqq", "ls_out"],
            ),
            (
                "second",
                "lanczos2_809/real",
                256,
                &["ls2_out", "ls2_moment"],
            ),
        ] {
            let work = std::env::temp_dir().join(format!("ls-multi-{tag}-{}", std::process::id()));
            let source = root.join(fixture);
            if tag == "corrected" {
                copy_corrected_input(&source, &work);
            } else {
                copy_fixture_files(&source, &work);
            }
            let (list, params, controls) = if tag == "backflow" {
                ("namelist_ls.def", "init.dat", "modpara_ls.def")
            } else {
                ("namelist.def", "zqp_opt.dat", "modpara.def")
            };
            let path = work.join(controls);
            let mut input = fs::read_to_string(&path).unwrap();
            if tag == "repair" {
                input = input
                    .replace("NLanczosStep    2", "NLanczosStep    1")
                    .replace("NExUpdatePath  0", "NExUpdatePath  1");
                fs::write(&path, &input).unwrap();
            }
            let invoke = |out: &str, indexed: bool| {
                let mut args = vec![
                    work.join(list).into(),
                    source.join(params).into(),
                    work.join(out).into(),
                ];
                if indexed {
                    args.push("--c-bins".into());
                }
                run(&args)
            };
            invoke("window", false).unwrap();
            fs::write(&path, input.replace("NDataQtySmp    1", "NDataQtySmp    2")).unwrap();
            invoke("bins", true).unwrap();
            let bins = work.join("bins");
            let log = bins.join("sampler_drift_gpu.dat");
            match tag {
                "backflow" => {
                    let text = fs::read_to_string(log).unwrap();
                    assert_eq!(text.lines().count(), 7);
                    for bin in 0..2 {
                        assert!(text.contains(&format!("\nQ {bin} 64 ")));
                        assert!(text.contains(&format!("\nB {bin} ")));
                    }
                }
                "repair" => {
                    let text = fs::read_to_string(log).unwrap();
                    assert_eq!(text.lines().count(), 3);
                    assert!(text.starts_with("# bin refresh_accepts "));
                    let first =
                        fs::read_to_string(work.join("window/sampler_drift_gpu.dat")).unwrap();
                    assert_eq!(
                        text.lines().nth(1).unwrap(),
                        format!("0 {}", first.lines().nth(1).unwrap())
                    );
                    assert!(text.lines().nth(2).unwrap().starts_with("1 "));
                }
                _ => assert!(!log.exists()),
            }
            // Two one-window bins must continue the same resident trajectory,
            // even when repair or guide weights span the boundary.
            let pooled = mvmc_gpu_cuda::physcal::run_gpu_phys_cal_from_namelist(
                work.join(list),
                PhysCalConfig {
                    opt_para: Some(source.join(params)),
                    ..Default::default()
                },
            )
            .unwrap();
            for idx in [1, 2] {
                let expected = pooled.energy_windows[idx as usize - 1].energy;
                let energy = bin_numbers(&bins, "out", idx)[0];
                assert!(
                    (energy - expected).abs() <= 1e-13 * (1. + expected.abs()),
                    "{tag} {idx}"
                );
                assert_eq!(bin_numbers(&bins, "ls_support", idx)[0] as usize, walkers);
                for &file in files {
                    let actual = bin_numbers(&bins, file, idx);
                    assert!(!actual.is_empty(), "{tag}: {file}");
                    if idx == 1 {
                        let reference = bin_numbers(&work.join("window"), file, 1);
                        assert_eq!(actual.len(), reference.len());
                        // Same first-bin measurements and solver, independent launches.
                        for (x, y) in actual.into_iter().zip(reference) {
                            assert!(
                                (x - y).abs() <= 1e-12 * (1. + y.abs()),
                                "{tag}: {file}: {x} vs {y}"
                            );
                        }
                    }
                }
            }
            if tag == "guide" {
                fs::write(
                    &path,
                    input
                        .replace("NDataQtySmp    1", "NDataQtySmp    2")
                        .replace("NVMCSample      256", "NVMCSample      31"),
                )
                .unwrap();
                assert!(invoke("strict", true)
                    .unwrap_err()
                    .contains("support inconclusive"));
                assert!(work.join("strict/zvo_ls_support_001.dat").is_file());
                for suffix in ["out", "var", "ls_out", "ls_qqqq", "nzguide"] {
                    assert_eq!(
                        fs::metadata(work.join(format!("strict/zvo_{suffix}_001.dat")))
                            .unwrap()
                            .len(),
                        0
                    );
                }
                assert_eq!(fs::read_dir(work.join("strict")).unwrap().count(), 6);
            }
            fs::remove_dir_all(work).unwrap();
        }
    }

    fn copy_fixture_files(fixture: &Path, work: &Path) {
        fs::create_dir(work).unwrap();
        for entry in fs::read_dir(fixture).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                fs::copy(entry.path(), work.join(entry.file_name())).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA for first-step sampler diagnostics"]
    fn lanczos_sampler_drift_survives_strict_support_failure() {
        let work = std::env::temp_dir().join(format!("gpu-sampler-bin-{}", std::process::id()));
        copy_real_lanczos_input(&work);
        let path = work.join("modpara.def");
        let params = fs::read_to_string(&path)
            .unwrap()
            .replace("NLanczosStep    2", "NLanczosStep    1")
            .replace("NExUpdatePath  0", "NExUpdatePath  1");
        fs::write(path, params).unwrap();
        let out = work.join("strict");
        let err = run(&[
            work.join("namelist.def").into(),
            work.join("zqp_opt.dat").into(),
            out.clone().into(),
            "--walkers".into(),
            "16".into(),
        ])
        .unwrap_err();
        assert!(err.contains("support inconclusive"), "{err}");
        assert!(out.join("zvo_ls_support_001.dat").is_file());
        assert!(!out.join("energy.dat").exists());
        assert!(!out.join("zvo_ls_out_001.dat").exists());
        let log = fs::read_to_string(out.join("sampler_drift_gpu.dat")).unwrap();
        let counts: Vec<u64> = log
            .lines()
            .nth(1)
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(counts.len(), 8);
        let path = work.join("modpara.def");
        let params = fs::read_to_string(&path)
            .unwrap()
            .replace("NVMCSample      256", "NVMCSample      16")
            .replace("NDataQtySmp    1", "NDataQtySmp    2");
        fs::write(path, params).unwrap();
        let indexed = work.join("indexed");
        let err = run(&[
            work.join("namelist.def").into(),
            work.join("zqp_opt.dat").into(),
            indexed.clone().into(),
            "--c-bins".into(),
        ])
        .unwrap_err();
        assert!(err.contains("support inconclusive"), "{err}");
        let indexed_log = fs::read_to_string(indexed.join("sampler_drift_gpu.dat")).unwrap();
        assert_eq!(indexed_log.lines().count(), 2);
        assert_eq!(
            indexed_log.lines().nth(1).unwrap(),
            format!("0 {}", log.lines().nth(1).unwrap())
        );
        assert!(!indexed.join("zvo_ls_support_002.dat").exists());
        fs::remove_dir_all(work).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for second-step CLI support and solve"]
    fn lanczos_second_cli_retains_support_and_writes_centered_results() {
        let work = std::env::temp_dir().join(format!("gpu-lanczos2-{}", std::process::id()));
        copy_real_lanczos_input(&work);
        let path = work.join("modpara.def");
        let params = fs::read_to_string(&path).unwrap();
        let clock = params.replace("RndSeed        2468", "RndSeed -1");
        assert_ne!(clock, params);
        fs::write(&path, &clock).unwrap();
        let invoke = |out: &Path, walkers: &str| {
            run(&[
                work.join("namelist.def").into(),
                work.join("zqp_opt.dat").into(),
                out.into(),
                "--walkers".into(),
                walkers.into(),
                "--seed".into(),
                "2468".into(),
            ])
        };
        let strict = work.join("strict");
        let error = invoke(&strict, "16").unwrap_err();
        assert!(error.contains("support inconclusive"), "{error}");
        assert_eq!(fs::read_dir(&strict).unwrap().count(), 1);
        let support = |out: &Path| fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
        assert!(support(&strict).contains("step=2 mode=strict result=inconclusive"));

        fs::write(path, format!("{clock}\nNLanczosSupportMode 1\n")).unwrap();
        let out = work.join("experimental");
        invoke(&out, "256").unwrap();
        assert!(fs::read_to_string(out.join("sampling.txt"))
            .unwrap()
            .lines()
            .any(|line| line == "seed 2468"));
        assert!(support(&out).contains("step=2 mode=experimental"));
        for (suffix, header, fields) in [
            ("out", "# mVMC ls2_out v1 ", 17),
            ("moment", "# mVMC ls2_moment v2 basis_shift=", 32),
        ] {
            let text = fs::read_to_string(out.join(format!("zvo_ls2_{suffix}_001.dat"))).unwrap();
            assert!(text.starts_with(header));
            assert_eq!(
                text.lines().nth(1).unwrap().split_whitespace().count(),
                fields
            );
        }
        assert!(!out.join("zvo_ls_qqqq_001.dat").exists());
        assert!(!out.join("zvo_ls_out_001.dat").exists());
        fs::remove_dir_all(work).unwrap();
    }

    #[test]
    fn backflow_drift_cli_keeps_counts_before_support_audit() {
        let out = std::env::temp_dir().join(format!("gpu-drift-stop-{}", std::process::id()));
        let drift = BackflowDrift {
            samples: 64,
            nonfinite: 1,
            max_abs_drift: 1.25,
            gt1e6: 4,
            gt1e3: 3,
            gt1: 2,
            rebuild_rejects: 5,
            nonfinite_rejects: 6,
        };
        write_lanczos_failure(
            &out,
            "zvo",
            None,
            Some(DriftReport::Backflow(drift)),
            None,
            false,
            "rejected",
        )
        .unwrap();
        let log = fs::read_to_string(out.join("sampler_drift_gpu.dat")).unwrap();
        assert!(
            log.ends_with("Q 0 64 1 1.25000000000000000e+00 4 3 2 0 0 0\nB 0 5 6\n"),
            "{log}"
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        fs::remove_dir_all(out).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for BackFlow measurement summaries"]
    fn backflow_drift_cli_reports_on_success_and_strict_support_stop() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs");
        for (suffix, params) in [("", "init.dat"), ("_complex", "complex.dat")] {
            let out =
                std::env::temp_dir().join(format!("gpu-drift{suffix}-{}", std::process::id()));
            let result = run(&[
                fixture.join(format!("namelist_ls{suffix}.def")).into(),
                fixture.join(params).into(),
                out.clone().into(),
            ]);
            if suffix.is_empty() {
                result.unwrap();
                assert!(out.join("energy.dat").is_file());
            } else {
                let message = result.unwrap_err();
                assert!(message.contains("support mismatch"), "{message}");
                assert!(!out.join("energy.dat").exists());
            }
            assert!(out.join("zvo_ls_support_001.dat").is_file());
            let log = fs::read_to_string(out.join("sampler_drift_gpu.dat")).unwrap();
            assert!(log.contains("\nQ 0 64 0 "), "{log}");
            assert!(log.ends_with(" 0 0 0 0 0 0\nB 0 0 0\n"), "{log}");
            fs::remove_dir_all(out).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA for first-step guided measurement"]
    fn lanczos_guide_cli_reports_only_after_strict_support_passes() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
        for walkers in [31, 256] {
            let out =
                std::env::temp_dir().join(format!("gpu-guide-{walkers}-{}", std::process::id()));
            let result = run(&[
                fixture.join("namelist.def").into(),
                fixture.join("zqp_opt.dat").into(),
                out.clone().into(),
                "--walkers".into(),
                walkers.to_string().into(),
            ]);
            let support = fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
            let diagnostic = out.join("zvo_nzguide_001.dat");
            if walkers == 31 {
                let message = result.unwrap_err();
                assert!(message.contains("support inconclusive"), "{message}");
                assert!(support.contains("result=inconclusive"));
                assert!(!diagnostic.exists());
                assert!(!out.join("zvo_ls_qqqq_001.dat").exists());
            } else {
                result.unwrap();
                assert!(support.contains("result=pass"));
                let line = fs::read_to_string(diagnostic).unwrap();
                let fields = line.split_whitespace().collect::<Vec<_>>();
                assert_eq!(fields.len(), 9);
                assert_eq!(fields[1], "256");
                assert_eq!(fields[4], "0");
                assert!(fields[5].parse::<f64>().unwrap() > 0.);
                assert!(out.join("zvo_ls_qqqq_001.dat").is_file());
            }
            fs::remove_dir_all(out).unwrap();
        }
    }

    #[test]
    fn lanczos_corrected_cli_alpha_failure_keeps_diagnostics_and_empty_files() {
        for corrected in [false, true] {
            let dir =
                std::env::temp_dir().join(format!("gpu-alpha-{corrected}-{}", std::process::id()));
            write_lanczos_failure(
                &dir,
                "test",
                Some((7, "support\n".into(), Some("guide\n".into()))),
                None,
                None,
                corrected,
                mvmc_core::io::LANCZOS_ALPHA_FAILURE,
            )
            .unwrap();
            assert_eq!(
                fs::read_to_string(dir.join("test_ls_support_007.dat")).unwrap(),
                "support\n"
            );
            assert_eq!(
                fs::read_to_string(dir.join("test_nzguide_007.dat")).unwrap(),
                "guide\n"
            );
            for suffix in ["out", "qqqq", "cisajs", "cisajscktalt", "cisajscktaltex"] {
                let path = dir.join(format!("test_ls_{suffix}_007.dat"));
                if corrected || matches!(suffix, "out" | "qqqq") {
                    assert_eq!(fs::metadata(path).unwrap().len(), 0);
                } else {
                    assert!(!path.exists());
                }
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    fn copy_corrected_input(fixture: &Path, dir: &Path) {
        fs::create_dir(dir).unwrap();
        for source in [fixture, &fixture.join("corrected")] {
            for entry in fs::read_dir(source).unwrap() {
                let entry = entry.unwrap();
                if entry.path().extension().is_some_and(|ext| ext == "def") {
                    fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA for indexed strict support stops"]
    fn lanczos_c_bins_strict_corrected_headers() {
        strict_corrected(1);
    }

    #[cfg(feature = "two-gpu-tests")]
    #[test]
    #[ignore = "requires two CUDA devices for indexed strict support stops"]
    fn two_gpu_lanczos_c_bins_strict_corrected_headers() {
        strict_corrected(2);
    }

    fn strict_corrected(split: usize) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
        let work =
            std::env::temp_dir().join(format!("strict-corrected-{split}-{}", std::process::id()));
        copy_corrected_input(&source, &work);
        let path = work.join("modpara.def");
        let input = fs::read_to_string(&path)
            .unwrap()
            .replace("NVMCSample      256", "NVMCSample      8")
            .replace("NDataQtySmp    1", "NDataQtySmp    2")
            .replace("NSplitSize     1", &format!("NSplitSize {split}"));
        fs::write(path, input).unwrap();
        let out = work.join("output");
        let error = run(&[
            work.join("namelist.def").into(),
            source.join("zqp_opt.dat").into(),
            out.clone().into(),
            "--c-bins".into(),
            "-b".into(),
        ])
        .unwrap_err();
        assert!(error.contains("support inconclusive"), "{error}");
        // C v1.5.0 InitFilePhysCal writes the two native integers before sampling.
        assert_eq!(
            fs::read(out.join("zvo_varbin_001.dat")).unwrap(),
            [17_i32.to_ne_bytes(), 1_i32.to_ne_bytes()].concat()
        );
        for suffix in [
            "out",
            "ls_qqqq",
            "ls_out",
            "cisajs",
            "cisajscktalt",
            "cisajscktaltex",
            "ls_cisajs",
            "ls_cisajscktalt",
            "ls_cisajscktaltex",
        ] {
            let file = out.join(format!("zvo_{suffix}_001.dat"));
            assert_eq!(fs::metadata(&file).unwrap().len(), 0, "{file:?}");
        }
        assert!(out.join("zvo_ls_support_001.dat").is_file());
        assert!(!out.join("zvo_var_001.dat").exists());
        assert!(!out.join("zvo_out_002.dat").exists());
        fs::remove_dir_all(work).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for empty-H Lanczos diagnostics"]
    fn lanczos_c_bins_empty_hamiltonian() {
        empty_hamiltonian_bins(1);
    }

    #[cfg(feature = "two-gpu-tests")]
    #[test]
    #[ignore = "requires two CUDA devices for empty-H Lanczos diagnostics"]
    fn two_gpu_lanczos_c_bins_empty_hamiltonian() {
        empty_hamiltonian_bins(2);
    }

    fn empty_hamiltonian_bins(split: usize) {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
        let dir = std::env::temp_dir().join(format!("gpu-zero-h-{split}-{}", std::process::id()));
        copy_corrected_input(&fixture, &dir);
        let input = dir.join("namelist.def");
        let names = fs::read_to_string(&input).unwrap();
        let controls = dir.join("modpara.def");
        let text = fs::read_to_string(&controls)
            .unwrap()
            .replace("NSplitSize     1", &format!("NSplitSize {split}"))
            .replace("NDataQtySmp    1", "NDataQtySmp 2");
        for (step, mode) in [(1, 1), (1, 2), (2, 1)] {
            fs::write(
                &controls,
                text.replace("NLanczosMode 2", &format!("NLanczosMode {mode}"))
                    .replace("NLanczosStep 1", &format!("NLanczosStep {step}")),
            )
            .unwrap();
            for greens in [false, true] {
                let list = names
                    .lines()
                    .filter(|line| {
                        !matches!(
                            line.split_whitespace().next(),
                            Some("Trans" | "CoulombIntra")
                        ) && (greens || !line.contains("BodyG"))
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                fs::write(&input, list + "\n").unwrap();
                let out = dir.join(format!("out-{step}-{mode}-{greens}"));
                let error = run(&[
                    input.clone().into(),
                    fixture.join("zqp_opt.dat").into(),
                    out.clone().into(),
                    "--c-bins".into(),
                    "--walkers".into(),
                    "64".into(),
                ])
                .unwrap_err();
                if step == 2 {
                    assert_eq!(error, "Error: Lanczos2 output failed: Lanczos2 shifted overlap has a non-positive diagonal (LAPACK info=0).");
                } else {
                    assert_eq!(error, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
                }
                let report = fs::read_to_string(out.join("zvo_ls_support_001.dat")).unwrap();
                assert!(report.contains("result=pass"));
                assert_eq!(bin_numbers(&out, "ls_support", 1)[0] as usize, 256);
                let values = bin_numbers(&out, "out", 1);
                // No summands in E or H². Allow roundoff at unit scale.
                // The normalized variance is undefined (0/0).
                assert!(values[..3].iter().all(|x| x.abs() <= f64::EPSILON));
                assert!(values[3].is_nan());
                assert!(out.join("zvo_var_001.dat").is_file());
                assert_eq!(out.join("zvo_cisajs_001.dat").exists(), greens);
                for suffix in ["out", "qqqq", "cisajs", "cisajscktalt", "cisajscktaltex"] {
                    let file = out.join(format!("zvo_ls_{suffix}_001.dat"));
                    if step == 1 && (mode == 2 || matches!(suffix, "out" | "qqqq")) {
                        assert_eq!(fs::metadata(file).unwrap().len(), 0);
                    } else {
                        assert!(!file.exists());
                    }
                }
                for suffix in ["out", "moment"] {
                    let file = out.join(format!("zvo_ls2_{suffix}_001.dat"));
                    if step == 2 {
                        assert_eq!(fs::metadata(file).unwrap().len(), 0);
                    } else {
                        assert!(!file.exists());
                    }
                }
                // Do not reproduce the C/MPICH fallthrough (Julia-mVMC #144).
                assert!(fs::read_dir(&out).unwrap().all(|f| !f
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with("_002.dat")));
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for first-step coefficient failure"]
    fn lanczos_rank_one_cli_retains_ordinary_bin() {
        // C 1.5.0 vmcmain.c writes the ordinary bin before the solve.
        // H = -N is constant for this two-electron fixture.
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
        let dir = std::env::temp_dir().join(format!("gpu-rank-one-{}", std::process::id()));
        copy_corrected_input(&fixture, &dir);
        let input = dir.join("namelist.def");
        let names = fs::read_to_string(&input).unwrap();
        fs::write(
            &input,
            names
                .lines()
                .filter(|l| !l.contains("CoulombIntra"))
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        let mut trans = String::from("====\nNTransfer 8\n====\n====\n====\n");
        for i in 0..4 {
            for s in 0..2 {
                trans.push_str(&format!("{i} {s} {i} {s} 1.0 0.0\n"));
            }
        }
        fs::write(dir.join("trans.def"), trans).unwrap();
        let out = dir.join("out");
        let err = run(&[
            input.into(),
            fixture.join("zqp_opt.dat").into(),
            out.clone().into(),
            "--walkers".into(),
            "256".into(),
        ])
        .unwrap_err();
        assert_eq!(err, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
        assert!(fs::read_to_string(out.join("zvo_ls_support_001.dat"))
            .unwrap()
            .contains("result=pass"));
        for (file, expected) in [("energy.dat", -2.), ("energy_second_moment.dat", 4.)] {
            let value = fs::read_to_string(out.join(file))
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap();
            assert!((value - expected).abs() <= 4. * f64::EPSILON);
        }
        for file in ["green_one.dat", "green_two.dat", "green_two_ex.dat"] {
            assert!(fs::metadata(out.join(file)).unwrap().len() > 0);
        }
        for suffix in ["out", "qqqq", "cisajs", "cisajscktalt", "cisajscktaltex"] {
            assert_eq!(
                fs::metadata(out.join(format!("zvo_ls_{suffix}_001.dat")))
                    .unwrap()
                    .len(),
                0
            );
        }
        let indexed = dir.join("indexed");
        let path = dir.join("modpara.def");
        let text = fs::read_to_string(&path)
            .unwrap()
            .replace("NDataQtySmp    1", "NDataQtySmp    2");
        fs::write(path, text).unwrap();
        let error = run(&[
            dir.join("namelist.def").into(),
            fixture.join("zqp_opt.dat").into(),
            indexed.clone().into(),
            "--c-bins".into(),
        ])
        .unwrap_err();
        assert_eq!(error, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
        assert!((bin_numbers(&indexed, "out", 1)[0] + 2.).abs() <= 4. * f64::EPSILON);
        assert!(indexed.join("zvo_ls_support_001.dat").is_file());
        assert!(!indexed.join("zvo_ls_support_002.dat").exists());
        for suffix in ["out", "qqqq", "cisajs", "cisajscktalt", "cisajscktaltex"] {
            assert_eq!(
                fs::metadata(indexed.join(format!("zvo_ls_{suffix}_001.dat")))
                    .unwrap()
                    .len(),
                0
            );
        }
        // Component repair is enabled for unguided mode 1, exchange path 1.
        let path = dir.join("modpara.def");
        let text = fs::read_to_string(&path)
            .unwrap()
            .replace("NLanczosMode 2", "NLanczosMode 1")
            .replace("NExUpdatePath  0", "NExUpdatePath  1");
        fs::write(path, text).unwrap();
        let repaired = dir.join("repaired");
        let error = run(&[
            dir.join("namelist.def").into(),
            fixture.join("zqp_opt.dat").into(),
            repaired.clone().into(),
            "--c-bins".into(),
        ])
        .unwrap_err();
        assert_eq!(error, mvmc_core::io::LANCZOS_ALPHA_FAILURE);
        let log = fs::read_to_string(repaired.join("sampler_drift_gpu.dat")).unwrap();
        assert_eq!(log.lines().count(), 2);
        assert!(log.contains("\n0 "));
        assert!(!repaired.join("zvo_ls_support_002.dat").exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for first-step corrected Green functions"]
    fn lanczos_corrected_cli_writes_c_operator_labels_and_real_pairs() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809");
        let dir = std::env::temp_dir().join(format!("gpu-corrected-{}", std::process::id()));
        copy_corrected_input(&fixture, &dir);
        let params = dir.join("modpara.def");
        let controls = fs::read_to_string(&params)
            .unwrap()
            .replace("CDataFileHead  zvo", "CDataFileHead  test");
        fs::write(params, controls).unwrap();
        let out = dir.join("out");
        run(&[
            dir.join("namelist.def").into(),
            fixture.join("zqp_opt.dat").into(),
            out.clone().into(),
            "--walkers".into(),
            "256".into(),
        ])
        .unwrap();
        assert!(!out.join("test_nzguide_001.dat").exists());
        check_corrected_pairs(&out, "test", &fixture.join("corrected/expected"), false);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for complex first-step corrected Green functions"]
    fn lanczos_complex_cli_preserves_corrected_phases() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/complex");
        let out = std::env::temp_dir().join(format!("gpu-complex-ls-{}", std::process::id()));
        run(&[
            fixture.join("namelist.def").into(),
            fixture.join("zqp_opt.dat").into(),
            out.clone().into(),
        ])
        .unwrap();
        check_corrected_pairs(&out, "zvo", &fixture.join("expected"), true);
        fs::remove_dir_all(out).unwrap();
    }

    fn check_corrected_pairs(out: &Path, head: &str, expected_dir: &Path, complex: bool) {
        // XORWOW and C/SFMT visit different states. Compare C's labels and pair
        // order here. The saved-state replay checks corrected values separately.
        for (suffix, nlabel) in [("cisajs", 4), ("cisajscktalt", 8), ("cisajscktaltex", 0)] {
            let name = format!("ls_{suffix}_001.dat");
            let actual = fs::read_to_string(out.join(format!("{head}_{name}"))).unwrap();
            let reference = fs::read_to_string(expected_dir.join(format!("zvo_{name}"))).unwrap();
            let mut has_phase = false;
            assert_eq!(
                actual.trim().lines().count(),
                reference.trim().lines().count()
            );
            for (line, want) in actual.trim().lines().zip(reference.trim().lines()) {
                let fields: Vec<_> = line.split_whitespace().collect();
                let expected: Vec<_> = want.split_whitespace().collect();
                assert_eq!(fields.len(), expected.len());
                assert_eq!(fields[..nlabel], expected[..nlabel]);
                for pair in fields[nlabel..].chunks(2) {
                    assert!(pair[0].parse::<f64>().unwrap().is_finite());
                    let imag = pair[1].parse::<f64>().unwrap();
                    assert!(imag.is_finite());
                    has_phase |= imag.abs() > 1e-8;
                    if !complex {
                        assert_eq!(pair[1], "0.0");
                    }
                }
            }
            assert_eq!(has_phase, complex, "{suffix}");
        }
    }

    fn check_stabilized_file(got: &str, want: &str) {
        assert_eq!(got.lines().count(), want.lines().count());
        for (a, b) in got.lines().zip(want.lines()) {
            if b.starts_with("hist ") || b.starts_with("# ") && !b.contains("c0_re=") {
                assert_eq!(a, b);
                continue;
            }
            assert_eq!(a.split_whitespace().count(), b.split_whitespace().count());
            for (x, y) in a.split_whitespace().zip(b.split_whitespace()) {
                let split = |v| str::rsplit_once(v, '=').unwrap_or(("", v));
                let ((k, x), (key, y)) = (split(x), split(y));
                assert_eq!(k, key);
                if let Ok(reference) = y.parse::<f64>() {
                    // Same log-scaled component bounds as the GC library tests.
                    assert!(
                        (x.parse::<f64>().unwrap() - reference).abs()
                            <= 2e-12 + 2e-13 * reference.abs()
                    );
                } else {
                    assert_eq!(x, y);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_indexed_bins_match_c_and_stop_at_gevp_failure() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for case in ["general", "ap"] {
            let root = fixtures.join("gc_811").join(case);
            let dir = std::env::temp_dir()
                .join(format!("gc-stabilized-bins-{case}-{}", std::process::id()));
            copy_fixture_files(&root, &dir);
            let params = dir.join("modpara_pl.def");
            let text = fs::read_to_string(&params)
                .unwrap()
                .replace("NDataQtySmp    1", "NDataQtySmp    2");
            fs::write(params, text).unwrap();
            let out = dir.join("out");
            let result = run(&[
                dir.join("namelist_pl.def").into_os_string(),
                dir.join("initial.def").into_os_string(),
                out.clone().into_os_string(),
            ]);
            let bins = if case == "ap" {
                let error = result.unwrap_err();
                assert!(
                    error.contains("bin 2") && error.contains("anti-Hermitian"),
                    "{error}"
                );
                1
            } else {
                result.unwrap();
                2
            };
            assert_eq!(fs::read_dir(&out).unwrap().count(), bins * 2);
            for idx in 1..=bins {
                let expected = if idx == 1 {
                    root.join("expected_pl")
                } else {
                    fixtures.join("stabilized_967")
                };
                for kind in ["pl_out", "gc_pl_number"] {
                    let file = format!("zvo_{kind}_{idx:03}.dat");
                    check_stabilized_file(
                        &fs::read_to_string(out.join(&file)).unwrap(),
                        &fs::read_to_string(expected.join(file)).unwrap(),
                    );
                }
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gc_initialization_matches_c_without_restart_and_with_overlays() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let check = |actual: &Path, expected: &Path, file: &str, eps: f64| {
            let read = |dir: &Path| {
                fs::read_to_string(dir.join(file))
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            };
            let (a, b) = (read(actual), read(expected));
            assert_eq!(a.len(), b.len());
            // Same bounds as the three-step GC CLI tests for particle counts,
            // local energy reductions and the regularized dense solve.
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(
                    (x - y).abs() <= eps * (1. + 10. * y.abs()),
                    "{file}[{i}] {x} vs {y}"
                );
            }
        };
        for case in ["general", "s1", "ap", "overlay"] {
            let dir = std::env::temp_dir().join(format!("gc-init-{case}-{}", std::process::id()));
            let source =
                fixtures
                    .join("gc_811")
                    .join(if case == "overlay" { "general" } else { case });
            let expected = fixtures.join("gc_1201").join(case);
            copy_fixture_files(&source, &dir);
            fs::remove_file(dir.join("initial.def")).unwrap();
            let restart = source.join("initial.def");
            if case == "overlay" {
                for name in ["in_gutz.def", "in_orb.def"] {
                    fs::copy(expected.join(name), dir.join(name)).unwrap();
                }
                for list in ["namelist.def", "namelist_opt.def"] {
                    let path = dir.join(list);
                    let text = fs::read_to_string(&path).unwrap();
                    fs::write(
                        path,
                        format!("{text}\nInGutzwiller in_gutz.def\nInOrbitalGeneral in_orb.def\n"),
                    )
                    .unwrap();
                }
                let out = dir.join("phys");
                run(&[
                    dir.join("namelist.def").into(),
                    restart.clone().into(),
                    out.clone().into(),
                    "--gc-c-replay".into(),
                ])
                .unwrap();
                check(&out, &expected, "zvo_out_001.dat", 1e-13);
                check(&out, &expected, "zvo_gc.dat", 1e-14);
            }
            let optimize = |name: &str, replay: bool| {
                let mut args = vec![dir.join("namelist_opt.def").into(), dir.join(name).into()];
                if case == "overlay" {
                    args.push(restart.clone().into());
                }
                if replay {
                    args.push("--gc-c-replay".into());
                } else {
                    args.extend(["--walkers".into(), "8".into()]);
                }
                super::super::opt::run(&args)
            };
            let result = optimize("opt", true);
            if case == "ap" {
                let failure = result.unwrap_err();
                assert!(
                    failure.contains("initial sectors exhausted at zero amplitude"),
                    "{failure}"
                );
                assert!(!dir.join("opt/zqp_opt.dat").exists());
            } else {
                result.unwrap();
                check(&dir.join("opt"), &expected, "zqp_opt.dat", 1e-12);
                check(&dir.join("opt"), &expected, "zvo_gc.dat", 1e-14);
                optimize("first", false).unwrap();
                optimize("repeat", false).unwrap();
                check(
                    &dir.join("repeat"),
                    &dir.join("first"),
                    "zqp_opt.dat",
                    1e-12,
                );
                check(&dir.join("repeat"), &dir.join("first"), "zvo_gc.dat", 1e-14);
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gc_cli_dispatches_replay_and_resident_walkers() {
        let case = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/ap");
        let out = std::env::temp_dir().join(format!("gc-cli-{}", std::process::id()));
        let mut args = vec![
            case.join("namelist.def").into_os_string(),
            case.join("initial.def").into_os_string(),
            out.clone().into_os_string(),
            OsString::from("--gc-c-replay"),
        ];
        run(&args).unwrap();
        let read = |p: PathBuf| {
            fs::read_to_string(p)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        let got = read(out.join("zvo_out_001.dat"));
        let reference = read(case.join("expected/zvo_out_001.dat"));
        assert_eq!(got.len(), reference.len());
        for (a, b) in got.iter().zip(reference) {
            // Same small-system contraction bounds as the GC library tests.
            assert!((a - b).abs() <= 1e-13 + 1e-12 * b.abs());
        }
        fs::remove_dir_all(&out).unwrap();
        args.pop();
        args.extend(["--walkers".into(), "3".into()]);
        assert!(run(&args).unwrap_err().contains("divide NVMCSample"));
        assert!(!out.exists());
        *args.last_mut().unwrap() = "8".into();
        run(&args).unwrap();
        assert!(out.join("zvo_anomalousg_001.dat").is_file());
        fs::remove_dir_all(out).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_gc_cli_writes_energy_and_number_reports() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for case in ["gc_811/ap", "gc_824/general5"] {
            let case = fixtures.join(case);
            let out = std::env::temp_dir().join(format!("gc-pl-cli-{}", std::process::id()));
            let mut args = vec![
                case.join("namelist_pl.def").into_os_string(),
                case.join("initial.def").into_os_string(),
                out.clone().into_os_string(),
                OsString::from("--gc-c-replay"),
            ];
            assert!(run(&args).unwrap_err().contains("ordinary"));
            assert!(!out.exists());
            args.pop();
            run(&args).unwrap();
            assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
            for file in ["zvo_pl_out_001.dat", "zvo_gc_pl_number_001.dat"] {
                let got = fs::read_to_string(out.join(file)).unwrap();
                let want = fs::read_to_string(case.join("expected_pl").join(file)).unwrap();
                check_stabilized_file(&got, &want);
            }
            fs::remove_dir_all(out).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_cli_measures_resident_traffic_against_c_reports() {
        use tenferro_ext::raw_exec::raw_exec_counters;

        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let out = std::env::temp_dir().join(format!("resident-traffic-{}", std::process::id()));
        let energy = "zvo_pl_out_001.dat";
        let number = "zvo_gc_pl_number_001.dat";
        for (case, list, reports) in [
            (
                "stabilized_809/mobile16",
                "namelist.def",
                &[(energy, "order1.dat")][..],
            ),
            (
                "krylov_1167/compact",
                "namelist.def",
                &[(energy, energy)][..],
            ),
            (
                "gc_824/ap1",
                "namelist_pl.def",
                &[
                    (energy, "expected_pl/zvo_pl_out_001.dat"),
                    (number, "expected_pl/zvo_gc_pl_number_001.dat"),
                ][..],
            ),
        ] {
            let dir = fixtures.join(case);
            let args =
                [dir.join(list), dir.join("initial.def"), out.clone()].map(PathBuf::into_os_string);
            let before = raw_exec_counters();
            run(&args).unwrap();
            let traffic = raw_exec_counters() - before;
            eprintln!("{case} {traffic:?}");
            // One upload and one download for each of the fit and final phases.
            assert_eq!((traffic.upload_calls, traffic.download_calls), (2, 2));
            assert_eq!(traffic.synchronizations, 4);
            assert_eq!(fs::read_dir(&out).unwrap().count(), reports.len());
            for &(file, reference) in reports {
                check_stabilized_file(
                    &fs::read_to_string(out.join(file)).unwrap(),
                    &fs::read_to_string(dir.join(reference)).unwrap(),
                );
            }
            fs::remove_dir_all(&out).unwrap();
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn gc_memory_preflight_rejects_walkers_before_upload() {
        use tenferro_ext::raw_exec::raw_exec_counters;
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/general");
        let dir = std::env::temp_dir().join(format!("gc-budget-{}", std::process::id()));
        copy_fixture_files(&fixture, &dir);
        let out = dir.join("out");
        for suffix in ["", "_opt"] {
            let params = dir.join(format!("modpara{suffix}.def"));
            // Over 2 TiB of tape, while each column still fits the CUDA index.
            let text = fs::read_to_string(&params)
                .unwrap()
                .replace("NVMCWarmUp 8", "NVMCWarmUp 10000000")
                .replace("NVMCSample 64", "NVMCSample 4096");
            fs::write(params, text).unwrap();
            let list = dir.join(format!("namelist{suffix}.def"));
            let before = raw_exec_counters();
            let error = if suffix.is_empty() {
                run(&[
                    list.into(),
                    dir.join("initial.def").into(),
                    out.clone().into(),
                ])
            } else {
                super::super::opt::run(&[list.into(), out.clone().into()])
            }
            .unwrap_err();
            assert_eq!((raw_exec_counters() - before).upload_calls, 0);
            for expected in [
                "CUDA out of memory: 4096 walkers, 4 sites, QP planes=1",
                "require at least",
                "bytes free",
                "Largest walker count dividing NVMCSample",
            ] {
                assert!(error.contains(expected), "{error}");
            }
            assert!(!error.contains("unsupported operation"), "{error}");
            assert!(!out.exists());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn positive_window_override_runs_on_empty_canonical_input() {
        let dir = std::env::temp_dir().join(format!("override-canonical-{}", std::process::id()));
        copy_real_lanczos_input(&dir);
        let path = dir.join("modpara.def");
        let text = fs::read_to_string(&path)
            .unwrap()
            .replace("NDataQtySmp    1", "NDataQtySmp -1")
            .replace("NLanczosMode    1", "NLanczosMode 0")
            .replace("NLanczosStep    2", "NLanczosStep 1");
        fs::write(path, text).unwrap();
        let input = mvmc_core::ExpertInput::parse_namelist(dir.join("namelist.def")).unwrap();
        assert_eq!(input.data().modpara.n_data_qty_smp, -1);
        let report = run_gpu_phys_cal_with_diagnostics(
            input,
            PhysCalConfig {
                opt_para: Some(dir.join("zqp_opt.dat")),
                nsamples: Some(1),
                walkers: Some(8),
                ..Default::default()
            },
            |_, _, _| unreachable!(),
            |_| {},
            |_| unreachable!(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(report.energy_windows.len(), 1);
        assert!(report.energy.is_finite());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn canonical_physcal_checks_empty_windows_without_cuda() {
        let dir = std::env::temp_dir().join(format!("empty-canonical-{}", std::process::id()));
        copy_real_lanczos_input(&dir);
        let params = dir.join("modpara.def");
        let original = fs::read_to_string(&params).unwrap();
        let list = dir.join("namelist.def");
        let restart = dir.join("zqp_opt.dat");
        let out = dir.join("out");
        let args = [list.clone(), restart.clone(), out.clone()].map(PathBuf::into_os_string);
        for order in 0..=2 {
            for count in [-1, 0] {
                let text = original
                    .replace("NDataQtySmp    1", &format!("NDataQtySmp {count}"))
                    .replace(
                        "NLanczosMode    1",
                        if order == 0 {
                            "NLanczosMode 0"
                        } else {
                            "NLanczosMode 1"
                        },
                    )
                    .replace(
                        "NLanczosStep    2",
                        &format!("NLanczosStep {}", order.max(1)),
                    );
                fs::write(&params, text).unwrap();
                run(&args).unwrap();
                assert!(!out.exists());
            }
        }
        let mut invalid = args.to_vec();
        invalid.extend(["--walkers".into(), "0".into()]);
        assert!(run(&invalid).unwrap_err().contains("walkers"));
        fs::remove_file(restart).unwrap();
        assert!(run(&args).is_err());
        assert!(!out.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn physcal_cli_checks_empty_runs_without_cuda() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (case, list, parameters) in [
            ("stabilized_809/mobile16", "namelist.def", "modpara.def"),
            ("krylov_1167/compact", "namelist.def", "mod.def"),
            ("gc_824/ap1", "namelist_pl.def", "modpara_pl.def"),
            ("gc_811/ap", "namelist.def", "modpara.def"),
            ("gc_811/general", "namelist.def", "modpara.def"),
            ("gc_811/s1", "namelist.def", "modpara.def"),
        ] {
            let dir = std::env::temp_dir().join(format!("empty-bins-{}", std::process::id()));
            copy_fixture_files(&fixtures.join(case), &dir);
            let out = dir.join("out");
            let params = dir.join(parameters);
            let original = fs::read_to_string(&params).unwrap();
            let args =
                [dir.join(list), dir.join("initial.def"), out.clone()].map(PathBuf::into_os_string);
            let write_counts = |count: i64, short: bool| {
                let mut text = String::new();
                for line in original.lines() {
                    if line.starts_with("NDataQtySmp") {
                        text.push_str(&format!("NDataQtySmp {count}"));
                    } else if short && line.starts_with("NVMCSample") {
                        text.push_str("NVMCSample 7");
                    } else {
                        text.push_str(line);
                    }
                    text.push('\n');
                }
                fs::write(&params, text).unwrap();
            };
            for count in [-1, 0] {
                write_counts(count, false);
                run(&args).unwrap();
                if case.starts_with("gc_811/") {
                    let mut replay = args.to_vec();
                    replay.push("--gc-c-replay".into());
                    run(&replay).unwrap();
                }
                assert!(!out.exists());
            }
            if !case.starts_with("gc_811/") {
                write_counts(1, true);
                assert!(run(&args).unwrap_err().contains("Lanczos"));
                write_counts(0, true);
                run(&args).unwrap();
                assert!(!out.exists());
            }
            fs::remove_file(dir.join("initial.def")).unwrap();
            assert!(run(&args).is_err());
            assert!(!out.exists());
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn stabilized_cli_rejects_invalid_seed_before_cuda() {
        for value in [None, Some("-1"), Some("1.5"), Some("4294967296")] {
            let mut args = vec!["--seed".into()];
            args.extend(value.map(OsString::from));
            assert_eq!(
                run(&args).unwrap_err(),
                "--seed requires an unsigned 32-bit integer"
            );
        }
        let args = ["--seed", "0", "--seed", "1"].map(OsString::from);
        assert_eq!(run(&args).unwrap_err(), "--seed may only be specified once");
    }

    #[test]
    fn stabilized_cli_rejects_invalid_chains_before_cuda() {
        for flag in ["--chains", "--mpi-ranks"] {
            for value in [None, Some("0"), Some("-1"), Some("2.5")] {
                let mut args = vec![flag.into()];
                args.extend(value.map(OsString::from));
                assert_eq!(
                    run(&args).unwrap_err(),
                    format!("{flag} requires a positive integer")
                );
            }
        }
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let out = std::env::temp_dir().join(format!("gpu-invalid-chains-{}", std::process::id()));
        let reject = |namelist: &str, flags: &[&str], expected: &str| {
            let mut args = vec![
                fixtures.join(namelist).into_os_string(),
                "unused-params".into(),
                out.clone().into_os_string(),
            ];
            args.extend(flags.iter().map(|&flag| OsString::from(flag)));
            let err = run(&args).unwrap_err();
            assert!(err.contains(expected), "{namelist} {flags:?}: {err}");
            assert!(!out.exists());
        };
        for name in ["lanczos2_809/real/namelist.def", "gc_811/ap/namelist.def"] {
            reject(name, &["--chains", "1"], "--chains requires stabilized");
            reject(
                name,
                &["--mpi-ranks", "1"],
                "--mpi-ranks requires stabilized",
            );
        }
        for name in [
            "stabilized_809/mobile24/namelist.def",
            "gc_811/ap/namelist_pl.def",
        ] {
            for flag in ["--chains", "--mpi-ranks", "--seed"] {
                reject(name, &[flag, "2", flag, "2"], "only be specified once");
                reject(name, &[flag, "2", "--walkers", "1"], "--walkers");
                reject(name, &[flag, "2", "--green-windows"], "Green windows");
                reject(name, &[flag, "2", "--gc-c-replay"], "--gc-c-replay");
            }
            reject(name, &["--walkers", "1"], "--walkers");
            reject(
                name,
                &["--mpi-ranks", "3", "--chains", "2"],
                "either --chains or --mpi-ranks",
            );
            reject(
                name,
                &["--mpi-ranks", "2147483648"],
                "--mpi-ranks must be a positive 32-bit integer",
            );
        }
        let dir = std::env::temp_dir().join(format!("gpu-invalid-split-{}", std::process::id()));
        copy_fixture_files(&fixtures.join("gc_811/ap"), &dir);
        let params = dir.join("modpara_pl.def");
        let controls = fs::read_to_string(&params).unwrap();
        for split in ["0", "-1"] {
            fs::write(
                &params,
                controls.replace("NSplitSize     1", &format!("NSplitSize {split}")),
            )
            .unwrap();
            reject(
                dir.join("namelist_pl.def").to_str().unwrap(),
                &["--mpi-ranks", "3"],
                "NSplitSize must be a positive 32-bit integer",
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_cli_seed_overrides_negative_file_seed_in_both_ensembles() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (case, suffix, seed, reference) in [
            ("stabilized_809/mobile24", "", "1", "order1.dat"),
            (
                "gc_811/ap",
                "_pl",
                "91807",
                "expected_pl/zvo_pl_out_001.dat",
            ),
        ] {
            let source = fixtures.join(case);
            let dir = std::env::temp_dir().join(format!("gpu-seed{suffix}-{}", std::process::id()));
            copy_fixture_files(&source, &dir);
            let params = dir.join(format!("modpara{suffix}.def"));
            let controls = fs::read_to_string(&params).unwrap();
            let original = format!("RndSeed        {seed}");
            assert!(controls.contains(&original));
            fs::write(params, controls.replace(&original, "RndSeed -1")).unwrap();
            let out = dir.join("out");
            run(&[
                dir.join(format!("namelist{suffix}.def")).into(),
                dir.join("initial.def").into(),
                out.clone().into(),
                "--seed".into(),
                seed.into(),
            ])
            .unwrap();
            check_stabilized_file(
                &fs::read_to_string(out.join("zvo_pl_out_001.dat")).unwrap(),
                &fs::read_to_string(source.join(reference)).unwrap(),
            );
            if case == "gc_811/ap" {
                check_stabilized_file(
                    &fs::read_to_string(out.join("zvo_gc_pl_number_001.dat")).unwrap(),
                    &fs::read_to_string(source.join("expected_pl/zvo_gc_pl_number_001.dat"))
                        .unwrap(),
                );
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    // Three virtual ranks form two groups when the last group has only one rank.
    // Compare both CLI paths with the same two-chain C MPI reports.
    fn check_two_chains(
        dir: &Path,
        list: &str,
        restart: &str,
        params: &Path,
        controls: &str,
        reports: &[(&str, &str)],
    ) {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for (flag, count, split) in [("--chains", "2", 1), ("--mpi-ranks", "3", 2)] {
            fs::write(
                params,
                controls.replace("NSplitSize     1", &format!("NSplitSize {split}")),
            )
            .unwrap();
            let out = dir.join(flag);
            run(&[
                dir.join(list).into(),
                dir.join(restart).into(),
                out.clone().into(),
                flag.into(),
                count.into(),
            ])
            .unwrap();
            assert_eq!(fs::read_dir(&out).unwrap().count(), reports.len());
            for &(report, reference) in reports {
                let got = fs::read_to_string(out.join(report)).unwrap();
                let want = fs::read_to_string(fixtures.join(reference)).unwrap();
                check_stabilized_file(&got, &want);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_gc_cli_chains_report_combined_sample_and_block_counts() {
        let case = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/gc_811/ap");
        let dir = std::env::temp_dir().join(format!("gpu-gc-cli-chains-{}", std::process::id()));
        copy_fixture_files(&case, &dir);
        let params = dir.join("modpara_pl.def");
        let controls = fs::read_to_string(&params)
            .unwrap()
            .replace("NVMCSample 64", "NVMCSample 32");
        check_two_chains(
            &dir,
            "namelist_pl.def",
            "initial.def",
            &params,
            &controls,
            &[
                ("zvo_pl_out_001.dat", "gc_824/multichain/ap.dat"),
                (
                    "zvo_gc_pl_number_001.dat",
                    "gc_824/multichain/ap.number.dat",
                ),
            ],
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_cli_chains_match_c_mpi_sample_counts() {
        let dir = std::env::temp_dir().join(format!("gpu-cli-chains-{}", std::process::id()));
        copy_real_lanczos_input(&dir);
        let params = dir.join("modpara.def");
        let controls = fs::read_to_string(&params)
            .unwrap()
            .replace("NVMCWarmUp      32", "NVMCWarmUp 1")
            .replace("NVMCSample      256", "NVMCSample 32");
        check_two_chains(
            &dir,
            "namelist.def",
            "zqp_opt.dat",
            &params,
            &format!("{controls}\nNLanczosEstimatorMode 1\n"),
            &[("zvo_pl_out_001.dat", "stabilized_809/multichain/real2.dat")],
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn stabilized_cli_writes_the_c_report_only() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        let dir = std::env::temp_dir().join(format!("stabilized-cli-{}", std::process::id()));
        copy_real_lanczos_input(&dir);
        let params = dir.join("modpara.def");
        let controls = fs::read_to_string(&params)
            .unwrap()
            .replace("CDataFileHead  zvo", "CDataFileHead  test")
            .replace("NDataQtySmp    1", "NDataQtySmp    2");
        fs::write(params, format!("{controls}\nNLanczosEstimatorMode 1\n")).unwrap();
        let out = dir.join("out");
        let mut args = vec![
            dir.join("namelist.def").into_os_string(),
            dir.join("zqp_opt.dat").into_os_string(),
            out.clone().into_os_string(),
            OsString::from("--green-windows"),
        ];
        assert!(run(&args).unwrap_err().contains("Green windows"));
        assert!(!out.exists());
        args.pop();
        run(&args).unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        for (index, reference) in [
            (1, "stabilized_809/real2.dat"),
            (2, "stabilized_967/real_002.dat"),
        ] {
            let got = fs::read_to_string(out.join(format!("test_pl_out_{index:03}.dat"))).unwrap();
            check_stabilized_file(&got, &fs::read_to_string(fixtures.join(reference)).unwrap());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn window_output_has_explicit_indices_and_opt_in_green_rows() {
        let output = std::env::temp_dir().join(format!(
            "mvmc-cli729-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut result = PhysCalResult {
            backflow_drift: None,
            sampler_drift: None,
            lanczos: None,
            second: None,
            energy: 1.5,
            energy_imag: 0.,
            energy_second_moment: 2.5,
            green_one: vec![0.3],
            green_two: vec![0.25],
            green_n_body: vec![0.75],
            green_n_body_imag: vec![0.125],
            green_two_ex: vec![-0.5],
            green_one_imag: vec![0.25],
            green_two_imag: vec![-0.75],
            green_two_ex_imag: vec![-0.125],
            seed: 79,
            walkers: 8,
            nsamples: 2,
            warmup: 128,
            interval: 16,
            energy_windows: vec![
                EnergyWindow {
                    energy: 1.,
                    energy_imag: 0.,
                    energy_second_moment: 1.,
                },
                EnergyWindow {
                    energy: 2.,
                    energy_imag: 0.,
                    energy_second_moment: 4.,
                },
            ],
            green_windows: None,
            twist: vec![num_complex::Complex64::new(0., 0.25)],
        };
        write_result(&output, &result, "zvo", None).unwrap();
        check_green_means(&output, &result);
        let twist: Vec<f64> = fs::read_to_string(output.join("twist.dat"))
            .unwrap()
            .split_whitespace()
            .map(|column| column.parse().unwrap())
            .collect();
        assert_eq!(twist.len(), 4);
        for (actual, expected) in
            twist
                .into_iter()
                .zip([0., 0.25, 0.25, std::f64::consts::FRAC_PI_2])
        {
            assert!((actual - expected).abs() <= f64::EPSILON);
        }
        let text = fs::read_to_string(output.join("energy_windows.dat")).unwrap();
        let rows: Vec<Vec<f64>> = text
            .lines()
            .skip(1)
            .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
            .collect();
        assert_eq!(rows, [vec![0., 1., 0., 1.], vec![1., 2., 0., 4.]]);
        assert!(!output.join("green_one_windows.dat").exists());
        assert_eq!(
            fs::read_to_string(output.join("energy_second_moment.dat"))
                .unwrap()
                .trim()
                .parse::<f64>()
                .unwrap(),
            2.5
        );
        fs::remove_dir_all(&output).unwrap();
        result.green_windows = Some(vec![
            GreenWindow {
                green_one: vec![0.2],
                green_one_imag: vec![0.125],
                green_two: vec![0.125],
                green_two_imag: vec![-0.5],
                green_two_ex: vec![-0.25],
                green_two_ex_imag: vec![-0.25],
                green_n_body: vec![0.5],
                green_n_body_imag: vec![0.],
            },
            GreenWindow {
                green_one: vec![0.4],
                green_one_imag: vec![0.375],
                green_two: vec![0.375],
                green_two_imag: vec![-1.0],
                green_two_ex: vec![-0.75],
                green_two_ex_imag: vec![0.],
                green_n_body: vec![1.0],
                green_n_body_imag: vec![0.25],
            },
        ]);
        write_result(&output, &result, "zvo", None).unwrap();
        check_green_means(&output, &result);
        for (name, re, im) in [
            (
                "green_one_windows.dat",
                &result.green_one,
                &result.green_one_imag,
            ),
            (
                "green_two_windows.dat",
                &result.green_two,
                &result.green_two_imag,
            ),
            (
                "green_two_ex_windows.dat",
                &result.green_two_ex,
                &result.green_two_ex_imag,
            ),
            (
                "green_n_body_windows.dat",
                &result.green_n_body,
                &result.green_n_body_imag,
            ),
        ] {
            let text = fs::read_to_string(output.join(name)).unwrap();
            let rows: Vec<Vec<f64>> = text
                .lines()
                .skip(1)
                .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
                .collect();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0][..2], [0., 0.]);
            assert_eq!(rows[1][..2], [1., 0.]);
            assert!((0.5 * (rows[0][2] + rows[1][2]) - re[0]).abs() <= f64::EPSILON);
            assert!((0.5 * (rows[0][3] + rows[1][3]) - im[0]).abs() <= f64::EPSILON);
        }
        assert!(fs::read_to_string(output.join("sampling.txt"))
            .unwrap()
            .contains("warmup 128\ninterval 16\nseed 79"));
        assert!(write_result(&output, &result, "zvo", None).is_err());
        fs::remove_dir_all(output).unwrap();
    }

    fn check_green_means(output: &Path, result: &PhysCalResult) {
        for (name, expected) in [
            ("green_one.dat", &result.green_one),
            ("green_one_imag.dat", &result.green_one_imag),
            ("green_two.dat", &result.green_two),
            ("green_two_imag.dat", &result.green_two_imag),
            ("green_two_ex.dat", &result.green_two_ex),
            ("green_two_ex_imag.dat", &result.green_two_ex_imag),
        ] {
            let expected = format!("{:.17e}\n", expected[0]);
            assert_eq!(fs::read_to_string(output.join(name)).unwrap(), expected);
        }
        assert_eq!(
            fs::read_to_string(output.join("green_n_body.dat")).unwrap(),
            format!(
                "{:.17e} {:.17e}\n",
                result.green_n_body[0], result.green_n_body_imag[0]
            )
        );
    }
}
