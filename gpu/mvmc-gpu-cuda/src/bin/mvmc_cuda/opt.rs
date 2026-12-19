//! Opt CLI: resolve input controls outside the timed library API, then export
//! averaged and final parameters in C's six-diagnostic / parameter-triple record layout.
use mvmc_core::{io::CDouble, InitialDef};
use mvmc_gpu_cuda::opt::{
    run_gpu_para_opt_with_history, run_gpu_para_opt_with_restart, OptConfig, OptResult,
};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const HELP: &str = "usage: mvmc-cuda resident-opt NAMELIST NEW_OUTPUT_DIR [INITPARA] [OPTIONS]
Options: -b --walkers N --steps N --seed U32 --device N --warmup N --interval N
Without --seed a negative RndSeed selects Unix seconds and prints the seed for reuse.
Canonical only: --samples-per-walker N (positive, default 1).
NSplitSize=2 uses --device and the next visible device for real or complex direct Opt
including BackFlow. Normal orbitals allow paths 0-2 and 4-6, general orbitals 0-5.
Canonical Opt requires at least two walkers. Both GPUs evaluate a single projection
plane locally. Each interval adds one sample per walker to the shared SR step.
Mixed local spins allow paths 1 and 2, plus 3 for KondoGC. Pure spins require 2.
Real RBM requires path 0 or 1. DH2 and DH4 are supported.
Twist operators are measured in PhysCal only.
With reweight=1, all windows share one total weight across both devices.
OptTrans weights are optimized in this mode and included in restart records.
After one warmup, each SR step measures all walkers after each of N intervals.
Warmup and interval overrides count proposals per walker.
Defaults: NVMCSample walkers, NSROptItrStep steps, RndSeed;
warmup = NVMCWarmUp * NVMCInterval * Nsite, interval = NVMCInterval * Nsite.
Canonical warmup and interval each allow up to 2147483647 proposals per walker.
Canonical sampler matrices use 32 bytes × electrons² × planes per walker
(64 bytes for complex mode). The startup check reports a lower bound.
Ordinary proposals use 20 bytes per walker in a reusable 64 MiB tape
(or one ensemble hop if larger). Projected packets have variable widths.
-b also writes HEAD_varbin_NNN.dat with each canonical step's pre-SR parameters.
Canonical output: zqp_opt.dat (last NSROptItrSmp steps, capped by --steps),
zqp_final.dat (final step only), zvo_out.dat, zvo_SRinfo.dat, sampling.txt.
GC also supports NSplitSize=2 for direct SR, including one replay walker.
GC uses -b to replace the text parameter history with an indexed varbin file.
GC writes the C history, GC moments and averaged restart. Use --gc-c-replay
for a single SFMT reference chain. GC intervals are whole multiples of
Nsite and warmup is a whole number of intervals.";

struct Command {
    input: mvmc_core::ExpertInput,
    output: PathBuf,
    config: OptConfig,
    replay: bool,
    binary: bool,
}

impl Command {
    fn parse(args: &[OsString]) -> Result<Self, String> {
        let mut paths = Vec::new();
        let mut overrides = Vec::new();
        let mut i = 0;
        let mut replay = false;
        let mut binary = false;
        while i < args.len() {
            if args[i] == "-b" {
                binary = true;
                i += 1;
                continue;
            }
            if args[i].to_string_lossy().starts_with("--") {
                let flag = args[i].to_str().ok_or("invalid option name")?;
                if flag == "--gc-c-replay" {
                    replay = true;
                    i += 1;
                    continue;
                }
                if ![
                    "--walkers",
                    "--samples-per-walker",
                    "--steps",
                    "--seed",
                    "--device",
                    "--warmup",
                    "--interval",
                ]
                .contains(&flag)
                {
                    return Err(format!("unknown option {flag}\n{HELP}"));
                }
                let value = args
                    .get(i + 1)
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                overrides.push((flag, value));
                i += 2;
            } else {
                paths.push(PathBuf::from(&args[i]));
                i += 1;
            }
        }
        if !(2..=3).contains(&paths.len()) {
            return Err(HELP.into());
        }
        if paths[1].exists() {
            return Err(format!("output already exists: {}", paths[1].display()));
        }
        let input = mvmc_core::ExpertInput::parse_namelist(&paths[0])?;
        let m = &input.data().modpara;
        if replay && !m.grand_canonical {
            return Err("--gc-c-replay requires GC".into());
        }
        let length = |x: i64| usize::try_from(x).map_err(|_| "negative run length".to_string());
        let interval = length(m.nvmc_interval)?
            .checked_mul(length(m.nsite)?)
            .ok_or_else(|| format!("NVMCInterval × Nsite exceeds {}", usize::MAX))?;
        let warmup = length(m.nvmc_warmup)?
            .checked_mul(interval)
            .ok_or_else(|| format!("NVMCWarmUp × NVMCInterval × Nsite exceeds {}", usize::MAX))?;
        let mut config = OptConfig {
            nsteps: length(m.nsr_opt_itr_step)?,
            walkers: Some(if replay { 1 } else { length(m.nvmc_sample)? }),
            warmup: Some(warmup),
            interval: Some(interval),
            initial_def: paths
                .get(2)
                .cloned()
                .map(InitialDef::Path)
                .unwrap_or(InitialDef::Auto),
            ..Default::default()
        };
        for (flag, value) in overrides {
            if flag == "--seed" {
                config.seed = Some(value.parse().map_err(|_| "invalid --seed")?);
                continue;
            }
            let n = value
                .parse::<usize>()
                .map_err(|_| format!("invalid {flag}"))?;
            match flag {
                "--walkers" => config.walkers = Some(n),
                "--samples-per-walker" => {
                    if m.grand_canonical {
                        return Err("--samples-per-walker requires canonical Opt".into());
                    }
                    if n == 0 {
                        return Err("--samples-per-walker must be positive".into());
                    }
                    config.samples_per_walker = n;
                }
                "--steps" => config.nsteps = n,
                "--device" => config.device = n,
                "--warmup" => config.warmup = Some(n),
                "--interval" => config.interval = Some(n),
                _ => unreachable!(),
            }
        }
        if config.nsteps == 0 || config.walkers == Some(0) {
            return Err("walkers and steps must be positive".into());
        }
        if replay && config.walkers != Some(1) {
            return Err("--gc-c-replay requires one walker".into());
        }
        Ok(Self {
            binary,
            replay,
            input,
            output: paths[1].clone(),
            config,
        })
    }
}

fn run_gc(cmd: Command) -> Result<(), String> {
    use mvmc_gpu_cuda::grand_canonical::{run_gc_opt, GcOutput, GcSampling};
    let (mut data, path) = cmd.input.into_parts();
    let c = cmd.config;
    let m = &mut data.modpara;
    let ns = usize::try_from(m.nsite).map_err(|_| "invalid Nsite")?;
    let interval = c.interval.unwrap();
    let warmup = c.warmup.unwrap();
    if ns == 0 || interval == 0 || !interval.is_multiple_of(ns) || !warmup.is_multiple_of(interval)
    {
        return Err(
            "GC requires a positive interval divisible by Nsite and warmup divisible by interval"
                .into(),
        );
    }
    m.nvmc_interval = (interval / ns)
        .try_into()
        .map_err(|_| "interval overflow")?;
    m.nvmc_warmup = (warmup / interval)
        .try_into()
        .map_err(|_| "warmup overflow")?;
    m.nsr_opt_itr_step = c.nsteps.try_into().map_err(|_| "steps overflow")?;
    let seed = m.rnd_seed;
    let walkers = c.walkers.unwrap();
    let (sampling, rng) = if cmd.replay {
        (GcSampling::CReplay, "SFMT replay")
    } else {
        (GcSampling::Xorwow { walkers }, "cuRAND XORWOW")
    };
    let peer = if m.nsplit_size == 2 {
        format!("NSplitSize 2\npeer_device {}\n", c.device + 1)
    } else {
        String::new()
    };
    let result = run_gc_opt(
        c.device,
        data,
        &path,
        c.initial_def,
        sampling,
        GcOutput {
            directory: &cmd.output,
            binary: cmd.binary,
        },
    )?;
    std::fs::write(cmd.output.join("sampling.txt"),format!("walkers {walkers}\nsteps {}\nwarmup {warmup}\ninterval {interval}\nseed {seed}\nrng {rng}\ndevice {}\nsolver direct\n{peer}",c.nsteps,c.device)).map_err(|e|e.to_string())?;
    println!(
        "Completed GC Opt with {walkers} walkers and {} steps, energy={:.17e}",
        c.nsteps, result.energy.re
    );
    Ok(())
}

pub(super) fn run(args: &[OsString]) -> Result<(), String> {
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let mut cmd = Command::parse(args)?;
    let seed = super::cli_seed(cmd.input.data().modpara.rnd_seed, cmd.config.seed)?;
    cmd.input = cmd.input.with_seed(seed);
    let split = cmd.input.data().modpara.nsplit_size == 2;
    let binary_name = if cmd.binary {
        let control = &cmd.input.data().modpara;
        let head = control.c_data_file_head.as_str();
        let head = if head.is_empty() { "zvo" } else { head };
        if Path::new(head).file_name() != Some(head.as_ref()) {
            return Err("CDataFileHead must be a file prefix within the output directory".into());
        }
        Some(format!("{head}_varbin_{:03}.dat", control.n_data_idx_start))
    } else {
        None
    };
    if cmd.input.data().modpara.grand_canonical {
        return run_gc(cmd);
    }
    let execute = if cmd.binary {
        run_gpu_para_opt_with_history
    } else {
        run_gpu_para_opt_with_restart
    };
    let result = execute(cmd.input, cmd.config.clone())?;
    write_result(&cmd.output, &cmd.config, &result, split).map_err(|e| e.to_string())?;
    if let Some(name) = binary_name {
        write_binary(&cmd.output.join(name), &result).map_err(|e| e.to_string())?;
    }
    println!(
        "Completed resident Opt: {} walkers, {} samples per step, {} steps; energy={:.17e}",
        result.walkers,
        result.samples_per_step,
        result.energies.len(),
        result.energies.last().unwrap()
    );
    Ok(())
}

fn write_binary(path: &Path, result: &OptResult) -> std::io::Result<()> {
    let n = result.parameters.len();
    let steps = result.energies.len();
    let history = result
        .restart
        .as_ref()
        .and_then(|r| r.parameter_history.as_ref())
        .filter(|rows| n.checked_mul(steps) == Some(rows.len()))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "incomplete Opt parameter history",
            )
        })?;
    let mut file = BufWriter::new(File::create_new(path)?);
    mvmc_core::io::write_varbin_header(&mut file, n, steps as i64)?;
    for row in history.chunks(n.max(1)) {
        file.write_all(&mvmc_core::io::varbin_para_bytes(row))?;
    }
    file.flush()
}

fn write_result(
    output: &Path,
    config: &OptConfig,
    result: &OptResult,
    split: bool,
) -> std::io::Result<()> {
    let restart = result.restart.as_ref().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing Opt restart statistics",
        )
    })?;
    let steps = result.energies.len();
    let cg_steps = result.cg_iterations.len();
    if steps == 0
        || !(1..=steps).contains(&restart.steps)
        || restart.triples.len() != result.parameters.len() + 2
        || restart.triples.iter().flatten().any(|x| !x.is_finite())
        || !restart.final_energy_imag.is_finite()
        || !restart.final_energy_squared.is_finite()
        || steps != config.nsteps
        || result.samples_per_step == 0
        || result.walkers.checked_mul(config.samples_per_walker) != Some(result.samples_per_step)
        || result.parameters.len() != result.parameters_imag.len()
        || (cg_steps != 0 && cg_steps != steps)
        || result.cg_fallback.len() != cg_steps
        || result.cg_no_active.len() != cg_steps
        || result
            .energies
            .iter()
            .chain(&result.parameters)
            .chain(&result.parameters_imag)
            .any(|x| !x.is_finite())
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "incomplete or nonfinite Opt result",
        ));
    }
    // Atomic directory creation protects an existing run, including a race
    // between the preflight check and completion of the GPU call.
    fs::create_dir(output)?;
    let record = |name: &str, rows: &mut dyn Iterator<Item = [f64; 3]>| {
        let mut file = BufWriter::new(File::create(output.join(name))?);
        for [re, im, deviation] in rows {
            write!(
                file,
                "{} {} {} ",
                CDouble(re),
                CDouble(im),
                CDouble(deviation)
            )?;
        }
        writeln!(file)?;
        file.flush()
    };
    record("zqp_opt.dat", &mut restart.triples.iter().copied())?;
    let mut snapshot = [
        [result.energies[steps - 1], restart.final_energy_imag, 0.],
        [restart.final_energy_squared, 0., 0.],
    ]
    .into_iter()
    .chain(
        result
            .parameters
            .iter()
            .zip(&result.parameters_imag)
            .map(|(&re, &im)| [re, im, 0.]),
    );
    record("zqp_final.dat", &mut snapshot)?;
    let mut history = BufWriter::new(File::create(output.join("zvo_out.dat"))?);
    let mut sr = BufWriter::new(File::create(output.join("zvo_SRinfo.dat"))?);
    writeln!(history, "# step energy_total_before_update")?;
    writeln!(
        sr,
        "# step cg_fallback_used cg_fallback_info cg_info cg_no_active"
    )?;
    for (step, &energy) in result.energies.iter().enumerate() {
        writeln!(history, "{step} {}", CDouble(energy))?;
        let first = result.cg_iterations.get(step).copied().unwrap_or(0);
        let fallback = result.cg_fallback.get(step).copied().flatten();
        let no_active = result.cg_no_active.get(step).copied().unwrap_or(false);
        writeln!(
            sr,
            "{step} {} {} {first} {}",
            usize::from(fallback.is_some()),
            fallback.unwrap_or(0),
            usize::from(no_active)
        )?;
    }
    history.flush()?;
    sr.flush()?;
    let peer = if split {
        format!("NSplitSize 2\npeer_device {}\n", config.device + 1)
    } else {
        String::new()
    };
    fs::write(output.join("sampling.txt"), format!(
        "walkers {}\nsamples_per_walker {}\nsamples_per_step {}\nsteps {steps}\nwarmup {}\ninterval {}\nseed {}\nrng cuRAND XORWOW\ndevice {}\nsolver {}\nrestart_window {}\n{peer}",
        result.walkers, config.samples_per_walker, result.samples_per_step,
        config.warmup.unwrap(), config.interval.unwrap(), result.seed, config.device,
        if result.cg_iterations.is_empty() { "direct" } else { "cg" }, restart.steps
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../benchmark/hubbard_chain/inputs/hubbard_chain_L16/namelist.def")
    }

    fn scratch(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "mvmc-cli728-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    #[ignore = "CUDA, three GC SR updates against mVMC 1.5.0 and XORWOW repeatability"]
    fn gc_resident_opt_series_matches_c() {
        use tenferro_ext::raw_exec::raw_exec_counters;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for kind in ["general", "ap", "s1"] {
            let dir = scratch(kind);
            fs::create_dir(&dir).unwrap();
            for entry in fs::read_dir(root.join("gc_811").join(kind)).unwrap() {
                let p = entry.unwrap().path();
                if p.extension().is_some_and(|e| e == "def") {
                    fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
                }
            }
            let m = dir.join("modpara_opt.def");
            let controls = fs::read_to_string(&m)
                .unwrap()
                .replace("NSROptItrStep 1", "NSROptItrStep 3")
                .replace("NSROptItrSmp 1", "NSROptItrSmp 2");
            // NDataQtySmp controls PhysCal only. Compare against the C
            // series and repeat XORWOW with a different bin count.
            for (name, bins) in [("replay", 7), ("first", 0), ("repeat", -1)] {
                let mut text = String::new();
                for line in controls.lines() {
                    if line.starts_with("NDataQtySmp") {
                        text.push_str(&format!("NDataQtySmp {bins}"));
                    } else {
                        text.push_str(line);
                    }
                    text.push('\n');
                }
                assert!(text.contains(&format!("NDataQtySmp {bins}\n")));
                fs::write(&m, text).unwrap();
                let mut args = vec![dir.join("namelist_opt.def").into(), dir.join(name).into()];
                if name == "replay" {
                    args.push("--gc-c-replay".into());
                } else {
                    args.extend(["--walkers".into(), "8".into()]);
                }
                let before = raw_exec_counters();
                let start = std::time::Instant::now();
                run(&args).unwrap();
                eprintln!(
                    "{kind} {name} {:?} {:?}",
                    start.elapsed(),
                    raw_exec_counters() - before
                );
            }
            let read = |p: PathBuf| {
                fs::read_to_string(p)
                    .unwrap()
                    .split_whitespace()
                    .map(|x| x.parse::<f64>().unwrap())
                    .collect::<Vec<_>>()
            };
            for file in [
                "zvo_out_001.dat",
                "zvo_var_001.dat",
                "zvo_gc.dat",
                "zqp_opt.dat",
            ] {
                let expected = read(root.join("gc_822/opt_series").join(kind).join(file));
                let check = |name: &str| read(dir.join(name).join(file.replace("_001", "")));
                // Match the one-step bounds for 8x8 Pfaffian ratios and
                // regularized solves, including the two-record deviation.
                let eps = match file {
                    "zvo_gc.dat" => 1e-14,
                    "zvo_out_001.dat" => 1e-13,
                    _ => 1e-12,
                };
                for (a, b) in [
                    (check("replay"), expected),
                    (check("repeat"), check("first")),
                ] {
                    assert_eq!(a.len(), b.len());
                    for (i, (x, y)) in a.iter().zip(b).enumerate() {
                        assert!(
                            (x - y).abs() <= eps * (1. + 10. * y.abs()),
                            "{kind}/{file}[{i}] {x} vs {y}"
                        );
                    }
                }
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn resolves_input_defaults_and_overrides_before_cuda() {
        let output = scratch("settings");
        let cmd = Command::parse(&[input().into(), output.clone().into()]).unwrap();
        assert_eq!(cmd.config.samples_per_walker, 1);
        assert_eq!(
            (
                cmd.config.walkers,
                cmd.config.nsteps,
                cmd.config.warmup,
                cmd.config.interval
            ),
            (Some(300), 300, Some(160), Some(16))
        );
        let cmd = Command::parse(&[
            input().into(),
            output.into(),
            "--walkers".into(),
            "8".into(),
            "--samples-per-walker".into(),
            "3".into(),
            "--steps".into(),
            "2".into(),
            "--seed".into(),
            "79".into(),
            "--warmup".into(),
            "0".into(),
            "--interval".into(),
            "0".into(),
        ])
        .unwrap();
        assert_eq!(cmd.config.samples_per_walker, 3);
        assert_eq!(
            (
                cmd.config.walkers,
                cmd.config.nsteps,
                cmd.config.seed,
                cmd.config.warmup,
                cmd.config.interval
            ),
            (Some(8), 2, Some(79), Some(0), Some(0))
        );
        assert!(
            Command::parse(&["missing".into(), std::env::temp_dir().into()])
                .err()
                .unwrap()
                .contains("already exists")
        );
    }

    #[test]
    fn rejects_invalid_samples_per_walker_before_cuda() {
        let gc = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/gc_811/general/namelist_opt.def");
        for (path, count, message) in [
            (input(), "0", "must be positive"),
            (input(), "-1", "invalid --samples-per-walker"),
            (gc, "1", "requires canonical Opt"),
        ] {
            let output = scratch("samples");
            let error = Command::parse(&[
                path.into(),
                output.clone().into(),
                "--samples-per-walker".into(),
                count.into(),
            ])
            .err()
            .unwrap();
            assert!(error.contains(message), "{error}");
            assert!(!output.exists());
        }
    }

    #[test]
    fn output_is_c_parameter_record_and_roundtrips_loaded_values() {
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(input()).unwrap();
        let n = data.count_variational_parameters();
        let real_projection_width = data.projection_layout().dh2_offset;
        let mut result = OptResult {
            energies: vec![-12.25, -12.5, -12.5],
            restart: Some(mvmc_gpu_cuda::opt::OptRestart {
                steps: 3,
                parameter_history: None,
                triples: [
                    [-12.416666666666666, 0., 0.14433756729740643],
                    [160., 0., 2.],
                ]
                .into_iter()
                .chain((0..n).map(|k| [k as f64, 0., 0.5]))
                .collect(),
                final_energy_imag: 0.,
                final_energy_squared: 162.,
            }),
            parameters: (0..n).map(|k| 0.125 + k as f64 / 17.).collect(),
            parameters_imag: (0..n)
                .map(|k| {
                    if k < real_projection_width {
                        0.0
                    } else {
                        -0.0625 - k as f64 / 31.
                    }
                })
                .collect(),
            seed: 79,
            walkers: 8,
            samples_per_step: 24,
            cg_iterations: vec![7, -3, 0],
            cg_fallback: vec![None, Some(5), None],
            cg_no_active: vec![false, false, true],
        };
        let output = scratch("format");
        let config = OptConfig {
            nsteps: 3,
            samples_per_walker: 3,
            warmup: Some(0),
            interval: Some(16),
            ..Default::default()
        };
        write_result(&output, &config, &result, false).unwrap();
        let averaged = output.join("zqp_opt.dat");
        assert_eq!(
            mvmc_core::read_opt_para_file(&mut data, &averaged).unwrap(),
            n
        );
        for (k, z) in mvmc_core::pack_parameters(&data)
            .unwrap()
            .iter()
            .enumerate()
        {
            assert!((z.re - k as f64).abs() < 1e-15 && z.im.abs() < 1e-15);
        }
        let fields: Vec<f64> = fs::read_to_string(&averaged)
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(fields.len(), 6 + 3 * n);
        for (triple, expected) in fields
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&result.restart.as_ref().unwrap().triples)
        {
            for (a, b) in triple.iter().zip(expected) {
                assert!((a - b).abs() < 1e-15);
            }
        }
        let params = output.join("zqp_final.dat");
        assert_eq!(
            fs::read_to_string(&params)
                .unwrap()
                .split_whitespace()
                .count(),
            6 + 3 * n
        );
        assert_eq!(
            mvmc_core::read_opt_para_file(&mut data, &params).unwrap(),
            n
        );
        let loaded = mvmc_core::pack_parameters(&data).unwrap();
        for (k, value) in loaded.iter().enumerate() {
            // These are loaded decimal records, not computed numerical results.
            assert_eq!(value.re.to_bits(), result.parameters[k].to_bits());
            assert_eq!(value.im.to_bits(), result.parameters_imag[k].to_bits());
        }
        assert!(mvmc_core::read_initial_def(&mut data, &params).unwrap());
        assert_eq!(mvmc_core::pack_parameters(&data).unwrap(), loaded);
        let history = fs::read_to_string(output.join("zvo_out.dat")).unwrap();
        assert_eq!(history.lines().count(), 4);
        assert_eq!(
            history
                .lines()
                .nth(2)
                .unwrap()
                .split_whitespace()
                .last()
                .unwrap()
                .parse::<f64>()
                .unwrap(),
            -12.5
        );
        assert_eq!(
            fs::read_to_string(output.join("zvo_SRinfo.dat")).unwrap(),
            "# step cg_fallback_used cg_fallback_info cg_info cg_no_active\n0 0 0 7 0\n1 1 5 -3 0\n2 0 0 0 1\n"
        );
        let sampling = fs::read_to_string(output.join("sampling.txt")).unwrap();
        assert!(
            sampling.contains("walkers 8\nsamples_per_walker 3\nsamples_per_step 24\nsteps 3\n")
        );
        assert!(sampling.contains("warmup 0\ninterval 16\nseed 79\nrng cuRAND XORWOW"));
        assert!(write_result(&output, &config, &result, false).is_err());
        let path = output.join("test_varbin_007.dat");
        assert!(write_binary(&path, &result).is_err());
        let rows: Vec<_> = (0..n * 3)
            .map(|i| num_complex::Complex64::new(i as f64, -(i as f64)))
            .collect();
        result.restart.as_mut().unwrap().parameter_history = Some(rows);
        write_binary(&path, &result).unwrap();
        let raw = fs::read(path).unwrap();
        assert_eq!(raw.len(), 8 + 16 * n * 3);
        assert_eq!(&raw[..4], &(n as i32).to_ne_bytes());
        assert_eq!(&raw[4..8], &3i32.to_ne_bytes());
        for (i, entry) in raw[8..].as_chunks::<16>().0.iter().enumerate() {
            assert_eq!(&entry[..8], &(i as f64).to_ne_bytes());
            assert_eq!(&entry[8..], &(-(i as f64)).to_ne_bytes());
        }
        fs::remove_dir_all(output).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA for canonical multi-sample SR"]
    fn resident_opt_records_samples_per_step() {
        let output = scratch("multi");
        run(&[
            input().into(),
            output.clone().into(),
            "--walkers".into(),
            "8".into(),
            "--samples-per-walker".into(),
            "3".into(),
            "--steps".into(),
            "2".into(),
            "--seed".into(),
            "79".into(),
        ])
        .unwrap();
        let sampling = fs::read_to_string(output.join("sampling.txt")).unwrap();
        assert!(
            sampling.contains("walkers 8\nsamples_per_walker 3\nsamples_per_step 24\nsteps 2\n")
        );
        let history = fs::read_to_string(output.join("zvo_out.dat")).unwrap();
        assert_eq!(history.lines().count(), 3);
        fs::remove_dir_all(output).unwrap();
    }

    fn binary_series(ranks: usize, complex: bool) {
        let root = scratch("varbin");
        fs::create_dir(&root).unwrap();
        for entry in fs::read_dir(input().parent().unwrap()).unwrap() {
            let file = entry.unwrap().path();
            if file.extension().is_some_and(|s| s == "def") {
                fs::copy(&file, root.join(file.file_name().unwrap())).unwrap();
            }
        }
        let modpara = root.join("modpara.def");
        let controls = fs::read_to_string(&modpara)
            .unwrap()
            .replace("NSplitSize     1", &format!("NSplitSize {ranks}"))
            .replace("NDataIdxStart  1", "NDataIdxStart  7")
            .replace("NSROptItrSmp   30", "NSROptItrSmp   1");
        fs::write(modpara, controls).unwrap();
        if complex {
            let orbitals = root.join("orbitalidx.def");
            let contents = fs::read_to_string(&orbitals)
                .unwrap()
                .replace("ComplexType          0", "ComplexType 1");
            fs::write(orbitals, contents).unwrap();
        }
        let path = root.join("namelist.def");
        let out = root.join("out");
        let args: Vec<OsString> = vec![
            path.clone().into(),
            out.clone().into(),
            "-b".into(),
            "--steps".into(),
            "2".into(),
            "--walkers".into(),
            "8".into(),
            "--seed".into(),
            "79".into(),
            "--warmup".into(),
            "0".into(),
            "--interval".into(),
            "0".into(),
        ];
        let cmd = Command::parse(&args).unwrap();
        assert_eq!(cmd.input.data().modpara.nsplit_size, ranks as i64);
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(&path).unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(79);
        mvmc_expert_parsers::utils::parameter_init::init_parameter(&mut data, &mut rng).unwrap();
        mvmc_core::sync::sync_modified_parameter_local(&mut data, true);
        let initial = mvmc_core::pack_parameters(&data).unwrap();
        let n = initial.len();
        let mut config = cmd.config;
        config.nsteps = 1;
        let first = run_gpu_para_opt_with_restart(cmd.input, config).unwrap();
        assert!(first.restart.unwrap().parameter_history.is_none());
        run(&args).unwrap();
        let raw = fs::read(out.join("zvo_varbin_007.dat")).unwrap();
        assert_eq!(raw.len(), 8 + 2 * 16 * n);
        assert_eq!(&raw[..4], &(n as i32).to_ne_bytes());
        assert_eq!(&raw[4..8], &2i32.to_ne_bytes());
        assert!(!out.join("zvo_var_007.dat").exists());
        assert!(out.join("zqp_opt.dat").is_file());
        assert!(out.join("zqp_final.dat").is_file());
        let updated = first
            .parameters
            .into_iter()
            .zip(first.parameters_imag)
            .map(|(re, im)| num_complex::Complex64::new(re, im));
        // One row before the first solve, then its post-gauge result.
        // Compare components at roundoff scale for this repeat of the same solve.
        for (entry, param) in raw[8..]
            .as_chunks::<16>()
            .0
            .iter()
            .zip(initial.into_iter().chain(updated))
        {
            for (bytes, expected) in entry.as_chunks::<8>().0.iter().zip([param.re, param.im]) {
                let value = f64::from_ne_bytes(*bytes);
                assert!(
                    (value - expected).abs() <= 32. * f64::EPSILON * (1. + expected.abs()),
                    "{value} vs {expected}"
                );
            }
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn opt_binary_pre_sr_history() {
        for complex in [false, true] {
            binary_series(1, complex);
        }
    }

    #[cfg(feature = "two-gpu-tests")]
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn two_gpu_opt_binary_pre_sr_history() {
        for complex in [false, true] {
            binary_series(2, complex);
        }
    }

    #[test]
    #[ignore = "requires CUDA; CLI/API parity, restart and resident PhysCal parameter handoff"]
    fn resident_opt_cli_matches_api_and_restarts() {
        let output = scratch("cuda");
        let args: Vec<OsString> = vec![
            input().into(),
            output.clone().into(),
            "--walkers".into(),
            "8".into(),
            "--steps".into(),
            "2".into(),
            "--seed".into(),
            "79".into(),
            "--warmup".into(),
            "0".into(),
            "--interval".into(),
            "0".into(),
        ];
        let cmd = Command::parse(&args).unwrap();
        let expected =
            mvmc_gpu_cuda::opt::run_gpu_para_opt_from_namelist(input(), cmd.config.clone())
                .unwrap();
        run(&args).unwrap();
        let mut data = mvmc_expert_parsers::parse_expert_mode_files(input()).unwrap();
        let params = output.join("zqp_opt.dat");
        mvmc_core::read_opt_para_file(&mut data, output.join("zqp_final.dat")).unwrap();
        for (actual, expected) in mvmc_core::pack_parameters(&data)
            .unwrap()
            .iter()
            .zip(&expected.parameters)
        {
            assert!((actual.re - expected).abs() <= 1e-12 + 1e-12 * expected.abs());
        }
        let actual_energy: Vec<f64> = fs::read_to_string(output.join("zvo_out.dat"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| line.split_whitespace().nth(1).unwrap().parse().unwrap())
            .collect();
        for (a, b) in actual_energy.iter().zip(&expected.energies) {
            assert!((a - b).abs() <= 1e-12 + 1e-12 * b.abs());
        }
        let restart = scratch("restart");
        let mut restart_args = args.clone();
        restart_args[1] = restart.clone().into();
        restart_args.push(params.clone().into());
        run(&restart_args).unwrap();
        let phys = scratch("phys-input");
        fs::create_dir(&phys).unwrap();
        for entry in fs::read_dir(input().parent().unwrap()).unwrap() {
            let p = entry.unwrap().path();
            if p.is_file() {
                fs::copy(&p, phys.join(p.file_name().unwrap())).unwrap();
            }
        }
        let modpara = phys.join("modpara.def");
        fs::write(
            &modpara,
            fs::read_to_string(&modpara)
                .unwrap()
                .replace("NVMCCalMode    0", "NVMCCalMode    1")
                .replace("NVMCWarmUp     10", "NVMCWarmUp     0")
                .replace("NVMCSample     300", "NVMCSample     8"),
        )
        .unwrap();
        let measured = scratch("phys-output");
        super::super::physcal::run(&[
            phys.join("namelist.def").into(),
            params.into(),
            measured.clone().into(),
        ])
        .unwrap();
        assert!(fs::read_to_string(measured.join("energy.dat"))
            .unwrap()
            .trim()
            .parse::<f64>()
            .unwrap()
            .is_finite());
        for p in [output, restart, phys, measured] {
            fs::remove_dir_all(p).unwrap();
        }
    }
}
