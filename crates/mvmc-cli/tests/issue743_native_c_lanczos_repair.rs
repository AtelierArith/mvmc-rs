//! #743 stage 4: the first-Lanczos sampler repair, support audit and drift file against the
//! NATIVE C `vmc.out` of mVMC develop `98478590`.
//!
//! References in `tests/fixtures/native_c_lanczos_repair/` come from the unmodified develop
//! executable with `MVMC_SAMPLER_REPAIR` unset (`c_toolbox/physcal_native/`, provenance in
//! each scenario); this test never builds or runs C. The scenarios are 4 x 4 Hubbard states
//! with `NExUpdatePath 1`, for which develop enables the repair automatically, and the SP
//! states make it fire hundreds of times. Per scenario and repair setting it checks
//!
//! * exact: the `Sampler component repair:` line, the file inventory, the saved
//!   configurations, projection counters, C `Counter[0..6]`, RNG draw count and next 624
//!   SFMT words after every bin, every integer of the drift file, and the header, counts and
//!   NaN pattern of each support audit;
//! * toleranced: `maxAbsDrift`, the support statistics and every `zvo_*` value.
//!
//! C with the repair forced on (`MVMC_SAMPLER_REPAIR=1`) wrote the same files as the
//! automatic run, and with it off (`0`) the same outputs without a drift file (fixture
//! `README.md`), so all three settings compare with the one checked-in reference.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Work(PathBuf);
impl Work {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "issue743-native-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/native_c_lanczos_repair")
}

#[derive(Clone, Copy, Debug)]
enum Repair {
    Automatic,
    Forced,
    Off,
}

/// MPI ranks of the scenario (`ranks=N` in the variant column of `scenarios.tsv`). The
/// other columns are fixed for this manifest: real mode, no `-o`, one stage, class
/// `compare`.
fn ranks(name: &str) -> usize {
    let table = fs::read_to_string(root().join("scenarios.tsv")).unwrap();
    for line in table
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 8, "{line}");
        if f[0] == name {
            assert_eq!((f[2], f[3], f[6]), ("real", "0", "compare"), "{line}");
            assert!(!f[4].contains(';'), "one stage: {line}");
            return f[7]
                .split(';')
                .find_map(|item| item.strip_prefix("ranks="))
                .map_or(1, |n| n.parse().unwrap());
        }
    }
    panic!("scenario {name} is not listed in scenarios.tsv");
}

fn words(path: impl AsRef<Path>) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

fn listing(dir: &Path, keep: impl Fn(&str) -> bool) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .filter(|name| keep(name))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// (absolute, relative) bound for one `zvo_*` output; the same bounds as the 1.4.0
/// comparison (`issue181_native_c_physcal.rs`, justified in
/// `docs/reference/c-to-julia/verification/issue-181-physcal-lanczos-matrix.md`).
fn tolerance(file: &str) -> (f64, f64) {
    if file.starts_with("zvo_ls_qqqq") {
        // Moments: accumulation order only.
        (1e-13, 1e-12)
    } else if file.starts_with("zvo_ls_") {
        // Lanczos alpha amplifies the moment roundoff by its condition number.
        (1e-7, 1e-6)
    } else {
        (1e-13, 1e-10)
    }
}

/// Largest finite absolute and relative difference of two token lists (reported with
/// `MVMC_RS_REPORT_MAXDIFF` to measure the bounds).
fn max_differences<'a>(
    produced: impl Iterator<Item = &'a str>,
    reference: impl Iterator<Item = &'a str>,
) -> (f64, f64) {
    let (mut abs, mut rel) = (0.0_f64, 0.0_f64);
    for (a, b) in produced.zip(reference) {
        if let (Ok(a), Ok(b)) = (a.parse::<f64>(), b.parse::<f64>()) {
            if a.is_finite() && b.is_finite() {
                let d = (a - b).abs();
                abs = abs.max(d);
                let scale = a.abs().max(b.abs());
                if scale > 0.0 {
                    rel = rel.max(d / scale);
                }
            }
        }
    }
    (abs, rel)
}

fn report(label: &str, (abs, rel): (f64, f64)) {
    if std::env::var_os("MVMC_RS_REPORT_MAXDIFF").is_some() {
        eprintln!("NATIVE743 {label} max_abs {abs:.3e} max_rel {rel:.3e}");
    }
}

/// Bound on `maxAbsDrift`, the largest |log weight recomputed at measurement - log weight
/// stored by the sampler| of a bin. It is rounding accumulated by the fast updates between
/// rebuilds, so the two programs agree only in its size: up to 4.2e-6 (C on x86_64; 6.5e-6
/// on Linux aarch64) and 4.0e-6 (Rust) in `sq_l4_u4_np_lanczos1`, where the repair never
/// rebuilds a component, and below 1e-6 in the SP scenarios. The bound keeps it two decades
/// below C's `gt1e3` threshold.
const MAX_DRIFT: f64 = 1e-4;

/// Column of `maxAbsDrift` and of C's counts of drifts above 1e-6, 1e-3 and 1 in a `Q` row
/// (`Q bin samples nonfinite maxAbsDrift gt1e6 gt1e3 gt1 accepts refreshAccepts
/// components`, develop `sampler_repair.c:151`).
const Q_MAX_DRIFT: usize = 4;
const Q_GT_1E6: usize = 5;

/// Compare one `sampler_drift_rNNNN.dat` (develop `sampler_repair.c`): the header and every
/// integer exactly, except two roundoff-sized quantities. `maxAbsDrift` is checked by
/// [`MAX_DRIFT`], and `gt1e6` (drifts above 1e-6, the size of the rounding itself: in the
/// first NP bin C counts 3 on x86_64 and 4 on Linux aarch64, Rust 3) only for consistency
/// with `maxAbsDrift` within each file. `gt1e3` and `gt1` are then far from their thresholds and compared exactly. The
/// scenarios raise no exception, so neither file may have `E` rows (they carry C's
/// floating-point state).
fn compare_drift(produced: &str, reference: &str, label: &str) {
    let lines = |text: &str| text.lines().map(str::to_owned).collect::<Vec<_>>();
    let (produced, reference) = (lines(produced), lines(reference));
    assert_eq!(produced.len(), reference.len(), "{label}: rows");
    let mut drifts = (Vec::new(), Vec::new());
    for (p, r) in produced.iter().zip(&reference) {
        if r.starts_with('#') {
            assert_eq!(p, r, "{label}: header");
            continue;
        }
        let (p, r): (Vec<&str>, Vec<&str>) = (
            p.split_whitespace().collect(),
            r.split_whitespace().collect(),
        );
        assert_ne!(r[0], "E", "{label}: the reference has an exception row");
        assert_eq!(p.len(), r.len(), "{label}: {p:?} vs {r:?}");
        if r[0] == "Q" {
            for row in [&p, &r] {
                let drift: f64 = row[Q_MAX_DRIFT].parse().unwrap();
                let above: u64 = row[Q_GT_1E6].parse().unwrap();
                assert!(
                    (0.0..MAX_DRIFT).contains(&drift),
                    "{label}: maxAbsDrift of {row:?}"
                );
                assert_eq!(above > 0, drift > 1e-6, "{label}: gt1e6 of {row:?}");
            }
            drifts.0.push(p[Q_MAX_DRIFT].to_owned());
            drifts.1.push(r[Q_MAX_DRIFT].to_owned());
        }
        for (column, (a, b)) in p.iter().zip(&r).enumerate() {
            if r[0] != "Q" || (column != Q_MAX_DRIFT && column != Q_GT_1E6) {
                assert_eq!(a, b, "{label}: column {column} of {p:?} vs {r:?}");
            }
        }
    }
    if std::env::var_os("MVMC_RS_REPORT_MAXDIFF").is_some() {
        eprintln!(
            "NATIVE743 {label} maxAbsDrift Rust {:?} C {:?}",
            drifts.0, drifts.1
        );
    }
}

/// (absolute, relative) bound for the statistics of a support audit. The moments `M02` and
/// `M11` are the accumulated moments of `zvo_ls_qqqq` (bound 1e-12 relative; measured
/// 2.8e-14). `delta2 = M02 - M11`, the relative difference and the score inherit that error
/// amplified by the cancellation |M| / |delta2|, at most 1.5e3 in these references, so up to
/// about 1.5e-9; measured 3.3e-11 against the x86_64 references (1.0e-10 against mVMC
/// develop on Linux aarch64). The weights, sample counts and imaginary parts of this real
/// mode are exact in both programs, hence no absolute allowance.
const SUPPORT_TOLERANCE: (f64, f64) = (0.0, 1e-8);

/// Compare one `zvo_ls_support_NNN.dat` (develop `WritePowerLanczosSupportDiagnostic`): the
/// two header lines exactly (mode, result, quality), the sample and block counts exactly,
/// the statistics by [`SUPPORT_TOLERANCE`]. NaN must meet NaN (the first step has no third
/// anchor), of either sign: C computes it as `NAN + I * NAN` (`physcal_lanczos2.c:332`), so
/// `%e` prints `nan` or `-nan` by the CPU's NaN propagation.
fn compare_support(produced: &str, reference: &str, label: &str) {
    let (p, r): (Vec<&str>, Vec<&str>) = (produced.lines().collect(), reference.lines().collect());
    assert_eq!(r.len(), 3, "{label}");
    assert_eq!(p[..2], r[..2], "{label}: header");
    let (p, r): (Vec<&str>, Vec<&str>) = (
        p[2].split_whitespace().collect(),
        r[2].split_whitespace().collect(),
    );
    assert_eq!(r.len(), 22, "{label}");
    assert_eq!(p.len(), r.len(), "{label}");
    assert_eq!(p[..2], r[..2], "{label}: sample and block counts");
    report(label, max_differences(p.iter().copied(), r.iter().copied()));
    if std::env::var_os("MVMC_RS_REPORT_MAXDIFF").is_some() {
        for column in 2..r.len() {
            let pair = max_differences([p[column]].into_iter(), [r[column]].into_iter());
            report(&format!("{label} column {column}"), pair);
        }
    }
    for (column, (a, b)) in p.iter().zip(&r).enumerate().skip(2) {
        let (a, b): (f64, f64) = (a.parse().unwrap(), b.parse().unwrap());
        assert!(
            numerical_comparison::within(a, b, SUPPORT_TOLERANCE.0, SUPPORT_TOLERANCE.1),
            "{label}: column {column}: {a:e} (Rust) vs {b:e} (C)"
        );
    }
}

/// Saved state after every bin: exact (`--physcal-trace` is serial-only).
fn compare_native_state(dir: &Path, trace: &Path, label: &str) {
    let frames = listing(&dir.join("native-state"), |name| {
        name.starts_with("state_dump_")
    });
    assert!(!frames.is_empty(), "{label}");
    for frame in &frames {
        let k: usize = frame["state_dump_".len()..frame.len() - 4].parse().unwrap();
        let mut native = HashMap::new();
        for line in fs::read_to_string(dir.join("native-state").join(frame))
            .unwrap()
            .lines()
        {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap().to_owned();
            native.insert(key, parts.map(str::to_owned).collect::<Vec<_>>());
        }
        let stage = trace.join(format!("sample-{k}"));
        for key in ["ele_idx", "ele_cfg", "ele_num", "ele_proj_cnt", "ele_spn"] {
            assert_eq!(
                words(stage.join(format!("{key}.txt"))),
                native[key],
                "{label} {frame} {key}"
            );
        }
        assert_eq!(
            words(stage.join("counter.txt"))[..6],
            native["counter"][..],
            "{label} {frame}: C Counter[0..6]"
        );
        assert_eq!(
            words(stage.join("draw-count.txt")),
            native["draws"],
            "{label} {frame}: primitive RNG draw count"
        );
        assert_eq!(
            words(stage.join("next624.txt")),
            native["next624"],
            "{label} {frame}: next 624 SFMT words"
        );
    }
}

fn run(name: &str, repair: Repair) {
    let ranks = ranks(name);
    let dir = root().join(name);
    let label = format!("{name} ({repair:?})");
    let work = Work::new(name);
    let inputs = work.0.join("in");
    fs::create_dir(&inputs).unwrap();
    for entry in fs::read_dir(dir.join("inputs")).unwrap().flatten() {
        fs::copy(entry.path(), inputs.join(entry.file_name())).unwrap();
    }
    let out = work.0.join("out");
    let trace = work.0.join("trace");
    let mut command = if ranks > 1 {
        let mut launcher =
            Command::new(std::env::var("MVMC_RS_MPIEXEC").unwrap_or_else(|_| "mpiexec".to_owned()));
        launcher.args(["-n", &ranks.to_string(), env!("CARGO_BIN_EXE_mvmc")]);
        launcher
    } else {
        Command::new(env!("CARGO_BIN_EXE_mvmc"))
    };
    // No `--seed`: Rust and C both take `RndSeed` from modpara.def.
    command
        .arg(inputs.join("namelist.def"))
        .arg("--physcal")
        .arg(dir.join("zqp_opt.dat"))
        .args(["--mode", "real", "--out-dir"])
        .arg(&out)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env_remove("MVMC_SAMPLER_REPAIR")
        .env_remove("MVMC_SAMPLER_DRIFT_LOG");
    match repair {
        Repair::Automatic => {}
        Repair::Forced => {
            command.env("MVMC_SAMPLER_REPAIR", "1");
        }
        Repair::Off => {
            command.env("MVMC_SAMPLER_REPAIR", "0");
        }
    }
    if ranks == 1 {
        command.arg("--physcal-trace").arg(&trace);
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{label}: {}",
        String::from_utf8_lossy(&result.stderr)
    );

    // The settings line of the one PhysCal, as C printed it (generate.py keeps C's report
    // lines in provenance.txt).
    let c_settings: Vec<String> = fs::read_to_string(dir.join("provenance.txt"))
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("plain stage 0 c-report "))
        .filter(|line| line.starts_with("Sampler component repair:"))
        .map(str::to_owned)
        .collect();
    assert_eq!(
        c_settings,
        ["Sampler component repair: on; growth=1000; drift_log=1"],
        "{name}: C enabled the repair automatically"
    );
    let settings: Vec<&str> = std::str::from_utf8(&result.stdout)
        .unwrap()
        .lines()
        .filter(|line| line.starts_with("Sampler component repair:"))
        .collect();
    let expected_settings = match repair {
        Repair::Automatic | Repair::Forced => c_settings[0].as_str(),
        Repair::Off => "Sampler component repair: off; growth=1000; drift_log=0",
    };
    assert_eq!(settings, [expected_settings], "{label}");

    // File inventory: C's outputs (develop writes one support audit per Lanczos bin) plus
    // its _time_ files (wall-clock body).
    let time_files: Vec<String> = fs::read_to_string(dir.join("time-files.txt"))
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("zvo_time_"))
        .map(str::to_owned)
        .collect();
    let mut expected = listing(&dir.join("expected"), |_| true);
    expected.extend(time_files.iter().cloned());
    expected.sort();
    assert_eq!(
        listing(&out, |_| true),
        expected,
        "{label}: exact C file inventory"
    );
    for file in &time_files {
        let rows = |text: String| -> Vec<String> {
            text.lines()
                .map(|l| l.rsplit_once(": ").map_or(l, |(head, _)| head).to_owned())
                .collect()
        };
        assert_eq!(
            rows(fs::read_to_string(out.join(file)).unwrap()),
            rows(fs::read_to_string(dir.join("time-rows").join(file)).unwrap()),
            "{label}/{file}: acceptance columns (C Counter[0..6])"
        );
    }

    if ranks == 1 {
        compare_native_state(&dir, &trace, &label);
    }

    // Drift files, written beside the output directory as C writes them in its working
    // directory: one per world rank with the repair on, none with it off.
    let drift = |dir: &Path| listing(dir, |name| name.starts_with("sampler_drift_r"));
    let c_drift = drift(&dir.join("drift"));
    assert_eq!(c_drift.len(), ranks, "{name}: C drift files");
    let rust_drift = drift(&work.0);
    match repair {
        Repair::Automatic | Repair::Forced => {
            assert_eq!(rust_drift, c_drift, "{label}: drift files");
            for file in &c_drift {
                compare_drift(
                    &fs::read_to_string(work.0.join(file)).unwrap(),
                    &fs::read_to_string(dir.join("drift").join(file)).unwrap(),
                    &format!("{label}/{file}"),
                );
            }
        }
        Repair::Off => assert!(rust_drift.is_empty(), "{label}: {rust_drift:?}"),
    }

    // Numerical outputs.
    for file in &expected {
        if file.starts_with("zvo_time_") {
            continue;
        }
        let reference = fs::read_to_string(dir.join("expected").join(file)).unwrap();
        let produced = fs::read_to_string(out.join(file)).unwrap();
        let file_label = format!("{label}/{file}");
        if file.starts_with("zvo_ls_support_") {
            compare_support(&produced, &reference, &file_label);
            continue;
        }
        report(
            &file_label,
            max_differences(produced.split_whitespace(), reference.split_whitespace()),
        );
        let (absolute, relative) = tolerance(file);
        numerical_comparison::assert_numeric_text(
            produced.trim_end(),
            reference.trim_end(),
            absolute,
            relative,
            &[],
            file_label,
        );
    }
}

macro_rules! native_repair {
    ($($test:ident => ($name:literal, $repair:ident)),* $(,)?) => {$(
        #[test]
        fn $test() {
            run($name, Repair::$repair);
        }
    )*};
}

native_repair! {
    u4_np_automatic_repair_matches_native_c => ("sq_l4_u4_np_lanczos1", Automatic),
    u4_np_forced_repair_matches_native_c => ("sq_l4_u4_np_lanczos1", Forced),
    u4_np_without_repair_matches_native_c => ("sq_l4_u4_np_lanczos1", Off),
    u4_sp_automatic_repair_matches_native_c => ("sq_l4_u4_sp_lanczos1", Automatic),
    u4_sp_forced_repair_matches_native_c => ("sq_l4_u4_sp_lanczos1", Forced),
    u4_sp_without_repair_matches_native_c => ("sq_l4_u4_sp_lanczos1", Off),
    u8_sp_automatic_repair_matches_native_c => ("sq_l4_u8_sp_lanczos1", Automatic),
    u8_sp_forced_repair_matches_native_c => ("sq_l4_u8_sp_lanczos1", Forced),
    u8_sp_without_repair_matches_native_c => ("sq_l4_u8_sp_lanczos1", Off),
}

/// Optional MPI gate, as in `issue181_native_c_physcal.rs`: needs `--features mpi`, an MPI
/// launcher (`MVMC_RS_MPIEXEC`, default `mpiexec`) and `MVMC_RS_NATIVE_C_MPI=1`.
fn require_mpi_gate() {
    if !cfg!(feature = "mpi") {
        panic!("build mvmc-cli with --features mpi to run the native-C MPI gate");
    }
    assert_eq!(
        std::env::var("MVMC_RS_NATIVE_C_MPI").as_deref(),
        Ok("1"),
        "set MVMC_RS_NATIVE_C_MPI=1 to run the native-C MPI gate"
    );
}

#[test]
#[ignore = "optional MPI gate: --features mpi, MVMC_RS_NATIVE_C_MPI=1, MPI launcher"]
fn u4_sp_two_ranks_automatic_repair_matches_native_c() {
    require_mpi_gate();
    run("sq_l4_u4_sp_lanczos1_mpi2", Repair::Automatic);
}
