//! Independent C 1.5.0 SpinJastrow inputs and oracle outputs.
use mvmc_core::{
    prepare_phys_cal_from_namelist, run_para_opt_from_namelist, vmc_phys_cal_with_reducer,
    InitialDef, RunConfig, SingleProcessReducer,
};
use sfmt19937::Sfmt19937Rng;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

fn fixture(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/spinjastrow_820")
        .join(case)
}

struct Output(PathBuf);
impl Output {
    fn new(case: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mvmc-820-{}-{case}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fields(dump: &str, key: &str) -> Vec<i64> {
    dump.lines()
        .find_map(|line| {
            line.strip_prefix(key)
                .filter(|suffix| suffix.starts_with(' '))
        })
        .unwrap_or_else(|| panic!("missing {key}"))
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect()
}

fn compare_rng(mut rng: Sfmt19937Rng, dump: &str, case: &str) {
    assert_eq!(
        rng.words_consumed(),
        fields(dump, "draws")[0] as u128,
        "{case} draws"
    );
    let next: Vec<_> = (0..624).map(|_| i64::from(rng.gen_rand32())).collect();
    assert_eq!(next, fields(dump, "next624"), "{case} SFMT");
}

fn compare_output(case: &Path, output: &Path, optimization: bool) {
    for item in fs::read_dir(case.join("expected")).unwrap() {
        let item = item.unwrap();
        let name = item.file_name();
        let actual = if optimization && name == "zvo_out_001.dat" {
            output.join("zvo_out.dat")
        } else {
            output.join(&name)
        };
        let expected = fs::read_to_string(item.path()).unwrap();
        let actual = fs::read_to_string(actual).unwrap();
        // Up to 8x8 Pfaffian ratios on 64 or 256 samples. The two-step
        // canonical restart also includes regularized dense SR.
        numerical_comparison::assert_numeric_text(
            actual.trim(),
            expected.trim(),
            1e-12,
            1e-12,
            &[],
            item.path().display(),
        );
    }
}

#[test]
fn canonical_and_gc_physcal_match_c_with_spinjastrow() {
    for (case, mode) in [("normal", "real"), ("fsz", "fsz"), ("gc", "cmp")] {
        let base = fixture(case);
        let prepared = prepare_phys_cal_from_namelist(
            base.join("namelist.def"),
            base.join("initial.dat"),
            mode,
            None,
        )
        .unwrap();
        let spin_param = if case == "normal" { 0.25 } else { 0.2 };
        assert_eq!(prepared.data.spinjastrow_params.len(), 1);
        assert_eq!(prepared.data.spinjastrow_params[0].re, spin_param);
        let output = Output::new(case);
        let result =
            vmc_phys_cal_with_reducer(prepared, Some(&output.0), &SingleProcessReducer).unwrap();
        compare_output(&base, &output.0, false);
        let states = fs::read_to_string(base.join("state.txt")).unwrap();
        if case == "gc" {
            let labels: Vec<_> = states
                .lines()
                .filter_map(|line| line.strip_prefix("SAMPLE "))
                .map(|line| {
                    let mut words = line.split_whitespace().skip(1);
                    let n: usize = words.next().unwrap().parse().unwrap();
                    words
                        .take(n)
                        .map(|s| s.parse::<usize>().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(result.state.gc.samples, labels);
            compare_rng(
                result.final_rng,
                &fs::read_to_string(base.join("rng.txt")).unwrap(),
                case,
            );
        } else {
            let ec = result.state.electron_config;
            assert_eq!(
                ec.ele_idx,
                fields(&states, "ele_idx"),
                "{case} configurations"
            );
            assert_eq!(
                ec.ele_proj_cnt,
                fields(&states, "ele_proj_cnt"),
                "{case} projections"
            );
            if case == "fsz" {
                assert_eq!(ec.ele_spn, fields(&states, "ele_spn"));
            }
            assert_eq!(
                ec.counter[..6],
                fields(&states, "counter"),
                "{case} counters"
            );
            compare_rng(result.final_rng, &states, case);
        }
    }
}

#[test]
fn canonical_and_gc_spinjastrow_sr_match_c_restart_records() {
    for (case, mode, steps) in [("normal-opt", "real", 2), ("gc-opt", "cmp", 1)] {
        let base = fixture(case);
        let output = Output::new(case);
        let mut config = RunConfig::new(steps, mode);
        config.initial_def = InitialDef::Path(base.join("initial.dat"));
        config.output_dir = Some(output.0.clone());
        run_para_opt_from_namelist(base.join("namelist.def"), config).unwrap();
        compare_output(&base, &output.0, true);
    }
}

#[test]
fn gc_total_spin_projection_rejects_spinjastrow() {
    let input = fixture("normal").join("../../gc_811/s1/namelist.def");
    let mut data = mvmc_expert_parsers::parse_expert_mode_files(input).unwrap();
    data.spinjastrow_params = vec![num_complex::Complex64::ZERO];
    assert_eq!(
        mvmc_expert_parsers::validate_grand_canonical(&data).unwrap_err(),
        "GC spin projection does not support SpinJastrow"
    );
}
