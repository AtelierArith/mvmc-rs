//! v1.5.0 backflow.c readers, BFValidateSeamTransforms and BFInitParameters.

use mvmc_expert_parsers::{
    get_slater_opt_flag_index, parse_expert_mode_files, utils::parameter_init::init_parameter,
    validate_backflow, Backflow, ExpertModeData,
};
use sfmt19937::Sfmt19937Rng;
use std::fs;
use std::path::{Path, PathBuf};

fn inputs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/backflow_805/inputs")
}

#[test]
fn backflow_flags_precede_slater_and_initialization_consumes_no_draws() {
    for (name, complex) in [("namelist.def", false), ("namelist_complex.def", true)] {
        let mut data = parse_expert_mode_files(inputs().join(name)).unwrap();
        assert_eq!(data.slater_offset(), 10);
        assert_eq!(data.count_variational_parameters(), 26);
        assert_eq!(get_slater_opt_flag_index(&data, 1), 22);
        let bf = data.backflow.as_mut().unwrap();
        assert_eq!(bf.n_range_idx, 4);
        assert_eq!(
            bf.ranges[0].iter().map(|b| b.site).collect::<Vec<_>>(),
            [0, 3, 1]
        );
        assert_eq!(bf.opt_flags, data.optimization_flags[..20]);
        for (i, &pair) in bf.opt_flags.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair, [1, i64::from(complex && i > 0)]);
        }
        bf.params.fill(7.0.into());
        data.optimization_flags[20] = 0;
        let mut rng = Sfmt19937Rng::new(10);
        init_parameter(&mut data, &mut rng).unwrap();
        let bf = data.backflow.unwrap();
        assert!((bf.params[0] - 1.0).norm() <= f64::EPSILON);
        assert!(bf.params[1..].iter().all(|z| z.norm() <= f64::EPSILON));
        assert!(data.slater_params[0].norm() <= f64::EPSILON);
        assert_eq!(rng.words_consumed(), if complex { 30 } else { 15 });
    }
}

struct Case(PathBuf);

impl Case {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("backflow-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for name in [
            "bf.def",
            "rangebf.def",
            "qptransidx.def",
            "modpara.def",
            "orbitalidx.def",
        ] {
            fs::copy(inputs().join(name), dir.join(name)).unwrap();
        }
        let case = Self(dir);
        case.write("namelist.def","BF bf.def\nBFRange rangebf.def\nTransSym qptransidx.def\nModPara modpara.def\nOrbital orbitalidx.def\n");
        case
    }
    fn write(&self, name: &str, content: &str) {
        fs::write(self.0.join(name), content).unwrap();
    }
    fn parse(&self) -> Result<ExpertModeData, String> {
        parse_expert_mode_files(self.0.join("namelist.def")).map_err(|e| e.to_string())
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn explicit_rows(bf: &Backflow) -> String {
    let mut rows = String::new();
    for (i, left) in bf.ranges.iter().enumerate() {
        for (j, right) in bf.ranges.iter().enumerate() {
            for a in left {
                for b in right {
                    rows.push_str(&format!("{i} {j} {} {} 0\n", a.site, b.site));
                }
            }
        }
    }
    rows
}

#[test]
fn compact_and_explicit_bf_tables_have_one_validated_representation() {
    let case = Case::new("explicit");
    let data = case.parse().unwrap();
    let compact = fs::read_to_string(inputs().join("bf.def")).unwrap();
    let explicit = compact.replace(
        "BFCompact 1\n",
        &explicit_rows(data.backflow.as_ref().unwrap()),
    );
    case.write("bf.def", &explicit);
    let equivalent = case.parse().unwrap();
    assert_eq!(equivalent.optimization_flags, data.optimization_flags);
    assert_eq!(
        equivalent.backflow.unwrap().ranges,
        data.backflow.unwrap().ranges
    );
    // The reverse ordered pair is distinct. Repeating it must fail.
    let duplicate = explicit.replace("\n0 3 0 3 0\n", "\n3 0 3 0 0\n");
    case.write("bf.def", &duplicate);
    assert!(case.parse().unwrap_err().contains("duplicated BF entry"));
    for bad in [
        explicit.replace("0 0 0 0 0", "0 0 0 1 0"),
        explicit.replace("0 0 0 0 0", "0 0 0 0 1"),
        explicit.replace("0 0 0 0 0", "0 0 2 0 0"),
        compact.replace("BFCompact 1", "BFCompact 2"),
        compact.replace("NBackFlowIdx 1", "NBackFlowIdx 2"),
        compact.replace("9 1", "8 1"),
        compact.replace("9 1", "9 2"),
        compact.replace("9 1", ""),
    ] {
        case.write("bf.def", &bad);
        assert!(case.parse().is_err());
    }
    case.write("namelist.def", "BFRange rangebf.def\n");
    assert!(case.parse().unwrap_err().contains("both BF and BFRange"));
}

#[test]
fn antiperiodic_seams_must_be_symmetric_and_covariant_only_under_active_translations() {
    let case = Case::new("seam");
    let range = fs::read_to_string(inputs().join("rangebf.def")).unwrap();
    for bad in [
        range.replace("0 3 1", "0 2 1"),
        range.replace("0 3 1", "0 1 1"),
        range.replace("0 3 1", "0 3 0"),
        range.replace("0 3 1", "0 3 1 -1"),
        range.replace("Nrange 3 2", "Nrange 3 3"),
        format!("{range}\n"),
    ] {
        case.write("rangebf.def", &bad);
        assert!(case.parse().is_err());
    }
    let mut ap = String::new();
    for (i, line) in range.lines().enumerate() {
        ap.push_str(line);
        if i >= 10 {
            ap.push_str(if matches!(line, "0 3 1" | "3 0 1") {
                " -1"
            } else {
                " 1"
            });
        }
        ap.push('\n');
    }
    case.write("rangebf.def", &ap);
    assert!(case.parse().is_err());
    let p = fs::read_to_string(inputs().join("modpara.def")).unwrap();
    case.write("modpara.def", &format!("{p}\nNMPTrans -1\n"));
    for bad in [
        range,
        ap.replace("0 3 1 -1", "0 3 1 1"),
        ap.replace("0 0 0 1", "0 0 0 -1"),
    ] {
        case.write("rangebf.def", &bad);
        assert!(case.parse().is_err());
    }
    case.write("rangebf.def", &ap);
    let mut data = case.parse().unwrap();
    let qp = "===\nNQPTrans 1\n===\n===\n===\n0 1.0\n0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n";
    for bad in [
        qp.replace("0 1 1 1", "0 1 1"),
        qp.replace("0 1 1 1", "0 1 1 0"),
        qp.replace("0 1.0", "0 NaN"),
        qp.replace("0 1.0", "0 1.0 0.0 0.0"),
    ] {
        case.write("qptransidx.def", &bad);
        assert!(case.parse().unwrap_err().contains("TransSym"));
    }
    let mut translation = data.qp_trans_entries[0].clone();
    translation.site_map = vec![1, 2, 3, 0];
    data.qp_trans_entries.push(translation);
    validate_backflow(&data).unwrap();
    data.modpara.nmp_trans = -2;
    assert!(validate_backflow(&data)
        .unwrap_err()
        .contains("seam transform"));
    data.qp_trans_entries[1].site_sign[3] = -1;
    validate_backflow(&data).unwrap();
}

#[test]
fn fsz_backflow_checks_sampler_controls_active_flags_and_fixed_spin_factors() {
    let data = parse_expert_mode_files(
        inputs().join("../../backflow_fsz_809/namelist_complex_fixed_opt.def"),
    )
    .unwrap();
    assert_eq!(data.count_variational_parameters(), 38);
    assert_ne!(data.i_flg_orbital_general, 0);
    for (name, edit) in [
        ("NExUpdatePath", (1, 0, 0)),
        ("reweight", (0, 1, 0)),
        ("NLanczosMode", (0, 0, 1)),
    ] {
        let mut bad = data.clone();
        (
            bad.modpara.nex_update_path,
            bad.modpara.reweight,
            bad.modpara.lanczos_mode,
        ) = edit;
        assert!(validate_backflow(&bad).unwrap_err().contains(name));
    }
    let mut frozen = data.clone();
    frozen.optimization_flags.fill(0);
    assert!(validate_backflow(&frozen)
        .unwrap_err()
        .contains("optimized"));
    frozen.modpara.vmc_calc_mode = 1;
    validate_backflow(&frozen).unwrap();
    let check = |name: &str, mutate: fn(&mut ExpertModeData)| {
        let mut test = data.clone();
        mutate(&mut test);
        assert!(validate_backflow(&test).unwrap_err().contains(name));
        test.modpara.two_sz = -1;
        validate_backflow(&test).unwrap();
    };
    use mvmc_expert_parsers::Spin;
    check("Trans", |d| d.transfer_terms[0].spin2 = Spin::Down);
    check("OneBodyG", |d| d.green_one_terms[0].spin2 = Spin::Down);
    check("TwoBodyG", |d| d.green_two_terms[0].spin4 = Spin::Up);
    check("NBodyG", |d| d.n_body_g.push(vec![[0, 0, 1, 1]]));
    check("NBodyInterAll", |d| {
        d.n_body_inter_all.push((vec![[0, 0, 1, 1]], 1.0.into()))
    });
}
