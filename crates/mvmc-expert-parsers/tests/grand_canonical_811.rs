use mvmc_expert_parsers::{parse_expert_mode_files, ExpertModeData};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn fixture(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/gc_811")
        .join(case)
}

#[test]
fn gc_general_and_ap_follow_c_150_examples() {
    for case in ["general", "ap"] {
        for file in ["namelist.def", "namelist_opt.def"] {
            let data = parse_expert_mode_files(fixture(case).join(file)).unwrap();
            assert!(data.input_errors.is_empty(), "{:?}", data.input_errors);
            assert!(data.modpara.grand_canonical);
            assert_eq!(data.modpara.gc_init_nelec, 4);
            assert_eq!(data.modpara.nelec, 4);
            if case == "ap" {
                assert_eq!(data.anomalous_terms.len(), 2);
                assert_eq!(data.anomalous_terms[0].0, [1, 0, 0, 0, 1]);
                assert_eq!(data.n_body_inter_all.len(), 2);
                assert_eq!(
                    data.anomalous_g.len(),
                    if file == "namelist.def" { 7 } else { 0 }
                );
            }
        }
    }
}

fn changed(
    case: &str,
    file: &str,
    edit: impl FnOnce(String) -> String,
) -> Result<ExpertModeData, mvmc_expert_parsers::ParseError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mvmc-811-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    for entry in fs::read_dir(fixture(case)).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
    }
    let path = dir.join(file);
    fs::write(&path, edit(fs::read_to_string(&path).unwrap())).unwrap();
    let result = parse_expert_mode_files(dir.join("namelist.def"));
    fs::remove_dir_all(dir).unwrap();
    result
}

#[test]
fn gc_ne_and_ncond_leave_particle_number_free() {
    let d = changed("ap", "modpara.def", |s| {
        s + "Ne 0\nNcond 3\nNGCInitNelec 7\n"
    })
    .unwrap();
    assert_eq!((d.modpara.nelec, d.modpara.gc_init_nelec), (4, 7));
    let d = changed("ap", "modpara.def", |s| {
        s.lines()
            .filter(|l| !l.starts_with("NGCInitNelec"))
            .collect::<Vec<_>>()
            .join("\n")
    })
    .unwrap();
    assert_eq!(d.modpara.gc_init_nelec, -1);
}

#[test]
fn gc_enforces_c_sector_and_workspace_contracts() {
    for key in [
        "NGCInitNelec 9",
        "NGCInitNelec -2",
        "NGrandCanonical 2",
        "NGrandCanonical 0",
        "NVMCCalMode 0",
        "2Sz -1",
        "2Sz 0.1",
        "NSPGaussLeg 0",
        "NSPGaussLeg 1.0",
        "NExUpdatePath 1",
        "NSRCG 1",
        "NSPGaussLeg 3\nNSPStot 3",
        "NSPGaussLeg 2147483647",
    ] {
        assert!(
            changed("ap", "modpara.def", |s| s + key + "\n").is_err(),
            "{key}"
        );
    }
    for key in ["2Sz 0", "NSPGaussLeg 2"] {
        assert!(
            changed("general", "modpara.def", |s| s + key + "\n").is_err(),
            "{key}"
        );
    }
    assert!(changed("ap", "interall.def", |s| s
        .replace("0 0 0 1 1 1 1 0", "0 0 0 0 1 1 1 0"))
    .is_err());
    assert!(changed("ap", "nbodyinterall.def", |s| s
        .replace("3 0 0 0 1", "3 0 0 0 0"))
    .is_err());
}

#[test]
fn anomalous_pairs_require_reversed_adjacent_conjugates_and_strict_indices() {
    for (from, to) in [
        ("NAnomalousTerm 2", "NAnomalousTerm 1"),
        ("NAnomalousTerm 2", "NAnomalousTerm 2 junk"),
        ("NAnomalousTerm 2", "NAnomalousG 2"),
        ("1 0 0 0 1", "2 0 0 0 1"),
        ("0.35 0.20", "0.35 -0.20"),
        ("0.35 0.20", "nan 0.20"),
        ("0.35 0.20", "0.35"),
        ("0 0 1 0 0 0.35", "0 0 0 0 1 0.35"),
    ] {
        assert!(
            changed("ap", "anomalousterm.def", |s| s.replace(from, to)).is_err(),
            "{to}"
        );
    }
    for row in [
        "0 0 0 0 0",
        "0 0 2 1 0",
        "0 0 0 4 0",
        "0 0 0 2 0 0",
        "-1 0 0 1 0",
    ] {
        assert!(
            changed("ap", "anomalousg.def", |s| s.replace("1 0 0 0 1", row)).is_err(),
            "{row}"
        );
    }
}

#[test]
fn gc_anti_parallel_orbitals_use_printed_flag_indices_and_unique_pairs() {
    let reordered = changed("ap", "orbitalidx.def", |s| {
        s.replace("\n0 1\n1 0\n", "\n1 0\n0 1\n")
    })
    .unwrap();
    let original = parse_expert_mode_files(fixture("ap").join("namelist.def")).unwrap();
    assert_eq!(reordered.optimization_flags, original.optimization_flags);
    let indices = reordered.orbital_idx_matrix.as_ref().unwrap();
    assert_eq!(indices.column(1), &[1, 5, 9, 13]);
    let duplicate = changed("ap", "orbitalidx.def", |s| {
        s.replace("\n1 0 4\n", "\n0 1 4\n")
    });
    assert!(duplicate
        .unwrap_err()
        .to_string()
        .contains("duplicate GC anti-parallel orbital pair"));
    for (from, to) in [
        ("0 0 0\n", "0 1 0\n"),
        ("ComplexType 1", "ComplexType 2"),
        ("NOrbitalIdx 16", "NOrbitalIdx 16 junk"),
        ("\n1 0\n2 0\n", "\n1 0\n1 1\n"),
        ("\n0 1\n1 0\n", "\n0 2\n1 0\n"),
    ] {
        assert!(
            changed("ap", "orbitalidx.def", |s| s.replace(from, to)).is_err(),
            "{to}"
        );
    }
    assert!(changed("ap", "namelist.def", |s| s + "Orbital orbitalidx.def\n").is_err());
    assert!(changed("ap", "modpara.def", |s| s + "NMPTrans -1\n").is_err());
}

#[test]
fn gc_ap_accepts_net_zero_spin_flip_products_and_observables_outside_the_sector() {
    let d = parse_expert_mode_files(fixture("ap").join("namelist.def")).unwrap();
    let t = &d.inter_all_terms[0];
    assert_eq!([t.spin0, t.spin1, t.spin2, t.spin3], [0, 1, 1, 0]);
    assert_eq!(&d.n_body_inter_all[0].0[..2], &[[0, 0, 0, 1], [1, 1, 1, 0]]);
    // Unlike Hamiltonian terms, measurements can be outside the Sz=0 sector.
    assert!(d.green_one_terms.iter().any(|t| t.spin1 != t.spin2));
    assert!(d.anomalous_g.contains(&[1, 0, 0, 1, 0]));
    for (coefficient, valid) in [("0.25", false), ("0.0", true)] {
        let result = changed("ap", "anomalousterm.def", |s| {
            let mut header = s.lines().take(5).collect::<Vec<_>>().join("\n");
            header.push_str(&format!(
                "\n1 0 0 1 0 {coefficient} 0\n0 1 0 0 0 {coefficient} 0\n"
            ));
            header
        });
        assert_eq!(result.is_ok(), valid, "{coefficient}");
    }
}

#[test]
fn gc_requires_locspin_and_consistent_pairing_tables() {
    let missing = changed("general", "namelist.def", |s| {
        s.lines()
            .filter(|l| !l.contains("LocSpin"))
            .collect::<Vec<_>>()
            .join("\n")
    })
    .unwrap_err();
    assert!(missing.to_string().contains("LocSpin"));
    for kind in ["OrbitalParallel", "OrbitalAntiParallel"] {
        assert!(changed("general", "namelist.def", |s| format!(
            "{s}\n{kind} orbitalidxgen.def\n"
        ))
        .is_err());
    }
    assert!(changed("ap", "namelist.def", |s| s
        .replace("OrbitalAntiParallel", "OrbitalParallel"))
    .is_err());
}
