//! #350: input contract of the C ComplexUHF reader (`readdef.c`) and the C
//! defects that the Rust port deliberately does not reproduce.
use std::fs;
use std::path::{Path, PathBuf};

use mvmc_uhf::{
    c_fixed, c_space_exp18, convergence_threshold, read_definition, run, OrbitalOutputMode,
    UhfError, UhfOptions,
};
use num_complex::Complex64;

struct TestDir(PathBuf);

impl TestDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mvmc-uhf-def-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const RULE: &str = "=====\n";

fn header(title: &str, count: usize) -> String {
    format!("{RULE}{title} {count}\n{RULE}{RULE}{RULE}")
}

fn modpara(extra: &str) -> String {
    format!(
        "-----\nModel_Parameters 0\n-----\nVMC_Cal_Parameters\n-----\nCDataFileHead zvo\n\
         CParaFileHead zqp\n-----\nNVMCCalMode 0\nNsite 4\n{extra}"
    )
}

/// Four-site ring, `Ncond=4`, AP orbital with idx = (j-i) mod 4.
fn base(name: &str, modpara_extra: &str, namelist_extra: &str) -> TestDir {
    let dir = TestDir::new(name);
    dir.write(
        "namelist.def",
        &format!(
            "ModPara modpara.def\nLocSpin locspn.def\nTrans trans.def\n\
             CoulombIntra coulombintra.def\nOrbital orbital.def\n{namelist_extra}"
        ),
    );
    dir.write("modpara.def", &modpara(modpara_extra));
    dir.write(
        "locspn.def",
        &(header("NlocalSpin", 0) + "0 0\n1 0\n2 0\n3 0\n"),
    );
    let mut trans = String::new();
    for i in 0..4 {
        for spin in 0..2 {
            let j = (i + 1) % 4;
            trans += &format!("{i} {spin} {j} {spin} 1.0 0.0\n{j} {spin} {i} {spin} 1.0 0.0\n");
        }
    }
    dir.write("trans.def", &(header("NTransfer", 16) + &trans));
    dir.write(
        "coulombintra.def",
        &(header("NCoulombIntra", 4) + "0 3.0\n1 3.0\n2 3.0\n3 3.0\n"),
    );
    let mut orbital = String::new();
    for i in 0..4 {
        for j in 0..4 {
            orbital += &format!("{i} {j} {}\n", (j + 4 - i) % 4);
        }
    }
    dir.write("orbital.def", &(header("NOrbitalIdx", 4) + &orbital));
    dir
}

fn definition(dir: &TestDir) -> Result<mvmc_uhf::UhfDefinition, UhfError> {
    read_definition(Path::new("namelist.def"), &dir.0)
}

fn message(result: Result<mvmc_uhf::UhfDefinition, UhfError>) -> String {
    result.unwrap_err().to_string()
}

const GOOD: &str = "Ncond 4\n2Sz 0\n";

#[test]
fn odd_occupations_reuse_the_same_hamiltonian_without_stale_columns() {
    use mvmc_uhf::hf::{diag, green, HfState};

    let dir = base("odd-occupations", "Ncond 3\n", "");
    dir.write(
        "namelist.def",
        "ModPara modpara.def\nLocSpin locspn.def\nTrans trans.def\n",
    );
    let mut state = HfState::new(&definition(&dir).unwrap());
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let n = state.n2;
    // The upper triangle defines a 2x2 block with eigenvalues -1 and 1.
    // Its lowest eigenvector is (1, i)/sqrt(2). The next site has energy 0.
    state.ham[n] = Complex64::I;
    for i in 3..n {
        state.ham[i * (n + 1)] = Complex64::from(i as f64);
    }
    for count in [3, 1, 3] {
        dir.write("modpara.def", &modpara(&format!("Ncond {count}\n")));
        let def = definition(&dir).unwrap();
        assert_eq!(def.nsize, count);
        diag(&def, &mut state, &mut engine).unwrap();
        assert_eq!(state.occupied().len(), n * count);
        let basis = state.occupied().as_ptr();
        green(&def, &mut state, &mut engine).unwrap();
        assert_eq!(state.occupied().as_ptr(), basis);
        let trace: Complex64 = (0..n).map(|i| state.g[i * (n + 1)]).sum();
        let off_diagonal = if count == 1 { 0.5 } else { 0.0 };
        // Unit-scale 2x2 block, at most three orthonormal columns.
        assert!((trace - count as f64).norm() < 32.0 * f64::EPSILON);
        assert!((state.g[n] - Complex64::I * off_diagonal).norm() < 32.0 * f64::EPSILON);
        assert!((state.g[1] + Complex64::I * off_diagonal).norm() < 32.0 * f64::EPSILON);
    }
    let mut mismatched = definition(&dir).unwrap();
    mismatched.nsize = 1;
    assert!(matches!(
        green(&mismatched, &mut state, &mut engine),
        Err(UhfError::Definition(_))
    ));
    mismatched.nsite += 1;
    assert!(matches!(
        diag(&mismatched, &mut state, &mut engine),
        Err(UhfError::Definition(_))
    ));
}

#[test]
fn defaults_and_modpara_keys_follow_c() {
    let dir = base("defaults", GOOD, "");
    let def = definition(&dir).unwrap();
    assert_eq!((def.mix, def.eps_int, def.print), (0.5, 10, 0));
    assert_eq!(
        (def.iteration_max, def.rnd_seed, def.eps_int_slater),
        (2000, 0, 6)
    );
    assert_eq!((def.nsite, def.ncond, def.ne, def.nsize), (4, 4, 2, 4));
    assert_eq!(def.orbital_mode, Some(OrbitalOutputMode::AntiParallel));
    assert_eq!(def.data_file_head, "zvo");
    assert_eq!(def.para_file_head, "zqp");

    // Keys are case-insensitive; unused mVMC keys only warn; unknown keys warn.
    let dir = base(
        "keys",
        "ncond 4\n2SZ 0\nMIX 0.25\neps 7\nITERATIONMAX 33\nrndseed 5\nepsslater 2\nPrint 1\n\
         NSROptItrStep 100\nNotAKey 3\nNelectron 9\n",
        "",
    );
    let def = definition(&dir).unwrap();
    assert_eq!((def.mix, def.eps_int, def.iteration_max), (0.25, 7, 33));
    assert_eq!((def.rnd_seed, def.eps_int_slater, def.print), (5, 2, 1));
    // Ne is overwritten by the Ncond rule when an orbital file is declared.
    assert_eq!(def.ne, 2);
}

#[test]
fn ncond_rule_and_orbital_mode_judgement_follow_c() {
    // Ne 4 fills both sectors and leaves no gap index.
    let text = message(definition(&base("no-ncond", "Ne 4\n2Sz 0\n", "")));
    assert!(text.contains("Ncond"), "{text}");
    assert!(message(definition(&base("odd", "Ncond 3\n2Sz 0\n", "")))
        .contains("NLocalSpin + NCond must be even"));
    // 2Sz is -1 unless given, which C rejects for AP-only orbitals.
    assert!(message(definition(&base("sz", "Ncond 4\n", ""))).contains("2Sz=-1"));
    assert!(
        message(definition(&base("sz-explicit", "Ncond 4\n2Sz -1\n", "")))
            .contains("2Sz must be even")
    );
    // Nsize must leave a gap index (C reads EigenValues[-1] / [2*Nsite]).
    assert!(message(definition(&base("full", "Ncond 8\n2Sz 0\n", ""))).contains("Nsize=8"));
    // OrbitalParallel without Orbital, and General together with AP, are errors.
    let dir = base("parallel-only", GOOD, "OrbitalParallel orbital.def\n");
    let text = fs::read_to_string(dir.0.join("namelist.def")).unwrap();
    dir.write("namelist.def", &text.replace("Orbital orbital.def\n", ""));
    assert!(message(definition(&dir)).contains("Need OrbitalAP"));
    let dir = base("general-and-ap", GOOD, "OrbitalGeneral orbital.def\n");
    assert!(message(definition(&dir)).contains("Multiple definition"));
    // Orbital + OrbitalParallel selects the AP+P mode and forces General reading.
    let dir = base("ap-p", GOOD, "OrbitalParallel parallel.def\n");
    dir.write(
        "parallel.def",
        &(header("NOrbitalIdx", 1) + "0 1 0\n0 2 0\n"),
    );
    let def = definition(&dir).unwrap();
    assert_eq!(
        def.orbital_mode,
        Some(OrbitalOutputMode::AntiParallelAndParallel)
    );
    assert_eq!(
        (def.n_orbital_ap, def.n_orbital_p, def.n_orbital_idx),
        (4, 2, 6)
    );
    // Parallel indices are NOrbitalAP + 2*idx + spin, antisymmetric.
    let n2 = 8;
    assert_eq!(def.orbital_idx[n2], 4); // (0,1) up-up
    assert_eq!(def.orbital_idx[4 + n2 * 5], 5); // (0,1) down-down
    assert_eq!(def.orbital_sgn[n2], 1);
    assert_eq!(def.orbital_sgn[1], -1);
    assert_eq!(def.orbital_idx[1 + n2 * (2 + 4)], 1); // AP block (1, 2+Nsite): (2-1)%4
}

#[test]
fn pair_hop_expands_each_declared_record_in_both_directions() {
    let dir = base("records", GOOD, "PairHop pairhop.def\nHund hund.def\n");
    dir.write("pairhop.def", &(header("NPairhop", 1) + "0 1 0.5\n"));
    dir.write("hund.def", &(header("NHund", 1) + "2 3 0.25\n"));
    let def = definition(&dir).unwrap();
    // Each file record is stored twice, as (i,j) and (j,i).
    assert_eq!(def.pair_hopping, vec![(0, 1, 0.5), (1, 0, 0.5)]);
    assert_eq!(def.hund, vec![(2, 3, 0.25)]);
}

#[test]
fn excess_records_in_count_checked_files_are_rejected() {
    for (keyword, count, file, row) in [
        ("Trans", "NTransfer", "trans.def", "0 0 1 0 1.0 0.0\n"),
        (
            "CoulombIntra",
            "NCoulombIntra",
            "coulombintra.def",
            "0 1.0\n",
        ),
        (
            "CoulombInter",
            "NCoulombInter",
            "coulombinter.def",
            "0 1 1.0\n",
        ),
        ("Hund", "NHund", "hund.def", "0 1 0.25\n"),
        ("Exchange", "NExchange", "exchange.def", "0 1 0.25\n"),
        ("PairHop", "NPairhop", "pairhop.def", "0 1 0.5\n"),
        (
            "InterAll",
            "NInterAll",
            "interall.def",
            "0 0 0 0 1 1 1 1 0.5 0\n",
        ),
        ("OneBodyG", "NCisAjs", "greenone.def", "0 0 1 0\n"),
    ] {
        let extra = match keyword {
            "Trans" | "CoulombIntra" => String::new(),
            _ => format!("{keyword} {file}\n"),
        };
        let dir = base(&format!("extra-{keyword}"), GOOD, &extra);
        dir.write(file, &(header(count, 1) + row + row));
        let error = message(definition(&dir));
        assert!(error.contains(file), "{error}");
        assert!(
            error.contains("2 records, more than the declared 1"),
            "{error}"
        );
    }
}

#[test]
fn record_counts_in_headers_must_be_non_negative_integers() {
    let dir = base("invalid-count", GOOD, "OneBodyG greenone.def\n");
    for value in ["-1", "invalid"] {
        let text = header("NCisAjs", 1).replace("NCisAjs 1", &format!("NCisAjs {value}"));
        dir.write("greenone.def", &(text + "0 0 1 0\n"));
        let error = message(definition(&dir));
        assert!(error.contains("greenone.def"), "{error}");
        assert!(error.contains("non-negative integer"), "{error}");
    }
}

#[test]
fn initial_and_orbital_suffixes_are_ignored() {
    let dir = base("ignored-suffixes", GOOD, "Initial initial.def\n");
    dir.write(
        "initial.def",
        &(header("NInitial", 1) + "0 0 0 0 0.5 0.0\nignored suffix\n"),
    );
    let orbital = fs::read_to_string(dir.0.join("orbital.def")).unwrap();
    dir.write("orbital.def", &(orbital + "0 1\n"));
    let def = definition(&dir).unwrap();
    assert_eq!(def.initial.len(), 1);
    assert!((def.initial[0].value.re - 0.5).abs() < f64::EPSILON);
}

#[test]
fn complex_couplings_require_a_real_coefficient_on_each_record() {
    let dir = base("independent-lines", GOOD, "InterAll interall.def\n");
    dir.write(
        "interall.def",
        &(header("NInterAll", 2) + "0 0 0 0 1 1 1 1 0.5\n1 0 1 0 2 1 2 1 0.25 -0.5\n"),
    );
    let def = definition(&dir).unwrap();
    let first = def.inter_all[0].1;
    let second = def.inter_all[1].1;
    assert!((first - Complex64::new(0.5, 0.0)).norm() < f64::EPSILON);
    assert!((second - Complex64::new(0.25, -0.5)).norm() < f64::EPSILON);

    dir.write(
        "trans.def",
        &(header("NTransfer", 2) + "0 0 1 0\n1 0 0 0 1.0\n"),
    );
    let error = message(definition(&dir));
    assert!(
        error.contains("trans.def: incorrect format at record 0"),
        "{error}"
    );
}

/// #680: mVMC 1.3.0 `ReadDefFileError` returns 0, so a file with fewer
/// records than declared ran with zero-filled terms. Upstream mVMC#81
/// (v1.4.0) makes it fatal; Rust follows the fixed behaviour.
#[test]
fn short_definition_files_are_rejected() {
    let cases: [(&str, &str, String, &str); 5] = [
        (
            "trans.def",
            "",
            header("NTransfer", 3) + "0 0 1 0 1.0 0.0\n",
            "1 records, fewer than the declared 3",
        ),
        (
            "coulombintra.def",
            "",
            header("NCoulombIntra", 4) + "0 3.0\n1 3.0\n",
            "2 records, fewer than the declared 4",
        ),
        (
            "initial.def",
            "Initial initial.def\n",
            header("NInitial", 2) + "0 0 0 0 0.5 0.0\n",
            "1 records, fewer than the declared 2",
        ),
        (
            "locspn.def",
            "",
            header("NlocalSpin", 0) + "0 0\n1 0\n2 0\n",
            "3 records, fewer than the declared 4",
        ),
        (
            "orbital.def",
            "",
            header("NOrbitalIdx", 4) + "0 0 0\n0 1 1\n",
            "2 records, fewer than the declared 16",
        ),
    ];
    for (file, namelist_extra, text, expected) in cases {
        let dir = base(&format!("short-{file}"), GOOD, namelist_extra);
        dir.write(file, &text);
        let error = message(definition(&dir));
        assert!(
            error.starts_with(&format!("{file}: {expected}")),
            "{file}: {error}"
        );
        // The run fails before writing any result file.
        let options = UhfOptions {
            base_dir: dir.0.clone(),
        };
        assert!(run(Path::new("namelist.def"), &options).is_err());
        assert!(!dir.0.join("zvo_check.dat").exists(), "{file}");
    }
    // Hund/Exchange/PairHop/InterAll use the same per-line count rule.
    let dir = base("short-hund", GOOD, "Hund hund.def\n");
    dir.write("hund.def", &(header("NHund", 2) + "2 3 0.25\n"));
    let error = message(definition(&dir));
    assert!(
        error.starts_with("hund.def: 1 records, fewer than the declared 2"),
        "{error}"
    );
}

/// #680 contract: trailing whitespace-only lines are not records in any file.
/// C counts every `fgets` line, so C 1.4.0 rejects a trailing blank line in
/// Trans but tolerates it in Initial. Interior lines keep C's
/// one-line-one-record counting.
#[test]
fn trailing_blank_lines_are_not_records() {
    let dir = base("blank", GOOD, "Initial initial.def\n");
    let mut trans = String::new();
    for i in 0..4 {
        for spin in 0..2 {
            let j = (i + 1) % 4;
            trans += &format!("{i} {spin} {j} {spin} 1.0 0.0\n{j} {spin} {i} {spin} 1.0 0.0\n");
        }
    }
    dir.write(
        "trans.def",
        &(header("NTransfer", 16) + &trans + "\n  \n\t\n"),
    );
    dir.write(
        "coulombintra.def",
        &(header("NCoulombIntra", 4) + "0 3.0\n1 3.0\n2 3.0\n3 3.0\n\n"),
    );
    dir.write(
        "locspn.def",
        &(header("NlocalSpin", 0) + "0 0\n1 0\n2 0\n3 0\n\n"),
    );
    dir.write(
        "initial.def",
        &(header("NInitial", 1) + "0 0 0 0 0.5 0.0\n\n"),
    );
    let def = definition(&dir).unwrap();
    assert_eq!(def.transfer.len(), 16);
    assert_eq!(def.coulomb_intra.len(), 4);
    assert_eq!(def.initial.len(), 1);
    // An interior blank line is still a record, as in C, so it cannot hide a
    // missing record.
    dir.write(
        "coulombintra.def",
        &(header("NCoulombIntra", 4) + "0 3.0\n\n1 3.0\n"),
    );
    let error = message(definition(&dir));
    assert!(
        error.contains("3 records, fewer than the declared 4"),
        "{error}"
    );
}

#[test]
fn c_crashes_become_errors() {
    // C: fopen failure followed by fclose(NULL).
    let dir = base("missing", GOOD, "TransSym qptrans.def\n");
    assert!(matches!(definition(&dir), Err(UhfError::Io { .. })));
    // C: unknown namelist keyword writes cFileNameList[-1]; Rust ignores it.
    let dir = base("unknown-keyword", GOOD, "NoSuchKeyword whatever.def\n");
    assert!(definition(&dir).is_ok());
    // Duplicate keyword: an error in C and Rust.
    let dir = base("duplicate", GOOD, "Trans trans.def\n");
    assert!(message(definition(&dir)).contains("Same keywords"));
    // C writes OrbitalIdx before checking the site index; Rust checks first.
    let dir = base("bad-orbital-site", GOOD, "");
    dir.write("orbital.def", &(header("NOrbitalIdx", 4) + "9 0 0\n"));
    assert!(message(definition(&dir)).contains("Site index"));
    // Out-of-range spin-orbital in Trans.
    let dir = base("bad-trans", GOOD, "");
    dir.write("trans.def", &(header("NTransfer", 1) + "0 0 7 0 1.0 0.0\n"));
    assert!(message(definition(&dir)).contains("Trans"));
    // Required keywords.
    let dir = base("no-modpara", GOOD, "");
    dir.write("namelist.def", "LocSpin locspn.def\n");
    assert!(message(definition(&dir)).contains("ModPara"));
}

#[test]
fn run_error_paths_do_not_write_partial_results() {
    let dir = base("run-missing", GOOD, "TransSym absent.def\n");
    let options = UhfOptions {
        base_dir: dir.0.clone(),
    };
    assert!(run(Path::new("namelist.def"), &options).is_err());
    assert!(!dir.0.join("zvo_check.dat").exists());
}

#[test]
fn c_number_formats() {
    assert_eq!(c_space_exp18(1.0), " 1.000000000000000000e+00");
    assert_eq!(
        c_space_exp18(-(0.5_f64.powi(23))),
        "-1.192092895507812500e-07"
    );
    assert_eq!(c_space_exp18(0.0), " 0.000000000000000000e+00");
    assert_eq!(
        c_space_exp18(2.0_f64.powi(400)),
        " 2.582249878086908590e+120"
    );
    assert_eq!(c_fixed(-0.0, 6), "-0.000000");
    assert_eq!(c_fixed(2.5e-7, 6), "0.000000");
    assert_eq!(c_fixed(f64::INFINITY, 6), "inf");
    // eps is 0.1 multiplied eps_int times (not 10^-eps_int).
    assert_eq!(convergence_threshold(0), 1.0);
    assert_eq!(convergence_threshold(-3), 1.0);
    let mut expected = 1.0_f64;
    for _ in 0..10 {
        expected *= 0.1;
    }
    assert_eq!(convergence_threshold(10).to_bits(), expected.to_bits());
}

#[test]
fn kondo_pair_orbitals_count_local_spins_and_accept_ne_without_ncond() {
    let dir = base("kondo", "Ne 2\n2Sz 0\n", "");
    dir.write(
        "locspn.def",
        &(header("NlocalSpin", 1) + "1 0\n0 1\n2 0\n3 0\n"),
    );
    for count in ["Ne 2", "Ncond 3", "Ne 9\nNcond 3"] {
        dir.write("modpara.def", &modpara(&format!("{count}\n2Sz 0\n")));
        let def = definition(&dir).unwrap();
        assert_eq!((def.ncond, def.ne, def.nsize), (3, 2, 4));
    }
    for count in ["Ncond 2", "Ncond -3", "Ne 2147483647", "Ne 0", ""] {
        dir.write("modpara.def", &modpara(&format!("{count}\n2Sz 0\n")));
        assert!(definition(&dir).is_err(), "{count}");
    }
    dir.write(
        "namelist.def",
        "ModPara modpara.def\nLocSpin locspn.def\nTrans trans.def\n",
    );
    dir.write("modpara.def", &modpara("Ncond 2\n2Sz 0\n"));
    assert_eq!(definition(&dir).unwrap().nsize, 3);
}

#[test]
fn kondo_locspin_rejects_malformed_duplicate_and_miscounted_flags() {
    let dir = base("kondo-invalid", "Ne 2\n2Sz 0\n", "");
    for body in ["0 0\n1 0", "0 1\n0 0", "0 2\n1 0", "0 1\n1"] {
        dir.write(
            "locspn.def",
            &(header("NlocalSpin", 1) + body + "\n2 0\n3 0\n"),
        );
        assert!(message(definition(&dir)).contains("LocSpin"));
    }
}
