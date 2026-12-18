//! Signed FSZ projection in two first-step bins over unequal walker ranges.
use super::pl_records::{controls, support};
use super::tests::{run_bins, values};
use super::*;
use crate::opt::tests::close;
use std::fs;

pub(super) fn input(tag: &str, complex: bool, free: bool) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/fsz_lanczos_809");
    let names = match (complex, free) {
        (_, false) => "namelist_real_fixed.def",
        (false, true) => "namelist_real_free.def",
        (true, true) => "namelist_complex_free.def",
    };
    let dir = std::env::temp_dir().join(format!(
        "fsz-pl-{tag}-{complex}-{free}-{}",
        std::process::id()
    ));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("namelist.def");
    let mut list = String::new();
    for line in fs::read_to_string(root.join(names)).unwrap().lines() {
        let mut fields = line.split_whitespace();
        let key = fields.next().unwrap();
        let file = fields.next().unwrap();
        let target = match key {
            "ModPara" => "modpara.def",
            "TransSym" => "qptransidx.def",
            _ => file.rsplit('/').next().unwrap(),
        };
        let source = if complex && key == "OrbitalGeneral" {
            "../backflow_fsz_809/orbital_complex.def"
        } else {
            file
        };
        fs::copy(root.join(source), dir.join(target)).unwrap();
        list.push_str(&format!("{key} {target}\n"));
    }
    fs::write(&path, list).unwrap();
    let restart = if complex {
        "initial_complex.dat"
    } else {
        "initial_real.dat"
    };
    fs::copy(root.join(restart), dir.join("zqp_opt.dat")).unwrap();

    // Include a signed cyclic shift in addition to the identity. The
    // projection spans both devices even for the fixed spin sector.
    let file = dir.join("modpara.def");
    let raw = fs::read_to_string(&file)
        .unwrap()
        .replace("NMPTrans       1", "NMPTrans -2");
    fs::write(file, format!("{raw}\nNLanczosSupportMode 1\n")).unwrap();
    for (key, value) in [("NSplitSize", 2), ("NDataQtySmp", 2), ("NVMCSample", 99)] {
        controls(&path, key, value);
    }
    fs::write(
        dir.join("qptransidx.def"),
        "====\nNQPTrans 2\n====\n====\n====\n0 1.0 0.0\n1 0.375 0.0\n\
         0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n1 0 1 1\n1 1 2 1\n1 2 3 1\n1 3 0 -1\n",
    )
    .unwrap();
    path
}

#[test]
#[ignore = "requires two matching CUDA devices for first-step FSZ"]
fn two_gpu_lanczos_fsz_indexed_records() {
    for (complex, free) in [(false, false), (false, true), (true, false), (true, true)] {
        let path = input("records", complex, free);
        let split = run_bins(&path, "split", 33, false).unwrap();
        let repeat = run_bins(&path, "repeat", 33, false).unwrap();
        controls(&path, "NSplitSize", 1);
        let model = Model::prepare_physcal(
            &path,
            &OptConfig::default(),
            Some(&path.with_file_name("zqp_opt.dat")),
        )
        .unwrap();
        assert!(model.fsz && model.nq == 2);
        assert_eq!((model.complex, model.spin_free), (complex, free));
        assert!(model.data.qp_trans_entries[1].site_sign.contains(&-1));
        assert_eq!(
            model.data.transfer_terms.iter().any(|t| t.spin1 != t.spin2),
            free
        );
        let single = run_bins(&path, "single", 33, false).unwrap();
        for dir in [&single, &split, &repeat] {
            assert_eq!(fs::read_dir(dir).unwrap().count(), 14);
        }
        for index in 1..=2 {
            let (header, row) = support(&split, index);
            for (dir, tol) in [(&single, 5e-11), (&repeat, f64::EPSILON)] {
                // Same ordered two-hop endpoint and global fit bounds as
                // the normal-orbital split Lanczos records.
                let (other, data) = support(dir, index);
                assert_eq!(header, other);
                close("FSZ support", &row, &data, tol, tol);
                for (suffix, count) in [
                    ("out", 6),
                    ("var", 3 * (model.np + 2)),
                    ("cisajs", 6 * model.data.green_one_terms.len()),
                    ("cisajscktalt", 10 * model.data.green_two_terms.len()),
                    ("ls_qqqq", 16),
                    ("ls_out", 3),
                ] {
                    let bound = if suffix.starts_with("ls_") {
                        tol
                    } else {
                        tol.min(1e-12)
                    };
                    let actual = values(&split, suffix, index, count);
                    close(
                        suffix,
                        &actual,
                        &values(dir, suffix, index, count),
                        bound,
                        bound,
                    );
                    if suffix == "out" && !free {
                        close("fixed spin", &actual[4..], &[0., 0.], 1e-14, 0.);
                    }
                }
            }
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
