//! Indexed BackFlow files from odd walker ranges and three windows per bin.
use super::*;
use std::fs;

pub(in crate::opt) const DH: &str = "backflow_dh_1117/normal_real.def";
const AP: &str = "backflow_805/inputs/namelist_ap_complex.def";
const OPT: &str = "backflow_opttrans_809/namelist_phys.def";
pub(in crate::opt) const CASES: [(&str, &str); 6] = [
    (DH, "normal_real.dat"),
    ("backflow_dh_1117/normal_complex.def", "normal_complex.dat"),
    ("backflow_dh_1117/general_real.def", "general_real.dat"),
    (
        "backflow_dh_1117/general_complex.def",
        "general_complex.dat",
    ),
    (AP, "complex.dat"),
    (OPT, "initial.dat"),
];

pub(in crate::opt) fn input(tag: &str, name: &str, restart: &str) -> PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name);
    let root = source.parent().unwrap();
    let dir = std::env::temp_dir().join(format!("mvmc-bf-records-{tag}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut names = String::new();
    // DH namelists also refer to files in sibling fixture directories.
    for line in fs::read_to_string(&source).unwrap().lines() {
        let mut fields = line.split_whitespace();
        let key = fields.next().unwrap();
        let file = root.join(fields.next().unwrap());
        let target = if key == "ModPara" {
            "modpara.def"
        } else {
            file.file_name().unwrap().to_str().unwrap()
        };
        fs::copy(&file, dir.join(target)).unwrap();
        names.push_str(&format!("{key} {target}\n"));
    }
    let path = dir.join("namelist.def");
    fs::write(&path, names).unwrap();
    fs::copy(root.join(restart), dir.join("zqp_opt.dat")).unwrap();
    let file = dir.join("modpara.def");
    let mut raw = fs::read_to_string(&file)
        .unwrap()
        .replace("NDataQtySmp    1", "NDataQtySmp    2")
        .replace("NVMCSample     64", "NVMCSample 27")
        .replace("NVMCSample     16", "NVMCSample 27");
    if name.starts_with("backflow_dh_1117") {
        // Duplicate the identity at half weight so the DH fixture has
        // two nonempty plane ranges with unchanged overlap.
        raw = raw.replace("NMPTrans       1", "NMPTrans 2");
        super::projected::duplicate_identity(&path);
    }
    fs::write(file, raw).unwrap();
    path
}

#[test]
fn two_gpu_backflow_indexed_inputs() {
    for (name, restart) in CASES {
        let path = input("layout", name, restart);
        let model = Model::prepare_physcal(
            &path,
            &OptConfig::default(),
            Some(&path.with_file_name("zqp_opt.dat")),
        )
        .unwrap();
        assert!(model.data.backflow.is_some() && model.nq >= 2);
        assert_eq!(model.data.modpara.nvmc_sample, 27);
        assert_eq!(model.fsz, name == OPT || name.contains("general"));
        assert_eq!(
            mvmc_core::get_all_complex_flag(&model.data).unwrap(),
            name == OPT || name.contains("complex")
        );
        assert_eq!(model.nopt, usize::from(name == OPT));
        if name.starts_with("backflow_dh_1117") {
            assert!(model.n2 > 0 && model.n4 > 0);
        } else {
            assert!(model.data.modpara.nmp_trans < 0);
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for indexed BackFlow"]
fn two_gpu_backflow_indexed_records() {
    for (name, restart) in CASES {
        for weighted in [false, true] {
            if weighted && (name == OPT || name.contains("general")) {
                continue;
            }
            let path = input("compare", name, restart);
            if weighted {
                let file = path.with_file_name("modpara.def");
                let controls = fs::read_to_string(&file).unwrap();
                fs::write(file, format!("{controls}\nreweight 1\n")).unwrap();
            }
            let imaginary = super::fsz_complex::check_records(
                &path,
                9,
                Some(&path.with_file_name("zqp_opt.dat")),
            );
            if name == AP {
                assert!(imaginary, "missing imaginary BackFlow observables");
            }
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
