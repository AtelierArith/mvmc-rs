//! Direct BackFlow optimization from C-format records on two devices.
use super::*;
use crate::opt::physcal::split::bf_records;

pub(in crate::opt::split) fn backflow_input(
    tag: &str,
    name: &str,
    restart: &str,
    weighted: bool,
) -> PathBuf {
    let path = bf_records::input(tag, name, restart);
    let file = path.with_file_name("modpara.def");
    let mut raw = fs::read_to_string(&file)
        .unwrap()
        .replace("NVMCCalMode    1", "NVMCCalMode 0")
        .replace("NSROptItrStep  1", &format!("NSROptItrStep {STEPS}"))
        .replace("NSROptItrSmp   1", &format!("NSROptItrSmp {WINDOW}"))
        .replace("NSplitSize     1", "NSplitSize 1");
    if weighted {
        raw.push_str("\nreweight 1\n");
    }
    fs::write(file, raw).unwrap();
    path
}

fn fixture(name: &str, restart: &str) -> (PathBuf, OptConfig) {
    let weighted = name.contains("normal") || name.contains("namelist_ap");
    let path = backflow_input("split-opt", name, restart, weighted);
    let cfg = OptConfig {
        samples_per_walker: 3,
        initial_def: InitialDef::Path(path.with_file_name("zqp_opt.dat")),
        ..config()
    };
    (path, cfg)
}

#[test]
fn two_gpu_backflow_opt_restart_inputs() {
    for (name, restart) in bf_records::CASES {
        let (path, cfg) = fixture(name, restart);
        let model = Model::prepare(&path, &cfg).unwrap();
        assert!(model.data.backflow.is_some() && model.nq >= 2);
        assert_eq!(model.data.modpara.reweight, i64::from(!model.fsz));
        assert_eq!(model.data.modpara.vmc_calc_mode, 0);
        assert_eq!(model.nopt, usize::from(name.contains("opttrans")));
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for BackFlow direct Opt"]
fn two_gpu_backflow_opt_and_restart_repeat_twenty_steps() {
    for (name, restart) in bf_records::CASES {
        let (path, cfg) = fixture(name, restart);
        let model = Model::prepare(&path, &cfg).unwrap();
        let (expected, triples, diagnostics) = complex::reference(&path, &cfg);
        let bf = model.nproj..model.data.slater_offset();
        assert!(
            expected.parameters[bf.clone()]
                .iter()
                .zip(model.parameters[2 * bf.start..2 * bf.end].iter().step_by(2))
                .any(|(a, b)| (a - b).abs() > 1e-8),
            "{name} left every real BackFlow coefficient unchanged"
        );
        check_restart(&path, &cfg, &expected, &triples, &diagnostics);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
