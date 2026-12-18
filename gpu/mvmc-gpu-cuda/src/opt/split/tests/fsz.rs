//! Signed FSZ sectors on both sides of the split, with and without weights.
use super::*;

fn fixture(tag: &str, complex: bool, weighted: bool) -> PathBuf {
    let path = crate::opt::fsz_tests::opttrans_input(tag, complex);
    let file = path.with_file_name("modpara.def");
    let mut raw = fs::read_to_string(&file)
        .unwrap()
        .replace("NSROptItrSmp   20", &format!("NSROptItrSmp {WINDOW}"))
        .replace("NSplitSize     1", "NSplitSize 1");
    if weighted {
        raw.push_str("\nreweight 1\n");
    }
    fs::write(file, raw).unwrap();
    path
}

#[test]
fn two_gpu_fsz_opt_restart_inputs() {
    for complex in [false, true] {
        let path = fixture("split-fsz-layout", complex, true);
        let m = Model::prepare(&path, &config()).unwrap();
        assert!(m.fsz && m.spin_free && m.complex == complex);
        assert_eq!((m.nopt, m.nq), (3, 6));
        assert_eq!(m.data.modpara.reweight, 1);
        assert_eq!(m.data.qp_opt_trans_sgn[1][0], -1);
        assert_eq!(m.data.qp_opt_trans_sgn[2][6], -1);
        assert!(m.data.modpara.nmp_trans < 0);
        assert!(m.data.qp_trans_entries[1].site_sign.contains(&-1));
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for signed FSZ direct Opt"]
fn two_gpu_fsz_opt_and_restart_repeat_twenty_steps() {
    let cfg = OptConfig {
        samples_per_walker: 3,
        ..config()
    };
    for complex in [false, true] {
        for weighted in [false, true] {
            let path = fixture("split-fsz-restart", complex, weighted);
            let model = Model::prepare(&path, &cfg).unwrap();
            let (expected, triples, diagnostics) = complex::reference(&path, &cfg);
            let offset = model.np - model.nopt;
            // A sector straddles the device boundary (three planes per GPU).
            // Both ranks must refresh its signed weights at each SR step.
            let (updated, lane) = if complex {
                (&expected.parameters_imag, 1)
            } else {
                (&expected.parameters, 0)
            };
            assert!(updated[offset..]
                .iter()
                .zip(
                    model.parameters[offset * model.lanes() + lane..]
                        .iter()
                        .step_by(model.lanes())
                )
                .any(|(a, b)| (a - b).abs() > 1e-8));
            let file = path.with_file_name("modpara.def");
            let raw = fs::read_to_string(&file).unwrap();
            assert!(raw.contains("NSplitSize 1"));
            fs::write(file, raw.replace("NSplitSize 1", "NSplitSize 2")).unwrap();
            let mut previous: Option<Vec<f64>> = None;
            for _ in 0..2 {
                let actual = run_gpu_para_opt_with_restart(
                    ExpertInput::parse_namelist(&path).unwrap(),
                    cfg.clone(),
                )
                .unwrap();
                same(&actual, &expected);
                let r = actual.restart.unwrap();
                assert_eq!(r.steps, WINDOW);
                // Same 99-sample reduction and three-step CPU record comparison
                // as the complex normal-orbital restart test.
                close(
                    "FSZ energy moments",
                    &[r.final_energy_imag, r.final_energy_squared],
                    &diagnostics,
                    1e-12,
                    1e-12,
                );
                let record = r.triples.into_flattened();
                close("FSZ CPU restart", &record, &triples, 1e-12, 1e-12);
                if let Some(ref first) = previous {
                    close("FSZ repeat restart", &record, first, 1e-12, 1e-12);
                }
                previous = Some(record);
            }
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
