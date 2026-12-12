use super::*;
use std::cell::RefCell;
use std::rc::Rc;

struct RawFrame {
    sample: usize,
    weight: Complex64,
    one_body: Vec<Complex64>,
}
#[derive(Default)]
struct Capture(RefCell<Vec<RawFrame>>);
impl PhysCalGreenObserver for Capture {
    fn accumulated(&self, view: PhysCalGreenView<'_>) {
        assert_eq!(view.data.modpara.vmc_calc_mode, 1);
        self.0.borrow_mut().push(RawFrame {
            sample: view.sample,
            weight: view.weight,
            one_body: view.one_body.to_vec(),
        });
    }
}

#[test]
fn physcal_green_observer_nested_scope_and_unwind_cleanup() {
    let outer = install_physcal_green_observer(Rc::new(Capture::default())).unwrap();
    assert!(install_physcal_green_observer(Rc::new(Capture::default())).is_err());
    std::thread::spawn(|| {
        let _guard = install_physcal_green_observer(Rc::new(Capture::default())).unwrap();
    })
    .join()
    .unwrap();
    drop(outer);
    let result = std::panic::catch_unwind(|| {
        let _guard = install_physcal_green_observer(Rc::new(Capture::default())).unwrap();
        with_physcal_green_sample(9, || panic!("intentional observer scope unwind"));
    });
    assert!(result.is_err());
    assert_eq!(PHYSCAL_GREEN_SAMPLE.with(std::cell::Cell::get), None);
    let _guard = install_physcal_green_observer(Rc::new(Capture::default())).unwrap();
}

#[test]
fn physcal_green_observer_actual_runner_identity_and_raw_boundary() {
    check_runner_identity("heisenberg_chain_real");
}

#[test]
fn physcal_green_observer_fsz_runner_identity_and_raw_boundary() {
    check_runner_identity("heisenberg_chain_fsz");
}

fn check_runner_identity(case: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../extern/Julia-mVMC/test/integration/reference/{case}/physcal_ref/inputs/namelist.def"
    ));
    let prepare = || {
        let mut prepared = prepare_phys_cal_from_namelist(
            &path,
            path.parent().unwrap().parent().unwrap().join("zqp_opt.dat"),
            "real",
            Some(1),
        )
        .unwrap();
        prepared.data.modpara.n_data_qty_smp = 2;
        prepared
    };
    let baseline_dir = fresh_output_directory().unwrap();
    let observed_dir = fresh_output_directory().unwrap();
    let before = std::time::Instant::now();
    let baseline = vmc_phys_cal_to_dir(prepare(), &baseline_dir).unwrap();
    let disabled_elapsed = before.elapsed();
    let capture = Rc::new(Capture::default());
    let guard = install_physcal_green_observer(capture.clone()).unwrap();
    let before = std::time::Instant::now();
    let observed = vmc_phys_cal_to_dir(prepare(), &observed_dir).unwrap();
    let enabled_elapsed = before.elapsed();
    drop(guard);
    eprintln!("PhysCal observational timing only: disabled={disabled_elapsed:?} enabled={enabled_elapsed:?}");
    assert_eq!(baseline.data.slater_params, observed.data.slater_params);
    assert_eq!(baseline.state.energy, observed.state.energy);
    assert_eq!(
        baseline.state.phys_quantities,
        observed.state.phys_quantities
    );
    assert_eq!(
        baseline.state.electron_config,
        observed.state.electron_config
    );
    assert_eq!(
        observed.data.i_flg_orbital_general != 0,
        case.ends_with("fsz")
    );
    let mut baseline_rng = baseline.final_rng;
    let mut observed_rng = observed.final_rng;
    assert_eq!(baseline_rng.words_consumed(), observed_rng.words_consumed());
    // Debug includes all internal SFMT words, current index and draw count.
    // Compare before peeking/consuming any future word.
    assert_eq!(format!("{baseline_rng:?}"), format!("{observed_rng:?}"));
    for word in 0..624 {
        assert_eq!(
            baseline_rng.gen_rand32(),
            observed_rng.gen_rand32(),
            "observer RNG word{word}"
        );
    }
    let rows = capture.0.borrow();
    assert_eq!(
        rows.iter().map(|row| row.sample).collect::<Vec<_>>(),
        [0, 1]
    );
    let weight = rows[1].weight;
    let raw = &rows[1].one_body;
    assert!(weight.re > 0.0);
    let normalized = &observed
        .state
        .phys_quantities
        .as_ref()
        .unwrap()
        .phys_cis_ajs;
    assert_eq!(raw.len(), normalized.len());
    assert!(!raw.is_empty());
    // SAME-implementation raw-boundary operation-order assertion, not an
    // independent golden: C averages by reciprocal once then multiplication.
    // Independent numerical authority is the separate nine-native-literal test.
    let inverse_weight = crate::c_complex::divide(Complex64::new(1.0, 0.0), weight);
    for (raw, normalized) in raw.iter().zip(normalized) {
        assert_eq!(*raw * inverse_weight, *normalized);
    }
    let files = |directory: &Path| {
        let mut files: Vec<_> = fs::read_dir(directory)
            .unwrap()
            .filter(|entry| {
                !entry
                    .as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains("_time_")
            })
            .map(|entry| {
                let entry = entry.unwrap();
                (entry.file_name(), fs::read(entry.path()).unwrap())
            })
            .collect();
        files.sort();
        files
    };
    assert_eq!(files(&baseline_dir), files(&observed_dir));
    fs::remove_dir_all(baseline_dir).unwrap();
    fs::remove_dir_all(observed_dir).unwrap();
}

#[test]
fn physcal_green_observer_does_not_attribute_optimization_to_outer_sample() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../extern/Julia-mVMC/examples/inputs/heisenberg_chain_real/namelist.def");
    let mut data = parse_expert_mode_files(&path).unwrap();
    let mut rng = Sfmt19937Rng::new(1);
    init_parameter(&mut data, &mut rng).unwrap();
    read_input_parameters(&mut data, &path).unwrap();
    sync_modified_parameter(&mut data, true);
    init_qp_weight(&mut data);
    data.modpara.vmc_calc_mode = 1;
    let mut state = state_from_data(&data).unwrap();
    assert!(state.phys_quantities.is_some());
    data.modpara.vmc_calc_mode = 0;
    data.modpara.nsr_opt_itr_step = 1;
    data.modpara.nsr_opt_itr_smp = 1;
    let output_dir = fresh_output_directory().unwrap();
    let capture = Rc::new(Capture::default());
    let _guard = install_physcal_green_observer(capture.clone()).unwrap();
    with_physcal_green_sample(7, || {
        vmc_para_opt(
            &mut data,
            &mut state,
            &mut rng,
            Some(&output_dir),
            &SingleProcessReducer,
            OptimizationOptions::default(),
        )
    })
    .unwrap();
    assert!(capture.0.borrow().is_empty());
    fs::remove_dir_all(output_dir).unwrap();
}
