//! Replay the spin-labelled C 1.5.0 samples independently of the CUDA proposal RNG.
use super::*;
use crate::opt::{physcal::projected_tests::upload_saved_samples, tests::close};

pub(super) fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/fsz_lanczos_809")
}

#[test]
fn lanczos_fsz_accepts_only_path_zero_and_mode_one() {
    for (case, restart, complex) in [
        ("real_fixed", "initial_real.dat", false),
        ("real_free", "initial_real.dat", false),
        ("complex_free", "initial_complex.dat", true),
    ] {
        let root = fixture();
        let model = Model::prepare_physcal(
            &root.join(format!("namelist_{case}.def")),
            &OptConfig::default(),
            Some(&root.join(restart)),
        )
        .unwrap();
        assert!(model.fsz);
        assert_eq!(model.complex, complex);
        assert_eq!(model.spin_free, case != "real_fixed");
        if complex {
            for onsite in [false, true] {
                assert!(model.data.transfer_terms.iter().any(|t| {
                    t.spin1 != t.spin2 && (t.site1 == t.site2) == onsite && t.value.im != 0.
                }));
            }
        }
        assert_eq!(
            model.data.transfer_terms.iter().any(|t| t.spin1 != t.spin2),
            model.spin_free
        );
        // Model::prepare_input calls this same PhysCal gate before any device allocation.
        let mut data = model.data;
        mvmc_core::validation::validate_phys_cal(&data).unwrap();
        for update in 1..=6 {
            data.modpara.nex_update_path = update;
            assert!(
                mvmc_core::validation::validate_phys_cal(&data).is_err(),
                "{case} path {update}"
            );
        }
        data.modpara.nex_update_path = 0;
        data.modpara.lanczos_mode = 2;
        assert!(mvmc_core::validation::validate_phys_cal(&data).is_err());
    }
}

pub(super) fn samples(dir: &Path, spin_free: bool, count: usize) -> Vec<i32> {
    let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
    let read = |prefix: &str| -> Vec<i32> {
        saved
            .lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let sites = read("ele_idx ");
    let spins = read("ele_spn ");
    assert_eq!((sites.len(), spins.len()), (4 * count, 4 * count));
    assert_eq!(
        spins
            .as_chunks::<4>()
            .0
            .iter()
            .any(|s| s.iter().sum::<i32>() != 2),
        spin_free
    );
    // Keep C's electron label order, even after a spin flip.
    let ele: Vec<_> = sites.iter().zip(spins).map(|(r, s)| r + 4 * s).collect();
    let cfg = read("ele_cfg ");
    assert_eq!(cfg.len(), 8 * count);
    for (walker, inverse) in ele.as_chunks::<4>().0.iter().zip(cfg.as_chunks::<8>().0) {
        for (label, &rs) in walker.iter().enumerate() {
            assert_eq!(inverse[rs as usize], label as i32);
        }
    }
    ele
}

pub(super) fn check(result: PhysCalResult, dir: &Path) {
    check_with_ess(result, dir, None);
}

pub(super) fn check_with_ess(result: PhysCalResult, dir: &Path, effective_count: Option<f64>) {
    let read = |name: &str| -> Vec<f64> {
        fs::read_to_string(dir.join(format!("zvo_{name}_001.dat")))
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .flat_map(str::split_whitespace)
            .map(|v| v.parse().unwrap())
            .collect()
    };
    close(
        "energy moments",
        &[
            result.energy,
            result.energy_imag,
            result.energy_second_moment,
        ],
        &read("out")[..3],
        2e-12,
        2e-12,
    );
    for (name, width, re, im) in [
        ("cisajs", 6, result.green_one, result.green_one_imag),
        ("cisajscktalt", 10, result.green_two, result.green_two_imag),
    ] {
        let data = read(name);
        assert_eq!(re.len(), im.len());
        assert_eq!(data.len(), re.len() * width);
        assert!(!re.is_empty());
        let actual: Vec<_> = re.into_iter().zip(im).flat_map(|(r, i)| [r, i]).collect();
        let expected: Vec<_> = data
            .chunks_exact(width)
            .flat_map(|row| &row[width - 2..])
            .copied()
            .collect();
        close(name, &actual, &expected, 2e-12, 2e-12);
    }
    let first = result.lanczos.unwrap();
    assert!(first.guide.is_none() && first.corrected.is_none());
    // Same contraction and block-reduction allowance as the normal orbital replay.
    close("QQQQ", &first.moments, &read("ls_qqqq"), 5e-11, 5e-11);
    close(
        "first step",
        &[
            first.estimate.energy,
            first.estimate.variance,
            first.estimate.alpha,
        ],
        &read("ls_out"),
        5e-11,
        5e-11,
    );
    let s = first.support;
    let header = fs::read_to_string(dir.join("zvo_ls_support_001.dat")).unwrap();
    assert_eq!(
        format_support_diagnostic(1, first.mode, &s).lines().next(),
        header.lines().next()
    );
    let mut row = read("ls_support");
    if let Some(ess) = effective_count {
        row[3] = ess;
    }
    assert_eq!(s.sample_count, row[0] as usize);
    assert_eq!(s.block_count, row[1] as usize);
    close(
        "support",
        &[
            s.total_weight,
            s.effective_sample_count,
            s.m02.re,
            s.m02.im,
            s.m11.re,
            s.m11.im,
            s.delta2.re,
            s.delta2.im,
            s.relative_difference2,
            s.standard_error2,
            s.score2,
        ],
        &row[2..13],
        5e-11,
        5e-11,
    );
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_fsz_replays_c_samples() {
    with_runtime(0, |backend| {
        for case in ["real_fixed", "real_free"] {
            let root = fixture();
            let path = root.join(format!("namelist_{case}.def"));
            let dir = root.join(format!("expected_{case}"));
            let (state, mut m) = corrected::prepare(backend, &path, "initial_real.dat", 64, 1)?;
            upload_saved_samples(backend, &state, &samples(&dir, state.model.spin_free, 64));
            let ls = m.lanczos.as_mut().unwrap();
            assert!(ls.tile > 13);
            ls.tile = 13;
            let before = raw_exec_counters();
            with_raw_exec(backend, "fsz.replay", |exec| m.observe(exec, &state, 0)).unwrap();
            corrected::resident_only(raw_exec_counters() - before);
            check(m.result(backend, &state)?, &dir);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for complex FSZ first-step moments and support blocks"]
fn lanczos_fsz_complex_replays_c_samples() {
    with_runtime(0, |backend| {
        let root = fixture();
        let path = root.join("namelist_complex_free.def");
        let dir = root.join("expected_complex_free");
        let ele = samples(&dir, true, 64);
        // With four walkers each of C's eight support blocks spans two
        // windows. M02 has a nonzero imaginary part, while M11 is real.
        for walkers in [64, 4] {
            let (state, mut m) =
                corrected::prepare(backend, &path, "initial_complex.dat", walkers, 64 / walkers)?;
            let ls = m.lanczos.as_mut().unwrap();
            assert!(ls.tile > 13);
            ls.tile = 13;
            fsz_reject::replay(backend, &state, &m, &ele);
            check(m.result(backend, &state)?, &dir);
        }
        Ok(())
    })
    .unwrap();
}
