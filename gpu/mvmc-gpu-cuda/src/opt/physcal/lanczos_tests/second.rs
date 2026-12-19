//! Second-step Power-Lanczos. See tests/fixtures/lanczos2_809/README.md
//! for the independent mVMC 1.5.0 inputs, saved samples and reference bounds.
use super::*;

use crate::numerical_comparison::{assert_close, assert_numeric_text, assert_values_close};

pub(in crate::opt::physcal) fn fixture(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/lanczos2_809")
        .join(case)
}

pub(in crate::opt::physcal) fn samples(root: &Path, count: usize) -> Vec<i32> {
    let saved = fs::read_to_string(root.join("expected/state.txt")).unwrap();
    let ele: Vec<i32> = saved
        .lines()
        .find_map(|s| s.strip_prefix("ele_idx "))
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(ele.len(), count * 4);
    ele
}

// Only the shift is numerical in the moment header. Keep matrix labels exact.
pub(in crate::opt::physcal) fn moment(text: &str) -> (f64, String) {
    let (prefix, rest) = text.split_once("basis_shift=").unwrap();
    let (shift, fields) = rest.split_once(' ').unwrap();
    (
        shift.parse().unwrap(),
        format!("{prefix}basis_shift= {fields}"),
    )
}

fn compare(root: &Path, result: &PhysCalResult, mode: SupportMode, status: SupportStatus) {
    assert!(result.lanczos.is_none());
    let ls = result.second.as_ref().unwrap();
    assert_eq!(ls.index, 1);
    assert_eq!(ls.mode, mode);
    assert_eq!(ls.support.status, status);
    let read = |suffix: &str| {
        fs::read_to_string(root.join(format!("expected/zvo_{suffix}_001.dat"))).unwrap()
    };
    let energy = read("out");
    assert_values_close(
        [
            result.energy,
            result.energy_imag,
            result.energy_second_moment,
        ],
        energy
            .split_whitespace()
            .take(3)
            .map(|s| s.parse().unwrap()),
        1e-13,
        1e-12,
        "ordinary energy and second moment",
    );
    // Match the CPU #809 bounds for up to 512 samples, 16 support blocks and
    // centered Gram entries through degree six. This includes both complex
    // third anchors M03 and M12 with their signs and block standard error.
    assert_numeric_text(
        &format_support_diagnostic(2, ls.mode, &ls.support),
        &read("ls_support"),
        2e-12,
        2e-12,
        &[0, 1],
        root.display(),
    );
    let (shift, actual) = moment(&ls.moment_text);
    let (basis, reference) = moment(&read("ls2_moment"));
    assert_close(shift, basis, 1e-13, 1e-12, "global basis shift");
    assert_numeric_text(&actual, &reference, 2e-12, 2e-12, &[], root.display());
    // The centered 3x3 overlap matrices have condition numbers from 13 to 74.
    assert_numeric_text(
        &ls.output_text,
        &read("ls2_out"),
        2e-11,
        2e-11,
        &[12],
        root.display(),
    );
}

#[test]
#[ignore = "requires CUDA for second-step C sample replay"]
fn lanczos_second_replays_c_hopping_and_projected_samples() {
    with_runtime(0, |backend| {
        for case in ["real", "complex", "projected"] {
            let root = fixture(case);
            let ele = samples(&root, 256);
            for walkers in [256, 8] {
                let (state, mut m) = corrected::prepare(
                    backend,
                    &root.join("namelist.def"),
                    "zqp_opt.dat",
                    walkers,
                    256 / walkers,
                )?;
                assert_eq!(state.model.complex, case != "real");
                assert_eq!(state.model.nq, if case == "projected" { 4 } else { 1 });
                // Split the 17-column transfer sums inside a row, including
                // the short final tile, independently of support block boundaries.
                if walkers == 256 {
                    let ls = m.lanczos.as_mut().unwrap();
                    ls.tile = ls.tile.min(113);
                }
                // One stream scope for all windows, no host copies. With eight
                // walkers, each support block spans two windows.
                fsz_reject::replay(backend, &state, &m, &ele);
                let result = m.result(backend, &state)?;
                compare(&root, &result, SupportMode::Strict, SupportStatus::Pass);
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for second-step spin exchange through intermediate nodes"]
fn lanczos_second_spin_replays_c_exchange_and_stops_on_strict_mismatch() {
    let root = fixture("spin");
    let ele = samples(&root, 512);
    let strict = fs::read_to_string(root.join("expected/strict_support.dat")).unwrap();
    with_runtime(0, |backend| {
        for walkers in [512, 8] {
            let (mut state, mut m) = corrected::prepare(
                backend,
                &root.join("namelist.def"),
                "zqp_opt.dat",
                walkers,
                512 / walkers,
            )?;
            assert_eq!(state.model.nq, 1);
            assert_eq!(state.model.data.modpara.nex_update_path, 2);
            assert_eq!(state.model.data.exchange_terms.len(), 5);
            // Ten oriented exchanges give 100 pairs and 1000 triples.
            // Split both products inside a row and exercise short final tiles.
            if walkers == 512 {
                let ls = m.lanczos.as_mut().unwrap();
                assert!(ls.tile > 37);
                ls.tile = 37;
            }
            fsz_reject::replay(backend, &state, &m, &ele);
            let result = m.result(backend, &state)?;
            compare(
                &root,
                &result,
                SupportMode::Experimental,
                SupportStatus::Mismatch,
            );

            // The support mode changes only the action after collecting the
            // same bin. The C strict run emits its report before aborting.
            state.model.data.modpara.lanczos_support_mode = 0;
            let mut report = None;
            let failure = m
                .result_with_report(backend, &state, |index, text, guide| {
                    assert_eq!(index, 1);
                    assert!(guide.is_none());
                    report = Some(text.to_owned());
                    Ok(())
                })
                .unwrap_err();
            assert!(
                failure.contains("power-Lanczos support mismatch"),
                "{failure}"
            );
            assert_numeric_text(
                &report.unwrap(),
                &strict,
                2e-12,
                2e-12,
                &[0, 1],
                "spin strict support",
            );
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for second-step strict support stop"]
fn lanczos_second_strict_stops_after_reporting_inconclusive_support() {
    with_runtime(0, |backend| {
        let root = fixture("complex");
        let n = SUPPORT_MIN_SAMPLES - 1;
        let (state, m) =
            corrected::prepare(backend, &root.join("namelist.def"), "zqp_opt.dat", n, 1)?;
        fsz_reject::replay(backend, &state, &m, &samples(&root, 256)[..4 * n]);
        let mut reported = false;
        let error = m
            .result_with_report(backend, &state, |index, text, guide| {
                assert_eq!(index, 1);
                assert!(guide.is_none());
                assert!(text.contains("step=2 mode=strict result=inconclusive"));
                assert!(text.contains("M03_re M03_im M12_re M12_im"));
                assert_eq!(
                    text.lines()
                        .last()
                        .unwrap()
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .parse::<usize>()
                        .unwrap(),
                    n
                );
                reported = true;
                Ok(())
            })
            .unwrap_err();
        assert!(reported);
        assert!(
            error.contains("power-Lanczos support inconclusive"),
            "{error}"
        );
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for native second-step XORWOW repeatability"]
fn lanczos_second_real_repeats_twenty_windows_and_matches_endpoint_powers() {
    repeat_endpoint_powers("real");
}

#[test]
#[ignore = "requires CUDA for native second-step spin exchange repeatability"]
fn lanczos_second_spin_repeats_twenty_windows_and_matches_endpoint_powers() {
    repeat_endpoint_powers("spin");
}

fn repeat_endpoint_powers(case: &str) {
    const W: usize = 32;
    with_runtime(0, |backend| {
        let path = fixture(case).join("namelist.def");
        let mut run = || {
            let (mut state, mut m) = corrected::prepare(backend, &path, "zqp_opt.dat", W, 20)?;
            let before = raw_exec_counters();
            m.run(backend, &mut state)?;
            corrected::resident_only(raw_exec_counters() - before);
            let cfg = state.resident.snapshot(backend)?.ele;
            let accepted = state.resident.accepted(backend)?;
            let ls = m.lanczos.as_ref().unwrap();
            let (powers, next) = with_raw_exec(backend, "ls2.verify", |exec| {
                let mut tape = exec.alloc_bytes(64 * 4)?;
                state.resident.rng.fill_u32(exec, &mut tape, 64)?;
                Ok((
                    download::<f64>(exec, &ls.powers, 3 * W)?,
                    download::<u32>(exec, &tape, 64)?,
                ))
            })
            .map_err(|e| e.to_string())?;
            // Independent full endpoint expansion through H³ on the last
            // native window. Keep the existing four-electron Pfaffian bound.
            let cpu = Cpu::new(&state.model, &state.model.parameters);
            for (j, row) in cfg.as_chunks::<4>().0.iter().enumerate() {
                if case == "spin" {
                    // Exchange must keep exactly one particle at each site.
                    let mut sites = *row;
                    sites.sort_unstable();
                    assert_eq!(sites, [0, 1, 2, 3]);
                }
                let ip = amplitude(&cpu, row);
                for k in 1..=3 {
                    let expected = power(&cpu, row, k) / ip;
                    let value = powers[3 * j + (k - 1)];
                    assert!(
                        (value - expected).abs() <= 2e-11 * expected.abs().max(1.),
                        "walker {j}, H^{k}: {value} vs {expected}"
                    );
                }
            }
            let result = m.result(backend, &state)?.second.unwrap();
            assert_eq!(result.support.sample_count, W * 20);
            Ok::<_, String>((cfg, accepted, next, result))
        };
        let (a, accepts_a, rng_a, first) = run()?;
        let (b, accepts_b, rng_b, repeat) = run()?;
        assert_eq!(a, b);
        assert_eq!(accepts_a, accepts_b);
        assert_eq!(rng_a, rng_b);
        let (shift, values) = moment(&first.moment_text);
        let (other, repeated) = moment(&repeat.moment_text);
        assert_close(shift, other, 1e-13, 1e-13, "repeat shift");
        assert_numeric_text(&values, &repeated, 1e-13, 1e-13, &[], "repeat moments");
        assert_numeric_text(
            &first.output_text,
            &repeat.output_text,
            1e-13,
            1e-13,
            &[12],
            "repeat solve",
        );
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for diagonal-only second-step powers"]
fn lanczos_second_diagonal_only_has_cubic_local_power_without_transfer_tiles() {
    // Discard hopping while keeping the independent C configurations. The
    // 137 rows also exercise unequal support block sizes and a partial warp.
    const N: usize = 137;
    let root = fixture("real");
    let ele = samples(&root, 256);
    let path = edited_from(
        &root.join("namelist.def"),
        "ls2-diagonal",
        &[("namelist.def", "Trans  trans.def", "")],
    );
    with_runtime(0, |backend| {
        let (state, m) = corrected::prepare(backend, &path, "zqp_opt.dat", N, 1)?;
        assert!(state.model.data.transfer_terms.is_empty());
        let cfg = &ele[..4 * N];
        fsz_reject::replay(backend, &state, &m, cfg);
        let powers = with_raw_exec(backend, "ls2.diagonal", |exec| {
            download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 3 * N)
        })
        .map_err(|e| e.to_string())?;
        for (j, row) in cfg.as_chunks::<4>().0.iter().enumerate() {
            // Fixture CoulombIntra U_i=0.35(i+1) contributes for each doublon.
            let d: f64 = row[..2]
                .iter()
                .filter(|i| row[2..].contains(i))
                .map(|&i| 0.35 * f64::from(i + 1))
                .sum();
            for (k, expected) in [d, d * d, d * d * d].into_iter().enumerate() {
                assert_close(powers[3 * j + k], expected, 1e-14, 1e-14, "diagonal power");
            }
        }
        let step = m.result(backend, &state)?.second.unwrap();
        assert_eq!(step.support.sample_count, N);
        assert_eq!(step.support.block_count, SUPPORT_MAX_BLOCKS);
        assert_eq!(step.support.status, SupportStatus::Pass);
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for three-hop products through two nodes"]
fn lanczos_second_triangle_returns_through_two_exact_nodes() {
    with_runtime(0, |backend| {
        for case in ["real", "complex"] {
            let path = edited_from(
                &fixture(case).join("namelist.def"), "ls2-triangle",
                &[("namelist.def", "CoulombIntra  coulombintra.def", "")],
            );
            fs::write(path.with_file_name("trans.def"),
                "===\nNTransfer 6\n===\n===\n===\n1 0 2 0 1 0\n2 0 1 0 1 0\n2 0 3 0 1 0\n3 0 2 0 1 0\n1 0 3 0 1 0\n3 0 1 0 1 0\n").unwrap();
            let (state, mut m) = corrected::prepare(backend,&path,"zqp_opt.dat",1,1)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
            let lanes = state.model.lanes();
            let mut params = vec![0.;state.model.parameters.len()];
            for site in 0..4 {
                params[lanes*(state.model.data.slater_offset()+5*site)] = 1.;
            }
            with_raw_exec(backend, "ls2.onsite.pairing", |exec| {
                let module = crate::load_module(exec, SOURCE, KERNELS)?;
                // SAFETY: one complete parameter vector in the model's scalar layout.
                unsafe {exec.upload(exec.ptr(&state.buffers.parameters)?, &params)?;}
                state.slater(exec, &module)
            }).unwrap();
            m.lanczos.as_mut().unwrap().tile = 7;
            fsz_reject::replay(backend, &state, &m, &[0,1,0,1]);
            let powers = with_raw_exec(backend, "ls2.triangle", |exec| {
                download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 3*lanes)
            }).unwrap();
            // Only onsite pairs have nonzero amplitude. Two return hops
            // give +2. The two oriented cycles each give (-1)^3, despite
            // both intermediate configurations having zero amplitude.
            for (k,expected) in [0.,2.,-2.].into_iter().enumerate() {
                assert_close(powers[k*lanes],expected,1e-14,1e-14,"triangle power");
                if lanes==2 {assert_close(powers[k*lanes+1],0.,1e-14,0.,"triangle phase");}
            }
        }
        Ok(())
    }).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex exchange C sample replay"]
fn lanczos_second_spin_complex_replays_c_samples() {
    let root = fixture("spin_complex");
    let ele = samples(&root, 512);
    with_runtime(0, |backend| {
        for walkers in [512, 8] {
            let (state, m) = corrected::prepare(
                backend,
                &root.join("namelist.def"),
                "zqp_opt.dat",
                walkers,
                512 / walkers,
            )?;
            fsz_reject::replay(backend, &state, &m, &ele);
            compare(
                &root,
                &m.result(backend, &state)?,
                SupportMode::Experimental,
                SupportStatus::Pass,
            );
        }
        Ok(())
    })
    .unwrap();
}
