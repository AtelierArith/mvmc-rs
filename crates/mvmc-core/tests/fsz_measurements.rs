//! Defined serial C FSZ measurements, including real-mode complex shadows.
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
use mvmc_core::observables::{calculate_green_func_fsz, weight_average_green_func_fsz};
use mvmc_core::state::PhysicalQuantities;
use mvmc_core::{threading, ExpertModeData, VmcOptimizationState};
use mvmc_expert_parsers::utils::qp_weight::init_qp_weight;
use mvmc_expert_parsers::{GreenOneTerm, GreenTwoTerm, GutzwillerTerm, JastrowTerm, Spin};
use num_complex::Complex64;
#[path = "support/slater_fixture.rs"]
mod slater_fixture;

#[test]
fn supported_fsz_native_fixture_covers_worker_processes_without_new_goldens() {
    // Same independently acquired 12-case native fixture and existing budgets.
    // Each process owns OnceLock configuration; no in-process environment edits.
    // Force direct entries alone, both entry lists, then the nested QPs as well.
    let thresholds = [None, Some(128), Some(32), Some(1)];
    for (workers, threshold) in [1, 2, 4]
        .into_iter()
        .flat_map(|n| thresholds.map(|t| (n, t)))
    {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "fsz_measurements_match_native_c_locals_and_ordered_weighted_accumulators",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("MVMC_RS_INNER_THREADS", workers.to_string())
            .env_remove("MVMC_RS_INNER_MIN_SIZE")
            .env_remove("MVMC_RS_INNER_MIN_WORK_NS")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("BLIS_NUM_THREADS", "1");
        if let Some(threshold) = threshold {
            command.env("MVMC_RS_INNER_THRESHOLD", threshold.to_string());
        } else {
            command.env_remove("MVMC_RS_INNER_THRESHOLD");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "native fixture workers={workers}, threshold={threshold:?}:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"));
        println!(
            "native_fixture_worker={workers} threshold={threshold:?}\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

fn integers(line: &str) -> Vec<i64> {
    line.split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

fn scalars(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .map(|v| f64::from_bits(u64::from_str_radix(v, 16).unwrap()))
        .collect()
}

fn complexes(line: &str) -> Vec<Complex64> {
    scalars(line)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| Complex64::new(v[0], v[1]))
        .collect()
}

fn check_measurements(actual: &[Complex64], expected: &[Complex64], context: &str) {
    // Fixed 4-electron Green kernels plus at most three weighted samples.
    numerical_comparison::assert_values_close(
        actual.iter().flat_map(|z| [z.re, z.im]),
        expected.iter().flat_map(|z| [z.re, z.im]),
        2e-13,
        2e-13,
        context,
    );
}

// Apply c†c pairs right to left on the fixture's spin orbitals. A blocked
// operator or one restoring the initial occupations needs no Pfaffian update.
fn active_updates(data: &ExpertModeData, num: &[i64]) -> [usize; 2] {
    let changed = |pairs: &[(i64, Spin, i64, Spin)]| {
        let mut occupied: [i64; 8] = num.try_into().unwrap();
        for &(i, s, j, t) in pairs.iter().rev() {
            let from = j as usize + 4 * usize::from(t.as_code());
            let to = i as usize + 4 * usize::from(s.as_code());
            if occupied[from] == 0 {
                return 0;
            }
            occupied[from] = 0;
            if occupied[to] != 0 {
                return 0;
            }
            occupied[to] = 1;
        }
        occupied
            .iter()
            .zip(num)
            .filter(|(new, old)| new < old)
            .count()
    };
    let mut calls = [0; 3];
    for t in &data.green_one_terms {
        calls[changed(&[(t.site1, t.spin1, t.site2, t.spin2)])] += 1;
    }
    for (index, t) in data.green_two_terms.iter().enumerate() {
        let moved = changed(&[
            (t.site1, t.spin1, t.site2, t.spin2),
            (t.site3, t.spin3, t.site4, t.spin4),
        ]);
        if index >= 4096 {
            // Extra copies of 73 (blocked hop to up-2) and 3072 (two densities).
            assert_eq!(moved, 0, "duplicate term {index}");
        }
        calls[moved] += 1;
    }
    // Four occupied and four vacant orbitals give 16 hops, 2*4*16 density/hop
    // products and 16*15 hop pairs excluding reversals. Of the latter, 16*3*3
    // move two distinct electrons to two originally vacant orbitals.
    let updates = [calls[1], calls[2]];
    assert_eq!(updates, [16 + 128 + (240 - 144), 144]);
    updates
}

#[test]
fn fsz_measurements_match_native_c_locals_and_ordered_weighted_accumulators() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let fixture = include_str!("../../../tests/fixtures/interall/c_fsz_measurements_linux_gnu.txt");
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let fixture = include_str!("../../../tests/fixtures/interall/c_fsz_measurements.txt");
    let mut lines = fixture.lines().filter(|line| !line.starts_with('#'));
    for case in 0..12 {
        let complex = lines.next().unwrap() == "1";
        let idx = integers(lines.next().unwrap());
        let spins = integers(lines.next().unwrap());
        let cfg = integers(lines.next().unwrap());
        let num = integers(lines.next().unwrap());
        let cnt = integers(lines.next().unwrap());
        let parameters = complexes(lines.next().unwrap());
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.nelec = 2;
        data.modpara.nmp_trans = 2;
        data.i_flg_orbital_general = 1;
        data.complex_flags = vec![i64::from(complex)];
        data.n_qp_trans = 2;
        data.para_qp_trans = vec![Complex64::new(1.0, 0.0), Complex64::new(-0.375, 0.0)];
        data.n_gutzwiller_idx = 1;
        data.gutzwiller_idx = vec![0; 4];
        data.gutzwiller_terms = vec![GutzwillerTerm {
            site: 0,
            value: parameters[0],
            is_complex: false,
        }];
        data.n_jastrow_idx = 1;
        data.jastrow_idx = mvmc_expert_parsers::IndexTable::from_rows(
            (0..4)
                .map(|i| (0..4).map(|j| if i == j { -1 } else { 0 }).collect())
                .collect(),
        );
        data.jastrow_terms = vec![JastrowTerm {
            site1: 0,
            site2: 1,
            value: parameters[1],
            is_complex: false,
        }];
        init_qp_weight(&mut data);
        for s in [Spin::Up, Spin::Down] {
            for t in [Spin::Up, Spin::Down] {
                for i in 0..4 {
                    for j in 0..4 {
                        data.green_one_terms.push(GreenOneTerm {
                            site1: i,
                            spin1: s,
                            site2: j,
                            spin2: t,
                        });
                    }
                }
            }
        }
        for s in [Spin::Up, Spin::Down] {
            for t in [Spin::Up, Spin::Down] {
                for u in [Spin::Up, Spin::Down] {
                    for v in [Spin::Up, Spin::Down] {
                        for i in 0..4 {
                            for j in 0..4 {
                                for k in 0..4 {
                                    for l in 0..4 {
                                        data.green_two_terms.push(GreenTwoTerm {
                                            site1: i,
                                            spin1: s,
                                            site2: j,
                                            spin2: t,
                                            site3: k,
                                            spin3: u,
                                            site4: l,
                                            spin4: v,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for original in [73, 3072] {
            data.green_two_terms.push(data.green_two_terms[original]);
        }
        let [single, double] = active_updates(&data, &num);
        data.green_two_ex_indices = vec![
            (0, 0),
            (19, 35),
            (35, 19),
            (18, 63),
            (63, 0),
            (19, 19),
            (27, 35),
            (0, 0),
        ];
        let mut state = VmcOptimizationState::zeros(4, 2, 2, 0, 2, 1, complex, true);
        // Both modes use the complex FSZ one- and two-electron qp_fill costs.
        let n_qp = state.slater_matrix.pf_m.len();
        assert_eq!(n_qp, 2);
        let parallel_qps = |calls, cost| {
            if threading::inner_parallel_work(n_qp, threading::scaled_cost_ns(idx.len(), cost)) {
                n_qp * calls
            } else {
                0
            }
        };
        let qp_items = n_qp * (single + double);
        let parallel_qp_items =
            parallel_qps(single, 8 * idx.len()) + parallel_qps(double, 16 * idx.len());
        state.phys_quantities = Some(PhysicalQuantities::zeros(64, 8, 4098));
        state
            .slater_matrix
            .slater_elm
            .as_mut_slice()
            .copy_from_slice(&slater_fixture::column_major(complexes(
                lines.next().unwrap(),
            )));
        state
            .slater_matrix
            .pf_m
            .copy_from_slice(&complexes(lines.next().unwrap()));
        let inv = complexes(lines.next().unwrap());
        for qp in 0..2 {
            state.slater_matrix.inv_m.as_mut_slice()[qp * 17..qp * 17 + 16]
                .copy_from_slice(&inv[qp * 16..qp * 16 + 16]);
        }
        let ip = complexes(lines.next().unwrap())[0];
        let weights = scalars(lines.next().unwrap());
        assert_eq!(weights.len(), 3);
        let expected_one = complexes(lines.next().unwrap());
        let expected_direct = complexes(lines.next().unwrap());
        assert_eq!(expected_one.len(), 64);
        assert_eq!(expected_direct.len(), 4098);
        // C's calgrn_fsz consumes the complex shadow in both modes. Poison
        // independent scalar storage to detect accidental real-kernel dispatch.
        state
            .slater_matrix
            .slater_elm_real
            .as_mut_slice()
            .fill(13.0);
        state.slater_matrix.inv_m_real.as_mut_slice().fill(-7.0);
        state.slater_matrix.pf_m_real.fill(19.0);
        let before_matrix = state.slater_matrix.clone();
        let before_configuration = state.electron_config.clone();
        assert_eq!(mvmc_core::get_all_complex_flag(&data).unwrap(), complex);
        for (sample, weight) in weights.into_iter().enumerate() {
            state.energy.wc += Complex64::new(weight, 0.0);
            let expected_weighted_one = complexes(lines.next().unwrap());
            let expected_weighted_direct = complexes(lines.next().unwrap());
            let expected_factored = complexes(lines.next().unwrap());
            let observer = threading::start_observation();
            calculate_green_func_fsz(
                &data, &mut state, weight, ip, &idx, &cfg, &num, &cnt, &spins,
            );
            let observed = observer.finish();
            let p1 = threading::inner_parallel_work(64, threading::green_cost_ns(idx.len(), 1));
            let p2 = threading::inner_parallel_work(4098, threading::green_cost_ns(idx.len(), 2));
            let parallel_items = (if p1 { 64 } else { 0 }) + (if p2 { 4098 } else { 0 });
            assert_eq!(observed.parallel_entry_items, parallel_items);
            assert_eq!(observed.serial_entry_items, 4162 - parallel_items);
            assert_eq!(observed.executed_qp_items, qp_items);
            assert_eq!(observed.parallel_qp_items, parallel_qp_items);
            assert_eq!(observed.serial_qp_items, qp_items - parallel_qp_items);
            assert_eq!(observed.worker_entries, parallel_items + parallel_qp_items);
            let workers = threading::inner_thread_config().threads;
            assert!(observed.worker_ids.iter().all(|&id| id < workers));
            assert_eq!(observed.distinct_workers, observed.worker_ids.len());
            if parallel_items + parallel_qp_items > 0 {
                assert!(observed.distinct_workers > 0);
            } else {
                assert!(observed.worker_ids.is_empty());
            }
            println!("FSZ_NATIVE_ITEMS case={case} sample={sample} configured={workers} one=64 direct=4098 actual={observed:?}");
            assert_eq!(state.slater_matrix, before_matrix);
            assert_eq!(state.electron_config, before_configuration);
            let phys = state.phys_quantities.as_ref().unwrap();
            for (name, actual, expected) in [
                ("local one", &phys.local_cis_ajs, &expected_one),
                (
                    "local direct",
                    &phys.local_cis_ajs_ckt_alt_dc,
                    &expected_direct,
                ),
                ("weighted one", &phys.phys_cis_ajs, &expected_weighted_one),
                (
                    "weighted direct",
                    &phys.phys_cis_ajs_ckt_alt_dc,
                    &expected_weighted_direct,
                ),
                ("factored", &phys.phys_cis_ajs_ckt_alt, &expected_factored),
            ] {
                assert_eq!(actual.len(), expected.len(), "{case} {sample} {name}");
                check_measurements(
                    actual,
                    expected,
                    &format!("case={case} sample={sample} {name}"),
                );
            }
        }
        weight_average_green_func_fsz(&mut state);
        let phys = state.phys_quantities.as_ref().unwrap();
        for (name, actual) in [
            ("normalized one", &phys.phys_cis_ajs),
            ("normalized direct", &phys.phys_cis_ajs_ckt_alt_dc),
            ("normalized factored", &phys.phys_cis_ajs_ckt_alt),
        ] {
            let expected = complexes(lines.next().unwrap());
            assert_eq!(actual.len(), expected.len(), "{case} {name}");
            check_measurements(actual, &expected, &format!("case={case} {name}"));
        }
        assert_eq!(state.slater_matrix, before_matrix);
        assert_eq!(state.electron_config, before_configuration);
    }
    assert!(lines.next().is_none());
}
