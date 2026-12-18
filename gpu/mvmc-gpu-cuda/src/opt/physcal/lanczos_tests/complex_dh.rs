//! Four-site complex endpoints with nonzero DH2 and DH4, independently of
//! the device's merged moves and inverse updates.
use super::*;
use crate::opt::tests::close;
use crate::opt::{
    complex_tests::{complex, Cpu as ComplexCpu},
    fsz_complex_tests::ComplexFszCpu,
};
use mvmc_core::{ExpertModeData, VmcOptimizationState};

pub(in crate::opt::physcal) fn power(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    row: [i32; 4],
    order: usize,
) -> Complex64 {
    let mut num = [0_i64; 8];
    for &r in &row {
        num[r as usize] = 1;
    }
    if order == 0 {
        // Fixed labels carry the permutation sign. Sum all sectors before
        // conjugating the wave amplitude as in C GreenFuncN.
        let mut pf = Complex64::default();
        // Every BackFlow endpoint has its own pairing matrix, even when
        // the moved configuration was never visited by the sampler.
        let mut rebuilt;
        let matrix = if data.backflow.is_some() {
            rebuilt = state.slater_matrix.clone();
            mvmc_core::rebuild_backflow(data, &num, &mut rebuilt);
            &rebuilt
        } else {
            &state.slater_matrix
        };
        let weights = &data.qp_weights.as_ref().unwrap().qp_full_weight;
        for (q, &weight) in weights.iter().enumerate() {
            let p = |i: usize, j: usize| matrix.slater_elm.get(q, row[i] as usize, row[j] as usize);
            pf += weight * (p(0, 1) * p(2, 3) - p(0, 2) * p(1, 3) + p(0, 3) * p(1, 2));
        }
        let mut counts = vec![0; data.projection_layout().n_proj];
        mvmc_core::sampling::projection::make_proj_cnt(&mut counts, &num, data);
        let mut psi = pf * mvmc_core::sampling::log_proj_val(&counts, data).exp();
        if data.has_rbm_terms() {
            use mvmc_core::sampling::rbm::{log_rbm_val, RbmConfig};
            psi *= log_rbm_val(&num, &RbmConfig::from(data)).exp();
        }
        return psi.conj();
    }
    let diagonal = mvmc_core::observables::calculate_hamiltonian_diagonal(&num, data);
    let mut value = diagonal * power(data, state, row, order - 1);
    for t in &data.transfer_terms {
        let from = t.site2 as i32 + 4 * i32::from(t.spin2.as_code());
        let to = t.site1 as i32 + 4 * i32::from(t.spin1.as_code());
        let Some(slot) = row.iter().position(|&r| r == from) else {
            continue;
        };
        if from != to && row.contains(&to) {
            continue;
        }
        let mut next = row;
        next[slot] = to;
        value -= t.value * power(data, state, next, order - 1);
    }
    for t in &data.pair_hop_terms {
        let from = t.site2 as i32;
        let to = t.site1 as i32;
        if row.contains(&to) || row.contains(&(to + 4)) {
            continue;
        }
        let Some(up) = row.iter().position(|&r| r == from) else {
            continue;
        };
        let Some(down) = row.iter().position(|&r| r == from + 4) else {
            continue;
        };
        let mut next = row;
        next[up] = to;
        next[down] = to + 4;
        value += t.value * power(data, state, next, order - 1);
    }
    value
}

fn input(fsz: bool, opttrans: bool) -> (PathBuf, Vec<i32>) {
    make_input(fsz, opttrans, 0)
}

fn make_input(fsz: bool, opttrans: bool, mode: i32) -> (PathBuf, Vec<i32>) {
    let (source, restart, cfg) = if fsz {
        let root = fsz::fixture();
        (
            root.join("namelist_complex_free.def"),
            root.join("initial_complex.dat"),
            fsz::samples(&root.join("expected_complex_free"), true, 64),
        )
    } else {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/lanczos2_809")
            .join(if opttrans { "projected" } else { "complex" });
        (
            root.join("namelist.def"),
            root.join("zqp_opt.dat"),
            corrected::complex_samples(&root.join("expected")),
        )
    };
    let tag = format!("ls-complex-dh-{fsz}-{opttrans}-{mode}");
    let path = edited_from(&source, &tag, &[]);
    let mut list = fs::read_to_string(&source).unwrap().replace(
        "../",
        &format!("{}/../", source.parent().unwrap().display()),
    );
    for (key, file) in [("DH2", "dh2.def"), ("DH4", "dh4.def")] {
        let table = fs::read_to_string(corrected::projected_dir(file))
            .unwrap()
            .replace("ComplexType          0", "ComplexType          1");
        fs::write(path.with_file_name(file), table).unwrap();
        list.push_str(&format!("\n{key} {file}\n"));
    }
    if opttrans {
        let table = fs::read_to_string(corrected::projected_dir("opttrans.def"))
            .unwrap()
            .replace("ComplexType 0", "ComplexType 1");
        fs::write(path.with_file_name("opttrans.def"), table).unwrap();
        list.push_str("OptTrans opttrans.def\n");
    }
    fs::write(&path, list).unwrap();
    // The FSZ case has no Gutzwiller term. The normal case has one.
    let text = fs::read_to_string(restart).unwrap();
    let mut words = text.split_whitespace();
    let mut params = words
        .by_ref()
        .take(if fsz { 6 } else { 9 })
        .collect::<Vec<_>>()
        .join(" ");
    for k in 1..=16 {
        let sign = if k % 2 == 0 { -1. } else { 1. };
        params.push_str(&format!(
            "\n{} {} 0",
            sign * f64::from(k * k) / 2048.,
            f64::from(k) / 64.
        ));
    }
    params.push('\n');
    params.push_str(&words.collect::<Vec<_>>().join(" "));
    if opttrans {
        // The restart replaces the three real defaults in opttrans.def.
        params.push_str("\n1 0 0\n-0.21875 0.125 0\n0.3125 -0.25 0\n");
    }
    fs::write(path.with_file_name("params.dat"), params).unwrap();
    (path, cfg)
}

// Add site-dependent complex visible biases and one general hidden field.
// Restart order is Gutzwiller, DH2, DH4, visible, hidden, coupling, Slater.
pub(super) fn rbm_input(mode: i32) -> (PathBuf, Vec<i32>) {
    let (path, cfg) = make_input(false, false, mode);
    let modpara = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&modpara)
        .unwrap()
        .replace("NLanczosStep    2", "NLanczosStep    1")
        .replace("NLanczosMode    1", &format!("NLanczosMode    {mode}"));
    fs::write(modpara, format!("{text}\nNneuronGeneral 1\n")).unwrap();
    let mut list = fs::read_to_string(&path).unwrap();
    let mut params = Vec::new();
    for (name, n) in [("PhysLayer", 8), ("HiddenLayer", 1), ("PhysHidden", 8)] {
        let key = format!("GeneralRBM_{name}");
        list.push_str(&format!("\n{key} {name}.def\n"));
        let mut table = format!("=====\n{key} {n}\nComplexType 1\n=====\n=====\n");
        for i in 0..n {
            let site = i % 4;
            let spin = i / 4;
            match name {
                "HiddenLayer" => table.push_str("0 0\n"),
                "PhysLayer" => table.push_str(&format!("{site} {spin} {i}\n")),
                _ => table.push_str(&format!("{site} {spin} 0 {i}\n")),
            }
        }
        for i in 0..n {
            table.push_str(&format!("{i} 1\n"));
            let k = params.len() as i32 + 1;
            params.push(format!(
                "{} {} 0",
                f64::from(k % 5 - 2) / 32.,
                f64::from(k * k % 11 - 5) / 32.
            ));
        }
        fs::write(path.with_file_name(format!("{name}.def")), table).unwrap();
    }
    fs::write(&path, list).unwrap();
    let restart = path.with_file_name("params.dat");
    let text = fs::read_to_string(&restart).unwrap();
    let mut words = text.split_whitespace();
    let prefix = words
        .by_ref()
        .take(9 + 16 * 3)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(
        restart,
        format!(
            "{prefix} {} {}\n",
            params.join(" "),
            words.collect::<Vec<_>>().join(" ")
        ),
    )
    .unwrap();
    (path, cfg)
}

#[test]
#[ignore = "requires CUDA for complex DH2 and DH4 Lanczos endpoint powers"]
fn lanczos_complex_dh_matches_full_endpoint_recounts() {
    check_endpoints(&[(true, false), (false, false)]);
}

#[test]
#[ignore = "requires CUDA for complex OptTrans with four fixed planes per sector"]
fn lanczos_complex_opttrans_matches_full_endpoint_recounts() {
    // The third sector maps the two doublons of sample 28 onto sites 0
    // and 1 in plane 10. The corresponding 2×2 pairing block is singular
    // to working precision, even though the full weighted sum is finite.
    // The inverse-based H² ratio alone loses order-one accuracy here.
    check_endpoints(&[(false, true)]);
}

#[test]
fn lanczos_fsz_rejects_opttrans_before_allocation() {
    let (path, _) = input(true, true);
    let error = Model::prepare_physcal(&path, &OptConfig::default(), None)
        .err()
        .expect("C 1.5.0 excludes OptTrans from FSZ Lanczos");
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!(error, "FSZ Lanczos excludes OptTrans (-o)");
}

fn check_endpoints(cases: &[(bool, bool)]) {
    with_runtime(0, |backend| {
        for &(fsz, opttrans) in cases {
            // Only the labels come from C. Recount on every endpoint after
            // adding the two DH families to the original Hamiltonian.
            let (path, cfg) = input(fsz, opttrans);
            let walkers = cfg.len() / 4;
            let (mut state, mut measurement) =
                corrected::prepare(backend, &path, "params.dat", walkers, 1)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
            let model = &state.model;
            assert_eq!(
                (model.fsz, model.complex, model.n2, model.n4),
                (fsz, true, 1, 1)
            );
            if opttrans {
                assert_eq!((model.nopt, model.nq), (3, 12));
                close(
                    "complex OptTrans restart",
                    &model.parameters[2 * (model.np - model.nopt)..],
                    &[1., 0., -0.21875, 0.125, 0.3125, -0.25],
                    0.,
                    f64::EPSILON,
                );
            } else {
                assert_eq!((model.nopt, model.nq), (0, 1));
            }
            let (data, cpu) = if fsz {
                let cpu = ComplexFszCpu::new(model, &model.parameters);
                (cpu.data, cpu.state)
            } else {
                let cpu = ComplexCpu::new(model, &model.parameters);
                (cpu.data, cpu.state)
            };
            let order = if fsz { 2 } else { 3 };
            measurement.lanczos.as_mut().unwrap().tile = 113;
            fsz_reject::replay(backend, &state, &measurement, &cfg);
            state.resident.check_status(backend)?;
            if opttrans {
                let usable = with_raw_exec(backend, "ls.opttrans.ratio_planes", |exec| {
                    download::<i32>(
                        exec,
                        state.buffers.ratio_planes.as_ref().unwrap(),
                        walkers * model.nq,
                    )
                })
                .unwrap();
                // Require the endpoint fallback on sample 28, irrespective
                // of how factorization classified its near-zero pivot.
                assert!(usable[28 * model.nq..29 * model.nq].contains(&0));
                assert!(usable.chunks_exact(model.nq).any(|row| !row.contains(&0)));
            }
            let powers = complex(
                &with_raw_exec(backend, "ls.dh.powers", |exec| {
                    download::<f64>(
                        exec,
                        &measurement.lanczos.as_ref().unwrap().powers,
                        2 * walkers * order,
                    )
                })
                .unwrap(),
            );
            for (w, &row) in cfg.as_chunks::<4>().0.iter().enumerate() {
                let mut rs = row;
                if !fsz {
                    rs[2] += 4;
                    rs[3] += 4;
                }
                let norm = power(&data, &cpu, rs, 0);
                for k in 1..=order {
                    let expected = power(&data, &cpu, rs, k) / norm;
                    let got = powers[(k - 1) * walkers + w];
                    // Same four-site endpoint bound as the spin and FSZ tests.
                    assert!(
                        (got - expected).norm() <= 2e-11 * expected.norm().max(1.),
                        "fsz={fsz} walker {w} {rs:?} H^{k}: {got} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA for complex first-step RBM with pair hopping"]
fn lanczos_complex_rbm_matches_rebuilt_pair_endpoints() {
    let (path, cfg) = rbm_input(1);
    // C calHCACA1 passes the old hidden fields to the moved Hamiltonian.
    // Rebuild at each endpoint instead, including both electrons of a pair.
    let list = fs::read_to_string(&path).unwrap();
    fs::write(&path, format!("{list}\nPairHop pairhop.def\n")).unwrap();
    fs::write(
        path.with_file_name("pairhop.def"),
        "=====\nNPairHopp 2\n=====\n=====\n=====\n0 1 0.375\n2 3 -0.625\n",
    )
    .unwrap();
    with_runtime(0, |backend| {
        let walkers = cfg.len() / 4;
        let (mut state, mut m) = corrected::prepare(backend, &path, "params.dat", walkers, 1)?;
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let model = &state.model;
        assert_eq!((model.nrbm, model.nneuron), (17, 1));
        let cpu = ComplexCpu::new(model, &model.parameters);
        assert_eq!(cpu.data.pair_hop_terms.len(), 4);
        m.lanczos.as_mut().unwrap().tile = 113;
        fsz_reject::replay(backend, &state, &m, &cfg);
        state.resident.check_status(backend)?;
        let (raw, means) = with_raw_exec(backend, "ls.rbm.powers", |exec| {
            Ok((
                download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 4 * walkers)?,
                download::<f64>(exec, &m.means, m.output_len)?,
            ))
        })
        .unwrap();
        let powers = complex(&raw);
        let mut cubic = 0.;
        let mut pair_changed = false;
        let mut no_pair = cpu.data.clone();
        no_pair.pair_hop_terms.clear();
        for (w, &[a, b, c, d]) in cfg.as_chunks::<4>().0.iter().enumerate() {
            let row = [a, b, c + 4, d + 4];
            let h = |order| power(&cpu.data, &cpu.state, row, order);
            let norm = h(0);
            let (h1, h2) = (h(1) / norm, h(2) / norm);
            pair_changed |= (h1 - power(&no_pair, &cpu.state, row, 1) / norm).norm() > 1e-4;
            for (got, expected) in [(powers[w], h1), (powers[w + walkers], h2)] {
                // Same bound as the four-electron full endpoint tests above.
                assert!(
                    (got - expected).norm() <= 2e-11 * expected.norm().max(1.),
                    "walker {w}: {got} vs {expected}"
                );
            }
            // First-step QQQQ[7] is the sum of Re(conj(H) H²).
            cubic += (h1.conj() * h2).re;
        }
        assert!(pair_changed);
        close(
            "RBM cubic moment",
            &means[m.lanczos_offset + 7..][..1],
            &[cubic],
            2e-11,
            2e-11,
        );
        Ok(())
    })
    .unwrap();
}

#[test]
fn lanczos_complex_rbm_excludes_second_step_and_guide() {
    let (path, _) = rbm_input(1);
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    for (input, message) in [
        (
            text.replace("NLanczosStep    1", "NLanczosStep    2"),
            "NLanczosStep=2 does not support RBM",
        ),
        (
            format!("{text}\nDLanczosGuideEps 0.125\n"),
            "DLanczosGuideEps > 0 requires real normal orbitals without RBM",
        ),
    ] {
        fs::write(&file, input).unwrap();
        let error = Model::prepare_physcal(
            &path,
            &OptConfig::default(),
            Some(&path.with_file_name("params.dat")),
        )
        .err()
        .expect("invalid RBM combination");
        assert_eq!(error, message);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for live complex RBM Lanczos sampling"]
fn lanczos_complex_rbm_keeps_twenty_windows_resident() {
    let (path, _) = rbm_input(1);
    with_runtime(0, |backend| {
        let run = |backend: &mut CudaEngine| {
            let (mut state, mut m) = corrected::prepare(backend, &path, "params.dat", 32, 20)?;
            let before = raw_exec_counters();
            m.run(backend, &mut state)?;
            corrected::resident_only(raw_exec_counters() - before);
            let result = m.result(backend, &state)?.lanczos.unwrap();
            assert_eq!(result.support.sample_count, 640);
            Ok::<_, String>((state.resident.snapshot(backend)?.ele, result.moments))
        };
        let (ele, moments) = run(backend)?;
        let (again, repeated) = run(backend)?;
        assert_eq!(ele, again);
        close("RBM resident moments", &moments, &repeated, 1e-13, 1e-13);
        Ok(())
    })
    .unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for BackFlow and DH2/DH4 Lanczos endpoint powers"]
fn lanczos_backflow_dh_matches_full_endpoint_recounts() {
    let root = fsz::fixture().with_file_name("backflow_dh_1117");
    with_runtime(0, |backend| {
        for family in ["normal", "general"] {
            for kind in ["real", "complex"] {
                let case = format!("{family}_{kind}");
                let path = root.join(format!("{case}_ls.def"));
                let restart = format!("{case}.dat");
                // Only the labels come from the unprojected C sample sets.
                let general = family == "general";
                let cfg = if general {
                    let dir = root
                        .with_file_name("backflow_fsz_809")
                        .join(format!("expected_{kind}_fixed"));
                    fsz::samples(&dir, false, 64)
                } else {
                    bf_normal::fixture(kind == "complex").3
                };
                let (mut state, mut m) = corrected::prepare(backend, &path, &restart, 64, 1)?;
                let model = &state.model;
                assert!(model.data.backflow.is_some());
                assert_eq!(model.fsz, general);
                assert_eq!((model.n2, model.n4, model.nproj), (1, 1, 16));
                assert_eq!(
                    mvmc_core::get_all_complex_flag(&model.data)?,
                    kind == "complex"
                );
                let (data, cpu) = if general {
                    let cpu = ComplexFszCpu::new(model, &model.parameters);
                    (cpu.data, cpu.state)
                } else {
                    let cpu = ComplexCpu::new(model, &model.parameters);
                    (cpu.data, cpu.state)
                };
                m.lanczos.as_mut().unwrap().tile = 13;
                fsz_reject::replay(backend, &state, &m, &cfg);
                state.resident.check_status(backend)?;
                let powers = complex(
                    &with_raw_exec(backend, "ls.bf.dh.powers", |exec| {
                        download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 2 * 64 * 2)
                    })
                    .unwrap(),
                );
                for (w, &row) in cfg.as_chunks::<4>().0.iter().enumerate() {
                    let mut rs = row;
                    if !general {
                        rs[2] += 4;
                        rs[3] += 4;
                    }
                    let norm = power(&data, &cpu, rs, 0);
                    for k in 1..=2 {
                        let expected = power(&data, &cpu, rs, k) / norm;
                        let got = powers[(k - 1) * 64 + w];
                        // Same four-site bound as the complex DH endpoint test.
                        assert!(
                            (got - expected).norm() <= 2e-11 * expected.norm().max(1.),
                            "{case} walker {w} {rs:?} H^{k}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
        Ok(())
    })
    .unwrap();
}
