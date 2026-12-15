//! Four-site complex endpoints with nonzero DH2 and DH4, independently of
//! the device's merged moves and inverse updates.
use super::*;
use crate::opt::tests::close;
use crate::opt::{
    complex_tests::{complex, Cpu as ComplexCpu},
    fsz_complex_tests::ComplexFszCpu,
};
use mvmc_core::{ExpertModeData, VmcOptimizationState};

fn power(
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
        let weights = &data.qp_weights.as_ref().unwrap().qp_full_weight;
        for (q, &weight) in weights.iter().enumerate() {
            let p = |i: usize, j: usize| {
                state
                    .slater_matrix
                    .slater_elm
                    .get(q, row[i] as usize, row[j] as usize)
            };
            pf += weight * (p(0, 1) * p(2, 3) - p(0, 2) * p(1, 3) + p(0, 3) * p(1, 2));
        }
        let mut counts = vec![0; data.projection_layout().n_proj];
        mvmc_core::sampling::projection::make_proj_cnt(&mut counts, &num, data);
        return pf.conj() * mvmc_core::sampling::log_proj_val(&counts, data).exp();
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
    value
}

fn input(fsz: bool, opttrans: bool) -> (PathBuf, Vec<i32>) {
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
    let tag = format!("ls-complex-dh-{fsz}-{opttrans}");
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
