//! Four-site complex endpoints with nonzero DH2 and DH4, independently of
//! the device's merged moves and inverse updates.
use super::*;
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
        // Fixed labels carry the permutation sign. The reference plane has
        // unit weight. Conjugate the wave amplitude only, as in C GreenFuncN.
        let p = |i: usize, j: usize| {
            state
                .slater_matrix
                .slater_elm
                .get(0, row[i] as usize, row[j] as usize)
        };
        let pf = p(0, 1) * p(2, 3) - p(0, 2) * p(1, 3) + p(0, 3) * p(1, 2);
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

fn input(fsz: bool) -> (PathBuf, Vec<i32>) {
    let (source, restart, cfg) = if fsz {
        let root = fsz::fixture();
        (
            root.join("namelist_complex_free.def"),
            root.join("initial_complex.dat"),
            fsz::samples(&root.join("expected_complex_free"), true, 64),
        )
    } else {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/lanczos2_809/complex");
        (
            root.join("namelist.def"),
            root.join("zqp_opt.dat"),
            corrected::complex_samples(&root.join("expected")),
        )
    };
    let path = edited_from(&source, "ls-complex-dh", &[]);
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
    fs::write(path.with_file_name("params.dat"), params).unwrap();
    (path, cfg)
}

#[test]
#[ignore = "requires CUDA for complex DH2 and DH4 Lanczos endpoint powers"]
fn lanczos_complex_dh_matches_full_endpoint_recounts() {
    with_runtime(0, |backend| {
        for fsz in [true, false] {
            // Only the labels come from C. Recount on every endpoint after
            // adding the two DH families to the original Hamiltonian.
            let (path, cfg) = input(fsz);
            let walkers = cfg.len() / 4;
            let (mut state, mut measurement) =
                corrected::prepare(backend, &path, "params.dat", walkers, 1)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
            let model = &state.model;
            assert_eq!(
                (model.fsz, model.complex, model.n2, model.n4, model.nq),
                (fsz, true, 1, 1, 1)
            );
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
