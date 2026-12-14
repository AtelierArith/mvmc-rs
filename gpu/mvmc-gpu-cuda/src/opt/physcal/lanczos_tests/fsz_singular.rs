//! C 1.5.0 lslocgrn_fsz.c decides whether to rebuild before applying ProjRatio.
use super::*;
use crate::opt::{physcal::projected_tests::upload_saved_samples, tests::close};

fn input_path() -> PathBuf {
    let root = fsz::fixture();
    let path = edited_from(
        &root.join("namelist_real_fixed.def"),
        "fsz-singular",
        &[
            ("modpara_fixed.def", "Ncond          4", "Ncond          2"),
            ("modpara_fixed.def", "NMPTrans       1", "NMPTrans       2"),
        ],
    );
    for file in ["locspn.def", "orbital_real.def"] {
        fs::copy(
            root.join("../backflow_fsz_809").join(file),
            path.with_file_name(file),
        )
        .unwrap();
    }
    fs::copy(
        root.join("../guide_809/gutzwilleridx.def"),
        path.with_file_name("gutzwilleridx.def"),
    )
    .unwrap();
    fs::write(
        &path,
        "ModPara modpara_fixed.def\nLocSpin locspn.def\nTrans trans.def\n\
        OrbitalGeneral orbital_real.def\nTransSym qptransidx.def\nGutzwiller gutzwilleridx.def\n",
    )
    .unwrap();
    fs::write(
        path.with_file_name("trans.def"),
        "===\nNTransfer 2\n===\n===\n===\n1 0 0 0 1 0\n0 0 1 0 1 0\n",
    )
    .unwrap();
    fs::write(
        path.with_file_name("qptransidx.def"),
        "===\nNQPTrans 2\n===\n===\n===\n0 1 0\n1 1 0\n\
        0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n\
        1 0 1 1\n1 1 2 1\n1 2 3 1\n1 3 0 1\n",
    )
    .unwrap();
    path
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_fsz_rejects_singular_rebuild_but_keeps_nodal_return_hop() {
    with_runtime(0, |backend| {
        let path = input_path();
        // With one electron of each spin, each plane's Pfaffian is just
        // its up-down matrix entry. Both initial entries are equal. The
        // 0 -> 1 up-spin hop selects orbital 9 (1,0) and its translate
        // 15 (2,1). The only second hop returns to the original state.
        for (a, b, reject) in [
            (0., 1., true),
            (1., 0., true),
            (0., 0., false),
            (1., -1., false),
            // |Pf'/Pf|=5e-13 but removing the doublon multiplies it by e.
            (0., 1e-12, false),
            // A small but nonzero plane remains invertible.
            (1e-14, 1., false),
        ] {
            let mut parameters = String::from("0 0 0\n0 0 0\n-1 0 0\n");
            for i in 0..28 {
                let value = match i {
                    9 => a,
                    15 => b,
                    _ => 1.,
                };
                parameters.push_str(&format!("{value} 0 0\n"));
            }
            fs::write(path.with_file_name("initial_real.dat"), parameters).unwrap();
            let (state, m) = corrected::prepare(backend, &path, "initial_real.dat", 1, 1)?;
            assert_eq!((state.model.ne, state.model.nq), (1, 2));
            upload_saved_samples(backend, &state, &[0, 4]);
            with_raw_exec(backend, "fsz.singular.observe", |exec| {
                m.observe(exec, &state, 0)
            })
            .unwrap();
            let (powers, means) = with_raw_exec(backend, "fsz.singular.check", |exec| {
                Ok((
                    download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 2)?,
                    download::<f64>(exec, &m.means, m.output_len)?,
                ))
            })
            .unwrap();
            let stats = m.lanczos_offset + lanczos::OUTPUT;
            if reject {
                let error = m.result(backend, &state).unwrap_err();
                assert!(
                    error.contains("FSZ Lanczos rejected 1/1 samples (>1%)"),
                    "{a}, {b}: {error}"
                );
                // C diagnostic order: checked, rejected, first ordinal, rebuild failure.
                close(
                    "rebuild rejection",
                    &means[stats..stats + 4],
                    &[1., 1., 0., 1.],
                    0.,
                    0.,
                );
                // The same singular plane in the base configuration is
                // skipped before checking. Its other plane is nonzero.
                upload_saved_samples(backend, &state, &[1, 4]);
                with_raw_exec(backend, "fsz.singular.base", |exec| {
                    m.observe(exec, &state, 0)
                })
                .unwrap();
                let error = m
                    .result_with_report(backend, &state, |_, _, _| {
                        panic!("empty bin emitted a support report")
                    })
                    .unwrap_err();
                assert!(
                    error.contains("FSZ Lanczos checked zero samples"),
                    "{error}"
                );
                continue;
            }
            close(
                "checked/rejected",
                &means[stats..stats + 2],
                &[1., 0.],
                0.,
                0.,
            );
            // A two-plane sum, one exponential and the return hop.
            close(
                "H and H²",
                &powers,
                &[-0.5 * (a + b) * std::f64::consts::E, 1.],
                2e-15,
                2e-15,
            );
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        Ok(())
    })
    .unwrap();
}
