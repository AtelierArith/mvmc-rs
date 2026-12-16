//! C lslocgrn_bf.c distinguishes a legacy nodal product from unconditional
//! canonical rebuilds, even when the final two-hop configuration is identical.
use super::*;
use crate::opt::tests::close;

#[test]
#[ignore = "requires CUDA for BackFlow candidate status"]
fn lanczos_backflow_nodes_and_canonical_rebuilds() {
    let root = fsz::fixture().with_file_name("backflow_805").join("inputs");
    const TWO_PLANES: &str = "===\nNQPTrans 2\n===\n===\n===\n0 1 0\n1 1 0\n\
        0 0 0 1\n0 1 1 1\n0 2 2 1\n0 3 3 1\n1 0 1 1\n1 1 2 1\n1 2 3 1\n1 3 0 1\n";
    with_runtime(0, |backend| {
        for (planes, cancel) in [(1, false), (2, false), (2, true)] {
            let path = edited_from(
                &root.join("namelist_ls.def"),
                "bf-nodes",
                &[
                    (
                        "modpara_ls.def",
                        "NMPTrans       1",
                        &format!("NMPTrans       {planes}"),
                    ),
                    ("namelist_ls.def", "CoulombIntra coulombintra.def", ""),
                ],
            )
            .with_file_name("namelist_ls.def");
            fs::write(
                path.with_file_name("trans.def"),
                "===\nNTransfer 2\n===\n===\n===\n2 0 1 0 1 0\n1 0 2 0 1 0\n",
            )
            .unwrap();
            if planes == 2 {
                fs::write(path.with_file_name("qptransidx.def"), TWO_PLANES).unwrap();
            }
            let (state, m) = corrected::prepare(backend, &path, "init.dat", 1, 1)?;
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
            assert_eq!(state.model.nq, planes);
            let offset = state.model.data.slater_offset();
            // Unit diagonal pairing and eta=1. The base has two doublons.
            // The first hop 1 -> 2 breaks a pair. With off-diagonal
            // entries +1 and -1 the two invertible candidate planes cancel.
            let mut params = vec![0.; state.model.parameters.len()];
            params[0] = 1.;
            for k in 0..4 {
                params[2 * (offset + 5 * k)] = 1.;
            }
            if cancel {
                params[2 * (offset + 9)] = 1.;
                params[2 * (offset + 14)] = -1.;
            }
            with_raw_exec(backend, "bf.nodes.params", |exec| {
                // SAFETY: full interleaved parameter table.
                unsafe { exec.upload(exec.ptr(&state.buffers.parameters)?, &params) }
            })
            .unwrap();
            fsz_reject::replay(backend, &state, &m, &[0, 1, 0, 1]);
            let sums = with_raw_exec(backend, "bf.nodes.sums", |exec| {
                download::<f64>(exec, &m.means, m.output_len)
            })
            .unwrap();
            let out = &sums[m.lanczos_offset..];
            let stats = &out[lanczos::OUTPUT..];
            if planes == 1 {
                // At the node only the inverse hop contributes, with unit ratio.
                close(
                    "legacy node",
                    &[stats[0], stats[1], out[3], out[10]],
                    &[1., 0., 0., 1.],
                    1e-14,
                    1e-14,
                );
            } else {
                close(
                    "canonical rejection",
                    &stats[..4],
                    &[1., 1., 0., if cancel { 0. } else { 1. }],
                    0.,
                    0.,
                );
                let mut summary = None;
                let error = m
                    .result_with_diagnostics(
                        backend,
                        &state,
                        |_, _, _| panic!("invalid bin reported support"),
                        |d| summary = Some(d),
                        |_| panic!("unexpected alpha failure"),
                    )
                    .unwrap_err();
                let DriftReport::Backflow(drift) = summary.unwrap() else {
                    panic!("expected BackFlow drift")
                };
                assert_eq!((drift.samples, drift.nonfinite), (1, 0));
                assert_eq!(
                    (drift.rebuild_rejects, drift.nonfinite_rejects),
                    if cancel { (0, 1) } else { (1, 0) }
                );
                assert!(error.contains("BackFlow Lanczos rejected 1/1"), "{error}");
            }
        }
        Ok(())
    })
    .unwrap();
}
