//! Replay C 1.5.0 local-spin samples without resampling their spin orientations.
use super::*;
use crate::opt::physcal::projected_tests::upload_saved_samples;

#[test]
#[ignore = "requires CUDA; C spin and Kondo first-step reports"]
fn lanczos_local_replays_c_samples() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/local");
    with_runtime(0, |backend| {
        for (name, nlocal, update) in [("spin", 4, 2), ("kondo", 2, 1)] {
            for mode in ["guided", "corrected"] {
                let dir = root.join(name).join(mode);
                let (state, mut m) =
                    corrected::prepare(backend, &dir.join("namelist.def"), "zqp_opt.dat", 256, 1)?;
                let model = &state.model;
                assert_eq!((model.ns, model.ne, model.nproj), (4, 2, 1));
                assert_eq!(model.data.modpara.nex_update_path, update);
                assert_eq!(
                    model.localspins,
                    (0..4).map(|i| i32::from(i < nlocal)).collect::<Vec<_>>()
                );
                let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
                let ele = saved
                    .lines()
                    .find_map(|line| line.strip_prefix("ele_idx "))
                    .unwrap()
                    .split_whitespace()
                    .map(|s| s.parse::<i32>().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(ele.len(), 256 * 4);
                // Localized sites must remain singly occupied, while itinerant
                // sites on the Kondo lattice can also be empty or doubly occupied.
                for row in ele.as_chunks::<4>().0 {
                    for site in 0..nlocal {
                        assert_eq!(
                            row.iter().filter(|&&x| x == site).count(),
                            1,
                            "{name} {row:?}"
                        );
                    }
                }
                let has_doublon = ele
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|row| row[..2].iter().any(|up| row[2..].contains(up)));
                assert_eq!(has_doublon, name == "kondo");
                upload_saved_samples(backend, &state, &ele);
                corrected::check_saved_counts(backend, &state, &saved);
                let ls = m.lanczos.as_mut().unwrap();
                ls.tile = ls.tile.min(7);
                let before = raw_exec_counters();
                with_raw_exec(backend, "local.replay", |exec| m.observe(exec, &state, 0)).unwrap();
                corrected::resident_only(raw_exec_counters() - before);
                let result = m.result(backend, &state)?;
                corrected::check_result(result, &dir, &dir, mode == "guided");
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn lanczos_local_rejects_invalid_update_paths_before_allocation() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/local");
    for (name, valid, bad) in [("spin", 2, 1), ("spin", 2, 0), ("kondo", 1, 0)] {
        let path = edited_from(
            &root.join(name).join("guided/namelist.def"),
            &format!("ls-local-reject-{name}-{bad}"),
            &[(
                "modpara.def",
                &format!("NExUpdatePath {valid}"),
                &format!("NExUpdatePath {bad}"),
            )],
        );
        let result = Model::prepare_physcal(
            &path,
            &OptConfig::default(),
            Some(&path.with_file_name("zqp_opt.dat")),
        );
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let error = result.err().expect("invalid local-spin update path");
        assert!(error.contains("NExUpdatePath"), "{error}");
    }
}
