//! Project after each complete Hamiltonian or Green action, including cases
//! where the second hop could undo a forbidden first hop.
use super::*;
use crate::opt::{physcal::projected_tests::upload_saved_samples, tests::close};

fn check_sector(model: &Model, ele: &[i32], guided: bool) {
    let paired = model.projected_path == 6;
    let data = &model.data;
    let mut return_path = false;
    for row in ele.chunks_exact(2 * model.ne) {
        let (up, down) = row.split_at(model.ne);
        for site in 0..model.ns as i32 {
            let (u, d) = (up.contains(&site), down.contains(&site));
            assert!(if paired { u == d } else { !(u && d) }, "{row:?}");
        }
        // Select a Pauli-allowed first hop which would leave the sector,
        // then require its reverse in H. In corrected mode also require
        // the first hop in G, so both H² and HG contain this return path.
        return_path |= data.transfer_terms.iter().any(|t| {
            let (same, other) = if t.spin1.as_code() == 0 {
                (up, down)
            } else {
                (down, up)
            };
            same.contains(&(t.site2 as i32))
                && !same.contains(&(t.site1 as i32))
                && (paired || other.contains(&(t.site1 as i32)))
                && t.value.re.abs() > 0.
                && data.transfer_terms.iter().any(|r| {
                    r.site1 == t.site2
                        && r.site2 == t.site1
                        && r.spin1 == t.spin1
                        && r.value.re.abs() > 0.
                })
                && (guided
                    || data
                        .green_one_terms
                        .iter()
                        .any(|g| g.site1 == t.site1 && g.site2 == t.site2 && g.spin1 == t.spin1))
        });
    }
    assert!(return_path, "no forbidden return path in saved C sample");
}

fn observe(
    backend: &mut CudaEngine,
    state: &State,
    m: &mut Measurement,
    ele: &[i32],
) -> Result<PhysCalResult, String> {
    upload_saved_samples(backend, state, ele);
    let ls = m.lanczos.as_mut().unwrap();
    ls.tile = ls.tile.min(7);
    let before = raw_exec_counters();
    with_raw_exec(backend, "sector.replay", |exec| m.observe(exec, state, 0)).unwrap();
    corrected::resident_only(raw_exec_counters() - before);
    m.result(backend, state)
}

#[test]
#[ignore = "requires CUDA; C t-J and paired first-step reports"]
fn lanczos_sector_replays_c_samples() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/sector");
    with_runtime(0, |backend| {
        for path in [4, 5, 6] {
            for mode in ["guided", "corrected"] {
                let guided = mode == "guided";
                let dir = root.join(path.to_string()).join(mode);
                let list = dir.join("namelist.def");
                let (state, mut m) = corrected::prepare(backend, &list, "zqp_opt.dat", 256, 1)?;
                assert_eq!(state.model.projected_path, path);
                assert_eq!(
                    (state.model.ns, state.model.ne),
                    (4, if path == 4 { 1 } else { 2 })
                );
                let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
                let ele = saved
                    .lines()
                    .find_map(|line| line.strip_prefix("ele_idx "))
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse::<i32>().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(ele.len(), 256 * 2 * state.model.ne);
                check_sector(&state.model, &ele, guided);
                let result = observe(backend, &state, &mut m, &ele)?;
                corrected::check_saved_counts(backend, &state, &saved);
                corrected::check_result(result, &dir, &dir, guided);
                if !guided && path != 4 {
                    check_h2_without_hops(backend, &list, &ele, &m)?;
                    // Single-site transfers are always forbidden at full t-J
                    // filling or in the paired sector. Check every raw G, GH,
                    // HG and HGH block before alpha normalization can mix them.
                    let sums = with_raw_exec(backend, "sector.blocks", |exec| {
                        download::<f64>(exec, &m.means, m.output_len)
                    })
                    .unwrap();
                    let offset = m.lanczos_offset + lanczos::OUTPUT;
                    let one = &state.model.data.green_one_terms;
                    for (i, g) in one.iter().enumerate() {
                        if g.site1 != g.site2 {
                            for block in 0..4 {
                                assert!(
                                    sums[offset + block * one.len() + i].abs() <= f64::EPSILON,
                                    "path {path} one {i} block {block}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
    .unwrap();
}

/// Paths 5 (full filling) and 6 exclude every non-diagonal Trans term in
/// this fixture. Removing them must leave each walker's H² ratio unchanged.
fn check_h2_without_hops(
    backend: &mut CudaEngine,
    list: &Path,
    ele: &[i32],
    measured: &Measurement,
) -> Result<(), String> {
    let tmp = edited_from(
        list,
        "sector-no-trans",
        &[("namelist.def", "Trans  trans.def", "")],
    );
    let (state, mut reduced) = corrected::prepare(backend, &tmp, "zqp_opt.dat", 256, 1)?;
    fs::remove_dir_all(tmp.parent().unwrap()).unwrap();
    assert!(state.model.data.transfer_terms.is_empty());
    observe(backend, &state, &mut reduced, ele)?;
    let powers = |backend: &mut CudaEngine, m: &Measurement| {
        with_raw_exec(backend, "sector.powers", |exec| {
            download::<f64>(exec, &m.lanczos.as_ref().unwrap().powers, 2 * 256)
        })
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|h| h[1])
        .collect::<Vec<_>>()
    };
    // The retained products are identical and in the same summation order.
    close(
        "projected H²",
        &powers(backend, measured),
        &powers(backend, &reduced),
        1e-13,
        1e-13,
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA for projected complex normal-orbital H² and corrected Greens"]
fn lanczos_complex_sector_excludes_forbidden_return_hops() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/sector");
    with_runtime(0, |backend| {
        for path in [4, 5, 6] {
            // Keeping all parameters real while switching arithmetic gives
            // an independent C baseline for both projected product kernels.
            let dir = root.join(path.to_string()).join("corrected");
            let list = edited_from(
                &dir.join("namelist.def"),
                "complex-sector",
                &[(
                    "orbitalidx.def",
                    "ComplexType          0",
                    "ComplexType          1",
                )],
            );
            let (state, mut m) = corrected::prepare(backend, &list, "zqp_opt.dat", 256, 1)?;
            fs::remove_dir_all(list.parent().unwrap()).unwrap();
            assert!(state.model.complex && !state.model.fsz && !state.model.repair.enabled);
            assert_eq!(state.model.projected_path, path);
            let saved = fs::read_to_string(dir.join("state.txt")).unwrap();
            let ele: Vec<i32> = saved
                .lines()
                .find_map(|line| line.strip_prefix("ele_idx "))
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            check_sector(&state.model, &ele, false);
            let result = observe(backend, &state, &mut m, &ele)?;
            let greens = result.lanczos.as_ref().unwrap().corrected.as_ref().unwrap();
            assert!(greens.complex);
            for row in [&greens.one, &greens.two, &greens.factored] {
                assert!(row.iter().all(|v| v.im.abs() <= f64::EPSILON));
            }
            corrected::check_result(result, &dir, &dir, false);
        }
        Ok(())
    })
    .unwrap();
}
