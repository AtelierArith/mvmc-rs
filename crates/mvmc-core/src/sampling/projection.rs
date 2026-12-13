//! Phase 4.3.1 — projection bookkeeping helpers.
//!
//! Port targets in `MVMCOptimizers.jl/src/vmc_sampling.jl`:
//! `init_loc_spn!`, `make_proj_cnt!`, `update_proj_cnt!`,
//! `log_proj_val`, `log_proj_ratio`, `update_ele_config!`,
//! `revert_ele_config!`.
//!
//! These are pure combinatorial helpers — no RNG, no Pfaffian, no
//! BLAS. They keep the per-walker projection counters in sync with the
//! electron configuration so the sampler's Metropolis ratio can fall
//! back on cheap incremental updates instead of recomputing
//! `MakeProjCnt` after every move.

#![allow(clippy::too_many_arguments)]

use mvmc_expert_parsers::{ExpertModeData, ProjectionLayout};

/// Source DH tails are rebuilt after the incremental Gutzwiller/Jastrow work.
/// Repeated neighbors contribute repeatedly, and self-neighbors are retained.
fn recompute_dh_counts(
    proj_cnt: &mut [i64],
    ele_num: &[i64],
    data: &ExpertModeData,
    layout: ProjectionLayout,
) {
    if layout.n_dh2 == 0 && layout.n_dh4 == 0 {
        return;
    }
    let stop = layout.n_proj.min(proj_cnt.len());
    if layout.dh2_offset < stop {
        proj_cnt[layout.dh2_offset..stop].fill(0);
    }
    let n_site = data.modpara.nsite as usize;
    // C `projection.c:111,137` `omp parallel for` over the DH definitions `xn`: each
    // definition owns disjoint counters. The pooled path computes every definition's
    // incremented slots concurrently and applies the +1 increments serially in
    // definition order, which equals the serial counters exactly (integer adds). The
    // serial loops below are the default path and are unchanged.
    let definitions = data
        .doublon_holon_2site_indices
        .len()
        .max(data.doublon_holon_4site_indices.len());
    if crate::threading::inner_parallel_work(definitions, 8 * n_site) {
        let two = crate::threading::collect_terms(
            data.doublon_holon_2site_indices.len(),
            8 * n_site,
            || (),
            |_, definition| {
                dh_slots(
                    &data.doublon_holon_2site_indices[definition].neighbors,
                    ele_num,
                    n_site,
                    layout.dh2_offset + definition,
                    layout.n_dh2,
                )
            },
        );
        let four = crate::threading::collect_terms(
            data.doublon_holon_4site_indices.len(),
            8 * n_site,
            || (),
            |_, definition| {
                dh_slots(
                    &data.doublon_holon_4site_indices[definition].neighbors,
                    ele_num,
                    n_site,
                    layout.dh4_offset + definition,
                    layout.n_dh4,
                )
            },
        );
        for touched in two.into_iter().chain(four).flatten().flatten() {
            if touched < proj_cnt.len() {
                proj_cnt[touched] += 1;
            }
        }
        return;
    }
    for (definition, table) in data.doublon_holon_2site_indices.iter().enumerate() {
        for site in 0..n_site {
            let occupation = ele_num[site] + ele_num[n_site + site];
            if occupation == 1 {
                continue;
            }
            let class = occupation / 2;
            let wanted = if class == 0 { 1 } else { 0 };
            let opposite = table.neighbors[site]
                .iter()
                .filter(|&&neighbor| {
                    let neighbor = neighbor as usize;
                    ele_num[neighbor] == wanted && ele_num[n_site + neighbor] == wanted
                })
                .count();
            let index =
                layout.dh2_offset + definition + (class as usize + 2 * opposite) * layout.n_dh2;
            if index < proj_cnt.len() {
                proj_cnt[index] += 1;
            }
        }
    }
    for (definition, table) in data.doublon_holon_4site_indices.iter().enumerate() {
        for site in 0..n_site {
            let occupation = ele_num[site] + ele_num[n_site + site];
            if occupation == 1 {
                continue;
            }
            let class = occupation / 2;
            let wanted = if class == 0 { 1 } else { 0 };
            let opposite = table.neighbors[site]
                .iter()
                .filter(|&&neighbor| {
                    let neighbor = neighbor as usize;
                    ele_num[neighbor] == wanted && ele_num[n_site + neighbor] == wanted
                })
                .count();
            let index =
                layout.dh4_offset + definition + (class as usize + 2 * opposite) * layout.n_dh4;
            if index < proj_cnt.len() {
                proj_cnt[index] += 1;
            }
        }
    }
}

/// Counter slots incremented by one DH definition, in site order.
fn dh_slots<const K: usize>(
    neighbors: &[[i64; K]],
    ele_num: &[i64],
    n_site: usize,
    base: usize,
    stride: usize,
) -> Vec<usize> {
    let mut touched = Vec::new();
    for site in 0..n_site {
        let occupation = ele_num[site] + ele_num[n_site + site];
        if occupation == 1 {
            continue;
        }
        let class = occupation / 2;
        let wanted = if class == 0 { 1 } else { 0 };
        let opposite = neighbors[site]
            .iter()
            .filter(|&&neighbor| {
                let neighbor = neighbor as usize;
                ele_num[neighbor] == wanted && ele_num[n_site + neighbor] == wanted
            })
            .count();
        touched.push(base + (class as usize + 2 * opposite) * stride);
    }
    touched
}

/// Initialise `loc_spn[ri] = 1` for sites flagged as local-spin in
/// `data.locspin_terms` (mirrors `init_loc_spn!`).
///
/// Expert files require binary flags. Programmatically constructed terms
/// select a local spin only when `spin_value == 1`, as in C placement.
pub fn init_loc_spn(loc_spn: &mut [i64], data: &ExpertModeData) {
    for slot in loc_spn.iter_mut() {
        *slot = 0;
    }
    for term in &data.locspin_terms {
        if term.spin_value == 1 && term.site >= 0 && (term.site as usize) < loc_spn.len() {
            loc_spn[term.site as usize] = 1;
        }
    }
}

/// Recompute the projection counters from scratch given the current
/// electron-number array (`ele_num`).
///
/// Layout (mirrors upstream):
/// * `proj_cnt` is indexed by the projection-parameter index, with the
///   Gutzwiller block first (`n_gutzwiller_idx` slots) followed by the
///   Jastrow and SpinJastrow blocks, then six components per DH2 table and ten per DH4 table.
/// * `ele_num` has length `2 * n_site`: `[ele_num[0..n_site]]` is the
///   up-spin occupancy and `[ele_num[n_site..2*n_site]]` is down.
pub fn make_proj_cnt(proj_cnt: &mut [i64], ele_num: &[i64], data: &ExpertModeData) {
    let n_site = data.modpara.nsite as usize;
    let n_proj = proj_cnt.len();
    let layout = data.projection_layout();
    let n_gutz = layout.n_gutzwiller;
    let n_jast = layout.n_jastrow;
    let gutz_idx = data.gutzwiller_idx.as_slice();
    let jastrow_idx = &data.jastrow_idx;

    for slot in proj_cnt.iter_mut() {
        *slot = 0;
    }
    if n_site == 0 || ele_num.len() < 2 * n_site {
        return;
    }
    let (n0, n1) = ele_num.split_at(n_site);
    let n1 = &n1[..n_site];

    // Gutzwiller block.
    if n_gutz > 0 {
        if !gutz_idx.is_empty() {
            for ri in 0..n_site {
                if ri >= gutz_idx.len() {
                    continue;
                }
                let idx = gutz_idx[ri];
                if idx >= 0 && (idx as usize) < n_proj {
                    proj_cnt[idx as usize] += n0[ri] * n1[ri];
                }
            }
        } else {
            for ri in 0..n_site {
                proj_cnt[0] += n0[ri] * n1[ri];
            }
        }
    }

    // Jastrow block. `JastrowIdx[ri, rj]` is the 0-based parameter
    // slot (matches `jastrow_idx_matrix` in upstream).
    let offset = n_gutz;
    if n_jast > 0 && !jastrow_idx.is_empty() {
        for ri in 0..n_site {
            let xi = n0[ri] + n1[ri] - 1;
            if xi == 0 {
                continue;
            }
            for rj in (ri + 1)..n_site {
                if ri >= jastrow_idx.len() || rj >= jastrow_idx[ri].len() {
                    continue;
                }
                let idx = jastrow_idx[ri][rj];
                if idx < 0 {
                    continue;
                }
                let xj = n0[rj] + n1[rj] - 1;
                let proj_idx = offset + idx as usize;
                if proj_idx < n_proj {
                    proj_cnt[proj_idx] += xi * xj;
                }
            }
        }
    } else if !data.jastrow_terms.is_empty() {
        let proj_idx = offset;
        if proj_idx < n_proj {
            for term in &data.jastrow_terms {
                let ri = term.site1;
                let rj = term.site2;
                if ri < 0 || rj < 0 {
                    continue;
                }
                let ri = ri as usize;
                let rj = rj as usize;
                if ri >= n_site || rj >= n_site {
                    continue;
                }
                let xi = n0[ri] + n1[ri] - 1;
                if xi == 0 {
                    continue;
                }
                let xj = n0[rj] + n1[rj] - 1;
                proj_cnt[proj_idx] += xi * xj;
            }
        }
    }
    if layout.n_spinjastrow != 0 && !data.spinjastrow_idx.is_empty() {
        for ri in 0..n_site {
            let mi = n0[ri] - n1[ri];
            if mi == 0 {
                continue;
            }
            for rj in (ri + 1)..n_site {
                let Some(&class) = data.spinjastrow_idx.get(ri + n_site * rj) else {
                    continue;
                };
                if let Some(class) = usize::try_from(class)
                    .ok()
                    .filter(|&i| i < layout.n_spinjastrow)
                {
                    if let Some(count) = proj_cnt.get_mut(layout.spinjastrow_offset + class) {
                        *count += mi * (n0[rj] - n1[rj]);
                    }
                }
            }
        }
    }
    recompute_dh_counts(proj_cnt, ele_num, data, layout);
}

/// Incrementally update the projection counters after a single-spin
/// hop from site `ri` to site `rj`. `proj_cnt_new` and `proj_cnt_old`
/// may alias; when they do not, the old counter block is copied across
/// first.
///
/// **Call ordering**: this function expects the **post-hop**
/// occupancy in `ele_num`, matching the upstream C call order
/// (`vmcmake.c:173-174`):
///
/// ```text
/// updateEleConfig(mi, ri, rj, s, ele_idx, ele_cfg, ele_num);  // updates ele_num
/// UpdateProjCnt(ri, rj, s, proj_cnt_new, proj_cnt_old, ele_num);
/// ```
pub fn update_proj_cnt(
    ri: i64,
    rj: i64,
    spin: u8,
    proj_cnt_new: &mut [i64],
    proj_cnt_old: &[i64],
    ele_num: &[i64],
    data: &ExpertModeData,
) {
    update_proj_cnt_fsz(
        ri,
        rj,
        spin,
        spin,
        proj_cnt_new,
        proj_cnt_old,
        ele_num,
        data,
    );
}

/// Incremental projection update for a spin-changing or spin-conserving move.
/// Occupancies describe the configuration after the move.
pub fn update_proj_cnt_fsz(
    ri: i64,
    rj: i64,
    spin: u8,
    spin_to: u8,
    proj_cnt_new: &mut [i64],
    proj_cnt_old: &[i64],
    ele_num: &[i64],
    data: &ExpertModeData,
) {
    let n_site = data.modpara.nsite as usize;
    let n_proj = proj_cnt_new.len();
    let layout = data.projection_layout();
    let n_gutz = layout.n_gutzwiller;
    let gutz_idx = data.gutzwiller_idx.as_slice();
    let jastrow_idx = &data.jastrow_idx;

    if !std::ptr::eq(proj_cnt_new.as_ptr(), proj_cnt_old.as_ptr()) {
        let n = proj_cnt_new.len().min(proj_cnt_old.len());
        proj_cnt_new[..n].copy_from_slice(&proj_cnt_old[..n]);
    }
    if n_site == 0 || ele_num.len() < 2 * n_site {
        return;
    }
    let (n0, n1) = ele_num.split_at(n_site);
    let n1 = &n1[..n_site];

    let ri = ri as usize;
    let rj = rj as usize;
    if ri >= n_site || rj >= n_site {
        return;
    }

    if layout.n_spinjastrow != 0 {
        // A moved spin changes m_i = up_i - down_i by ds at departure
        // and dt at arrival. Use the post-move magnetizations, as C does.
        let ds = 2 * i64::from(spin) - 1;
        let dt = 1 - 2 * i64::from(spin_to);
        let m = |site| n0[site] - n1[site];
        let mut add_pair = |a: usize, b: usize, increment| {
            if let Some(&class) = data.spinjastrow_idx.get(a.min(b) + n_site * a.max(b)) {
                if let Some(class) = usize::try_from(class)
                    .ok()
                    .filter(|&i| i < layout.n_spinjastrow)
                {
                    if let Some(count) = proj_cnt_new.get_mut(layout.spinjastrow_offset + class) {
                        *count += increment;
                    }
                }
            }
        };
        if ri == rj {
            for rk in 0..n_site {
                if rk != ri {
                    add_pair(ri, rk, (ds + dt) * m(rk));
                }
            }
        } else {
            add_pair(ri, rj, ds * m(rj) + dt * m(ri) - ds * dt);
            for rk in 0..n_site {
                if rk != ri && rk != rj {
                    add_pair(ri, rk, ds * m(rk));
                    add_pair(rj, rk, dt * m(rk));
                }
            }
        }
    }
    if ri == rj {
        return;
    }

    // Gutzwiller block.
    if n_gutz > 0 {
        if !gutz_idx.is_empty() && ri < gutz_idx.len() && rj < gutz_idx.len() {
            let idx_ri = gutz_idx[ri];
            let idx_rj = gutz_idx[rj];
            if idx_ri >= 0 && (idx_ri as usize) < n_proj {
                proj_cnt_new[idx_ri as usize] -= n0[ri] + n1[ri];
            }
            if idx_rj >= 0 && (idx_rj as usize) < n_proj {
                proj_cnt_new[idx_rj as usize] += n0[rj] * n1[rj];
            }
        } else {
            proj_cnt_new[0] -= n0[ri] + n1[ri];
            proj_cnt_new[0] += n0[rj] * n1[rj];
        }
    }

    // C keeps directional mappings; projection kernels always look up the
    // upper-triangle entry, with the smaller site index first.
    let offset = n_gutz;
    if !jastrow_idx.is_empty() {
        let get_idx = |ra: usize, rb: usize| -> i64 {
            let (a, b) = if ra < rb { (ra, rb) } else { (rb, ra) };
            if a >= jastrow_idx.len() || b >= jastrow_idx[a].len() {
                -1
            } else {
                jastrow_idx[a][b]
            }
        };

        let xi_ri = n0[ri] + n1[ri];
        let xi_rj = n0[rj] + n1[rj];

        let idx = get_idx(ri, rj);
        if idx >= 0 {
            let proj_idx = offset + idx as usize;
            if proj_idx < n_proj {
                proj_cnt_new[proj_idx] += xi_ri - xi_rj + 1;
            }
        }
        for rk in 0..n_site {
            if rk == ri || rk == rj {
                continue;
            }
            let xi_rk_minus_1 = n0[rk] + n1[rk] - 1;
            let idx_ri_rk = get_idx(ri, rk);
            if idx_ri_rk >= 0 {
                let proj_idx = offset + idx_ri_rk as usize;
                if proj_idx < n_proj {
                    proj_cnt_new[proj_idx] -= xi_rk_minus_1;
                }
            }
            let idx_rj_rk = get_idx(rj, rk);
            if idx_rj_rk >= 0 {
                let proj_idx = offset + idx_rj_rk as usize;
                if proj_idx < n_proj {
                    proj_cnt_new[proj_idx] += xi_rk_minus_1;
                }
            }
        }
    } else if !data.jastrow_terms.is_empty() {
        let proj_idx = offset;
        if proj_idx < n_proj {
            let xi_ri = n0[ri] + n1[ri];
            let xi_rj = n0[rj] + n1[rj];
            proj_cnt_new[proj_idx] += xi_ri - xi_rj + 1;
            for rk in 0..n_site {
                if rk == ri || rk == rj {
                    continue;
                }
                let xi_rk_minus_1 = n0[rk] + n1[rk] - 1;
                proj_cnt_new[proj_idx] -= xi_rk_minus_1;
                proj_cnt_new[proj_idx] += xi_rk_minus_1;
            }
        }
    }
    recompute_dh_counts(proj_cnt_new, ele_num, data, layout);
}

/// `log_proj_val(proj_cnt, data)` -- sum of `Re(Proj[idx]) * proj_cnt[idx]`
/// over all projection blocks. DH2 imaginary parts do not enter this value.
pub fn log_proj_val(proj_cnt: &[i64], data: &ExpertModeData) -> f64 {
    let mut z = 0.0_f64;
    for (value, &count) in data.projection_parameters().iter().zip(proj_cnt) {
        z += value.re * count as f64;
    }
    z
}

/// `log_proj_ratio(new, old, data)` -- sum of
/// `Re(Proj[idx]) * (new[idx] - old[idx])`.
pub fn log_proj_ratio(proj_cnt_new: &[i64], proj_cnt_old: &[i64], data: &ExpertModeData) -> f64 {
    let mut z = 0.0_f64;
    for ((value, &new), &old) in data
        .projection_parameters()
        .iter()
        .zip(proj_cnt_new)
        .zip(proj_cnt_old)
    {
        z += value.re * (new - old) as f64;
    }
    z
}

/// `update_ele_config!`: apply a `mi/ri/rj/spin` hop to the per-walker
/// electron-configuration buffers.
pub fn update_ele_config(
    mi: usize,
    ri: usize,
    rj: usize,
    spin: u8,
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    n_site: usize,
    n_elec: usize,
) {
    let s = spin as usize;
    let msa = mi + s * n_elec;
    let rsa_old = ri + s * n_site;
    let rsa_new = rj + s * n_site;
    ele_idx[msa] = rj as i64;
    ele_cfg[rsa_old] = -1;
    ele_cfg[rsa_new] = mi as i64;
    ele_num[rsa_old] = 0;
    ele_num[rsa_new] = 1;
}

/// `revert_ele_config!`: undo `update_ele_config`.
pub fn revert_ele_config(
    mi: usize,
    ri: usize,
    rj: usize,
    spin: u8,
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    n_site: usize,
    n_elec: usize,
) {
    let s = spin as usize;
    let msa = mi + s * n_elec;
    let rsa_old = ri + s * n_site;
    let rsa_new = rj + s * n_site;
    ele_idx[msa] = ri as i64;
    ele_cfg[rsa_old] = mi as i64;
    ele_cfg[rsa_new] = -1;
    ele_num[rsa_old] = 1;
    ele_num[rsa_new] = 0;
}

/// Projection tables for the device-resident interval sampler (issue #547).
///
/// The interval kernel computes the per-hop projection delta directly from the post-hop
/// occupancy as `sum_i param_i * (new_count_i - old_count_i)`, collapsed to the sites touched
/// by the hop (mirroring [`update_proj_cnt`] + [`log_proj_ratio`]). This packs its inputs:
/// `gutz[site]` and `jast[a + n_site*b]` are parameter slots (`-1` for none), and `params` is the
/// real projection vector with the Gutzwiller block first, then the Jastrow block.
///
/// Only Gutzwiller and Jastrow projections are representable; a DH2/DH4/RBM/OptTrans parameter
/// is rejected, never silently dropped.
pub struct ProjectionTables {
    /// Per-site Gutzwiller parameter slot (`-1` for none).
    pub gutz: Vec<i32>,
    /// Upper-triangle Jastrow parameter slot (`a + n_site*b`, `a <= b`; `-1` for none).
    pub jast: Vec<i32>,
    /// Real projection parameters (Gutzwiller block then Jastrow block).
    pub params: Vec<f64>,
    /// Gutzwiller slot count (the Jastrow offset in `params`).
    pub ngutz: usize,
    /// Total parameter count.
    pub nproj: usize,
}

/// Build the device projection tables of `data` (see [`ProjectionTables`]).
pub fn projection_tables(data: &ExpertModeData) -> Result<ProjectionTables, String> {
    if !data.spinjastrow_params.is_empty() {
        return Err("interval sampler does not support SpinJastrow".into());
    }
    let n_site = data.modpara.nsite as usize;
    let layout = data.projection_layout();
    let ngutz = layout.n_gutzwiller;
    let njast = layout.n_jastrow;
    let parameters = data.projection_parameters();
    if parameters.len() != ngutz + njast {
        return Err(format!(
            "interval sampler supports only Gutzwiller and Jastrow projections: {} projection \
             parameters for {} Gutzwiller + {} Jastrow slots",
            parameters.len(),
            ngutz,
            njast
        ));
    }
    let params: Vec<f64> = parameters.iter().map(|v| v.re).collect();
    let nproj = params.len();
    let gutz: Vec<i32> = if ngutz == 0 {
        vec![-1; n_site]
    } else if data.gutzwiller_idx.is_empty() {
        vec![0; n_site]
    } else {
        (0..n_site)
            .map(|r| data.gutzwiller_idx.get(r).copied().unwrap_or(-1) as i32)
            .collect()
    };
    let mut jast = vec![-1i32; n_site * n_site];
    if njast > 0 {
        for b in 0..n_site {
            for a in 0..=b {
                if let Some(row) = data.jastrow_idx.get(a) {
                    if let Some(&idx) = row.get(b) {
                        jast[a + n_site * b] = idx as i32;
                    }
                }
            }
        }
    }
    Ok(ProjectionTables {
        gutz,
        jast,
        params,
        ngutz,
        nproj,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_expert_parsers::{ExpertModeData, JastrowTerm, LocSpinTerm};
    use num_complex::Complex64;

    fn small_data() -> ExpertModeData {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.locspin_terms = vec![
            LocSpinTerm {
                site: 0,
                spin_value: 1,
            },
            LocSpinTerm {
                site: 2,
                spin_value: 1,
            },
        ];
        data.n_gutzwiller_idx = 1;
        data.gutzwiller_idx = vec![0, 0, 0, 0];
        data.gutzwiller_terms = vec![mvmc_expert_parsers::GutzwillerTerm {
            site: 0,
            value: Complex64::new(0.5, 0.0),
            is_complex: false,
        }];
        data.n_jastrow_idx = 1;
        data.jastrow_idx = vec![
            vec![-1, 0, 0, 0],
            vec![0, -1, 0, 0],
            vec![0, 0, -1, 0],
            vec![0, 0, 0, -1],
        ];
        data.jastrow_terms = vec![JastrowTerm {
            site1: 0,
            site2: 1,
            value: Complex64::new(-0.25, 0.0),
            is_complex: false,
        }];
        data
    }

    #[test]
    fn init_loc_spn_sets_flagged_sites() {
        let data = small_data();
        let mut loc = vec![99_i64; 4];
        init_loc_spn(&mut loc, &data);
        assert_eq!(loc, vec![1, 0, 1, 0]);
    }

    #[test]
    fn init_loc_spn_projects_manually_constructed_nonbinary_values() {
        let mut data = small_data();
        data.locspin_terms = vec![
            LocSpinTerm {
                site: 0,
                spin_value: 2,
            },
            LocSpinTerm {
                site: 1,
                spin_value: -1,
            },
            LocSpinTerm {
                site: 2,
                spin_value: 0,
            },
            LocSpinTerm {
                site: 3,
                spin_value: 1,
            },
        ];
        let mut loc = [99; 4];
        init_loc_spn(&mut loc, &data);
        assert_eq!(loc, [0, 0, 0, 1]);
        // Projection must not rewrite or reject the original definitions.
        assert_eq!(
            data.locspin_terms
                .iter()
                .map(|term| term.spin_value)
                .collect::<Vec<_>>(),
            [2, -1, 0, 1]
        );
    }

    #[test]
    fn make_proj_cnt_handles_gutzwiller_and_jastrow() {
        let data = small_data();
        // 2-up / 2-down occupancy (half filling).
        let ele_num = vec![1, 0, 1, 0, /*down*/ 0, 1, 0, 1];
        let mut proj_cnt = vec![0_i64; 1 + 1];
        make_proj_cnt(&mut proj_cnt, &ele_num, &data);
        // Gutzwiller: sum n0_i * n1_i = 0 (no doublons).
        assert_eq!(proj_cnt[0], 0);
        // Jastrow: pairs (xi, xj) with xi = n0+n1-1, only pairs where xi != 0
        // contribute. For our fully-occupied configuration, every xi = 0, so 0.
        assert_eq!(proj_cnt[1], 0);
    }

    #[test]
    fn make_proj_cnt_doublon_counted_in_gutzwiller_block() {
        let data = small_data();
        // Put two electrons on site 0 (one of each spin) -> doublon.
        let ele_num = vec![1, 0, 0, 0, /*down*/ 1, 0, 0, 0];
        let mut proj_cnt = vec![0_i64; 2];
        make_proj_cnt(&mut proj_cnt, &ele_num, &data);
        assert_eq!(proj_cnt[0], 1);
    }

    #[test]
    fn update_proj_cnt_matches_make_proj_cnt_after_hop() {
        let data = small_data();
        // Start with up-spin doublon-ish layout.
        let mut ele_num = vec![1, 0, 0, 0, 1, 0, 0, 0];
        let mut proj_cnt_old = vec![0_i64; 2];
        make_proj_cnt(&mut proj_cnt_old, &ele_num, &data);

        // Apply the hop (up electron 0 -> 1) before calling update_proj_cnt,
        // matching the upstream C convention (vmcmake.c:173-174).
        ele_num[0] = 0;
        ele_num[1] = 1;

        let mut proj_cnt_new = proj_cnt_old.clone();
        update_proj_cnt(0, 1, 0, &mut proj_cnt_new, &proj_cnt_old, &ele_num, &data);

        let mut proj_cnt_fresh = vec![0_i64; 2];
        make_proj_cnt(&mut proj_cnt_fresh, &ele_num, &data);
        assert_eq!(proj_cnt_new, proj_cnt_fresh);
    }

    #[test]
    fn spinjastrow_hops_and_spin_flips_match_integer_rebuild() {
        let mut data = small_data();
        data.spinjastrow_params = vec![Complex64::ZERO; 2];
        // Only the upper triangle is canonical. Mask the other half so a
        // transposed lookup would produce the wrong projection counts.
        data.spinjastrow_idx = (0..4)
            .flat_map(|j| (0..4).map(move |i| if i < j { (i + j) % 2 } else { -1 }))
            .collect();
        let n_proj = data.projection_layout().n_proj;
        let mut old = vec![0; n_proj];
        let mut delta = vec![0; n_proj];
        let mut rebuilt = vec![0; n_proj];
        make_proj_cnt(&mut old, &[1, 1, 1, 1, 0, 0, 0, 0], &data);
        assert_eq!(&old[data.projection_layout().spinjastrow_offset..], &[2, 4]);
        for bits in 0..256 {
            let mut occupancy: [i64; 8] = std::array::from_fn(|i| i64::from(bits >> i & 1));
            make_proj_cnt(&mut old, &occupancy, &data);
            for from in 0..8 {
                for to in 0..8 {
                    if occupancy[from] == 0 || occupancy[to] == 1 {
                        continue;
                    }
                    occupancy[from] = 0;
                    occupancy[to] = 1;
                    update_proj_cnt_fsz(
                        (from % 4) as i64,
                        (to % 4) as i64,
                        (from / 4) as u8,
                        (to / 4) as u8,
                        &mut delta,
                        &old,
                        &occupancy,
                        &data,
                    );
                    make_proj_cnt(&mut rebuilt, &occupancy, &data);
                    assert_eq!(delta, rebuilt, "occupancy={bits}, {from} -> {to}");
                    occupancy[from] = 1;
                    occupancy[to] = 0;
                }
            }
        }
    }

    #[test]
    fn log_proj_val_and_ratio_align() {
        let data = small_data();
        let proj_cnt = vec![3_i64, -2_i64];
        let val = log_proj_val(&proj_cnt, &data);
        // Re(g) * 3 + Re(j) * -2 = 0.5*3 + (-0.25)*(-2) = 1.5 + 0.5 = 2.0.
        assert!((val - 2.0).abs() < 1e-15);

        let proj_cnt_old = vec![0_i64; 2];
        let ratio = log_proj_ratio(&proj_cnt, &proj_cnt_old, &data);
        assert!((ratio - val).abs() < 1e-15);
    }

    #[test]
    fn sparse_projection_values_use_declared_offsets() {
        let mut data = small_data();
        data.n_gutzwiller_idx = 3;
        data.n_jastrow_idx = 4;
        data.gutzwiller_terms[0].value.re = 1.0;
        data.jastrow_terms[0].value.re = 2.0;
        let counts = [1, 9, 9, 2, 9, 9, 9];
        assert_eq!(log_proj_val(&counts, &data), 5.0);
        assert_eq!(log_proj_ratio(&counts, &[0; 7], &data), 5.0);
    }

    #[test]
    fn update_then_revert_ele_config_is_identity() {
        let n_site = 4;
        let n_elec = 2; // per spin
        let mut ele_idx = vec![0, 1, 2, 3]; // up: (0, 1), down: (2, 3)
        let mut ele_cfg = vec![0, 1, -1, -1, /*down*/ -1, -1, 0, 1];
        let mut ele_num = vec![1, 1, 0, 0, /*down*/ 0, 0, 1, 1];
        let snapshot = (ele_idx.clone(), ele_cfg.clone(), ele_num.clone());
        update_ele_config(
            0,
            0,
            3,
            0,
            &mut ele_idx,
            &mut ele_cfg,
            &mut ele_num,
            n_site,
            n_elec,
        );
        // Hop happened: up electron 0 moved 0 -> 3.
        assert_eq!(ele_idx[0], 3);
        assert_eq!(ele_cfg[0], -1);
        assert_eq!(ele_cfg[3], 0);
        revert_ele_config(
            0,
            0,
            3,
            0,
            &mut ele_idx,
            &mut ele_cfg,
            &mut ele_num,
            n_site,
            n_elec,
        );
        assert_eq!((ele_idx, ele_cfg, ele_num), snapshot);
    }
    /// Rust replica of the interval kernel's `interval_proj_delta` for one hop.
    fn kernel_projection_delta(
        t: &ProjectionTables,
        occ: &[i32],
        n_site: usize,
        ri: usize,
        rj: usize,
    ) -> f64 {
        let (n0ri, n1ri) = (occ[ri] as f64, occ[n_site + ri] as f64);
        let (n0rj, n1rj) = (occ[rj] as f64, occ[n_site + rj] as f64);
        let mut delta = 0.0;
        if t.ngutz > 0 {
            let ii = t.gutz[ri];
            if ii >= 0 && (ii as usize) < t.nproj {
                delta -= t.params[ii as usize] * (n0ri + n1ri);
            }
            let ij = t.gutz[rj];
            if ij >= 0 && (ij as usize) < t.nproj {
                delta += t.params[ij as usize] * (n0rj * n1rj);
            }
        }
        let offset = t.ngutz;
        let (xi_ri, xi_rj) = (n0ri + n1ri, n0rj + n1rj);
        let (a, b) = (ri.min(rj), ri.max(rj));
        let idx = t.jast[a + n_site * b];
        if idx >= 0 && offset + (idx as usize) < t.nproj {
            delta += t.params[offset + idx as usize] * (xi_ri - xi_rj + 1.0);
        }
        for rk in 0..n_site {
            if rk == ri || rk == rj {
                continue;
            }
            let x = (occ[rk] + occ[n_site + rk] - 1) as f64;
            if x == 0.0 {
                continue;
            }
            let (a1, b1) = (ri.min(rk), ri.max(rk));
            let ia = t.jast[a1 + n_site * b1];
            if ia >= 0 && offset + (ia as usize) < t.nproj {
                delta -= t.params[offset + ia as usize] * x;
            }
            let (a2, b2) = (rj.min(rk), rj.max(rk));
            let ib = t.jast[a2 + n_site * b2];
            if ib >= 0 && offset + (ib as usize) < t.nproj {
                delta += t.params[offset + ib as usize] * x;
            }
        }
        delta
    }

    #[test]
    fn interval_projection_delta_matches_update_proj_cnt() {
        let data = small_data();
        let tables = projection_tables(&data).expect("tables");
        let n_site = 4usize;
        assert_eq!(tables.jast[n_site * 2 + 1], 0);
        assert_eq!(tables.jast[n_site + 2], -1);
        let n_elec = 2usize;
        // Up electrons at 0,2; down at 1,3 (half filling).
        let ele_idx = vec![0_i64, 2, 1, 3];
        let mut ele_cfg = vec![-1_i64; 2 * n_site];
        let mut ele_num = vec![0_i64; 2 * n_site];
        for s in 0..2usize {
            for m in 0..n_elec {
                let r = ele_idx[m + s * n_elec] as usize;
                ele_cfg[r + s * n_site] = m as i64;
                ele_num[r + s * n_site] = 1;
            }
        }
        let mut old = vec![0_i64; tables.nproj];
        make_proj_cnt(&mut old, &ele_num, &data);
        for (mi, ri, rj, spin) in [(0usize, 0usize, 1usize, 0u8), (0, 0, 3, 0), (1, 2, 1, 0)] {
            let mut idx = ele_idx.clone();
            let mut cfg = ele_cfg.clone();
            let mut num = ele_num.clone();
            update_ele_config(
                mi, ri, rj, spin, &mut idx, &mut cfg, &mut num, n_site, n_elec,
            );
            let mut new = old.clone();
            update_proj_cnt(ri as i64, rj as i64, spin, &mut new, &old, &num, &data);
            let host = log_proj_ratio(&new, &old, &data);
            let occ: Vec<i32> = num.iter().map(|&v| v as i32).collect();
            let kernel = kernel_projection_delta(&tables, &occ, n_site, ri, rj);
            assert!(
                (host - kernel).abs() < 1e-12,
                "hop {ri}->{rj} spin {spin}: host {host} vs kernel {kernel}"
            );
        }
    }
}
