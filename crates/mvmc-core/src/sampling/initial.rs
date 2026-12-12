//! C v1.5.0 initial sample placement for normal and FSZ orbitals.

#![allow(
    clippy::result_unit_err,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::items_after_test_module
)]

use crate::reducer::{Reducer, SingleProcessReducer};
use mvmc_expert_parsers::ExpertModeData;
#[cfg(test)]
use sfmt19937::Sfmt19937Rng;

use crate::pfaffian::{calc_m_all_fsz_complex, calc_m_all_fsz_real, CalcMAllError};
use crate::sampling::driver::trace;
use crate::sampling::projection::{init_loc_spn, make_proj_cnt};
use crate::state::{ThreadedPfaPackWorkspace, VmcOptimizationState};

/// A local kernel failure or a comm1 peer failure, without inventing a local
/// numerical defect on ranks whose owned QP slice succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamplingInitializationError {
    /// This rank's owned QP kernel failed.
    Local(CalcMAllError),
    /// This rank succeeded but another comm1 rank failed.
    PeerFailure,
}

impl From<CalcMAllError> for SamplingInitializationError {
    fn from(error: CalcMAllError) -> Self {
        Self::Local(error)
    }
}

impl std::fmt::Display for SamplingInitializationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local(error) => error.fmt(f),
            Self::PeerFailure => write!(f, "sampling initialization failed on another comm1 rank"),
        }
    }
}

impl std::error::Error for SamplingInitializationError {}

pub(super) fn coordinate_initialization_result<R: Reducer + ?Sized>(
    result: Result<(), CalcMAllError>,
    reducer: &R,
) -> Result<(), SamplingInitializationError> {
    if reducer.sampling_any_failure(result.is_err()) {
        Err(result
            .err()
            .map(SamplingInitializationError::Local)
            .unwrap_or(SamplingInitializationError::PeerFailure))
    } else {
        Ok(())
    }
}

fn serial_error(error: SamplingInitializationError) -> CalcMAllError {
    match error {
        SamplingInitializationError::Local(error) => error,
        SamplingInitializationError::PeerFailure => unreachable!("serial reducer has no peers"),
    }
}

/// Match v1.5.0 InitialSamplePlaceLocalSpinTry, including draws discarded
/// when a local orientation leaves too few free sites for one spin.
fn place_local_spins(
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_spn: Option<&mut [i64]>,
    loc_spn: &[i64],
    two_sz: i64,
    rng: &mut impl crate::sampling::rng::SamplingRng,
    max_tries: usize,
) -> Result<usize, ()> {
    let fsz = ele_spn.is_some();
    let n_site = loc_spn.len();
    let n_size = ele_idx.len();
    let ne = n_size / 2;
    let sz = if fsz && two_sz != -1 { two_sz / 2 } else { 0 };
    let up = ne.checked_add_signed(sz as isize).ok_or(())?;
    let down = n_size.checked_sub(up).ok_or(())?;
    let local = loc_spn.iter().filter(|&&flag| flag == 1).count();
    let free = n_site - local;
    // Require 0 <= total[spin] - local[spin] <= free in both sectors.
    let min_up = local.saturating_sub(down).max(up.saturating_sub(free));
    let max_up = local.min(up).min(n_site.checked_sub(down).ok_or(())?);
    if min_up > max_up {
        return Err(());
    }
    if let Some(spin) = ele_spn {
        spin[..up].fill(0);
        spin[up..].fill(1);
    }
    for attempt in 0..=max_tries {
        ele_idx.fill(-1);
        ele_cfg.fill(-1);
        let mut placed_up = 0;
        // After 100 unsuccessful draws C chooses a feasible up count
        // and samples the remaining local spins without replacement.
        let mut remaining = local;
        let mut remaining_up = if attempt == max_tries {
            min_up + trace::draw_mod(rng, (max_up - min_up + 1) as u32) as usize
        } else {
            0
        };
        for (site, &flag) in loc_spn.iter().enumerate() {
            if flag != 1 {
                continue;
            }
            let sector = if attempt == max_tries {
                let is_up = trace::draw_real2(rng) * (remaining as f64) < remaining_up as f64;
                remaining_up -= usize::from(is_up);
                remaining -= 1;
                Some(if is_up { (0, up) } else { (up, down) })
            } else {
                None
            };
            let msi = loop {
                let candidate = if let Some((offset, count)) = sector {
                    offset + trace::draw_mod(rng, count as u32) as usize
                } else if fsz {
                    trace::draw_mod(rng, n_size as u32) as usize
                } else {
                    let mi = trace::draw_mod(rng, ne as u32) as usize;
                    mi + usize::from(trace::draw_real2(rng) >= 0.5) * ne
                };
                if ele_idx[candidate] == -1 {
                    break candidate;
                }
            };
            let spin = usize::from(msi >= up);
            placed_up += usize::from(spin == 0);
            ele_idx[msi] = site as i64;
            ele_cfg[site + spin * n_site] = if fsz { msi } else { msi % ne } as i64;
        }
        if (min_up..=max_up).contains(&placed_up) {
            return Ok(up);
        }
    }
    unreachable!("the restricted draw always fits")
}

fn place_electrons(
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    ele_proj_cnt: &mut [i64],
    ele_spn: Option<&mut [i64]>,
    data: &ExpertModeData,
    loc_spn: &[i64],
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> Result<(), ()> {
    let n_site = loc_spn.len();
    let ne = ele_idx.len() / 2;
    // Public runners require positive Ne. The low-level empty placement
    // still reaches the native negative-INFO path without drawing (#342).
    if ne > n_site
        || n_site > u32::MAX as usize / 2
        || data.modpara.nsite != n_site as i64
        || data.modpara.nelec != ne as i64
        || ele_idx.len() != 2 * ne
        || ele_cfg.len() != 2 * n_site
        || ele_num.len() != 2 * n_site
        || ele_spn.as_ref().is_some_and(|spin| spin.len() != 2 * ne)
    {
        return Err(());
    }
    let fsz = ele_spn.is_some();
    let no_double = matches!(data.modpara.nex_update_path, 4 | 5);
    let pairs = data.modpara.nex_update_path == 6;
    if (no_double && 2 * ne > n_site)
        || (pairs && fsz)
        || ((no_double || pairs) && loc_spn.contains(&1))
    {
        return Err(());
    }
    let up = place_local_spins(
        ele_idx,
        ele_cfg,
        ele_spn,
        loc_spn,
        data.modpara.two_sz,
        rng,
        100,
    )?;
    for msi in 0..ele_idx.len() {
        if ele_idx[msi] != -1 {
            continue;
        }
        let spin = usize::from(msi >= up);
        loop {
            let site = trace::draw_mod(rng, n_site as u32) as usize;
            if no_double && ele_cfg[site + (1 - spin) * n_site] != -1 {
                continue;
            }
            let slot = &mut ele_cfg[site + spin * n_site];
            if *slot == -1 && loc_spn[site] != 1 {
                *slot = if fsz { msi } else { msi % ne } as i64;
                ele_idx[msi] = site as i64;
                if pairs {
                    ele_idx[msi + ne] = site as i64;
                    ele_cfg[site + n_site] = msi as i64;
                }
                break;
            }
        }
    }
    for (num, &idx) in ele_num.iter_mut().zip(ele_cfg.iter()) {
        *num = i64::from(idx >= 0);
    }
    make_proj_cnt(ele_proj_cnt, ele_num, data);
    Ok(())
}

/// Draw one normal placement and its projection counters.
///
/// This helper does not factorize or retry singular matrices. Shared C-style validation belongs
/// to [`super::normal_initial::make_initial_sample_normal_with_info`].
pub fn make_initial_sample(
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    ele_proj_cnt: &mut [i64],
    data: &ExpertModeData,
    loc_spn: &[i64],
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> Result<(), ()> {
    place_electrons(
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        None,
        data,
        loc_spn,
        rng,
    )
}

/// Convenience wrapper that initialises `loc_spn` from `data.locspin_terms`
/// before delegating to [`make_initial_sample`].
pub fn make_initial_sample_init_loc_spn(
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    ele_proj_cnt: &mut [i64],
    loc_spn: &mut [i64],
    data: &ExpertModeData,
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> Result<(), ()> {
    init_loc_spn(loc_spn, data);
    make_initial_sample(ele_idx, ele_cfg, ele_num, ele_proj_cnt, data, loc_spn, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kondo_initial_local_spins_match_c150_retries_and_restricted_draws() {
        // c_toolbox/initial_809.c calls the pinned C function directly.
        let loc = [1, 0, 1, 0, 1, 0, 1, 0];
        for line in include_str!("../../../../tests/fixtures/initial_809.txt").lines() {
            let row: Vec<i64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            let [seed, fsz, ne, sz, tries, draws, next, ref expected @ ..] = row[..] else {
                panic!()
            };
            let mut rng = Sfmt19937Rng::new(seed as u32);
            let size = 2 * ne as usize;
            let mut idx = vec![0; size];
            let mut spin = vec![0; size];
            let mut cfg = [0; 16];
            place_local_spins(
                &mut idx,
                &mut cfg,
                (fsz != 0).then_some(spin.as_mut_slice()),
                &loc,
                sz,
                &mut rng,
                tries as usize,
            )
            .unwrap();
            assert_eq!(idx, expected[..size]);
            assert_eq!(cfg, expected[size..]);
            assert_eq!(rng.words_consumed(), draws as u128);
            assert_eq!(rng.gen_rand32(), next as u32);
        }
    }

    #[test]
    fn kondo_initial_placement_fills_free_sites_for_both_spin_conventions() {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 8;
        data.modpara.two_sz = -1;
        let loc = [1, 0, 1, 0, 1, 0, 1, 0];
        for ne in [5, 6] {
            data.modpara.nelec = ne as i64;
            for seed in 21..=40 {
                for fsz in [false, true] {
                    let mut rng = Sfmt19937Rng::new(seed);
                    let mut idx = vec![0; 2 * ne];
                    let mut spin = vec![0; 2 * ne];
                    let mut cfg = [0; 16];
                    let mut num = [0; 16];
                    if fsz {
                        generate_initial_fsz_configuration(
                            &mut idx,
                            &mut cfg,
                            &mut num,
                            &mut [],
                            &mut spin,
                            &data,
                            &loc,
                            &mut rng,
                        )
                        .unwrap();
                    } else {
                        make_initial_sample(
                            &mut idx,
                            &mut cfg,
                            &mut num,
                            &mut [],
                            &data,
                            &loc,
                            &mut rng,
                        )
                        .unwrap();
                    }
                    for (msi, &site) in idx.iter().enumerate() {
                        let s = msi / ne;
                        let slot = site as usize + s * 8;
                        if fsz {
                            assert_eq!(spin[msi], s as i64);
                        }
                        assert_eq!(cfg[slot], if fsz { msi } else { msi % ne } as i64);
                        assert_eq!(num[slot], 1);
                    }
                    for site in (0..8).step_by(2) {
                        assert_eq!(num[site] + num[site + 8], 1);
                    }
                }
            }
        }
    }

    #[test]
    fn impossible_initial_spin_counts_fail_without_drawing() {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        let mut rng = Sfmt19937Rng::new(21);
        for (ne, sz, local) in [(1, 0, 3), (3, 0, 3), (3, 4, 1), (3, -4, 1)] {
            data.modpara.nelec = ne as i64;
            data.modpara.two_sz = sz;
            let mut loc = [0; 4];
            loc[..local].fill(1);
            assert!(generate_initial_fsz_configuration(
                &mut vec![0; 2 * ne],
                &mut [0; 8],
                &mut [0; 8],
                &mut [],
                &mut vec![0; 2 * ne],
                &data,
                &loc,
                &mut rng
            )
            .is_err());
            assert_eq!(rng.words_consumed(), 0);
        }
    }

    #[test]
    fn make_initial_sample_respects_n_elec_and_loc_spn() {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.nelec = 2;
        let loc_spn = vec![1, 0, 1, 0];
        let mut ele_idx = vec![0_i64; 4];
        let mut ele_cfg = vec![0_i64; 8];
        let mut ele_num = vec![0_i64; 8];
        let mut proj = vec![0_i64; 0];
        let mut rng = Sfmt19937Rng::new(11272);
        make_initial_sample(
            &mut ele_idx,
            &mut ele_cfg,
            &mut ele_num,
            &mut proj,
            &data,
            &loc_spn,
            &mut rng,
        )
        .expect("layout succeeds");
        // Local spin sites must hold an electron in some spin sector.
        for (ri, flag) in loc_spn.iter().enumerate() {
            if *flag == 1 {
                assert!(
                    ele_num[ri] + ele_num[ri + 4] == 1,
                    "local spin site {} must host exactly one electron",
                    ri
                );
            }
        }
        // Every electron index must point to a non-negative site.
        for v in &ele_idx {
            assert!(*v >= 0);
        }
    }
}

/// The integer configuration-generation stage shared by Julia's FSZ initializers.
pub fn generate_initial_fsz_configuration(
    ele_idx: &mut [i64],
    ele_cfg: &mut [i64],
    ele_num: &mut [i64],
    ele_proj_cnt: &mut [i64],
    ele_spn: &mut [i64],
    data: &ExpertModeData,
    loc_spn: &[i64],
    rng: &mut impl crate::sampling::rng::SamplingRng,
) -> Result<(), ()> {
    place_electrons(
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        Some(ele_spn),
        data,
        loc_spn,
        rng,
    )
}

/// Julia's complex FSZ initializer, including all 101 Pfaffian-validation attempts.
/// Failed attempts consume their original SFMT draws and retain the last state.
pub fn make_initial_sample_fsz(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl crate::sampling::rng::SamplingRng,
    qp_start: usize,
    qp_end: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    make_initial_sample_fsz_with_reducer(
        data,
        state,
        rng,
        qp_start,
        qp_end,
        pool,
        &SingleProcessReducer,
    )
    .map_err(serial_error)
}

/// FSZ initializer with comm1-coordinated retry status and owned QP range.
pub fn make_initial_sample_fsz_with_reducer<R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl crate::sampling::rng::SamplingRng,
    qp_start: usize,
    qp_end: usize,
    pool: &ThreadedPfaPackWorkspace,
    reducer: &R,
) -> Result<(), SamplingInitializationError> {
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    init_loc_spn(&mut state.workspace.loc_spn, data);
    for attempt in 0..=100 {
        let c = &mut state.electron_config;
        generate_initial_fsz_configuration(
            &mut c.tmp_ele_idx,
            &mut c.tmp_ele_cfg,
            &mut c.tmp_ele_num,
            &mut c.tmp_ele_proj_cnt,
            &mut c.tmp_ele_spn,
            data,
            &state.workspace.loc_spn,
            rng,
        )
        .map_err(|()| CalcMAllError::InputShape {
            reason: "initial FSZ configuration cannot accommodate the requested electron counts",
        })?;
        let mat = &mut state.slater_matrix;
        let result = calc_m_all_fsz_complex(
            &c.tmp_ele_idx,
            &c.tmp_ele_spn,
            &mat.slater_elm,
            &mut mat.inv_m,
            &mut mat.pf_m,
            qp_start,
            qp_end,
            n_site,
            n_elec,
            pool,
        );
        if !reducer.sampling_any_failure(result.is_err()) {
            return Ok(());
        }
        if attempt == 100 {
            // A successful local slice can still have a failed peer. Report
            // a distinct coordination error without inventing a local QP defect.
            return Err(result
                .err()
                .map(SamplingInitializationError::Local)
                .unwrap_or(SamplingInitializationError::PeerFailure));
        }
    }
    unreachable!("the last failed attempt returns its error")
}

/// Julia's real FSZ initialization, including Pfaffian validation and up to
/// 101 attempts. Every failed attempt consumes its original SFMT draws;
/// the last attempted configuration is retained when the limit is reached.
pub fn make_initial_sample_fsz_real(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl crate::sampling::rng::SamplingRng,
    qp_start: usize,
    qp_end: usize,
    pool: &ThreadedPfaPackWorkspace,
) -> Result<(), CalcMAllError> {
    make_initial_sample_fsz_real_with_reducer(
        data,
        state,
        rng,
        qp_start,
        qp_end,
        pool,
        &SingleProcessReducer,
    )
    .map_err(serial_error)
}

/// Real FSZ initializer with comm1-coordinated retry status.
pub fn make_initial_sample_fsz_real_with_reducer<R: Reducer + ?Sized>(
    data: &ExpertModeData,
    state: &mut VmcOptimizationState,
    rng: &mut impl crate::sampling::rng::SamplingRng,
    qp_start: usize,
    qp_end: usize,
    pool: &ThreadedPfaPackWorkspace,
    reducer: &R,
) -> Result<(), SamplingInitializationError> {
    let n_site = data.modpara.nsite as usize;
    let n_elec = data.modpara.nelec as usize;
    init_loc_spn(&mut state.workspace.loc_spn, data);
    for attempt in 0..=100 {
        let c = &mut state.electron_config;
        generate_initial_fsz_configuration(
            &mut c.tmp_ele_idx,
            &mut c.tmp_ele_cfg,
            &mut c.tmp_ele_num,
            &mut c.tmp_ele_proj_cnt,
            &mut c.tmp_ele_spn,
            data,
            &state.workspace.loc_spn,
            rng,
        )
        .map_err(|()| CalcMAllError::InputShape {
            reason: "initial FSZ configuration cannot accommodate the requested electron counts",
        })?;
        let result = calc_m_all_fsz_real(
            &c.tmp_ele_idx,
            &c.tmp_ele_spn,
            &mut state.slater_matrix,
            qp_start,
            qp_end,
            n_site,
            n_elec,
            pool,
        );
        if !reducer.sampling_any_failure(result.is_err()) {
            return Ok(());
        }
        if attempt == 100 {
            return Err(result
                .err()
                .map(SamplingInitializationError::Local)
                .unwrap_or(SamplingInitializationError::PeerFailure));
        }
    }
    unreachable!("the last failed attempt returns its error")
}
