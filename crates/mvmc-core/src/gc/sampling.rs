//! Grand-canonical, even-parity chain from mVMC v1.5.0 vmcmake_gc.c.
//! Occupied spin orbitals retain electron-slot order. Only a spin bridge
//! replaces the whole state with its ascending list of occupied labels.

use crate::sampling::rng::SamplingRng;
use mvmc_expert_parsers::ExpertModeData;

pub(super) struct Burn<'a> {
    pub(super) labels: &'a [usize],
    pub(super) unchanged: bool,
}

/// Exact support tests on the unrotated up-down pair function. The zero
/// table is both antisymmetric (triplet) and symmetric (singlet). A nearby
/// nonsymmetric table need not obey either particle-number selection rule.
pub(super) fn spin_symmetry(data: &ExpertModeData) -> Result<(bool, bool), String> {
    let n = data.modpara.nsite as usize;
    let indices = data
        .orbital_idx_matrix
        .as_ref()
        .ok_or("missing GC orbital indices")?;
    let signs = data
        .orbital_sgn_matrix
        .as_ref()
        .ok_or("missing GC orbital signs")?;
    let entry = |i: usize, j: usize| {
        let k = *indices.get(i)?.get(j)?;
        let sign = *signs.get(i)?.get(j)?;
        let z = *data.slater_params.get(k as usize)?;
        (matches!(sign, -1 | 1) && z.is_finite()).then_some(z * sign as f64)
    };
    let mut triplet = true;
    let mut singlet = true;
    for i in 0..n {
        for j in i..n {
            let a = entry(i, j).ok_or("invalid GC spin support")?;
            let b = entry(j, i).ok_or("invalid GC spin support")?;
            triplet &= a == -b;
            singlet &= a == b;
        }
    }
    Ok((triplet, singlet))
}

/// GCAntiDrawBelow discards the short residue interval. General orbitals
/// deliberately use one word and modulo instead, even when bound is one.
fn draw(rng: &mut impl SamplingRng, bound: usize, anti: bool) -> usize {
    let bound = bound as u32;
    let threshold = if anti {
        bound.wrapping_neg() % bound
    } else {
        0
    };
    loop {
        let word = rng.gen_rand32();
        if word >= threshold {
            return (word % bound) as usize;
        }
    }
}

fn distinct(rng: &mut impl SamplingRng, n: usize, anti: bool) -> (usize, usize) {
    let a = draw(rng, n, anti);
    let b = draw(rng, n - 1, anti);
    let b = b + usize::from(b >= a);
    (a.min(b), a.max(b))
}

pub(super) fn occupancy(labels: &[usize], n: usize) -> Vec<bool> {
    let mut mask = vec![false; 2 * n];
    for &x in labels {
        mask[x] = true;
    }
    mask
}

pub(super) fn ordered(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &x)| x.then_some(i))
        .collect()
}

/// Select by site order, not electron-slot order.
fn kth(mask: &[bool], occupied: bool, spin: Option<usize>, k: usize) -> usize {
    let n = mask.len() / 2;
    let range = spin.map_or(0..2 * n, |s| s * n..(s + 1) * n);
    range
        .filter(|&i| mask[i] == occupied)
        .nth(k)
        .expect("valid GC candidate rank")
}

pub(super) struct Chain {
    pub(super) sites: usize,
    pub(super) anti: bool,
    pub(super) spin: Option<usize>,
    pub(super) triplet: bool,
    requested: Option<usize>,
}

/// Admissible first sectors in C retry order for a fresh GC chain.
/// Also return projected S (if any) and exact triplet symmetry for the
/// device-side selection rules. No restart or random draws occur here.
pub fn initial_support(data: &ExpertModeData) -> Result<(Vec<usize>, Option<usize>, bool), String> {
    let chain = Chain::new(data)?;
    // The amplitude callback is only needed for a restored configuration.
    let sectors = chain.sectors(None, &|_| unreachable!("no restart"))?;
    Ok((sectors, chain.spin, chain.triplet))
}

/// Check the current pair function without imposing the first-start sector
/// on restored walkers. SR may have changed its exact spin symmetry.
pub fn restored_spin_support(data: &ExpertModeData) -> Result<(Option<usize>, bool), String> {
    let chain = Chain::new(data)?;
    Ok((chain.spin, chain.triplet))
}

impl Chain {
    pub(super) fn new(data: &ExpertModeData) -> Result<Self, String> {
        let p = &data.modpara;
        if !(1..=i64::from(i32::MAX) / 2).contains(&p.nsite)
            || !(-1..=2 * p.nsite).contains(&p.gc_init_nelec)
        {
            return Err("invalid GC site or initial particle count".into());
        }
        let sites = p.nsite as usize;
        let anti = data.i_flg_orbital_general == 0;
        let spin = (anti && p.nsp_gauss_leg > 1 && p.nsp_stot >= 0).then_some(p.nsp_stot as usize);
        let mut triplet = false;
        if let Some(s) = spin {
            if s > sites / 2 {
                return Err(format!("no GC particle number can carry total spin S={s}"));
            }
            let symmetry = spin_symmetry(data)?;
            triplet = symmetry.0;
            if s > 0 && symmetry.1 {
                return Err(format!("the pair function is exactly symmetric (pure singlet) and has no total spin S={s} component"));
            }
        }
        let requested = usize::try_from(p.gc_init_nelec)
            .ok()
            .map(|count| count & !1);
        Ok(Self {
            sites,
            anti,
            spin,
            triplet,
            requested,
        })
    }

    fn permitted(&self, count: usize) -> bool {
        let s = self.spin.unwrap_or(0);
        let m = count / 2;
        m >= s && m <= self.sites - s && (!self.triplet || (m - s).is_multiple_of(2))
    }

    /// Finite-spin starts require at least 2S singly occupied sites. An
    /// explicit first sector is binding. On restart try the saved N first,
    /// then the requested N, then sectors by distance (smaller N wins ties).
    pub(super) fn sectors(
        &self,
        restart: Option<usize>,
        amplitude: &impl Fn(&[usize]) -> f64,
    ) -> Result<Vec<usize>, String> {
        let initial = self.requested.unwrap_or(self.sites & !1);
        let center = restart.unwrap_or(initial);
        if self.spin.unwrap_or(0) == 0 {
            if self.permitted(center) {
                return Ok(vec![center]);
            }
            if restart.is_none() {
                return Err(format!("NGCInitNelec={center} is forbidden by S=0 spin projection of an exactly antisymmetric pair function (N must be a multiple of 4)"));
            }
            let mut count = if self.permitted(initial) { initial } else { 0 };
            if count == 0 && amplitude(&[]) == f64::NEG_INFINITY {
                count = 4;
            }
            if count > 2 * self.sites {
                return Err("no GC spin sector available for restart".into());
            }
            return Ok(vec![count]);
        }
        if restart.is_none() && self.requested.is_some() {
            if !self.permitted(initial) {
                return Err(format!(
                    "NGCInitNelec={initial} cannot carry total spin S={} on {} sites",
                    self.spin.unwrap(),
                    self.sites
                ));
            }
            return Ok(vec![initial]);
        }
        let mut sectors: Vec<_> = (0..=2 * self.sites)
            .step_by(2)
            .filter(|&n| self.permitted(n))
            .collect();
        sectors.sort_unstable_by_key(|&n| {
            (
                n != center,
                Some(n) != self.requested,
                n.abs_diff(center),
                n,
            )
        });
        Ok(sectors)
    }

    fn initial_draw(&self, count: usize, rng: &mut impl SamplingRng) -> Vec<usize> {
        let n = self.sites;
        let mut mask = vec![false; 2 * n];
        if let Some(s) = self.spin.filter(|&s| s > 0) {
            let low = count.saturating_sub(n);
            let m = count / 2;
            let doubles = low + draw(rng, m - s - low + 1, true);
            // Select disjoint sets of doubles, up-only and down-only sites.
            let mut free: Vec<_> = (0..n).collect();
            for k in 0..count - doubles {
                let site = free.remove(draw(rng, free.len(), true));
                mask[site] = k < m;
                mask[n + site] = k < doubles || k >= m;
            }
            return ordered(&mask);
        }
        let mut labels = Vec::with_capacity(count);
        for i in 0..count {
            let (spin, bound) = if self.anti {
                (Some(usize::from(i >= count / 2)), n - i % (count / 2))
            } else {
                (None, 2 * n - i)
            };
            let rs = kth(&mask, false, spin, draw(rng, bound, self.anti));
            mask[rs] = true;
            labels.push(rs);
        }
        labels
    }

    fn initialize(
        &self,
        burn: Option<Burn<'_>>,
        rng: &mut impl SamplingRng,
        amplitude: &impl Fn(&[usize]) -> f64,
    ) -> Result<(Vec<usize>, f64, bool), String> {
        if let Some(&Burn { labels, unchanged }) = burn.as_ref() {
            let n = self.sites;
            if !labels.len().is_multiple_of(2)
                || labels.iter().any(|&x| x >= 2 * n)
                || occupancy(labels, n).iter().filter(|&&v| v).count() != labels.len()
                || (self.anti && labels.iter().filter(|&&x| x < n).count() != labels.len() / 2)
            {
                return Err("invalid restored GC configuration".into());
            }
            let log = log_amplitude(amplitude(labels))?;
            if log.is_finite() {
                return Ok((labels.to_vec(), log, true));
            }
            if unchanged {
                return Err("GC restored state is zero without a pair-function change".into());
            }
        }
        let sectors = self.sectors(burn.map(|b| b.labels.len()), amplitude)?;
        let mut attempts = 0;
        for count in sectors {
            // Empty and full states have only one possible occupation.
            let limit = if count == 0 || count == 2 * self.sites {
                1
            } else {
                100
            };
            for _ in 0..limit {
                attempts += 1;
                let labels = self.initial_draw(count, rng);
                let log = log_amplitude(amplitude(&labels))?;
                if log.is_finite() {
                    return Ok((labels, log, false));
                }
            }
        }
        Err(format!("GC initial configuration has zero projected amplitude after {attempts} attempt(s). Change NGCInitNelec or check the TransSym weights."))
    }

    /// Class probabilities are (1/2, 1/4, 1/4) in the interior. The vacuum
    /// permits only addition and the full shell only removal.
    fn local(
        &self,
        labels: &[usize],
        mask: &[bool],
        rng: &mut impl SamplingRng,
    ) -> (Vec<usize>, f64) {
        let n = self.sites;
        let count = labels.len();
        let empty = 2 * n - count;
        let m = count / 2;
        let class = rng.genrand_real2();
        let mut next = labels.to_vec();
        let position = |x| labels.iter().position(|&y| x == y).unwrap();
        if count > 0 && empty > 0 && class < 0.5 {
            let (slot, target) = if self.anti {
                let spin = Some(draw(rng, 2, true));
                let source = kth(mask, true, spin, draw(rng, m, true));
                let target = kth(mask, false, spin, draw(rng, n - m, true));
                (position(source), target)
            } else {
                (
                    draw(rng, count, false),
                    kth(mask, false, None, draw(rng, empty, false)),
                )
            };
            next[slot] = target;
            return (next, 1.);
        }
        let add = count == 0 || (empty > 0 && class < 0.75);
        let (from, to) = if add {
            (empty, count + 2)
        } else {
            (count, empty + 2)
        };
        let (a, b) = if self.anti {
            let up = kth(mask, !add, Some(0), draw(rng, from / 2, true));
            let down = kth(mask, !add, Some(1), draw(rng, from / 2, true));
            if add {
                (up, down)
            } else {
                let (i, j) = (position(up), position(down));
                (i.min(j), i.max(j))
            }
        } else {
            let (i, j) = distinct(rng, from, false);
            if add {
                (kth(mask, false, None, i), kth(mask, false, None, j))
            } else {
                (i, j)
            }
        };
        if add {
            next.extend([a, b]);
        } else {
            // GCRemovePair swaps the larger position with the tail first.
            next.swap_remove(b);
            next.swap_remove(a);
        }
        let probability = |available| if available == 2 * n { 1.0 } else { 0.25 };
        let class_ratio = probability(to) / probability(from);
        let ratio = if self.anti {
            let r = (from / 2) as f64 / (to / 2) as f64;
            class_ratio * r * r
        } else {
            let pairs = |k: usize| 0.5 * k as f64 * (k - 1) as f64;
            class_ratio * (pairs(from) / pairs(to))
        };
        (next, ratio)
    }

    /// GCAntiDrawBridge proposes an ordered state. An unavailable bridge is
    /// a rejection with no further RNG draws, including no acceptance draw.
    fn propose(&self, labels: &[usize], rng: &mut impl SamplingRng) -> Option<(Vec<usize>, f64)> {
        let n = self.sites;
        let mut mask = occupancy(labels, n);
        let Some(s) = self.spin else {
            return Some(self.local(labels, &mask, rng));
        };
        let bridge = rng.genrand_real2() * 64.;
        let mut ratio = 1.;
        if bridge < 1. {
            // Uniform subset of n up-particles and down-holes.
            let mut remaining = n;
            for (x, v) in mask.iter_mut().enumerate() {
                let taken = draw(rng, 2 * n - x, true) < remaining;
                remaining -= usize::from(taken);
                *v = if x < n { taken } else { !taken };
            }
        } else if bridge < 17. {
            let add = bridge < 9.;
            let m = labels.len() / 2;
            let available = if add { n - m } else { m };
            if available < 2 {
                return None;
            }
            let other = n - available;
            let r = (available as f64 / (other + 2) as f64)
                * ((available - 1) as f64 / (other + 1) as f64);
            ratio = r * r;
            for spin in 0..2 {
                let (a, b) = distinct(rng, available, true);
                let first = kth(&mask, !add, Some(spin), a);
                let second = kth(&mask, !add, Some(spin), b);
                mask[first] = add;
                mask[second] = add;
            }
        } else if s > 0 && bridge < 25. {
            let singles = |up| {
                (0..n)
                    .filter(|&i| mask[i] == up && mask[n + i] != up)
                    .collect::<Vec<_>>()
            };
            let up = singles(true);
            let down = singles(false);
            if up.is_empty() || down.is_empty() {
                return None;
            }
            let a = up[draw(rng, up.len(), true)];
            let b = down[draw(rng, down.len(), true)];
            mask.swap(a, a + n);
            mask.swap(b, b + n);
        } else {
            return Some(self.local(labels, &mask, rng));
        }
        Some((ordered(&mask), ratio))
    }
}

fn log_amplitude(log: f64) -> Result<f64, String> {
    if !(log.is_finite() || log == f64::NEG_INFINITY) {
        return Err("GC sampler encountered a nonfinite projected amplitude".into());
    }
    Ok(log)
}

pub(super) fn sample(
    data: &ExpertModeData,
    burn: Option<Burn<'_>>,
    rng: &mut impl SamplingRng,
    amplitude: impl Fn(&[usize]) -> f64,
    saved_weights: &mut Vec<f64>,
) -> Result<Vec<Vec<usize>>, String> {
    let chain = Chain::new(data)?;
    let p = &data.modpara;
    let sweeps = usize::try_from(p.nvmc_sample).map_err(|_| "invalid NVMCSample")?;
    let steps = usize::try_from(p.nvmc_interval)
        .ok()
        .and_then(|k| k.checked_mul(chain.sites))
        .ok_or("invalid NVMCInterval")?;
    let (mut labels, mut old, restored) = chain.initialize(burn, rng, &amplitude)?;
    let mut old_counts = super::counts(data, &labels).1;
    let warmup = if restored {
        1
    } else {
        usize::try_from(p.nvmc_warmup).map_err(|_| "invalid NVMCWarmUp")?
    };
    let mut saved = Vec::with_capacity(sweeps);
    saved_weights.clear();
    for sweep in 0..warmup
        .checked_add(sweeps)
        .ok_or("GC sweep count overflow")?
    {
        for _ in 0..steps {
            let Some((candidate, ratio)) = chain.propose(&labels, rng) else {
                continue;
            };
            let u = rng.genrand_real2();
            let new = log_amplitude(amplitude(&candidate))?;
            let new_counts = super::counts(data, &candidate).1;
            let projection = super::log_proj_ratio(&new_counts, &old_counts, data);
            if !projection.is_finite() {
                return Err("nonfinite GC projection log ratio".into());
            }
            // C GCAntiAcceptLog rejects an exact node even on a zero draw.
            if new == f64::NEG_INFINITY {
                continue;
            }
            let weight = 2. * (projection + new - old) + ratio.ln();
            if weight >= 0. || u == 0. || u.ln() < weight {
                labels = candidate;
                old = new;
                old_counts = new_counts;
            }
        }
        if sweep >= warmup {
            if p.reweight == 1 {
                let x = crate::sampling::projection::log_proj_val(&old_counts, data);
                saved_weights.push(2.0 * (x + old));
            }
            saved.push(labels.clone());
        }
    }
    Ok(saved)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Words<'a>(&'a [u32], usize);

    impl SamplingRng for Words<'_> {
        fn gen_rand32(&mut self) -> u32 {
            let x = self.0[self.1];
            self.1 += 1;
            x
        }
        fn words_consumed(&self) -> u128 {
            self.1 as u128
        }
        fn dump_rand32(&self, out: &mut [u32]) {
            out.copy_from_slice(&self.0[self.1..self.1 + out.len()]);
        }
    }

    fn model(sites: i64, anti: bool) -> ExpertModeData {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = sites;
        data.i_flg_orbital_general = i64::from(!anti);
        data.modpara.nvmc_warmup = 0;
        data.modpara.nvmc_interval = 1;
        data.modpara.nvmc_sample = 1;
        data
    }

    #[test]
    fn startup_rounds_down_and_only_antiparallel_rejects_small_residues() {
        for anti in [true, false] {
            let data = model(3, anti);
            let chain = Chain::new(&data).unwrap();
            let mut words = Words(&[0, 2, 0, 1], 0);
            let (idx, _, restored) = chain.initialize(None, &mut words, &|_| 0.0).unwrap();
            assert!(!restored);
            if anti {
                assert_eq!(idx, [2, 4]);
                assert_eq!(words.words_consumed(), 4);
            } else {
                assert_eq!(idx, [0, 3]);
                assert_eq!(words.words_consumed(), 2);
            }
        }
    }

    #[test]
    fn removal_swaps_the_higher_slot_first_and_hops_select_by_spin_rank() {
        let chain = Chain::new(&model(4, true)).unwrap();
        let labels = [7, 2, 0, 5, 1, 4];
        // Remove up site 0 (slot 2) and down site 3 (slot 0).
        let mut words = Words(&[u32::MAX, 3, 2], 0);
        let (next, ratio) = chain.propose(&labels, &mut words).unwrap();
        assert_eq!(next, [1, 2, 4, 5]);
        assert!((ratio - 2.25).abs() < 1e-15);
        // Second occupied up site in site order is slot 4, not slot 1.
        let mut words = Words(&[0, 0, 1, 0], 0);
        let (next, _) = chain.propose(&labels, &mut words).unwrap();
        assert_eq!(next, [7, 2, 0, 5, 3, 4]);
    }

    #[test]
    fn vacuum_and_full_shell_renormalize_move_class_probabilities() {
        for (anti, expected) in [(true, 2.25), (false, 3.75)] {
            let chain = Chain::new(&model(3, anti)).unwrap();
            for labels in [vec![], vec![0, 1, 2, 3, 4, 5]] {
                // Endpoints allow one class even when its draw would select a hop.
                let mut words = Words(&[0, 1, 1], 0);
                let (next, ratio) = chain.propose(&labels, &mut words).unwrap();
                assert!((ratio - expected).abs() < 1e-15);
                let class = if labels.is_empty() { u32::MAX } else { 1 << 31 };
                let (back, reverse) = chain.propose(&next, &mut Words(&[class, 1, 1], 0)).unwrap();
                assert_eq!(back.len(), labels.len());
                assert!((reverse * ratio - 1.).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn zero_candidate_rejects_even_a_zero_draw_and_burn_runs_one_extra_sweep() {
        let mut data = model(1, false);
        data.modpara.nvmc_warmup = 8;
        let mut words = Words(&[0; 8], 0);
        let samples = sample(
            &data,
            Some(Burn {
                labels: &[],
                unchanged: false,
            }),
            &mut words,
            |x| {
                if x.is_empty() {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            },
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(samples, [Vec::<usize>::new()]);
        assert_eq!(words.words_consumed(), 8);
        // A stored node restarts at its own N, followed by full warmup.
        data.modpara.nvmc_warmup = 2;
        data.modpara.nsite = 2;
        let mut words = Words(&[0; 26], 0);
        let samples = sample(
            &data,
            Some(Burn {
                labels: &[2, 3],
                unchanged: false,
            }),
            &mut words,
            |x| {
                if x == [0, 1] {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            },
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(samples, [vec![0, 1]]);
        assert_eq!(words.words_consumed(), 26);
    }

    #[test]
    fn spin_bridge_draws_and_sorts_only_on_available_moves() {
        let mut chain = Chain::new(&model(4, true)).unwrap();
        chain.spin = Some(1);
        let mut words = Words(&[10 << 26], 0);
        assert!(chain.propose(&[0, 6], &mut words).is_none());
        assert_eq!(words.words_consumed(), 1);
        let mut words = Words(&[20 << 26, 0, 0], 0);
        let (next, _) = chain.propose(&[6, 0], &mut words).unwrap();
        assert_eq!(next, [2, 4]);
        let mut words = Words(&[2 << 26, 1, 1, 1, 1], 0);
        let (added, ratio) = chain.propose(&[], &mut words).unwrap();
        assert_eq!(added, [1, 2, 5, 6]);
        assert!((ratio - 36.).abs() < 1e-14);
        // Global subset consumes a word for each label, including the last.
        let mut words = Words(&[0, 8, 7, 6, 5, 4, 3, 2, 1], 0);
        let (all, _) = chain.propose(&[6, 0], &mut words).unwrap();
        assert_eq!(all, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(words.words_consumed(), 9);
    }

    #[test]
    fn finite_spin_starts_select_permitted_sectors_and_draw_disjoint_singles() {
        let mut chain = Chain::new(&model(6, true)).unwrap();
        chain.spin = Some(2);
        chain.triplet = true;
        assert_eq!(chain.sectors(None, &|_| 0.0).unwrap(), [4, 8]);
        chain.requested = Some(6);
        assert!(chain.sectors(None, &|_| 0.0).is_err());
        chain.requested = Some(4);
        assert_eq!(chain.sectors(Some(8), &|_| 0.0).unwrap(), [8, 4]);
        let mut words = Words(&[0, 6, 5, 4, 3, 2, 1], 0);
        let labels = chain.initial_draw(8, &mut words);
        assert_eq!(labels, [0, 1, 2, 3, 6, 7, 10, 11]);
    }

    fn compare_c_chain(kind: &str) {
        use mvmc_expert_parsers::utils::{
            parameter_init::init_parameter, qp_weight::init_qp_weight,
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/gc_811")
            .join(kind);
        let mut data = mvmc_expert_parsers::parse_expert_mode_files_with_opt_trans(
            dir.join("namelist.def"),
            false,
        )
        .unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(data.modpara.rnd_seed as u32);
        init_parameter(&mut data, &mut rng).unwrap();
        assert!(
            crate::initial_params::read_initial_def(&mut data, dir.join("initial.def")).unwrap()
        );
        init_qp_weight(&mut data);
        let mut state = crate::run::state_from_data(&data).unwrap();
        if data.i_flg_orbital_general != 0 {
            crate::slater_update::update_slater_elm_fsz(&mut data, &mut state);
        } else {
            crate::slater_update::update_slater_elm(&mut data, &mut state);
        }
        let wave = super::super::wave::Wave::new(&data, &state.slater_matrix).unwrap();
        let samples = sample(&data, None, &mut rng, |x| wave.log_abs(x), &mut Vec::new()).unwrap();
        let states = std::fs::read_to_string(dir.join("expected/state.txt")).unwrap();
        let mut count = 0;
        for line in states
            .lines()
            .filter_map(|line| line.strip_prefix("SAMPLE "))
        {
            let mut fields = line.split_whitespace();
            let index = fields.next().unwrap().parse::<usize>().unwrap();
            assert_eq!(index, count);
            let n = fields.next().unwrap().parse::<usize>().unwrap();
            let expected = fields
                .take(n)
                .map(|s| s.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(samples[index], expected, "{kind} sample {index}");
            count += 1;
        }
        assert_eq!(count, samples.len());
        let tape = std::fs::read_to_string(dir.join("expected/rng.txt")).unwrap();
        let mut fields = tape.split_whitespace();
        assert_eq!(fields.next(), Some("draws"));
        assert_eq!(
            rng.words_consumed(),
            fields.next().unwrap().parse::<u128>().unwrap()
        );
        assert_eq!(fields.next(), Some("next624"));
        let mut next = [0; 624];
        rng.dump_rand32(&mut next);
        assert_eq!(
            next.as_slice(),
            fields
                .map(|s| s.parse::<u32>().unwrap())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn general_labels_and_rng_match_c() {
        compare_c_chain("general");
    }

    #[test]
    fn antiparallel_labels_and_rng_match_c() {
        compare_c_chain("ap");
    }
    #[test]
    fn finite_spin_labels_and_rng_match_c() {
        compare_c_chain("s1");
    }

    #[test]
    fn unchanged_finite_spin_restart_rejects_new_node_without_drawing() {
        let mut chain = Chain::new(&model(4, true)).unwrap();
        chain.spin = Some(1);
        let mut rng = Words(&[], 0);
        let err = chain
            .initialize(
                Some(Burn {
                    labels: &[0, 5],
                    unchanged: true,
                }),
                &mut rng,
                &|_| f64::NEG_INFINITY,
            )
            .unwrap_err();
        assert!(err.contains("without a pair-function change"));
        assert_eq!(rng.words_consumed(), 0);
    }
}
