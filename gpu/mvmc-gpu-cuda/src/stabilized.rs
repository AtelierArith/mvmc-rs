//! Bounded canonical Power-Lanczos driver for balanced sectors.
//! All canonical endpoint amplitudes and powers are generated on the device. Only
//! block totals and fitted coefficients cross the CPU fit boundary.
#[cfg(test)]
mod order;
pub(crate) mod potential;
pub(crate) mod split;
use std::path::Path;

use mvmc_core::lanczos::{StabilizedFit, StabilizedStatistics};
use mvmc_core::{ExpertModeData, VmcOptimizationState};
use tenferro_ext::raw_exec::{with_raw_exec, Arg};
use tenferro_gpu::cuda::CudaEngine;

macro_rules! canonical_source {
    ($sites:expr, $shared:expr) => {
        concat!(
            "constexpr int canonical_side = 2 * ",
            $sites,
            "; constexpr int canonical_shared = 2 * ",
            $shared,
            ";\n",
            include_str!("pfaffian_panel.cuh"),
            "\n",
            include_str!("resident_complex.cuh"),
            "\n",
            include_str!("stabilized_chain.cuh"),
            "\n",
            "#define CANONICAL_BOUNDS 1\n",
            include_str!("stabilized_moments.cuh"),
            "\n",
            include_str!("stabilized_bounds.cuh"),
            "\n",
            include_str!("stabilized_occupation.cuh"),
            "\n",
            include_str!("stabilized_pfaffian.cuh"),
            "\n",
            include_str!("stabilized_amplitudes.cu"),
            "\n",
            include_str!("stabilized_reduce.cuh"),
            "\n",
            include_str!("stabilized_ess.cuh"),
            "\n",
            include_str!("stabilized_measure.cu"),
            "\n",
            include_str!("stabilized_potential.cuh"),
            "\n",
            include_str!("stabilized_streamed.cu")
        )
    };
}
// A single packed complex Slater plane has 2 * (2 * sites)^2 doubles.
// Keep its dimensions within the signed 32-bit CUDA indexing contract.
pub(crate) const MAX_SITES: i64 = (i32::MAX as i64 / 8).isqrt();

// This dispatch budget covers both offset tables and every possible
// (destination, re, im) triple. It keeps each CUDA triple offset below
// i32::MAX even before Pauli exclusions and H′ destination merging.
fn independent_rows_fit(keys: usize, counts: [usize; 4]) -> bool {
    const BUDGET: usize = 512 * 1024 * 1024;
    let terms = counts.into_iter().fold(0usize, usize::saturating_add);
    let offsets = keys.saturating_add(1).saturating_mul(2);
    let triples = keys.saturating_mul(terms).saturating_mul(3);
    offsets.saturating_add(triples) <= BUDGET / size_of::<f64>()
}

// Each saved state contributes the two physical images at its own key.
fn check_independent_counter(max_row: usize, samples: usize) -> Result<(), String> {
    if max_row as u128 * 2 * samples as u128 > (1u128 << 53) {
        return Err("independent row term count exceeds exact double range".into());
    }
    Ok(())
}

#[test]
fn independent_row_bounds_cover_large_inputs_without_allocating_the_sector() {
    let keys = 924 * 924; // Nsite=12, Ne=6
    assert!(independent_rows_fit(keys, [1, 1, 1, 1]));
    assert!(!independent_rows_fit(keys, [1700, 0, 1, 0]));
    assert!(!independent_rows_fit(keys, [1, 0, 0, 1700]));
    assert!(!independent_rows_fit(keys, [usize::MAX, 1, 0, 0]));
    assert!(check_independent_counter(1 << 22, 1 << 30).is_ok());
    assert!(check_independent_counter((1 << 22) + 1, 1 << 30).is_err());
}

/// C checks the warm-up and each sweep separately, with size_t arithmetic.
pub(crate) fn proposal_schedule(
    p: &mvmc_expert_parsers::ModParaParameters,
) -> Result<(u64, u64), String> {
    let interval = u64::try_from(p.nvmc_interval)
        .ok()
        .and_then(|n| n.checked_mul(u64::try_from(p.nsite).ok()?))
        .filter(|&n| n > 0)
        .ok_or("invalid stabilized interval")?;
    let warm = u64::try_from(p.nvmc_warmup)
        .ok()
        .and_then(|n| n.checked_mul(interval))
        .ok_or("invalid stabilized warmup")?;
    Ok((warm, interval))
}

/// Both final kernels write four header words, then one complex energy per
/// block. Exclude the unused slots and the trailing effective sample count.
pub(crate) fn block_energies(
    result: &[f64],
    blocks: usize,
) -> Result<&[num_complex::Complex64], String> {
    let lanes = result
        .get(4..FINAL_LEN - 1)
        .and_then(|tail| tail.get(..blocks.checked_mul(2)?))
        .ok_or("invalid stabilized block energy range")?;
    crate::complex_pairs(lanes).map_err(crate::cuda_error)
}

#[test]
fn stabilized_block_energies_borrow_only_active_slots() {
    use num_complex::Complex64 as C;
    let mut result = [f64::NAN; FINAL_LEN];
    result[4..8].copy_from_slice(&[1., -2., -3., 4.]);
    result[FINAL_LEN - 1] = 5.;
    let values = block_energies(&result, 2).unwrap();
    assert_eq!(values, &[C::new(1., -2.), C::new(-3., 4.)]);
    assert_eq!(values.as_ptr(), result[4..].as_ptr().cast::<C>());
    assert!(block_energies(&result, 0).unwrap().is_empty());
    assert_eq!(
        block_energies(&result, MAX_BLOCKS).unwrap().len(),
        MAX_BLOCKS
    );
    assert!(block_energies(&[0.; FINAL_LEN + 2], MAX_BLOCKS + 1).is_err());
    assert!(block_energies(&result[..7], 2).is_err());
}

/// Append a contiguous complex [row, column, QP] batch, then its QP weights.
/// Both Slater tables already have the required column-major order. As in
/// StabilizedPlanes::element, real restarts use the projected real table.
pub(crate) fn pack_planes(
    model: &mut Vec<f64>,
    table: &mvmc_core::SlaterMatrixData,
    all_complex: bool,
    weights: &[num_complex::Complex64],
) -> Result<(), String> {
    model.reserve(2 * (table.slater_elm.len() + weights.len()));
    if all_complex {
        model.extend_from_slice(crate::interleaved(table.slater_elm.as_slice())?);
    } else {
        let real = table.slater_elm_real.as_slice();
        model.extend(real.iter().flat_map(|&re| [re, 0.]));
    }
    model.extend_from_slice(crate::interleaved(weights)?);
    Ok(())
}

#[test]
fn stabilized_plane_batch_matches_tenferro_column_major_layout() {
    use num_complex::Complex64 as C;
    use tenferro_tensor::TypedTensorView;
    let mut model = vec![-1.];
    let weights = [C::new(21., 22.), C::new(23., 24.)];
    let mut table = mvmc_core::SlaterMatrixData::zeros(2, 1, 1, true);
    for q in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let v = (1 + q * 4 + i * 2 + j) as f64;
                table.slater_elm.set(q, i, j, C::new(v, -v));
            }
        }
    }
    pack_planes(&mut model, &table, true, &weights).unwrap();
    let batch = TypedTensorView::from_col_major(&[2, 2, 2, 2], &model[1..17]).unwrap();
    // Component, row, column, QP. All sentinels are small exact integers.
    for (q, rows) in [[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]
        .into_iter()
        .enumerate()
    {
        for (row, values) in rows.into_iter().enumerate() {
            for (col, v) in values.into_iter().enumerate() {
                assert_eq!(batch.get(&[0, row, col, q]), Some(&v));
                assert_eq!(batch.get(&[1, row, col, q]), Some(&-v));
            }
        }
    }
    assert_eq!(&model[17..], &[21., 22., 23., 24.]);
}

#[test]
fn stabilized_real_planes_use_projected_table_and_zero_imaginary_lanes() {
    use num_complex::Complex64 as C;
    let mut table = mvmc_core::SlaterMatrixData::zeros(1, 1, 1, false);
    table.slater_elm.as_mut_slice().fill(C::new(99., -8.));
    table.slater_elm_real.set(0, 0, 1, -3.);
    table.slater_elm_real.set(0, 1, 0, 3.);
    let mut model = vec![9.];
    pack_planes(&mut model, &table, false, &[C::ONE]).unwrap();
    assert_eq!(model, [9., 0., 0., 3., 0., -3., 0., 0., 0., 1., 0.]);
}

// Cache the usual NVRTC source classes. Above 512 sites size the mask
// and orbital lists for the actual input, retaining the 24x24 shared
// matrix and the 32 KiB cap on the two Pfaffian vectors.
macro_rules! stabilized_kernel {
    ($sites:expr, $source:ident) => {{
        use std::borrow::Cow;
        let sites = $sites;
        match sites {
            1..=16 => (Cow::Borrowed($source!(16, 16)), 16),
            17..=24 => (Cow::Borrowed($source!(24, 24)), 24),
            25..=32 => (Cow::Borrowed($source!(32, 24)), 24),
            33..=64 => (Cow::Borrowed($source!(64, 24)), 24),
            65..=128 => (Cow::Borrowed($source!(128, 24)), 24),
            129..=256 => (Cow::Borrowed($source!(256, 20)), 20),
            257..=512 => (Cow::Borrowed($source!(512, 12)), 12),
            _ => (
                Cow::Owned(format!(
                    "constexpr int stabilized_sites = {sites};\n{}",
                    $source!("stabilized_sites", 12)
                )),
                12,
            ),
        }
    }};
}
pub(crate) use stabilized_kernel;

pub(crate) fn canonical_kernel(sites: i32) -> (std::borrow::Cow<'static, str>, i32) {
    stabilized_kernel!(sites, canonical_source)
}
const KERNELS: &[&str] = &[
    "stabilized_base",
    "stabilized_powers",
    "measure_stabilized",
    "final_stabilized",
    "streamed_stabilized",
    "combine_stabilized_pilot",
    "reduce_stabilized",
];
const MAX_BLOCKS: usize = 16;

const FINAL_LEN: usize = 4 + 2 * MAX_BLOCKS + 1;

pub(crate) struct Bins {
    first: i64,
    count: i64,
    pub(crate) base_seed: u32,
    independent: bool,
}

impl Bins {
    pub(crate) fn new(data: &ExpertModeData) -> Result<Self, String> {
        let p = &data.modpara;
        mvmc_core::validation::validate_sr_controls(p)?;
        if !(1..=i64::from(i32::MAX)).contains(&p.nsplit_size) {
            return Err("NSplitSize must be a positive 32-bit integer".into());
        }
        let base_seed = crate::resolve_resident_seed(p.rnd_seed, None)?;
        // C vmcmain.c:1528 and CPU PhysCal perform no iterations for
        // nonpositive counts. Validate the last index only for nonempty runs.
        let first = p.n_data_idx_start;
        let count = p.n_data_qty_smp.max(0);
        if count > 0 {
            first
                .checked_add(count - 1)
                .ok_or("stabilized output index overflow")?;
        }
        Ok(Self {
            first,
            count,
            base_seed,
            independent: data.independent_lanczos(),
        })
    }
    pub(crate) fn seed(&self, index: i64) -> u64 {
        mvmc_core::lanczos::stabilized_seed(i64::from(self.base_seed), index, self.independent)
    }
    pub(crate) fn block_layout(
        &self,
        samples: usize,
        chains: usize,
    ) -> Result<(usize, usize), String> {
        // C checks the sample partition inside the bin loop. An empty
        // range needs no samples or blocks, but still needs valid chains.
        if self.count == 0 && chains > 0 {
            return Ok((0, 0));
        }
        StabilizedFit::block_layout(samples, chains, self.independent)
    }

    pub(crate) fn execution_seed(&self, index: Option<i64>) -> Result<u64, String> {
        match index {
            Some(i) if self.count > 0 => Ok(self.seed(i)),
            _ => self.single(),
        }
    }

    pub(crate) fn single(&self) -> Result<u64, String> {
        if self.count == 0 {
            return Err("no stabilized bins to report".into());
        }
        if self.count > 1 {
            return Err("multiple stabilized bins require run_bins".into());
        }
        Ok(self.seed(self.first))
    }
    pub(crate) fn indices(&self) -> impl Iterator<Item = i64> + '_ {
        (0..self.count).map(|offset| self.first + offset)
    }
}

/// Canonical PhysCal with one or more chains sharing each bin fit.
pub struct CanonicalLanczos {
    ns: i32,
    ne: i32,
    spin: bool,
    pub(crate) keys: usize,
    pub(crate) streamed: bool,
    rows_offset: usize,
    index_offset: usize,
    stride: i32,
    chains: usize,
    samples: usize,
    blocks: usize,
    warm: u64,
    interval: u64,
    d: usize,
    bins: crate::stabilized::Bins,
    nq: i32,
    independent: bool,
    packed: Vec<f64>,
}

/// Estimates and diagnostics of the coefficient and final chains.
pub struct CanonicalReport {
    pub chains: usize,
    /// Samples per chain.
    pub samples: usize,
    pub blocks: usize,
    pub fit: StabilizedFit,
    pub statistics: StabilizedStatistics,
    pub effective_samples: f64,
    pub tau_int: f64,
    pub streamed_row_terms: Option<i64>,
}

impl CanonicalReport {
    /// The same report written by CPU PhysCal.
    pub fn format_report(&self) -> String {
        self.fit.format_report(
            &self.statistics,
            self.chains,
            self.samples,
            self.effective_samples,
            self.streamed_row_terms,
        )
    }
}

#[derive(Default)]
pub(crate) struct Diagnostics {
    pub trace: Vec<u64>,
    #[cfg(test)]
    pub first_chain_energy: Option<Vec<f64>>,
    /// Shared compact table or the first chain’s streamed columns.
    pub powers: Vec<f64>,
    pub scales: Vec<f64>,
    pub matrices: Vec<num_complex::Complex64>,
}

impl CanonicalLanczos {
    /// Resolved seed shared by all chains and bins, before domain separation.
    pub fn base_seed(&self) -> u32 {
        self.bins.base_seed
    }

    pub(crate) fn trace_width(&self) -> usize {
        (2 * self.ns as usize).div_ceil(64) + 2
    }

    /// Prepare an Expert namelist and optimized-parameter restart. The
    /// declaration in the input determines the real or complex mode.
    pub fn from_namelist(
        namelist: impl AsRef<Path>,
        restart: impl AsRef<Path>,
    ) -> Result<Self, String> {
        Self::from_input(
            mvmc_core::ExpertInput::parse_namelist(namelist)?,
            restart.as_ref(),
        )
    }

    /// Prepare from an already parsed Expert namelist.
    pub fn from_input(input: mvmc_core::ExpertInput, restart: &Path) -> Result<Self, String> {
        Self::from_input_with_chains(input, restart, 1)
    }

    /// Simulate one independent RNG stream per C rank group on one device.
    /// NVMCSample applies separately to each chain. C gathers the group's
    /// QP components in plane order. Each device block already has all planes.
    pub fn from_input_with_chains(
        input: mvmc_core::ExpertInput,
        restart: &Path,
        chains: usize,
    ) -> Result<Self, String> {
        let (data, _, model) = input.load_fixed_phys_cal_with_model(restart)?;
        Self::build(data, model, 1024, chains)
    }

    #[cfg(test)]
    pub(crate) fn prepare(data: ExpertModeData) -> Result<Self, String> {
        Self::prepare_with_limit(data, 1024)
    }

    #[cfg(test)]
    pub(crate) fn prepare_with_limit(data: ExpertModeData, limit: usize) -> Result<Self, String> {
        Self::prepare_chains(data, limit, 1)
    }

    #[cfg(test)]
    pub(crate) fn prepare_chains(
        data: ExpertModeData,
        limit: usize,
        chains: usize,
    ) -> Result<Self, String> {
        Self::build(data, None, limit, chains)
    }

    fn build(
        mut data: ExpertModeData,
        model: Option<mvmc_core::lanczos::ClassicHamiltonian>,
        limit: usize,
        chains: usize,
    ) -> Result<Self, String> {
        let independent = data.independent_lanczos();
        let m = &data.modpara;
        if m.vmc_calc_mode != 1
            || m.lanczos_mode != 1
            || m.lanczos_estimator_mode != 1
            || !(1..=2).contains(&m.lanczos_step)
            || (independent && m.lanczos_step != 1)
        {
            return Err(
                "expected stabilized PhysCal order one or two, independent operators require order one".into(),
            );
        }
        mvmc_core::validation::validate_canonical_krylov_path(m)?;
        let spin = m.nex_update_path == 2;
        if !(2..=MAX_SITES).contains(&m.nsite)
            || !(1..m.nsite).contains(&m.nelec)
            || (spin && (m.nlocspin != m.nsite || 2 * m.nelec != m.nsite))
            || (!spin && m.nlocspin != 0)
            || m.two_sz != 0
            || m.grand_canonical
            || data.i_flg_orbital_general != 0
            || m.nsp_gauss_leg < 1
            || m.nmp_trans == 0
        {
            return Err("requires 2..16383 sites, balanced normal orbitals, mobile electrons or a pure spin sector".into());
        }
        let ns = m.nsite as usize;
        let ne = m.nelec as usize;
        // For mobile electrons, pair independent spin masks. In a pure
        // spin configuration the down mask is the complement of the up
        // mask. Exchange and diagonal terms preserve this subspace.
        // Streaming needs neither a rank map nor a binomial coefficient.
        // At large fillings even the number of masks overflows usize.
        let stride = if ns > 20 || limit == 0 {
            0
        } else {
            (1..=ne.min(ns - ne)).fold(1usize, |v, i| v * (ns + 1 - i) / i)
        };
        let sector = if spin {
            stride
        } else {
            stride.saturating_mul(stride)
        };
        let streamed = stride == 0
            || (!spin && stride > limit)
            || (independent
                && !independent_rows_fit(
                    sector,
                    [
                        data.transfer_terms.len(),
                        data.inter_all_terms.len(),
                        data.ls_transfer_terms.len(),
                        data.ls_inter_all_terms.len(),
                    ],
                ));
        let keys = if streamed { 0 } else { sector };
        let mask_count = if streamed { 0 } else { 1usize << ns };
        let masks: Vec<_> = (0..mask_count)
            .filter(|m| m.count_ones() as usize == ne)
            .collect();
        let mut rank = vec![usize::MAX; mask_count];
        for (i, &bits) in masks.iter().enumerate() {
            rank[bits] = i;
        }
        let full = mask_count.saturating_sub(1) as u64;
        let word = |key: usize| {
            let up = masks[key % stride] as u64;
            let down = if spin {
                full ^ up
            } else {
                masks[key / stride] as u64
            };
            up | (down << ns)
        };
        let index = |bits: u64| {
            let up = rank[(bits & full) as usize];
            if spin {
                // Never fold a charge excitation onto a spin-only row.
                return (up < stride && (bits >> ns) == (full ^ (bits & full))).then_some(up);
            }
            let down = *rank.get((bits >> ns) as usize)?;
            (up < stride && down < stride).then(|| up + stride * down)
        };
        let samples = usize::try_from(m.nvmc_sample).map_err(|_| "negative sample count")?;
        // Global block boundaries and offsets are signed device indices.
        let bins = crate::stabilized::Bins::new(&data)?;
        let (total, blocks) = bins.block_layout(samples, chains)?;
        if total > i32::MAX as usize {
            return Err("NVMCSample × chains exceeds the CUDA index range".into());
        }
        let (warm, interval) = proposal_schedule(m)?;
        // For normal orbitals on path 2, C permits exchange alone. The
        // stabilized sampler retains its own proposal law and draw order.
        mvmc_expert_parsers::validate_update_weights(&data)?;
        let projection = data.projection_layout();
        if data.backflow.is_some()
            || !data.rbm_params.is_empty()
            || !data.pair_hop_terms.is_empty()
            || (independent && !data.coulomb_intra_terms.is_empty())
            || !data.n_body_inter_all.is_empty()
            || !data.anomalous_terms.is_empty()
        {
            return Err("unsupported stabilized canonical interaction or correlator".into());
        }
        let d = m.lanczos_step as usize + 1;
        // C NQPFull repeats the fixed spin/momentum planes for each
        // optimized translation. Check the declaration before Slater setup
        // so its sector count and the restart weight count cannot diverge.
        let sectors = data.count_opt_trans_parameters().max(1);
        if usize::try_from(data.n_qp_opt_trans) != Ok(sectors) {
            return Err("inconsistent stabilized OptTrans sector count".into());
        }
        let nq = m
            .nmp_trans
            .unsigned_abs()
            .checked_mul(m.nsp_gauss_leg as u64)
            .and_then(|n| n.checked_mul(sectors as u64))
            .filter(|&n| n <= (i32::MAX as usize / (4 * ns * ns).max(1024)) as u64)
            .ok_or("invalid projection plane count")? as usize;
        if spin && m.lanczos_step == 2 && nq != 1 {
            return Err("NLanczosStep=2 pure-spin mode currently requires NQPFull=1".into());
        }
        if !independent {
            // Reuse the tables validated during restart loading. Direct tests
            // construct models without going through the file reader.
            let mut model = match model {
                Some(model) => model,
                None => mvmc_core::lanczos::ClassicHamiltonian::new(&data)?,
            };
            model.swap_terms(&mut data);
        }
        // Compact rows contain the diagonal in destination order, so only
        // the projection needs a separate entry per key.
        let diagonal = (!independent).then(|| mvmc_core::lanczos::ClassicDiagonal::new(&data));
        let classic = (!independent).then(|| mvmc_core::lanczos::ClassicRows::new(&data));
        let basis = independent.then(|| mvmc_core::lanczos::IndependentRows::new(&data));
        let mut packed = vec![0.; keys];
        mvmc_core::qp::init_qp_weight(&mut data);
        let all_complex = mvmc_core::get_all_complex_flag(&data)?;
        let mut state = VmcOptimizationState::zeros(
            ns,
            ne,
            projection.n_proj,
            data.count_variational_parameters(),
            nq,
            0,
            all_complex,
            false,
        );
        state.validate_declared_mode(&data)?;
        mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        let planes = mvmc_core::lanczos::StabilizedPlanes::new(&data, &state)?;
        pack_planes(
            &mut packed,
            &state.slater_matrix,
            all_complex,
            planes.weights(),
        )?;
        let rows_offset = packed.len();
        let index_offset = if streamed {
            let terms = pack_strings(&data, ns, None, classic.as_ref(), &mut packed)?;
            if independent {
                // Two images per measured sample. Bound the exact counter
                // before any occupation-dependent exclusions.
                check_independent_counter(terms, total)?;
                pack_strings(&data, ns, basis.as_ref(), None, &mut packed)?;
            }
            // Independent operators include all contributions in their strings.
            let terms = diagonal.as_ref().map_or(&[][..], |d| d.terms());
            potential::pack(&data, &mut packed, terms)?;
            0
        } else {
            let mut counts = vec![0; projection.n_proj];
            let mut num = vec![0; 2 * ns];
            // Use the CPU operator visitor for signs, Pauli zeros and ordering.
            // For each matrix, keys + 1 offsets index (key, real, imaginary) triples.
            // The H' row follows H in the independent basis.
            for prime in [false, true].into_iter().take(1 + usize::from(independent)) {
                let start = packed.len();
                packed.resize(start + keys + 1, 0.);
                let mut terms = 0usize;
                let mut max_row = 0usize;
                for key in 0usize..keys {
                    let before = terms;
                    let bits = word(key);
                    let sites: Vec<_> = (0..2 * ns).filter(|i| bits & (1 << i) != 0).collect();
                    let mut invalid = false;
                    if !prime {
                        for (j, x) in num.iter_mut().enumerate() {
                            *x = ((bits >> j) & 1) as i64;
                        }
                        mvmc_core::sampling::make_proj_cnt(&mut counts, &num, &data);
                        packed[key] = mvmc_core::sampling::log_proj_val(&counts, &data);
                    }
                    let append = |other: &[usize], z: num_complex::Complex64| {
                        let target = other.iter().fold(0u64, |m, &i| m | (1 << i));
                        if let Some(row) = index(target) {
                            packed.extend([row as f64, z.re, z.im]);
                            terms += 1;
                        } else {
                            invalid = true;
                        }
                    };
                    if let (Some(rows), Some(diagonal)) = (&classic, &diagonal) {
                        rows.visit_row(&sites, diagonal.evaluate(&num)?, append);
                    } else if prime {
                        basis.as_ref().unwrap().visit_row(&sites, append)?;
                    } else {
                        mvmc_core::lanczos::visit_canonical_row(&data, &sites, false, append);
                    }
                    if invalid || terms > (i32::MAX / 3) as usize {
                        return Err(
                        "operator row exceeds the balanced canonical sector or device index range"
                            .into(),
                    );
                    }
                    max_row = max_row.max(terms - before);
                    packed[start + key + 1] = terms as f64;
                }
                if independent && !prime {
                    check_independent_counter(max_row, total)?;
                }
            }
            // Keep the rank and inverse maps in the single resident upload.
            let index_offset = packed.len();
            packed.extend(
                rank.into_iter()
                    .map(|i| if i < stride { i as f64 } else { -1. }),
            );
            packed.extend(masks.into_iter().map(|m| m as f64));
            index_offset
        };
        if !packed.iter().all(|x| x.is_finite()) {
            return Err("nonfinite canonical input".into());
        }
        Ok(Self {
            ns: ns as i32,
            ne: ne as i32,
            spin,
            keys: if streamed { samples } else { keys },
            streamed,
            rows_offset,
            index_offset,
            stride: stride as i32,
            samples,
            chains,
            blocks,
            warm,
            interval,
            d,
            bins,
            nq: nq as i32,
            independent,
            packed,
        })
    }

    /// Run the canonical chains and fit the block moments with tenferro.
    pub fn run(&self, engine: &mut CudaEngine) -> Result<CanonicalReport, String> {
        self.execute(engine, None, None)
    }

    /// Stream completed reports in C file-index order, stopping on the first error.
    pub fn run_bins(
        &self,
        engine: &mut CudaEngine,
        mut write: impl FnMut(i64, CanonicalReport) -> Result<(), String>,
    ) -> Result<(), String> {
        for index in self.bins.indices() {
            let report = self
                .execute(engine, Some(index), None)
                .map_err(|e| format!("stabilized bin {index}: {e}"))?;
            write(index, report)?;
        }
        Ok(())
    }

    pub(crate) fn execute(
        &self,
        engine: &mut CudaEngine,
        index: Option<i64>,
        diagnostics: Option<&mut Diagnostics>,
    ) -> Result<CanonicalReport, String> {
        self.execute_worker(engine, index, diagnostics, None)
            .map(Option::unwrap)
    }

    fn execute_worker(
        &self,
        engine: &mut CudaEngine,
        index: Option<i64>,
        mut diagnostics: Option<&mut Diagnostics>,
        mut worker: Option<split::Worker>,
    ) -> Result<Option<CanonicalReport>, String> {
        use split::FitChannel;
        let peer = worker.as_ref().is_some_and(split::Worker::is_peer);
        let shared_chain = self.streamed && self.chains == 1 && worker.is_some();
        let block_range = if shared_chain {
            mvmc_core::parallel::partition_range(self.blocks, 2, usize::from(peer))
        } else {
            0..self.blocks
        };
        let chains = if self.streamed && worker.is_some() && !shared_chain {
            mvmc_core::parallel::partition_range(self.chains, 2, usize::from(peer))
        } else {
            0..self.chains
        };
        let seed = self.bins.execution_seed(index)?;
        let mut matrices = vec![num_complex::Complex64::ZERO; self.blocks * 3 * self.d * self.d];
        // Compile the larger shared matrix only for sectors that use it.
        let (mut source, shared_ne) = canonical_kernel(self.ns);
        if self.streamed && self.independent {
            source
                .to_mut()
                .insert_str(0, "#define MVMC_INDEPENDENT_CHAIN\n");
        }
        let total = self.chains * self.samples;
        let trace_len = 2 * total * self.trace_width();
        let grid = (self.chains as u32, 1, 1);
        let width = (total / self.blocks) as i32;
        let separate_pilot = self.chains > 1 && !self.independent;
        // One block visits one endpoint at a time. Reuse a single complex
        // matrix after the sampled powers when the occupied block is too
        // large for static shared memory. Each operator preserves its order.
        let scratch = if self.ne > shared_ne {
            2 * (2 * self.ne as usize).pow(2)
        } else {
            0
        };
        // Four powers with phase, log magnitude and log error radius.
        let power_stride = self.keys * 16 + scratch;
        let power_len = if self.streamed {
            power_stride * self.chains
        } else {
            power_stride
        };
        let series_len = if self.streamed {
            total
        } else {
            total + self.chains * 3 * self.keys
        };
        let matrix_len = 2 * matrices.len();
        let reduction = |ptr, length, final_phase| {
            [
                Arg::P(ptr),
                Arg::I(self.chains as i32),
                Arg::I(length),
                Arg::I(final_phase),
                Arg::I(self.independent.into()),
            ]
        };
        // Use more warps for large trailing matrices. stabilized_ess holds up to 256 lags.
        let streamed_threads = if self.ne >= 32 { 256 } else { 32 };
        // A streamed block retains only the sampled columns and guides.
        // A null coefficient pointer selects the pilot and coefficient chain.
        let streamed_args =
            |model, powers, series, trace, output, blocks, coeff, checkpoint, pilot| {
                [
                    Arg::I(self.d as i32),
                    Arg::I(self.samples as i32),
                    Arg::L(self.warm as i64),
                    Arg::L(self.interval as i64),
                    Arg::I(width),
                    Arg::I(self.ns),
                    Arg::I(self.ne),
                    Arg::I(self.nq),
                    Arg::I(self.spin.into()),
                    Arg::L(seed as i64),
                    Arg::P(model),
                    Arg::P(powers),
                    Arg::P(series),
                    Arg::P(trace),
                    Arg::P(output),
                    Arg::P(blocks),
                    Arg::P(coeff),
                    Arg::P(checkpoint),
                    Arg::I(pilot),
                    Arg::L(power_stride as i64),
                    Arg::I(chains.start as i32),
                    Arg::I(chains.end as i32),
                    Arg::I(block_range.start as i32),
                    Arg::I(block_range.end as i32),
                ]
            };
        let (powers, trace, output, coeff, series, model) =
            with_raw_exec(engine, "stabilized.measure", |exec| {
                let module = super::load_module(exec, &source, KERNELS)?;
                // SAFETY: the packed model outlives this synchronizing scope.
                let model = unsafe { exec.upload_f64(&self.packed)? };
                let powers = exec.alloc_f64(power_len)?;
                let series = exec.alloc_f64(series_len)?;
                // Occupation words, SplitMix state and draw count.
                let checkpoint = separate_pilot
                    .then(|| exec.alloc_bytes(self.trace_width() * 8 * self.chains))
                    .transpose()?;
                let checkpoint_ptr = checkpoint
                    .as_ref()
                    .map(|c| exec.ptr(c))
                    .transpose()?
                    .unwrap_or(0);
                let trace = diagnostics
                    .is_some()
                    .then(|| exec.alloc_bytes(trace_len * 8))
                    .transpose()?;
                let output = exec.alloc_f64(FINAL_LEN * self.chains)?;
                let blocks = exec.alloc_f64(matrix_len * self.chains)?;
                let coeff = exec.alloc_f64(2 * self.d)?;
                // SAFETY: one warp per occupation key, then one thread per sparse row.
                // All keys have four (complex phase, log magnitude) triples.
                // Only the balanced keys participate. The block output holds
                // 4..16 sets of three complex d by d matrices per chain. Each
                // sampled chain has a disjoint series, result and optional
                // checkpoint. Streamed powers use a separate stride per chain.
                unsafe {
                    let trace_ptr = trace
                        .as_ref()
                        .map(|b| exec.ptr(b))
                        .transpose()?
                        .unwrap_or(0);
                    if !self.streamed {
                        self.build_table(
                            exec,
                            &module,
                            &model,
                            &powers,
                            worker
                                .take()
                                .map(|mut worker| (0, worker.link.take().unwrap())),
                        )?;
                        for level in 0..self.d {
                            exec.launch(
                                module.function("stabilized_powers")?,
                                (self.keys.div_ceil(256) as u32, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(exec.ptr(&model)?),
                                    Arg::I(self.nq),
                                    Arg::I(self.ns),
                                    Arg::I(self.keys as i32),
                                    Arg::I(self.independent.into()),
                                    Arg::I(level as i32),
                                    Arg::P(exec.ptr(&powers)?),
                                ],
                            )?;
                        }
                    }
                    // A second launch supplies the grid-wide pilot barrier. The
                    // single-chain path retains its fused pilot and measurement.
                    for pilot in (0..=i32::from(separate_pilot)).rev() {
                        if self.streamed {
                            exec.launch(
                                module.function("streamed_stabilized")?,
                                grid,
                                streamed_threads,
                                0,
                                &streamed_args(
                                    exec.ptr(&model)?,
                                    exec.ptr(&powers)?,
                                    exec.ptr(&series)?,
                                    trace_ptr,
                                    exec.ptr(&output)?,
                                    exec.ptr(&blocks)?,
                                    0,
                                    checkpoint_ptr,
                                    pilot,
                                ),
                            )?;
                        } else {
                            exec.launch(
                                module.function("measure_stabilized")?,
                                grid,
                                256,
                                0,
                                &[
                                    Arg::I(self.d as i32),
                                    Arg::I(self.samples as i32),
                                    Arg::L(self.warm as i64),
                                    Arg::L(self.interval as i64),
                                    Arg::I(width),
                                    Arg::P(exec.ptr(&series)?),
                                    Arg::I(self.ns),
                                    Arg::I(self.ne),
                                    Arg::I(self.spin.into()),
                                    Arg::I(self.stride),
                                    Arg::P(exec.ptr(&model)? + 8 * self.index_offset as u64),
                                    Arg::L(seed as i64),
                                    Arg::P(exec.ptr(&powers)?),
                                    Arg::P(trace_ptr),
                                    Arg::P(exec.ptr(&output)?),
                                    Arg::P(exec.ptr(&blocks)?),
                                    Arg::P(if self.independent {
                                        exec.ptr(&model)? + self.rows_offset as u64 * 8
                                    } else {
                                        0
                                    }),
                                    Arg::P(checkpoint_ptr),
                                    Arg::I(pilot),
                                ],
                            )?;
                        }
                        if pilot == 1 {
                            if let Some(w) = &mut worker {
                                w.exchange(exec, &output, true, self.chains)?;
                            }
                            exec.launch(
                                module.function("combine_stabilized_pilot")?,
                                (1, 1, 1),
                                32,
                                0,
                                &[
                                    Arg::P(exec.ptr(&output)?),
                                    Arg::I(self.chains as i32),
                                    Arg::I(self.samples as i32),
                                    Arg::I(FINAL_LEN as i32),
                                    Arg::I(4),
                                ],
                            )?;
                        }
                    }
                    if let Some(w) = &mut worker {
                        w.exchange(
                            exec,
                            &blocks,
                            false,
                            if shared_chain {
                                self.blocks
                            } else {
                                self.chains
                            },
                        )?;
                    }
                    if !peer {
                        if self.chains > 1 {
                            exec.launch(
                                module.function("reduce_stabilized")?,
                                (1, 1, 1),
                                256,
                                0,
                                &reduction(exec.ptr(&blocks)?, matrix_len as i32, 0),
                            )?;
                        }
                        exec.download(&mut matrices, exec.ptr(&blocks)?)?;
                    }
                }
                Ok((powers, trace, output, coeff, series, model))
            })
            .map_err(crate::cuda_error)?;
        let (fit, coefficients) =
            if let Some(FitChannel::Peer(rx)) = worker.as_ref().map(|w| &w.side) {
                (None, rx.recv().map_err(|_| "stabilized root fit failed")?)
            } else {
                let fit = if self.independent {
                    StabilizedFit::from_independent_blocks(&matrices)?
                } else {
                    StabilizedFit::from_blocks(self.d, &matrices)?
                };
                if let Some(FitChannel::Root(tx)) = worker.as_ref().map(|w| &w.side) {
                    tx.send(fit.coeff.clone())
                        .map_err(|_| "stabilized peer closed")?;
                }
                let coefficients = fit.coeff.clone();
                (Some(fit), coefficients)
            };
        let mut values = [0.; FINAL_LEN];
        with_raw_exec(engine, "stabilized.final", |exec| {
            let module = super::load_module(exec, &source, KERNELS)?;
            // SAFETY: the d fitted coefficients and held pilot scales
            // produce up to 16 complex energies and an effective sample count.
            // Each trace row has the occupation words, RNG state and draw count.
            unsafe {
                exec.upload(exec.ptr(&coeff)?, &coefficients)?;
                let trace_ptr = trace
                    .as_ref()
                    .map(|b| exec.ptr(b))
                    .transpose()?
                    .unwrap_or(0);
                if self.streamed {
                    exec.launch(
                        module.function("streamed_stabilized")?,
                        grid,
                        streamed_threads,
                        0,
                        &streamed_args(
                            exec.ptr(&model)?,
                            exec.ptr(&powers)?,
                            exec.ptr(&series)?,
                            trace_ptr,
                            exec.ptr(&output)?,
                            0,
                            exec.ptr(&coeff)?,
                            0,
                            0,
                        ),
                    )?;
                } else {
                    exec.launch(
                        module.function("final_stabilized")?,
                        grid,
                        256,
                        0,
                        &[
                            Arg::I(self.d as i32),
                            Arg::I(self.samples as i32),
                            Arg::L(self.warm as i64),
                            Arg::L(self.interval as i64),
                            Arg::I(width),
                            Arg::P(exec.ptr(&series)?),
                            Arg::I(self.ns),
                            Arg::I(self.ne),
                            Arg::I(self.spin.into()),
                            Arg::I(self.stride),
                            Arg::P(exec.ptr(&model)? + 8 * self.index_offset as u64),
                            Arg::L(seed as i64),
                            Arg::P(exec.ptr(&powers)?),
                            Arg::P(trace_ptr),
                            Arg::P(exec.ptr(&output)?),
                            Arg::P(exec.ptr(&coeff)?),
                            Arg::I(self.independent.into()),
                            Arg::P(exec.ptr(&model)? + 8 * self.rows_offset as u64),
                        ],
                    )?;
                }
                if let Some(w) = &mut worker {
                    if shared_chain {
                        w.energies(exec, &output, self.blocks)?;
                    } else {
                        w.exchange(exec, &output, false, self.chains)?;
                        if let Some(trace) = &trace {
                            w.exchange(exec, trace, false, self.chains)?;
                        }
                    }
                    if peer {
                        return Ok(());
                    }
                }
                if self.chains > 1 {
                    exec.launch(
                        module.function("reduce_stabilized")?,
                        (1, 1, 1),
                        256,
                        0,
                        &reduction(exec.ptr(&output)?, FINAL_LEN as i32, 1),
                    )?;
                }
                exec.download(&mut values, exec.ptr(&output)?)?;
                if let (Some(diag), Some(trace)) = (diagnostics.take(), trace.as_ref()) {
                    diag.trace.resize(trace_len, 0);
                    #[cfg(test)]
                    if let Some(energy) = &mut diag.first_chain_energy {
                        energy.resize(self.samples, 0.);
                        exec.download(energy, exec.ptr(&series)?)?;
                    }
                    let mut bounded = vec![0.; self.keys * 16];
                    exec.download(&mut diag.trace, exec.ptr(trace)?)?;
                    exec.download(&mut bounded, exec.ptr(&powers)?)?;
                    diag.powers = bounded
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|v| &v[..3])
                        .copied()
                        .collect();
                    diag.scales = values[..self.d + 1].to_vec();
                    diag.matrices = matrices;
                }
            }
            Ok(())
        })
        .map_err(crate::cuda_error)?;
        let Some(fit) = fit else {
            return Ok(None);
        };
        let effective_samples = values[FINAL_LEN - 1];
        if self.independent && (effective_samples.is_nan() || !values[3].is_finite()) {
            return Err("independent power-Lanczos failed: nonfinite value".into());
        }
        if effective_samples.is_nan() {
            return Err("stabilized power-Lanczos amplitude failure".into());
        }
        if !effective_samples.is_finite() || effective_samples <= 0. {
            return Err("failed stabilized final chain".into());
        }
        let statistics = fit.statistics(block_energies(&values, self.blocks)?, total)?;
        Ok(Some(CanonicalReport {
            chains: self.chains,
            samples: self.samples,
            blocks: self.blocks,
            fit,
            statistics,
            effective_samples,
            streamed_row_terms: self.independent.then_some(values[3] as i64),
            tau_int: 0.5 * total as f64 / effective_samples,
        }))
    }
}

// Each record holds two ordered bra moves (zero indices pad a single move)
// and a complex coefficient. The device computes parity after each removal.
fn pack_strings(
    data: &ExpertModeData,
    ns: usize,
    basis: Option<&mvmc_core::lanczos::IndependentRows>,
    classic: Option<&mvmc_core::lanczos::ClassicRows>,
    packed: &mut Vec<f64>,
) -> Result<usize, String> {
    let start = packed.len();
    packed.push(0.);
    let mut invalid = false;
    let mut append = |ops: &[(usize, usize)], z: num_complex::Complex64, first: bool| {
        // Only classic rows use a zero first move to mark the diagonal.
        if classic.is_some() && ops.is_empty() {
            packed.extend([0.; 6]);
            return;
        }
        if z == num_complex::Complex64::ZERO {
            return;
        }
        // Use one-based orbital labels. Zero denotes an absent second move.
        let mut moves = [0.; 4];
        let mut balance = 0;
        for (pair, &(a, b)) in moves.as_chunks_mut::<2>().0.iter_mut().zip(ops) {
            if a >= 2 * ns || b >= 2 * ns {
                invalid = true;
                return;
            }
            balance += (a / ns) as i32 - (b / ns) as i32;
            pair[0] = (a + 1) as f64;
            pair[1] = (b + 1) as f64;
        }
        invalid |= balance != 0 || !(1..=2).contains(&ops.len());
        // Negative first labels continue the preceding H′ destination.
        if !first {
            moves[0] = -moves[0];
        }
        packed.extend(moves);
        packed.extend([z.re, z.im]);
    };
    if let Some(rows) = classic {
        for (ops, z) in rows.terms() {
            append(ops, z, true);
        }
    } else if let Some(rows) = basis {
        for (first, ops, z) in rows.terms() {
            append(ops, z, first);
        }
    } else {
        mvmc_core::lanczos::visit_canonical_terms(data, false, |ops, z| append(ops, z, true));
    }
    let len = packed.len() - start - 1;
    if invalid || len > i32::MAX as usize {
        return Err("invalid streamed balanced operator".into());
    }
    packed[start] = (len / 6) as f64;
    Ok(len / 6)
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_ess_uses_the_chain_mean_beyond_the_first_warp() {
    use tenferro_gpu::cuda::cuda_devices;

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let source = canonical_kernel(65).0.into_owned()
        + r#"
extern "C" __global__ void ramp_ess(double* result) {
  __shared__ double series[128];
  if (blockIdx.x == 1) {
    if (threadIdx.x < 64) series[threadIdx.x] = -1.7;
    __syncthreads();
    stabilized_ess(64, series, -1.7000000000000017, result + 37);
    return;
  }
  if (blockIdx.x == 2) {
    constexpr double eps = 2.220446049250313e-16;
    if (threadIdx.x < 8) series[threadIdx.x] = threadIdx.x < 4 ? -eps : eps;
    __syncthreads();
    stabilized_ess(8, series, 0., result + 74);
    return;
  }
  if (threadIdx.x < 128) series[threadIdx.x] = threadIdx.x + 1;
  __syncthreads();
  const double mean = streamed_broadcast(threadIdx.x ? 0. : 64.5);
  stabilized_ess(128, series, mean, result);
}
"#;
    let mut result = [0.0_f64; 3 * 37];
    with_raw_exec(&mut engine, "stabilized.ramp", |exec| {
        let output = exec.alloc_f64(result.len())?;
        let module = super::load_module(exec, &source, &["ramp_ess"])?;
        // SAFETY: Each block writes slot 36 of its own 37-value report.
        unsafe {
            exec.launch(
                module.function("ramp_ess")?,
                (3, 1, 1),
                256,
                0,
                &[Arg::P(exec.ptr(&output)?)],
            )?;
            exec.download(&mut result, exec.ptr(&output)?)
        }
    })
    .unwrap();
    assert!((result[73] - 64.).abs() < 1e-13);
    // Same two-level series as the CPU test. The first two lag pairs sum to 14/8.
    assert!((result[110] - 3.2).abs() < 1e-14);
    // For y[i] = 2i - 127, sum y[i] y[i+k] = (128-k)(128²-1-256k-2k²)/3.
    // Lag pairs stay positive through (46,47). Allow roundoff in 24 ratios.
    let expected = 128. * 699008. / (2. * 15919864. - 699008.);
    assert!((result[36] - expected).abs() < 1e-13, "{}", result[36]);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_512_dense_endpoint_uses_full_pfaffian_workspace() {
    dense_endpoint(512);
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_wide_dense_endpoint_reuses_eliminated_columns() {
    dense_endpoint(1025);
}

#[cfg(test)]
fn dense_endpoint(sites: usize) {
    use tenferro_gpu::cuda::cuda_devices;
    // Both spin sectors omit their first orbital. In occupied order the
    // 512-site test has 511 two-by-two blocks with upper entry 8.
    // The larger test forces swaps and nonzero trailing updates on
    // 512 four-by-four blocks, each with Pf = 2*1 - 1*2 + 4*2 = 8.
    let side = 2 * sites;
    let source = canonical_kernel(sites as i32).0.into_owned()
        + r#"
extern "C" __global__ void dense_endpoint(rcx* plane, rcx* scratch, double* result) {
  CanonicalBits bits = {};
  constexpr int side = canonical_side;
  for (int i = 0; i < side; ++i) if (i % (side/2)) bits.flip(i);
  for (int p = threadIdx.x; p < side*side; p += blockDim.x) {
    const int i = p % side, j = p / side;
    const int a = bits.below(i), b = bits.below(j);
    const int block[] = {0,2,1,4, -2,0,2,2, -1,-2,0,1, -4,-2,-1,0};
    const double v = side == 1024 ? (a/2 == b/2 ? 8.*(b-a) : 0.)
                                  : (a/4 == b/4 ? block[4*(a%4)+b%4] : 0.);
    plane[p] = rc(v, 0.);
  }
  if (!threadIdx.x) plane[side*side] = rc(1., 0.);
  __syncthreads();
  const KrylovValue v = canonical_base(reinterpret_cast<double*>(plane), 1, side/2, bits, scratch);
  if (!threadIdx.x) {
    result[0] = v.phase.re;
    result[1] = v.phase.im;
    result[2] = v.log_abs;
  }
}
"#;
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut result = [0.0_f64; 3];
    with_raw_exec(&mut engine, "stabilized.dense_endpoint", |exec| {
        let plane = exec.alloc_f64(2 * (side * side + 1))?;
        let scratch = exec.alloc_f64(2 * (side - 2).pow(2))?;
        let output = exec.alloc_f64(result.len())?;
        let module = super::load_module(exec, &source, &["dense_endpoint"])?;
        // SAFETY: One block initializes the full plane and weight, uses a
        // (side-2)-square complex scratch matrix and writes three real outputs.
        unsafe {
            exec.launch(
                module.function("dense_endpoint")?,
                (1, 1, 1),
                256,
                0,
                &[
                    Arg::P(exec.ptr(&plane)?),
                    Arg::P(exec.ptr(&scratch)?),
                    Arg::P(exec.ptr(&output)?),
                ],
            )?;
            exec.download(&mut result, exec.ptr(&output)?)
        }
    })
    .unwrap();
    let blocks = if sites == 512 {
        sites - 1
    } else {
        (sites - 1) / 2
    };
    let expected = blocks as f64 * 8_f64.ln();
    // Unit real phases with one log addition per pair of orbitals.
    assert!(
        (result[0] - 1.).abs() <= f64::EPSILON && result[1].abs() <= f64::EPSILON,
        "{result:?}"
    );
    assert!(
        (result[2] - expected).abs() <= sites as f64 * f64::EPSILON * expected,
        "{result:?}"
    );
}
