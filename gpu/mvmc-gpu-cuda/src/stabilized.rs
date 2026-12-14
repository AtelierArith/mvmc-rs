//! Bounded canonical Power-Lanczos driver for the balanced four-site sector.
//! All 36 endpoint amplitudes and powers are generated on the device. Only
//! block totals and fitted coefficients cross the CPU fit boundary.
use std::path::Path;

use mvmc_core::lanczos::{StabilizedFit, StabilizedStatistics};
use mvmc_core::{ExpertModeData, VmcOptimizationState};
use tenferro_ext::raw_exec::{with_raw_exec, Arg};
use tenferro_gpu::cuda::CudaEngine;

const SOURCE: &str = concat!(
    include_str!("pfaffian_panel.cuh"),
    "\n",
    include_str!("resident_complex.cuh"),
    "\n",
    include_str!("stabilized_chain.cuh"),
    "\n",
    include_str!("stabilized_moments.cuh"),
    "\n",
    include_str!("stabilized_amplitudes.cu"),
    "\n",
    include_str!("stabilized_measure.cu")
);
const KERNELS: &[&str] = &[
    "stabilized_base",
    "stabilized_powers",
    "measure_stabilized",
    "final_stabilized",
];
const MAX_BLOCKS: usize = 16;
const TABLE_LEN: usize = 256 * 4 * 3;
const FINAL_LEN: usize = 4 + 2 * MAX_BLOCKS + 1;

/// Four-site canonical PhysCal with a single chain and one output bin.
pub struct FourSiteLanczos {
    samples: usize,
    blocks: usize,
    warm: i32,
    interval: i32,
    d: usize,
    seed: u64,
    nq: i32,
    independent: bool,
    packed: Vec<f64>,
}

/// Estimates and diagnostics of the coefficient and final chains.
pub struct FourSiteReport {
    pub samples: usize,
    pub blocks: usize,
    pub fit: StabilizedFit,
    pub statistics: StabilizedStatistics,
    pub effective_samples: f64,
    pub tau_int: f64,
    pub streamed_row_terms: Option<i64>,
}

impl FourSiteReport {
    /// The same report written by CPU PhysCal.
    pub fn format_report(&self) -> String {
        self.fit.format_report(
            &self.statistics,
            1,
            self.samples,
            self.effective_samples,
            self.streamed_row_terms,
        )
    }
}

#[derive(Default)]
pub(crate) struct Diagnostics {
    pub trace: Vec<u64>,
    pub powers: Vec<f64>,
    pub scales: Vec<f64>,
    pub matrices: Vec<num_complex::Complex64>,
}

impl FourSiteLanczos {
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
        let prepared =
            input.prepare_phys_cal(Some(restart), None, &mvmc_core::SingleProcessReducer)?;
        Self::prepare(prepared.data)
    }

    pub(crate) fn prepare(mut data: ExpertModeData) -> Result<Self, String> {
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
        if m.nsite != 4
            || m.nelec != 2
            || !matches!(m.nex_update_path, 0 | 1)
            || m.nlocspin != 0
            || m.two_sz != 0
            || m.grand_canonical
            || data.i_flg_orbital_general != 0
            || m.nsp_gauss_leg != 1
            || !(1..=4).contains(&m.nmp_trans)
            || !data.opt_trans.is_empty()
        {
            return Err("requires four sites, two electrons per spin, normal orbitals and 1..4 translations".into());
        }
        if m.n_data_qty_smp != 1 || m.nsplit_size != 1 || m.rnd_seed < 0 {
            return Err("requires one bin, NSplitSize=1 and fixed seed".into());
        }
        let samples = usize::try_from(m.nvmc_sample).map_err(|_| "negative sample count")?;
        let blocks = StabilizedFit::block_count(samples)?;
        let interval = m
            .nvmc_interval
            .checked_mul(m.nsite)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
            .ok_or("invalid stabilized interval")?;
        let warm = i32::try_from(m.nvmc_warmup)
            .ok()
            .filter(|&v| v >= 0)
            .and_then(|v| v.checked_mul(interval))
            .ok_or("invalid stabilized warmup")?;
        if samples > ((i32::MAX - warm) / interval) as usize {
            return Err(
                "stabilized (NVMCWarmUp + NVMCSample) × NVMCInterval × Nsite exceeds i32::MAX"
                    .into(),
            );
        }
        let projection = data.projection_layout();
        if data.backflow.is_some()
            || !data.rbm_params.is_empty()
            || projection.n_proj != projection.n_gutzwiller
            || !data.coulomb_inter_terms.is_empty()
            || !data.hund_terms.is_empty()
            || !data.exchange_terms.is_empty()
            || !data.pair_hop_terms.is_empty()
            || (independent && !data.coulomb_intra_terms.is_empty())
            || !data.n_body_inter_all.is_empty()
            || !data.anomalous_terms.is_empty()
            || data.update_weights.is_some()
        {
            return Err(
                "requires Trans and InterAll with optional Gutzwiller projection, CoulombIntra only for the physical basis".into(),
            );
        }
        let d = m.lanczos_step as usize + 1;
        let seed = ((m.rnd_seed as u32 as u64) << 32)
            ^ (m.n_data_idx_start.wrapping_add(1) as u32 as u64)
            ^ if independent {
                0x494e444c414e4331
            } else {
                0x504c534c494d5631
            };
        let nq = m.nmp_trans as usize;
        // Fixed layout in stabilized_amplitudes.cu. Each pair of site arrays
        // is followed by the weighted Slater planes and ordered hopping list.
        let mut packed = vec![0.; 8];
        if projection.n_gutzwiller > 0 {
            for (site, z) in packed[..4].iter_mut().enumerate() {
                let idx = *data
                    .gutzwiller_idx
                    .get(site)
                    .ok_or("missing Gutzwiller index")?;
                *z = data
                    .gutzwiller_terms
                    .get(idx as usize)
                    .ok_or("invalid Gutzwiller index")?
                    .value
                    .re;
            }
        }
        for term in &data.coulomb_intra_terms {
            *packed[4..8]
                .get_mut(term.site as usize)
                .ok_or("invalid CoulombIntra site")? += term.value;
        }
        mvmc_core::qp::init_qp_weight(&mut data);
        let mut state = VmcOptimizationState::zeros(
            4,
            2,
            projection.n_proj,
            data.count_variational_parameters(),
            nq,
            0,
            mvmc_core::get_all_complex_flag(&data)?,
            false,
        );
        state.validate_declared_mode(&data)?;
        mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        let weights = &mvmc_core::qp::qp_weights(&data)
            .ok_or("missing QP weights")?
            .qp_full_weight;
        if weights.len() != nq {
            return Err("inconsistent QP plane count".into());
        }
        for (q, &weight) in weights.iter().enumerate() {
            for i in 0..8 {
                for j in 0..8 {
                    let z = state.slater_matrix.slater_elm.get(q, i, j);
                    packed.extend([z.re, z.im]);
                }
            }
            packed.extend([weight.re, weight.im]);
        }
        // Use the CPU operator visitor for signs, Pauli zeros and ordering.
        // For each matrix, 257 offsets index (key, real, imaginary) triples.
        // The H' row follows H in the independent basis.
        for prime in [false, true].into_iter().take(1 + usize::from(independent)) {
            let start = packed.len();
            packed.resize(start + 257, 0.);
            let mut terms = 0usize;
            for key in 0usize..256 {
                if (key & 15).count_ones() == 2 && (key >> 4).count_ones() == 2 {
                    let sites: Vec<_> = (0..8).filter(|i| key & (1 << i) != 0).collect();
                    let mut invalid = false;
                    terms += mvmc_core::lanczos::visit_canonical_row(
                        &data,
                        &sites,
                        prime,
                        |other, z| {
                            let target = other.iter().fold(0usize, |m, &i| m | (1 << i));
                            invalid |= target >= 256 || (target & 15).count_ones() != 2;
                            packed.extend([target as f64, z.re, z.im]);
                        },
                    );
                    if invalid || terms > (i32::MAX / 3) as usize {
                        return Err("operator row exceeds the four-site canonical sector or device index range".into());
                    }
                }
                packed[start + key + 1] = terms as f64;
            }
            if independent && !prime && terms as u128 * 2 * samples as u128 > (1u128 << 53) {
                return Err("independent row term count exceeds exact double range".into());
            }
        }
        if !packed.iter().all(|x| x.is_finite()) {
            return Err("nonfinite four-site input".into());
        }
        Ok(Self {
            samples,
            blocks,
            warm,
            interval,
            d,
            seed: seed.max(1),
            nq: nq as i32,
            independent,
            packed,
        })
    }

    /// Run the canonical chains and fit the block moments with tenferro.
    pub fn run(&self, engine: &mut CudaEngine) -> Result<FourSiteReport, String> {
        self.execute(engine, None)
    }

    pub(crate) fn execute(
        &self,
        engine: &mut CudaEngine,
        mut diagnostics: Option<&mut Diagnostics>,
    ) -> Result<FourSiteReport, String> {
        let mut matrices = vec![num_complex::Complex64::ZERO; self.blocks * 3 * self.d * self.d];
        let (powers, trace, output, coeff, series) =
            with_raw_exec(engine, "stabilized.measure", |exec| {
                let module = super::load_module(exec, SOURCE, KERNELS)?;
                let model = exec.alloc_f64(self.packed.len())?;
                let powers = exec.alloc_f64(TABLE_LEN)?;
                let series = exec.alloc_f64(self.samples)?;
                let trace = diagnostics
                    .is_some()
                    .then(|| exec.alloc_bytes(6 * self.samples * 8))
                    .transpose()?;
                let output = exec.alloc_f64(FINAL_LEN)?;
                let blocks = exec.alloc_f64(2 * matrices.len())?;
                let coeff = exec.alloc_f64(2 * self.d)?;
                // SAFETY: one warp per occupation key, then one lane per key.
                // All keys have four (complex phase, log magnitude) triples.
                // Only the 36 balanced keys participate. The block output holds
                // 4..16 sets of three complex d by d matrices and 4 pilot scales.
                unsafe {
                    exec.zero_bytes(exec.ptr(&output)?, FINAL_LEN * 8)?;
                    exec.upload(exec.ptr(&model)?, &self.packed)?;
                    exec.launch(
                        module.function("stabilized_base")?,
                        (256, 1, 1),
                        32,
                        0,
                        &[
                            Arg::P(exec.ptr(&model)?),
                            Arg::I(self.nq),
                            Arg::P(exec.ptr(&powers)?),
                        ],
                    )?;
                    exec.launch(
                        module.function("stabilized_powers")?,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(exec.ptr(&model)?),
                            Arg::I(self.nq),
                            Arg::I(self.independent.into()),
                            Arg::I(self.d as i32),
                            Arg::P(exec.ptr(&powers)?),
                        ],
                    )?;
                    exec.launch(
                        module.function("measure_stabilized")?,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::I(self.d as i32),
                            Arg::I(self.samples as i32),
                            Arg::I(self.warm),
                            Arg::I(self.interval),
                            Arg::I((self.samples / self.blocks) as i32),
                            Arg::P(exec.ptr(&series)?),
                            Arg::L(self.seed as i64),
                            Arg::P(exec.ptr(&powers)?),
                            Arg::P(
                                trace
                                    .as_ref()
                                    .map(|b| exec.ptr(b))
                                    .transpose()?
                                    .unwrap_or(0),
                            ),
                            Arg::P(exec.ptr(&output)?),
                            Arg::P(exec.ptr(&blocks)?),
                            Arg::P(if self.independent {
                                exec.ptr(&model)? + (8 + 130 * self.nq as u64) * 8
                            } else {
                                0
                            }),
                        ],
                    )?;
                    exec.download(&mut matrices, exec.ptr(&blocks)?)?;
                }
                Ok((powers, trace, output, coeff, series))
            })
            .map_err(|e| e.to_string())?;
        let fit = StabilizedFit::from_blocks(self.d, &matrices)?;
        let mut values = [0.; FINAL_LEN];
        with_raw_exec(engine, "stabilized.final", |exec| {
            let module = super::load_module(exec, SOURCE, KERNELS)?;
            // SAFETY: the d fitted coefficients and held pilot scales
            // produce up to 16 complex energies and an effective sample count.
            // Each chain writes one optional trace triple per sample.
            unsafe {
                exec.upload(exec.ptr(&coeff)?, &fit.coeff)?;
                exec.launch(
                    module.function("final_stabilized")?,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::I(self.d as i32),
                        Arg::I(self.samples as i32),
                        Arg::I(self.warm),
                        Arg::I(self.interval),
                        Arg::I((self.samples / self.blocks) as i32),
                        Arg::P(exec.ptr(&series)?),
                        Arg::L(self.seed as i64),
                        Arg::P(exec.ptr(&powers)?),
                        Arg::P(
                            trace
                                .as_ref()
                                .map(|b| exec.ptr(b))
                                .transpose()?
                                .unwrap_or(0),
                        ),
                        Arg::P(exec.ptr(&output)?),
                        Arg::P(exec.ptr(&coeff)?),
                        Arg::I(self.independent.into()),
                    ],
                )?;
                exec.download(&mut values, exec.ptr(&output)?)?;
                if let (Some(diag), Some(trace)) = (diagnostics.take(), trace.as_ref()) {
                    diag.trace.resize(6 * self.samples, 0);
                    diag.powers.resize(TABLE_LEN, 0.);
                    exec.download(&mut diag.trace, exec.ptr(trace)?)?;
                    exec.download(&mut diag.powers, exec.ptr(&powers)?)?;
                    diag.scales = values[..self.d + 1].to_vec();
                    diag.matrices = matrices;
                }
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        let energies = values[4..4 + 2 * self.blocks]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| num_complex::Complex64::new(re, im))
            .collect::<Vec<_>>();
        let statistics = fit.statistics(&energies, self.samples)?;
        let effective_samples = values[FINAL_LEN - 1];
        if !effective_samples.is_finite() || effective_samples <= 0. {
            return Err("failed stabilized final chain".into());
        }
        Ok(FourSiteReport {
            samples: self.samples,
            blocks: self.blocks,
            fit,
            statistics,
            effective_samples,
            streamed_row_terms: self.independent.then_some(values[3] as i64),
            tau_int: 0.5 * self.samples as f64 / effective_samples,
        })
    }
}
