//! Resident Lanczos powers. Only compact moments and block anchors enter
//! the CPU support audit and solve.
use super::*;
use mvmc_core::lanczos::{lanczos_energy, support::*, LanczosEnergy};

pub(super) const WEIGHTED_OUTPUT: usize = 8 + 3 + SUPPORT_MAX_BLOCKS;
pub(super) const OUTPUT: usize = 16 + 2 * SUPPORT_MAX_BLOCKS;
pub(super) const COMPLEX_OUTPUT: usize = 1 + SUPPORT_MAX_BLOCKS;

#[derive(Debug)]
pub struct FirstStep {
    pub index: i64,
    pub moments: [f64; 16],
    pub estimate: LanczosEnergy,
    pub support: SupportDiagnostic,
    pub mode: SupportMode,
    /// C nzguide diagnostic line when DLanczosGuideEps is positive.
    pub guide: Option<String>,
    pub corrected: Option<CorrectedGreen>,
}

pub(super) fn finish(
    index: i64,
    mode: SupportMode,
    count: usize,
    sums: &[f64],
    report: impl FnOnce(i64, &str) -> Result<(), String>,
) -> Result<FirstStep, String> {
    let blocks = (count / 8).min(SUPPORT_MAX_BLOCKS);
    let support = analyze_unit_support_blocks(
        count,
        [sums[10], sums[3]],
        sums[16..16 + 2 * blocks].as_chunks::<2>().0,
    );
    solve(index, mode, sums, count as f64, support, None, |i, s, _| {
        report(i, s)
    })
}

pub(super) fn finish_complex(
    index: i64,
    mode: SupportMode,
    count: usize,
    sums: &[f64],
    weight: Option<f64>,
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
) -> Result<FirstStep, String> {
    let extra = &sums[OUTPUT..];
    let imag = &extra[usize::from(weight.is_some()) * WEIGHTED_OUTPUT..];
    let anchors = |m02, m11, im| [Complex64::new(m02, im), Complex64::from(m11)];
    let blocks: [_; SUPPORT_MAX_BLOCKS] =
        std::array::from_fn(|b| anchors(sums[16 + 2 * b], sums[17 + 2 * b], imag[1 + b]));
    let totals = anchors(sums[10], sums[3], imag[0]);
    let support = if weight.is_some() {
        let n = extra[8] as usize;
        analyze_weighted_support_blocks(
            n,
            [extra[9], extra[10]],
            totals,
            &blocks[..(n / 8).min(SUPPORT_MAX_BLOCKS)],
            extra[11..WEIGHTED_OUTPUT]
                .try_into()
                .expect("block weights"),
        )
    } else {
        analyze_unit_support_blocks(
            count,
            totals,
            &blocks[..(count / 8).min(SUPPORT_MAX_BLOCKS)],
        )
    };
    solve(
        index,
        mode,
        sums,
        weight.unwrap_or(count as f64),
        support,
        None,
        report,
    )
}

pub(super) fn finish_weighted(
    index: i64,
    mode: SupportMode,
    eps: f64,
    weight: f64,
    sums: &[f64],
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
) -> Result<FirstStep, String> {
    let extra = &sums[OUTPUT..];
    let n = extra[8] as usize;
    let blocks = (n / 8).min(SUPPORT_MAX_BLOCKS);
    let support = analyze_weighted_support_blocks(
        n,
        [extra[9], extra[10]],
        [sums[10], sums[3]],
        sums[16..16 + 2 * blocks].as_chunks::<2>().0,
        extra[11..WEIGHTED_OUTPUT]
            .try_into()
            .expect("weighted block layout"),
    );
    let guide = (eps > 0.).then(|| {
        mvmc_core::lanczos::format_guide_diagnostic(
            eps,
            extra[..8].try_into().expect("guide layout"),
        )
    });
    solve(index, mode, sums, weight, support, guide, report)
}

fn solve(
    index: i64,
    mode: SupportMode,
    sums: &[f64],
    weight: f64,
    support: SupportDiagnostic,
    guide: Option<String>,
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
) -> Result<FirstStep, String> {
    let stop = mode == SupportMode::Strict && support.status != SupportStatus::Pass;
    report(
        index,
        &format_support_diagnostic(1, mode, &support),
        if stop { None } else { guide.as_deref() },
    )?;
    if support.status != SupportStatus::Pass {
        let message = support_failure_message(mode, &support);
        if mode == SupportMode::Strict {
            return Err(message);
        }
        eprintln!("{message}");
    }
    if weight <= 0. || !weight.is_finite() {
        return Err("near-zero guide has no finite positive measurement weight".into());
    }
    // C average.c forms invW once. Rounding each quotient separately can
    // change the singularity check in CalculateEne.
    let inverse_weight = 1.0 / weight;
    let moments = std::array::from_fn(|j| sums[j] * inverse_weight);
    // C 1.5.0 counts valid support records across the bin. Guide weights
    // and the effective sample count can differ from that integer.
    let estimate = lanczos_energy(&moments.map(Complex64::from), support.sample_count)
        .map_err(|_| mvmc_core::io::LANCZOS_ALPHA_FAILURE.to_owned())?;
    Ok(FirstStep {
        index,
        moments,
        estimate,
        support,
        mode,
        guide,
        corrected: None,
    })
}

pub(super) struct WeightedRows {
    pub(super) weights: DeviceBuffer,
    pub(super) total: DeviceBuffer,
    saved: Option<DeviceBuffer>,
    pub(super) rows: DeviceBuffer,
    pub(super) split_counts: Option<DeviceBuffer>,
}

impl WeightedRows {
    pub(super) fn save(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
    ) -> tenferro_tensor::Result<()> {
        let sampler = &state.resident.sampler;
        // SAFETY: distinct walker-sized FP64 buffers live until stream completion.
        unsafe {
            exec.copy_device(
                exec.ptr(self.saved.as_ref().expect("guide buffer"))?,
                exec.ptr(&sampler.logip)?,
                8 * sampler.geom.walkers,
            )
        }
    }

    pub(super) fn measure(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        measurement: &Measurement,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let s = &state.resident.sampler;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: walker vectors and plane tables match s.geom. The final
        // WEIGHTED_OUTPUT doubles of means hold diagnostics and support metadata.
        unsafe {
            exec.launch(
                module.function("ls_guide_weights")?,
                (1, 1, 1),
                1,
                0,
                &[
                    Arg::P(
                        exec.ptr(&measurement.means)?
                            + ((measurement.lanczos_offset + OUTPUT) * 8) as u64,
                    ),
                    p(&self.weights)?,
                    p(self.saved.as_ref().expect("guide buffer"))?,
                    p(&state.buffers.logs)?,
                    p(&state.buffers.overlaps)?,
                    p(&s.pf)?,
                    p(&s.weights)?,
                    p(&state.resident.valid)?,
                    Arg::D(state.resident.guide_scale),
                    i(s.geom.nqp),
                    i(s.geom.walkers),
                    i(window),
                    p(&state.resident.error)?,
                ],
            )
        }
    }
}

pub(super) struct Device {
    // Support blocks use window-major ordinals across both observation shards.
    pub(super) window_walkers: usize,
    pub(super) first_walker: usize,
    pub(super) second_rows: Option<DeviceBuffer>,
    canonical_bf: bool,
    real_bf_fsz: bool,
    pub(super) ops: DeviceBuffer,
    pub(super) values: DeviceBuffer,
    corrected: Option<corrected::Device>,
    // [H, H²] or [H, H², H³] in one contiguous column per walker.
    pub(super) powers: DeviceBuffer,
    pub(super) tile: usize,
    pub(super) weighted: Option<WeightedRows>,
    #[cfg(test)]
    pub(super) inject_fsz_nonfinite: Option<usize>,
}

impl Device {
    pub(super) fn prepare(exec: &RawExec<'_, '_>, state: &State) -> tenferro_tensor::Result<Self> {
        let w = state.resident.sampler.geom.walkers;
        let nt = model::lanczos_actions(&state.model.data);
        // No full walkers × actions² table. Keep at most 8 MiB of pair
        // values or one column. Bound both CUDA i32 offsets and launch sizes.
        let corrected = corrected::Device::prepare(exec, state)?;
        let data = &state.model.data;
        let bf = data.backflow.is_some();
        let columns = if corrected.is_some() {
            nt.max(data.green_one_terms.len() + data.green_two_terms.len())
        } else {
            nt
        };
        let lanes = state.model.lanes();
        let second = data.modpara.lanczos_step == 2;
        // Model validation bounds nt² by i32::MAX. Cubic ordinals use i64.
        let products = if second { nt * nt * nt } else { nt * columns };
        let tile = products.clamp(1, (1_048_576 / lanes / w).clamp(1, 65536));
        // Seven-word headers precede packed destination/source pairs.
        // A product of three exchanges moves six spin orbitals.
        let payload = if second {
            if data.exchange_terms.is_empty() {
                6
            } else {
                12
            }
        } else if nt > data.transfer_terms.len()
            || (corrected.is_some() && !data.green_two_terms.is_empty())
        {
            8
        } else {
            0
        };
        Ok(Self {
            window_walkers: w,
            first_walker: 0,
            canonical_bf: bf && !state.model.fsz && mvmc_core::lanczos::canonical_backflow(data),
            real_bf_fsz: bf
                && state.model.fsz
                && !mvmc_core::get_all_complex_flag(data).map_err(gpu_error)?,
            ops: exec.alloc_bytes((7 + payload) * 4 * tile)?,
            corrected,
            values: exec.alloc_f64(w * tile * lanes)?,
            powers: exec.alloc_f64(w * (2 + usize::from(second)) * lanes)?,
            second_rows: second
                .then(|| exec.alloc_f64(6 * w * state.steps))
                .transpose()?,
            tile,
            #[cfg(test)]
            inject_fsz_nonfinite: None,
            weighted: if bf
                || state.model.fsz
                || state.resident.guide_scale > 0.
                || state.buffers.reweight.is_some()
            {
                Some(WeightedRows {
                    weights: exec.alloc_f64(w)?,
                    total: exec.alloc_f64(1)?,
                    saved: (state.resident.guide_scale > 0.)
                        .then(|| exec.alloc_f64(w))
                        .transpose()?,
                    rows: exec.alloc_f64((2 + lanes) * w * state.steps)?,
                    split_counts: None,
                })
            } else {
                None
            },
        })
    }

    pub(super) fn observe(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        measurement: &Measurement,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let operators = crate::resident_module(exec, SOURCE, KERNELS)?;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let w = state.resident.sampler.geom.walkers;
        let data = &state.model.data;
        let nt = model::lanczos_actions(data);
        let nd = measurement.operators.n_energy - nt;
        let grid = (w.div_ceil(128) as u32, 1, 1);
        let power_count = 2 + usize::from(self.second_rows.is_some());
        let c = &state.buffers.energies;
        // Degrees one and two reuse the measured Green functions and H²
        // pair tiles. Only the cubic term needs another endpoint evaluation.
        let fold = |degree, first: usize, count, stride, values: &DeviceBuffer| {
            // SAFETY: the tile holds count columns per walker, except degree
            // one which indexes the original Hamiltonian after its diagonal.
            unsafe {
                exec.launch(
                    module.function("ls_third_add")?,
                    grid,
                    128,
                    0,
                    &[
                        p(&self.powers)?,
                        p(values)?,
                        p(c)?,
                        p(&measurement.ops)?,
                        p(&state.resident.sampler.occ)?,
                        i(state.model.ns),
                        i(data.coulomb_intra_terms.len()),
                        i(data.coulomb_inter_terms.len()),
                        i(nd),
                        i(nt),
                        i(degree),
                        Arg::L(first as i64),
                        i(count),
                        i(stride),
                        i(w),
                        Arg::I(state.model.complex.into()),
                        p(&state.resident.error)?,
                    ],
                )
            }
        };
        let (begin, add) = if state.model.complex {
            ("ls_begin_c", "ls_add_c")
        } else {
            ("ls_begin", "ls_add")
        };
        // Rejected rows have no operator values. Do not read their tiles.
        let mask = state.sample_weight_args(exec)?[0];
        // SAFETY: the checked operator table begins with nd diagonal
        // terms and nt one- or two-pair actions. The last partial tile uses its own stride.
        // The tile, powers and coefficients each use model.lanes() doubles per scalar.
        unsafe {
            exec.launch(
                module.function(begin)?,
                grid,
                128,
                0,
                &[
                    p(&self.powers)?,
                    p(&measurement.values)?,
                    p(c)?,
                    p(&measurement.ops)?,
                    p(&state.resident.sampler.occ)?,
                    i(state.model.ns),
                    i(data.coulomb_intra_terms.len()),
                    i(data.coulomb_inter_terms.len()),
                    i(nd),
                    i(nt),
                    i(measurement.operators.terms()),
                    i(w),
                    i(power_count),
                    p(&state.resident.error)?,
                    mask,
                ],
            )?;
            if self.second_rows.is_some() {
                fold(1, 0, nt, measurement.operators.terms(), &measurement.values)?;
            }
            for first in (0..nt * nt).step_by(self.tile) {
                let count = self.tile.min(nt * nt - first);
                exec.launch(
                    module.function("ls_products")?,
                    (count.div_ceil(128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&self.ops)?,
                        p(&measurement.ops)?,
                        i(nd),
                        i(nt),
                        i(nd),
                        i(state.model.ns),
                        i(first),
                        i(count),
                    ],
                )?;
                state.energy_terms(
                    exec,
                    &operators,
                    &self.values,
                    &self.ops,
                    count,
                    nt > data.transfer_terms.len(),
                )?;
                exec.launch(
                    module.function(add)?,
                    grid,
                    128,
                    0,
                    &[
                        p(&self.powers)?,
                        p(&self.values)?,
                        Arg::P(exec.ptr(c)? + (nd * state.model.lanes() * 8) as u64),
                        p(&measurement.ops)?,
                        p(&state.resident.sampler.occ)?,
                        i(state.model.ns),
                        Arg::I(state.model.projected_path),
                        i(nd),
                        i(nt),
                        i(first),
                        i(count),
                        i(w),
                        i(power_count),
                        p(&state.resident.error)?,
                        mask,
                    ],
                )?;
                if self.second_rows.is_some() {
                    fold(2, first, count, count, &self.values)?;
                }
            }
            let out =
                Arg::P(exec.ptr(&measurement.means)? + (measurement.lanczos_offset * 8) as u64);
            if let Some(rows) = &self.second_rows {
                let triples = nt * nt * nt;
                for first in (0..triples).step_by(self.tile) {
                    let count = self.tile.min(triples - first);
                    exec.launch(
                        module.function("ls_triples")?,
                        (count.div_ceil(128) as u32, 1, 1),
                        128,
                        0,
                        &[
                            p(&self.ops)?,
                            p(&measurement.ops)?,
                            i(nd),
                            i(nt),
                            i(state.model.ns),
                            Arg::L(first as i64),
                            i(count),
                        ],
                    )?;
                    // Packed triples always use the full endpoint Pfaffian.
                    state.energy_fallback(
                        exec,
                        &operators,
                        &self.values,
                        &self.ops,
                        count,
                        true,
                    )?;
                    fold(3, first, count, count, &self.values)?;
                }
                return exec.launch(
                    module.function("ls_second_moments")?,
                    (1, 1, 1),
                    128,
                    0,
                    &[
                        out,
                        p(rows)?,
                        p(&self.powers)?,
                        i(w),
                        i(window),
                        i(state.steps),
                        Arg::I(state.model.complex.into()),
                        p(&state.resident.error)?,
                        Arg::I((self.window_walkers != w).into()),
                        Arg::I((self.first_walker > 0).into()),
                    ],
                );
            }
            let weights = if let Some(g) = &self.weighted {
                let bf = state.resident.backflow.is_some();
                if bf {
                    let s = &state.resident.sampler;
                    let [tables, params] = state.resident.backflow_args(exec)?;
                    exec.launch(
                        operators.function("opt_bf_lanczos_candidates")?,
                        (w as u32, 1, 1),
                        256,
                        state.dense_shared(),
                        &[
                            p(&g.weights)?,
                            Arg::P(exec.ptr(&measurement.ops)? + (nd * 7 * 4) as u64),
                            p(&s.ele)?,
                            p(&state.buffers.lookup)?,
                            p(&state.resident.valid)?,
                            tables,
                            params,
                            p(&s.weights)?,
                            p(&state.buffers.overlaps)?,
                            p(&s.planes)?,
                            p(&s.pfinv_pf)?,
                            p(&s.pfinv_st)?,
                            p(&s.pfinv_w)?,
                            p(&s.pfinv_out)?,
                            i(state.model.ns),
                            i(s.geom.n),
                            i(state.model.nq),
                            i(nt),
                            p(&state.resident.error)?,
                            Arg::I(state.model.fsz.into()),
                            Arg::I(self.canonical_bf.into()),
                            state.sample_weight_args(exec)?[0],
                        ],
                    )?;
                } else if state.model.fsz {
                    let s = &state.resident.sampler;
                    // All energy and product evaluations on this stream have
                    // finished using the per-plane rebuild scratch. The first
                    // nd rows are densities, followed by nt FSZ transfers.
                    exec.launch(
                        operators.function(if state.model.complex {
                            "opt_complex_fsz_lanczos_candidates"
                        } else {
                            "opt_fsz_lanczos_candidates"
                        })?,
                        (w as u32, 1, 1),
                        256,
                        state.dense_shared(),
                        &[
                            p(&g.weights)?,
                            Arg::P(exec.ptr(&measurement.ops)? + (nd * 7 * 4) as u64),
                            p(&s.ele)?,
                            p(&state.buffers.lookup)?,
                            p(&state.resident.valid)?,
                            p(&s.slater)?,
                            p(&s.inv)?,
                            p(&s.pf)?,
                            p(&s.weights)?,
                            p(&state.buffers.overlaps)?,
                            p(&s.planes)?,
                            p(&s.pfinv_pf)?,
                            p(&s.pfinv_st)?,
                            p(&s.pfinv_w)?,
                            p(&s.pfinv_out)?,
                            i(state.model.ns),
                            i(s.geom.n),
                            i(state.model.nq),
                            i(nt),
                            p(&state.resident.error)?,
                        ],
                    )?;
                } else if let Some(r) = &state.buffers.reweight {
                    // Detached measurement ratios have already excluded invalid
                    // energies. PhysCal stores one window in the current batch.
                    exec.copy_device(exec.ptr(&g.weights)?, exec.ptr(&r.weights)?, 8 * w)?;
                }
                #[cfg(test)]
                let inject = self.inject_fsz_nonfinite.map_or(-1, |v| v as i32);
                #[cfg(not(test))]
                let inject = -1;
                exec.launch(
                    module.function("ls_weighted_rows")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[
                        out,
                        p(&g.weights)?,
                        p(&g.total)?,
                        p(&g.rows)?,
                        p(&self.powers)?,
                        i(w),
                        i(window),
                        i(state.steps),
                        p(&state.resident.error)?,
                        Arg::I((state.model.fsz || bf).into()),
                        Arg::I(inject),
                        Arg::I(state.model.complex.into()),
                        Arg::I(self.real_bf_fsz.into()),
                        measurement.drift_ptr(exec)?,
                        Arg::I((state.resident.guide_scale > 0.).into()),
                        g.split_counts.as_ref().map_or(Ok(Arg::P(0)), p)?,
                        Arg::I((self.first_walker > 0).into()),
                    ],
                )?;
                p(&g.weights)?
            } else {
                Arg::P(0)
            };
            exec.launch(
                module.function("ls_accumulate")?,
                (1, 1, 1),
                16,
                0,
                &[
                    out,
                    p(&self.powers)?,
                    i(w),
                    i(window),
                    i(state.steps),
                    p(&state.resident.error)?,
                    weights,
                    Arg::I(state.model.complex.into()),
                    i(self.window_walkers),
                    i(self.first_walker),
                ],
            )?;
        }
        if let Some(green) = &self.corrected {
            green.observe(exec, state, measurement, window, self)?;
        }
        Ok(())
    }
}
