//! Resident first-step Hubbard moments. Only the final sums and at most
//! sixteen pairs of block anchors enter the CPU support audit and solve.
use super::*;
use mvmc_core::lanczos::{lanczos_energy, support::*, LanczosEnergy};

pub(super) const OUTPUT: usize = 16 + 2 * SUPPORT_MAX_BLOCKS;

#[derive(Debug)]
pub struct FirstStep {
    pub index: i64,
    pub moments: [f64; 16],
    pub estimate: LanczosEnergy,
    pub support: SupportDiagnostic,
    pub mode: SupportMode,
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
        [sums[3], sums[10]],
        sums[16..16 + 2 * blocks].as_chunks::<2>().0,
    );
    report(index, &format_support_diagnostic(1, mode, &support))?;
    if support.status != SupportStatus::Pass {
        let message = support_failure_message(mode, &support);
        if mode == SupportMode::Strict {
            return Err(message);
        }
        eprintln!("{message}");
    }
    let moments = std::array::from_fn(|j| sums[j] / count as f64);
    let estimate = match lanczos_energy(&moments.map(Complex64::from)) {
        Ok(e) => e,
        Err(e) if e.is_c_early_return() => return Err(mvmc_core::io::LANCZOS_ALPHA_FAILURE.into()),
        Err(_) => LanczosEnergy {
            energy: f64::NAN,
            variance: f64::NAN,
            alpha: f64::NAN,
        },
    };
    Ok(FirstStep {
        index,
        moments,
        estimate,
        support,
        mode,
    })
}

pub(super) struct Device {
    ops: DeviceBuffer,
    values: DeviceBuffer,
    pub(super) powers: DeviceBuffer,
    pub(super) tile: usize,
}

impl Device {
    pub(super) fn prepare(exec: &RawExec<'_, '_>, state: &State) -> tenferro_tensor::Result<Self> {
        let w = state.resident.sampler.geom.walkers;
        let nt = state.model.data.transfer_terms.len();
        // No full walkers × transfers² table. Keep at most 8 MiB of pair
        // values or one column. Bound both CUDA i32 offsets and launch sizes.
        let tile = (nt * nt).clamp(1, (1_048_576 / w).clamp(1, 65536));
        Ok(Self {
            ops: exec.alloc_bytes(7 * 4 * tile)?,
            values: exec.alloc_f64(w * tile)?,
            powers: exec.alloc_f64(w * 2)?,
            tile,
        })
    }

    pub(super) fn observe(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        measurement: &Measurement,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        let module = crate::load_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let operators = crate::load_module(exec, SOURCE, KERNELS)?;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let w = state.resident.sampler.geom.walkers;
        let nd = state.model.data.coulomb_intra_terms.len();
        let nt = state.model.data.transfer_terms.len();
        let grid = (w.div_ceil(128) as u32, 1, 1);
        let c = &state.buffers.energies;
        // SAFETY: the checked operator table begins with nd diagonal
        // terms and nt transfers. The last partial tile uses its own stride.
        unsafe {
            exec.launch(
                module.function("ls_begin")?,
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
                    i(nd),
                    i(nt),
                    i(measurement.operators.terms()),
                    i(w),
                    p(&state.resident.error)?,
                ],
            )?;
            for first in (0..nt * nt).step_by(self.tile) {
                let count = self.tile.min(nt * nt - first);
                exec.launch(
                    module.function("ls_pairs")?,
                    (count.div_ceil(128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&self.ops)?,
                        Arg::P(exec.ptr(&measurement.ops)? + (nd * 7 * 4) as u64),
                        i(nt),
                        i(first),
                        i(count),
                    ],
                )?;
                state.energy_terms(exec, &operators, &self.values, &self.ops, count)?;
                exec.launch(
                    module.function("ls_add")?,
                    grid,
                    128,
                    0,
                    &[
                        p(&self.powers)?,
                        p(&self.values)?,
                        Arg::P(exec.ptr(c)? + (nd * 8) as u64),
                        i(nt),
                        i(first),
                        i(count),
                        i(w),
                        p(&state.resident.error)?,
                    ],
                )?;
            }
            exec.launch(
                module.function("ls_accumulate")?,
                (1, 1, 1),
                16,
                0,
                &[
                    Arg::P(exec.ptr(&measurement.means)? + (measurement.lanczos_offset * 8) as u64),
                    p(&self.powers)?,
                    i(w),
                    i(window),
                    i(state.steps),
                    p(&state.resident.error)?,
                ],
            )?;
        }
        Ok(())
    }
}
