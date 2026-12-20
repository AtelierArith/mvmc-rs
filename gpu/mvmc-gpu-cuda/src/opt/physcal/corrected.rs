//! First-step Q G Q. Reuse the H² tile for ordered products H G.
use super::*;

/// First-step corrected Green functions in C operator order.
/// Real runs also return complex values and write a literal zero imaginary column.
#[derive(Debug)]
pub struct CorrectedGreen {
    /// OneBodyG.
    pub one: Vec<Complex64>,
    /// Direct TwoBodyG.
    pub two: Vec<Complex64>,
    /// Factored TwoBodyGEx.
    pub factored: Vec<Complex64>,
    /// Whether the C report includes computed imaginary components.
    pub complex: bool,
}

impl CorrectedGreen {
    pub(super) fn finish(
        first: &FirstStep,
        ops: &Operators,
        sums: &[f64],
        weight: f64,
        complex: bool,
    ) -> Result<Self, String> {
        if complex {
            let pairs = crate::complex_pairs(sums).map_err(crate::cuda_error)?;
            Self::from_blocks(first, ops, pairs.iter().copied(), weight, true)
        } else {
            let real = sums.iter().copied().map(Complex64::from);
            Self::from_blocks(first, ops, real, weight, false)
        }
    }

    fn from_blocks(
        first: &FirstStep,
        ops: &Operators,
        blocks: impl ExactSizeIterator<Item = Complex64>,
        weight: f64,
        complex: bool,
    ) -> Result<Self, String> {
        if blocks.len() != block_count(ops) {
            return Err("invalid GPU Lanczos Green block count".into());
        }
        let moments = first.moments.map(Complex64::from);
        // Keep the same reciprocal multiplication as the QQQQ moments.
        let inverse_weight = 1.0 / weight;
        let mut blocks = blocks.map(|z| z * inverse_weight);
        let mut family = |n| {
            let qgq = blocks.by_ref().take(4 * n).collect::<Vec<_>>();
            mvmc_core::io::lanczos_phys_values(&moments, &qgq, n, first.estimate.alpha)
        };
        Ok(Self {
            one: family(ops.n_one),
            two: family(ops.n_two),
            factored: family(ops.n_ex),
            complex,
        })
    }
}

// Operators::checked_entries bounds the number of rows before allocation.
fn block_count(ops: &Operators) -> usize {
    4 * (ops.n_one + ops.n_two + ops.n_ex)
}

pub(super) fn output_size(state: &State, ops: &Operators) -> Result<usize, String> {
    let data = &state.model.data;
    if data.modpara.lanczos_mode != 2 {
        return Ok(0);
    }
    let greens = ops.n_one + ops.n_two;
    if greens
        .checked_mul(model::lanczos_actions(data))
        .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("GPU Lanczos Green product capacity exceeded".into());
    }
    if data.green_two_ex_indices.len() != ops.n_ex
        || data
            .green_two_ex_indices
            .iter()
            .any(|&(a, b)| a >= ops.n_one || b >= ops.n_one)
    {
        return Err("invalid Lanczos TwoBodyGEx index".into());
    }
    Ok(block_count(ops) * state.model.lanes())
}

pub(super) struct Device {
    hg: DeviceBuffer,
    indices: Option<DeviceBuffer>,
}

impl Device {
    pub(super) fn prepare(
        exec: &RawExec<'_, '_>,
        state: &State,
    ) -> tenferro_tensor::Result<Option<Self>> {
        let data = &state.model.data;
        let greens = data.green_one_terms.len() + data.green_two_terms.len();
        if data.modpara.lanczos_mode != 2 || greens == 0 {
            return Ok(None);
        }
        let indices = data
            .green_two_ex_indices
            .iter()
            .flat_map(|&(a, b)| [a as i32, b as i32])
            .collect::<Vec<_>>();
        Ok(Some(Self {
            hg: exec
                .alloc_f64(state.resident.sampler.geom.walkers * greens * state.model.lanes())?,
            indices: (!indices.is_empty())
                .then(|| upload(exec, &indices))
                .transpose()?,
        }))
    }

    pub(super) fn observe(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        m: &Measurement,
        window: usize,
        ls: &lanczos::Device,
    ) -> tenferro_tensor::Result<()> {
        let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let operators = crate::resident_module(exec, SOURCE, KERNELS)?;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let grid = |n: usize| (n.div_ceil(128) as u32, 1, 1);
        let w = state.resident.sampler.geom.walkers;
        let data = &state.model.data;
        let nt = model::lanczos_actions(data);
        let nd = m.operators.n_energy - nt;
        let ops = &m.operators;
        let greens = ops.n_one + ops.n_two;
        let coeff = p(&state.buffers.energies)?;
        let complex = Arg::I(state.model.complex.into());
        let weights = ls
            .weighted
            .as_ref()
            .map_or(Ok(Arg::P(0)), |g| p(&g.weights))?;
        // SAFETY: Measurement bounds walker × terms and output_size checks
        // greens × actions. Long products have 7 header and 8 payload
        // words per term. The H² launches precede reuse on the same stream.
        unsafe {
            exec.launch(
                module.function("ls_green_begin")?,
                grid(w * greens),
                128,
                0,
                &[
                    p(&self.hg)?,
                    p(&m.values)?,
                    p(&m.ops)?,
                    p(&state.resident.sampler.occ)?,
                    coeff,
                    i(state.model.ns),
                    i(data.coulomb_intra_terms.len()),
                    i(data.coulomb_inter_terms.len()),
                    i(nd),
                    i(ops.n_energy),
                    i(ops.terms()),
                    i(greens),
                    i(w * greens),
                    p(&state.resident.error)?,
                    complex,
                    weights,
                ],
            )?;
            for first in (0..greens * nt).step_by(ls.tile) {
                let count = ls.tile.min(greens * nt - first);
                exec.launch(
                    module.function("ls_products")?,
                    grid(count),
                    128,
                    0,
                    &[
                        p(&ls.ops)?,
                        p(&m.ops)?,
                        i(nd),
                        i(nt),
                        i(ops.n_energy),
                        i(state.model.ns),
                        i(first),
                        i(count),
                    ],
                )?;
                state.energy_terms(
                    exec,
                    &operators,
                    &ls.values,
                    &ls.ops,
                    count,
                    nt > data.transfer_terms.len() || first + count > ops.n_one * nt,
                )?;
                exec.launch(
                    module.function("ls_green_add")?,
                    grid(w),
                    128,
                    0,
                    &[
                        p(&self.hg)?,
                        p(&ls.values)?,
                        coeff,
                        p(&m.ops)?,
                        p(&state.resident.sampler.occ)?,
                        i(state.model.ns),
                        Arg::I(state.model.projected_path),
                        i(nd),
                        i(nt),
                        i(greens),
                        i(first),
                        i(count),
                        i(w),
                        p(&state.resident.error)?,
                        complex,
                        weights,
                    ],
                )?;
            }
            let extra = usize::from(state.model.complex) * lanczos::COMPLEX_OUTPUT
                + usize::from(ls.weighted.is_some()) * lanczos::WEIGHTED_OUTPUT;
            let out =
                exec.ptr(&m.means)? + ((m.lanczos_offset + lanczos::OUTPUT + extra) * 8) as u64;
            exec.launch(
                module.function("ls_green_sum")?,
                grid(greens + ops.n_ex),
                128,
                0,
                &[
                    Arg::P(out),
                    p(&m.values)?,
                    p(&self.hg)?,
                    p(&ls.powers)?,
                    self.indices.as_ref().map_or(Ok(Arg::P(0)), p)?,
                    i(ops.n_energy),
                    i(ops.terms()),
                    i(ops.n_one),
                    i(ops.n_two),
                    i(ops.n_ex),
                    i(w),
                    i(window),
                    p(&state.resident.error)?,
                    complex,
                    weights,
                ],
            )?;
        }
        Ok(())
    }
}
