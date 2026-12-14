//! General GC endpoint amplitudes on the resident CUDA stream.
use super::{invalid, GeneralGcProposal, GeneralGcWalkers, THREADS};
use mvmc_core::state::SlaterElmFlat;
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;
use tenferro_ext::raw_exec::{Arg, DeviceBuffer, RawExec};
use tenferro_tensor::Result;

const SOURCE: &str = concat!(
    include_str!("../pfaffian_panel.cuh"),
    "\n",
    include_str!("../resident_complex.cuh"),
    "\n",
    include_str!("endpoints.cu"),
);
const KERNEL: &str = "gc_general_endpoints";

/// Fixed single-plane pairing table and per-walker endpoint scratch. Rebuild
/// this object after changing the variational parameters or the walker count.
pub struct GeneralGcEndpoints {
    orbitals: i32,
    walkers: i32,
    pub(super) weight: Complex64,
    pub(super) slater: DeviceBuffer,
    pub(super) terms: DeviceBuffer,
    pub(super) nterms: i32,
    pub(super) parameters: DeviceBuffer,
    pub(super) nproj: i32,
    pub(super) spin_offset: i32,
    pub(super) difference: DeviceBuffer,
    pub(super) scratch: DeviceBuffer,
    endpoints: DeviceBuffer,
}

fn projection_terms(data: &ExpertModeData, sites: usize) -> Result<Vec<[i32; 3]>> {
    let layout = data.projection_layout();
    if layout.n_dh2 != 0 || layout.n_dh4 != 0 {
        return Err(invalid("GC endpoints do not support DH projections"));
    }
    if layout.n_gutzwiller != 0 && data.gutzwiller_idx.len() != sites
        || layout.n_jastrow != 0
            && (data.jastrow_idx.len() != sites
                || data.jastrow_idx.iter().any(|row| row.len() != sites))
        || layout.n_spinjastrow != 0 && data.spinjastrow_idx.len() != sites * sites
    {
        return Err(invalid("GC projection index dimensions mismatch"));
    }
    let mut terms = Vec::new();
    let mut push = |i: usize, j: usize, index: i64, count: usize, offset: usize| {
        if index == -1 {
            return Ok(());
        }
        if index < 0 || index as usize >= count {
            return Err(invalid("GC projection index out of bounds"));
        }
        terms.push([(offset + index as usize) as i32, i as i32, j as i32]);
        Ok(())
    };
    for i in 0..sites {
        if layout.n_gutzwiller != 0 {
            push(i, i, data.gutzwiller_idx[i], layout.n_gutzwiller, 0)?;
        }
        for j in i + 1..sites {
            if layout.n_jastrow != 0 {
                push(
                    i,
                    j,
                    data.jastrow_idx[i][j],
                    layout.n_jastrow,
                    layout.jastrow_offset,
                )?;
            }
            if layout.n_spinjastrow != 0 {
                push(
                    i,
                    j,
                    data.spinjastrow_idx[i + sites * j],
                    layout.n_spinjastrow,
                    layout.spinjastrow_offset,
                )?;
            }
        }
    }
    Ok(terms)
}

impl GeneralGcEndpoints {
    /// Upload the prepared, row-major Slater table and real projection
    /// parameters once. The active sector may subsequently vary from vacuum
    /// to full filling. This stage accepts general pairing with one QP.
    pub fn new(
        exec: &RawExec<'_, '_>,
        state: &GeneralGcWalkers,
        data: &ExpertModeData,
        slater: &SlaterElmFlat<Complex64>,
    ) -> Result<Self> {
        let orbitals = state.orbitals;
        let width = orbitals as usize;
        let walkers = state.walkers;
        let count = walkers as usize;
        let p = &data.modpara;
        if !p.grand_canonical
            || data.i_flg_orbital_general == 0
            || p.lanczos_mode != 0
            || p.nmp_trans.unsigned_abs() != 1
            || p.nsite != i64::from(orbitals / 2)
        {
            return Err(invalid("expected matching single-plane general GC input"));
        }
        mvmc_expert_parsers::validate_grand_canonical(data).map_err(|reason| invalid(&reason))?;
        let weight = match data
            .qp_weights
            .as_ref()
            .map(|w| w.qp_full_weight.as_slice())
        {
            Some([w]) if w.is_finite() => *w,
            _ => return Err(invalid("expected one finite GC weight")),
        };
        // The shared CUDA Pfaffian routines use i32 loop indices for n*n.
        if orbitals.checked_mul(orbitals).is_none()
            || slater.n_site2() != width
            || slater.n_qp_full() != 1
            || slater.as_slice().iter().any(|z| !z.is_finite())
        {
            return Err(invalid("invalid GC Slater table"));
        }
        let layout = data.projection_layout();
        let nproj = i32::try_from(layout.n_proj).map_err(|_| invalid("too many GC parameters"))?;
        let terms = projection_terms(data, width / 2)?;
        let nterms =
            i32::try_from(terms.len()).map_err(|_| invalid("too many GC projection terms"))?;
        let params: Vec<f64> = data.projection_parameters().iter().map(|z| z.re).collect();
        if params.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite GC projection parameter"));
        }
        let storage = |bytes: usize| {
            count
                .checked_mul(bytes)
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or_else(|| invalid("GC endpoint workspace exceeds address capacity"))
        };
        let scratch = exec
            .alloc_f64(storage(width * (width + 2) * size_of::<Complex64>())? / size_of::<f64>())?;
        let difference = exec.alloc_bytes(storage(layout.n_proj * size_of::<i32>())?)?;
        let matrix = exec.alloc_f64(2 * slater.len())?;
        let indices = exec.alloc_bytes(std::mem::size_of_val(terms.as_slice()))?;
        let parameters = exec.alloc_f64(params.len())?;
        // SAFETY: each destination has the exact host table size. Complex64
        // is a repr(C) pair of f64 values, matching rcx in resident_complex.cuh.
        unsafe {
            exec.upload(exec.ptr(&matrix)?, slater.as_slice())?;
            if !terms.is_empty() {
                exec.upload(exec.ptr(&indices)?, &terms)?;
            }
            if !params.is_empty() {
                exec.upload(exec.ptr(&parameters)?, &params)?;
            }
        }
        Ok(Self {
            orbitals,
            walkers,
            weight,
            slater: matrix,
            terms: indices,
            nterms,
            parameters,
            nproj,
            spin_offset: layout.spinjastrow_offset as i32,
            difference,
            scratch,
            endpoints: exec.alloc_f64(count * 5)?,
        })
    }

    /// Last evaluated endpoint rows in the layout consumed by
    /// [`GeneralGcProposal::commit`].
    pub fn values(&self) -> &DeviceBuffer {
        &self.endpoints
    }
}

impl GeneralGcProposal<'_> {
    /// Compute both variable-size Pfaffians, the projection log ratio and
    /// the Metropolis decision without a host transfer or synchronization.
    pub fn evaluate_and_commit(
        self,
        exec: &RawExec<'_, '_>,
        model: &mut GeneralGcEndpoints,
    ) -> Result<()> {
        let state = &self.0;
        if state.walkers != model.walkers || state.orbitals != model.orbitals {
            return Err(invalid("GC endpoint workspace dimensions mismatch"));
        }
        let module = crate::load_module(exec, SOURCE, &[KERNEL])?;
        let p = |buffer| exec.ptr(buffer).map(Arg::P);
        // SAFETY: validated index tables, one owned scratch plane per block,
        // and an even count at most orbitals for each of the two rows.
        unsafe {
            exec.launch(
                module.function(KERNEL)?,
                (state.walkers as u32, 1, 1),
                THREADS,
                0,
                &[
                    p(&state.current)?,
                    p(&state.candidate)?,
                    p(&model.slater)?,
                    p(&model.terms)?,
                    p(&model.parameters)?,
                    p(&model.difference)?,
                    p(&model.scratch)?,
                    p(&model.endpoints)?,
                    Arg::I(state.orbitals),
                    Arg::I(model.nterms),
                    Arg::I(model.nproj),
                    Arg::I(model.spin_offset),
                    Arg::D(model.weight.re),
                    Arg::D(model.weight.im),
                ],
            )?;
        }
        self.commit(exec, model.values())
    }
}
