//! Normal BackFlow measurement drift, independent of component repair.
use super::*;

/// Q and B summaries for all walkers in the measurement bin.
#[derive(Clone, Copy, Debug, Default)]
pub struct BackflowDrift {
    pub samples: u64,
    pub nonfinite: u64,
    pub max_abs_drift: f64,
    pub gt1e6: u64,
    pub gt1e3: u64,
    pub gt1: u64,
    pub rebuild_rejects: u64,
    pub nonfinite_rejects: u64,
}

impl BackflowDrift {
    pub(super) const WIDTH: usize = 8;

    pub(super) fn read(row: &[f64]) -> Self {
        Self {
            samples: row[0] as u64,
            nonfinite: row[1] as u64,
            max_abs_drift: row[2],
            gt1e6: row[3] as u64,
            gt1e3: row[4] as u64,
            gt1: row[5] as u64,
            rebuild_rejects: row[6] as u64,
            nonfinite_rejects: row[7] as u64,
        }
    }
}

pub(super) enum Source {
    // Reweighting already computes detached Pfaffians.
    Reweight,
    // Lanczos commits fresh log amplitudes. Preserve the sampling logs first.
    Lanczos(DeviceBuffer),
    // Ordinary measurement must leave the live chain untouched.
    Detached(DeviceBuffer),
}

impl Source {
    pub(super) fn prepare(exec: &RawExec<'_, '_>, state: &State) -> tenferro_tensor::Result<Self> {
        let w = state.resident.sampler.geom.walkers;
        Ok(if state.buffers.reweight.is_some() {
            Self::Reweight
        } else if state.model.data.modpara.lanczos_mode != 0 {
            Self::Lanczos(exec.alloc_f64(w)?)
        } else {
            Self::Detached(upload(exec, &vec![1i32; w])?)
        })
    }

    pub(super) fn observe(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
        out: Arg,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        let s = &state.resident.sampler;
        let saved = match self {
            Self::Detached(mask) => {
                let interval = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
                state
                    .resident
                    .enqueue_complex_factor(exec, &interval, mask)?;
                &s.logip
            }
            Self::Reweight => &s.logip,
            Self::Lanczos(log) => log,
        };
        let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: all three paths have completed factorization for each
        // walker-plane on this stream. Read scratch before Lanczos reuses it.
        unsafe {
            exec.launch(
                module.function("physcal_bf_drift")?,
                (1, 1, 1),
                32,
                0,
                &[
                    out,
                    p(saved)?,
                    p(&state.buffers.logs)?,
                    p(&s.pfinv_pf)?,
                    p(&s.pfinv_st)?,
                    p(&s.weights)?,
                    i(s.geom.walkers),
                    i(s.geom.nqp),
                    Arg::I((window == 0).into()),
                    p(&state.resident.error)?,
                ],
            )
        }
    }
}
