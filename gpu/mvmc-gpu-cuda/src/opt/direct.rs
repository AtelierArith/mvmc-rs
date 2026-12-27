//! Shared device-side direct SR assembly and factorization.
use super::{i, Arg, DeviceBuffer, RawExec, RawModule};
use mvmc_expert_parsers::types::ModParaParameters;

pub(crate) enum SrMode {
    Opt(usize),
    GrandCanonical,
}

/// All operands and both solver status words stay resident through opt_update.
pub(crate) struct DirectSystem<'a> {
    pub(crate) gram: &'a DeviceBuffer,
    pub(crate) mean: &'a DeviceBuffer,
    pub(crate) variance: &'a DeviceBuffer,
    pub(crate) cutoff: &'a DeviceBuffer,
    pub(crate) history: &'a DeviceBuffer,
    pub(crate) rhs: &'a DeviceBuffer,
    pub(crate) ho: &'a DeviceBuffer,
    pub(crate) flags: &'a DeviceBuffer,
    pub(crate) workspace: &'a DeviceBuffer,
    pub(crate) info: &'a DeviceBuffer,
    pub(crate) workspace_len: usize,
    pub(crate) dim: usize,
    pub(crate) samples: usize,
}
impl DirectSystem<'_> {
    /// # Safety
    /// All allocations must belong to this stream and cover the checked system
    /// dimension, selected history slot, solver workspace and two INFO words.
    /// An optional weight total must remain valid until the stream completes.
    pub(crate) unsafe fn enqueue(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        mp: &ModParaParameters,
        total: Arg,
        mode: SrMode,
    ) -> tenferro_tensor::Result<()> {
        let (step, gc) = match mode {
            SrMode::Opt(step) => (step, 0),
            SrMode::GrandCanonical => (0, 1),
        };
        let np = self.dim;
        let w = self.samples;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        // SAFETY: Gram, workspace and SR vectors were allocated for np parameters.
        unsafe {
            exec.launch(
                module.function("opt_variance")?,
                (np.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &[
                    p(self.variance)?,
                    p(self.gram)?,
                    p(self.mean)?,
                    i(np),
                    i(w),
                    total,
                ],
            )?;
            exec.launch(
                module.function("opt_cutoff")?,
                (1, 1, 1),
                1,
                0,
                &[
                    p(self.cutoff)?,
                    p(self.variance)?,
                    p(self.mean)?,
                    p(self.history)?,
                    i(step),
                    i(np),
                    Arg::D(mp.dsr_opt_red_cut),
                    Arg::I(gc),
                ],
            )?;
            exec.launch(
                module.function("opt_system")?,
                (np.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[
                    p(self.gram)?,
                    p(self.rhs)?,
                    p(self.ho)?,
                    p(self.mean)?,
                    p(self.variance)?,
                    p(self.cutoff)?,
                    p(self.flags)?,
                    i(np),
                    i(w),
                    Arg::D(mp.dsr_opt_sta_del),
                    Arg::D(mp.dsr_opt_step_dt),
                    total,
                    Arg::I(gc),
                ],
            )?;
            exec.dpotrf_solve(
                exec.ptr(self.gram)?,
                exec.ptr(self.rhs)?,
                np,
                exec.ptr(self.workspace)?,
                self.workspace_len,
                exec.ptr(self.info)?,
            )?;
        }
        Ok(())
    }
}
