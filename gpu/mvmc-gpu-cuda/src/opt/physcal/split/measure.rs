//! C VMCMainCal splits saved configurations across the ranks. Each rank
//! needs *all* projection planes for its local energy and Green functions.
use super::super::*;
use mvmc_core::parallel::partition_range;
use mvmc_core::state::VmcOptimizationState;

pub(super) struct Shard {
    state: State,
    measurement: Measurement,
    report: VmcOptimizationState,
    first: usize,
    walkers: usize,
}

impl Shard {
    pub(super) fn prepare<B: Engine + ?Sized>(
        engine: &mut B,
        full_model: Model,
        config: &OptConfig,
        rank: usize,
        walkers: usize,
    ) -> Result<Self, String> {
        if rank >= 2 || walkers < 2 {
            return Err("split PhysCal requires two nonempty sample ranges".into());
        }
        let range = partition_range(walkers, 2, rank);
        let operators = Operators::prepare(&full_model)?;
        // This state never draws a proposal. The live configuration supplies
        // the initial positions every bin, so no warmup or proposal tape is needed.
        let local = OptConfig {
            walkers: Some(range.len()),
            nsteps: 1,
            samples_per_walker: 1,
            warmup: Some(0),
            interval: Some(0),
            ..config.clone()
        };
        let state = State::prepare_with_derivatives(engine, full_model, &local, false)?;
        with_raw_exec(engine, "mvmc.physcal.split.slater", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            state.slater(exec, &module)
        })
        .map_err(|error| error.to_string())?;
        let measurement =
            Measurement::prepare_output(engine, operators, &state, Output::IndexedBin)?;
        Ok(Self {
            state,
            measurement,
            report: VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false),
            first: range.start,
            walkers,
        })
    }

    pub(super) fn enqueue(
        &self,
        exec: &RawExec<'_, '_>,
        live: &State,
    ) -> tenferro_tensor::Result<()> {
        let source = &live.resident.sampler;
        let target = &self.state.resident.sampler;
        if source.geom.walkers != self.walkers
            || source.geom.n != target.geom.n
            || source.geom.nsite != target.geom.nsite
        {
            return Err(gpu_error("split PhysCal sampler geometry mismatch"));
        }
        let means = &self.measurement.means;
        // SAFETY: both states belong to this device. The C sample range
        // lies within the replicated walker-major i32 position table. Each
        // local walker occupies exactly n slots. Error words are one i32.
        unsafe {
            exec.copy_device(
                exec.ptr(&target.ele)?,
                tenferro_ext::raw_exec::at(exec.ptr(&source.ele)?, self.first * target.geom.n),
                target.ele.byte_len(),
            )?;
            exec.copy_device(
                exec.ptr(&self.state.resident.error)?,
                exec.ptr(&live.resident.error)?,
                size_of::<i32>(),
            )?;
            exec.zero_bytes(exec.ptr(means)?, means.byte_len())?;
        }

        // Measurement::observe rebuilds real spin-projected and SpinJastrow
        // tables before opt_counts. For every other real input explicitly
        // replace the previous bin's factors first. opt_counts derives the
        // occupations, lookup, projectors and signed overlap from this shard.
        let model = &self.state.model;
        if model.nj == model.ncharge && model.data.modpara.nsp_gauss_leg <= 1 {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            self.state.rebuild_all(exec, &module)?;
        }
        self.measurement.observe(exec, &self.state, 0)
    }

    /// Terminal bin boundary. Only a status word and packed means leave the device.
    pub(super) fn download(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<Vec<f64>> {
        let mut values = vec![0.; self.measurement.output_len];
        self.measurement
            .download_measurement(exec, &self.state, &mut values)?;
        self.measurement.validate_means(&self.state, &values)?;
        Ok(values)
    }

    pub(super) fn combine(&self, local: &mut [f64], other: &[f64]) -> Result<(), String> {
        if self.first != 0
            || local.len() != self.measurement.output_len
            || local.len() != other.len()
        {
            return Err("invalid split PhysCal result on rank zero".into());
        }
        combine_means(local, other, self.walkers)
    }

    pub(super) fn write(
        &mut self,
        live: &State,
        values: &[f64],
        bin: usize,
        output: &Path,
        binary: bool,
    ) -> Result<(), String> {
        // decode_bin uses the walker count to recover Wc from the number
        // of windows. Only the live state has the full width of this bin.
        self.measurement
            .write_bin(values, live, &mut self.report, bin, output, binary)
    }
}

// physcal_reduce produces unweighted means, including E², and one
// normalization slot per window. C SplitLoop gives the odd walker to rank 1.
fn combine_means(local: &mut [f64], other: &[f64], walkers: usize) -> Result<(), String> {
    let n0 = partition_range(walkers, 2, 0).len();
    let n1 = walkers - n0;
    for (left, right) in local.iter_mut().zip(other) {
        *left = (*left * n0 as f64 + *right * n1 as f64) / walkers as f64;
        if !left.is_finite() {
            return Err("nonfinite combined split PhysCal measurement".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_bin_weights_the_longer_second_range() {
        // Energies [1,3] and [2,4,6] give pooled E=16/5 and E²=66/5.
        // The additional Green row is one on rank zero and zero on rank one.
        let mut left = [2., 1., 5., 1., 0., 0.];
        combine_means(&mut left, &[4., 0., 56. / 3., 1., 0., 0.], 5).unwrap();
        for (got, want) in left.into_iter().zip([3.2_f64, 0.4, 13.2, 1., 0., 0.]) {
            // Two rounded rank means, a weighted sum and one final division.
            assert!((got - want).abs() <= 4. * f64::EPSILON * want.abs());
        }
    }
}
