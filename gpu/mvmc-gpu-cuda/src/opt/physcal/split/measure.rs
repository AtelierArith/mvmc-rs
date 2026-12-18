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
        // the initial positions every window, so no warmup or proposal tape is needed.
        let local = OptConfig {
            walkers: Some(range.len()),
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
        let report =
            VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, state.model.complex, state.model.fsz);
        Ok(Self {
            state,
            measurement,
            report,
            first: range.start,
            walkers,
        })
    }

    pub(super) fn enqueue(
        &self,
        exec: &RawExec<'_, '_>,
        live: &State,
        window: usize,
    ) -> tenferro_tensor::Result<()> {
        let source = &live.resident.sampler;
        let target = &self.state.resident.sampler;
        if source.geom.walkers != self.walkers
            || source.geom.n != target.geom.n
            || source.geom.nsite != target.geom.nsite
            || live.model.fsz != self.state.model.fsz
            || live.model.lanes() != self.state.model.lanes()
        {
            return Err(gpu_error("split PhysCal sampler geometry mismatch"));
        }
        let means = &self.measurement.means;
        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        // Snapshot before the scheduled spin-projection or SpinJastrow refresh.
        // Propagate a failed live refresh even on the final window of the bin.
        self.state.copy_sampled_logs(exec, live, self.first)?;
        let refresh = Measurement::refresh_real(&live.model);
        if refresh {
            live.rebuild_all(exec, &module)?;
        }
        // SAFETY: both states belong to this device. The C sample range
        // lies within the replicated walker-major i32 position table. Each
        // local walker occupies exactly n slots. FSZ slots already include
        // the spin offset, including after flips. Error words are one i32.
        unsafe {
            exec.copy_device(
                exec.ptr(&target.ele)?,
                tenferro_ext::raw_exec::at(exec.ptr(&source.ele)?, self.first * target.geom.n),
                target.ele.byte_len(),
            )?;
            let status = exec.ptr(&self.state.resident.error)?;
            let sampler = exec.ptr(&live.resident.error)?;
            if window == 0 {
                exec.copy_device(status, sampler, size_of::<i32>())?;
                exec.zero_bytes(exec.ptr(means)?, means.byte_len())?;
            } else {
                // A successful later hop must preserve an earlier measurement
                // failure until the terminal bin download checks the shard.
                exec.launch(
                    module.function("opt_merge_error")?,
                    (1, 1, 1),
                    1,
                    0,
                    &[Arg::P(status), Arg::P(sampler)],
                )?;
            }
        }

        partition::copy_rbm_theta(exec, live, &self.state, self.first)?;
        // Measurement::observe handles scheduled refreshes and detached
        // reweighting. Only ordinary unweighted rows still need fresh factors.
        if !refresh && self.state.buffers.reweight.is_none() {
            self.state.rebuild_all(exec, &module)?;
        }
        self.measurement.observe(exec, &self.state, window)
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
        if self.state.buffers.reweight.is_some() {
            // physcal_reduce accumulates raw weighted numerators and Wc.
            // Either range can be empty. decode_bin checks the global divisor.
            for (left, right) in local.iter_mut().zip(other) {
                *left += right;
                if !left.is_finite() {
                    return Err("nonfinite combined split PhysCal measurement".into());
                }
            }
            Ok(())
        } else {
            combine_means(local, other, self.walkers)
        }
    }

    pub(super) fn write(
        &mut self,
        live: &State,
        values: &[f64],
        bin: usize,
        output: &Path,
        binary: bool,
    ) -> Result<(), String> {
        // For unweighted runs decode_bin uses the full walker count to
        // recover Wc from the number of windows.
        self.measurement
            .write_bin(values, live, &mut self.report, bin, output, binary)
    }
}

// Reduce real and imaginary lanes independently. The energy second moment
// already contains the mean of |E|², which cannot be recovered from mean E.
// Both kernels supply one normalization slot per window. C SplitLoop gives
// the odd walker to rank 1.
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

    #[cfg(feature = "two-gpu-tests")]
    #[test]
    #[ignore = "requires CUDA"]
    fn two_gpu_physcal_keeps_earlier_shard_error() {
        for weighted in [false, true] {
            let path = super::super::tests::input("split-sticky", 3, 0, 1);
            check_sticky_error(&path, weighted);
        }
        let path = super::super::windows::complex::input("split-sticky-complex");
        check_sticky_error(&path, false);
    }

    #[cfg(feature = "two-gpu-tests")]
    fn check_sticky_error(path: &Path, weighted: bool) {
        if weighted {
            let file = path.with_file_name("modpara.def");
            let controls = std::fs::read_to_string(&file).unwrap();
            std::fs::write(file, format!("{controls}\nreweight 1\n")).unwrap();
        }
        let config = OptConfig {
            walkers: Some(17),
            nsteps: 3,
            seed: Some(79),
            ..Default::default()
        };
        let model = Model::prepare_for_execution(
            mvmc_core::ExpertInput::parse_namelist(path).unwrap(),
            &config,
            true,
            Some(&path.with_file_name("zqp_opt.dat")),
            true,
        )
        .unwrap();
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let worker = super::super::Worker::new(&mut engine, model, &config, 0, 17).unwrap();
        let shard = &worker.shard;
        assert_eq!(shard.state.buffers.reweight.is_some(), weighted);
        let error = with_raw_exec(&mut engine, "split.inject", |exec| {
            shard.enqueue(exec, &worker.live, 0)?;
            let code = [ResidentFailure::Energy.code().unwrap()];
            // SAFETY: inject one i32 into the shard's own status word.
            unsafe {
                exec.upload(exec.ptr(&shard.state.resident.error)?, &code)?;
            }
            for window in 1..3 {
                shard.enqueue(exec, &worker.live, window)?;
            }
            shard.download(exec)
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("nonfinite local energy"),
            "{error}"
        );
    }

    #[test]
    fn split_bin_pools_complex_energy_and_its_second_moment() {
        // Two walkers with E = 3i and three with E = 1 - 2i. Imaginary parts
        // cancel only after pooling, while their squares still contribute.
        let mut left = [0., 3., 9., 1., 0., 0.];
        combine_means(&mut left, &[1., -2., 5., 1., 0., 0.], 5).unwrap();
        for (got, want) in left.into_iter().zip([0.6_f64, 0., 6.6, 1., 0., 0.]) {
            // The exact integer numerators are divided by five once.
            assert!((got - want).abs() <= f64::EPSILON * want.abs().max(1.));
        }
    }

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
