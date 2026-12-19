//! C VMCMainCal splits saved configurations across the ranks. Each rank
//! needs *all* projection planes for its local energy and Green functions.
use super::super::*;
use mvmc_core::parallel::partition_range;
use mvmc_core::state::VmcOptimizationState;
use tenferro_ext::raw_exec::DeviceExchange;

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
        let state = State::prepare_buffers(
            engine,
            full_model,
            &local,
            crate::opt::memory::Run::Bin {
                walkers,
                phase: crate::opt::memory::BinPhase::Shard(rank),
            },
        )?;
        with_raw_exec(engine, "mvmc.physcal.split.slater", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            state.slater(exec, &module)
        })
        .map_err(|error| error.to_string())?;
        let mut measurement =
            Measurement::prepare_output(engine, operators, &state, Output::IndexedBin)?;
        if let Some(ls) = &mut measurement.lanczos {
            ls.window_walkers = walkers;
            ls.first_walker = range.start;
            if let Some(weighted) = &mut ls.weighted {
                let counts = with_raw_exec(engine, "split.support.counts", |exec| {
                    exec.alloc_bytes(2 * state.steps * size_of::<i32>())
                })
                .map_err(|error| error.to_string())?;
                weighted.split_counts = Some(counts);
            }
        }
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
        if live.resident.sampler.geom.walkers != self.walkers
            || live.model.lanes() != self.state.model.lanes()
        {
            return Err(gpu_error("split PhysCal sampler geometry mismatch"));
        }
        let means = &self.measurement.means;
        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        // Snapshot before the scheduled spin-projection or SpinJastrow refresh.
        // Propagate a failed live refresh even on the final window of the bin.
        self.state.copy_sampled_logs(exec, live, self.first)?;
        // Match the single-device refresh before the next sampling interval.
        let refresh = self.measurement.refresh_sampler(live);
        if refresh {
            live.rebuild_all(exec, &module)?;
        }
        partition::copy_configuration(exec, live, &self.state, self.first)?;
        // SAFETY: each state has one i32 status word on this device.
        unsafe {
            let status = exec.ptr(&self.state.resident.error)?;
            let sampler = exec.ptr(&live.resident.error)?;
            if window == 0 {
                exec.copy_device(status, sampler, size_of::<i32>())?;
                exec.zero_bytes(exec.ptr(means)?, means.byte_len())?;
                // A sticky device error can skip later rows. Never exchange
                // stale or uninitialized counts while propagating that error.
                if let Some((_, counts)) = self.support_packet() {
                    exec.zero_bytes(exec.ptr(counts)?, counts.byte_len())?;
                }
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

    fn support_packet(&self) -> Option<(&lanczos::WeightedRows, &DeviceBuffer)> {
        let weighted = self.measurement.lanczos.as_ref()?.weighted.as_ref()?;
        Some((weighted, weighted.split_counts.as_ref()?))
    }

    /// Exchange either a second-step energy sum or the valid counts after
    /// filtering. Raw powers and weights stay on their original devices.
    pub(super) fn pool_support(
        &self,
        exec: &RawExec<'_, '_>,
        endpoint: DeviceExchange,
    ) -> tenferro_tensor::Result<()> {
        let rank = usize::from(self.first != 0);
        if let Some(rows) = self
            .measurement
            .lanczos
            .as_ref()
            .and_then(|ls| ls.second_rows.as_ref())
        {
            // Until centering, the first two output slots hold the two
            // local energy sums. Each rank sends exactly one FP64 value.
            let offset = self.measurement.lanczos_offset;
            let range = |r: usize| (offset + r) * 8..(offset + r + 1) * 8;
            let mut link = endpoint.bind(exec, range(rank), range(1 - rank))?;
            link.exchange(&self.measurement.means)?;
            let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
            // SAFETY: the exchange initialized both slots on this stream.
            // Rows hold three complex powers per local walker and window.
            unsafe {
                exec.launch(
                    module.function("ls_split_second")?,
                    (1, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(tenferro_ext::raw_exec::at8(
                            exec.ptr(&self.measurement.means)?,
                            offset,
                        )),
                        Arg::P(exec.ptr(rows)?),
                        i(self.state.resident.sampler.geom.walkers),
                        i(self.walkers),
                        i(self.first),
                        i(self.state.steps),
                        Arg::I(self.state.model.complex.into()),
                        Arg::P(exec.ptr(&self.state.resident.error)?),
                    ],
                )?;
            }
            return link.finish();
        }
        let Some((weighted, counts)) = self.support_packet() else {
            return Ok(());
        };
        let bytes = self.state.steps * size_of::<i32>();
        let range = |r: usize| r * bytes..(r + 1) * bytes;
        let mut link = endpoint.bind(exec, range(rank), range(1 - rank))?;
        link.exchange(counts)?;
        let module = crate::resident_module(exec, PHYS_SOURCE, PHYS_KERNELS)?;
        // SAFETY: both count ranges are populated on this stream. The local
        // row buffer covers all windows, and the full sample count fits i32.
        unsafe {
            exec.launch(
                module.function("ls_split_support")?,
                (1, 1, 1),
                1,
                0,
                &[
                    Arg::P(tenferro_ext::raw_exec::at8(
                        exec.ptr(&self.measurement.means)?,
                        self.measurement.lanczos_offset,
                    )),
                    Arg::P(exec.ptr(&weighted.rows)?),
                    i(self.state.resident.sampler.geom.walkers),
                    i(self.state.steps),
                    Arg::I(self.state.model.complex.into()),
                    Arg::P(exec.ptr(counts)?),
                    i(rank),
                    Arg::P(exec.ptr(&self.state.resident.error)?),
                ],
            )?;
        }
        link.finish()
    }

    /// Terminal bin boundary. Only a status word and packed means leave the device.
    pub(super) fn download(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<Vec<f64>> {
        let mut values = vec![0.; self.measurement.output_len];
        self.measurement
            .download_measurement(exec, &self.state, &mut values)?;
        // The C rejection limit is collective. An empty shard can still
        // contribute to a valid bin on the other device.
        self.measurement.validate_finite(&self.state, &values)?;
        Ok(values)
    }

    #[cfg(all(test, feature = "two-gpu-tests"))]
    pub(super) fn inject_nonfinite(&mut self, local_index: usize) {
        self.measurement
            .lanczos
            .as_mut()
            .unwrap()
            .inject_fsz_nonfinite = Some(local_index);
    }

    pub(super) fn combine(&self, local: &mut [f64], other: &[f64]) -> Result<(), String> {
        if self.first != 0
            || local.len() != self.measurement.output_len
            || local.len() != other.len()
        {
            return Err("invalid split PhysCal result on rank zero".into());
        }
        // Ordinary unweighted entries are means. Lanczos QQQQ and support
        // blocks are sums, as are all reweighted numerators and Wc. Pool
        // those before write_bin performs the single global support check.
        let means = if self.measurement.energy_stride == 4 {
            0
        } else {
            self.measurement.lanczos_offset
        };
        combine_means(&mut local[..means], &other[..means], self.walkers)?;
        let guided = self.state.resident.guide_scale > 0.;
        let stats = self.measurement.lanczos_offset + lanczos::OUTPUT;
        let checked = self.measurement.checks_rows(&self.state);
        if checked {
            merge_rejections(&mut local[stats..], &other[stats..], self.walkers);
        }
        // Both second-step shards already used the same shift and global
        // normalization. Retain one shift and add the Gram contributions.
        let second =
            self.state.model.data.modpara.lanczos_step == 2 && self.measurement.lanczos.is_some();
        for (j, (left, right)) in local
            .iter_mut()
            .zip(other)
            .enumerate()
            .skip(means + usize::from(second))
        {
            if checked && (stats + 2..stats + 8).contains(&j) {
                continue;
            }
            // The guide counters and weight moments are additive. An empty
            // range can retain +inf for the minimum until the global audit.
            if guided && j == stats + 6 {
                *left = left.min(*right);
                continue;
            }
            if guided && j == stats + 7 {
                *left = left.max(*right);
                continue;
            }
            *left += right;
            if !left.is_finite() {
                return Err("nonfinite combined split PhysCal measurement".into());
            }
        }
        if checked {
            self.measurement
                .validate_means(&self.state, local)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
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

// Each shard records the first three rejections in local sample order.
// Recover window-major indices before selecting the global first three.
// The separate checked/rejected counters are summed with other bin totals.
fn merge_rejections(left: &mut [f64], right: &[f64], walkers: usize) {
    let mut entries = [(usize::MAX, 0.); 6];
    for (rank, stats) in [&*left, right].into_iter().enumerate() {
        let range = partition_range(walkers, 2, rank);
        for (i, &[index, reason]) in stats[2..8]
            .as_chunks::<2>()
            .0
            .iter()
            .take(stats[1] as usize)
            .enumerate()
        {
            let index = index as usize;
            let global = index / range.len() * walkers + range.start + index % range.len();
            entries[3 * rank + i] = (global, reason);
        }
    }
    entries.sort_unstable_by_key(|&(index, _)| index);
    for (slot, (index, reason)) in left[2..8].as_chunks_mut::<2>().0.iter_mut().zip(entries) {
        if index == usize::MAX {
            break;
        }
        *slot = [index as f64, reason];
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

    #[test]
    fn split_bin_orders_rejections_across_uneven_windows() {
        // With 2+3 walkers the shard-local samples 1,2,5 are global
        // samples 1,5,11. The peer contributes 2,4,8 in between.
        let mut root = [6., 3., 1., 0., 2., 1., 5., 1.];
        merge_rejections(&mut root, &[9., 3., 0., 1., 2., 0., 3., 0.], 5);
        assert_eq!(&root[2..], &[1., 0., 2., 1., 4., 0.]);
    }

    #[cfg(feature = "two-gpu-tests")]
    #[test]
    #[ignore = "requires CUDA"]
    fn two_gpu_physcal_keeps_earlier_shard_error() {
        for weighted in [false, true] {
            let path = super::super::tests::input("split-sticky", 3, 0, 1);
            check_sticky_error(&path, weighted);
            let path = super::super::bf_records::input(
                "sticky",
                super::super::bf_records::DH,
                "normal_real.dat",
            );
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
