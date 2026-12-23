//! Normal BackFlow measurement drift, independent of component repair.
use super::*;
use std::{
    fs,
    io::{self, Write},
};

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
            Self::Detached(exec.upload_i32(&vec![1; w])?)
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
                let interval = crate::load_module(exec, INTERVAL_KERNELS)?;
                state
                    .resident
                    .enqueue_complex_factor(exec, &interval, mask)?;
                &s.logip
            }
            Self::Reweight => &s.logip,
            Self::Lanczos(log) => log,
        };
        let module = crate::load_module(exec, PHYS_KERNELS)?;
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

impl Measurement {
    /// Reset only the bin counters at the start of the next bin. The
    /// per-walker RepairHistory immediately after them must stay live.
    pub(super) fn reset_drift(
        exec: &RawExec<'_, '_>,
        state: &State,
    ) -> tenferro_tensor::Result<()> {
        let history = state.resident.history.as_ref().expect("logged sampler");
        // SAFETY: device/src/interval/repair.rs reserves the first eight words for counters.
        unsafe { exec.zero_bytes(exec.ptr(history)?, size_of::<[u64; 8]>()) }
    }

    /// Download one status word and one packed aggregate, including diagnostics.
    pub(super) fn download_measurement(
        &self,
        exec: &RawExec<'_, '_>,
        state: &State,
    ) -> tenferro_tensor::Result<(Vec<f64>, Option<DriftReport>)> {
        let mut error = [0i32];

        // SAFETY: the resident status is one i32. A failed run exposes
        // only that word, before we touch the aggregate or counters.
        unsafe {
            exec.download(&mut error, exec.ptr(&state.resident.error)?)?;
        }
        if let Some(failure) = ResidentFailure::from_status(error[0]) {
            return Err(gpu_error(format!("GPU PhysCal failed: {failure}")));
        }
        // Even with no Green operators, the packed tensor includes the
        // energy row. Its logical size also covers any reserved drift tail.
        let len = self.means.byte_len() / size_of::<f64>();
        if state.resident.repair.logging {
            // Sampler history and BackFlow logging are mutually exclusive.
            // Copy the eight u64 counters verbatim to the reserved tail
            // on the same tenferro stream before the single result read.
            assert!(self.drift.is_none());
            assert_eq!(len.checked_sub(self.output_len), Some(8));
            let history = state.resident.history.as_ref().expect("logged sampler");
            // SAFETY: history starts with 64 bytes of counters. Both
            // allocations remain live through the following download.
            unsafe {
                exec.copy_device(
                    tenferro_ext::raw_exec::at8(exec.ptr(&self.means)?, self.output_len),
                    exec.ptr(history)?,
                    size_of::<[u64; 8]>(),
                )?;
            }
        }
        let mut output = exec.download_f64(&self.means, len)?;
        // Decode the integer tail before floating-point finiteness checks.
        let drift = if state.resident.repair.logging {
            Some(DriftReport::Sampler(std::array::from_fn(|i| {
                output[self.output_len + i].to_bits()
            })))
        } else {
            self.drift
                .as_ref()
                .map(|_| DriftReport::Backflow(BackflowDrift::read(&output[self.output_len..])))
        };
        output.truncate(self.output_len);
        Ok((output, drift))
    }
}

impl DriftReport {
    /// Write the single aggregate produced by the resident window interface.
    pub fn write_window(self, output: &Path) -> io::Result<()> {
        self.write(
            &mut fs::File::create(output.join("sampler_drift_gpu.dat"))?,
            None,
        )
    }

    pub(super) fn write_indexed(self, output: &Path, bin: i64) -> io::Result<()> {
        if bin == 0 {
            fs::create_dir_all(output)?;
        }
        let mut file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(bin == 0)
            .append(bin != 0)
            .open(output.join("sampler_drift_gpu.dat"))?;
        self.write(&mut file, Some(bin))
    }

    fn write(self, mut file: impl Write, index: Option<i64>) -> io::Result<()> {
        let bin = index.unwrap_or_default();
        match self {
            Self::Backflow(drift) => {
                use mvmc_core::sampling::repair::{format_drift_record, DriftRecord};
                if bin == 0 {
                    writeln!(file, "# GPU BackFlow measurement summary")?;
                    writeln!(file, "# Q bin samples nonfinite maxAbsDrift gt1e6 gt1e3 gt1 accepts refreshAccepts components")?;
                    writeln!(file, "# B bin lanczosRejectRebuild lanczosRejectNonfinite")?;
                }
                // BackFlow has no component repair. C's last three Q counters are zero.
                let counts = format_drift_record(&DriftRecord::Backflow {
                    bin,
                    rejected: [drift.rebuild_rejects, drift.nonfinite_rejects],
                });
                write!(
                    file,
                    "Q {bin} {} {} {} {} {} {} 0 0 0\n{counts}",
                    drift.samples,
                    drift.nonfinite,
                    mvmc_core::io::format_c_e(drift.max_abs_drift, 17),
                    drift.gt1e6,
                    drift.gt1e3,
                    drift.gt1
                )
            }
            Self::Sampler(counts) => {
                if bin == 0 {
                    let label = if index.is_some() { "bin " } else { "" };
                    writeln!(file,"# {label}refresh_accepts components reference step minimum invalid_proposals recovered rollback")?;
                }
                if index.is_some() {
                    write!(file, "{bin} ")?;
                }
                let [accepts, components, reference, step, minimum, invalid, recovered, rollback] =
                    counts;
                writeln!(file, "{accepts} {components} {reference} {step} {minimum} {invalid} {recovered} {rollback}")
            }
        }
    }
}

#[test]
fn indexed_drift_appends_one_record_per_bin_and_keeps_window_layout() {
    let tmp = std::env::temp_dir().join(format!("drift-report-{}", std::process::id()));
    let read = || fs::read_to_string(tmp.join("sampler_drift_gpu.dat")).unwrap();
    let sampler = DriftReport::Sampler([10, 11, 12, 13, 14, 15, 16, 17]);
    sampler.write_indexed(&tmp, 0).unwrap();
    DriftReport::Sampler([0; 8]).write_indexed(&tmp, 1).unwrap();
    let text = read();
    assert!(text.starts_with("# bin refresh_accepts "));
    assert_eq!(
        text.lines().skip(1).collect::<Vec<_>>(),
        ["0 10 11 12 13 14 15 16 17", "1 0 0 0 0 0 0 0 0"]
    );
    sampler.write_window(&tmp).unwrap();
    let text = read();
    assert_eq!(text.lines().count(), 2);
    assert!(text.starts_with("# refresh_accepts "));
    assert!(text.ends_with("\n10 11 12 13 14 15 16 17\n"));
    for bin in 0..2 {
        DriftReport::Backflow(BackflowDrift {
            samples: 64,
            rebuild_rejects: bin as u64,
            ..Default::default()
        })
        .write_indexed(&tmp, bin)
        .unwrap();
    }
    let text = read();
    assert_eq!(text.lines().count(), 7);
    assert!(text.contains("\nQ 0 64 "));
    assert!(text.contains("\nB 0 0 0\nQ 1 64 "));
    assert!(text.ends_with("\nB 1 1 0\n"));
    fs::remove_dir_all(tmp).unwrap();
}
