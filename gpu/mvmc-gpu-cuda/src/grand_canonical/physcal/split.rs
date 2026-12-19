//! One resident chain per device, with identical tapes and disjoint
//! projection and measurement work. Only bin totals reach the host.
use super::*;
use std::sync::mpsc::sync_channel;
use tenferro_ext::raw_exec::{raw_exec_counters, DeviceExchange};

type Bin = (Vec<f64>, f64);

pub(super) struct Worker<'a> {
    plan: &'a Plan,
    data: &'a ExpertModeData,
    replay: Option<Sfmt19937Rng>,
    chain: Option<Chain>,
}

impl<'a> Worker<'a> {
    pub(super) fn new(
        plan: &'a Plan,
        data: &'a ExpertModeData,
        sampling: GcSampling,
        rng: Sfmt19937Rng,
    ) -> Self {
        Self {
            plan,
            data,
            replay: matches!(sampling, GcSampling::CReplay).then_some(rng),
            chain: None,
        }
    }

    pub(super) fn bin(
        &mut self,
        backend: &mut CudaEngine,
        slater: &SlaterElmFlat<Complex64>,
        bin: usize,
        group: Option<(usize, DeviceExchange)>,
    ) -> std::result::Result<Bin, String> {
        let metrics = group
            .as_ref()
            .filter(|_| std::env::var_os("MVMC_GPU_SPLIT_METRICS").is_some())
            .map(|(r, _)| (*r, raw_exec_counters()));
        let free = self
            .chain
            .is_none()
            .then(|| crate::device_free_bytes(backend))
            .transpose()
            .map_err(|e| format!("GC bin {bin}: GC memory preflight: {e}"))?;
        let values = with_kernel_exec(backend, "gc.physcal", |exec| {
            if let Some(free) = free {
                self.chain = Some(
                    self.plan
                        .chain(exec, free, self.data, self.replay.as_mut())?,
                );
            }
            let chain = self.chain.as_mut().unwrap();
            chain.group = group;
            self.plan.run_inner(
                exec,
                self.data,
                slater,
                chain,
                bin != 0,
                None,
                |_, _, _, _| Ok(()),
            )
        })
        .map_err(|e| format!("GC bin {bin}: {}", crate::cuda_error(e)))?;
        if let Some((rank, before)) = metrics {
            eprintln!(
                "GC split bin={bin} rank={rank} total={:?}",
                raw_exec_counters() - before
            );
        }
        Ok(values)
    }
}

pub(in crate::grand_canonical) fn pool(
    (mut a, wa): Bin,
    (b, wb): Bin,
) -> std::result::Result<Bin, String> {
    let weight = wa + wb;
    if a.len() != b.len() || !weight.is_finite() || weight <= 0. {
        return Err("invalid GC split measurement or total weight".into());
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x = (*x + y) / weight;
        if !x.is_finite() {
            return Err("nonfinite pooled GC measurement".into());
        }
    }
    Ok((a, weight))
}

pub(super) fn run(
    backend: &mut CudaEngine,
    mut root: Worker<'_>,
    state: &mut VmcOptimizationState,
    output: GcOutput<'_>,
) -> std::result::Result<(), String> {
    let [_, peer] = crate::opt::matching_devices(backend.runtime().device_ordinal())?;
    let data = root.data;
    let plan = root.plan;
    let replay = root.replay.clone();
    let slater = state.slater_matrix.slater_elm.clone();
    std::thread::scope(|scope| {
        let (send, requests) = sync_channel(0);
        let (reply, results) = sync_channel(0);
        let thread = scope.spawn(move || -> std::result::Result<(), String> {
            let mut device = CudaEngine::open(peer).map_err(|e| e.to_string())?;
            let mut worker = Worker {
                plan,
                data,
                replay,
                chain: None,
            };
            for (bin, endpoint) in requests {
                let result = worker.bin(&mut device, &slater, bin, Some((1, endpoint)))?;
                if reply.send(result).is_err() {
                    break;
                }
            }
            Ok(())
        });
        let result = (|| {
            for bin in 0..data.modpara.n_data_qty_smp.max(0) as usize {
                let [a, b] = DeviceExchange::pair();
                send.send((bin, b)).map_err(|_| "GC peer unavailable")?;
                let local =
                    root.bin(backend, &state.slater_matrix.slater_elm, bin, Some((0, a)))?;
                let other = results.recv().map_err(|_| "GC peer failed")?;
                let (v, wc) = pool(local, other)?;
                write_bin(data, state, bin, output, &v, wc)?;
            }
            Ok(())
        })();
        // Release either rendezvous before joining a failed bin.
        drop(send);
        drop(results);
        drop(root);
        crate::split_result(result, thread.join(), "GC peer panicked")
    })
}

#[cfg(all(test, feature = "two-gpu-tests"))]
#[test]
#[ignore = "requires two matching CUDA devices for GC chain traces"]
fn two_gpu_gc_chain_trace_and_nonunit_weights() {
    for sampling in [GcSampling::CReplay, GcSampling::Xorwow { walkers: 1 }] {
        check_trace(sampling);
    }
}

#[cfg(all(test, feature = "two-gpu-tests"))]
fn check_trace(sampling: GcSampling) {
    use crate::grand_canonical::tests::download;
    use crate::numerical_comparison::assert_close;
    use tenferro_gpu::cuda::CudaDeviceId;
    let [left, right] = crate::opt::matching_devices(0).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let list = fixtures.join("gc_822/projected/namelist.def");
    let (mut data, _) = mvmc_core::ExpertInput::parse_namelist(&list)
        .unwrap()
        .into_parts();
    data.modpara.nsplit_size = 2;
    data.modpara.reweight = 1;
    data.modpara.n_data_qty_smp = 2;
    // A single replay walker assigns the first half of each bin to rank
    // zero. Change only its saved endpoint logs after the decision.
    let plan = Plan::new(&data, sampling).unwrap();
    let (state, rng) = plan
        .initialize(
            &mut data,
            &list,
            InitialDef::Path(fixtures.join("gc_811/general/initial.def")),
        )
        .unwrap();
    let run = |device: CudaDeviceId, group: Option<(usize, [DeviceExchange; 2])>| {
        let mut gpu = CudaEngine::open(device).unwrap();
        let mut tape = rng.clone();
        let mut trace = Vec::new();
        let mut bins = Vec::new();
        let mut chain = None;
        let mut links = group.map(|(r, links)| links.into_iter().map(move |link| (r, link)));
        let free = crate::device_free_bytes(&gpu).unwrap();
        for bin in 0..2 {
            let result = with_kernel_exec(&mut gpu, "gc.split.trace", |exec| {
                if chain.is_none() {
                    let replay = matches!(sampling, GcSampling::CReplay).then_some(&mut tape);
                    chain = Some(plan.chain(exec, free, &data, replay)?);
                }
                let chain = chain.as_mut().unwrap();
                chain.group = links.as_mut().and_then(Iterator::next);
                let mut row = 0;
                plan.run_inner(
                    exec,
                    &data,
                    &state.slater_matrix.slater_elm,
                    chain,
                    bin != 0,
                    None,
                    |exec, walkers, cursors, m| {
                        let decision = download::<i32>(exec, walkers.decisions())?[0];
                        let labels = download::<i32>(exec, walkers.current())?;
                        trace.push((
                            labels[..=labels[0] as usize].to_vec(),
                            labels[9..].to_vec(),
                            decision,
                            download::<i32>(exec, cursors)?[0],
                        ));
                        if row < 32 {
                            let mut logs = download::<f64>(exec, m.values())?;
                            logs[2 * decision as usize] -= std::f64::consts::LN_2;
                            // SAFETY: upload the same five fields just downloaded.
                            unsafe {
                                exec.upload(exec.ptr(m.values())?, &logs)?;
                            }
                        }
                        row += 1;
                        Ok(())
                    },
                )
            })
            .unwrap();
            bins.push(result);
        }
        (trace, bins)
    };
    let (expected, bins) = run(left, None);
    let [a, b] = DeviceExchange::pair();
    let [c, d] = DeviceExchange::pair();
    let ((l, x), (r, y)) = std::thread::scope(|s| {
        let other = s.spawn(|| run(right, Some((1, [b, d]))));
        (run(left, Some((0, [a, c]))), other.join().unwrap())
    });
    assert_eq!(expected.len(), 128);
    assert_eq!(l, expected);
    assert_eq!(r, expected);
    if matches!(sampling, GcSampling::CReplay) {
        let reference =
            std::fs::read_to_string(fixtures.join("gc_822/projected/expected/state.txt")).unwrap();
        for (i, line) in reference
            .lines()
            .filter(|line| line.starts_with("SAMPLE "))
            .enumerate()
        {
            let labels: Vec<i32> = line
                .split('|')
                .next()
                .unwrap()
                .split_whitespace()
                .skip(2)
                .map(|v| v.parse().unwrap())
                .collect();
            // C dumps all eight slots, including unused storage beyond N.
            assert_eq!(l[i].0, &labels[..=labels[0] as usize]);
            let occ: Vec<i32> = line
                .split('|')
                .nth(2)
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(l[i].1, occ);
        }
    }
    for ((a, b), (single, _)) in x.into_iter().zip(y).zip(bins) {
        // 32 weights of four and 32 of one, with log/exp roundoff.
        assert_close(a.1, 128., 2e-11, 0., "prefix weight");
        assert_close(b.1, 32., 2e-11, 0., "suffix weight");
        let (means, _) = pool(a, b).unwrap();
        for (actual, expected) in means.into_iter().zip(single) {
            assert_close(actual, expected, 1e-12, 1e-12, "pooled GC numerator");
        }
    }
}
