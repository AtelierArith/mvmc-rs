//! Hardware validation of the two distinct C partitions on fixed saved samples (#1236).
use super::*;
use crate::opt::{complex_tests::download, dh_tests::Cpu, tests::close};
use mvmc_core::{observables::calculate_ip_real, parallel::partition_range};
use std::{fs, ops::Range, path::Path};
use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};

const SAMPLES: usize = 17; // Uneven split across the two devices.
const N: usize = 4;
const Q: usize = 4;

fn fixture(tag: &str) -> (PathBuf, Vec<i32>) {
    let path = lanczos_tests::corrected::four_electron_input(tag);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls).unwrap();
    fs::write(controls, text.replace("NLanczosMode 2", "NLanczosMode 0")).unwrap();
    let samples = include_str!("../../../../../tests/fixtures/guide_809/corrected/four/state.txt")
        .lines()
        .next()
        .unwrap()
        .strip_prefix("ele_idx ")
        .unwrap()
        .split_whitespace()
        .take(SAMPLES * N)
        .map(|x| x.parse().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(samples.len(), SAMPLES * N);
    (path, samples)
}

fn model(path: &Path, walkers: usize) -> (OptConfig, Model) {
    let config = OptConfig {
        walkers: Some(walkers),
        nsteps: 1,
        warmup: Some(0),
        interval: Some(0),
        initial_def: InitialDef::None,
        ..Default::default()
    };
    let model =
        Model::prepare_physcal(path, &config, Some(&path.with_file_name("zqp_opt.dat"))).unwrap();
    assert!(!model.complex && !model.fsz);
    assert_eq!((model.nq, model.nopt, model.ne), (Q, 0, N / 2));
    (config, model)
}

struct Reference {
    pf: Vec<f64>,
    partial: [f64; 2],
    ip: f64,
    row: Vec<f64>,
}

fn reference(path: &Path, labels: &[i32]) -> Vec<Reference> {
    let (_, m) = model(path, SAMPLES);
    let mut cpu = Cpu::new(&m, &m.parameters);
    labels
        .as_chunks::<N>()
        .0
        .iter()
        .map(|walker| {
            let (mut row, kappa) = opttrans_tests::cpu_rows(&mut cpu, &m, walker);
            for &(a, b) in &m.data.green_two_ex_indices {
                row.push(row[1 + a] * row[1 + b]);
            }
            let pf = cpu.state.slater_matrix.pf_m_real[..Q].to_vec();
            let partial = std::array::from_fn(|rank| {
                let r = partition_range(Q, 2, rank);
                calculate_ip_real(&pf, r.start, r.end, &cpu.data)
            });
            let ip = calculate_ip_real(&pf, 0, Q, &cpu.data);
            // Keep the frozen 4x4 fixture within the conditioning budget below.
            assert!(kappa < 60. && ip.abs() > 3.);
            assert_eq!(row.len(), 1 + 9 + 11 + 7);
            Reference {
                pf,
                partial,
                ip,
                row,
            }
        })
        .collect()
}

#[test]
fn two_gpu_fixture_has_nonzero_partial_overlaps() {
    let (path, labels) = fixture("two-gpu-host");
    let rows = reference(&path, &labels);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    for r in rows {
        assert!(r.partial.iter().all(|x| x.is_finite() && *x != 0.));
        close(
            "C-order overlap",
            &[r.partial.iter().sum()],
            &[r.ip],
            1e-13,
            1e-13,
        );
    }
}

// Only the real, canonical sampling tables are consumed by slater/rebuild/counts.
// PhysCal never evaluates a Green ratio using a partial denominator.
fn batch(engine: &mut CudaEngine, path: &Path, labels: &[i32], qp: Range<usize>) -> State {
    let before = raw_exec_counters();
    let (config, mut m) = model(path, labels.len() / N);
    let width = m.ns * m.ns;
    for map in [&mut m.pa, &mut m.pb, &mut m.sa, &mut m.sb] {
        *map = map[qp.start * width..qp.end * width].to_vec();
    }
    for table in [&mut m.weights, &mut m.cs, &mut m.cc, &mut m.ss] {
        *table = table[qp.clone()].to_vec();
    }
    m.nq = qp.len();
    let mut state = State::prepare_with_derivatives(engine, m, &config, false).unwrap();
    state.resident.delayed_updates = false;
    with_raw_exec(engine, "partition.slater", |exec| {
        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        // SAFETY: resident.error is one i32. No random initialization or proposal occurs.
        unsafe {
            exec.zero_bytes(exec.ptr(&state.resident.error)?, 4)?;
        }
        state.slater(exec, &module)
    })
    .unwrap();
    let setup = raw_exec_counters();
    projected_tests::upload_saved_samples(engine, &state, labels);
    eprintln!(
        "device={} walkers={} qp={qp:?} setup={:?} saved_batch={:?}",
        engine.runtime().device_ordinal(),
        labels.len() / N,
        setup - before,
        raw_exec_counters() - setup
    );
    state
}

fn projections(engine: &mut CudaEngine, state: &State, labels: &[i32]) -> (Vec<f64>, Vec<f64>) {
    let s = &state.resident.sampler;
    let w = s.geom.walkers;
    let before = raw_exec_counters();
    let (error, ele, pf, ip) = with_raw_exec(engine, "partition.read", |exec| {
        Ok((
            download::<i32>(exec, &state.resident.error, 1)?,
            download::<i32>(exec, &s.ele, w * s.geom.n)?,
            download::<f64>(exec, &s.pf, w * s.geom.nqp)?,
            download::<f64>(exec, &state.buffers.overlaps, w)?,
        ))
    })
    .unwrap();
    eprintln!("projection diagnostics={:?}", raw_exec_counters() - before);
    assert_eq!(error, [0]);
    assert_eq!(ele, labels);
    (pf, ip)
}

fn measurement(engine: &mut CudaEngine, state: &State, expected: &[Reference]) -> Vec<Vec<f64>> {
    assert_eq!(state.model.nq, Q);
    let before = raw_exec_counters();
    let m = Measurement::prepare(
        engine,
        Operators::prepare(&state.model).unwrap(),
        state,
        false,
    )
    .unwrap();
    let ops = &m.operators;
    assert_eq!(ops.n_body, 0);
    assert!(ops.n_one > 0 && ops.n_two > 0 && ops.n_ex > 0);
    let ready = raw_exec_counters();
    with_raw_exec(engine, "partition.measure", |exec| {
        m.observe(exec, state, 0)
    })
    .unwrap();
    let done = raw_exec_counters();
    assert_eq!(
        done - ready,
        RawExecCounters {
            scopes: 1,
            synchronizations: 1,
            ..Default::default()
        }
    );
    let result = m.result(engine, state).unwrap();
    let values = with_raw_exec(engine, "partition.rows", |exec| {
        download::<f64>(
            exec,
            &m.values,
            ops.terms() * state.resident.sampler.geom.walkers,
        )
    })
    .unwrap();
    eprintln!(
        "measurement setup={:?} observe={:?} result and rows={:?}",
        ready - before,
        done - ready,
        raw_exec_counters() - done
    );

    // Check the actual GPU reduction, including products before averaging.
    let actual = [
        vec![result.energy, result.energy_second_moment],
        result.green_one,
        result.green_two,
        result.green_two_ex,
    ]
    .concat();
    let mut mean = vec![0.; ops.rows() + 1];
    for r in expected {
        mean[0] += r.row[0];
        mean[1] += r.row[0].powi(2);
        for (x, y) in mean[2..].iter_mut().zip(&r.row[1..]) {
            *x += y;
        }
    }
    for x in &mut mean {
        *x /= expected.len() as f64;
    }
    close("reduced observables", &actual, &mean, 1e-12, 1e-12);

    // Decode the resident per-walker terms too, so the mean cannot hide a permutation.
    values
        .chunks_exact(ops.terms())
        .zip(expected)
        .map(|(v, r)| {
            let mut row = vec![state
                .model
                .energies
                .iter()
                .zip(v)
                .map(|(c, x)| c * x)
                .sum::<f64>()];
            let ex = ops.n_energy + ops.n_one + ops.n_two;
            row.extend_from_slice(&v[ops.n_energy..ex]);
            row.extend(
                v[ex..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] * pair[1]),
            );
            close("local observables", &row, &r.row, 1e-12, 1e-12);
            row
        })
        .collect()
}

fn pci_address(engine: &CudaEngine) -> [i32; 3] {
    use cudarc::driver::{result::device, sys::CUdevice_attribute::*};
    let dev = device::get(engine.runtime().device_ordinal() as i32).unwrap();
    [
        CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID,
        CU_DEVICE_ATTRIBUTE_PCI_BUS_ID,
        CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    ]
    .map(|attr| {
        // SAFETY: the live engine owns a context on this CUDA device.
        unsafe { device::get_attribute(dev, attr) }.unwrap()
    })
}

#[test]
#[ignore = "requires two physical CUDA devices"]
fn two_gpu_physcal_partitions_match_cpu() {
    let devices = cuda_devices().unwrap();
    assert!(devices.len() >= 2, "two visible CUDA devices required");
    let mut baseline = CudaEngine::open(devices[0].id()).unwrap();
    assert_ne!(devices[0].uuid(), devices[1].uuid());
    let (path, labels) = fixture("two-gpu");
    let cpu = reference(&path, &labels);
    let single = batch(&mut baseline, &path, &labels, 0..Q);
    let (pf, ip) = projections(&mut baseline, &single, &labels);
    let rows = measurement(&mut baseline, &single, &cpu);
    drop(single);

    drop(baseline);
    // Each worker owns its context, tenferro engine and thread-local counters.
    // Join in rank order even if GPU 1 finishes first.
    let results = std::thread::scope(|scope| {
        let worker = |rank: usize| {
            let mut engine = CudaEngine::open(devices[rank].id()).unwrap();
            let q = partition_range(Q, 2, rank);
            let shard = batch(&mut engine, &path, &labels, q);
            let partial = projections(&mut engine, &shard, &labels);
            drop(shard);
            let samples = partition_range(SAMPLES, 2, rank);
            let saved = &labels[N * samples.start..N * samples.end];
            let shard = batch(&mut engine, &path, saved, 0..Q);
            let (_, full) = projections(&mut engine, &shard, saved);
            close("full overlap", &full, &ip[samples.clone()], 1e-13, 1e-13);
            let rows = measurement(&mut engine, &shard, &cpu[samples]);
            (pci_address(&engine), partial, rows)
        };
        let workers = [0, 1].map(|rank| scope.spawn(move || worker(rank)));
        workers.map(|thread| thread.join().unwrap())
    });
    let pci = results.each_ref().map(|r| r.0);
    assert_ne!(pci[0], pci[1], "distinct PCI devices required");
    eprintln!("CUDA PCI addresses {pci:?}");

    let mut sums = [0.; SAMPLES];
    let mut ordered = Vec::new();
    for (rank, (_, (planes, overlap), batch_rows)) in results.into_iter().enumerate() {
        ordered.extend(batch_rows);
        let q = partition_range(Q, 2, rank);
        for (i, r) in cpu.iter().enumerate() {
            let part = &planes[i * q.len()..(i + 1) * q.len()];
            close("Pfaffian vs CPU", part, &r.pf[q.clone()], 1e-13, 1e-13);
            close(
                "Pfaffian vs GPU",
                part,
                &pf[i * Q + q.start..i * Q + q.end],
                1e-13,
                1e-13,
            );
            close(
                "partial overlap",
                &[overlap[i]],
                &[r.partial[rank]],
                1e-13,
                1e-13,
            );
            sums[i] += overlap[i];
        }
    }
    close(
        "combined vs CPU",
        &sums,
        &cpu.iter().map(|r| r.ip).collect::<Vec<_>>(),
        1e-13,
        1e-13,
    );
    close("combined vs GPU", &sums, &ip, 1e-13, 1e-13);

    assert_eq!((ordered.len(), rows.len()), (SAMPLES, SAMPLES));
    for (a, b) in ordered.iter().zip(rows) {
        close("ordered vs GPU", a, &b, 1e-12, 1e-12);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
