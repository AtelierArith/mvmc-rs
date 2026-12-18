//! Complex SR rows use two sample stacks and two derivative columns per parameter.
use super::*;
use crate::opt::complex_tests::{self as cx, weighted_complex_sr_backward_error, Cpu};

pub(super) struct Reference {
    cpu: Cpu,
    plain: Cpu,
    labels: Vec<i32>,
    values: Vec<cx::Evaluation>,
}

impl Reference {
    pub(super) fn new(engine: &mut CudaEngine, live: &mut State) -> Self {
        let m = &live.model;
        Self {
            cpu: Cpu::new(m, &m.parameters),
            plain: Cpu::real_weights(m, &m.parameters),
            labels: live.resident.snapshot(engine).unwrap().ele,
            values: Vec::new(),
        }
    }

    pub(super) fn window(&mut self, engine: &mut CudaEngine, live: &mut State) {
        let m = &live.model;
        let walkers = live.resident.sampler.geom.walkers;
        let (buf, width) = live.resident.tape();
        assert_eq!(width, 5);
        let words = with_raw_exec(engine, "complex.window.packets", |exec| {
            download::<u32>(exec, buf, walkers * width * live.interval)
        })
        .unwrap();
        let replay = cx::replay(
            &mut self.cpu,
            &mut self.plain,
            m,
            &self.labels,
            &words,
            walkers,
            live.interval,
        );
        assert!(replay.margin > 1e-8);
        assert_eq!(live.resident.snapshot(engine).unwrap().ele, replay.cfg);
        assert_eq!(live.resident.accepted(engine).unwrap(), replay.accepted);
        self.labels = replay.cfg;
        for row in self.labels.chunks_exact(2 * m.ne) {
            self.values.push(self.cpu.evaluate(row));
        }
    }

    pub(super) fn check(&self, m: &Model, p: &Products, update: &[f64]) {
        let (o, e) = columns(m, &self.values);
        // Unit effective weights follow from the fresh two-electron factors.
        // Keep the two real stacks separate, including the sign of Im E.
        if !p.weights.is_empty() {
            close(
                "complex weights",
                &p.weights,
                &vec![1.; self.values.len()],
                1e-13,
                1e-13,
            );
        }
        close("complex O", &p.o, &o, 1e-12, 1e-12);
        close("complex E", &p.e, &e, 1e-12, 1e-12);
        check_solve(m, &o, &e, update, None);
    }
}

pub(super) fn columns(m: &Model, rows: &[cx::Evaluation]) -> (Vec<f64>, Vec<f64>) {
    let mut o = Vec::new();
    let mut e = Vec::new();
    for row in rows {
        o.extend(row.derivatives.iter().map(|z| z.re));
        e.push(row.energy.re);
    }
    for row in rows {
        o.extend(row.derivatives.iter().map(|z| z.im));
        e.push(-row.energy.im);
    }
    // The CPU builds the complete holomorphic derivative pair even for
    // real BackFlow. Only Re O for the real slots enters the real solve.
    if m.real_backflow() {
        let (re, im) = o.split_at_mut(rows.len() * m.sr_dimension());
        re.iter_mut().skip(1).step_by(2).for_each(|x| *x = 0.);
        im.fill(0.);
    }
    (o, e)
}

pub(super) fn check_solve(
    m: &Model,
    o: &[f64],
    e: &[f64],
    update: &[f64],
    weights: Option<&[f64]>,
) {
    // Same normalized residual as the single-device complex direct solve.
    let residual = weighted_complex_sr_backward_error(m, o, e, update, weights);
    assert!(residual < 1e-11, "complex SR residual {residual:e}");
    // Real BackFlow still uses the complex device layout, with all imaginary
    // parameter directions disabled by the input flags.
    if !m.real_backflow() {
        assert!(e[e.len() / 2..].iter().any(|x| x.abs() > 1e-6));
        assert!(update.iter().skip(1).step_by(2).any(|x| x.abs() > 1e-8));
    } else {
        assert!(e[e.len() / 2..].iter().all(|x| x.abs() <= 1e-12));
        assert!(update
            .iter()
            .skip(1)
            .step_by(2)
            .all(|x| x.abs() <= f64::EPSILON));
    }
}

#[test]
#[ignore = "requires two CUDA devices for complex direct SR"]
fn two_gpu_complex_direct_stages() {
    for weighted in [false, true] {
        for supplied in [false, true] {
            compare(
                tests::complex_input("two-gpu-complex-stages", 1, 1, weighted),
                3,
                supplied,
            );
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices for complex weighted SR"]
fn two_gpu_complex_global_weights() {
    let path = tests::complex_input("two-gpu-complex-weights", 1, 1, true);
    check_global_weights(path);
}

pub(super) fn check_global_weights(path: std::path::PathBuf) {
    let cfg = OptConfig {
        nsteps: 1,
        samples_per_walker: 3,
        ..tests::config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let walkers = cfg.walkers.unwrap();
    let devices = partition::devices(&cfg).unwrap();
    assert_eq!((model.ns, model.ne), (4, 1));
    let mut cpu = Cpu::new(&model, &model.parameters);
    let labels: Vec<_> = (0..3 * walkers)
        .flat_map(|i| [(i % 4) as i32, (i / 4 % 4) as i32])
        .collect();
    let rows: Vec<_> = labels
        .as_chunks::<2>()
        .0
        .iter()
        .map(|r| cpu.evaluate(r))
        .collect();
    let (o, e) = columns(&model, &rows);
    for empty in [false, true] {
        // Only the peer contributes at first, then neither, then only the root.
        let (weights, logs): (Vec<_>, Vec<_>) = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let root = partition_range(walkers, 2, 0).contains(&(i % walkers));
                if empty || i / walkers == 1 || root != (i / walkers == 2) {
                    (0., 512.)
                } else {
                    let weight = 0.5 + i as f64 / 32.;
                    (weight, row.ip.norm().ln() - 0.5 * weight.ln())
                }
            })
            .unzip();
        let run = |rank: usize, links: Links| {
            let mut engine = CudaEngine::open(devices[rank]).unwrap();
            let mut worker = Worker::new(&mut engine, model.clone(), &cfg, rank, walkers).unwrap();
            weighted::gather(
                &mut engine,
                &mut worker,
                links.observations,
                &labels,
                &logs,
                &weights,
            );
            if empty {
                return;
            }
            if rank == 0 {
                worker.live.tensor_products(&mut engine).unwrap();
            }
            worker.update(&mut engine, links.parameters, 0).unwrap();
            worker.live.resident.check_status(&mut engine).unwrap();
            if rank == 0 {
                let update = with_raw_exec(&mut engine, "complex.synthetic", |exec| {
                    download(exec, &worker.live.buffers.rhs, model.sr_dimension())
                })
                .unwrap();
                check_solve(&model, &o, &e, &update, Some(&weights));
            }
        };
        let [a, b] = Links::pair();
        std::thread::scope(|s| {
            let peer = s.spawn(|| run(1, b));
            run(0, a);
            peer.join().unwrap();
        });
    }
}
