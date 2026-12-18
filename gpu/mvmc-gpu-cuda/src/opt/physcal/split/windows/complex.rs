//! Signed complex QP projection with an odd plane count and two unequal shards.
use super::*;
use crate::opt::complex_tests::{complex as pairs, replay, Cpu};
use crate::opt::physcal::complex_tests::ComplexRows;
use num_complex::Complex64;

pub(in crate::opt::physcal::split) fn input(tag: &str) -> PathBuf {
    let path = signed_input(tag);
    let orbital = path.with_file_name("orbitalidx.def");
    let text = fs::read_to_string(&orbital).unwrap();
    fs::write(
        orbital,
        text.replace("ComplexType          0", "ComplexType 1"),
    )
    .unwrap();
    let table = path.with_file_name("qptransidx.def");
    let text = fs::read_to_string(&table).unwrap();
    fs::write(
        table,
        text.replace("1 0.5 0.0", "1 0.5 -0.375")
            .replace("2 -0.25 0.0", "2 -0.25 0.25"),
    )
    .unwrap();
    let restart = path.with_file_name("zqp_opt.dat");
    let mut fields: Vec<String> = fs::read_to_string(&restart)
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    // Two header triples and one real Gutzwiller parameter precede the orbitals.
    for (k, value) in fields[10..].iter_mut().step_by(3).enumerate() {
        *value = ((k as f64 - 7.) / 16.).to_string();
    }
    fs::write(restart, fields.join(" ") + "\n").unwrap();
    path
}

pub(super) struct Reference {
    pub(super) cpu: Cpu,
    real: Cpu,
    pub(super) flips: usize,
}

impl Reference {
    pub(super) fn new(m: &Model) -> Self {
        Self {
            cpu: Cpu::new(m, &m.parameters),
            real: Cpu::real_weights(m, &m.parameters),
            flips: 0,
        }
    }

    pub(super) fn replay(
        &mut self,
        engine: &mut CudaEngine,
        state: &mut State,
        start: &[i32],
        hops: usize,
    ) {
        let live = &mut state.resident;
        let words = with_raw_exec(engine, "split.complex.tape", |exec| {
            download::<u32>(exec, live.tape().0, 5 * WALKERS * hops)
        })
        .unwrap();
        let expected = replay(
            &mut self.cpu,
            &mut self.real,
            &state.model,
            start,
            &words,
            WALKERS,
            hops,
        );
        assert_eq!(live.snapshot(engine).unwrap().ele, expected.cfg);
        assert_eq!(live.accepted(engine).unwrap(), expected.accepted);
        assert!(
            expected.margin > 1e-8,
            "decision margin {}",
            expected.margin
        );
        self.flips += expected.flips;
    }

    pub(super) fn sample_weights(&mut self, snapshot: &IntervalResults) -> [f64; WALKERS] {
        let rows = snapshot.ele.as_chunks::<4>().0;
        std::array::from_fn(|w| {
            let ip = self.cpu.factor(&rows[w].map(i64::from));
            (2. * (ip.norm().ln() - snapshot.logip[w])).exp()
        })
    }

    pub(super) fn accumulate(
        &mut self,
        model: &Model,
        labels: &[i32],
        weights: &[f64; WALKERS],
        sums: &mut [f64],
    ) {
        let (second, rows) = sums.split_last_mut().unwrap();
        for (walker, &weight) in labels.chunks_exact(2 * model.ne).zip(weights) {
            let (expected, _) = self.cpu.rows(model, walker);
            assert_eq!(rows.len(), 2 * expected.len());
            *second += expected[0].norm_sqr() * weight;
            for (pair, z) in rows.as_chunks_mut::<2>().0.iter_mut().zip(expected) {
                pair[0] += z.re * weight;
                pair[1] += z.im * weight;
            }
        }
    }
}

pub(super) fn check_overlap(model: &Model, labels: &[i32], pf: &[f64]) {
    let mut cpu = Cpu::new(model, &model.parameters);
    let weights = pairs(&model.weights);
    for (walker, planes) in labels
        .chunks_exact(2 * model.ne)
        .zip(pairs(pf).chunks_exact(model.nq))
    {
        let idx = walker
            .iter()
            .map(|&site| i64::from(site))
            .collect::<Vec<_>>();
        let expected = cpu.factor(&idx);
        let actual = planes
            .iter()
            .zip(&weights)
            .map(|(p, w)| p * w)
            .sum::<Complex64>();
        // Four-electron incremental updates against full CPU factorization.
        close(
            "complex overlap",
            &[actual.re, actual.im],
            &[expected.re, expected.im],
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn two_gpu_complex_signed_normal_input() {
    let path = input("split-complex-cpu");
    let restart = path.with_file_name("zqp_opt.dat");
    let model = Model::prepare_physcal(&path, &OptConfig::default(), Some(&restart)).unwrap();
    assert!(model.complex && !model.fsz);
    assert_eq!(model.nq, 3);
    assert_eq!(
        mvmc_core::qp::translated_site(&model.data, 3, 0, 1, true),
        (0, -1)
    );
    close(
        "projection weights",
        &model.weights,
        &[1., 0., 0.5, -0.375, -0.25, 0.25],
        0.,
        f64::EPSILON,
    );
    assert!(model
        .parameters
        .iter()
        .skip(1)
        .step_by(2)
        .any(|x| x.abs() > 0.1));
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices with matching compute capability"]
fn two_gpu_complex_signed_three_windows_both_tapes_and_indexed_bins() {
    let path = input("split-complex-indexed");
    for supplied in [true, false] {
        compare(&path, false, supplied, false);
    }
    check_indexed(&path, &[], false);
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
