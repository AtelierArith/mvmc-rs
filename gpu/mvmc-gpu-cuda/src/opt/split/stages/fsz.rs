//! Replay the same windows on the C-order CPU FSZ model before comparing SR.
use super::*;
use crate::opt::{
    complex_tests::{ComplexReference, Evaluation},
    fsz_complex_tests::ComplexFszCpu,
    fsz_tests::{self, Cpu},
    scope_tests::{edited_from, fsz_input},
    tests::sr_backward_error,
};

enum Rows {
    Real(Box<Cpu>, Vec<fsz_tests::Evaluation>),
    Complex(Box<ComplexFszCpu>, Vec<Evaluation>),
}

pub(super) struct Reference {
    rows: Rows,
    labels: Vec<i32>,
    flips: usize,
}

impl Reference {
    pub(super) fn new(engine: &mut CudaEngine, live: &mut State) -> Self {
        let m = &live.model;
        let rows = if m.complex {
            Rows::Complex(Box::new(ComplexFszCpu::new(m, &m.parameters)), vec![])
        } else {
            Rows::Real(Box::new(Cpu::new(m, &m.parameters)), vec![])
        };
        Self {
            rows,
            labels: live.resident.snapshot(engine).unwrap().ele,
            flips: 0,
        }
    }

    pub(super) fn window(&mut self, engine: &mut CudaEngine, live: &mut State) {
        let m = &live.model;
        let walkers = live.resident.sampler.geom.walkers;
        let (buffer, width) = live.resident.tape();
        assert_eq!(width, 5);
        let words = with_raw_exec(engine, "split.fsz.packets", |exec| {
            download::<u32>(exec, buffer, walkers * live.interval * width)
        })
        .unwrap();
        let replay = match &mut self.rows {
            Rows::Real(cpu, _) => fsz_tests::replay(
                cpu.as_mut(),
                m,
                &self.labels,
                &words,
                walkers,
                live.interval,
            ),
            Rows::Complex(cpu, _) => fsz_tests::replay(
                cpu.as_mut(),
                m,
                &self.labels,
                &words,
                walkers,
                live.interval,
            ),
        };
        assert!(replay.margin > 1e-8);
        assert_eq!(live.resident.snapshot(engine).unwrap().ele, replay.cfg);
        assert_eq!(live.resident.accepted(engine).unwrap(), replay.accepted);
        self.labels = replay.cfg;
        self.flips += replay.local_flips;
        for row in self.labels.chunks_exact(2 * m.ne) {
            match &mut self.rows {
                Rows::Real(cpu, values) => values.push(cpu.evaluate(row)),
                Rows::Complex(cpu, values) => values.push(cpu.evaluate(row)),
            }
        }
    }

    pub(super) fn check(&self, m: &Model, p: &Products, update: &[f64]) {
        if m.data.modpara.nex_update_path == 3 {
            assert!(self.flips > 0);
        }
        let (o, e) = match &self.rows {
            Rows::Real(_, rows) => {
                let o: Vec<_> = rows
                    .iter()
                    .flat_map(|r| r.derivatives.iter().copied())
                    .collect();
                let e: Vec<_> = rows.iter().map(|r| r.energy).collect();
                assert!(p.weights.is_empty());
                let residual = sr_backward_error(m, &o, &e, update);
                assert!(residual < 1e-11, "FSZ SR residual {residual:e}");
                (o, e)
            }
            Rows::Complex(_, rows) => {
                let (mut o, mut e) = complex::columns(m, rows);
                let weights = (!p.weights.is_empty()).then_some(p.weights.as_slice());
                complex::check_solve(m, &o, &e, update, weights);
                if let Some(weights) = weights {
                    close("FSZ weights", weights, &vec![1.; rows.len()], 1e-12, 1e-12);
                    for ((energy, row), weight) in e
                        .iter_mut()
                        .zip(o.chunks_exact_mut(m.sr_dimension()))
                        .zip(weights.iter().cycle())
                    {
                        *energy *= weight.sqrt();
                        for value in row {
                            *value *= weight.sqrt();
                        }
                    }
                }
                (o, e)
            }
        };
        // Fresh device refactors versus CPU PFAPACK on these L16 inputs.
        close("FSZ derivatives", &p.o, &o, 1e-12, 1e-12);
        close("FSZ energy", &p.e, &e, 1e-12, 1e-12);
    }
}

pub(super) fn check_weights(engine: &mut CudaEngine, state: &State, params: &[f64]) {
    let m = &state.model;
    let data = if m.complex {
        ComplexFszCpu::new(m, params).data
    } else {
        Cpu::new(m, params).data
    };
    fsz_tests::check_opttrans_weights(engine, state, &data);
}

#[test]
#[ignore = "requires two matching CUDA devices for FSZ direct SR"]
fn two_gpu_fsz_direct_stages() {
    for supplied in [true, false] {
        for name in ["kondo_fsz_2sz2", "kondo_fsz_kgc"] {
            compare(
                edited_from(&fsz_input(name), "split-fsz-opt", &[]),
                3,
                supplied,
            );
        }
        for weighted in [false, true] {
            let path = fsz_tests::opttrans_input("split-fsz-signed", true);
            if weighted {
                let file = path.with_file_name("modpara.def");
                let raw = std::fs::read_to_string(&file).unwrap();
                std::fs::write(file, format!("{raw}\nreweight 1\n")).unwrap();
            }
            compare(path, 3, supplied);
        }
    }
}
