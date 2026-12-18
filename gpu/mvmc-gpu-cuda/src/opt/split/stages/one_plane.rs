//! Single-plane sampling keeps both replicas local until the SR gather.
use super::*;

pub(super) struct Reference {
    cpu: Cpu,
    labels: Vec<i32>,
    derivatives: Vec<f64>,
    energies: Vec<f64>,
}

impl Reference {
    pub(super) fn new(engine: &mut CudaEngine, live: &mut State) -> Self {
        Self {
            cpu: Cpu::new(&live.model, &live.model.parameters),
            labels: live.resident.snapshot(engine).unwrap().ele,
            derivatives: Vec::new(),
            energies: Vec::new(),
        }
    }

    pub(super) fn window(&mut self, engine: &mut CudaEngine, live: &mut State) {
        let walkers = live.resident.sampler.geom.walkers;
        let (buf, width) = live.resident.tape();
        assert_eq!(width, 5);
        let words = with_raw_exec(engine, "split.one.packets", |exec| {
            download::<u32>(exec, buf, walkers * width * live.interval)
        })
        .unwrap();
        let (labels, counts, margin) = replay_with(
            &mut self.cpu,
            &live.model,
            &self.labels,
            &words,
            walkers,
            live.interval,
            |cpu, row| cpu.factor(&row.iter().map(|&site| i64::from(site)).collect::<Vec<_>>()),
        );
        assert!(margin > 1e-8);
        assert_eq!(live.resident.snapshot(engine).unwrap().ele, labels);
        assert_eq!(live.resident.accepted(engine).unwrap(), counts);
        self.labels = labels;
        for row in self.labels.chunks_exact(2 * live.model.ne) {
            let sample = self.cpu.evaluate(row);
            self.derivatives.extend(sample.derivatives);
            self.energies.push(sample.energy);
        }
    }

    pub(super) fn check(&self, products: &Products) {
        // Same fresh CPU factor bound as the local-spin stage tests.
        close(
            "single-plane O",
            &products.o,
            &self.derivatives,
            1e-12,
            1e-12,
        );
        close("single-plane E", &products.e, &self.energies, 1e-12, 1e-12);
    }
}

#[test]
#[ignore = "requires two CUDA devices for single-plane direct SR"]
fn two_gpu_one_plane_direct_stages() {
    for complex in [false, true] {
        for weighted in [false, true] {
            for supplied in [false, true] {
                for windows in 1..=3 {
                    let path = tests::one_plane_input("one-plane-stages", complex, weighted);
                    // Stop at each successive boundary to check the distributed
                    // sampler decisions and RNG continuation before SR feedback.
                    compare(path, windows, supplied);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices for unequal single-plane weights"]
fn two_gpu_one_plane_complex_global_weights() {
    complex::check_global_weights(tests::one_plane_input("one-plane-weights", true, true));
}
