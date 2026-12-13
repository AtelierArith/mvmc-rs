//! Device gate for the raw-CUDA interval sampler (issue #547).
//!
//! Runs `k_interval_hop` through `IntervalSampler`/`with_raw_exec` on a real CUDA device
//! with a small, valid Slater state built by the C-order host kernels. Ignored by default;
//! run with a GPU and `--ignored`.

use mvmc_core::pfaffian::calc_m_all_real;
use mvmc_core::state::{InvMColMajor, SlaterElmFlat, ThreadedPfaPackWorkspace};
use mvmc_gpu_cuda::interval::{IntervalGeometry, IntervalHost, IntervalSampler};
use tenferro_gpu::cuda::{cuda_devices, gpu_available, CudaEngine};

struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}

#[test]
#[ignore = "requires CUDA"]
fn interval_kernel_runs_and_keeps_finite_state() {
    if !gpu_available() {
        eprintln!("skipped: no CUDA device");
        return;
    }
    let devices = cuda_devices().expect("device discovery");
    let mut backend = CudaEngine::open(devices[0].id()).expect("cuda backend");

    // Small, valid half-filled-ish state: 2 electrons/spin on 8 sites leaves 4 empty sites.
    let (nqp, nsite, ne) = (1usize, 8usize, 2usize);
    let n = 2 * ne;
    let n2 = 2 * nsite;
    let mut rng = Lcg(0x1234_5678_9abc_def0);
    let mut slater = SlaterElmFlat::<f64>::zeros(nqp, nsite);
    for row in 0..n2 {
        for col in row + 1..n2 {
            let value = rng.next_f64() - 0.5;
            slater.set(0, row, col, value);
            slater.set(0, col, row, -value);
        }
    }
    let ele_idx: Vec<i64> = vec![0, 1, 2, 3];
    let mut inv = InvMColMajor::<f64>::zeros(nqp, ne);
    let mut pf = vec![0.0f64; nqp];
    let pool = ThreadedPfaPackWorkspace::new(n, 1);
    calc_m_all_real(
        &ele_idx, &slater, &mut inv, &mut pf, 0, nqp, nsite, ne, &pool,
    )
    .expect("host Pfaffian");
    assert!(
        pf[0].abs() > 0.0 && pf[0].is_finite(),
        "the test Slater table must have a nonzero finite Pfaffian"
    );

    let inv_flat: Vec<f64> = (0..nqp)
        .flat_map(|q| inv.qp_matrix_slice(q).to_vec())
        .collect();
    let geom = IntervalGeometry {
        walkers: 1,
        n,
        ne,
        nsite,
        nqp,
        ngutz: 0,
        nproj: 1,
    };
    let ele_i32: Vec<i32> = ele_idx.iter().map(|&v| v as i32).collect();
    let weights = vec![1.0f64; nqp];
    let gutz = vec![-1i32; nsite];
    let jast = vec![-1i32; nsite * nsite];
    let params = vec![0.0f64; 1];
    let host = IntervalHost {
        ele: &ele_i32,
        inv: &inv_flat,
        pf: &pf,
        slater: slater.as_slice(),
        weights: &weights,
        gutz: &gutz,
        jast: &jast,
        params: &params,
    };

    let total_hops = 64usize;
    let tape: Vec<u32> = (0..total_hops * 5).map(|_| rng.next_u32()).collect();

    let sampler =
        IntervalSampler::prepare(&mut backend, geom, &host, total_hops, 0.0).expect("prepare");

    sampler
        .upload_tape(&mut backend, &tape)
        .expect("upload tape");

    // Advance until the window forces a rebuild; a rebuild is expected at nsite=8 accepts.
    let results = sampler.run(&mut backend).expect("run interval");
    let (done, rebuild, _accepts) = results[0];
    assert!(done > 0, "the interval must advance at least one hop");
    assert!(
        rebuild != 0 || done as usize == total_hops,
        "either the interval completed or a rebuild was requested (done={done}, rebuild={rebuild})"
    );
    eprintln!("interval: hops_done={done} rebuild={rebuild}");

    let pf_out = sampler.download_pf(&mut backend, 0).expect("download pf");
    let ele_out = sampler.download_ele(&mut backend, 0).expect("download ele");
    assert!(
        pf_out.iter().all(|v| v.is_finite()),
        "Pfaffians must stay finite: {pf_out:?}"
    );
    assert!(
        ele_out.iter().all(|&s| s >= 0 && (s as usize) < nsite),
        "configuration sites must stay in range: {ele_out:?}"
    );
    // With 4 empty sites and a nonzero acceptance weight, at least one hop should move an
    // electron somewhere in 64 proposals over a fresh tape (sanity, not a trajectory check).
    assert_ne!(ele_out, ele_i32, "expected at least one accepted hop");

    // Force the spin-up hop 0 -> 2. Its pair count for (0,2) decreases by
    // one. With site 4 empty, the counts for (0,4) and (2,4) increase and
    // decrease respectively. Only one upper-triangle entry is populated per run
    // so each of the three device lookups must read the intended column.
    let run_hop = |backend: &mut CudaEngine, jast: &[i32], parameter: f64| {
        let host = IntervalHost {
            jast,
            params: &[parameter],
            ..host
        };
        let sampler = IntervalSampler::prepare(backend, geom, &host, 1, 0.0).expect("prepare hop");
        sampler
            .upload_tape(backend, &[0, 0, 0, 0, 1])
            .expect("hop tape");
        let (done, _, accepted) = sampler.run(backend).expect("run hop")[0];
        assert_eq!(done, 1);
        (
            accepted,
            sampler.download_ele(backend, 0).expect("download hop"),
        )
    };
    assert_eq!(run_hop(&mut backend, &jast, 0.0), (1, vec![2, 1, 2, 3]));
    for (a, b, parameter) in [(0, 2, 40.0), (0, 4, -40.0), (2, 4, 40.0)] {
        let mut jast = jast.clone();
        jast[a + nsite * b] = 0;
        assert_eq!(
            run_hop(&mut backend, &jast, parameter),
            (0, ele_i32.clone()),
            "Jastrow class at ({a}, {b}) must suppress the hop"
        );
    }
}
