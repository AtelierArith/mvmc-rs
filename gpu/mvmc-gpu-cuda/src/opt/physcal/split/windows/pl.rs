//! Signed first-step Lanczos replay with support blocks spanning both shards.
use super::*;
use crate::opt::physcal::lanczos_tests::power;

const STEPS: usize = 7;

pub(in crate::opt::physcal::split) fn lanczos_input(tag: &str) -> PathBuf {
    let path = signed_input(tag);
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file)
        .unwrap()
        .replace("NLanczosMode 0", "NLanczosMode 1")
        .replace("NLanczosSupportMode 0", "NLanczosSupportMode 1")
        .replace("NSplitSize     1", "NSplitSize 2");
    assert!(text.contains("NLanczosMode 1") && text.contains("NSplitSize 2"));
    fs::write(file, text).unwrap();
    path
}

pub(super) fn replay_interval(
    engine: &mut CudaEngine,
    state: &mut State,
    start: &[i32],
    hops: usize,
    cpu: &mut Cpu,
) {
    let words = with_raw_exec(engine, "split.lanczos.tape", |exec| {
        download::<u32>(exec, state.resident.tape().0, 5 * WALKERS * hops)
    })
    .unwrap();
    let (labels, accepted, margin) = replay_with(
        cpu,
        &state.model,
        start,
        &words,
        WALKERS,
        hops,
        |cpu, sites| cpu.factor(&sites.iter().copied().map(i64::from).collect::<Vec<_>>()),
    );
    assert_eq!(state.resident.snapshot(engine).unwrap().ele, labels);
    assert_eq!(state.resident.accepted(engine).unwrap(), accepted);
    assert!(margin > 1e-8, "Lanczos acceptance margin {margin}");
}

pub(super) fn accumulate(cpu: &Cpu, labels: &[i32], window: usize, out: &mut [f64]) {
    // 35 rows give four support blocks. Neither local range reaches 32,
    // so a shard-local support calculation would miss all four.
    let mut moments = [Complex64::ZERO; 16];
    for (w, sites) in labels.as_chunks::<4>().0.iter().enumerate() {
        let amplitude = power(cpu, sites, 0);
        let h = power(cpu, sites, 1) / amplitude;
        let h2 = power(cpu, sites, 2) / amplitude;
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut moments, 1., h.into(), h2.into(), false)
            .unwrap();
        let block = (window * WALKERS + w) * 4 / (STEPS * WALKERS);
        out[16 + 2 * block] += h2;
        out[17 + 2 * block] += h * h;
    }
    for (sum, value) in out.iter_mut().zip(moments) {
        *sum += value.re;
    }
}

pub(super) fn check(actual: &[f64], expected: &[f64]) {
    assert!(expected[17..24].iter().step_by(2).all(|&m11| m11 > 0.));
    // Match the independent Laplace endpoint bound in check_endpoint_powers.
    for (j, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (x - y).abs() <= 5e-11 * y.abs().max(1.),
            "moment or block {j}: {x} vs {y}"
        );
    }
    assert_eq!(actual.len(), expected.len());
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_signed_moments_blocks_and_rng() {
    let path = lanczos_input("split-pl-signed");
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file)
        .unwrap()
        .replace("NVMCSample 15", "NVMCSample 35");
    fs::write(file, text).unwrap();
    for supplied in [true, false] {
        compare_windows(&path, false, supplied, false, STEPS);
    }
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
