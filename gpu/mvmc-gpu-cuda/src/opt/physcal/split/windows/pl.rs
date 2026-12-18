//! Signed first-step Lanczos replay with support blocks spanning both shards.
use super::*;
use crate::opt::physcal::lanczos_tests::power;

const STEPS: usize = 7;

pub(in crate::opt::physcal::split) fn lanczos_input(tag: &str) -> PathBuf {
    enable_lanczos(signed_input(tag))
}

pub(in crate::opt::physcal::split) fn complex_lanczos_input(tag: &str) -> PathBuf {
    enable_lanczos(complex::input(tag))
}

fn enable_lanczos(path: PathBuf) -> PathBuf {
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
    if expected.len() > lanczos::OUTPUT {
        assert!(expected[lanczos::OUTPUT..lanczos::OUTPUT + 5]
            .iter()
            .all(|v| v.abs() > 1e-8));
    }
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
    check_both_tapes(lanczos_input("split-pl-signed"));
}

pub(super) fn check_both_tapes(path: PathBuf) {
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

pub(super) fn accumulate_complex(
    cpu: &crate::opt::complex_tests::Cpu,
    labels: &[i32],
    window: usize,
    out: &mut [f64],
) {
    use crate::opt::physcal::lanczos_tests::complex_dh;
    let mut moments = [Complex64::ZERO; 16];
    for (w, &[a, b, c, d]) in labels.as_chunks::<4>().0.iter().enumerate() {
        let row = [a, b, c + 4, d + 4];
        let h = |order| complex_dh::power(&cpu.data, &cpu.state, row, order);
        let norm = h(0);
        let (h1, h2) = (h(1) / norm, h(2) / norm);
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut moments, 1., h1, h2, true).unwrap();
        let block = (window * WALKERS + w) * 4 / (STEPS * WALKERS);
        out[16 + 2 * block] += h2.re;
        out[17 + 2 * block] += h1.norm_sqr();
        // The diagnostic uses M02, whereas QQQQ[10] uses its conjugate.
        out[lanczos::OUTPUT] += h2.im;
        out[lanczos::OUTPUT + 1 + block] += h2.im;
    }
    for (sum, value) in out.iter_mut().zip(moments) {
        *sum += value.re;
    }
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_complex_lanczos_signed_moments_blocks_and_rng() {
    check_both_tapes(complex_lanczos_input("split-pl-complex"));
}
