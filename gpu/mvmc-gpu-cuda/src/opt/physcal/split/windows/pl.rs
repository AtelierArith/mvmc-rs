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

pub(super) fn accumulate(
    cpu: &Cpu,
    labels: &[i32],
    window: usize,
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
) {
    sum(labels, window, weights, out, false, |row, order| {
        power(cpu, &row, order).into()
    });
}

pub(super) fn accumulate_complex(
    cpu: &crate::opt::complex_tests::Cpu,
    labels: &[i32],
    window: usize,
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
) {
    use crate::opt::physcal::lanczos_tests::complex_dh;
    sum(labels, window, weights, out, true, |[a, b, c, d], order| {
        complex_dh::power(&cpu.data, &cpu.state, [a, b, c + 4, d + 4], order)
    });
}

fn sum(
    labels: &[i32],
    window: usize,
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
    complex: bool,
    power: impl Fn([i32; 4], usize) -> Complex64,
) {
    // 35 valid rows give four support blocks. Neither shard reaches 32.
    let mut moments = [Complex64::ZERO; 16];
    for (w, &row) in labels.as_chunks::<4>().0.iter().enumerate() {
        let norm = power(row, 0);
        let (h1, h2) = (power(row, 1) / norm, power(row, 2) / norm);
        let block = (window * WALKERS + w) * 4 / (STEPS * WALKERS);
        let weight = weights.map_or(1., |values| values[w]);
        assert!(weight.is_finite() && weight > 0.);
        mvmc_core::lanczos::accumulate_lanczos_qqqq(&mut moments, weight, h1, h2, complex).unwrap();
        out[16 + 2 * block] += weight * h2.re;
        out[17 + 2 * block] += weight * h1.norm_sqr();
        if weights.is_some() {
            let stats = &mut out[lanczos::OUTPUT..];
            stats[8] += 1.;
            stats[9] += weight;
            stats[10] += weight * weight;
            stats[11 + block] += weight;
        }
        if complex {
            // The diagnostic uses M02, whereas QQQQ[10] uses its conjugate.
            let offset = out.len() - lanczos::COMPLEX_OUTPUT;
            out[offset] += weight * h2.im;
            out[offset + 1 + block] += weight * h2.im;
        }
    }
    for (sum, value) in out.iter_mut().zip(moments) {
        *sum += value.re;
    }
}

pub(super) fn check(actual: &[f64], expected: &[f64], complex: bool) {
    if complex {
        let offset = expected.len() - lanczos::COMPLEX_OUTPUT;
        assert!(expected[offset..offset + 5].iter().all(|v| v.abs() > 1e-8));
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

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_reweighted_signed_powers_corrected_and_rng() {
    for mode in [1, 2] {
        for path in [
            lanczos_input("split-pl-real-weighted"),
            complex_lanczos_input("split-pl-complex-weighted"),
        ] {
            let file = path.with_file_name("modpara.def");
            let text = fs::read_to_string(&file)
                .unwrap()
                .replace("NLanczosMode 1", &format!("NLanczosMode {mode}"));
            fs::write(file, format!("{text}\nreweight 1\n")).unwrap();
            check_both_tapes(path);
        }
    }
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_complex_lanczos_signed_moments_blocks_and_rng() {
    check_both_tapes(complex_lanczos_input("split-pl-complex"));
}
