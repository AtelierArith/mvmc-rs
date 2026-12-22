//! Check the first log-scaled amplitude before H, the guide or the sampler (#1391).
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tenferro_ext::raw_exec::RawExecCounters;

const H: f64 = 2.0 / f64::MIN_POSITIVE; // 2^1023
const KEY: usize = 1 | (1 << 4); // the two occupied orbitals [0, 4]

fn input_with_pivot(case: &str, z: C) -> GcLanczos {
    let root = fixtures().join("gc_811").join(case);
    let input = ExpertInput::parse_namelist(root.join("namelist_pl.def")).unwrap();
    let initial = read(root.join("initial.def"));
    let mut values: Vec<_> = initial.split_ascii_whitespace().map(String::from).collect();
    // Slater parameter 0. The general orbital table subtracts the reverse
    // entry, which carries the opposite sign for this same parameter.
    let (first, coefficient) = match case {
        "ap" => (15, z),
        "general" => (36, z * 0.5),
        _ => unreachable!(),
    };
    values[first] = format!("{:.17e}", coefficient.re);
    values[first + 1] = format!("{:.17e}", coefficient.im);
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "mvmc-gc-scaled-{}-{}.def",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, values.join(" ")).unwrap();
    let model = GcLanczos::from_input(input, &path);
    fs::remove_file(path).unwrap();
    model.unwrap()
}

fn check_input(model: &GcLanczos, case: &str, z: C) -> f64 {
    assert!(!model.streamed);
    assert_eq!((model.sites, model.planes), (4, 1));
    let side = 2 * model.sites;
    let plane = model.sites + 4;
    let at = |i: usize| C::new(model.model[i], model.model[i + 1]);
    // gc_base_value reverses the occupied axes and negates S(4,0).
    // Check the components separately because |z| can overflow.
    let pivot = -at(plane + 2 * 4);
    assert!((pivot.re - z.re).abs() <= 2. * f64::EPSILON * z.re.abs());
    assert!((pivot.im - z.im).abs() <= 2. * f64::EPSILON * z.im.abs());
    let weight = plane + 2 * side * side;
    assert!((at(weight) - C::ONE).norm() <= 2. * f64::EPSILON);
    let base = weight + 2;
    // The key is allowed by the symmetry mask.
    assert_eq!(model.model[base + (1 << side) + KEY], 0.);

    // One doublon at site zero. Its Gutzwiller coefficient is the only
    // nonzero contribution to this key's projection in the AP fixture.
    let expected = if case == "ap" { 0.08 } else { 0. };
    assert!((model.model[base + KEY] - expected).abs() <= 2. * f64::EPSILON);
    expected
}

#[test]
fn gc_restarts_reach_a_finite_pivot_with_unrepresentable_norm() {
    for case in ["ap", "general"] {
        let z = C::new(1.5 * H, 1.5 * H);
        let model = input_with_pivot(case, z);
        check_input(&model, case, z);
    }
}

fn check_scaled_phase(case: &str) {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let unit = std::f64::consts::FRAC_1_SQRT_2;
    for (z, phase, log_abs) in [
        (C::new(3., 4.), C::new(0.6, 0.8), 5f64.ln()),
        // A scaled pivot has no additive floor, even below 1e-100.
        (C::new(3e-200, 4e-200), C::new(0.6, 0.8), 5e-200f64.ln()),
        (
            C::new(1.5 * H, 1.5 * H),
            C::new(unit, unit),
            1023.5 * std::f64::consts::LN_2 + 1.5f64.ln(),
        ),
    ] {
        let model = input_with_pivot(case, z);
        let log_projection = check_input(&model, case, z);
        let states = 1 << (2 * model.sites);
        let (source, _) = crate::stabilized::stabilized_kernel!(model.sites, gc_source);
        let mut result = [0f64; 3];
        with_kernel_exec(&mut engine, "gc.pl.scaled_phase", |exec| {
            let module = crate::load_module(exec, &source, KERNELS)?;
            // SAFETY: the immutable model outlives this synchronizing scope.
            let packed = unsafe { exec.upload_f64(&model.model)? };
            let table = exec.alloc_f64(9 * states)?;
            let errors = exec.alloc_f64(3 * states)?;
            let before = raw_exec_counters();
            // SAFETY: gc_pl_base writes the first of three KrylovValue slots
            // per key, each with two phase components and a log magnitude.
            unsafe {
                exec.launch(
                    module.function("gc_pl_base")?,
                    (states as u32, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(exec.ptr(&packed)?),
                        Arg::I(model.planes),
                        Arg::I(model.sites as i32),
                        Arg::P(exec.ptr(&table)?),
                        Arg::P(exec.ptr(&errors)?),
                    ],
                )?;
                assert_eq!(raw_exec_counters() - before, RawExecCounters::default());
                exec.download(&mut result, exec.ptr(&table)? + (9 * KEY * 8) as u64)
            }
        })
        .unwrap();
        // One normalization per pivot followed by one unit-weight sum.
        // The log also accumulates the projection and the norm of that sum.
        let expected = log_abs + log_projection;
        let delta = (C::new(result[0], result[1]) - phase).norm();
        assert!(
            delta <= 8. * f64::EPSILON,
            "{case} z={z:e} got {result:?}, expected phase {phase} log {expected}"
        );
        assert!(
            (result[2] - expected).abs() <= 8. * f64::EPSILON * expected.abs().max(1.),
            "{case} z={z:e} got {result:?}, expected log {expected}"
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_ap_scaled_phase() {
    check_scaled_phase("ap");
}

#[test]
#[ignore = "requires CUDA"]
fn stabilized_gc_general_scaled_phase() {
    check_scaled_phase("general");
}
