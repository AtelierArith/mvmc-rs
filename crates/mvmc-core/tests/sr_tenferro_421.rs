//! Issues #421, #775: the production tenferro SR stages against the C-order reference
//! (`support/c_order_sr.rs`, independent scalar Rust implementation).
//!
//! Every bound below is derived from the operation, not tuned:
//!
//! * dot products of length `k` in any summation order differ from the exact value by at most
//!   `gamma_k * sum |terms|` with `gamma_k = k eps / (1 - k eps)` (Higham, Lemma 3.1); two
//!   implementations that both obey it differ by at most `2 gamma_k * sum |terms|`. The complex
//!   Gram uses `k + 3` because each complex product adds up to three roundings.
//! * Cholesky solve: both are backward stable, so the relative solution difference is at most
//!   `2 c n eps kappa(S)` with `c = 8`; kappa is bounded from the construction of S.
//!   An independent residual check against the tenferro solution also runs.
//!
//! The sample order of the complex Gram product is documented in `sr::tenferro`.

#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

#[path = "support/c_order_sr.rs"]
mod c_order_sr;

use c_order_sr::{c_order_cholesky_solve, c_order_gram_complex, c_order_gram_real, COrderSr};
use mvmc_core::sr::tenferro::{CgSamples, TenferroSr};
use num_complex::Complex64;

const EPS: f64 = f64::EPSILON;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
}

fn random(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..len).map(|_| lcg(&mut s)).collect()
}

fn gamma(k: usize) -> f64 {
    let ke = k as f64 * EPS;
    ke / (1.0 - ke)
}

fn tenferro() -> TenferroSr {
    TenferroSr::new()
}

#[test]
fn real_gram_matches_c_order_within_dot_product_bound() {
    for &(n, samples) in &[(5usize, 3usize), (24, 60), (40, 200), (3, 2)] {
        let store = random(n * samples, 17 + n as u64);
        let mut expected = vec![0.0; n * n];
        let mut actual = vec![f64::NAN; n * n + 1];
        c_order_gram_real(&store, n, samples, &mut expected);
        tenferro()
            .gram_real(&store, n, samples, &mut actual)
            .unwrap();
        assert!(actual[n * n].is_nan());
        for j in 0..n {
            for i in 0..n {
                let abs_sum: f64 = (0..samples)
                    .map(|s| (store[i + s * n] * store[j + s * n]).abs())
                    .sum();
                numerical_comparison::assert_close(
                    actual[i + j * n],
                    expected[i + j * n],
                    2.0 * gamma(samples) * abs_sum,
                    0.0,
                    format!("real gram n={n} samples={samples} ({i},{j})"),
                );
                assert_eq!(actual[i + j * n], actual[j + i * n], "symmetric by copy");
            }
        }
    }
}

#[test]
fn complex_gram_matches_sequential_c_order_within_dot_product_bound() {
    for &(n, samples) in &[(6usize, 4usize), (20, 50), (33, 120)] {
        let re = random(n * samples, 3 + n as u64);
        let im = random(n * samples, 91 + n as u64);
        let store: Vec<Complex64> = re
            .iter()
            .zip(&im)
            .map(|(&a, &b)| Complex64::new(a, b))
            .collect();
        let expected = c_order_gram_complex(&store, n, samples);
        let mut actual = vec![Complex64::new(f64::NAN, f64::NAN); n * n + 1];
        tenferro()
            .gram_complex(&store, n, samples, &mut actual)
            .unwrap();
        assert!(actual[n * n].re.is_nan() && actual[n * n].im.is_nan());
        for j in 0..n {
            for i in 0..n {
                let abs_sum: f64 = (0..samples)
                    .map(|s| store[i + s * n].norm() * store[j + s * n].norm())
                    .sum();
                let bound = 2.0 * gamma(samples + 3) * abs_sum;
                let (a, e) = (actual[i + j * n], expected[i + j * n]);
                numerical_comparison::assert_close(a.re, e.re, bound, 0.0, format!("re ({i},{j})"));
                numerical_comparison::assert_close(a.im, e.im, bound, 0.0, format!("im ({i},{j})"));
            }
        }
    }
}

/// `S = A^T A + shift I` (column-major) and a bound on its condition number.
fn spd(n: usize, shift: f64) -> (Vec<f64>, f64) {
    let a = random(n * n, 41);
    let mut s = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            s[i + j * n] = (0..n).map(|k| a[k + i * n] * a[k + j * n]).sum::<f64>();
        }
        s[j + j * n] += shift;
    }
    let frob2: f64 = a.iter().map(|v| v * v).sum();
    // lambda_min >= shift, lambda_max <= ||A||_F^2 + shift.
    (s, (frob2 + shift) / shift)
}

#[test]
fn cholesky_solve_matches_c_order_and_has_small_residual() {
    for &(n, shift) in &[(4usize, 1.0), (30, 0.5), (96, 0.1)] {
        let (s, kappa) = spd(n, shift);
        let rhs = random(n, 77);
        let (mut s0, mut x0) = (s.clone(), rhs.clone());
        c_order_cholesky_solve(&mut s0, &mut x0, n).unwrap();
        let (mut s1, mut x1) = (s.clone(), rhs.clone());
        tenferro().cholesky_solve(&mut s1, &mut x1, n).unwrap();
        let norm = x0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let bound = 2.0 * 8.0 * n as f64 * EPS * kappa * norm;
        for i in 0..n {
            numerical_comparison::assert_close(x1[i], x0[i], bound, 0.0, format!("n={n} x[{i}]"));
        }
        // Independent check of the tenferro solution: ||S x - b||_inf <= 8 n eps ||S|| ||x||.
        let s_norm = (0..n)
            .map(|i| (0..n).map(|j| s[i + j * n].abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        for i in 0..n {
            let r: f64 = (0..n).map(|j| s[i + j * n] * x1[j]).sum::<f64>() - rhs[i];
            assert!(
                r.abs() <= 8.0 * n as f64 * EPS * s_norm * norm,
                "n={n} residual {r:e} too large"
            );
        }
    }
}

#[test]
fn cholesky_reads_only_the_upper_triangle_like_c_dposv() {
    fn assert_input_preserved(original: &[f64], work: &[f64], n: usize) {
        for j in 0..n {
            let upper = j * n..=j * n + j;
            assert_eq!(&work[upper.clone()], &original[upper]);
        }
        assert_eq!(&work[n * n..], &original[n * n..]);
    }

    // Column-major. The upper triangle is the identity. Treating the lower
    // triangle as authoritative would fail at pivot 2 instead (#1429).
    let s = [1., 2., 0., 1., 17.]; // trailing workspace sentinel
    let (mut reference, mut work) = (s, s);
    let mut expected = [1., 1.];
    let mut actual = expected;
    c_order_cholesky_solve(&mut reference, &mut expected, 2).unwrap();
    tenferro()
        .cholesky_solve(&mut work, &mut actual, 2)
        .unwrap();
    assert_input_preserved(&s, &work, 2);
    numerical_comparison::assert_values_close(actual, expected, EPS, EPS, "identity solve");

    // Conversely, the leading upper block has eigenvalues 3 and -1.
    let s = [1., 0., 0., 2., 1., 0., 0., 0., 1.];
    let rhs = [1., 2., 3.];
    let (mut reference, mut expected) = (s, rhs);
    let (mut work, mut actual) = (s, rhs);
    assert!(c_order_cholesky_solve(&mut reference, &mut expected, 3).is_err());
    assert!(tenferro()
        .cholesky_solve(&mut work, &mut actual, 3)
        .is_err());
    assert_input_preserved(&s, &work, 3);
    assert_eq!(
        actual, rhs,
        "a failed factorization must leave the RHS untouched"
    );
}

#[test]
fn cholesky_nonfinite_result_preserves_rhs_and_subsequent_solves() {
    let mut sr = tenferro();
    // A finite, positive pivot can still overflow in the triangular solve.
    let mut rhs = [f64::MAX, 17.0];
    assert!(sr.cholesky_solve(&mut [0.25], &mut rhs, 1).is_err());
    assert_eq!(rhs, [f64::MAX, 17.0]);

    for n in [1, 8, 2, 8] {
        let mut s = vec![0.; n * n];
        for d in s.iter_mut().step_by(n + 1) {
            *d = 4.;
        }
        let mut rhs = vec![3.; n + 1];
        sr.cholesky_solve(&mut s, &mut rhs, n).unwrap();
        for &v in &rhs[..n] {
            assert!((v - 0.75).abs() <= 2. * EPS);
        }
        assert_eq!(rhs[n], 3.);
    }
}

#[test]
fn non_positive_definite_fails_like_c_order() {
    let n = 3;
    let mut s = vec![1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0]; // eigenvalue -1
    let mut x = vec![1.0, 1.0, 1.0];
    assert!(c_order_cholesky_solve(&mut s.clone(), &mut x.clone(), n).is_err());
    assert!(tenferro().cholesky_solve(&mut s, &mut x, n).is_err());
}

#[test]
fn singular_cholesky_is_reported_instead_of_returning_a_solution() {
    for mut matrix in [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]] {
        let mut reference_matrix = matrix;
        let mut reference_rhs = [1.0, 1.0];
        let mut tenferro_rhs = [1.0, 1.0];
        assert!(c_order_cholesky_solve(&mut reference_matrix, &mut reference_rhs, 2).is_err());
        assert!(tenferro()
            .cholesky_solve(&mut matrix, &mut tenferro_rhs, 2)
            .is_err());
    }
}

fn cg_case(complex: bool) {
    let (n, samples) = (37usize, 90usize);
    let real = random(n * samples, 12);
    let imag = if complex {
        random(n * samples, 13)
    } else {
        Vec::new()
    };
    let x = random(n, 14);
    let stacked = [real.as_slice(), imag.as_slice()].concat();
    let samples_view = CgSamples {
        stacked: &stacked,
        components: n,
        samples,
    };
    let mut backend = tenferro();
    let mut expected = vec![0.0; n];
    let mut actual = vec![f64::NAN; n];
    // Reverse the search vector between iterations. Both products must
    // overwrite stale scratch, even with the same sample columns.
    let reversed: Vec<_> = x.iter().rev().copied().collect();
    for input in [&x, &reversed, &x, &reversed, &x] {
        COrderSr::default().cg_local_product(&samples_view, input, &mut expected);
        backend
            .cg_local_product(&samples_view, input, &mut actual)
            .unwrap();
        // z_i = sum_s O_is (sum_j O_js x_j): inner length n, outer length samples (x2 when complex).
        let blocks: Vec<&[f64]> = if complex {
            vec![&real, &imag]
        } else {
            vec![&real]
        };
        for i in 0..n {
            let abs_sum: f64 = blocks
                .iter()
                .map(|o| {
                    (0..samples)
                        .map(|s| {
                            o[i + s * n].abs()
                                * (0..n).map(|j| (o[j + s * n] * input[j]).abs()).sum::<f64>()
                        })
                        .sum::<f64>()
                })
                .sum();
            let bound = 2.0 * (gamma(n) + gamma(samples * blocks.len())) * abs_sum;
            numerical_comparison::assert_close(
                actual[i],
                expected[i],
                bound,
                0.0,
                format!("cg complex={complex} z[{i}]"),
            );
        }
    }
    assert_eq!(backend.stats().cg_products, 5);
    assert_eq!(backend.stats().cg_projection_allocations, 1);
    // Same shape, different data. Projection scratch survives without stale samples.
    let zeros = vec![0.; stacked.len()];
    backend
        .cg_local_product(
            &CgSamples {
                stacked: &zeros,
                ..samples_view
            },
            &x,
            &mut actual,
        )
        .unwrap();
    assert!(actual.iter().all(|v| v.abs() <= f64::EPSILON));
    assert_eq!(backend.stats().cg_projection_allocations, 1);
}

#[test]
fn cg_product_matches_c_order_and_borrows_updated_operand() {
    cg_case(false);
    cg_case(true);
}

// ---- the captured CG system of a short optimization run ----------------------------------

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A four-step CG optimization of `fixture` (the production run captures its CG systems).
/// Run-level agreement with C 1.4.0 after SR updates is checked elsewhere: ten direct-SR
/// optimization rows for real, complex and FSZ inputs (`phase4_zvo_gate*`,
/// `phase5_zvo_gate_hubbard`), the step-one SR operands for direct and CG runs
/// (`c_sr_operands_358`) and the CG recurrence on fixed C operands (`sr_cg`).
fn run_cg_optimization(fixture: &str, mode: &str) {
    let source = repo_root().join("tests/fixtures/physcal_181").join(fixture);
    let root = std::env::temp_dir().join(format!("mvmc-issue421-{}-{fixture}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let inputs = root.join("inputs");
    std::fs::create_dir_all(&inputs).unwrap();
    for entry in std::fs::read_dir(source.join("inputs")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), inputs.join(entry.file_name())).unwrap();
    }
    let modpara = std::fs::read_to_string(inputs.join("modpara.def")).unwrap();
    let overrides = [
        ("NVMCCalMode", "0"),
        ("NSROptItrStep", "4"),
        ("NSROptItrSmp", "4"),
        ("NVMCSample", "60"),
        ("NVMCWarmUp", "10"),
        ("NSRCG", "1"),
        // C 1.4.0 aborts a CG solve that reaches its limit; these short runs
        // continue like the 1.3.0 reference (#682).
        ("NSRCGAbortOnFail", "0"),
        ("NStore", "1"),
        ("NDataIdxStart", "1"),
        ("NDataQtySmp", "1"),
        ("NLanczosMode", "0"),
    ];
    let mut out = String::new();
    let mut seen = Vec::new();
    for line in modpara.lines() {
        let key = line.split_whitespace().next().unwrap_or("");
        match overrides.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)) {
            Some((k, v)) => {
                seen.push(*k);
                out.push_str(&format!("{k} {v}\n"));
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    for (k, v) in overrides {
        if !seen.contains(&k) {
            out.push_str(&format!("{k} {v}\n"));
        }
    }
    std::fs::write(inputs.join("modpara.def"), out).unwrap();
    let mut config = mvmc_core::RunConfig::new(4, mode);
    config.output_dir = Some(root.join("output"));
    config.seed = Some(1);
    mvmc_core::run_para_opt_from_namelist(inputs.join("namelist.def"), config)
        .unwrap_or_else(|e| panic!("{fixture}: {e}"));
    let _ = std::fs::remove_dir_all(&root);
}

// ---- CG sensitivity: the tolerance of the CG comparison is the measured conditioning --------

use mvmc_core::sr::cg::{install_cg_observer, CgObserver, SampledSrOperator};
use std::cell::RefCell;
use std::rc::Rc;

type Captured = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[derive(Default)]
struct Grab(RefCell<Option<Captured>>);

impl CgObserver for Grab {
    fn prepared(&self, _m: &[usize], op: &SampledSrOperator, g: &[f64]) {
        if self.0.borrow().is_none() {
            *self.0.borrow_mut() = Some((
                op.mean.clone(),
                op.diagonal.clone(),
                op.real_samples().to_vec(),
                g.to_vec(),
            ));
        }
    }
}

/// The first CG system of a real fixture run, solved with `max_iterations = n` as the
/// runner does. The production (tenferro) solution may differ from the C-order reference by
/// no more than the spread that C order itself shows when its samples are perturbed by a few
/// ulp (the difference is rounding of the same kind). This is why CG runs are compared with
/// C through their structure and backward error, not step by step.
#[test]
fn cg_difference_is_within_the_conditioning_spread() {
    let grab = Rc::new(Grab::default());
    {
        let _guard = install_cg_observer(grab.clone()).unwrap();
        run_cg_optimization("hubbard_chain_dh_real", "real");
    }
    let (mean, diag, real, grad) = grab.0.borrow().clone().expect("a CG system was prepared");
    let n = mean.len();
    let samples = real.len() / n;
    let solve = |production: bool, noise: f64, seed: u64| {
        let mut op = SampledSrOperator::new(n, samples, false);
        op.mean = mean.clone();
        op.diagonal = diag.clone();
        let mut state = seed;
        for (dst, v) in op.real_samples_mut().iter_mut().zip(&real) {
            *dst = v * (1.0 + noise * lcg(&mut state));
        }
        if production {
            op.solve(&grad, 1.0 / 60.0, 0.02, 1e-10, n).solution
        } else {
            let mut c_order = COrderSr::default();
            op.solve_with_product(
                mvmc_core::sr::cg::CgVariant::Plain,
                &mut |m, x, z| {
                    c_order.cg_local_product(m, x, z);
                    Ok(())
                },
                &grad,
                1.0 / 60.0,
                0.02,
                1e-10,
                n,
                &mvmc_core::SingleProcessReducer,
            )
            .unwrap()
            .solution
        }
    };
    let relative = |a: &[f64], b: &[f64]| {
        let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
            / scale
    };
    let base = solve(false, 0.0, 1);
    // Perturbations from 1e-16 to 3e-15 relative (about 1 to 14 ulp): the range of the
    // reordering error of a sum of `samples` terms, which is what a different GEMM/summation
    // order does. Sixteen draws instead of three make the maximum independent of which
    // platform libm produced the sampled operands (#457: macOS and glibc differ by an ulp
    // in the sampler, hence in this system).
    let spread = [1e-16, 3e-16, 1e-15, 3e-15]
        .iter()
        .flat_map(|&noise| (0..4u64).map(move |k| (noise, 2 + k)))
        .map(|(noise, seed)| relative(&solve(false, noise, seed), &base))
        .fold(0.0_f64, f64::max);
    let backend_difference = relative(&solve(true, 0.0, 1), &base);
    assert!(
        spread > 1e-6,
        "fixture must be ill conditioned enough to need this argument (spread {spread:e})"
    );
    assert!(
        backend_difference <= 2.0 * spread,
        "tenferro CG differs by {backend_difference:e}, C-order ulp-perturbation spread {spread:e}"
    );
}
