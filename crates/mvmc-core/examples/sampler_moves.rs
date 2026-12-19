//! Isolated real proposal and accepted-update timings for the layout audit (#1342).
use mvmc_core::sampling::updates::{
    calculate_new_pf_m2_ip_real_flat, calculate_new_pf_m2_real_flat,
    calculate_new_pf_m_two2_real_flat, update_m_all_real_flat, update_m_all_two_real_flat,
};
use mvmc_core::state::SlaterElmFlat;
use num_complex::Complex64;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 2, "usage: sampler_moves SIZE REPS");
    let n: usize = args[0].parse().unwrap();
    let reps: usize = args[1].parse().unwrap();
    assert!(n >= 2 && n.is_multiple_of(2) && reps > 0);
    assert_eq!(mvmc_core::threading::inner_thread_config().threads, 1);
    const Q: usize = 8;
    let (ne, stride) = (n / 2, n * n + 1);
    let mut slater = SlaterElmFlat::<f64>::zeros(Q, n);
    let mut initial = vec![0.; Q * stride];
    let mut pf0 = [0.; Q];
    // Initially the up electrons occupy 0..ne and the down electrons ne..n.
    // The up/down block B = I + a 11ᵀ has determinant 1 + ne*a. Compute
    // the same -A^-1 on both revisions without timing or invoking a rebuild.
    for (q, p) in pf0.iter_mut().enumerate() {
        let a = (q + 1) as f64 / (Q * n) as f64;
        let det = 1. + ne as f64 * a;
        *p = if ne % 4 < 2 { det } else { -det };
        for i in 0..ne {
            for j in 0..ne {
                let delta = f64::from(i == j);
                let v = delta - a / det;
                initial[q * stride + i + (j + ne) * n] = v;
                initial[q * stride + (j + ne) + i * n] = -v;
                for (up, scale_u) in [(i, 1.), (i + ne, 1.25)] {
                    for (down, scale_d) in [(j + ne, 1.), (j, 0.75)] {
                        let x = (delta + a) * scale_u * scale_d;
                        slater.set(q, up, down + n, x);
                        slater.set(q, down + n, up, -x);
                    }
                }
            }
        }
    }

    let old: Vec<_> = (0..n as i64).collect();
    let mut hop = old.clone();
    hop[0] = ne as i64;
    let mut swap = hop.clone();
    swap[ne] = 0;
    let mut inverse = initial.clone();
    let mut pf = pf0;
    let weights = [Complex64::new(1. / Q as f64, 0.); Q];
    let mut ip = 0.;
    for op in ["hop", "fused", "exchange", "accept_hop", "accept_exchange"] {
        let mut elapsed = Duration::ZERO;
        for iteration in 0..100 + reps {
            if op.starts_with("accept") {
                inverse.copy_from_slice(&initial);
                pf = pf0;
            }
            let start = Instant::now();
            match op {
                "hop" => calculate_new_pf_m2_real_flat(
                    0, 0, &mut pf, &hop, &slater, &initial, stride, &pf0, 0, Q, n, ne,
                ),
                "fused" => {
                    ip = calculate_new_pf_m2_ip_real_flat(
                        0,
                        0,
                        (0, ne as i64),
                        &old,
                        &slater,
                        &initial,
                        stride,
                        &pf0,
                        &weights,
                        n,
                        ne,
                    )
                }
                "exchange" => calculate_new_pf_m_two2_real_flat::<false>(
                    0, 0, 0, 1, &mut pf, &swap, &slater, &initial, stride, &pf0, 0, Q, n, ne,
                ),
                "accept_hop" => update_m_all_real_flat(
                    0,
                    0,
                    &hop,
                    &slater,
                    &mut inverse,
                    stride,
                    &mut pf,
                    0,
                    Q,
                    n,
                    ne,
                ),
                "accept_exchange" => update_m_all_two_real_flat(
                    0,
                    0,
                    0,
                    1,
                    0,
                    ne,
                    &swap,
                    &slater,
                    &mut inverse,
                    stride,
                    &mut pf,
                    0,
                    Q,
                    n,
                    ne,
                ),
                _ => unreachable!(),
            }
            let duration = start.elapsed();
            black_box((&inverse, &pf, ip));
            if iteration >= 100 {
                elapsed += duration;
            }
        }
        // Scaling one row/column by 5/4 and the second by 3/4 scales
        // the Pfaffian by their product. Allow roundoff for two dense
        // contractions on blocks with condition number <= 1.5.
        let tol = 16. * n as f64 * f64::EPSILON;
        if op == "fused" {
            assert!((ip - 1.25 * pf0.iter().sum::<f64>() / Q as f64).abs() <= tol);
        } else {
            let scale = if op.ends_with("exchange") {
                1.25 * 0.75
            } else {
                1.25
            };
            for (new, old) in pf.iter().zip(pf0) {
                assert!((new - scale * old).abs() <= tol, "{op} {new} {old}");
            }
        }
        if op.starts_with("accept") {
            // Inverse of D A D is D^-1 A^-1 D^-1. Ignore the padding slot.
            let scale = |slot| match slot {
                0 => 1.25,
                s if s == ne && op == "accept_exchange" => 0.75,
                _ => 1.,
            };
            for (k, (old, new)) in initial.iter().zip(&inverse).enumerate() {
                let ij = k % stride;
                if ij < n * n {
                    let expected = old / (scale(ij % n) * scale(ij / n));
                    assert!((new - expected).abs() <= tol, "{op} {k} {expected} {new}");
                }
            }
        }
        println!("{n} {op} {:.3}", elapsed.as_nanos() as f64 / reps as f64);
    }
}
