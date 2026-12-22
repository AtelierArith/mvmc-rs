//! Non-store SR samples, including the separate complex product and sum (#917).
use mvmc_core::observables::{calculate_oo, calculate_oo_real};
use mvmc_core::threading;
use num_complex::Complex64 as C;

// All ordinary values below are small dyadic fractions. Allow roundoff of
// the two products and the accumulation, with no scale-independent floor.
fn close(x: C, y: C) {
    assert!((x - y).norm() <= 8. * f64::EPSILON * y.norm(), "{x} vs {y}");
}

fn observed(lengths: [(usize, usize); 2], sample: impl FnOnce()) {
    let observer = threading::start_observation();
    sample();
    let measured = observer.finish();
    let mut parallel = 0;
    let mut serial = 0;
    for (n, cost) in lengths {
        if threading::inner_parallel_work(n, cost) {
            parallel += n;
        } else {
            serial += n;
        }
    }
    assert_eq!(measured.serial_entry_items, serial);
    assert_eq!(measured.parallel_entry_items, parallel);
    assert_eq!(measured.worker_entries, parallel);
}

#[test]
fn real_sample_reuses_changing_widths_without_touching_spare_storage() {
    // Revisit the first shape after more distinct widths than retained plans.
    for n in [0, 1, 3, 8, 32, 63, 96, 128, 130, 256, 3, 1] {
        let mut o: Vec<_> = (0..n).map(|i| (i % 5) as f64 / 4. - 0.5).collect();
        o.push(f64::NAN);
        let mut oo = vec![0.125; n * n + 1];
        let mut ho = vec![0.25; n + 1];
        for w in [0.5, 0.25] {
            observed([(n, 1), (n, 2)], || {
                calculate_oo_real(&mut oo, &mut ho, &o, w, -0.5, n)
            });
        }
        for j in 0..n {
            close(ho[j].into(), (0.25 - 0.375 * o[j]).into());
            for i in 0..n {
                close(oo[i + n * j].into(), (0.125 + 0.75 * o[i] * o[j]).into());
            }
        }
        assert_eq!(oo[n * n], 0.125);
        assert_eq!(ho[n], 0.25);
    }
}

#[test]
fn complex_sample_tracks_first_moments_reserved_columns_and_tiles() {
    let seed = C::new(0.5, -0.25);
    // 64×62 and 66×64 straddle the AXPBY threshold, 130 leaves a
    // two-column tail, and 256 starts tensor scaling of the sample.
    for n in [0_usize, 2, 4, 50, 64, 66, 96, 130, 254, 256, 258, 4, 2] {
        let mut o: Vec<_> = (0..n)
            .map(|i| C::new((i % 5) as f64 / 4. - 0.5, (i % 3) as f64 / 8.))
            .collect();
        o.push(C::new(f64::NAN, f64::NAN));
        let mut oo = vec![seed; n * n + 1];
        let mut ho = vec![seed; n + 1];
        for w in [0.5, 0.25] {
            observed([(n, 4), (n.saturating_sub(2), 1)], || {
                calculate_oo(&mut oo, &mut ho, &o, w, C::I, n / 2)
            });
        }
        for i in 0..n {
            close(oo[i], seed + 0.75 * o[i]);
            assert_eq!(oo[n + i], seed);
            close(ho[i], seed + C::new(-0.75 * o[i].im, 0.75 * o[i].re));
            for j in 2..n {
                let (a, b) = (o[i], o[j]);
                let term = C::new(a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im);
                close(oo[i + n * j], seed + 0.75 * term);
            }
        }
        assert_eq!(oo[n * n], seed);
        assert_eq!(ho[n], seed);
    }
}

#[test]
fn complex_cancellation_rounds_each_product_before_adding() {
    // x² rounds down by 2^546. Fusing a multiplication with either the
    // imaginary cancellation or the outer addition exposes this large residue.
    let x = (1. + 2_f64.powi(-27)) * 2_f64.powi(300);
    let square = (1. + 2_f64.powi(-26)) * 2_f64.powi(600);
    for n in [4, 256] {
        let mut o = vec![C::ZERO; n];
        let mut oo = vec![C::ZERO; n * n];
        o[2] = x.into();
        o[3] = C::new(x, x);
        oo[2 + n * 2] = C::new(-square, 0.25);
        oo[3 + n * 3] = C::new(-2. * square, 0.5);
        calculate_oo(&mut oo, &mut vec![C::ZERO; n], &o, 1., C::ONE, n / 2);
        close(oo[2 + n * 2], C::new(0., 0.25));
        close(oo[3 + n * 3], C::new(0., 0.5));
    }
}

#[test]
fn nonfinite_components_do_not_spread_during_weighting_or_addition() {
    for n in [4, 256] {
        let mut o = vec![C::ONE; n];
        let mut oo = vec![C::ZERO; n * n];
        o[0] = C::new(f64::INFINITY, 2.);
        o[1] = C::new(-2., f64::NAN);
        oo[2 + n * 2] = C::new(f64::NAN, 0.125);
        oo[3 + n * 2] = C::new(0.125, f64::INFINITY);
        calculate_oo(&mut oo, &mut vec![C::ZERO; n], &o, 0.25, C::ONE, n / 2);
        assert!(oo[0].re.is_infinite() && oo[1].im.is_nan());
        close(C::new(oo[0].im, oo[1].re), C::new(0.5, -0.5));
        assert!(oo[2 + n * 2].re.is_nan() && oo[3 + n * 2].im.is_infinite());
        close(
            C::new(oo[2 + n * 2].im, oo[3 + n * 2].re),
            C::new(0.125, 0.375),
        );
    }
}

#[test]
fn both_layouts_scale_before_the_product_across_the_fp64_range() {
    let n = 256;
    for exponent in [-700, 700] {
        let x = 2_f64.powi(exponent);
        let w = 2_f64.powi(-exponent);
        let mut oo = vec![0.; n * n];
        let mut ho = vec![0.; n];
        calculate_oo_real(&mut oo, &mut ho, &vec![x; n], w, x, n);
        close(C::new(oo[n * n - 1], ho[n - 1]), C::new(x, x));
        let mut oo = vec![C::ZERO; n * n];
        let mut ho = vec![C::ZERO; n];
        calculate_oo(&mut oo, &mut ho, &vec![x.into(); n], w, x.into(), n / 2);
        close(oo[n * n - 1], x.into());
        close(ho[n - 1], x.into());
    }
}
