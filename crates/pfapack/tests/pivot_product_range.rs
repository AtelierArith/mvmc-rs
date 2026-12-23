//! The unique matching fixes every expected Pfaffian without factorization (#1462).
use num_complex::Complex64 as C;
use pfapack::{
    ltl::{dskpfa_upper, zskpfa_upper},
    pfaffian_ltl_complex, pfaffian_ltl_real, utu2pfa_complex, utu2pfa_real, PivotIndex1Based,
    SqMat,
};

fn pairs<T: Copy + Default + std::ops::Neg<Output = T>>(values: [T; 3]) -> [T; 36] {
    let mut a = [T::default(); 36];
    for (k, v) in values.into_iter().enumerate() {
        let i = k * 2;
        a[i + 6 * (i + 1)] = v;
        a[i + 1 + 6 * i] = -v;
    }
    a
}

fn real_results(values: [f64; 3]) -> [f64; 3] {
    let a = pairs(values);
    let mut piv = std::array::from_fn::<_, 6, _>(|i| PivotIndex1Based(i as u32 + 1));
    [
        utu2pfa_real(&SqMat::new(&mut { a }, 6), &piv),
        dskpfa_upper(&mut SqMat::new(&mut { a }, 6), &mut piv),
        pfaffian_ltl_real(&mut SqMat::new(&mut { a }, 6)),
    ]
}

fn complex_results(values: [C; 3]) -> [C; 3] {
    let a = pairs(values);
    let mut piv = std::array::from_fn::<_, 6, _>(|i| PivotIndex1Based(i as u32 + 1));
    [
        utu2pfa_complex(&SqMat::new(&mut { a }, 6), &piv),
        zskpfa_upper(&mut SqMat::new(&mut { a }, 6), &mut piv),
        pfaffian_ltl_complex(&mut SqMat::new(&mut { a }, 6)),
    ]
}

fn check(got: f64, want: f64) {
    // The factors are powers of two. A relative bound below one subnormal
    // quantum also checks the very last representable nonzero result.
    assert!(
        (got - want).abs() <= 4. * f64::EPSILON * want.abs(),
        "{got:e} vs {want:e}"
    );
}

#[test]
fn paired_products_recover_after_an_exceptional_prefix() {
    let pow = |e| 2_f64.powi(e);
    for (exponents, expected) in [
        ([-800, -400, 400], pow(-800)),
        ([800, 400, -400], pow(800)),
        ([-800, -400, 126], f64::from_bits(1)),
        ([-800, -400, 125], 0.),
    ] {
        let [a, b, c] = exponents.map(pow);
        for input in [[-a, b, c], [c, b, -a]] {
            for got in real_results(input) {
                check(got, -expected);
            }
            let [u, v, w] = input;
            for got in complex_results([C::from(u), C::new(0., v), C::from(w)]) {
                check(got.re, 0.);
                check(got.im, -expected);
            }
        }
    }
    for got in real_results([pow(800), pow(400), pow(-176)]) {
        assert!(got.is_infinite());
    }
    for got in complex_results([C::from(pow(800)), C::from(pow(400)), C::from(pow(-176))]) {
        assert!(!got.is_finite());
    }
}

#[test]
fn one_complex_component_must_not_erase_the_other() {
    let hi = 2_f64.powi(800);
    let lo = 2_f64.powi(-800);
    let v = 1.5 * 2_f64.powi(1023);
    for z in [C::new(hi, lo), C::new(-lo, hi), C::new(v, v)] {
        for exponent in [-400, 400] {
            let x = C::new(0., 2_f64.powi(exponent));
            let y = C::from(2_f64.powi(-exponent));
            for pf in complex_results([z, x, y]) {
                check(pf.re, -z.im);
                check(pf.im, z.re);
            }
        }
    }
}

#[test]
fn exceptional_prefix_preserves_pivot_sign_and_a_true_zero() {
    for s in [-1, 1] {
        let h = 2_f64.powi(800 * s);
        let u = 2_f64.powi(400 * s);
        let mut a = pairs([h, u, 1. / u]);
        for i in 0..6 {
            a.swap(1 + i * 6, 2 + i * 6);
        }
        for i in 0..6 {
            a.swap(i + 6, i + 12);
        }
        let mut piv = [PivotIndex1Based(0); 6];
        check(dskpfa_upper(&mut SqMat::new(&mut { a }, 6), &mut piv), -h);
        check(pfaffian_ltl_real(&mut SqMat::new(&mut a, 6)), -h);
        for got in real_results([h, u, 0.]) {
            check(got, 0.);
        }
    }
}

#[test]
fn restore_a_nonzero_rounded_prefix() {
    let x = 3. * 2_f64.powi(-800);
    let y = 2_f64.powi(275);
    for got in real_results([x, 1. / y, y]) {
        check(got, x);
    }
    for got in complex_results([x * C::I, C::from(1. / y), C::from(y)]) {
        check(got.re, 0.);
        check(got.im, x);
    }
}

#[cfg(feature = "faer-backend")]
#[test]
fn verify_the_provider_tree_when_a_subnormal_intermediate_survives() {
    use pfapack::faer_pfaffian::{
        ComplexPfaffianInverseWorkspace, ComplexPfaffianWorkspace, RealPfaffianInverseWorkspace,
        RealPfaffianWorkspace,
    };

    // colmat's tree multiplies the first and third pivots, giving
    // 1.5 subnormal quanta. Rounding to two would turn 3 into 4.
    let x = 3. * 2_f64.powi(-800);
    let y = 2_f64.powi(275);
    for values in [[x, y, 1. / y], [1. / y, y, x], [x, 1. / y, y]] {
        for permuted in [false, true] {
            let mut a = pairs(values);
            if permuted {
                for i in 0..6 {
                    a.swap(1 + i * 6, 2 + i * 6);
                }
                for i in 0..6 {
                    a.swap(i + 6, i + 12);
                }
            }
            let expected = if permuted { -x } else { x };
            let z = a.map(|v| v * C::I);
            let mut re = [0.; 36];
            let mut im = [C::ZERO; 36];
            check(RealPfaffianWorkspace::new(6).compute(&a).unwrap(), expected);
            check(
                RealPfaffianInverseWorkspace::new(6)
                    .compute(&a, &mut re)
                    .unwrap(),
                expected,
            );
            for got in [
                ComplexPfaffianWorkspace::new(6).compute(&z).unwrap(),
                ComplexPfaffianInverseWorkspace::new(6)
                    .compute(&z, &mut im)
                    .unwrap(),
            ] {
                check(got.re, 0.);
                check(got.im, -expected);
            }
        }
    }
}
