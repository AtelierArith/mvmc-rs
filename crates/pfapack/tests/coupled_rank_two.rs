//! Split factorization has a strict first-zero contract, including an
//! even separator that the sampler can cross.
use num_complex::Complex64 as Z;
use pfapack::range::InverseSupport;
use pfapack::{
    dsktf2, utu2inv_complex, utu2inv_real, utu2pfa_complex, utu2pfa_real, zsktf2, zsktf2_c_compat,
    zsktf2_turbo, PivotIndex1Based, SqMat,
};

#[path = "../../../tests/support/coupled_rank_two.rs"]
mod coupled_rank_two;

#[test]
fn coupled_rank_two_preserves_the_first_zero_pf_and_both_cofactors() {
    // Allow the pivot products, final divisions and triangular solve
    // to round on each cofactor's own scale.
    let tol = 16. * f64::EPSILON;
    for c in coupled_rank_two::cases() {
        let expected = if c.info == 0 { Ok(()) } else { Err(c.info) };
        let mut piv = [PivotIndex1Based(0); 6];
        let support = InverseSupport::from_upper(6, |i, j| c.input[i + 6 * j]).unwrap();
        let mut input = c.input;
        let mut a = SqMat::new(&mut input, 6);
        assert_eq!(dsktf2(&mut a, &mut piv), expected, "{:?}", c.input);
        let pf = utu2pfa_real(&a, &piv);
        assert!((pf - c.pf).abs() <= tol * c.pf.abs(), "{pf} {:?}", c.input);
        if c.info == 0 {
            utu2inv_real(
                &mut a,
                &piv,
                &mut [0.; 5],
                &mut SqMat::new(&mut [0.; 36], 6),
            );
            assert!(support.restore(&mut input));
            for (got, want) in input.into_iter().zip(c.inverse) {
                assert!(
                    (got - want).abs() <= tol * want.abs(),
                    "{got} {want} {:?}",
                    c.input
                );
            }
        }
        for factor in [zsktf2, zsktf2_c_compat, zsktf2_turbo] {
            let mut input = c.input.map(Z::from);
            let mut a = SqMat::new(&mut input, 6);
            assert_eq!(factor(&mut a, &mut piv), expected, "{:?}", c.input);
            let pf = utu2pfa_complex(&a, &piv);
            assert!((pf - c.pf).norm() <= tol * c.pf.abs(), "{pf} {:?}", c.input);
            if c.info == 0 {
                utu2inv_complex(
                    &mut a,
                    &piv,
                    &mut [Z::ZERO; 5],
                    &mut SqMat::new(&mut [Z::ZERO; 36], 6),
                );
                assert!(support.restore(&mut input));
                for (got, want) in input.into_iter().zip(c.inverse) {
                    assert!(
                        (got - want).norm() <= tol * want.abs(),
                        "{got} {want} {:?}",
                        c.input
                    );
                }
            }
        }
    }
}

#[test]
fn coupled_rank_two_declines_unproved_minors() {
    let proof = |input: &[f64]| pfapack::ltl::CoupledMinors::from_upper(|i, j| input[i + 6 * j]);
    let original = coupled_rank_two::cases()[0].input;
    assert!(proof(&original).is_some());
    for (i, j, x) in [
        (0, 2, f64::from_bits(1)),
        (2, 3, original[2 + 6 * 3].next_down()),
        (0, 3, 0.),
        (0, 1, 1.),
    ] {
        let mut a = original;
        a[i + 6 * j] = x;
        assert!(proof(&a).is_none(), "{i} {j} {x}");
    }
}
