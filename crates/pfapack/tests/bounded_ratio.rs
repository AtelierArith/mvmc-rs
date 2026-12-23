//! The bounded rank-two update must use the original X for cancellation.

use num_complex::Complex64 as Z;
use pfapack::ltl::{zsktf2, zsktf2_c_compat, zsktf2_partial};
use pfapack::{utu2pfa_complex, PivotIndex1Based, SqMat};

#[path = "../../../tests/support/bounded_ratio.rs"]
mod bounded_ratio;

#[test]
fn bounded_ratio_keeps_the_first_zero_and_the_signed_remainder() {
    for (upper, d, _) in bounded_ratio::cases() {
        for (factor, partial) in [zsktf2, zsktf2_c_compat, zsktf2_partial]
            .into_iter()
            .zip([false, false, true])
        {
            let mut a = [Z::ZERO; 16];
            for (i, x) in [4, 8, 12, 9, 13, 14].into_iter().zip(upper) {
                a[i] = x;
            }
            let mut m = SqMat::new(&mut a, 4);
            let mut piv = [PivotIndex1Based(0); 4];
            let status = factor(&mut m, &mut piv);
            let case = format!("{upper:?} partial={partial}");
            assert_eq!(status, if d == 0. { Err(1) } else { Ok(()) }, "{case}");
            // The second orientation swaps the first two rows only in full mode.
            let swapped = !partial && upper[2] == Z::ZERO;
            assert_eq!(piv[1].0, if swapped { 1 } else { 2 }, "{case}");
            let expected = if swapped { -d } else { d };
            // Allow division roundoff on the small remainder, not the input scale.
            let tol = 8. * f64::EPSILON;
            assert!((m.get(0, 1) - expected).norm() <= tol * d.abs(), "{case}");
            let pf = utu2pfa_complex(&m, &piv);
            let scale = f64::MIN_POSITIVE.recip();
            let want = upper[5] * d * scale;
            assert!((pf * scale - want).norm() <= tol * want.norm(), "{case}");
        }
    }
}
