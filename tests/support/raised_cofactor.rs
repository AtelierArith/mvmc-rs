//! Inputs whose inverse can lose range under diagonal balancing (#1515).
use num_complex::Complex64 as C;

pub fn cases(n: usize, phase: C, mut check: impl FnMut(&[C], usize, usize, C)) {
    let mut chain = |edges: [f64; 5], link: f64, target: (usize, usize), want: C| {
        for reversed in [false, true] {
            let mut data = vec![C::ZERO; n * n];
            let position = |i: usize, j: usize| {
                if reversed {
                    (n - 1 - j, n - 1 - i)
                } else {
                    (i, j)
                }
            };
            let mut put = |i, j, value: C| {
                let (i, j) = position(i, j);
                data[i + n * j] = value;
                data[j + n * i] = -value;
            };
            for (i, x) in edges.into_iter().enumerate() {
                put(i, i + 1, if i == 1 { phase * x } else { C::from(x) });
            }
            put(0, 5, link.into());
            for i in (6..n).step_by(2) {
                put(i, i + 1, C::ONE);
            }
            let (i, j) = position(target.0, target.1);
            check(&data, i, j, want);
        }
    };

    let f = 2_f64.powi(500);
    let h = 2_f64.powi(-575);
    // For edges a,b,c,d,e, B03=-b/(ac). Here ac=1. Closing the
    // cycle changes the denominator by less than 2^-1700 relative.
    for (b, link) in [
        (2_f64.powi(-1000), 0.),
        (2_f64.powi(-755), -0.5),
        (1.5 * 2_f64.powi(-754), 0.),
    ] {
        chain([1. / h, b, h, h, f], link, (0, 3), -phase * b);
    }

    // Shrinking only one end of the large edge would overflow
    // the transformed inverse even though B23=-1/c is finite.
    let h = 2_f64.powi(-900);
    chain([f, f, h, h, 1.], 0., (0, 3), -phase * 2_f64.powi(900));

    // The closed cycle has Pf = f h (1 - phase/2), B14 = h/(2 Pf).
    // A lost rank update in the opposite order can set B14 to zero.
    let b14 = C::from(0.5 / f) / (C::ONE - phase * 0.5);
    for h in [h, 2_f64.powi(-1000)] {
        chain([f, f, h, h, 1.], -0.5, (1, 4), b14);
    }
}
