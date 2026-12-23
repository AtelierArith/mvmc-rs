//! Exact cofactors of two coupled rank-two updates (#1444, #1521).
//!
//! The first input is rank_two_overflow_planes(6). Some other tests use
//! only its A01 inverse entry, which cannot detect either lost cofactor.

pub struct Case {
    pub input: [f64; 36],
    pub info: usize,
    pub pf: f64,
    pub inverse: [f64; 36],
}

fn skew(edges: [(usize, usize, f64); 7], order: [usize; 6]) -> [f64; 36] {
    let mut a = [0.; 36];
    for (i, j, v) in edges {
        a[i + 6 * j] = v;
        a[j + 6 * i] = -v;
    }
    std::array::from_fn(|i| a[order[i % 6] + 6 * order[i / 6]])
}

pub fn cases() -> Vec<Case> {
    let (x, p) = (13. / 128., 23. / 128.);
    let y = 23. * 2_f64.powi(53);
    // r is the stored binary64 value, not the rational 13/23.
    // 2^53 r * 23 = 13 * 2^53 - 9, hence x*2^60 - r*y = 9.
    // Moving one ulp down adds 23, moving one ulp up subtracts 23.
    let mut cases = Vec::new();
    for (b, q, z) in [
        (2_f64.powi(1023), 2_f64.powi(1000), 9),
        (2_f64.powi(1023), 2_f64.powi(1000), 32),
        (2_f64.powi(1023), 2_f64.powi(968), 9),
        (2_f64.powi(970), 1., 9),
        (2_f64.powi(1021), 2_f64.powi(1000), 9),
        (-2_f64.powi(1021), 2_f64.powi(1000), -14),
        (2_f64.powi(23), 1., 32),
        (1., 1., 9),
        (0., 2_f64.powi(1000), 9),
    ] {
        let r: f64 = x / p;
        let r = match z {
            32 => r.next_down(),
            -14 => r.next_up(),
            _ => r,
        };
        let z = f64::from(z);
        for delta in [16., 0., -16., 32.] {
            let a = -x * 2_f64.powi(60) + delta;
            let den = p * delta;
            // Expanding along the forced pair (2,3) leaves Pf = q p delta.
            // In particular B12 = -(x b - r b p) / Pf, and
            // B25 = -(a b + r b y) / Pf. Divide b by q first.
            let entries = [
                (0, 1, a),
                (0, 3, -r * b),
                (0, 5, x),
                (1, 4, y),
                (2, 3, q),
                (3, 4, b),
                (4, 5, p),
            ];
            let info = if delta == 0. {
                if b.abs() <= y {
                    3
                } else {
                    1
                }
            } else if b == 0. || (b.abs() <= y && delta == z) {
                // In the second case y wins and (A03*y-a*b)/y vanishes.
                2
            } else {
                0
            };
            let mut orders = vec![([0, 1, 2, 3, 4, 5], 1., info)];
            if z == 9. && b != 0. {
                orders.push(([5, 4, 3, 2, 1, 0], -1., usize::from(delta == 0.)));
            }
            if b == q {
                // A first-maximum tie selects the degree-one row. The
                // next column is empty even for an invertible matrix.
                orders.push(([0, 1, 2, 4, 5, 3], 1., 4));
            }
            for (order, sign, info) in orders {
                let inverse = if delta == 0. {
                    [0.; 36]
                } else {
                    skew(
                        [
                            (0, 1, -1. / delta),
                            (0, 5, -y / den),
                            (1, 2, -z * 2_f64.powi(-60) * (b / q) / den),
                            (1, 4, -x / den),
                            (2, 3, -1. / q),
                            (2, 5, (z - delta) * (b / q) / den),
                            (4, 5, -a / den),
                        ],
                        order,
                    )
                };
                cases.push(Case {
                    input: skew(entries, order),
                    info,
                    pf: sign * q * den,
                    inverse,
                });
            }
        }
    }
    cases
}
