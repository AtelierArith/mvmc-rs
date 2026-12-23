//! Six-cycle cofactors for a subnormal rank-two update (#1515).
use num_complex::Complex64 as C;

// Exercise both orders of unequal pivots. Keep the largest Pfaffian
// at 2^1023 so the final result itself remains representable.
pub fn wider(n: usize) -> impl Iterator<Item = (i32, i32, i32)> {
    let powers = [300, 500, 700, 800];
    powers
        .into_iter()
        .flat_map(move |left| {
            powers
                .into_iter()
                .map(move |right| (left, right, if left + right == 1600 { -577 } else { -575 }))
        })
        .chain([(256, 300, -575)])
        .filter(move |_| n == 6)
}

#[derive(Clone, Copy, Debug)]
pub struct Ring {
    pub n: usize,
    pub left: i32,
    pub right: i32,
    pub small: i32,
    pub phase: C,
    pub reversed: bool,
}

impl Ring {
    fn index(self, i: usize, j: usize) -> usize {
        if self.reversed {
            self.n - 1 - j + self.n * (self.n - 1 - i)
        } else {
            i + self.n * j
        }
    }

    pub fn matrix(self, connected: bool) -> Vec<C> {
        let mut a = vec![C::ZERO; self.n * self.n];
        let h = self.phase * 2_f64.powi(self.small);
        let mut set = |i, j, x: C| {
            a[self.index(i, j)] = x;
            a[self.index(j, i)] = -x;
        };
        for (i, x) in [
            C::from(2_f64.powi(self.left)),
            C::ONE,
            h,
            h * 6.,
            C::from(2_f64.powi(self.right)),
        ]
        .into_iter()
        .enumerate()
        {
            set(i, i + 1, x);
        }
        set(0, 5, C::from(-0.5));
        // Extra unit pairs leave Pf and the original inverse block
        // unchanged even when a single edge connects them to site 5.
        for i in 5..self.n - 1 {
            if connected || i % 2 == 0 {
                set(i, i + 1, C::ONE);
            }
        }
        a
    }

    pub fn check(self, a: &[C], pf: C, inverse: impl Fn(usize, usize) -> C) {
        let n = self.n;
        let inv = |k| inverse(k % n, k / n);
        // Pf = h(2^(left+right) - 3). The correction is smaller
        // than 2^-550 relative. Every cofactor below follows from a
        // two-pair matching after deleting its row and column.
        let p = self.left + self.right + self.small;
        let tol = 16. * f64::EPSILON;
        let expected = self.phase * 2_f64.powi(p);
        assert!(
            (pf - expected).norm() <= tol * expected.norm(),
            "{self:?} Pf={pf:?}"
        );
        let unit = 2_f64.powi(-self.left - self.right);
        let inv_phase = C::ONE / self.phase;
        for (i, j, want) in [
            (0, 1, C::from(-2_f64.powi(-self.left))),
            (0, 3, -inv_phase * 2_f64.powi(self.right - p)),
            (0, 5, C::from(-6. * unit)),
            (1, 2, C::from(3. * unit)),
            (1, 4, C::from(0.5 * unit)),
            (2, 3, -inv_phase * 2_f64.powi(-self.small)),
            (2, 5, C::from(-6. * 2_f64.powi(-self.right))),
            (3, 4, inv_phase * (0.5 * 2_f64.powi(-p))),
            (4, 5, C::from(-2_f64.powi(-self.right))),
        ] {
            for got in [inv(self.index(i, j)), -inv(self.index(j, i))] {
                for (x, y) in [(got.re, want.re), (got.im, want.im)] {
                    assert!(
                        (x - y).abs() <= tol * y.abs(),
                        "{self:?} B{i}{j}={got:?}, expected {want:?}"
                    );
                }
            }
        }
        // Each row has at most three nonzeros. Scale the two residuals
        // by their own terms. Three true cofactors can round to
        // signed zero. Only then allow one subnormal quantum of
        // absolute input error per coefficient in the dot product.
        for i in 0..n {
            let neighbors: Vec<_> = (0..n).filter(|&j| a[i + n * j] != C::ZERO).collect();
            let rounding = if unit == 0. {
                neighbors
                    .iter()
                    .map(|&k| a[i + k * n].norm() * f64::from_bits(1))
                    .sum()
            } else {
                0.
            };
            for j in 0..n {
                let mut residual = [C::from(-f64::from(i == j)); 2];
                let mut scale = [f64::from(i == j); 2];
                for &k in &neighbors {
                    let ab = a[i + n * k] * inverse(k, j);
                    let ba = inverse(j, k) * a[k + n * i];
                    for (side, term) in [ab, ba].into_iter().enumerate() {
                        residual[side] += term;
                        scale[side] += term.norm();
                    }
                }
                for side in 0..2 {
                    assert!(
                        residual[side].is_finite()
                            && residual[side].norm() <= tol * scale[side] + rounding,
                        "{self:?} side={side} ({i},{j}) {residual:?}"
                    );
                }
            }
        }
    }
}
