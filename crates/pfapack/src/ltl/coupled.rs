//! Complementary minors of a forced pair linked to a cancelling four-cycle.

use super::ratios::{axis, binary_axis, numerator};
use crate::range::ScaleScalar;
use num_complex::Complex64 as Z;

const ALL: u8 = 0b11_1111;

fn pair(mask: u8) -> (usize, usize) {
    debug_assert_eq!(mask.count_ones(), 2);
    (
        mask.trailing_zeros() as usize,
        7 - mask.leading_zeros() as usize,
    )
}

fn wide(x: impl ScaleScalar) -> Z {
    let [re, im] = x.scale_components();
    Z::new(re, im)
}

// Each denominator is axial. Divide once, without first rounding
// a reciprocal or squaring a large component.
fn quotient(x: Z, y: Z) -> Z {
    if y.im == 0. {
        x / y.re
    } else {
        Z::new(x.im, -x.re) / y.im
    }
}

// The scale is a signed power of two, possibly rotated by a quarter turn.
// Balance both operands. Shifting just x or y can underflow or overflow
// even for a nonzero representable quotient. Rounding before rescaling
// can also round a subnormal twice.
fn scaled_quotient(x: Z, y: Z, scale: Z) -> Z {
    if x == Z::ZERO || scale == Z::ONE {
        return quotient(x, y);
    }
    let split = |z: Z| {
        if z.im == 0. {
            let (m, e) = libm::frexp(z.re);
            (Z::from(m), e)
        } else {
            let (m, e) = libm::frexp(z.im);
            (Z::new(0., m), e)
        }
    };
    let (a, ea) = split(x);
    let (b, eb) = split(y);
    let (phase, es) = split(scale);
    // The mantissa ratio lies strictly between 1/2 and 2 in magnitude.
    // Exponents below -1076 always round to zero and those above 1025
    // overflow. Put the excess shift on b to keep both operands normal.
    let shift = (ea - eb + es - 1).clamp(-1076, 1025);
    let left = shift.clamp(f64::MIN_EXP, f64::MAX_EXP - 1);
    quotient(
        a * (phase * 2.) * libm::scalbn(1., left),
        b * libm::scalbn(1., left - shift),
    )
}

/// Exact minors for two rank-two updates that cancel in the
/// Pfaffian but leave two finite inverse cofactors (#1444, #1521).
pub struct CoupledMinors {
    order: [usize; 6],
    odd: bool,
    q: Z,
    leaf: Z,
    hub: Z,
    adj: [[Z; 3]; 3],
}

impl CoupledMinors {
    /// Read only the strict upper triangle of an order-six matrix.
    /// The forced pair may be detached or meet two opposite vertices.
    pub fn from_upper<T: ScaleScalar>(upper: impl Fn(usize, usize) -> T) -> Option<Self> {
        let mut edges = [0u8; 6];
        for j in 1..6 {
            for i in 0..j {
                if upper(i, j).scale_components() != [0., 0.] {
                    edges[i] |= 1 << j;
                    edges[j] |= 1 << i;
                    if edges[i].count_ones() > 3 || edges[j].count_ones() > 3 {
                        return None;
                    }
                }
            }
        }
        let l = edges.iter().position(|e| e.count_ones() == 1)?;
        let k = edges[l].trailing_zeros() as usize;
        let cycle = ALL ^ (1 << l) ^ (1 << k);
        let mut cols = edges[cycle.trailing_zeros() as usize] & cycle;
        if cols.count_ones() != 2 {
            return None;
        }
        let mut rows = cycle ^ cols;
        let links = edges[k] & cycle;
        if links == cols {
            std::mem::swap(&mut rows, &mut cols);
        } else if links != rows && links != 0 {
            return None;
        }
        let (r, s) = pair(rows);
        let (u, v) = pair(cols);
        if edges[r] & cycle != cols
            || edges[s] & cycle != cols
            || edges[u] != rows
            || edges[v] != rows
        {
            return None;
        }

        // In [l,r,s,k,u,v] order normalize the forced pair. The resulting
        // skew matrix has upper right block M = [1 0 0; g a x; h b p].
        // Thus Pf = -D and its inverse's lower left block is adj(M)/D.
        let at = |i, j| wide(if i < j { upper(i, j) } else { -upper(j, i) });
        let q = at(l, k);
        if !binary_axis(q) {
            return None;
        }
        let size = |z: Z| z.re.abs().max(z.im.abs());
        let (g, h) = (at(r, k), at(s, k));
        let peak = size(g).max(size(h));
        // Scaling both links by q alone can still leave overflowing
        // products in b*g-a*h. Normalize their larger magnitude, giving
        // vertex k a scale 1/scale and its partner l a scale scale/q.
        let scale = if peak == 0. {
            1.
        } else {
            libm::scalbn(1., libm::ilogb(peak))
        };
        let leaf = q / scale;
        if !binary_axis(leaf) {
            return None;
        }
        let scaled = |z: Z| {
            let t = z / scale;
            (t * scale == z).then_some(t)
        };
        let (g, h) = (scaled(g)?, scaled(h)?);
        let (a, b, x, p) = (at(r, u), at(s, u), at(r, v), at(s, v));
        let d = numerator(a, -b, x, p)?;
        if size(d) >= size(a * p).min(size(b * x)) {
            return None;
        }
        let m = numerator(x, -g, p, h)?;
        let t = numerator(b, -a, h, g)?;
        if [a, b, x, p, g, h, d, m, t]
            .into_iter()
            .any(|z| z != Z::ZERO && !axis(z))
        {
            return None;
        }
        let vertices = [l, r, s, k, u, v];
        let mut order = [0; 6];
        let mut odd = false;
        for (i, &w) in vertices.iter().enumerate() {
            order[w] = i;
            odd ^= vertices[..i].iter().filter(|&&j| j > w).count() % 2 == 1;
        }
        Some(Self {
            order,
            odd,
            q,
            leaf,
            hub: Z::from(scale),
            adj: [[d, Z::ZERO, Z::ZERO], [m, p, -x], [t, -b, a]],
        })
    }

    fn scale(&self, i: usize, j: usize) -> Z {
        let contains = |v| self.order[i] == v || self.order[j] == v;
        match (contains(0), contains(3)) {
            (true, true) => self.q,
            (true, false) => self.leaf,
            (false, true) => self.hub,
            (false, false) => Z::ONE,
        }
    }

    // D times the inverse of the scaled matrix, in the actual pivot order.
    fn cofactor(&self, i: usize, j: usize) -> Z {
        let (r, c) = (self.order[i], self.order[j]);
        match (r < 3, c < 3) {
            (true, false) => -self.adj[c - 3][r],
            (false, true) => self.adj[r - 3][c],
            _ => Z::ZERO,
        }
    }

    /// Apply after each full rank update, using the actual pivot row.
    /// At k=4,3 the Schur entry is Pf(A[i,j,k,k+1])/A[k,k+1].
    /// In the second update every term containing column 5 cancels.
    /// At k=2 the remaining pivot is Pf(A)/Pf(A[2..6,2..6]).
    pub fn restore<T: ScaleScalar>(
        &mut self,
        k: usize,
        kp: usize,
        pivot: T,
        block: &mut [T],
        lda: usize,
    ) {
        if !(2..=4).contains(&k) {
            return;
        }
        self.order.swap(k, kp);
        self.odd ^= k != kp;
        let p = quotient(wide(pivot), self.scale(k, k + 1));
        for j in 1..k {
            for i in 0..j {
                let (num, den) = if k == 2 {
                    (-self.adj[0][0], self.cofactor(0, 1))
                } else {
                    // The complementary cofactor has sign (-1)^(r+s)
                    // relative to Pf(A without r,s). Pf = -D before swaps.
                    let (r, s) = pair(ALL ^ (1 << i) ^ (1 << j) ^ (1 << k) ^ (1 << (k + 1)));
                    let v = self.cofactor(r, s);
                    let negative = self.odd ^ ((r + s) % 2 == 0);
                    (if negative { -v } else { v }, p)
                };
                if !axis(den) {
                    continue;
                }
                let z = scaled_quotient(num, den, self.scale(i, j));
                if z.is_finite() && (num == Z::ZERO || z != Z::ZERO) {
                    block[i + j * lda] = T::from_parts(z.re, z.im);
                }
            }
        }
    }

    // The sampler can continue past a true separator. If the forced
    // pair was first, the final triangular product can lose both
    // off-block cofactors even when the paired pivots were exact.
    pub(crate) fn restore_links<T: ScaleScalar>(&self, inverse: &mut [T], negative: bool) {
        let d = self.adj[0][0];
        if d == Z::ZERO {
            return;
        }
        let vertex = |k| self.order.iter().position(|&v| v == k).unwrap();
        let l = vertex(0);
        for i in [4, 5] {
            let z = scaled_quotient(self.adj[i - 3][0], d, quotient(Z::ONE, self.leaf));
            if z.is_finite() {
                let v = T::from_parts(z.re, z.im);
                let r = vertex(i);
                inverse[r + 6 * l] = if negative { -v } else { v };
                inverse[l + 6 * r] = -inverse[r + 6 * l];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_quotient_keeps_the_subnormal_range() {
        let min = f64::MIN_POSITIVE;
        let huge = 2_f64.powi(1023);
        let ulp = f64::from_bits(1);
        let eps = f64::EPSILON;
        let m = (1.5 + eps) * 2_f64.powi(-51);
        for phase in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            for (x, y, scale, want) in [
                (0.5, 8., min, min / 16.),
                (0.5, 8., huge.recip(), min / 32.),
                (0., 8., huge.recip(), 0.),
                (0., min, huge, 0.),
                // In units of 2^-1074, (1.5+eps)/(1+eps) is just below
                // 1.5. Rounding to normal first would yield the tie.
                (m, 1. + eps, huge.recip(), ulp),
                (1.5 * 2_f64.powi(-51), 1., huge.recip(), 2. * ulp),
                (2_f64.powi(-52), 1., huge.recip(), 0.),
            ] {
                let got = scaled_quotient(Z::I * x, Z::I * y, phase * scale);
                // Distinguish adjacent subnormals on the last-place grid.
                assert!(
                    ((got - phase * want) / ulp).norm() < 0.5,
                    "{x} {y} {scale} {phase} {got}"
                );
            }
            let got = scaled_quotient(Z::from(4.), Z::from(8.), phase * huge);
            assert!((got / huge - phase * 0.5).norm() <= f64::EPSILON);
        }
    }

    #[test]
    fn a_large_forced_pair_preserves_a_valid_subnormal_link() {
        // In [0,1,2,5,3,4] order the scaled links are -1.5, -1.
        // D = 24 - 16, m = -1 + 1.5, t = -24 + 24.
        let mut a = [0.; 36];
        for (i, j, x) in [
            (0, 5, 2_f64.powi(1023)),
            (1, 5, -1.5),
            (2, 5, -1.),
            (1, 3, 24.),
            (2, 3, 16.),
            (1, 4, 1.),
            (2, 4, 1.),
        ] {
            a[i + 6 * j] = x;
        }
        for negative in [false, true] {
            let mut inverse = [0.; 36];
            let want = if negative { -1. } else { 1. } * (f64::MIN_POSITIVE / 32.);
            inverse[3] = want;
            inverse[18] = -want;
            inverse[4] = 1.;
            assert!(crate::range::InverseSupport::restore_finite_from_upper(
                6,
                |i, j| a[i + 6 * j],
                &mut inverse,
                negative
            ));
            let ulp = f64::from_bits(1);
            assert!(((inverse[3] - want) / ulp).abs() < 0.5);
            assert!(((inverse[18] + want) / ulp).abs() < 0.5);
            assert!(inverse[4].abs() < ulp);
        }
    }
}
