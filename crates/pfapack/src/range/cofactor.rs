//! Bounds from the strict upper input, independent of the rounded solve.

use super::{visit_forced_edges, Complex64, ScaleScalar};

// For e = ilogb(max(|Re|,|Im|)), 2^e <= |x| < 2^(e + 3/2).
fn exponent<T: ScaleScalar>(x: T) -> i64 {
    let [a, b] = x.scale_components();
    i64::from(libm::ilogb(a.abs().max(b.abs())))
}

pub(super) enum Evidence {
    Zero,
    // A single matching with 2^e <= |Pf| < 2^(e+n) for n > 0.
    Product(i64),
    Unknown,
}

// After removing forced pairs, an empty row or two rows related by
// an exact quarter turn prove singularity of the remaining minor.
// All comparisons here are input component copies and sign flips.
pub(super) fn inspect<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T + Copy,
) -> Evidence {
    let mut live = vec![true; n];
    let mut e = 0;
    if visit_forced_edges(n, upper, false, |x, _, _, i, j| {
        e += exponent(x);
        live[i] = false;
        live[j] = false;
        true
    }) {
        return Evidence::Product(e);
    }
    let row = |i, j| {
        if i < j {
            upper(i, j)
        } else if i == j {
            T::default()
        } else {
            -upper(j, i)
        }
        .scale_components()
    };
    let rows = || (0..n).filter(|&i| live[i]);
    for i in rows() {
        let Some(first) = rows().find(|&k| row(i, k) != [0.; 2]) else {
            return Evidence::Zero;
        };
        for j in rows().filter(|&j| j > i && row(j, first) != [0.; 2]) {
            let mut same = [true; 4];
            for k in rows() {
                let [a, b] = row(i, k);
                let other = row(j, k);
                for (ok, pair) in same.iter_mut().zip([[a, b], [-a, -b], [-b, a], [b, -a]]) {
                    *ok &= pair == other;
                }
                if !same.contains(&true) {
                    break;
                }
            }
            if same.contains(&true) {
                return Evidence::Zero;
            }
        }
    }
    Evidence::Unknown
}

fn minor<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T + Copy,
    i: usize,
    j: usize,
) -> Evidence {
    let pos = |k| k + usize::from(k >= i.min(j)) + usize::from(k >= i.max(j) - 1);
    inspect(n - 2, |a, b| upper(pos(a), pos(b)))
}

// Return a lower bound on log2 |Pf|. Expand on a vertex with two
// partners. If the two products differ by n exponent units, their
// magnitude ratio exceeds 2^(n/4) >= 2 for n >= 4, even with phases.
pub(super) fn lower_bound<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T + Copy,
) -> Option<i64> {
    use Evidence::*;
    match inspect(n, upper) {
        Product(e) => return Some(e),
        Zero => return None,
        Unknown => {}
    }
    let edge = |i: usize, j: usize| upper(i.min(j), i.max(j));
    for i in 0..n {
        let mut neighbors = (0..n).filter(|&j| j != i && edge(i, j).scale_components() != [0.; 2]);
        let (Some(a), Some(b), None) = (neighbors.next(), neighbors.next(), neighbors.next())
        else {
            continue;
        };
        let weight = |j| match minor(n, upper, i, j) {
            Product(e) => Product(e + exponent(edge(i, j))),
            x => x,
        };
        match (weight(a), weight(b)) {
            (Product(e), Zero) | (Zero, Product(e)) => return Some(e),
            (Product(x), Product(y)) => return ((x - y).abs() >= n as i64).then_some(x.max(y) - 1),
            _ => {}
        }
    }
    None
}

// The destructive sampler no longer has the input after the retry.
// A path plus one extra vertex has fewer than 2n nonzero upper edges.
pub(super) struct SparsePath {
    n: usize,
    edges: Vec<(usize, Complex64)>,
}

impl SparsePath {
    pub(super) fn capture<T: ScaleScalar>(n: usize, a: &[T]) -> Self {
        let mut edges = Vec::with_capacity(2 * n);
        for j in 1..n {
            for i in 0..j {
                let index = i + n * j;
                let [x, y] = a[index].scale_components();
                if x != 0. || y != 0. {
                    edges.push((index, Complex64::new(x, y)));
                }
            }
        }
        Self { n, edges }
    }

    pub(super) fn rounds_to_zero(&self, i: usize, j: usize) -> bool {
        if i == j {
            return false;
        }
        let n = self.n;
        let upper = |r: usize, c: usize| {
            self.edges
                .binary_search_by_key(&(r + n * c), |&(k, _)| k)
                .map_or(Complex64::ZERO, |p| self.edges[p].1)
        };
        let Some(floor) = lower_bound(n, upper) else {
            return false;
        };
        // |B_ij| = |Pf(A without i,j)| / |Pf(A)|. Either the numerator
        // vanishes exactly or both lanes must be below half a quantum.
        match minor(n, upper, i, j) {
            Evidence::Zero => true,
            Evidence::Product(e) => e + (n - 2) as i64 - floor <= -1075,
            Evidence::Unknown => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_a_minimum_subnormal_cofactor() {
        // |B01| = |A23 / (A02 A13)|. The second numerator gives the
        // least positive f64 and cannot justify erasing a previous lane.
        for (e, zero) in [(-700, true), (-674, false)] {
            let mut a = [0.; 16];
            a[8] = 2_f64.powi(200);
            a[13] = a[8];
            a[14] = 2_f64.powi(e);
            let proof = SparsePath::capture(4, &a);
            assert_eq!(proof.rounds_to_zero(0, 1), zero);
            assert_eq!(proof.rounds_to_zero(1, 0), zero);
        }
    }
}
