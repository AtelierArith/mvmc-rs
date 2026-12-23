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

// Remove each degree-one row and its forced partner. Only that partner
// couples to the residual block, so its skew Schur update is zero.
// None means every active vertex was paired.
pub(super) fn residual<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T,
    mut visit: impl FnMut(T, bool, usize, usize),
) -> Option<Vec<bool>> {
    let mut live = vec![true; n];
    let complete = visit_forced_edges(n, upper, false, |x, odd, _, i, j| {
        visit(x, odd, i, j);
        live[i] = false;
        live[j] = false;
        true
    });
    (!complete).then_some(live)
}

pub(super) fn edge<T: ScaleScalar>(
    upper: &impl Fn(usize, usize) -> T,
    i: usize,
    j: usize,
) -> Complex64 {
    let [a, b] = upper(i.min(j), i.max(j)).scale_components();
    if i < j {
        Complex64::new(a, b)
    } else {
        Complex64::new(-a, -b)
    }
}

pub(super) fn overflows(d: Complex64, values: impl IntoIterator<Item = Complex64>) -> bool {
    d != Complex64::ZERO
        && values
            .into_iter()
            .any(|v| !crate::julia_complex::divide(v, d).is_finite())
}

const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

// A four-cycle with one very small edge in each matching can lose
// its determinant before division. Even when Pf rounds to zero we can
// distinguish this from exact singularity using the scaled cofactors.
#[cold]
pub(super) fn cycle_overflow<T: ScaleScalar>(
    upper: &impl Fn(usize, usize) -> T,
) -> Option<Complex64> {
    let entries = EDGES.map(|(i, j)| edge(upper, i, j));
    let [a, b, c, d, e, f] = entries;
    let z = Complex64::ZERO;
    use crate::ltl::ratios::raised_numerator;
    let pf = if a == z && f == z {
        raised_numerator(c, -b, e, d)?
    } else if b == z && e == z {
        raised_numerator(a, c, d, f)?
    } else if c == z && d == z {
        raised_numerator(a, -b, e, f)?
    } else {
        return None;
    };
    let small = f64::MIN_POSITIVE.sqrt();
    let up = small.recip();
    let cofactors = entries
        .into_iter()
        .map(|v| v * up)
        .filter(|v| v.is_finite());
    overflows(pf, cofactors).then(|| pf * small)
}

pub(super) fn quartet<T: ScaleScalar>(
    upper: &impl Fn(usize, usize) -> T,
    rows: [usize; 4],
) -> Option<([Complex64; 6], Complex64)> {
    use crate::ltl::ratios::numerator;
    let entries = EDGES.map(|(r, s)| edge(upper, rows[r], rows[s]));
    let [a, b, c, d, e, f] = entries;
    let z = Complex64::ZERO;
    // Pf = af - be + cd. One missing edge leaves two products.
    if entries.iter().any(|x| !x.is_finite()) || entries.iter().filter(|&&x| x == z).count() != 1 {
        return None;
    }
    let pf = if a == z || f == z {
        numerator(c, -b, e, d)?
    } else if b == z || e == z {
        numerator(a, c, d, f)?
    } else {
        numerator(a, -b, e, f)?
    };
    Some((entries, pf))
}

// A failed inverse can still have a representable, subnormal Pfaffian.
// The caller has removed only forced units, each contributing a
// sign or a quarter-turn. Return an exact residual determinant only
// when it proves a true inverse overflow.
pub(super) fn overflow_pf<T: ScaleScalar>(
    upper: &impl Fn(usize, usize) -> T,
    mut rows: impl Iterator<Item = usize>,
    last: Option<usize>,
) -> Option<Complex64> {
    let rest = [rows.next()?, rows.next()?, rows.next()?, rows.next()?];
    if rows.next().is_some() {
        return None;
    }
    let (values, d) = quartet(upper, rest)?;
    if !overflows(d, values) {
        // If the last forced pair has a single connection t to row h,
        // AB = I fixes its cross entries to t times row h up to a unit.
        // Their cofactors are complementary edges not incident on h.
        let j = last?;
        let links = rest.map(|r| edge(upper, j, r));
        let mut linked = (0..4).filter(|&i| links[i] != Complex64::ZERO);
        let h = linked.next()?;
        let t = links[h];
        if linked.next().is_some()
            || !crate::ltl::ratios::binary_axis(t)
            || t.re.abs().max(t.im.abs()) <= 1.
        {
            return None;
        }
        let cross = EDGES
            .into_iter()
            .zip(values)
            .filter_map(|((r, s), v)| (r != h && s != h && (t * v).is_finite()).then_some(t * v));
        if !overflows(d, cross) {
            return None;
        }
    }
    Some(d)
}

// After removing forced pairs, an empty row or two rows related by
// an exact quarter turn prove singularity of the remaining minor.
// All comparisons here are input component copies and sign flips.
pub(super) fn inspect<T: ScaleScalar>(
    n: usize,
    upper: impl Fn(usize, usize) -> T + Copy,
) -> Evidence {
    let mut e = 0;
    let Some(live) = residual(n, upper, |x, _, _, _| e += exponent(x)) else {
        return Evidence::Product(e);
    };
    let row = |i, j| {
        if i == j {
            [0.; 2]
        } else {
            edge(&upper, i, j).scale_components()
        }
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
