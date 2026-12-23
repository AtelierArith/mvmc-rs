//! Structural zeros and units lost in the final triangular product
//! even after recovering the correct isolated complex pivot (#1521).

use super::{
    cofactor::{self, edge},
    visit_singletons, Complex64, ScaleScalar,
};
use crate::ltl::ratios::axis;

#[derive(Clone, Copy)]
enum Neighbors {
    Empty,
    One(usize),
    Two(usize, usize),
    Many,
}

impl Neighbors {
    fn collect(n: usize, mut connected: impl FnMut(usize, usize) -> bool) -> Vec<Self> {
        let mut rows = vec![Self::Empty; n];
        for j in 1..n {
            for i in 0..j {
                if connected(i, j) {
                    rows[i].push(j);
                    rows[j].push(i);
                }
            }
        }
        rows
    }

    fn push(&mut self, j: usize) {
        *self = match *self {
            Self::Empty => Self::One(j),
            Self::One(i) => Self::Two(i, j),
            _ => Self::Many,
        };
    }
}

// For a forced edge A_ij, B_ji is its reciprocal. With one earlier
// neighbor h, B_jl = -A_ih B_hl / A_ij for l != i. Unit phases make
// those products exact. The predecessor always belongs to an earlier pair.
struct Unit {
    column: usize,
    reciprocal: Complex64,
    earlier: Option<(usize, Complex64)>,
}

#[derive(Default)]
pub(super) struct NeighborSupport {
    rows: Box<[Neighbors]>,
    units: Vec<Option<Unit>>,
    reduced_zeros: Vec<(usize, usize)>,
    pub(super) overflow: bool,
    pub(super) overflow_pf: Option<Complex64>,
}

impl NeighborSupport {
    #[inline]
    pub(super) fn visit<T: ScaleScalar>(
        n: usize,
        upper: impl Fn(usize, usize) -> T,
        singleton: impl FnMut(usize, usize, [f64; 2]) -> bool,
    ) -> Option<Self> {
        // Reuse the singleton scan to rule out ordinary real, dense
        // and tridiagonal planes before looking for a sparse pattern.
        let (mut complex, mut gap, mut axial, mut off_band) = (false, false, false, false);
        let inspect = |i, j| {
            let value = upper(i, j);
            let [re, im] = value.scale_components();
            if re == 0. && im == 0. {
                gap = true;
            } else {
                off_band |= i + 1 != j;
                if re != 0. && im != 0. {
                    complex = true;
                } else {
                    axial |= axis(Complex64::new(re, im));
                }
            }
            value
        };
        if !visit_singletons(n, inspect, singleton) {
            return None;
        }
        // The singleton scan can miss both a gap in a dense quartet
        // and a quartet inside a chain. Its second superdiagonal
        // distinguishes those cases in at most n-3 extra reads.
        let sparse = || {
            gap && off_band
                || (1..n - 2).any(|i| {
                    let zero = upper(i, i + 2).scale_components() == [0.; 2];
                    (zero && off_band) || (!zero && gap)
                })
        };
        if (n != 4 && !(complex && axial)) || !sparse() {
            return Some(Self::default());
        }
        if n == 4 {
            if let Some(pf) = cofactor::cycle_overflow(&upper) {
                return Some(Self {
                    overflow: true,
                    overflow_pf: Some(pf),
                    ..Self::default()
                });
            }
        }
        Some(if complex && axial {
            Self::capture(n, upper)
        } else {
            Self::default()
        })
    }

    #[cold]
    fn capture<T: ScaleScalar>(n: usize, upper: impl Fn(usize, usize) -> T) -> Self {
        let mut tiny = false;
        let rows = Neighbors::collect(n, |i, j| {
            let entry = upper(i, j);
            if entry.scale_components() == [0., 0.] {
                return false;
            }
            tiny |= super::tiny_factor(entry);
            true
        });
        let mut units = Vec::new();
        let mut reduced_zeros = Vec::new();
        let mut active = &rows[..];
        let mut overflow_pf = None;
        let reduced;
        if rows.iter().any(|r| matches!(r, Neighbors::One(_))) {
            units.resize_with(n, || None);
            let mut phase = Complex64::ONE;
            let mut last = None;
            let live = cofactor::residual(n, &upper, |x, odd, i, j| {
                if !x.is_axis_unit() {
                    phase = Complex64::ZERO;
                    return;
                }
                let [re, im] = x.scale_components();
                let z = Complex64::new(re, im);
                phase *= if odd { -z } else { z };
                last = Some(j);
                let reciprocal = if i < j { z.conj() } else { -z.conj() };
                let earlier = match rows[i] {
                    Neighbors::Two(a, b) => {
                        let h = if j == a { b } else { a };
                        let y = edge(&upper, i, h);
                        y.is_axis_unit().then_some((h, -y * reciprocal))
                    }
                    _ => None,
                };
                units[j] = Some(Unit {
                    column: i,
                    reciprocal,
                    earlier,
                });
            });
            if let Some(live) = live {
                if tiny && phase != Complex64::ZERO {
                    overflow_pf = cofactor::overflow_pf(&upper, (0..n).filter(|&i| live[i]), last)
                        .map(|d| d * phase);
                }
                reduced = Neighbors::collect(n, |i, j| {
                    live[i] && live[j] && upper(i, j).scale_components() != [0., 0.]
                });
                for (before, after) in rows.iter().zip(&reduced) {
                    if let (Neighbors::Many, Neighbors::Two(j, k)) = (before, after) {
                        reduced_zeros.push((*j, *k));
                    }
                }
                active = &reduced;
            }
        } else if n == 4 && tiny {
            overflow_pf = cofactor::overflow_pf(&upper, 0..n, None);
        }
        Self {
            overflow: overflow_pf.is_some() || tiny && paired_overflow(active, &upper),
            overflow_pf,
            units,
            reduced_zeros,
            rows: rows.into_boxed_slice(),
        }
    }

    // Scaled inverses are checked before D is undone.
    pub(super) fn retain_unscaled_units(&mut self, d: &[f64]) {
        for (i, unit) in self.units.iter_mut().enumerate() {
            if unit.as_ref().is_some_and(|u| {
                d[i] * d[u.column] != 1. || u.earlier.is_some_and(|(h, _)| d[i] != d[h])
            }) {
                *unit = None;
            }
        }
    }

    pub(super) fn restore<T: ScaleScalar>(
        &self,
        n: usize,
        inverse: &mut [T],
        negative: Option<bool>,
    ) {
        if self.rows.is_empty() {
            return;
        }
        self.restore_columns(n, inverse);
        for i in 0..self.units.len() {
            let (mut r, mut phase) = (i, Complex64::ONE);
            while let Some(u) = &self.units[r] {
                let (a, b) = (i + u.column * n, u.column + i * n);
                if let Some(negative) = negative {
                    let v = phase * u.reciprocal;
                    let z = T::from_parts(v.re, v.im);
                    inverse[a] = if negative { -z } else { z };
                    inverse[b] = -inverse[a];
                } else if inverse[a].is_axis_unit() && !inverse[b].is_axis_unit() {
                    inverse[b] = -inverse[a];
                } else if inverse[b].is_axis_unit() && !inverse[a].is_axis_unit() {
                    inverse[a] = -inverse[b];
                }
                let Some((next, mul)) = u.earlier else { break };
                r = next;
                phase *= mul;
            }
        }
    }

    #[cold]
    fn restore_columns<T: ScaleScalar>(&self, n: usize, inverse: &mut [T]) {
        // Bits certify zeros independently of any
        // rounded inverse entry. Use one word per row for every plane size.
        const WIDTH: usize = u64::BITS as usize;
        let mut stack = [0_u64; WIDTH];
        let mut heap;
        let zeros = if n <= WIDTH {
            &mut stack[..n]
        } else {
            heap = vec![0; n];
            &mut heap[..]
        };
        for start in (0..n).step_by(WIDTH) {
            let valid = u64::MAX >> (WIDTH - (n - start).min(WIDTH));
            let diagonal = |i: usize| {
                if (start..start + WIDTH).contains(&i) {
                    1u64 << (i - start)
                } else {
                    0
                }
            };
            for (i, mask) in zeros.iter_mut().enumerate() {
                *mask = diagonal(i);
            }
            // A degree-two row after removing forced pairs still
            // certifies B_jk = 0 inside the remaining inverse block.
            for &(j, k) in &self.reduced_zeros {
                zeros[j] |= diagonal(k);
                zeros[k] |= diagonal(j);
            }
            // For l != i, (AB)[i,l] = 0. A row with a single neighbor j
            // forces B[j,l]=0. With two neighbors j,k we instead have
            // B[j,l]=0 iff B[k,l]=0. Propagate both ways around a chain.
            loop {
                let mut changed = false;
                for i in (0..n).chain((0..n).rev()) {
                    let allowed = valid & !diagonal(i);
                    match self.rows[i] {
                        Neighbors::One(j) => {
                            changed |= allowed & !zeros[j] != 0;
                            zeros[j] |= allowed;
                        }
                        Neighbors::Two(j, k) => {
                            let new = (zeros[j] ^ zeros[k]) & allowed;
                            changed |= new != 0;
                            zeros[j] |= new;
                            zeros[k] |= new;
                        }
                        _ => {}
                    }
                }
                if !changed {
                    break;
                }
            }
            for (i, &mask) in zeros.iter().enumerate() {
                let mut bits = mask;
                while bits != 0 {
                    let j = start + bits.trailing_zeros() as usize;
                    inverse[i + j * n].clear_roundoff();
                    if i != j {
                        inverse[j + i * n].clear_roundoff();
                    }
                    bits &= bits - 1;
                }
            }
        }
    }
}

// If two rows use only the same two columns, AB = I fixes the four
// inverse entries to the inverse of that 2x2 block. A subnormal last
// pivot can round its overflowing reciprocal down into range. Check the
// original determinant only when it is exactly representable.
#[cold]
fn paired_overflow<T: ScaleScalar>(rows: &[Neighbors], upper: impl Fn(usize, usize) -> T) -> bool {
    for (i, row) in rows.iter().enumerate() {
        let &Neighbors::Two(a, b) = row else { continue };
        let (c, x) = (edge(&upper, i, a), edge(&upper, i, b));
        if !super::tiny_factor(c) && !super::tiny_factor(x) {
            continue;
        }
        for (j, other) in rows.iter().enumerate() {
            if i == j || !matches!(*other, Neighbors::Two(h, k) if h == a && k == b) {
                continue;
            }
            let (y, p) = (edge(&upper, j, a), edge(&upper, j, b));
            if crate::ltl::ratios::numerator(c, -x, y, p)
                .is_some_and(|d| cofactor::overflows(d, [c, x, y, p]))
            {
                return true;
            }
        }
    }
    false
}
