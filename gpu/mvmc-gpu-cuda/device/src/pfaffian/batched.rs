//! One block per dense skew plane. The reference path follows PFAPACK's
//! upper SKTF2, UTU2PFA and UTU2INV. Paired panel failures return to that
//! path using the original input preserved in W.
//!
//! Host launches supply even sides 2..=1024. A, W and OUT hold distinct
//! n-by-n column-major planes. Dynamic shared memory matches the formulas
//! in the host's pfaffian::launch_geometry.

use super::*;
use support::Support;

#[path = "growth.rs"]
mod growth;
#[path = "isolated.rs"]
mod isolated;
pub(super) use isolated::{cancelling_pfaffian, sensitive_inverse};
#[path = "probes.rs"]
pub(crate) mod probes;
#[path = "wide.rs"]
mod wide;
use wide::Wide;

/// A block's disjoint portion of the batch.
#[derive(Clone, Copy)]
pub(super) struct Plane<T> {
    a: *mut T,
    w: *mut T,
    out: *mut T,
    pf: *mut T,
    status: *mut i32,
    n: i32,
}

/// Vectors reused across the three phases. Large real planes use extra
/// column staging and only one reduction value per warp.
#[derive(Clone, Copy)]
struct Scratch<T: PfScalar> {
    vt: *mut T,
    scores: *mut T::Real,
    rows: *mut i32,
    idx: *mut i32,
    piv: *mut i32,
}

trait Layout<T: PfScalar> {
    const TILED: bool = false;
    const EXACT_RATIOS: bool = false;
    unsafe fn scratch(n: i32) -> Scratch<T>;

    /// Only lane zero consumes the returned row.
    unsafe fn reduce(s: Scratch<T>, score: T::Real, row: i32) -> i32;
    unsafe fn update(plane: Plane<T>, s: Scratch<T>, k: i32, reciprocal: Option<T>);
    /// Return this lane's nonfinite flag while writing the product.
    unsafe fn product(plane: Plane<T>, s: Scratch<T>) -> bool;
}

struct Generic<const EXACT_RATIOS: bool = false>;

struct Attempt {
    retry: bool,
    reflected: bool,
}

#[inline(always)]
fn isolated_update<T: PfScalar>(c: T, p: T, x: T, y: T, first: bool, add: T, sub: T) -> T {
    let (term, other) = if first { (add, sub) } else { (sub, add) };
    let ordinary = (c + add) - sub;
    if !term.finite() {
        return ordinary;
    }
    let binary = x.binary_axis();
    if let Some(q) = y.isolated_ratio(p, binary) {
        let exact = x * q;
        if q.product_in_range(exact) {
            return if first {
                (c + exact) - sub
            } else {
                (c + add) - exact
            };
        }
    } else if other.is_zero()
        && (x.axial() || c.axial() || y.axial() || p.axial())
        && ordinary.max_component() < c.max_component().min(term.max_component())
    {
        let (x, p) = equilibrate::raise_tiny_pair(x, p).unwrap_or((x, p));
        return c
            .reflected_update(if first { x } else { -x }, y, p)
            .unwrap_or(ordinary);
    }
    ordinary
}

impl<T: PfScalar, const EXACT_RATIOS: bool> Layout<T> for Generic<EXACT_RATIOS> {
    const EXACT_RATIOS: bool = EXACT_RATIOS;
    #[inline(always)]
    unsafe fn scratch(n: i32) -> Scratch<T> {
        let vt = dynamic_shared::<T>();
        let scores = vt.at(n).cast::<T::Real>();
        let rows = scores.at(block_dim()).cast::<i32>();
        let idx = rows.at(block_dim());
        let piv = idx.at(n);
        Scratch {
            vt,
            scores,
            rows,
            idx,
            piv,
        }
    }

    #[inline(always)]
    unsafe fn reduce(s: Scratch<T>, mut score: T::Real, mut row: i32) -> i32 {
        *s.scores.at(tid()) = score;
        *s.rows.at(tid()) = row;
        sync();
        let mut d = block_dim() >> 1;
        while d > 0 {
            if tid() < d {
                let other = *s.scores.at(tid() + d);
                let at = *s.rows.at(tid() + d);
                if other > score || (other == score && at < row) {
                    score = other;
                    row = at;
                    *s.scores.at(tid()) = score;
                    *s.rows.at(tid()) = row;
                }
            }
            sync();
            d >>= 1;
        }
        row
    }

    #[inline(always)]
    unsafe fn update(plane: Plane<T>, s: Scratch<T>, k: i32, reciprocal: Option<T>) {
        let Plane { a, n, .. } = plane;
        let alpha = reciprocal.unwrap_or(T::ONE);
        let x = a.at((k + 1) * n);
        let y = a.at(k * n);
        for (_, i, j) in plane_cells(k) {
            if i == j {
                *a.at(j + j * n) = T::ZERO;
            } else if i < j {
                // If the unbounded Y coefficient overflows, use the
                // pivot-bounded alpha*X on the left only for this term.
                let yj = *y.at(j);
                let xi = *x.at(i);
                let xj = *x.at(j);
                let yi = *y.at(i);
                let t1 = alpha * yj;
                let t2 = alpha * xj;
                let add = if t1.finite() {
                    xi * t1
                } else {
                    (alpha * xi) * yj
                };
                let sub = yi * t2;
                let c = a.at(i + j * n);
                // A zero in either vector may leave one ratio isolated.
                // If both terms contribute they can cancel each other's
                // rounding, even beside a repaired cell (#1478).
                if EXACT_RATIOS {
                    let first = !(xi.is_zero() || yj.is_zero());
                    let second = !(xj.is_zero() || yi.is_zero());
                    // Match pfapack::ltl::update_columns (#1444). When Y/p
                    // overflows, preserve the rounded cancellation against
                    // (X/p)*Y. A tiny pivot can instead lose X itself.
                    if first != second && (t1.finite() || equilibrate::tiny_edge(*x.at(k))) {
                        // A directly normalized X is already X/p. Certify the
                        // original ratio with the saved numerator and pivot.
                        let raw = if reciprocal.is_some() { x } else { s.vt };
                        let factor = *raw.at(if first { i } else { j });
                        let value = if first { yj } else { yi };
                        *c = isolated_update(*c, *raw.at(k), factor, value, first, add, sub);
                        continue;
                    }
                }
                *c = (*c + add) - sub;
            }
        }
        sync();
        for i in block_range(0, k) {
            *x.at(i) = *x.at(i) * alpha;
        }
        sync();
    }

    #[inline(always)]
    unsafe fn product(plane: Plane<T>, s: Scratch<T>) -> bool {
        plane.full_product(s.idx)
    }
}

impl<T: PfScalar> Plane<T> {
    #[inline(always)]
    unsafe fn at_block(
        a: *mut T,
        w: *mut T,
        out: *mut T,
        pf: *mut T,
        st: *mut i32,
        n: i32,
    ) -> Self {
        let p = bid();
        let base = i64::from(p) * i64::from(n) * i64::from(n);
        Self {
            a: a.at(base),
            w: w.at(base),
            out: out.at(base),
            pf: pf.at(p),
            status: st.at(p),
            n,
        }
    }

    /// The upper triangle stores the whole skew matrix. Crossing the
    /// diagonal during a row/column swap reverses the signs of those edges.
    #[inline(always)]
    unsafe fn permute_upper(self, k: i32, p: i32) {
        let Self { a, n, .. } = self;
        for j in block_range(0, p) {
            swap_cell(a.at(j + k * n), a.at(j + p * n));
        }
        for j in block_range(p + 1, k) {
            swap_cell(a.at(j + k * n), a.at(p + j * n));
        }
        for j in block_range(k + 1, n) {
            swap_cell(a.at(k + j * n), a.at(p + j * n));
        }
        sync();
        for j in block_range(p, k) {
            *a.at(j + k * n) = -*a.at(j + k * n);
        }
        for j in block_range(p + 1, k) {
            *a.at(p + j * n) = -*a.at(p + j * n);
        }
        sync();
    }

    /// A subnormal pivot can overflow its reciprocal even though pivot
    /// selection bounds X/p. Normalize X directly and return None in that case.
    /// An exact common power of two keeps even the smallest components
    /// normal through Smith division. The pivot is uniform across the block.
    #[inline(always)]
    unsafe fn column_scale<L: Layout<T>>(x: *mut T, k: i32, s: Scratch<T>) -> Option<T> {
        let pivot = *x.at(k);
        let alpha = T::ONE / pivot;
        if pivot.score() < T::Real::MIN_NORMAL && !alpha.finite() {
            let scale = T::from_real(1.0 / T::Real::MIN_NORMAL.into());
            let denominator = pivot * scale;
            // The tridiagonal scratch is free until the solve. Keep the
            // same exact shift on both sides of X/p for isolated updates.
            if L::EXACT_RATIOS && tid() == 0 {
                *s.vt.at(k) = denominator;
            }
            for i in block_range(0, k) {
                let numerator = *x.at(i) * scale;
                if L::EXACT_RATIOS {
                    *s.vt.at(i) = numerator;
                }
                *x.at(i) = numerator / denominator;
            }
            sync();
            None
        } else {
            Some(alpha)
        }
    }

    /// Descending SKTF2. The first zero column gives the 1-based INFO row.
    unsafe fn factor<L: Layout<T>>(self, s: Scratch<T>) -> i32 {
        let pivot = shared!(batch_pivot, i32);
        self.factor_with::<L>(s, |x, column| {
            let k = column - 1;
            let mut best = T::Real::BELOW;
            let mut row = i32::MAX;
            for j in block_range(0, column) {
                // The serial scan starts at row zero. Its NaN wins, but a
                // later NaN never replaces the maximum.
                let mut v = (*x.at(j)).score();
                if v.nan() {
                    v = if j == 0 {
                        T::Real::INFINITY
                    } else {
                        T::Real::BELOW
                    };
                }
                if v > best || (v == best && j < row) {
                    best = v;
                    row = j;
                }
            }
            let selected = L::reduce(s, best, row);
            if tid() == 0 {
                let p = min(selected, k);
                if (*x.at(p)).score() == T::Real::ZERO {
                    *pivot = -1;
                } else {
                    *s.piv.at(k) = p;
                    *pivot = p;
                }
            }
            sync();
            Some(*pivot)
        })
    }

    /// A selector returning `None` aborts the factorization. `Some(-1)`
    /// records a zero column, which may still separate invertible blocks.
    #[inline(always)]
    unsafe fn factor_with<L: Layout<T>>(
        self,
        s: Scratch<T>,
        select: impl Fn(*mut T, i32) -> Option<i32>,
    ) -> i32 {
        let Self { a, n, .. } = self;
        let mut info = 0;
        for column in (1..n).rev() {
            let k = column - 1;
            let x = a.at(column * n);
            let Some(p) = select(x, column) else {
                return -2;
            };
            if p < 0 {
                if info == 0 {
                    info = column;
                }
                continue;
            }
            if p != k {
                self.permute_upper(k, p);
            }
            if k >= 1 {
                let reciprocal = Self::column_scale::<L>(x, k, s);
                L::update(self, s, k, reciprocal);
            }
        }
        sync();
        info
    }

    /// An SKTRF separator can lie between invertible blocks. When INFO
    /// is nonzero, inspect every paired divisor before permitting UTU2INV.
    /// Preserve the difference between a zero pivot and a nonfinite Pfaffian.
    unsafe fn factor_status<const RETRY: bool>(
        self,
        piv: *const i32,
        info: i32,
        preserved: bool,
        degree: *mut i32,
    ) -> i32 {
        let Self { a, n, pf, .. } = self;
        *pf = T::ZERO;
        if info != 0 && (n == 0 || n & 1 != 0) {
            return info;
        }
        let mut product = T::ONE;
        // Keep ascending pivot order. The prefix may overflow or lose
        // low bits as a subnormal even when the final product fits.
        let mut scale = PfScale::default();
        for i in (0..n - 1).step_by(2) {
            let d = *a.at(i + (i + 1) * n);
            if info != 0 && (!d.finite() || d.score() == T::Real::ZERO) {
                return info;
            }
            product = product.pf_product(d, &mut scale, i + 2 == n);
        }
        let mut odd = false;
        for i in 0..n {
            odd ^= *piv.at(i) != i;
        }
        if odd {
            product = T::ZERO - product;
        }
        let finite = product.finite();
        // A scaled Pfaffian can be below the top exponent before restoration.
        if (preserved || RETRY)
            && finite
            && (RETRY || growth::top_exponent(product))
            && product::forced_overflow(self.w, n, degree)
        {
            if info == 0 {
                *pf = T::from_real(f64::NAN);
            }
            return -1;
        }
        if finite || info == 0 {
            *pf = product;
        }
        if finite {
            0
        } else {
            -1
        }
    }

    /// W = M holds S^-1 in its leading block, with S[i,k] = A[i,k+1]
    /// above its unit diagonal. The last column is e_(n-1). One thread
    /// performs each back substitution in ascending dot-product order.
    unsafe fn triangular_inverse(self, vt: *mut T) {
        let Self { a, w, n, .. } = self;
        for i in block_range(0, n * n) {
            *w.at(i) = T::ZERO;
        }
        sync();
        for col in block_range(0, n - 1) {
            let xc = w.at(col * n);
            *xc.at(col) = T::ONE;
            for i in (0..col).rev() {
                let mut acc = T::ZERO;
                for k in i + 1..=col {
                    acc = acc + *a.at(i + (k + 1) * n) * *xc.at(k);
                }
                *xc.at(i) = T::ZERO - acc;
            }
        }
        if tid() == 0 {
            *w.at(n * n - 1) = T::ONE;
        }
        for i in block_range(0, n - 1) {
            *vt.at(i) = -*a.at(i + (i + 1) * n);
        }
        sync();
    }

    /// Preserve the multiply, add/subtract and divide order. On the
    /// exceptional retry scale a numerator that exceeded the scalar range.
    /// The scale leaves room for two real products and the right-hand side.
    #[inline(always)]
    fn solve_step<const RETRY: bool, const SUBTRACT: bool>(
        rhs: T,
        previous: T,
        edge: T,
        divisor: T,
        previous_numerator: &mut T,
        previous_pivot: T,
    ) -> T {
        let add = |x: T, y: T| if SUBTRACT { x - y } else { x + y };
        let (product, combined) =
            previous.pivot_product(edge, *previous_numerator, previous_pivot, rhs, divisor);
        let numerator = add(rhs, product);
        *previous_numerator = numerator;
        if let Some(q) = combined {
            return if SUBTRACT { -q } else { q };
        }
        if RETRY
            && !numerator.finite()
            && previous.finite()
            && edge.finite()
            && rhs.finite()
            && divisor.finite()
        {
            // Normal binary64 components have frexp exponent E - 1022.
            // Clamping smaller exponents cannot affect max(2, ...), even
            // with the largest edge. Avoid a recursive frexp on the GPU.
            let exponent = |v: T| (v.max_component().to_bits() >> 52) as i32 - 1022;
            let ep = exponent(previous);
            let ee = exponent(edge);
            let shift = max(2, ep + ee + 3 - T::Real::MAX_EXPONENT);
            let scale = T::from_real(ldexp(1.0, -shift));
            add(rhs * scale, (previous * scale) * edge) / (divisor * scale)
        } else {
            numerator.inverse_step(rhs, previous, if SUBTRACT { -edge } else { edge }, divisor)
        }
    }

    /// Skew-tridiagonal solve C = T^-1 M, overwriting A one column at a time.
    #[inline(always)]
    unsafe fn solve<const RETRY: bool>(self, vt: *const T) {
        let Self { a, w, n, .. } = self;
        for j in block_range(0, n) {
            let b = w.at(j * n);
            let c = a.at(j * n);
            let mut numerator = *b;
            *c.at(1) = numerator / -*vt;
            for i in (2..n).step_by(2) {
                *c.at(i + 1) = Self::solve_step::<RETRY, true>(
                    *b.at(i),
                    *c.at(i - 1),
                    *vt.at(i - 1),
                    -*vt.at(i),
                    &mut numerator,
                    -*vt.at(i - 2),
                );
            }
            numerator = *b.at(n - 1);
            *c.at(n - 2) = numerator / *vt.at(n - 2);
            let mut i = n - 3;
            while i >= 1 {
                *c.at(i - 1) = Self::solve_step::<RETRY, false>(
                    *b.at(i),
                    *c.at(i + 1),
                    *vt.at(i),
                    *vt.at(i - 1),
                    &mut numerator,
                    *vt.at(i + 1),
                );
                i -= 2;
            }
        }
    }

    /// M^T C with the pivot sequence applied to both output indices.
    #[inline(always)]
    unsafe fn full_product(self, idx: *const i32) -> bool {
        let Self { out, n, .. } = self;
        let mut bad = false;
        for (i, r, c) in plane_cells(n) {
            let ir = *idx.at(r);
            let ic = *idx.at(c);
            let acc = self.inverse_entry(ir, ic);
            bad |= !acc.finite();
            *out.at(i) = acc;
        }
        bad
    }

    #[inline(always)]
    unsafe fn inverse_entry(self, row: i32, col: i32) -> T {
        let Self { a, w, n, .. } = self;
        let mut acc = T::ZERO;
        for k in 0..=row {
            acc = acc + *w.at(k + row * n) * *a.at(k + col * n);
        }
        acc
    }

    #[inline(always)]
    unsafe fn compose(self, s: Scratch<T>) {
        for i in 0..self.n {
            *s.idx.at(i) = i;
        }
        for j in 0..self.n {
            swap_cell(s.idx.at(j), s.idx.at(*s.piv.at(j)));
        }
    }

    #[inline(always)]
    unsafe fn clear_inverse(self) {
        for e in block_range(0, self.n * self.n) {
            *self.out.at(e) = T::ZERO;
        }
    }

    /// Reuse M, the tridiagonal and permutation after a failed block vote.
    /// Retry the full product, including for a failed tiled product.
    /// Only C 1.5 separator recovery also clears the Pfaffian.
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    unsafe fn retry_inverse(
        a: *mut T,
        w: *mut T,
        out: *mut T,
        pf: *mut T,
        status: *mut i32,
        n: i32,
        vt: *const T,
        idx: *const i32,
        separator: bool,
    ) {
        // Keep these ABI arguments scalar. Passing the whole plane to a
        // non-inlined device function forces a per-thread local allocation.
        let plane = Self {
            a,
            w,
            out,
            pf,
            status,
            n,
        };
        plane.solve::<true>(vt);
        sync();
        let bad = plane.full_product(idx);
        if sync_or(bad) {
            plane.clear_inverse();
            if tid() == 0 {
                if separator {
                    *pf = T::ZERO;
                }
                *status = -1;
            }
        }
    }

    /// A retry needs the upper triangle in W. Restore the caller's order
    /// only after all growth, support and scaling recovery has finished.
    #[inline(always)]
    unsafe fn attempt<L: Layout<T>, const RETRY: bool>(
        self,
        forced: *mut i16,
        overflow: bool,
        chain: isolated::Minor,
    ) -> Attempt {
        let status = shared!(batch_status, i32);
        let s = L::scratch(self.n);
        for i in block_range(0, self.n) {
            *s.piv.at(i) = i;
        }
        let singular_chain = chain.range == IsolatedRange::Singular;
        let mut reflected = !RETRY
            && L::EXACT_RATIOS
            && !singular_chain
            && chain.end == 0
            && (chain != isolated::Minor::default()
                || isolated::sensitive::<T, false>(self.a, self.n, self.n - 4, true));
        if reflected {
            self.reflect_upper(true);
        }
        let mut input = if RETRY || singular_chain || self.n < 4 || self.n & 1 != 0 {
            sync();
            Support::Dense
        } else {
            growth::prepare_input(self.a, self.w, self.n, forced, L::EXACT_RATIOS)
        };
        let info = loop {
            let info = self.factor::<L>(s);
            if !reflected || info == 0 {
                break info;
            }
            // A zero column reports its position in the original order.
            // Repeat with the original, unscaled upper triangle.
            for i in block_range(0, self.n) {
                *s.piv.at(i) = i;
            }
            self.reflect_upper(false);
            reflected = false;
            input = Support::Dense;
        };
        // A cut made to isolate a quartet is not an input
        // separator. Keep the finite Pfaffian on either overflow path.
        let separator = info != 0 && chain.end == 0;
        let reversed = matches!(input, Support::Reversed | Support::BalancedReversed);
        let balanced = matches!(input, Support::Balanced | Support::BalancedReversed);
        let preserved = T::Real::MAX_EXPONENT == f64::MAX_EXP
            && matches!(input, Support::Preserved | Support::Reversed);
        if tid() == 0 {
            *status = if singular_chain {
                *self.pf = T::ZERO;
                isolated::singular_column(s.piv, self.n, chain)
            } else {
                self.factor_status::<RETRY>(s.piv, info, preserved, s.idx)
            };
            *self.status = *status;
        }
        sync();
        if (preserved && reversed && *status != 0)
            || (preserved && growth::factor_overflow(self.a, self.n))
        {
            return Attempt {
                retry: true,
                reflected,
            };
        }
        if *status != 0 || input == Support::Singular || overflow {
            if *status == 0 && tid() == 0 {
                // Match retry_inverse. Only separator recovery clears
                // a finite Pfaffian on an unrepresentable inverse.
                if overflow && separator {
                    *self.pf = T::ZERO;
                }
                *self.status = -1;
            }
            self.clear_inverse();
            return Attempt {
                retry: false,
                reflected: false,
            };
        }

        // Keep INFO and the factorization's zero/nonfinite checks.
        // W retains the cycle descriptor until triangular_inverse reuses it.
        if input == Support::Cycle {
            if let Some(pf) = equilibrate::cycle::solve(self.out, self.n, self.w.cast(), None) {
                if tid() == 0 {
                    *self.pf = pf;
                }
                return Attempt {
                    retry: false,
                    reflected,
                };
            }
            // An early range check may skip the solve's final vote.
            // Finish reading the descriptor before W is cleared.
            sync();
        }
        self.triangular_inverse(s.vt);
        self.solve::<false>(s.vt);
        // Compose pivots in ascending order while the other lanes finish C.
        if tid() == 0 {
            self.compose(s);
            if L::TILED && self.n & 63 == 0 {
                // Reuse the completed pivot list for the inverse permutation.
                for r in 0..self.n {
                    *s.piv.at(*s.idx.at(r)) = r;
                }
            }
        }
        sync();
        let bad = L::product(self, s);
        if sync_or(bad) {
            let Self {
                a,
                w,
                out,
                pf,
                status,
                n,
            } = self;
            Self::retry_inverse(a, w, out, pf, status, n, s.vt, s.idx, separator);
        }
        if reversed {
            sync();
            panel::reverse(self.out, self.n);
        }
        if balanced {
            equilibrate::restore_order(self.out, self.a, self.n);
        }
        if input != Support::Dense && T::Real::MAX_EXPONENT == f64::MAX_EXP {
            sync();
            support::clear_forced(self.out, self.n, forced);
        }
        if balanced && !equilibrate::restore(self.out, self.n) {
            if tid() == 0 {
                *self.status = -1;
            }
            self.clear_inverse();
        }
        Attempt {
            retry: false,
            reflected,
        }
    }

    #[inline(always)]
    unsafe fn reference<L: Layout<T>>(self) {
        if let Some((pf, info)) = leaf::solve(self.a, self.out, self.n) {
            if tid() == 0 {
                *self.pf = pf;
                *self.status = info;
            }
            if info != 0 {
                self.clear_inverse();
            }
            return;
        }
        let forced = shared!(batch_forced, [i16; 1024]).cast::<i16>();
        let minors = if L::EXACT_RATIOS {
            isolated::zero_minors(self.a, self.n)
        } else {
            [isolated::Minor::default(); 2]
        };
        let overflow = minors[0].range == IsolatedRange::Overflow
            || minors[1].range == IsolatedRange::Overflow;
        let chain = isolated::paths(self.a, self.n, minors);
        if let Some(pf) = isolated::overflow_pf(self.a, self.n, chain) {
            if tid() == 0 {
                *self.pf = pf;
                *self.status = -1;
            }
            self.clear_inverse();
            return;
        }
        let links = isolated::detach(self.a, self.n, chain);
        let result = self.attempt::<L, false>(forced, overflow, chain);
        if result.retry {
            let Self {
                a,
                w,
                out,
                pf,
                status,
                n,
            } = self;
            growth::retry_growth::<T, L>(a, w, out, pf, status, n, forced, overflow, chain);
        }
        if result.reflected {
            sync();
            panel::reverse(self.out, self.n);
        }
        isolated::clear_minors(self.out, self.n, minors);
        if chain.end != 0 && !isolated::reconnect(self.out, self.n, chain.end, links) {
            if tid() == 0 {
                *self.status = -1;
            }
            self.clear_inverse();
        }
    }
}

impl<T: ResidentScalar> Plane<T> {
    /// Paired elimination starts at the opposite end. A rounded panel
    /// multiplier can destroy an exact cancellation or its tiny remainder.
    /// Prefer the upper solve when a proven isolated ratio
    /// makes an update smaller than both operands, or its terms are
    /// identical. The resulting pivot alone decides INFO.
    #[inline(always)]
    unsafe fn ratio_cancellation(self, yr: T, r: i32, k: i32) -> bool {
        let Self { a, n, .. } = self;
        if k < 2 || r >= k || k + 1 >= n || yr == T::ZERO {
            return false;
        }
        let x = a.at((k + 1) * n);
        let Some(ratio) = yr.isolated_ratio(*x.at(k), true) else {
            return false;
        };
        let xr = *x.at(r);
        for s in 0..k {
            let xs = *x.at(s);
            // We proposed both axial and complex ratios above. For the
            // latter, check the binary scale on each candidate factor.
            if r == s || xs == T::ZERO || (!ratio.axial() && !xs.binary_axis()) {
                continue;
            }
            let c = *a.at(r.min(s) + r.max(s) * n);
            let ys = *a.at(s + k * n);
            if xr == T::ZERO || ys == T::ZERO {
                let term = xs * ratio;
                if !ratio.product_in_range(term) {
                    continue;
                }
                let residual = if s < r { c + term } else { c - term };
                if residual.max_component() < c.max_component().min(term.max_component()) {
                    return true;
                }
            } else if c == T::ZERO && xr == xs && yr == ys {
                return true;
            }
        }
        false
    }

    /// The paired path consumes A and produces the factors directly in
    /// OUT. Preserve the input in W for the reference failure/status path.
    #[inline(always)]
    unsafe fn panel<const EXACT_RATIOS: bool>(self) -> bool {
        let Self { a, w, out, n, .. } = self;
        let tau = dynamic_shared::<T>();
        let u = tau.at(n);
        let diagonal = u.at(n);
        let permutation = diagonal.at(n / 2).cast::<i32>();
        let status = shared!(panel_status, i32);
        let mut tiny = false;
        let mut zero = false;
        let mut distant = false;
        let mut extreme = false;
        for (i, j, k) in plane_cells(n) {
            let value = *a.at(i);
            *w.at(i) = value;
            tiny |= value.tiny() || equilibrate::tiny_edge(value);
            extreme |= panel::inverse_risk(value);
            if EXACT_RATIOS {
                zero |= j < k && value == T::ZERO;
                distant |= j + 1 < k && value != T::ZERO;
            }
        }
        // Either orientation needs a zero and a nonzero outside the
        // first superdiagonal. The subtractive term can have both
        // nonzero factors on the second superdiagonal.
        if T::COMPLEX {
            if sync_or(tiny | zero | extreme) {
                if sync_or(extreme) && panel::amplified::<T, true>(a, n) != panel::Order::Unchanged
                {
                    return false;
                }
                // Preserve a tiny divisor through the next tridiagonal product.
                if sync_or(tiny) {
                    return false;
                }
                if sync_or(distant) {
                    if isolated::zero_minors(a, n) != [isolated::Minor::default(); 2] {
                        return false;
                    }
                    let upper =
                        plane_cells(n).any(|(i, j, k)| self.ratio_cancellation(*a.at(i), j, k));
                    if sync_or(upper) {
                        return false;
                    }
                }
            }
        } else if sync_or(tiny) {
            return false;
        }
        let pf =
            resident_panel_pfaffian::<T, true>(a, n, tau, u, out, diagonal, permutation, status);
        if *status != 0
            || !pf.finite()
            || !resident_panel_inverse(a, out, diagonal, permutation, n)
            || !pfinv_finish_panel(move |i, j| *w.at(i + j * n), out, n)
        {
            for i in block_range(0, n * n) {
                *a.at(i) = *w.at(i);
            }
            sync();
            return false;
        }
        if tid() == 0 {
            *self.pf = pf;
            *self.status = 0;
        }
        true
    }
}

#[inline(always)]
pub(crate) unsafe fn body_f64(
    a: *mut f64,
    w: *mut f64,
    out: *mut f64,
    pf: *mut f64,
    st: *mut i32,
    n: i32,
) {
    let plane = Plane::at_block(a, w, out, pf, st, n);
    if n < 64 || n & 1 != 0 {
        plane.reference::<Generic>();
    } else if n >= 128 || !plane.panel::<false>() {
        // The resident Julia paired kernel uses this independent C-order
        // factorization as its cancellation fallback for large real planes.
        plane.reference::<Wide>();
    }
}

#[inline(always)]
pub(crate) unsafe fn body_c64<const STANDALONE: bool>(
    a: *mut Complex,
    w: *mut Complex,
    out: *mut Complex,
    pf: *mut Complex,
    st: *mut i32,
    n: i32,
) {
    let plane = Plane::at_block(a, w, out, pf, st, n);
    if n < 64 || n & 1 != 0 || !plane.panel::<STANDALONE>() {
        plane.reference::<Generic<STANDALONE>>();
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_f64(
    a: *mut f64,
    w: *mut f64,
    out: *mut f64,
    pf: *mut f64,
    st: *mut i32,
    n: i32,
) {
    body_f64(a, w, out, pf, st, n);
}

/// The 1024-thread launch covers small batches that otherwise underuse the
/// device (#517). It shares the same per-element arithmetic and storage.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_f64_wide(
    a: *mut f64,
    w: *mut f64,
    out: *mut f64,
    pf: *mut f64,
    st: *mut i32,
    n: i32,
) {
    // The host launches this entry only for even n >= 128. Its scratch
    // has one reduction slot per warp, so specialize the entry to Wide
    // and keep the generic and panel reductions out of the 1024-thread kernel.
    Plane::at_block(a, w, out, pf, st, n).reference::<Wide>();
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_c64(
    a: *mut Complex,
    w: *mut Complex,
    out: *mut Complex,
    pf: *mut Complex,
    st: *mut i32,
    n: i32,
) {
    body_c64::<true>(a, w, out, pf, st, n);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_f32(
    a: *mut f32,
    w: *mut f32,
    out: *mut f32,
    pf: *mut f32,
    st: *mut i32,
    n: i32,
) {
    Plane::at_block(a, w, out, pf, st, n).reference::<Generic>();
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pfinv_c32(
    a: *mut Complex<f32>,
    w: *mut Complex<f32>,
    out: *mut Complex<f32>,
    pf: *mut Complex<f32>,
    st: *mut i32,
    n: i32,
) {
    Plane::at_block(a, w, out, pf, st, n).reference::<Generic<true>>();
}
