//! Detect cancellation in sparse quartets at the ends of the skew plane
//! or between two unit chains (#1521). Keep the original pivot order
//! for diagnostics, even if the inverse needs another elimination order.

use super::*;
use core::ptr::null_mut;

#[inline(always)]
unsafe fn quartet<T: PfScalar, const REFACTOR: bool>(
    a: *const T,
    n: i32,
    start: i32,
    reflected: bool,
) -> bool {
    if n < 4 || n & 1 != 0 {
        return false;
    }
    let edge = |r: i32, c: i32| {
        let (i, j) = if reflected { (3 - c, 3 - r) } else { (r, c) };
        *a.at(start + i + (start + j) * n)
    };
    let (xi, xj) = (edge(0, 3), edge(1, 3));
    let (yi, yj) = (edge(0, 2), edge(1, 2));
    let c = edge(0, 1);
    let p = edge(2, 3);
    // The resident solver screens before choosing SKTF2. Account for
    // its first simultaneous row and column swap, including first-index
    // ties. A site exchange can otherwise hide an exact isolated ratio.
    let (xi, xj, yi, yj, c, p) = if REFACTOR && xi.score() >= xj.score() && xi.score() >= p.score()
    {
        (p, xj, -yi, -c, -yj, xi)
    } else if REFACTOR && xj.score() >= p.score() {
        (xi, p, c, -yj, yi, xj)
    } else {
        (xi, xj, yi, yj, c, p)
    };
    let (x, y, equal) = match (
        !xi.is_zero() && !yj.is_zero(),
        !yi.is_zero() && !xj.is_zero(),
    ) {
        (true, false) => (xi, yj, false),
        (false, true) => (-xj, yi, false),
        (true, true) if c.is_zero() && xi == xj && yi == yj => (xi, yj, true),
        _ => return false,
    };
    if !REFACTOR && y.axial() {
        return false;
    }
    // A tiny column on a four-cycle can leave Pf/p representable even
    // when the opposite elimination order rounds its final pivot to zero.
    // Screen with the same exact shift as isolated_update. SKTF2 still
    // chooses the pivot and decides whether the cancellation is exact.
    if n == 4
        && !y.axial()
        && x.score() < p.score()
        && x.axial()
        && (xi.is_zero() || xj.is_zero())
        && (yi.is_zero() || yj.is_zero())
    {
        if let Some((x, p)) = equilibrate::raise_tiny_pair(x, p) {
            let cp = c * p;
            let xy = x * y;
            return cp.finite()
                && xy.finite()
                && (cp + xy).max_component() < cp.max_component().min(xy.max_component());
        }
    }
    if !x.binary_axis() {
        return false;
    }
    let Some(q) = y.isolated_ratio(p, true) else {
        return false;
    };
    let term = x * q;
    let d = c + term;
    // The standalone upper update already handles axis ratios. The
    // resident Gauss-Jordan solve needs the same recovery for these too.
    (REFACTOR || !q.axial())
        && q.product_in_range(term)
        && (equal
            || d.is_zero()
            || (d.binary_axis() && d.max_component() < c.max_component().min(term.max_component())))
}

#[inline(always)]
pub(super) unsafe fn sensitive<T: PfScalar, const REFACTOR: bool>(
    a: *const T,
    n: i32,
    start: i32,
    reflected: bool,
) -> bool {
    if !quartet::<T, REFACTOR>(a, n, start, reflected) {
        return false;
    }
    separate(a, n, start)
}

#[inline(always)]
unsafe fn separate<T: PfScalar>(a: *const T, n: i32, start: i32) -> bool {
    // At most one vertex can connect the quartet to the rest of the plane.
    // Its skew Schur complement is then unchanged by the other block.
    let mut connected = false;
    for i in start..start + 4 {
        let attached = if start == 0 {
            (4..n).any(|j| !(*a.at(i + j * n)).is_zero())
        } else {
            (0..start).any(|j| !(*a.at(j + i * n)).is_zero())
        };
        if connected && attached {
            return false;
        }
        connected |= attached;
    }
    true
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Minor {
    row: i32,
    col: i32,
    pub(super) range: IsolatedRange,
    // Exclusive end of a quartet on proven unit paths, or zero.
    pub(super) end: i32,
}

/// Find the complementary edge of a single missing edge in an
/// isolated quartet with cancelling products. Removing that complement
/// leaves the two unconnected vertices. At most one can have an outside
/// neighbour after any forced unit pairs are removed. The corresponding
/// inverse entry is therefore structurally zero.
/// Keep both coordinates. A diagonal pair cannot be a candidate,
/// and decoding a flat index would require division by the matrix size.
#[inline(never)]
unsafe fn zero_minor<T: PfScalar>(matrix: *const T, n: i32, start: i32, enclosed: bool) -> Minor {
    if n < 4 || n & 1 != 0 {
        return Minor::default();
    }
    let edge = |r: i32, c: i32| *matrix.at(start + r + (start + c) * n);
    let (a, b, c, d, e, f) = (
        edge(0, 1),
        edge(0, 2),
        edge(0, 3),
        edge(1, 2),
        edge(1, 3),
        edge(2, 3),
    );
    let (i, j, x, y, z, w) = match (
        a.is_zero(),
        b.is_zero(),
        c.is_zero(),
        d.is_zero(),
        e.is_zero(),
        f.is_zero(),
    ) {
        (true, false, false, false, false, false) => (2, 3, -b, e, c, d),
        (false, true, false, false, false, false) => (1, 3, a, f, c, d),
        (false, false, true, false, false, false) => (1, 2, a, f, -b, e),
        (false, false, false, true, false, false) => (0, 3, a, f, -b, e),
        (false, false, false, false, true, false) => (0, 2, a, f, c, d),
        (false, false, false, false, false, true) => (0, 1, -b, e, c, d),
        _ => return Minor::default(),
    };
    if !(a.finite() && b.finite() && c.finite() && d.finite() && e.finite() && f.finite()) {
        return Minor::default();
    }
    if !(x.axial() || y.axial() || z.axial() || w.axial())
        || x.axial() && y.axial() && z.axial() && w.axial()
    {
        return Minor::default();
    }
    let (s, t) = (x * y, z * w);
    if !s.finite()
        || !t.finite()
        || (s + t).max_component() >= s.max_component().min(t.max_component())
        || (!enclosed && !separate(matrix, n, start))
    {
        return Minor::default();
    }
    Minor {
        row: i + start,
        col: j + start,
        range: edge(i, j).isolated_range(x, y, z, w),
        end: 0,
    }
}

#[inline(always)]
pub(super) unsafe fn zero_minors<T: PfScalar>(a: *const T, n: i32) -> [Minor; 2] {
    let head = zero_minor(a, n, 0, false);
    let mut tail = if n > 4 {
        zero_minor(a, n, n - 4, false)
    } else {
        Minor::default()
    };
    if head == Minor::default()
        && tail == Minor::default()
        && n >= 8
        && n & 1 == 0
        && *a.at(n) == T::ONE
        && *a.at(n - 2 + (n - 1) * n) == T::ONE
    {
        tail = middle(a, n);
    }
    [head, tail]
}

/// A unit chain on each side leaves the Pfaffian and the central
/// inverse block unchanged. The first off-band entry of a quartet
/// missing just one edge is at distance two or three on its first row.
#[inline(never)]
unsafe fn middle<T: PfScalar>(a: *const T, n: i32) -> Minor {
    let mut start = 2;
    while start + 6 <= n
        && (*a.at(start + (start + 2) * n)).is_zero()
        && (*a.at(start + (start + 3) * n)).is_zero()
    {
        start += 2;
    }
    if start + 6 > n {
        return Minor::default();
    }
    let candidate = zero_minor(a, n, start, true);
    unit_paths(a, n, start, candidate)
}

// Each path may contact just the nearest end vertex of the quartet.
// Only the two links to those vertices may differ from unit weight.
#[inline(never)]
unsafe fn unit_paths<T: PfScalar>(a: *const T, n: i32, start: i32, candidate: Minor) -> Minor {
    if candidate == Minor::default() {
        return candidate;
    }
    if unit_padding(a, n, start, true) {
        Minor {
            end: start + 4,
            ..candidate
        }
    } else {
        Minor::default()
    }
}

/// Forced unit pairs do not change Pf. Only the inverse needs the
/// weights of the links between pairs to reconstruct the cross block.
#[inline(always)]
unsafe fn unit_padding<T: PfScalar>(a: *const T, n: i32, start: i32, inverse: bool) -> bool {
    let other = plane_cells(n).any(|(k, i, j)| {
        if i >= j || (i >= start && j < start + 4) {
            return false;
        }
        let v = *a.at(k);
        if i + 1 != j {
            !v.is_zero()
        } else if !inverse && i & 1 != 0 {
            !v.finite()
        } else if j == start || j == start + 4 {
            !v.binary_axis()
        } else {
            v != T::ONE
        }
    });
    !sync_or(other)
}

/// An absent edge leaves at most two products in the leading Pfaffian.
/// Certify their cancellation before elimination overwrites the matrix.
#[inline(never)]
pub(in super::super) unsafe fn cancelling_pfaffian<T: PfScalar>(a: *const T, n: i32) -> Option<T> {
    let edge = |i, j| *a.at(i + j * n);
    let (a01, a02, a03) = (edge(0, 1), edge(0, 2), edge(0, 3));
    let (a12, a13, a23) = (edge(1, 2), edge(1, 3), edge(2, 3));
    let (x, y, z, w) = if a01.is_zero() || a23.is_zero() {
        (-a02, a13, a03, a12)
    } else if a02.is_zero() || a13.is_zero() {
        (a01, a23, a03, a12)
    } else if a03.is_zero() || a12.is_zero() {
        (a01, a23, -a02, a13)
    } else {
        return None;
    };
    // Even the factor opposite a zero must be finite.
    if !(a01.finite()
        && a02.finite()
        && a03.finite()
        && a12.finite()
        && a13.finite()
        && a23.finite())
    {
        return None;
    }
    let (u, v) = (x * y, z * w);
    if !u.finite()
        || !v.finite()
        || (u + v).max_component() >= u.max_component().min(v.max_component())
    {
        return None;
    }
    let pf = T::isolated_pair(x, y, z, w)?;
    if n > 4 && !unit_padding(a, n, 0, false) {
        return None;
    }
    let value = T::from_real(pf.re) + T::from_axis(pf.im, true);
    value.finite().then_some(value)
}

/// The forced unit pairs leave Pf unchanged. For a proven overflow,
/// keep the original exact numerator. Forming it via a subnormal pivot
/// and multiplying back by the divisor can lose several low bits.
#[inline(never)]
pub(super) unsafe fn overflow_pf<T: PfScalar>(a: *const T, n: i32, chain: Minor) -> Option<T> {
    if chain.end == 0 || chain.range == IsolatedRange::Singular {
        return None;
    }
    let start = chain.end - 4;
    let link = |j: i32| {
        if j > 0 && j < n {
            (*a.at(j - 1 + j * n)).max_component()
        } else {
            0.
        }
    };
    let (left, right) = (link(start), link(chain.end));
    let local = chain.range == IsolatedRange::Overflow;
    if !local && left <= 1. && right <= 1. {
        return None;
    }
    let edge = |i: i32, j: i32| *a.at(start + i + (start + j) * n);
    // Opposite edges have local index sums (1,5), (2,4) or (3,3).
    let pf = match chain.row + chain.col - 2 * start {
        1 | 5 => T::isolated_pair(-edge(0, 2), edge(1, 3), edge(0, 3), edge(1, 2)),
        2 | 4 => T::isolated_pair(edge(0, 1), edge(2, 3), edge(0, 3), edge(1, 2)),
        _ => T::isolated_pair(edge(0, 1), edge(2, 3), -edge(0, 2), edge(1, 3)),
    }?;
    if !local {
        // A single link multiplies row 0 or column 3. Crossing both
        // multiplies the (0,3) entry by their product. Check the exact
        // numerator first: a rounded FP32 pivot can hide the overflow.
        let over = |v: T, l: f64, r: f64| {
            let q = v.wide() / pf;
            // Apply the two binary scales separately. Their product
            // can overflow even when the corresponding entry is zero.
            !T::from_real(q.max_component() * l * r).finite()
        };
        if !(left > 1. && (over(edge(1, 3), left, 1.) || over(edge(2, 3), left, 1.))
            || right > 1. && (over(edge(0, 1), right, 1.) || over(edge(0, 2), right, 1.))
            || over(edge(1, 2), left.max(1.), right.max(1.)))
        {
            return None;
        }
    }
    let value = T::from_real(pf.re) + T::from_axis(pf.im, true);
    (value.finite() && !value.is_zero()).then_some(value)
}

/// Cut the unit paths to avoid losing a small link in intermediate
/// products. Leave singular planes in their original order for INFO.
#[inline(always)]
pub(super) unsafe fn detach<T: PfScalar>(a: *mut T, n: i32, chain: Minor) -> [T; 2] {
    if chain.end == 0 || chain.range == IsolatedRange::Singular {
        return [T::ZERO; 2];
    }
    let edge = |j| a.at(j - 1 + j * n);
    let cuts = [chain.end - 4, chain.end];
    let links = cuts.map(|j| if j > 0 && j < n { *edge(j) } else { T::ZERO });
    sync();
    if tid() == 0 {
        for j in cuts {
            if j > 0 && j < n {
                *edge(j) = T::ZERO;
            }
        }
    }
    sync();
    links
}

/// AB = I gives B[i,j] = link B[start,j] on even rows of the
/// prefix. Apply the same identity in reverse order for the suffix.
#[inline(never)]
pub(super) unsafe fn reconnect<T: PfScalar>(out: *mut T, n: i32, end: i32, links: [T; 2]) -> bool {
    // Apply the larger scale first so rounding at a small link
    // cannot discard a representable term between the two paths.
    let right_first = links[1].max_component() > links[0].max_component();
    for right in [right_first, !right_first] {
        let (start, link) = if right {
            (n - end, links[1])
        } else {
            (end - 4, links[0])
        };
        if start == 0 || link.is_zero() {
            continue;
        }
        let at = |index| out.at(if right { n * n - 1 - index } else { index });
        let mut bad = false;
        for (index, i, j) in plane_cells(n) {
            if i < start && i & 1 == 0 && j >= start {
                // The exact diagonal at the attachment is zero by skew symmetry.
                let v = if j == start {
                    T::ZERO
                } else {
                    link * *at(start + j * n)
                };
                *at(index) = v;
                *at(j + i * n) = -v;
                bad |= !v.finite();
            }
        }
        if sync_or(bad) {
            return false;
        }
    }
    true
}

/// Isolate unit paths at either end. Leave singular head quartets in
/// the original descending solve. A non-unit binary prefix still needs
/// reflection to eliminate its free end before touching the quartet.
#[inline(never)]
pub(super) unsafe fn paths<T: PfScalar>(a: *const T, n: i32, [head, tail]: [Minor; 2]) -> Minor {
    if n > 4
        && tail == Minor::default()
        && head != Minor::default()
        && head.range != IsolatedRange::Singular
    {
        return unit_paths(a, n, 0, head);
    }
    if tail.end != 0 {
        return tail;
    }
    if tail.row == tail.col || (*a.at(n - 5 + (n - 4) * n)).is_zero() {
        return Minor::default();
    }
    let other = plane_cells(n).any(|(index, i, j)| {
        if i >= j || j > n - 4 {
            return false;
        }
        let v = *a.at(index);
        if i + 1 == j {
            !v.binary_axis()
        } else {
            !v.is_zero()
        }
    });
    if sync_or(other) {
        Minor::default()
    } else if (1..n - 4).all(|j| *a.at(j - 1 + j * n) == T::ONE) {
        Minor { end: n, ..tail }
    } else {
        tail
    }
}

/// A paired pivot has consumed the last vertex and its partner in
/// the quartet. Follow the other two vertices through the original
/// swaps. At an odd column the fourth quartet vertex has no remaining
/// partner. The third vertex needs the bridge and the opposite edge.
#[inline(never)]
pub(super) unsafe fn singular_column(piv: *const i32, n: i32, chain: Minor) -> i32 {
    let n = if chain.end == 0 { n } else { chain.end };
    let start = n - 4;
    let first = *piv.at(n - 2);
    let mut x = start;
    let mut y = start + 1;
    for k in (0..=start + 1).rev() {
        let p = *piv.at(k);
        let swap = |v| {
            if v == k {
                p
            } else if v == p {
                k
            } else {
                v
            }
        };
        x = swap(x);
        y = swap(y);
    }
    let third = x.max(y);
    let fourth = x.min(y);
    if third & 1 != 0 {
        let r = if x > y { start } else { start + 1 };
        let bridge = if first == start {
            // The missing edge is opposite the cofactor stored in chain.
            chain.row != start || chain.col != r + 1
        } else {
            r == start
        };
        if !bridge {
            return third;
        }
    }
    if fourth & 1 != 0 {
        fourth
    } else {
        1
    }
}

/// Clear only proven zeros, after undoing any permutation or reflection.
#[inline(always)]
pub(super) unsafe fn clear_minors<T: PfScalar>(out: *mut T, n: i32, minors: [Minor; 2]) {
    if minors != [Minor::default(); 2] {
        sync();
        if tid() == 0 {
            for Minor { row: i, col: j, .. } in minors {
                if i != j {
                    *out.at(i + j * n) = T::ZERO;
                    *out.at(j + i * n) = T::ZERO;
                }
            }
        }
        sync();
    }
}

/// Descending elimination on a tridiagonal tail has no rank-two
/// contributions. Its pivot column is zero except at the pivot itself.
/// For binary edges leave the powers of two on the tridiagonal solve,
/// where the scaled numerator is available. Reversing or balancing here
/// can move a tiny bridge into a nonzero update of the quartet.
#[inline(never)]
pub(super) unsafe fn binary_tail<T: PfScalar>(a: *const T, n: i32) -> bool {
    if !quartet::<T, false>(a, n, 0, false) {
        return false;
    }
    let risk = plane_cells(n).any(|(index, i, j)| {
        if i >= j {
            return false;
        }
        let v = *a.at(index);
        if j < 4 {
            panel::extreme(v)
        } else {
            !v.is_zero() && (i + 1 != j || !v.binary_axis())
        }
    });
    !sync_or(risk)
}

impl<T: PfScalar> Plane<T> {
    /// -J A J preserves the Pfaffian. Only strict upper entries of the
    /// input are available. Keep them in OUT until INFO has been established.
    pub(super) unsafe fn reflect_upper(self, save: bool) {
        let Self { a, out, n, .. } = self;
        if save {
            for (i, r, c) in plane_cells(n) {
                if r < c {
                    *out.at(i) = *a.at(i);
                }
            }
            sync();
        }
        for (i, r, c) in plane_cells(n) {
            if r < c {
                *a.at(i) = *out.at(if save { n - 1 - c + (n - 1 - r) * n } else { i });
            }
        }
        sync();
    }
}

/// Reuse the batch arithmetic in the two resident matrices. Neither the
/// caller's old inverse nor the resident site's array is available as scratch.
#[inline(never)]
pub(in super::super) unsafe fn sensitive_inverse<T: ResidentScalar>(
    a: *mut T,
    w: *mut T,
    n: i32,
    vec: *mut T,
) -> Option<(T, bool)> {
    // On a single quartet the reflected head is the reflected tail below.
    let candidate = |start, reflected| sensitive::<T, true>(a, n, start, reflected);
    let forward = candidate(0, false) || (n > 4 && candidate(0, true));
    let minors = zero_minors(a, n);
    let chain = paths(a, n, minors);
    if chain.range == IsolatedRange::Singular {
        return Some((T::ZERO, false));
    }
    if let Some(pf) = overflow_pf(a, n, chain) {
        return Some((pf, false));
    }
    let reflected =
        chain.end == 0 && !forward && (candidate(n - 4, true) || chain != Minor::default());
    if !forward && !reflected && minors == [Minor::default(); 2] {
        return None;
    }
    let links = detach(a, n, chain);
    let (pf, valid) = upper_inverse(a, w, n, vec, reflected);
    let valid = valid
        && minors[0].range != IsolatedRange::Overflow
        && minors[1].range != IsolatedRange::Overflow;
    if valid {
        clear_minors(a, n, minors);
        if chain.end != 0 && !reconnect(a, n, chain.end, links) {
            return Some((pf, false));
        }
    }
    Some((pf, valid))
}

#[inline(never)]
unsafe fn upper_inverse<T: ResidentScalar>(
    a: *mut T,
    w: *mut T,
    n: i32,
    vec: *mut T,
    reflected: bool,
) -> (T, bool) {
    if reflected {
        // Finish the screen on every warp before reversing its input.
        sync();
        panel::reverse(a, n);
    }
    // The first vector holds the Pfaffian then the tridiagonal. The
    // second fits two n-word permutations, even for a real scalar.
    let idx = vec.at(n).cast::<i32>();
    let piv = idx.at(n);
    for i in block_range(0, n) {
        *piv.at(i) = i;
    }
    sync();
    let s = Scratch {
        vt: vec,
        idx,
        piv,
        scores: null_mut(),
        rows: null_mut(),
    };
    let plane = Plane {
        a,
        w,
        n,
        out: null_mut(),
        pf: vec,
        status: null_mut(),
    };
    let info = plane.factor_with::<Generic<true>>(s, |col, size| {
        let selected = resident_block_argmax(col, 0, size);
        if tid() == 0 && selected >= 0 {
            *piv.at(size - 1) = selected;
        }
        // Unlike a zero column (-1), a nonfinite component (-2)
        // rules out any further paired-divisor checks.
        (selected != -2).then_some(selected)
    });
    if info < 0 {
        return (T::NAN, false);
    }
    if tid() == 0 {
        plane.factor_status::<false>(piv, info, false, idx);
    }
    sync();
    let pf = *vec;
    sync();
    if pf.is_zero() || !pf.finite() {
        return (pf, false);
    }
    plane.triangular_inverse(vec);
    // A finite solution can need a scaled intermediate, e.g. (g/h)/g
    // for g=2^350 and h=2^-900. Use the batch retry's overflow check
    // during this solve, before reusing the lower triangle of M.
    plane.solve::<true>(vec);
    if tid() == 0 {
        plane.compose(s);
    }
    sync();

    // M is upper triangular. Its unused lower triangle holds the skew
    // projection of Mᵀ C until every column of C has had its last read.
    let mut bad = false;
    for (i, r, c) in plane_cells(n) {
        if r >= c {
            let x = plane.inverse_entry(r, c);
            bad |= !x.finite();
            if r != c {
                let y = plane.inverse_entry(c, r);
                bad |= !y.finite();
                *w.at(i) = y.skew_inverse(x);
            }
        }
    }
    if sync_or(bad) {
        return (pf, false);
    }
    for (i, r, c) in plane_cells(n) {
        let row = *idx.at(r);
        let col = *idx.at(c);
        *a.at(i) = if row > col {
            *w.at(row + col * n)
        } else if row < col {
            -*w.at(col + row * n)
        } else {
            T::ZERO
        };
    }
    sync();
    if reflected {
        panel::reverse(a, n);
    }
    (pf, true)
}
