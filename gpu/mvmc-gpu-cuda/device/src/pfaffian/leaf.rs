//! A cancelling four-cycle with or without a forced pair (#1444, #1521).
//! A link can leave a nonzero cofactor, although no perfect matching
//! contains that link. Restoring its rounded residual through another
//! pivot can turn the independent, singular cycle into a false success.

use super::*;

/// Read only the strict upper triangle. For a trial, out is null and
/// only the Pfaffian is requested. A failed proof leaves both buffers
/// intact for the usual factorization.
#[inline(always)]
pub(super) unsafe fn solve<T: PfScalar>(a: *const T, out: *mut T, n: i32) -> Option<(T, i32)> {
    if T::Real::MAX_EXPONENT != f64::MAX_EXP {
        return None;
    }
    // A dense quartet has three products, outside the two-term proof.
    if n == 4 && (1..4).any(|j| (0..j).any(|i| (*a.at(i + j * 4)).is_zero())) {
        return four(a, out);
    }
    // No vertex of this graph has more than three neighbors. Four
    // nonzero edges already exclude the common dense case.
    if n == 6 && (1..5).any(|j| (*a.at(j * 6)).is_zero()) {
        six(a, out)
    } else {
        None
    }
}

/// For axial edges the two cancelling products lie on the same axis.
/// Each cofactor quotient therefore needs just one real division,
/// without a rounded intermediate pivot. Trials only need the proof.
#[inline(never)]
unsafe fn four<T: PfScalar>(a: *const T, out: *mut T) -> Option<(T, i32)> {
    if !out.is_null() && !(1..4).all(|j| (0..j).all(|i| (*a.at(i + j * 4)).axial())) {
        return None;
    }
    let pf = batched::cancelling_pfaffian(a, 4)?;
    if out.is_null() {
        return Some((pf, 0));
    }
    // Two nonzero matchings imply degree >= 2 at every vertex.
    // Neither of the first two descending columns can be empty.
    if pf.is_zero() {
        return Some((pf, 1));
    }
    let mut bad = false;
    for (idx, i, j) in plane_cells(4) {
        if i == j {
            *out.at(idx) = T::ZERO;
        } else if i < j {
            // Complementary pair r < c. B_ij = (-1)^(i+j) A_rc / Pf.
            let others = 0b1111i32 ^ (1 << i) ^ (1 << j);
            let r = others.trailing_zeros() as i32;
            let c = 31 - others.leading_zeros() as i32;
            let q = *a.at(r + 4 * c) / pf;
            let v = if (i + j) & 1 == 0 { q } else { -q };
            bad |= !v.finite();
            *out.at(idx) = v;
            *out.at(j + i * 4) = -v;
        }
    }
    Some((pf, if sync_or(bad) { -1 } else { 0 }))
}

#[inline(always)]
fn shift(x: Complex, e: i32) -> Complex {
    rc(ldexp(x.re, e), ldexp(x.im, e))
}

fn scaled(z: Complex, exponent: i32) -> Option<Complex> {
    let v = shift(z, -exponent);
    (shift(v, exponent) == z).then_some(v)
}

/// Round v * 2^exp / d once. Splitting the shift keeps both operands
/// normal whenever a nonzero finite result is possible (1/4 <= |d| <= 2).
/// Rounding the quotient first could create a false subnormal midpoint.
#[inline(never)]
fn ratio(v: f64, d: f64, exp: i32) -> f64 {
    if v == 0. {
        return 0.;
    }
    let (f, e) = product::split(v);
    let shift = exp + e;
    let half = shift / 2;
    ldexp(f, half) / ldexp(d, half - shift)
}

/// Divide by the normalized, rotated determinant. For a complex divisor,
/// Smith division can erase a small component before the final shift.
/// Use the dot product directly when both it and |d|² are certified exact.
#[inline(never)]
fn link(z: Complex, d: Complex, exp: i32) -> Option<Complex> {
    if d.axial() {
        let (z, divisor) = if d.im == 0. {
            (z, d.re)
        } else {
            (rc(z.im, -z.re), d.im)
        };
        return Some(rc(ratio(z.re, divisor, exp), ratio(z.im, divisor, exp)));
    }
    let ze = product::split(z.max_component()).1;
    let z = scaled(z, ze)?;
    let exp = exp + ze;
    let mut value = shift(z / d, exp);
    if let Some(norm) = tiny::exact_dot(d, d) {
        if let Some(re) = tiny::exact_dot(z, d) {
            value.re = ratio(re, norm, exp);
        }
        if let Some(im) = tiny::exact_dot(rc(z.im, -z.re), d) {
            value.im = ratio(im, norm, exp);
        }
    }
    Some(value)
}

/// Descending SKTF2 reads the first two pivot columns before updating
/// them. If the second column is empty, INFO is 4. Otherwise, after
/// removing the first pair, a remaining edge is a complementary 4x4
/// Pfaffian divided by the pivot. At rank four these minors factor
/// into the two null vectors of the bipartite matrix. On the side of
/// vertex 5, at most one null coordinate is zero. If it belongs to the
/// unselected vertex, column 3 vanishes. If it belongs to 5, the next
/// update instead makes column 2 vanish. Otherwise INFO is 1.
fn singular_column(edge: impl Fn(i32, i32) -> Complex, missing: i32) -> Option<i32> {
    let pivot = |column, swap| {
        let mut best = 0.;
        let mut found = None;
        for i in 0..column {
            let j = if i == swap { column } else { i };
            let score = edge(j, swap).score();
            if score > best {
                best = score;
                found = Some(j);
            }
        }
        found
    };
    let first = pivot(5, 5)?;
    Some(match pivot(4, first) {
        None => 4,
        Some(_) if missing == 5 => 2,
        Some(second) if missing >= 0 && missing != second => 3,
        _ => 1,
    })
}

#[inline(never)]
unsafe fn six<T: PfScalar>(a: *const T, out: *mut T) -> Option<(T, i32)> {
    let edge = |i: i32, j: i32| {
        let x = (*a.at(min(i, j) + 6 * max(i, j))).wide();
        if i < j {
            x
        } else {
            -x
        }
    };
    let neighbors = |i| {
        let mut mask = 0i32;
        for j in 0..6 {
            if i != j && !edge(i, j).is_zero() {
                mask |= 1 << j;
            }
        }
        mask
    };
    let leaf = (0..6).find(|&i| neighbors(i).count_ones() == 1)?;
    let hub = neighbors(leaf).trailing_zeros() as i32;
    let cycle = 0b11_1111i32 ^ (1 << leaf) ^ (1 << hub);
    let cols = neighbors(cycle.trailing_zeros() as i32) & cycle;
    if cols.count_ones() != 2 {
        return None;
    }
    // The hub can connect to either side of the cycle, but not both.
    // Each of these disjoint masks holds exactly two vertices.
    let rows = cycle ^ cols;
    let links = neighbors(hub) & cycle;
    let (rows, cols) = if links & cols == 0 {
        (rows, cols)
    } else {
        (cols, rows)
    };
    let pair = |mask: i32| {
        (
            mask.trailing_zeros() as i32,
            31 - mask.leading_zeros() as i32,
        )
    };
    let ((r, s), (u, v)) = (pair(rows), pair(cols));
    if links & cols != 0
        || neighbors(r) & cycle != cols
        || neighbors(s) & cycle != cols
        || !edge(u, v).is_zero()
    {
        return None;
    }

    // In [leaf,r,s,hub,u,v] order A = [0 M; -Mᵀ 0], where
    // M = [q 0 0; g a x; h b p]. Hence Pf = -q (ap - bx).
    let (q, g, h) = (edge(leaf, hub), edge(r, hub), edge(s, hub));
    let (a, b, x, p) = (edge(r, u), edge(s, u), edge(r, v), edge(s, v));
    if !q.binary_axis() || !g.finite() || !h.finite() {
        return None;
    }
    let d = tiny::exact_pair(a, p, -b, x)?;
    if d.max_component() >= (a * p).max_component().min((b * x).max_component()) {
        return None;
    }
    // Move the leaf and hub to the front, then count inversions between
    // the two sorted pairs. Passing both rows over the hub has even sign.
    let swaps = leaf + hub - i32::from(leaf < hub)
        + i32::from(r > u)
        + i32::from(r > v)
        + i32::from(s > u)
        + i32::from(s > v);
    let narrow = |z: Complex| T::from_real(z.re) + T::from_axis(z.im, true);
    let pf = if swaps & 1 == 0 { -q * d } else { q * d };
    if !pf.finite() || (pf.is_zero() && !d.is_zero()) {
        return None;
    }
    if out.is_null() {
        return Some((narrow(pf), 0));
    }

    // Normalize the two links together before taking the other two
    // minors. Require an exact round trip even for a subnormal link.
    let e = product::split(g.max_component().max(h.max_component())).1;
    let (g, h) = (scaled(g, e)?, scaled(h, e)?);
    let m = tiny::exact_pair(x, h, -g, p)?;
    if d.is_zero() {
        // The right null vector of M vanishes at the hub. On the left
        // only the leaf component can vanish, precisely when m = 0.
        let missing = if (1 << 5) & rows == 0 && leaf != 5 {
            hub
        } else if m.is_zero() {
            leaf
        } else {
            -1
        };
        return Some((T::ZERO, singular_column(edge, missing)?));
    }
    let t = tiny::exact_pair(b, g, -a, h)?;
    let qe = product::split(q.max_component()).1 - 1;
    // q is a signed or imaginary power of two. Absorb its phase
    // into the normalized determinant and carry its exponent separately.
    let de = product::split(d.max_component()).1;
    let denom = scaled(d, de)? * shift(q, -qe);
    let exp = e - de - qe;
    let (m, t) = (link(m, denom, exp)?, link(t, denom, exp)?);
    // The lower left block is M^-1. Prove that all seven entries are
    // representable before publishing anything to the caller.
    let (qq, pp, xx, bb, aa) = (Complex::ONE / q, p / d, -x / d, -b / d, a / d);
    if !(qq.finite()
        && pp.finite()
        && xx.finite()
        && bb.finite()
        && aa.finite()
        && m.finite()
        && t.finite())
    {
        return None;
    }
    for i in block_range(0, 36) {
        *out.at(i) = T::ZERO;
    }
    sync();
    if tid() == 0 {
        let put = |i, j, z| {
            let v = narrow(z);
            *out.at(i + j * 6) = v;
            *out.at(j + i * 6) = -v;
        };
        put(hub, leaf, qq);
        put(u, leaf, m);
        put(v, leaf, t);
        put(u, r, pp);
        put(u, s, xx);
        put(v, r, bb);
        put(v, s, aa);
    }
    sync();
    Some((narrow(pf), 0))
}
