//! Some flanked pivots have a second path around them. Even a unit
//! chord can erase a normal inverse entry by cancellation. Certify
//! deletion minors from the alternating edge products of that path
//! while the original triangle is available (#1515).
use super::*;

/// Product of odd edges divided by the product of even edges before
/// this vertex, written as 2^exp i^phase. Number edges starting at 0.
#[repr(C)]
#[derive(Clone, Copy)]
struct Prefix {
    exp: i32,
    phase: i16,
    row: i16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Path {
    g: f64,
    h: f64,
    chord: f64,
    pivot: i32,
    pivot_phase: i32,
    pf_exp: i32,
    pf_phase: i32,
    i: i16,
    j: i16,
    left: i16,
    right: i16,
    g_phase: i32,
    h_phase: i32,
    chord_phase: i32,
    cross: i32,
}

const _: () = assert!(core::mem::size_of::<Path>() == 64 && core::mem::size_of::<Prefix>() == 8);

fn significand_bits(x: f64) -> i32 {
    // split normalizes subnormals and exposes the implicit high bit.
    53 - min(52, product::split(x).0.to_bits().trailing_zeros() as i32)
}
fn exponent<T: PfScalar>(x: T) -> Option<i32> {
    let (m, e) = product::split(x.max_component());
    (x.finite() && x.axial() && m == 0.5).then_some(e - 1)
}

/// The physical ordering is a permutation of [i,j,p,...,k].
/// For even n its sign is (-1) to the number of disjoint cycles.
/// Reuse the discarded plan mask only after validating the path.
unsafe fn orientation(n: i32, i: i32, j: i32, rows: *const Prefix) -> i32 {
    let seen = tags().low;
    for w in 0..(n + 31) / 32 {
        *seen.at(w) = 0;
    }
    let mut phase = 0;
    for r in 0..n {
        if !contains(seen, r) {
            phase ^= 2;
            let mut row = r;
            while !contains(seen, row) {
                *seen.at(row >> 5) |= 1 << (row & 31);
                row = match row {
                    0 => i,
                    1 => j,
                    _ => i32::from(rows.at(row - 2).read().row),
                };
            }
        }
    }
    phase
}

impl<T: PfScalar> Matrix<T> {
    /// For pivot P at i,j and the remaining path p,..,k let E,O
    /// denote its even and odd edge products, and q=O/E. Then the
    /// Pfaffian in this order is P E (1 + (C ± G H/P) q), with C the
    /// chord and G,H the two edges to the pivot. The cross term is
    /// absent if G,H touch the same pivot vertex.
    #[inline(never)]
    unsafe fn exterior(self, dst: *mut u8) -> Option<()> {
        let n = self.n;
        let indices = tags().low;
        let (i, j, p, k) = (*indices, *indices.at(1), *indices.at(2), *indices.at(3));
        let at = |x: i32, y: i32| {
            let z = self.edge(x, y);
            if x > y {
                -z
            } else {
                z
            }
        };
        let axis = |r| match (at(i, r) == T::ZERO, at(j, r) == T::ZERO) {
            (false, true) => Some(i),
            (true, false) => Some(j),
            _ => None,
        };
        let (l, r) = (axis(p)?, axis(k)?);
        for v in 0..n {
            if v != i && v != j && v != p && v != k && (at(i, v) != T::ZERO || at(j, v) != T::ZERO)
            {
                return None;
            }
        }
        let (pivot, g, h, c) = (at(i, j), at(l, p), at(r, k), at(p, k));
        if !g.finite() || !h.finite() || !c.finite() || !g.axial() || !h.axial() || !c.axial() {
            return None;
        }
        let e = exponent(pivot)?;
        let rows = dst.cast::<Path>().at(1).cast::<Prefix>();
        let (mut exp, mut phase) = (0i32, 0i32);
        let (mut pf_exp, mut pf_phase) = (e, pivot.quarter_turns());
        let (mut prev, mut row) = (k, p);
        for t in 0..n - 2 {
            // Scratch planes are T-aligned and even orders keep every
            // plane stride a multiple of 16 bytes. Avoid unaligned byte
            // stores of converted f32 values, which ptxas can corrupt.
            rows.at(t).write(Prefix {
                exp,
                phase: (phase & 3) as i16,
                row: row as i16,
            });
            let mut next = -1;
            for v in 0..n {
                if v != row
                    && v != prev
                    && v != i
                    && v != j
                    && !(row == k && v == p)
                    && at(row, v) != T::ZERO
                {
                    if next >= 0 {
                        return None;
                    }
                    next = v;
                }
            }
            if t == n - 3 {
                if row != k || next >= 0 {
                    return None;
                }
            } else {
                if row == k || next < 0 {
                    return None;
                }
                let w = at(row, next);
                let sign = if t & 1 == 0 { -1 } else { 1 };
                let shift = exponent(w)?;
                if t & 1 == 0 {
                    pf_exp += shift;
                    pf_phase += w.quarter_turns();
                }
                exp += sign * shift;
                phase += sign * w.quarter_turns();
                (prev, row) = (row, next);
            }
        }
        // Keep 1+a=1+C q in [1/2,2] and bound b=±G H q/P. An inverse
        // numerator is a component times a binary shift, optionally
        // corrected by (1+b/a). Keep b/a small enough to matter only
        // at a tie, and below |a|/4 even when a itself underflows.
        let p = if T::Real::MAX_EXPONENT == f64::MAX_EXP {
            53
        } else {
            24
        };
        let cross = product::split(g.max_component()).1 + product::split(h.max_component()).1 - e;
        let cross_phase = g.quarter_turns() + h.quarter_turns() - pivot.quarter_turns()
            + 2 * i32::from(l == i)
            + phase;
        let sign = if l == r {
            0
        } else {
            match cross_phase & 3 {
                0 => 1,
                2 => -1,
                _ => return None,
            }
        };
        if c != T::ZERO {
            let lower = product::split(c.max_component()).1 - 1;
            let correction = ldexp(c.max_component(), exp);
            let a = match (c.quarter_turns() + phase) & 3 {
                0 => correction,
                2 => -correction,
                _ => return None,
            };
            if !(-0.5..=1.).contains(&a)
                || (l != r && cross - lower > min(lower + exp - 2, -3 * p - 6))
            {
                return None;
            }
        } else if l != r {
            // With no chord the inverse can contain the unrounded product
            // G H. Its significant width bounds the smallest gap to a tie.
            let bits = significand_bits(g.max_component()) + significand_bits(h.max_component());
            if cross + exp > -max(p, bits) - 3 {
                return None;
            }
        }
        pf_phase = (pf_phase + orientation(n, i, j, rows)) & 3;
        // Path is 8-byte aligned in the descriptor scratch.
        dst.cast::<Path>().write(Path {
            g: g.max_component(),
            h: h.max_component(),
            chord: c.max_component(),
            pivot: e,
            pivot_phase: pivot.quarter_turns(),
            pf_exp,
            pf_phase,
            i: i as i16,
            j: j as i16,
            left: (if l == i { j } else { i }) as i16,
            right: (if r == i { j } else { i }) as i16,
            g_phase: g.quarter_turns() - pivot.quarter_turns() + 2 * i32::from(l == j),
            h_phase: h.quarter_turns() - pivot.quarter_turns() + 2 * i32::from(r == i),
            chord_phase: c.quarter_turns(),
            cross: sign,
        });
        Some(())
    }
}

/// The descriptor and n-2 prefixes need 8n+48 bytes. The batch has
/// W (at least 4n² bytes). The resident has two vectors of doubles or
/// complex doubles (at least 16n bytes). Both suffice for n >= 6.
#[inline(never)]
pub(in super::super) unsafe fn capture<T: PfScalar>(a: *const T, n: i32, dst: *mut u8) -> bool {
    (6..=1024).contains(&n)
        && n & 1 == 0
        && sync_or(tid() == 0 && Matrix { a, n }.exterior(dst).is_some())
}

/// Real and complex paths in the same precision must round the same
/// scalar quotient. Apply the axial phase only after that decision.
#[inline(always)]
fn rounded<T: PfScalar>(x: f64, exp: i32, phase: i32, a: f64, tie: i32) -> T {
    let v = magnitude::<T::Real>(x, exp, a, tie);
    T::from_axis(if phase & 2 != 0 { -v } else { v }, phase & 1 != 0)
}

/// For subnormals compare the scaled numerator directly with h(1+a)
/// at the adjacent half-integer h. Near a tie u-h is exact (Sterbenz)
/// and the FMA retains the sign. If |a|<2^(-p-2), the only close
/// case is u=h. Otherwise a has at most 2p+1 fractional bits and
/// h<2^(p-1), so a nonzero relative gap exceeds 2^(-3p-4). The
/// smaller cross term only needs its sign on an exact tie.
#[inline(never)]
fn magnitude<R: PfReal>(x: f64, exp: i32, a: f64, tie: i32) -> f64 {
    let (least, limit) = if R::MAX_EXPONENT == f64::MAX_EXP {
        (-1074, 1u64 << 52)
    } else {
        (-149, 1u64 << 23)
    };
    let (frac, shift) = product::split(x);
    let d = 1. + a;
    let quotient = frac / d;
    let refined = quotient + fma(-quotient, a, frac - quotient) / d;
    let mut v = ldexp(refined, shift + exp);
    if v <= R::MIN_NORMAL.into() && (a != 0. || tie != 0) {
        let u = ldexp(x, exp - least);
        let base = min(ldexp(refined, shift + exp - least) as u64, limit - 1);
        let h = base as f64 + 0.5;
        // Because 1+a is in [1/2, 2], u outside [h/2, 2h] settles
        // the sign. Inside that interval Sterbenz's lemma makes u-h
        // exact. Compare twice the gap so 2h is an exact odd integer
        // at least one. This keeps the sign even at u=h=1/2 with a
        // minimum subnormal correction, without a separate tie path.
        let rem = if u < h * 0.5 || u > h * 2. {
            u - h
        } else {
            fma(-2. * h, a, 2. * (u - h))
        };
        let up = rem > 0. || (rem == 0. && (tie > 0 || (tie == 0 && base & 1 != 0)));
        v = ldexp((base + u64::from(up)) as f64, least);
    }
    v
}

/// Deleting an odd exterior vertex with one pivot vertex forces G.
/// An even vertex forces H. Deleting two exterior vertices of opposite
/// parity leaves alternating products on the intervening subpath.
#[inline(never)]
pub(in super::super) unsafe fn solve<T: PfScalar>(
    out: *mut T,
    n: i32,
    src: *const u8,
    trial: Option<T>,
) -> Option<T> {
    let d = src.cast::<Path>().read();
    let rows = src.cast::<Path>().at(1).cast::<Prefix>();
    let full = rows.at(n - 3).read();
    let sign = if (i32::from(full.phase) + d.chord_phase) & 2 == 0 {
        1
    } else {
        -1
    };
    let correction = f64::from(sign) * ldexp(d.chord, full.exp);
    // The leading product is an integer power of two. The normal
    // Pfaffian therefore needs at most the rounding of one addition
    // and of the final conversion. The omitted cross term is smaller
    // than one eighth of a rounding unit by construction.
    let scale = 1. + correction;
    let value = ldexp(scale, d.pf_exp);
    let pf = T::from_axis(
        if d.pf_phase & 2 != 0 { -value } else { value },
        d.pf_phase & 1 != 0,
    );
    if !pf.finite() || pf.max_component() < T::Real::MIN_NORMAL.into() {
        return None;
    }
    if let Some(trial) = trial {
        // A BackFlow trial has already determined acceptance. Only
        // restore its inverse when its Pfaffian agrees to roundoff.
        let eps = if T::Real::MAX_EXPONENT == f64::MAX_EXP {
            f64::EPSILON
        } else {
            f64::from(f32::EPSILON)
        };
        if !trial.finite()
            || !trial.axial()
            || trial.quarter_turns() != d.pf_phase
            || (ldexp(trial.max_component(), -d.pf_exp) - scale).abs() > 2. * eps * scale
        {
            return None;
        }
    }
    // At u=h(1+a), u/(1+a+b) moves opposite to b. With numerator
    // u(1+b/a) instead, the sign is that of b/a. If a underflows,
    // its sign alone determines both directions.
    let direct = if d.chord != 0. && correction == 0. {
        -sign
    } else {
        -d.cross
    };
    let chord = if correction == 0. {
        -sign
    } else {
        sign * d.cross
    };
    let mut bad = false;
    let mut put = |i: i32, j: i32, y: T| {
        bad |= !y.finite();
        *out.at(i + j * n) = y;
        *out.at(j + i * n) = -y;
    };
    let (first, last) = (i32::from(d.i), i32::from(d.j));
    if tid() == 0 {
        put(first, first, T::ZERO);
        put(last, last, T::ZERO);
        // -(1+a)/(P(1+a+b)) rounds to -1/P by the bound on b.
        put(first, last, rounded(1., -d.pivot, 2 - d.pivot_phase, 0., 0));
    }
    for r in block_range(0, n - 2) {
        let a = rows.at(r).read();
        let i = i32::from(a.row);
        put(i, i, T::ZERO);
        let (active, x, e, t) = if r & 1 != 0 {
            (d.left, d.g, a.exp - d.pivot, i32::from(a.phase) + d.g_phase)
        } else {
            (
                d.right,
                d.h,
                full.exp - a.exp - d.pivot,
                i32::from(full.phase - a.phase) + d.h_phase,
            )
        };
        put(i32::from(d.i + d.j - active), i, T::ZERO);
        put(i32::from(active), i, rounded(x, e, t, correction, direct));
    }
    for (_, r, c) in plane_cells(n - 2) {
        if r >= c {
            continue;
        }
        let a = rows.at(r).read();
        let i = i32::from(a.row);
        let b = rows.at(c).read();
        let j = i32::from(b.row);
        let exp = b.exp - a.exp;
        let phase = i32::from(b.phase - a.phase);
        let value = if (r ^ c) & 1 == 0 {
            T::ZERO
        } else if r & 1 == 0 {
            rounded(1., exp, phase + 2, correction, direct)
        } else if d.chord != 0. {
            rounded(
                d.chord,
                full.exp - exp,
                i32::from(full.phase) - phase + d.chord_phase + 2,
                correction,
                chord,
            )
        } else if d.cross == 0 {
            T::ZERO
        } else {
            // No chord. The unrounded product G H/P can be below
            // range before the exterior edges amplify this minor.
            let (g, eg) = product::split(d.g);
            let (h, eh) = product::split(d.h);
            let x = g * h;
            let error = fma(g, h, -x);
            let tie = if error == 0. {
                direct
            } else if error > 0. {
                1
            } else {
                -1
            };
            rounded(
                x,
                eg + eh - d.pivot + full.exp - exp,
                2 * i32::from(d.cross > 0) - phase,
                0.,
                tie,
            )
        };
        put(i, j, value);
    }
    (!sync_or(bad)).then_some(pf)
}
