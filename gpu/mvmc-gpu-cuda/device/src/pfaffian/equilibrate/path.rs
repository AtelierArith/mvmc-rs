//! Order a flanked pivot when deleting its outer endpoint leaves a path.
//! Both operations below are congruences with determinant one. In particular
//! a row permutation must not change the sign of the reported Pfaffian.

use super::*;

// The row masks use at most six words apiece for the sizes accepted here.
// Each remaining 24-word tail stores 96 one-byte physical row labels.
// The resident pivot reduction touches only the start of the seed mask.
const HALF: i32 = 96;
const _: () = assert!(2 * HALF <= 256 && (2 * HALF + 31) / 32 + HALF / 4 <= WORDS);

// Ordinary plans use -1, 0 and 1 for the two orientations and no preference.
// A mapped plan adds the parity of its permutation to this value.
const MAPPED: i32 = 2;

/// A lift of 2d on k, d on p, and -d on both pivot rows and the
/// terminal leaf increases the two ratios at k by 3d. The leaf edge
/// grows by d. Keep it and even the combined k,p scale normal.
pub(super) fn leaf_step<const FULL: bool>(peak: f64, leaf: f64) -> i32 {
    let room = f64::MAX_EXP - 1 - product::split(leaf).1;
    let exponent = product::split(peak).1 - 1;
    let d = if FULL {
        // The paired traversal starts at outer. Its other multiplier
        // need not be bounded by one. Recover up to the 52 bits between
        // the smallest subnormal and the smallest normal numerator.
        (exponent + f64::MANTISSA_DIGITS as i32 + 1) / 3
    } else {
        // The upper traversal pivots on inner, which can touch a
        // unit numerator. Keep the shrunken pivot strictly larger.
        (exponent - 1) / 3
    };
    min(room, min(d, (f64::MAX_EXP - 2) / 3))
}

#[inline(always)]
pub(super) unsafe fn mapped() -> bool {
    *tags().seeds.at(PLAN + 2) >= MAPPED
}

impl Sets {
    #[inline(always)]
    unsafe fn label(self, i: i32) -> *mut u8 {
        let (rows, index) = if i < HALF {
            (self.low, i)
        } else {
            (self.high, i - HALF)
        };
        rows.at(WORDS - HALF / 4).cast::<u8>().at(index)
    }

    /// In a paired solve, start on the larger donor before dividing a
    /// newly formed Schur entry by it. Reuse the signed path permutation.
    pub(super) unsafe fn donor_first(self, n: i32, row: i32, order: &mut i32) {
        if n > 2 * HALF {
            return;
        }
        for i in 0..n {
            *self.label(i) = i as u8;
        }
        if row != 0 {
            swap_cell(self.label(0), self.label(row));
        }
        *order = MAPPED + i32::from(row != 0);
    }

    #[inline(always)]
    unsafe fn reverse(self, len: i32) {
        for i in 0..len / 2 {
            swap_cell(self.label(i), self.label(len - 1 - i));
        }
    }
}

impl<T: PfScalar> Matrix<T> {
    /// k touches both pivot rows, p only the inner one. In the upper
    /// traversal, put the end beyond k first, then k, outer, inner, p,
    /// and the rest of the path. This reaches the pivot from p with
    /// only one row occupied in the two multiplier columns. The paired
    /// traversal starts at the other end of the array.
    #[inline(never)]
    pub(super) unsafe fn pivot_path<const FULL: bool>(
        self,
        sets: Sets,
        (i, j): (i32, i32),
        k: i32,
        p: i32,
    ) -> Option<(i32, Option<i32>)> {
        let n = self.n;
        if n > 2 * HALF {
            return None;
        }
        let (inner, outer) = if self.edge(p, i) != T::ZERO {
            (i, j)
        } else {
            (j, i)
        };
        // As in the host retry, k must be the only contact on its side.
        // No row strictly between i and j may touch either pivot vertex.
        let mut extra = false;
        for r in 0..n {
            if r != i
                && r != j
                && r != p
                && r != k
                && (self.edge(r, i) != T::ZERO || self.edge(r, j) != T::ZERO)
            {
                if (k < i && r < j) || (k > j && r > i) {
                    return None;
                }
                extra = true;
            }
        }
        if !extra {
            return None;
        }

        // Trace away from the edge (k, inner) in both directions without
        // traversing outer. A branch has two possible successors. A cycle
        // never terminates, so cap the total number of labels at n.
        let mut len = 0;
        let mut pivot = 0;
        let (mut prev, mut row) = (inner, k);
        loop {
            if len >= n || (pivot == 0 && row != k && self.edge(row, outer) != T::ZERO) {
                return None;
            }
            *sets.label(len) = row as u8;
            len += 1;
            let mut next = None;
            for col in 0..n {
                if col != row && col != prev && col != outer && self.edge(row, col) != T::ZERO {
                    if next.is_some() {
                        return None;
                    }
                    next = Some(col);
                }
            }
            if let Some(col) = next {
                (prev, row) = (row, col);
            } else if pivot == 0 {
                if len < 2 || len >= n {
                    return None;
                }
                sets.reverse(len);
                pivot = len;
                *sets.label(len) = outer as u8;
                len += 1;
                (prev, row) = (k, inner);
            } else {
                break;
            }
        }
        if len != n {
            return None;
        }
        // With just one vertex beyond k it is a leaf. Its edge to k
        // can absorb a shift without shrinking any other edge.
        let leaf = (pivot == 2).then(|| i32::from(*sets.label(0)));
        if FULL {
            // Paired elimination searches down the first column of
            // a pair. Start with outer so a raised k-to-inner entry
            // cannot displace the shrunken pivot.
            swap_cell(sets.label(pivot), sets.label(pivot + 1));
            sets.reverse(n);
        }
        let mut odd = false;
        for r in 1..n {
            let old = *sets.label(r);
            for c in 0..r {
                odd ^= *sets.label(c) > old;
            }
        }
        Some((MAPPED + i32::from(odd), leaf))
    }
}

/// Pull the input into elimination order or scatter the inverse back to
/// physical labels. For an odd permutation, negate the first row and column
/// in both directions. The batched input supplies only its strict upper half.
#[inline(never)]
pub(super) unsafe fn apply<T: PfScalar, const FULL: bool, const RESTORE: bool>(
    a: *mut T,
    scratch: *mut T,
    n: i32,
) {
    let sets = tags();
    let odd = *sets.seeds.at(PLAN + 2) != MAPPED;
    sync();
    for (index, r, c) in plane_cells(n) {
        if FULL || r < c {
            let i = i32::from(*sets.label(r));
            let j = i32::from(*sets.label(c));
            let flip = odd && ((r == 0) != (c == 0));
            if RESTORE {
                let x = *a.at(index);
                *scratch.at(i + j * n) = if flip { -x } else { x };
            } else if r != c {
                let x = product::edge(a, n, i, j);
                *scratch.at(index) = if flip != (i > j) { -x } else { x };
            } else {
                *scratch.at(index) = T::ZERO;
            }
        }
    }
    sync();
    for (index, r, c) in plane_cells(n) {
        if FULL || r < c {
            *a.at(index) = *scratch.at(index);
        }
    }
    sync();
}
