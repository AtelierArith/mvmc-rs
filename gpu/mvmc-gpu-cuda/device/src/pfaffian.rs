//! Skew factorizations, one cooperating thread block per matrix.
//!
//! Planes are column-major. The host validates the dimensions, number of
//! threads, dynamic shared memory and all per-plane storage before launching.
//! The resident path also accepts submatrices gathered from electron slots.

use crate::*;

mod product;
mod scalar;
mod tiny;
use product::{PfScale, PivotProduct};
pub(crate) use scalar::*;
use tiny::Pivot;

mod dense;
mod equilibrate;
mod panel;
pub(crate) use dense::*;
pub(crate) use panel::*;

/// Congruence permutation for both Parlett–Reid paths. The factored path
/// also permutes the already-completed columns of L and the index map.
#[inline(always)]
unsafe fn swap_pair<T: ResidentScalar, const FACTOR: bool>(
    a: *mut T,
    n: i32,
    k: i32,
    pivot: i32,
    lower: *mut T,
    indices: *mut i32,
    product: *mut T,
) {
    let next = k + 1;
    for c in block_range(0, n) {
        swap_cell(a.at(next + c * n), a.at(pivot + c * n));
    }
    if FACTOR {
        for c in block_range(0, k) {
            swap_cell(lower.at(next + c * n), lower.at(pivot + c * n));
        }
        if tid() == 0 {
            swap_cell(indices.at(next), indices.at(pivot));
        }
    }
    sync();
    for r in block_range(0, n) {
        swap_cell(a.at(r + next * n), a.at(r + pivot * n));
    }
    if tid() == 0 {
        *product = -*product;
    }
    sync();
}

/// Flat index, row and column owned by this thread. A zero-sized matrix
/// yields no items. Encoding the nonzero stride in the type keeps integer
/// panic paths out of the device code.
#[inline(always)]
pub(crate) fn plane_cells(side: i32) -> impl Iterator<Item = (i32, i32, i32)> {
    block_range(0, side * side).map(move |i| {
        // SAFETY: the range is empty when side is zero.
        let stride = unsafe { core::num::NonZeroU32::new_unchecked(side as u32) };
        (i, (i as u32 % stride) as i32, (i as u32 / stride) as i32)
    })
}

/// Swap whole initialized scalars. Keeping the temporary as a value lets
/// NVPTX use registers even for adjacent pairs of doubles.
#[inline(always)]
pub(crate) unsafe fn swap_cell<T: Copy>(x: *mut T, y: *mut T) {
    // The pivot may already be in place. The two pointers can coincide.
    (*x, *y) = (*y, *x);
}

mod batched;
mod leaf;
mod support;
pub(crate) use batched::{body_c64, body_f64};
pub(crate) use support::pfinv_finish_panel;
