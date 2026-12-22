//! Occupied planes share the ordered Pfaffian routine in both sectors.
//! The host stores [row, column, QP] followed by the complex weights.

use super::*;

#[derive(Clone, Copy)]
pub(crate) struct PlaneScratch {
    local: *mut Complex,
    large: *mut Complex,
    side: i32,
    capacity: i32,
}

impl PlaneScratch {
    // Compact canonical tables stop at 20 sites, GC at 10. The shared
    // matrix is followed by the two elimination vectors.
    pub(super) fn compact() -> Self {
        let local = shared!(canonical_table_plane, [Complex; 40 * 42]).cast::<Complex>();
        Self {
            local,
            large: null_mut(),
            side: 40,
            capacity: 40,
        }
    }

    pub(crate) fn compact_gc() -> Self {
        let local = shared!(gc_table_plane, [Complex; 20 * 22]).cast::<Complex>();
        Self {
            local,
            large: null_mut(),
            side: 20,
            capacity: 20,
        }
    }

    /// Same site classes as the host scratch calculation. Reuse a
    /// single shared arena across the classes, in this order:
    /// matrix, two vectors, canonical cache. The peak is 46,400 bytes
    /// at 128 sites (48² + 2*256 complex entries and 8 cache slots).
    pub(crate) fn streamed(ns: i32, large: *mut Complex) -> Self {
        let (side, capacity) = match ns {
            ..=16 => (32, 32),
            17..=24 => (48, 48),
            25..=32 => (48, 64),
            33..=64 => (48, 128),
            65..=128 => (48, 256),
            129..=256 => (40, 512),
            _ => (24, 1024),
        };
        let local = shared!(streamed_workspace, [Complex; 2900]).cast::<Complex>();
        Self {
            local,
            large,
            side,
            capacity,
        }
    }

    pub(super) fn cache(&self) -> *mut u64 {
        self.local
            .at(self.side * self.side + 2 * self.capacity)
            .cast()
    }

    /// Every lane supplies the same key. Only lane zero invokes the
    /// accumulator because the log scale belongs to that lane.
    pub(crate) unsafe fn visit<const W: usize>(
        &self,
        model: *const f64,
        nq: i32,
        ns: i32,
        bits: &Bits<W>,
        mut add: impl FnMut(Complex, f64, i32, Complex),
    ) {
        let n = bits.count();
        let side = 2 * ns;
        let planes = model.cast::<Complex>();
        let matrix = if n > self.side {
            self.large
        } else {
            self.local
        };
        let vectors = self.local.at(self.side * self.side);
        // Until elimination begins, use the two vectors for the sorted
        // occupied labels. The largest orbital is 32765. Extremely
        // dense keys need more labels than fit, so select by rank there.
        let labels = vectors.cast::<u16>();
        let stored = n <= 16 * self.capacity;
        for q in 0..nq {
            if stored {
                for s in block_range(0, side) {
                    if bits.occupied(s) {
                        *labels.at(bits.below(s)) = s as u16;
                    }
                }
                sync();
            }
            let orbital = |row: i32| {
                let rank = n - 1 - row;
                if stored {
                    *labels.at(rank) as i32
                } else {
                    bits.orbital(rank)
                }
            };
            let offset = q as usize * side as usize * side as usize;
            for (k, i, j) in plane_cells(n) {
                // Reversal restores the (-1)^(n/2) sign of Pf(-S)
                // and pivots from the last column.
                *matrix.at(k) = -*planes.at(offset + (orbital(i) + side * orbital(j)) as usize);
            }
            sync();
            // A is destroyed by elimination. Beyond the two shared
            // vectors, tau can use column zero and u column one. At
            // k=0, u writes to its own location. Later trailing updates
            // exclude both columns, with a barrier before each reuse.
            let (tau, u) = if n <= self.capacity {
                (vectors, vectors.at(self.capacity))
            } else {
                (matrix, matrix.at(n))
            };
            let mut scale = 0.;
            let pf = rc_block_pfaffian_unblocked(matrix, n, tau, u, &mut scale);
            if tid() == 0 {
                let weight = *planes.at(side as usize * side as usize * nq as usize + q as usize);
                add(pf, scale, n, weight);
            }
            sync();
        }
    }

    pub(super) unsafe fn canonical_base<const W: usize>(
        &self,
        planes: *const f64,
        nq: i32,
        ns: i32,
        bits: &Bits<W>,
    ) -> Bounded {
        let mut sum = CanonicalSum::<false>::default();
        self.visit(planes, nq, ns, bits, |phase, log_abs, n, weight| {
            if !rc_zero(phase) {
                let log_error = log_abs + log((n / 2) as f64 * KRYLOV_ROUND);
                sum.add(
                    Bounded {
                        phase,
                        log_abs,
                        log_error,
                    },
                    weight,
                    0.,
                );
            }
        });
        sum.value()
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn stabilized_base(
    model: *const f64,
    nq: i32,
    ns: i32,
    stride: i32,
    spin: i32,
    masks: *const f64,
    table: *mut Bounded,
    first: i32,
) {
    let key = first + bid();
    let row = table.at(4 * key);
    if tid() < 4 {
        *row.at(tid()) = Bounded {
            log_abs: f64::NEG_INFINITY,
            ..Bounded::default()
        };
    }
    sync();
    let stride = core::num::NonZeroU32::new_unchecked(stride as u32);
    let up = *masks.at(key as u32 % stride) as u64;
    let down = if spin != 0 {
        ((1u64 << ns) - 1) ^ up
    } else {
        *masks.at(key as u32 / stride) as u64
    };
    let bits = Bits {
        words: [up | (down << ns)],
    };
    let width = stride.get() as i32;
    let keys = if spin != 0 { width } else { width * width };
    let mut psi = PlaneScratch::compact().canonical_base(model.at(keys), nq, ns, &bits);
    if tid() == 0 {
        psi.project(*model.at(key));
        *row = psi;
    }
}

// Preserve the operator order of the shared canonical row visitor.
unsafe fn table_row<const IMAGE: bool>(
    rows: *const f64,
    keys: i32,
    key: i32,
    table: *const Bounded,
    k: i32,
) -> Bounded {
    let mut sum = CanonicalSum::<IMAGE>::default();
    for j in *rows.at(key) as i32..*rows.at(key + 1) as i32 {
        let entry = rows.at(keys + 1 + 3 * j);
        sum.add(
            *table.at(4 * *entry as i32 + k),
            rc(*entry.at(1), *entry.at(2)),
            0.,
        );
    }
    sum.value()
}

// The tenferro stream launches one level at a time to provide the
// grid-wide dependency. Rows in a level are independent.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn stabilized_powers(
    model: *const f64,
    nq: i32,
    ns: i32,
    keys: i32,
    independent: i32,
    level: i32,
    table: *mut Bounded,
) {
    let key = bid() * block_dim() + tid();
    if key >= keys {
        return;
    }
    let rows = model.at(keys as usize + 2 * (4 * ns * ns + 1) as usize * nq as usize);
    let dst = table.at(4 * key);
    if independent == 0 {
        *dst.at(level + 1) = table_row::<false>(rows, keys, key, table, level);
    } else if level == 0 {
        let prime = rows.at(keys + 1 + 3 * *rows.at(keys) as i32);
        *dst.at(1) = table_row::<false>(prime, keys, key, table, 0);
    } else {
        for k in 0..2 {
            *dst.at(2 + k) = table_row::<true>(rows, keys, key, table, k);
        }
    }
}
