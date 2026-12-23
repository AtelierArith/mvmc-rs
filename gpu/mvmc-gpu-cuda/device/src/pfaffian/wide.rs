//! Specialized real-double SKTF2 and UTU2INV steps (#517). Column
//! staging and 4x4 output tiles reduce memory traffic. The order of each
//! rank-two update, substitution and computed dot product stays unchanged.

use super::*;

pub(super) struct Wide;

// The real fast path has even n, 16-byte-aligned base pointers and
// even row offsets. Each pair therefore fits one aligned double2 load.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Pair(f64, f64);

impl Layout<f64> for Wide {
    const TILED: bool = true;

    #[inline(always)]
    unsafe fn scratch(n: i32) -> Scratch<f64> {
        // Staging x, y, alpha*y and alpha*x occupies 4n doubles. The
        // solve subsequently reuses the x column for the tridiagonal.
        let vt = dynamic_shared::<f64>();
        let rows = vt.at(4 * n).cast::<i32>();
        let scores = rows.at(32).cast::<f64>();
        let piv = scores.at(32).cast::<i32>();
        let idx = piv.at(n);
        Scratch {
            vt,
            scores,
            rows,
            idx,
            piv,
        }
    }

    #[inline(always)]
    unsafe fn reduce(s: Scratch<f64>, score: f64, row: i32) -> i32 {
        let (best, index) = dense::warp_argmax(score, row);
        if tid() & 31 == 0 {
            *s.scores.at(tid() >> 5) = best;
            *s.rows.at(tid() >> 5) = index;
        }
        sync();
        if tid() != 0 {
            return 0;
        }
        let mut score = *s.scores;
        let mut row = *s.rows;
        for warp in 1..block_dim() >> 5 {
            let other = *s.scores.at(warp);
            let at = *s.rows.at(warp);
            if other > score || (other == score && at < row) {
                score = other;
                row = at;
            }
        }
        row
    }

    #[inline(always)]
    unsafe fn update(plane: Plane<f64>, s: Scratch<f64>, k: i32, reciprocal: Option<f64>) {
        let Plane { a, n, .. } = plane;
        let alpha = reciprocal.unwrap_or(1.);
        let xs = s.vt;
        let ys = xs.at(n);
        let t1s = ys.at(n);
        let t2s = t1s.at(n);
        for i in block_range(0, k) {
            let x = *a.at(i + (k + 1) * n);
            let y = *a.at(i + k * n);
            *xs.at(i) = x;
            *ys.at(i) = y;
            *t1s.at(i) = alpha * y;
            *t2s.at(i) = alpha * x;
            *a.at(i + (k + 1) * n) = alpha * x;
        }
        sync();
        // Each warp visits its own cyclic sequence of columns. Its 32
        // lanes cover up to 64 rows in each chunk of the upper triangle.
        let mut j = tid() >> 5;
        let lane_pair = 2 * (tid() & 31);
        while j < k {
            // The warp shares j. A staged alpha*X can replace X when the
            // other coefficient alpha*Y overflows (#1444).
            let t1 = *t1s.at(j);
            let (left, t1) = if t1.is_finite() {
                (xs, t1)
            } else {
                (t2s, *ys.at(j))
            };
            let t2 = *t2s.at(j);
            for base in (0..j).step_by(64) {
                let i = base + lane_pair;
                let cell = a.at(i + j * n);
                if i + 1 < j {
                    let x = *left.at(i).cast::<Pair>();
                    let y = *ys.at(i).cast::<Pair>();
                    let v = *cell.cast::<Pair>();
                    *cell.cast::<Pair>() =
                        Pair((v.0 + x.0 * t1) - y.0 * t2, (v.1 + x.1 * t1) - y.1 * t2);
                } else if i < j {
                    *cell = (*cell + *left.at(i) * t1) - *ys.at(i) * t2;
                }
            }
            j += block_dim() >> 5;
        }
        for j in block_range(0, k) {
            *a.at(j + j * n) = 0.0;
        }
        sync();
    }

    #[inline(always)]
    unsafe fn product(plane: Plane<f64>, s: Scratch<f64>) -> bool {
        if plane.n & 63 == 0 {
            tiled_product(plane, s.piv)
        } else {
            plane.full_product(s.idx)
        }
    }
}

#[inline(always)]
unsafe fn load_pair(src: *const f64) -> [f64; 2] {
    let Pair(a, b) = *src.cast::<Pair>();
    [a, b]
}

#[inline(always)]
unsafe fn load_columns(src: *const f64, n: i32) -> [[f64; 2]; 4] {
    [
        load_pair(src),
        load_pair(src.at(n)),
        load_pair(src.at(2 * n)),
        load_pair(src.at(3 * n)),
    ]
}

/// G = M^T C is skew. Compute the upper triangle in the original index
/// space, then scatter the two signs to permuted positions. Each 64x64
/// tile contains a 16x16 grid of 4x4 register tiles. The k loop ends at
/// the end of the macro row. The extra terms there are zeros in M.
#[inline(always)]
unsafe fn tiled_product(plane: Plane<f64>, inv: *const i32) -> bool {
    let Plane { a, w, out, n, .. } = plane;
    let mut bad = false;
    let tiles = n >> 6;
    for ma in 0..tiles {
        let kmax = (ma + 1) * 64;
        for mb in ma..tiles {
            for t in block_range(0, 256) {
                let tx = t >> 4;
                let ty = t & 15;
                if mb == ma && ty < tx {
                    continue;
                }
                let i0 = ma * 64 + tx * 4;
                let j0 = mb * 64 + ty * 4;
                let wi = w.at(i0 * n);
                let cj = a.at(j0 * n);
                let mut g = [[0.0; 4]; 4];
                for k in (0..kmax).step_by(2) {
                    let left = load_columns(wi.at(k), n);
                    for (q, column) in g.iter_mut().enumerate() {
                        let right = load_pair(cj.at(k + q as i32 * n));
                        for p in 0..4 {
                            column[p] += left[p][0] * right[0];
                            column[p] += left[p][1] * right[1];
                        }
                    }
                }
                // Explicit columns keep the 4x4 tile in registers even
                // when the compiler declines to unroll a nested scatter.
                bad |= scatter(out, inv, n, i0, j0, g[0]);
                bad |= scatter(out, inv, n, i0, j0 + 1, g[1]);
                bad |= scatter(out, inv, n, i0, j0 + 2, g[2]);
                bad |= scatter(out, inv, n, i0, j0 + 3, g[3]);
            }
        }
    }
    bad
}

#[inline(always)]
unsafe fn scatter(out: *mut f64, inv: *const i32, n: i32, i0: i32, j: i32, col: [f64; 4]) -> bool {
    let c = *inv.at(j);
    let mut bad = false;
    for (p, &value) in col.iter().enumerate() {
        let i = i0 + p as i32;
        if i <= j {
            let r = *inv.at(i);
            bad |= !value.is_finite();
            *out.at(r + c * n) = value;
            if i < j {
                *out.at(c + r * n) = 0.0 - value;
            }
        }
    }
    bad
}
