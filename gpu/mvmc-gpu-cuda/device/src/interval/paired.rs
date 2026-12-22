//! Paired skew elimination P A Pᵀ = U D Uᵀ for the resident sampler,
//! following Julia-mVMC 47452f9 cuda_paired_factor.jl and DSKTF2. Keep a
//! panel of rank-two updates in shared memory, then grow the inverse two
//! columns at a time. Projection cancellation can still request the
//! independent C-order factorization before publishing a result.

use super::*;

#[derive(Clone, Copy)]
struct Plane {
    values: *mut f64,
    n: i32,
}

impl Plane {
    #[inline(always)]
    fn cell(self, i: i32, j: i32) -> *mut f64 {
        self.values.at(i as usize + j as usize * self.n as usize)
    }

    #[inline(always)]
    unsafe fn entry(self, i: i32, j: i32, raw: *const f64, pending: i32) -> f64 {
        let n = self.n;
        let mut value = *self.cell(i, j);
        for p in 0..pending {
            let v = raw.at(p * 4 * n);
            if *v.at(j) != 0.0 || *v.at(n + j) != 0.0 {
                value = fma(
                    -*v.at(n + i),
                    *v.at(3 * n + j),
                    fma(*v.at(i), *v.at(2 * n + j), value),
                );
            }
        }
        value
    }

    /// Lane zero selects the first maximum in the active column.
    #[inline(always)]
    unsafe fn pivot(self, k: i32) -> (i32, f64) {
        let mut vmax = (*self.cell(0, k)).abs();
        let mut kp = 0;
        for j in (tid()..k).step_by(32) {
            let v = (*self.cell(j, k)).abs();
            if v > vmax || (v == vmax && j < kp) {
                vmax = v;
                kp = j;
            }
        }
        for d in [16, 8, 4, 2, 1] {
            let v = shfl_down(vmax, d);
            let j = shfl_down(kp, d);
            if v > vmax || (v == vmax && j < kp) {
                vmax = v;
                kp = j;
            }
        }
        (kp, vmax)
    }

    /// Swap rows and columns in upper-triangular storage. Entries that
    /// cross the diagonal change sign. Apply the same swap to queued updates.
    #[inline(always)]
    unsafe fn permute(self, kp: i32, kk: i32, raw: *mut f64, pending: i32) {
        let n = self.n;
        for j in block_items(kp) {
            core::ptr::swap(self.cell(j, kk), self.cell(j, kp));
        }
        for j in block_range(kp + 1, kk) {
            core::ptr::swap(self.cell(j, kk), self.cell(kp, j));
        }
        for j in block_range(kk + 1, n) {
            core::ptr::swap(self.cell(kk, j), self.cell(kp, j));
        }
        for c in block_items(4 * pending) {
            let v = raw.at(c * n);
            core::ptr::swap(v.at(kk), v.at(kp));
        }
        sync();
        for j in block_range(kp, kk) {
            *self.cell(j, kk) = -*self.cell(j, kk);
        }
        for j in block_range(kp + 1, kk) {
            *self.cell(kp, j) = -*self.cell(kp, j);
        }
        sync();
    }

    /// Reuse panel storage for U's new columns and their products with
    /// the current leading inverse. Preserve ascending-j FMA order.
    #[inline(always)]
    unsafe fn inverse(self, b: Plane, diagonal: *const f64, raw: *mut f64) {
        let n = self.n;
        for k in (0..n).step_by(2) {
            for i in block_items(k) {
                *raw.at(i) = *self.cell(i, k);
                *raw.at(n + i) = *self.cell(i, k + 1);
            }
            sync();
            for i in block_items(k) {
                let (mut x, mut y) = (0.0, 0.0);
                for j in 0..k {
                    let value = *b.cell(i, j);
                    x = fma(value, *raw.at(j), x);
                    y = fma(value, *raw.at(n + j), y);
                }
                *raw.at(2 * n + i) = x;
                *raw.at(3 * n + i) = y;
            }
            sync();
            for i in block_items(k) {
                let x = *raw.at(2 * n + i);
                let y = *raw.at(3 * n + i);
                *b.cell(i, k) = -x;
                *b.cell(k, i) = x;
                *b.cell(i, k + 1) = -y;
                *b.cell(k + 1, i) = y;
            }
            if tid() == 0 {
                let mut value = -1.0 / *diagonal.at(k / 2);
                for i in 0..k {
                    value = fma(*raw.at(i), *raw.at(3 * n + i), value);
                }
                *b.cell(k, k) = 0.0;
                *b.cell(k + 1, k + 1) = 0.0;
                *b.cell(k, k + 1) = value;
                *b.cell(k + 1, k) = -value;
            }
            sync();
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_paired_factor(
    rebuild: *const i32,
    error: *const i32,
    ele: *const i32,
    table: *const f64,
    matrix: *mut f64,
    work: *mut f64,
    output: *mut f64,
    factors: *mut f64,
    status: *mut i32,
    n: i32,
    ne: i32,
    nsite: i32,
    nqp: i32,
    capacity: i32,
) {
    // A whole warp is needed for pivot selection and the panel update.
    if nqp <= 0 || block_dim() < 32 {
        return;
    }
    let plane = bid();
    let w = plane / nqp;
    let q = plane % nqp;
    if *error != 0 || *rebuild.at(w) == 0 {
        return;
    }
    let offset = plane as usize * n as usize * n as usize;
    let a = Plane {
        values: matrix.at(offset),
        n,
    };
    let b = Plane {
        values: work.at(offset),
        n,
    };
    let out = output.at(offset);
    let e = ele.at(w as usize * n as usize);
    let raw = dynamic_shared::<f64>();
    let diagonal = raw.at(4 * n * capacity);
    let piv = diagonal.at(n / 2).cast::<i32>();
    let perm = piv.at(n);
    let pivot = shared!(paired_pivot, i32);
    let bad = shared!(paired_failure, i32);
    let alpha = shared!(paired_alpha, f64);
    let mut sign = 1.0;
    // Retain the device table as the original input for the support
    // check. The factorization can overwrite both scratch matrices.
    let input = |row, col| {
        let ri = spin_site(e, row, ne, nsite);
        let rj = spin_site(e, col, ne, nsite);
        slater(table, q, ri, rj, 2 * nsite)
    };
    for (k, row, col) in plane_cells(n) {
        *a.values.at(k) = input(row, col);
    }
    for i in block_items(n) {
        *piv.at(i) = i;
    }
    if tid() == 0 {
        *bad = 0;
    }
    sync();

    let mut pending = 0;
    for k in (1..n).rev().step_by(2) {
        let kk = k - 1;
        if pending != 0 {
            for i in block_items(k) {
                *a.cell(i, k) = a.entry(i, k, raw, pending);
            }
            sync();
        }
        if tid() < 32 {
            let (kp, vmax) = a.pivot(k);
            if tid() == 0 {
                *pivot = kp;
                if vmax == 0.0 || !vmax.is_finite() {
                    *bad = k;
                } else {
                    // The swap moves this value to (kk, k) without changing
                    // its sign. Publish both failures at the same barrier.
                    // If kp == kk there is no intervening swap barrier.
                    *alpha = 1.0 / *a.cell(kp, k);
                    if !(*alpha).is_finite() {
                        *bad = -1;
                    }
                }
            }
        }
        sync();
        if *bad != 0 {
            break;
        }
        let kp = *pivot;
        if kp != kk {
            a.permute(kp, kk, raw, pending);
            sign = -sign;
        }
        if pending != 0 {
            for i in block_items(kk) {
                *a.cell(i, kk) = a.entry(i, kk, raw, pending);
            }
        }
        sync();
        let v = raw.at(pending * 4 * n);
        for j in block_items(kk) {
            let u = *a.cell(j, kk);
            let x = *a.cell(j, k);
            *v.at(j) = x;
            *v.at(n + j) = u;
            *v.at(2 * n + j) = u * *alpha;
            *v.at(3 * n + j) = x * *alpha;
            *a.cell(j, j) = 0.0;
            *a.cell(j, kk) = x * *alpha;
            *a.cell(j, k) = -u * *alpha;
        }
        if tid() == 0 {
            *piv.at(kk) = kp;
            *diagonal.at(k / 2) = *a.cell(kk, k);
            *a.cell(kk, k) = 0.0;
        }
        sync();
        pending += 1;
        if pending == capacity {
            for j in strided(tid() / 32, kk, block_dim() / 32) {
                for i in (tid() % 32..j).step_by(32) {
                    *a.cell(i, j) = a.entry(i, j, raw, pending);
                }
            }
            sync();
            pending = 0;
        }
    }
    if tid() == 0 {
        let mut pf = 1.0;
        if *bad == 0 {
            for i in 0..n / 2 {
                pf *= *diagonal.at(i);
            }
        }
        pf *= sign;
        if !pf.is_finite() || pf == 0.0 {
            *bad = -1;
        }
        *factors.at(plane) = if *bad != 0 { 0.0 } else { pf };
    }
    sync();
    if *bad != 0 {
        if tid() == 0 {
            *status.at(plane) = *bad;
        }
        return;
    }
    a.inverse(b, diagonal, raw);
    if tid() == 0 {
        for i in 0..n {
            *perm.at(i) = i;
        }
        for j in 0..n {
            core::ptr::swap(perm.at(j), perm.at(*piv.at(j)));
        }
    }
    sync();
    let mut invalid = false;
    for (k, row, col) in plane_cells(n) {
        let value = *b.cell(*perm.at(row), *perm.at(col));
        *out.at(k) = value;
        invalid |= !value.is_finite();
    }
    let failed = sync_or(invalid) || !pfinv_finish_panel(input, out, n);
    if tid() == 0 {
        *status.at(plane) = if failed { -1 } else { 0 };
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn interval_paired_fallback(
    rebuild: *const i32,
    status: *const i32,
    pf: *const f64,
    weights: *const f64,
    fallback: *mut i32,
    walkers: i32,
    nq: i32,
) {
    let w = bid() * block_dim() + tid();
    if w >= walkers {
        return;
    }
    if *rebuild.at(w) == 0 {
        *fallback.at(w) = 0;
        return;
    }
    let mut bad = false;
    let (mut ip, mut scale) = (0.0, 0.0);
    for q in 0..nq {
        let i = w * nq + q;
        let p = *pf.at(i);
        let term = *weights.at(q) * p;
        ip += term;
        scale += term.abs();
        bad |= *status.at(i) != 0 || !p.is_finite() || p == 0.0;
    }
    *fallback.at(w) = i32::from(bad || !ip.is_finite() || ip.abs() * 1024.0 < scale);
}
