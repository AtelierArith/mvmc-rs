//! Occupation-dependent projected BackFlow orbitals and walker refactors.

use super::*;

/// Immutable BackFlow parameters. The header gives the first coefficient
/// and triangular table size. BFRange uses CSR offsets and triples of
/// (site, shell, seam phase). Interleaved (parameter, sign) pairs for the
/// projected orbitals follow in Slater plane order.
#[derive(Clone, Copy)]
pub(crate) struct ResidentBackflow {
    pub(crate) data: *const i32,
    pub(crate) params: *const Complex,
    pub(crate) ns: i32,
    pub(crate) fsz: bool,
}

impl ResidentBackflow {
    #[inline(always)]
    unsafe fn mask(&self, occ: *const i32, rs: *const i32, n: i32, r: i32, spin: i32) -> i32 {
        let occupied = |site| {
            if !occ.is_null() {
                return *occ.at(site);
            }
            for i in 0..n {
                if *rs.at(i) == site {
                    return 1;
                }
            }
            0
        };
        occupied(r + spin * self.ns) + 2 * occupied(r + (1 - spin) * self.ns)
    }

    #[inline(always)]
    fn channel(r: i32, other: i32, center: i32, neighbor: i32) -> i32 {
        if r == other {
            return 0;
        }
        match (center, neighbor) {
            (3, 0) => 1,
            (1, 2) => 2,
            (3, 2) | (1, 0) => 3,
            _ => -1,
        }
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    unsafe fn term(
        &self,
        orb: *const i32,
        k: i32,
        l: i32,
        s: i32,
        t: i32,
        p: i32,
        sign: i32,
        derivative: i32,
    ) -> Complex {
        let (u, v, width) = if self.fsz {
            (k + s * self.ns, l + t * self.ns, 2 * self.ns)
        } else if s == 0 {
            (k, l, self.ns)
        } else {
            (l, k, self.ns)
        };
        let slot = 2 * (u as usize + width as usize * v as usize);
        let a = *orb.at(slot);
        let sign = f64::from(sign * *orb.at(slot + 1));
        let mut coefficient = if p < 0 {
            rc(1.0, 0.0)
        } else {
            *self.params.at(p)
        };
        if p == *self.data {
            coefficient.im = 0.0;
        }
        if derivative < 0 {
            rc_scale(rc_mul(coefficient, *self.params.at(a)), sign)
        } else if derivative == a {
            rc_scale(coefficient, sign)
        } else if derivative == p {
            rc_scale(*self.params.at(a), sign)
        } else {
            rc(0.0, 0.0)
        }
    }

    #[expect(clippy::too_many_arguments)]
    unsafe fn directed(
        &self,
        occ: *const i32,
        rs: *const i32,
        n: i32,
        q: i32,
        i: i32,
        j: i32,
        s: i32,
        t: i32,
        derivative: i32,
    ) -> Complex {
        let offsets = self.data.at(2);
        let bonds = offsets.at(self.ns + 1);
        let width = if self.fsz { 2 * self.ns } else { self.ns } as usize;
        let orb = bonds.at(3 * *offsets.at(self.ns) as usize + 2 * q as usize * width * width);
        let ci = self.mask(occ, rs, n, i, s);
        let cj = self.mask(occ, rs, n, j, t);
        let mut eta = false;
        let mut total = rc(0.0, 0.0);
        for x in 0..4 {
            for y in i32::from(x == 0)..4 {
                for a in *offsets.at(i)..*offsets.at(i + 1) {
                    let left = bonds.at(3 * a);
                    if Self::channel(i, *left, ci, self.mask(occ, rs, n, *left, s)) != x {
                        continue;
                    }
                    eta |= x == 1;
                    for b in *offsets.at(j)..*offsets.at(j + 1) {
                        let right = bonds.at(3 * b);
                        if Self::channel(j, *right, cj, self.mask(occ, rs, n, *right, t)) != y {
                            continue;
                        }
                        eta |= y == 1;
                        let xi = 3 * max(0, *left.at(1) - 1) + x;
                        let yi = 3 * max(0, *right.at(1) - 1) + y;
                        let lo = i64::from(min(xi, yi));
                        let hi = i64::from(max(xi, yi));
                        let slot = lo * i64::from(*self.data.at(1)) - lo * (lo + 1) / 2 + hi;
                        let p = *self.data + slot as i32;
                        let sign = -*left.at(2) * *right.at(2);
                        total = rc_add(
                            total,
                            self.term(orb, *left, *right, s, t, p, sign, derivative),
                        );
                    }
                }
            }
        }
        let p = if eta { *self.data } else { -1 };
        rc_add(total, self.term(orb, i, j, s, t, p, 1, derivative))
    }

    /// Upper occupied triangle of A = −S(rs,rs), in slot order. A negative
    /// derivative selects the value of the orbital itself.
    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn upper(
        &self,
        occ: *const i32,
        rs: *const i32,
        n: i32,
        q: i32,
        i: i32,
        j: i32,
        derivative: i32,
    ) -> Complex {
        let (s, t) = (orbital_spin(i, self.ns), orbital_spin(j, self.ns));
        if !self.fsz && s == t {
            return rc(0.0, 0.0);
        }
        let (r, u) = (orbital_site(i, self.ns), orbital_site(j, self.ns));
        let reverse = || self.directed(occ, rs, n, q, u, r, t, s, derivative);
        if self.fsz {
            rc_sub(
                self.directed(occ, rs, n, q, r, u, s, t, derivative),
                reverse(),
            )
        } else {
            reverse()
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn gather(
        &self,
        a: *mut Complex,
        occ: *const i32,
        rs: *const i32,
        n: i32,
        skip_a: i32,
        skip_b: i32,
        q: i32,
    ) -> i32 {
        let m = n - i32::from(skip_a >= 0) - i32::from(skip_b >= 0);
        let expand = |mut slot: i32| {
            slot += i32::from(skip_a >= 0 && slot >= skip_a);
            slot + i32::from(skip_b >= 0 && slot >= skip_b)
        };
        for (k, row, col) in plane_cells(m) {
            let i = expand(row);
            let j = expand(col);
            let upper = |u, v| self.upper(occ, rs, n, q, *rs.at(u), *rs.at(v), -1);
            *a.at(k) = if i < j {
                upper(i, j)
            } else if i > j {
                rc_neg(upper(j, i))
            } else {
                rc(0.0, 0.0)
            };
        }
        sync();
        m
    }

    /// Publish a complete walker only after every projection has succeeded.
    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn refactor(
        &self,
        inv: *mut Complex,
        pf: *mut Complex,
        trial: *const Complex,
        valid: *mut i32,
        occ: *const i32,
        rs: *const i32,
        n: i32,
        nq: i32,
        fac: *mut Complex,
        work: *mut Complex,
        vec: *mut Complex,
    ) -> i32 {
        let plane = n as usize * n as usize;
        for q in 0..nq {
            let candidate = fac.at(q as usize * plane);
            self.gather(candidate, occ, rs, n, -1, -1, q);
            let accepted = InversePfaffian::Trial(&*trial.at(q));
            if rc_block_inverse(candidate, work, n, vec, accepted) == 0
                || rc_publish_inverse(candidate, work, n) == 0
            {
                return 0;
            }
        }
        let mut k = tid() as usize;
        while k < nq as usize * plane {
            *inv.at(k) = *fac.at(k);
            k += block_dim() as usize;
        }
        let mut q = tid();
        while q < nq {
            *pf.at(q) = *trial.at(q);
            *valid.at(q) = 1;
            q += block_dim();
        }
        sync();
        1
    }
}
