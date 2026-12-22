//! Changes to the projection weight after applying a candidate move.
//! The occupations already include the proposal. Preserve the order of
//! parameter and site contributions in the Julia-compatible sampler.

use super::*;

pub(super) struct Projection {
    pub(super) occ: *const i32,
    pub(super) ns: i32,
    pub(super) ng: i32,
    pub(super) nproj: i32,
    pub(super) gutz: *const i32,
    pub(super) jast: *const i32,
    pub(super) params: *const f64,
}

impl Projection {
    #[inline(always)]
    unsafe fn charge(&self, i: i32) -> i32 {
        *self.occ.at(i) + *self.occ.at(self.ns + i)
    }

    #[inline(always)]
    unsafe fn magnetization(&self, i: i32) -> i32 {
        *self.occ.at(i) - *self.occ.at(self.ns + i)
    }

    /// Charge and spin coefficients occupy opposite triangles.
    #[inline(always)]
    unsafe fn density_index(&self, i: i32, j: i32) -> i32 {
        *self.jast.at(min(i, j) + self.ns * max(i, j))
    }

    #[inline(always)]
    unsafe fn spin_index(&self, i: i32, j: i32) -> i32 {
        *self.jast.at(max(i, j) + self.ns * min(i, j))
    }

    #[inline(always)]
    unsafe fn neighbors(&self, mut delta: f64, from: i32, to: i32, paired: bool) -> f64 {
        for k in 0..self.ns {
            if k == from || k == to {
                continue;
            }
            let mut x = f64::from(self.charge(k) - 1);
            if paired {
                x *= 2.0;
            } else if x == 0.0 {
                continue;
            }
            let a = self.density_index(from, k);
            let b = self.density_index(to, k);
            if a >= 0 && self.ng + a < self.nproj {
                delta -= *self.params.at(self.ng + a) * x;
            }
            if b >= 0 && self.ng + b < self.nproj {
                delta += *self.params.at(self.ng + b) * x;
            }
        }
        delta
    }

    pub(super) unsafe fn hop(&self, from: i32, to: i32) -> f64 {
        let source = self.charge(from);
        let pair = *self.occ.at(to) * *self.occ.at(self.ns + to);
        let mut delta = 0.0;
        if self.ng > 0 {
            if !self.gutz.is_null() {
                let i = *self.gutz.at(from);
                let j = *self.gutz.at(to);
                if i >= 0 && i < self.nproj {
                    delta -= *self.params.at(i) * f64::from(source);
                }
                if j >= 0 && j < self.nproj {
                    delta += *self.params.at(j) * f64::from(pair);
                }
            } else if self.nproj > 0 {
                delta += *self.params * f64::from(pair - source);
            }
        }
        if self.jast.is_null() {
            return delta;
        }
        let index = self.density_index(from, to);
        if index >= 0 && self.ng + index < self.nproj {
            delta += *self.params.at(self.ng + index) * f64::from(source - self.charge(to) + 1);
        }
        self.neighbors(delta, from, to, false)
    }

    /// A doublon hop swaps charges. The mutual Jastrow product is unchanged.
    pub(super) unsafe fn pair(&self, from: i32, to: i32) -> f64 {
        let mut delta = 0.0;
        let i = *self.gutz.at(from);
        let j = *self.gutz.at(to);
        if i >= 0 && i < self.ng {
            delta -= *self.params.at(i);
        }
        if j >= 0 && j < self.ng {
            delta += *self.params.at(j);
        }
        self.neighbors(delta, from, to, true)
    }

    /// An exchange or a pair flip changes both magnetizations by two.
    /// Combine both changes for a single on-site flip.
    pub(super) unsafe fn spin(&self, from: i32, to: i32, exchange: bool, pair_site: i32) -> f64 {
        if *self.jast != -2 {
            return 0.0;
        }
        let a = orbital_site(from, self.ns);
        let mut b = orbital_site(to, self.ns);
        let scale = if exchange { 2 } else { 1 };
        let mut da = if from < self.ns { -scale } else { scale };
        let mut db = if to < self.ns { scale } else { -scale };
        if pair_site >= 0 {
            b = pair_site;
            db = da;
        }
        let mut result = 0.0;
        if a == b {
            da += db;
            db = 0;
        } else {
            let index = self.spin_index(a, b);
            let x = self.magnetization(a);
            let y = self.magnetization(b);
            if index >= 0 {
                result += *self.params.at(self.ng + index) * f64::from(x * y - (x - da) * (y - db));
            }
        }
        for k in 0..self.ns {
            if k == a || k == b {
                continue;
            }
            let m = self.magnetization(k);
            if m == 0 {
                continue;
            }
            let i = self.spin_index(a, k);
            let j = self.spin_index(b, k);
            if i >= 0 {
                result += *self.params.at(self.ng + i) * f64::from(da) * f64::from(m);
            }
            if j >= 0 {
                result += *self.params.at(self.ng + j) * f64::from(db) * f64::from(m);
            }
        }
        result
    }

    /// Warp leaders store partial sums. Only thread zero uses the total.
    #[expect(clippy::too_many_arguments)]
    pub(super) unsafe fn dh_change(
        &self,
        dh: *const i32,
        n2: i32,
        n4: i32,
        from: i32,
        to: i32,
        paired: bool,
        scratch: *mut f64,
    ) -> f64 {
        let after = ResidentOcc {
            o: self.occ,
            nsite: self.ns,
        };
        let before = ResidentOccBeforeHop {
            o: self.occ,
            nsite: self.ns,
            from,
            to,
            paired,
        };
        let mut part = resident_dh_delta(
            before,
            after,
            dh,
            n2,
            n4,
            self.ns,
            self.nproj - 6 * n2 - 10 * n4,
            self.params,
            tid(),
            block_dim(),
        );
        for d in [16, 8, 4, 2, 1] {
            part += shfl_down(part, d);
        }
        if tid() % 32 == 0 {
            *scratch.at(tid() / 32) = part;
        }
        sync();
        let mut delta = 0.0;
        if tid() == 0 {
            for i in 0..block_dim() / 32 {
                delta += *scratch.at(i);
            }
        }
        delta
    }
}
