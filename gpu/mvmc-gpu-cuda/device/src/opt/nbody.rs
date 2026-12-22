//! Ordered products act on the ket from right to left. Replacing a removed
//! spin-orbital in its own slot cancels the two fermionic reorderings. The
//! final slot permutation carries the sign into the Pfaffian.
use super::*;

#[derive(Clone, Copy)]
struct NBodyOcc {
    rs: *const i32,
    ns: i32,
    n: i32,
}

impl Occupation for NBodyOcc {
    #[inline(always)]
    unsafe fn get(&self, site: i32, spin: i32) -> i32 {
        let slot = site + self.ns * spin;
        for i in 0..self.n {
            if *self.rs.at(i) == slot {
                return 1;
            }
        }
        0
    }
}

#[inline(always)]
unsafe fn hop(pairs: *const i32, k: i32, ns: i32) -> (i32, i32, i32) {
    let to = *pairs.at(2 * k);
    (*pairs.at(2 * k + 1) % ns, to % ns, to / ns)
}

impl Projection {
    /// Populate the moved spin-orbitals. Return the projection log ratio
    /// or None for a vanishing matrix element.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    pub(super) unsafe fn nbody(
        self,
        op: *const i32,
        payload: *const i32,
        rs: *mut i32,
        cfg: *const i32,
        n: i32,
        split: i32,
        projected: i32,
        rbm: Option<Rbm<f64>>,
    ) -> Option<f64> {
        let Self {
            occ,
            gutz,
            jast,
            params,
            ns,
            ng,
            nj,
            dh,
            n2,
            n4,
        } = self;
        for i in 0..n {
            *rs.at(i) = *cfg.at(i) + if i >= split { ns } else { 0 };
        }
        let pairs = payload.at(*op);
        let count = -*op.at(6);
        for k in (0..count).rev() {
            let dst = *pairs.at(2 * k);
            let src = *pairs.at(2 * k + 1);
            let mut slot = -1;
            for i in 0..n {
                if *rs.at(i) == src {
                    slot = i;
                } else if *rs.at(i) == dst {
                    return None;
                }
            }
            if slot < 0 {
                return None;
            }
            *rs.at(slot) = dst;
        }
        let before = ResidentOcc { o: occ, nsite: ns };
        let after = NBodyOcc { rs, ns, n };
        let mut delta = 0.0;
        for r in 0..ns {
            let (a, b) = (before.get(r, 0), before.get(r, 1));
            let (u, d) = (after.get(r, 0), after.get(r, 1));
            if !opt_sector_site(projected, u, d) {
                return None;
            }
            if *gutz.at(r) >= 0 {
                delta += *params.at(*gutz.at(r)) * f64::from(u * d - a * b);
            }
            if nj != 0 {
                for s in r + 1..ns {
                    let (c, e) = (before.get(s, 0), before.get(s, 1));
                    let (v, f) = (after.get(s, 0), after.get(s, 1));
                    let p = *jast.at(r + ns * s);
                    if p >= 0 {
                        let diff = (u + d - 1) * (v + f - 1) - (a + b - 1) * (c + e - 1);
                        delta += *params.at(ng + p) * f64::from(diff);
                    }
                    if *jast == -2 {
                        let q = *jast.at(s + ns * r);
                        if q >= 0 {
                            let diff = (u - d) * (v - f) - (a - b) * (c - e);
                            delta += *params.at(ng + q) * f64::from(diff);
                        }
                    }
                }
            }
        }
        if n2 + n4 != 0 {
            delta += resident_dh_delta(before, after, dh, n2, n4, ns, ng + nj, params, 0, 1);
        }
        if let Some(rbm) = rbm {
            // Spin-conserving pairs. Apply all changes to a hidden field
            // before evaluating its nonlinear log-cosh ratio.
            for k in (0..count).rev() {
                let (a, b, spin) = hop(pairs, k, ns);
                delta += resident_rbm_phys_delta(rbm.indices, rbm.weights, ns, &a, &b, &spin, 1);
            }
            for h in 0..rbm.nh {
                let mut x = *rbm.theta.at(h);
                for k in (0..count).rev() {
                    let (a, b, spin) = hop(pairs, k, ns);
                    x = resident_rbm_hop(rbm.indices, rbm.weights, ns, rbm.nh, h, x, a, b, spin);
                }
                delta += resident_rbm_log_cosh_ratio(x, *rbm.theta.at(h));
            }
        }
        Some(delta)
    }
}

impl Rbm<Complex> {
    /// C locgrn.c applies the right hop first. GreenFuncN rebuilds moved
    /// hidden fields from the final occupation, even with repeated sites.
    #[inline(always)]
    pub(super) unsafe fn log_ratio(
        self,
        op: *const i32,
        payload: *const i32,
        rs: *const i32,
        n: i32,
        ns: i32,
        lane: i32,
    ) -> Complex {
        let mut z;
        if *op.at(6) < 0 {
            z = rc(0.0, 0.0);
            let pairs = payload.at(*op);
            let after = NBodyOcc { rs, ns, n };
            let mut k = -*op.at(6) - 1 - lane;
            while k >= 0 {
                let (a, b, spin) = hop(pairs, k, ns);
                z = rc_add(
                    z,
                    resident_rbm_phys_delta(self.indices, self.weights, ns, &a, &b, &spin, 1),
                );
                k -= 32;
            }
            for h in strided(lane, self.nh, 32) {
                let moved = resident_rbm_make(self.indices, self.weights, after, ns, self.nh, h);
                z = rc_add(z, resident_rbm_log_cosh_ratio(moved, *self.theta.at(h)));
            }
        } else {
            let (hidden, physical) = self.contributions(op, ns, lane);
            z = hidden;
            if let Some(physical) = physical {
                z = rc_add(z, physical);
            }
        }
        rc_warp_sum(z)
    }
}
