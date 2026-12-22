//! Slot substitutions and diagonal projection changes for one or two hops.
use super::*;

/// A constant matrix element has status −1 (zero) or 1 (one). Status zero
/// replaces slot a with da and, when k is nonnegative, slot k with dk.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Resolution {
    pub status: i32,
    pub a: i32,
    pub k: i32,
    pub da: i32,
    pub dk: i32,
}

impl Resolution {
    #[inline(always)]
    pub fn constant(status: i32) -> Self {
        Self {
            status,
            a: -1,
            k: -1,
            da: 0,
            dk: 0,
        }
    }

    #[inline(always)]
    pub unsafe fn site(self, cfg: *const i32, i: i32) -> i32 {
        if i == self.a {
            self.da
        } else if i == self.k {
            self.dk
        } else {
            *cfg.at(i)
        }
    }

    // C WouldPreserve_2hopPre projects the completed operator. A second
    // spin can vacate a destination at the same time, as in spin exchange.
    #[inline(always)]
    unsafe fn allowed(
        self,
        path: i32,
        fsz: bool,
        map: *const i32,
        e: *const i32,
        ne: i32,
        ns: i32,
    ) -> bool {
        let Self { a, k, da, dk, .. } = self;
        if path == 0 {
            return true;
        }
        if path == 6 {
            // Nontrivial operators must move both spins together.
            return k >= 0 && (a < ne) != (k < ne) && *e.at(a) == *e.at(k) && da == dk;
        }
        if fsz {
            // A spin flip may also vacate its own opposite-spin slot.
            let available = |dst| {
                let other = *map.at(if dst < ns { dst + ns } else { dst - ns });
                other < 0 || other == a || other == k
            };
            return available(da) && (k < 0 || (da % ns != dk % ns && available(dk)));
        }
        let other = *map.at(da + if a < ne { ns } else { 0 });
        if (other >= 0 && other != k) || (k >= 0 && da == dk) {
            return false;
        }
        if k >= 0 {
            let other = *map.at(dk + if k < ne { ns } else { 0 });
            if other >= 0 && other != a {
                return false;
            }
        }
        true
    }
}

// Electron labels encode the operator sign. Apply the right pair first
// so the left pair sees either the moved destination or the original site.
// FSZ operators encode site + spin*ns in both positions, may flip a spin,
// and search all slots (C GreenFunc1_fsz2 and GreenFunc2_fsz2).
#[inline(always)]
pub(super) unsafe fn resolve(
    op: *const i32,
    map: *const i32,
    e: *const i32,
    ne: i32,
    ns: i32,
    fsz: bool,
    path: i32,
) -> Resolution {
    let mut a = -1;
    let mut k = -1;
    let mut da = *op;
    let dk = *op.at(3);
    if *op.at(6) == 2 {
        let offset = if fsz { 0 } else { *op.at(5) * ns };
        k = *map.at(*op.at(4) + offset);
        if k < 0 || (dk != *op.at(4) && *map.at(dk + offset) >= 0) {
            return Resolution::constant(-1);
        }
    }
    let range = if fsz {
        0..2 * ne
    } else {
        let start = *op.at(2) * ne;
        start..start + ne
    };
    for i in range {
        let r = if i == k { dk } else { *e.at(i) };
        if r == *op.at(1) {
            a = i;
        }
        if da != *op.at(1) && r == da {
            return Resolution::constant(-1);
        }
    }
    if a < 0 {
        return Resolution::constant(-1);
    }
    // Ignore unchanged slots. The left pair wins if the labels coincide.
    if k == a || (k >= 0 && dk == *e.at(k)) {
        k = -1;
    }
    if da == *e.at(a) {
        a = -1;
    }
    if a < 0 {
        if k < 0 {
            return Resolution::constant(1);
        }
        a = k;
        da = dk;
        k = -1;
    }
    let moved = Resolution {
        status: 0,
        a,
        k,
        da,
        dk,
    };
    if moved.allowed(path, fsz, map, e, ne, ns) {
        moved
    } else {
        Resolution::constant(-1)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rbm<T> {
    pub indices: *const i32,
    pub weights: *const T,
    pub theta: *const T,
    pub nh: i32,
}

impl<T: Field> Rbm<T> {
    /// UpdateRBMCnt for the right pair then the left, followed by LogRBMRatio.
    /// Keep the physical part separate to preserve accumulation order.
    #[inline(always)]
    pub unsafe fn contributions(self, op: *const i32, ns: i32, lane: i32) -> (T, Option<T>) {
        let mut from = [*op.at(1), *op.at(1)];
        let mut to = [*op, *op];
        let mut spin = [*op.at(2), *op.at(2)];
        let mut hops = 1;
        if *op.at(6) == 2 {
            // GreenFunc2 reduces same-spin j=k and i=l to GreenFunc1.
            // Going via the intermediate site can round away the saved bias.
            // For i=l the slot permutation already accounts for the sign.
            if spin[0] == *op.at(5) && from[0] == *op.at(3) {
                from[0] = *op.at(4);
            } else if spin[0] == *op.at(5) && to[0] == *op.at(4) {
                to[0] = *op.at(3);
            } else {
                from[0] = *op.at(4);
                to[0] = *op.at(3);
                spin[0] = *op.at(5);
                hops = 2;
            }
        }
        let hidden = resident_rbm_hidden_delta(
            self.indices,
            self.weights,
            self.theta,
            ns,
            self.nh,
            from.as_ptr(),
            to.as_ptr(),
            spin.as_ptr(),
            hops,
            lane,
            32,
        );
        let physical = if lane == 0 {
            Some(resident_rbm_phys_delta(
                self.indices,
                self.weights,
                ns,
                from.as_ptr(),
                to.as_ptr(),
                spin.as_ptr(),
                hops,
            ))
        } else {
            None
        };
        (hidden, physical)
    }
}

/// Projection parameters and the original walker's occupations.
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub occ: *const i32,
    pub gutz: *const i32,
    pub jast: *const i32,
    pub params: *const f64,
    pub ns: i32,
    pub ng: i32,
    pub nj: i32,
    pub dh: *const i32,
    pub n2: i32,
    pub n4: i32,
}

impl Projection {
    /// Merge coincident sites, then count each touched/untouched and
    /// touched/touched Jastrow pair exactly once. FSZ has no RBM factors.
    #[inline(always)]
    pub unsafe fn delta(self, op: *const i32, lane: i32, fsz: bool, rbm: Option<Rbm<f64>>) -> f64 {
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
        let mut sites = [0; 4];
        let mut du = [0; 4];
        let mut dd = [0; 4];
        let mut count = 0;
        let second = i32::from(*op.at(6) == 2);
        // Creation and annihilation in operator order, with changes +1/-1.
        for t in 0..4 {
            let (slot, spin_slot, change) = match t {
                0 => (0, 2, 1),
                1 => (1, 2, -1),
                2 => (3, 5, second),
                _ => (4, 5, -second),
            };
            let position = *op.at(slot);
            let (site, spin) = if fsz {
                (position % ns, position / ns)
            } else {
                (position, *op.at(spin_slot))
            };
            for i in 0..4 {
                if i == count {
                    sites[i] = site;
                    count += 1;
                }
                if sites[i] == site {
                    if spin != 0 {
                        dd[i] += change;
                    } else {
                        du[i] += change;
                    }
                    break;
                }
            }
        }
        let mut result = 0.0;
        if lane == 0 {
            for i in 0..4 {
                if i >= count {
                    break;
                }
                let r = sites[i];
                let (u, d) = (*occ.at(r), *occ.at(r + ns));
                let p = *gutz.at(r);
                if p >= 0 {
                    let diff = (u + du[i]) * (d + dd[i]) - u * d;
                    result += *params.at(p) * f64::from(diff);
                }
            }
        }
        if nj != 0 {
            for r in strided(lane, ns, 32) {
                if sites.iter().take(count).any(|&site| site == r) {
                    continue;
                }
                let (u, d) = (*occ.at(r), *occ.at(r + ns));
                for i in 0..4 {
                    if i >= count {
                        break;
                    }
                    let s = sites[i];
                    let (lo, hi) = (min(r, s), max(r, s));
                    let p = *jast.at(lo + ns * hi);
                    if p >= 0 {
                        result +=
                            *params.at(ng + p) * f64::from(du[i] + dd[i]) * f64::from(u + d - 1);
                    }
                    if *jast == -2 {
                        let spin = *jast.at(hi + ns * lo);
                        if spin >= 0 {
                            result +=
                                *params.at(ng + spin) * f64::from(du[i] - dd[i]) * f64::from(u - d);
                        }
                    }
                }
            }
        }
        if nj != 0 && lane == 0 {
            for i in 0..4 {
                if i >= count {
                    break;
                }
                let r = sites[i];
                for j in i + 1..4 {
                    if j >= count {
                        break;
                    }
                    let s = sites[j];
                    let (lo, hi) = (min(r, s), max(r, s));
                    let p = *jast.at(lo + ns * hi);
                    if p >= 0 {
                        let a = *occ.at(r) + *occ.at(r + ns) - 1;
                        let b = *occ.at(s) + *occ.at(s + ns) - 1;
                        let diff = (a + du[i] + dd[i]) * (b + du[j] + dd[j]) - a * b;
                        result += *params.at(ng + p) * f64::from(diff);
                    }
                    if *jast == -2 {
                        let spin = *jast.at(hi + ns * lo);
                        if spin >= 0 {
                            let x = *occ.at(r) - *occ.at(r + ns);
                            let y = *occ.at(s) - *occ.at(s + ns);
                            let diff = (x + du[i] - dd[i]) * (y + du[j] - dd[j]) - x * y;
                            result += *params.at(ng + spin) * f64::from(diff);
                        }
                    }
                }
            }
        }
        // C UpdateProjCnt recounts DH2/DH4 on the moved configuration.
        if n2 + n4 != 0 {
            let before = ResidentOcc { o: occ, nsite: ns };
            let after = ResidentOccMoved {
                o: occ,
                nsite: ns,
                count: count as i32,
                sites: sites.as_ptr(),
                du: du.as_ptr(),
                dd: dd.as_ptr(),
            };
            result += resident_dh_delta(before, after, dh, n2, n4, ns, ng + nj, params, lane, 32);
        }
        if !fsz {
            if let Some(rbm) = rbm {
                let (hidden, physical) = rbm.contributions(op, ns, lane);
                result += hidden;
                if let Some(physical) = physical {
                    result += physical;
                }
            }
        }
        opt_warp_sum(result)
    }
}
