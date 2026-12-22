//! Resident doublon–holon factors. The counters follow projection.c exactly.

use super::*;

/// Spin orbitals occupy the two consecutive site ranges [0, ns) and
/// [ns, 2*ns). The caller has already checked the input configuration.
#[inline(always)]
pub(crate) fn orbital_spin(orbital: i32, ns: i32) -> i32 {
    i32::from(orbital >= ns)
}

#[inline(always)]
pub(crate) fn orbital_site(orbital: i32, ns: i32) -> i32 {
    if orbital < ns {
        orbital
    } else {
        orbital - ns
    }
}

pub(crate) trait Occupation: Copy {
    /// Both the center and its selected neighbors must be in the site table.
    unsafe fn get(&self, site: i32, spin: i32) -> i32;
}

/// Spin-up sites followed by spin-down sites.
#[derive(Clone, Copy)]
pub(crate) struct ResidentOcc {
    pub(crate) o: *const i32,
    pub(crate) nsite: i32,
}

impl Occupation for ResidentOcc {
    #[inline(always)]
    unsafe fn get(&self, site: i32, spin: i32) -> i32 {
        *self.o.at(site + spin * self.nsite)
    }
}

/// Undo a spin-orbital hop (possibly changing spin), or undo the two spins
/// at each endpoint of a paired hop.
#[derive(Clone, Copy)]
pub(crate) struct ResidentOccBeforeHop {
    pub(crate) o: *const i32,
    pub(crate) nsite: i32,
    pub(crate) from: i32,
    pub(crate) to: i32,
    pub(crate) paired: bool,
}

impl Occupation for ResidentOccBeforeHop {
    #[inline(always)]
    unsafe fn get(&self, site: i32, spin: i32) -> i32 {
        let rs = site + spin * self.nsite;
        if rs == self.from || (self.paired && site == orbital_site(self.from, self.nsite)) {
            1
        } else if rs == self.to || (self.paired && site == orbital_site(self.to, self.nsite)) {
            0
        } else {
            *self.o.at(rs)
        }
    }
}

/// Apply the merged per-site changes before reading the occupation.
#[derive(Clone, Copy)]
pub(crate) struct ResidentOccMoved {
    pub(crate) o: *const i32,
    pub(crate) nsite: i32,
    pub(crate) count: i32,
    pub(crate) sites: *const i32,
    pub(crate) du: *const i32,
    pub(crate) dd: *const i32,
}

impl Occupation for ResidentOccMoved {
    #[inline(always)]
    unsafe fn get(&self, site: i32, spin: i32) -> i32 {
        let mut value = *self.o.at(site + spin * self.nsite);
        for i in 0..self.count {
            if *self.sites.at(i) == site {
                value += if spin == 0 {
                    *self.du.at(i)
                } else {
                    *self.dd.at(i)
                };
            }
        }
        value
    }
}

/// Projection index in MakeProjCnt, or −1 for a singly occupied center.
/// DH2 tables precede DH4 tables. Each table holds site-major neighbor lists.
/// A holon counts neighboring doublons and a doublon counts neighboring holons.
#[inline(always)]
pub(crate) unsafe fn resident_dh_index(
    occ: impl Occupation,
    dh: *const i32,
    n2: i32,
    n4: i32,
    nsite: i32,
    base: i32,
    k: i32,
) -> i32 {
    // Empty site tables have no projection index. A positive stride also
    // excludes the signed division overflow case in the generated kernel.
    if nsite <= 0 {
        return -1;
    }
    let table = k / nsite;
    let center = k % nsite;
    let charge = occ.get(center, 0) + occ.get(center, 1);
    if charge == 1 {
        return -1;
    }
    let (neighbors, width) = if table >= n2 {
        let pairs = n2 as usize * nsite as usize;
        (dh.at(2 * pairs + 4 * (k as usize - pairs)), 4)
    } else {
        (dh.at(k as usize * 2), 2)
    };
    let mut count = 0;
    for t in 0..width {
        let site = *neighbors.at(t);
        let up = occ.get(site, 0);
        let down = occ.get(site, 1);
        count += if charge == 0 {
            up * down
        } else {
            (1 - up) * (1 - down)
        };
    }
    let bin = charge / 2 + 2 * count;
    if table >= n2 {
        base + 6 * n2 + (table - n2) + bin * n4
    } else {
        base + table + bin * n2
    }
}

/// Each lane visits its own strided subset. Callers reduce in a fixed order.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn resident_dh_delta(
    before: impl Occupation,
    after: impl Occupation,
    dh: *const i32,
    n2: i32,
    n4: i32,
    nsite: i32,
    base: i32,
    params: *const f64,
    first: i32,
    stride: i32,
) -> f64 {
    let mut delta = 0.0;
    let mut k = first;
    while k < (n2 + n4) * nsite {
        let a = resident_dh_index(after, dh, n2, n4, nsite, base, k);
        let b = resident_dh_index(before, dh, n2, n4, nsite, base, k);
        if a != b {
            if a >= 0 {
                delta += *params.at(a);
            }
            if b >= 0 {
                delta -= *params.at(b);
            }
        }
        k += stride;
    }
    delta
}
