//! Single-lane proposal selection shared by real and complex intervals.
//!
//! The tape is word-major within a walker and step. In the ordinary
//! five-word contract word four is always the acceptance draw. Projected
//! hopping advances over rejected destinations before choosing that word.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct Proposal {
    pub(super) valid: bool,
    pub(super) slot: i32,
    pub(super) exchange: bool,
    pub(super) partner: i32,
    pub(super) from: i32,
    pub(super) to: i32,
    pub(super) pfrom: i32,
    pub(super) pto: i32,
    pub(super) acceptance_word: i32,
}

impl Proposal {
    #[inline(always)]
    fn new(slot: i32, from: i32) -> Self {
        Self {
            valid: false,
            slot,
            exchange: false,
            partner: -1,
            from,
            to: 0,
            pfrom: 0,
            pto: 0,
            acceptance_word: 4,
        }
    }

    #[inline(always)]
    pub(super) fn pair_site(self, ns: i32, fsz: bool, weighted_moves: i32) -> i32 {
        if weighted_moves == 2
            && fsz
            && self.exchange
            && orbital_site(self.from, ns) == orbital_site(self.to, ns)
        {
            orbital_site(self.pfrom, ns)
        } else {
            -1
        }
    }

    /// Apply or undo the same spin-orbital move, updating the occupancy
    /// and the electron slots together. FSZ slots already include the spin.
    #[inline(always)]
    pub(super) unsafe fn apply(
        self,
        ele: *mut i32,
        occ: *mut i32,
        ns: i32,
        fsz: bool,
        forward: bool,
    ) {
        let update = |slot, from, to| {
            let destination = if forward { to } else { from };
            *ele.at(slot) = if fsz {
                destination
            } else {
                orbital_site(destination, ns)
            };
            *occ.at(from) = i32::from(!forward);
            *occ.at(to) = i32::from(forward);
        };
        update(self.slot, self.from, self.to);
        if self.exchange {
            update(self.partner, self.pfrom, self.pto);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Tape(pub(super) *const u32);

impl Tape {
    #[inline(always)]
    unsafe fn index(self, word: i32, count: i32) -> i32 {
        // SAFETY: the shape checks guarantee positive site and spin
        // counts. PairSpinFlip draws from n-1 slots with n >= 2. select
        // handles an empty eligible set before consuming the rank.
        let count = core::num::NonZeroU32::new_unchecked(count as u32);
        (*self.0.at(word) % count) as i32
    }

    #[inline(always)]
    unsafe fn spin(self, word: i32) -> i32 {
        (*self.0.at(word) >> 31) as i32
    }

    #[inline(always)]
    pub(super) unsafe fn uniform(self, word: i32) -> f64 {
        f64::from(*self.0.at(word)) / 4294967296.0
    }

    /// Use one draw to select the rank in an ordered set of eligible
    /// slots. Counting first avoids an unbounded rejection loop on device.
    #[inline(always)]
    unsafe fn select(
        self,
        word: i32,
        first: i32,
        end: i32,
        eligible: impl Fn(i32) -> bool,
    ) -> Option<i32> {
        let mut count = 0;
        for i in first..end {
            count += i32::from(eligible(i));
        }
        if count == 0 {
            return None;
        }
        let mut rank = self.index(word, count);
        for i in first..end {
            if eligible(i) {
                if rank == 0 {
                    return Some(i);
                }
                rank -= 1;
            }
        }
        None
    }
}

pub(super) struct Proposer {
    pub(super) ele: *const i32,
    pub(super) occ: *const i32,
    pub(super) loc: *const i32,
    pub(super) n: i32,
    pub(super) ne: i32,
    pub(super) ns: i32,
    pub(super) exchange_p: f64,
    pub(super) flip_fraction: f64,
    pub(super) fsz: bool,
    pub(super) spin_free: bool,
    pub(super) weighted_moves: i32,
}

impl Proposer {
    /// C makeCandidate_spin_hopping. The last failed destination after
    /// ns² + 1 retries rejects without reading a Metropolis word.
    pub(super) unsafe fn projected(&self, t: Tape, words: i32, path: i32) -> Proposal {
        let Self {
            ele, occ, ne, ns, ..
        } = *self;
        let empty = |r: i32| *occ.at(r) == 0 && *occ.at(r + ns) == 0;
        if path == 6 {
            let slot = t.index(0, ne);
            let from = *ele.at(slot);
            let m = Proposal::new(slot, from);
            if let Some(partner) = (ne..2 * ne).find(|&p| *ele.at(p) == from) {
                for word in 1..words - 2 {
                    let site = t.index(word, ns);
                    if empty(site) {
                        return Proposal {
                            valid: true,
                            exchange: true,
                            partner,
                            to: site,
                            pfrom: from + ns,
                            pto: site + ns,
                            acceptance_word: word + 1,
                            ..m
                        };
                    }
                }
            }
            return m;
        }
        let start = i32::from(path == 5);
        let exchange = path == 5 && t.spin(0) == 0;
        if self.fsz {
            let slot = t.index(start, 2 * ne);
            let from = *ele.at(slot);
            let spin = orbital_spin(from, ns);
            let m = Proposal::new(slot, from);
            if exchange {
                if let Some(partner) =
                    t.select(2, 0, 2 * ne, |a| orbital_spin(*ele.at(a), ns) != spin)
                {
                    let pfrom = *ele.at(partner);
                    return Proposal {
                        valid: true,
                        exchange,
                        partner,
                        to: orbital_site(pfrom, ns) + spin * ns,
                        pfrom,
                        pto: orbital_site(from, ns) + (1 - spin) * ns,
                        acceptance_word: 3,
                        ..m
                    };
                }
            } else {
                let stride = 1 + i32::from(self.spin_free);
                for word in (start + 1..words - 1 - stride).step_by(stride as usize) {
                    let site = t.index(word, ns);
                    let dest_spin = if self.spin_free {
                        t.spin(word + 1)
                    } else {
                        spin
                    };
                    if empty(site) {
                        return Proposal {
                            valid: true,
                            to: site + dest_spin * ns,
                            acceptance_word: word + stride,
                            ..m
                        };
                    }
                }
            }
            return m;
        }

        let spin = t.spin(start + 1);
        let slot = t.index(start, ne) + spin * ne;
        let from = *ele.at(slot) + spin * ns;
        let m = Proposal::new(slot, from);
        if exchange {
            // No doublons in the t-J sector. The first opposite-spin
            // partner draw preserves the charge of both sites.
            let other = 1 - spin;
            let partner = t.index(3, ne) + other * ne;
            let site = *ele.at(partner);
            return Proposal {
                valid: true,
                exchange,
                partner,
                to: site + spin * ns,
                pfrom: site + other * ns,
                pto: *ele.at(slot) + other * ns,
                ..m
            };
        }
        for word in start + 2..words - 2 {
            let site = t.index(word, ns);
            if empty(site) {
                return Proposal {
                    valid: true,
                    to: site + spin * ns,
                    acceptance_word: word + 1,
                    ..m
                };
            }
        }
        m
    }

    pub(super) unsafe fn ordinary(&self, t: Tape) -> Proposal {
        let Self {
            ele,
            occ,
            loc,
            n,
            ne,
            ns,
            ..
        } = *self;
        let itinerant = |r| loc.is_null() || *loc.at(r) == 0;
        let local = |r| !loc.is_null() && *loc.at(r) == 1;
        let u = t.uniform(3);
        let exchange = u < self.exchange_p;

        if !self.fsz {
            let spin = t.spin(1);
            let slot = t.index(0, ne) + spin * ne;
            let ri = *ele.at(slot);
            let mut m = Proposal::new(slot, ri + spin * ns);
            let rj = if exchange {
                m.partner = t.index(2, ne) + (1 - spin) * ne;
                let rj = *ele.at(m.partner);
                m.exchange = true;
                m.valid =
                    ri != rj && *occ.at(rj + spin * ns) == 0 && *occ.at(ri + (1 - spin) * ns) == 0;
                rj
            } else {
                let dest = t.select(2, 0, ns, |r| *occ.at(r + spin * ns) == 0 && itinerant(r));
                m.valid = dest.is_some() && itinerant(ri);
                dest.unwrap_or(0)
            };
            m.to = rj + spin * ns;
            m.pfrom = rj + (1 - spin) * ns;
            m.pto = ri + (1 - spin) * ns;
            return m;
        }

        // FSZ stores the spin in each electron slot. Word three selects
        // the move class, with local flips following exchanges.
        let slot = t.index(0, n);
        let from = *ele.at(slot);
        let (ri, s) = (orbital_site(from, ns), orbital_spin(from, ns));
        let mut m = Proposal::new(slot, from);
        let flipped = ri + (1 - s) * ns;
        if exchange {
            m.exchange = true;
            m.partner = t.index(2, n);
            m.pfrom = *ele.at(m.partner);
            m.to = orbital_site(m.pfrom, ns) + s * ns;
            m.pto = flipped;
            m.valid =
                orbital_spin(m.pfrom, ns) == 1 - s && *occ.at(flipped) == 0 && *occ.at(m.to) == 0;
        } else if u < self.exchange_p + self.flip_fraction {
            if self.weighted_moves != 0 && !loc.is_null() {
                if let Some(a) = t.select(0, 0, n, |i| local(orbital_site(*ele.at(i), ns))) {
                    let source = *ele.at(a);
                    let to = if source < ns {
                        source + ns
                    } else {
                        source - ns
                    };
                    return Proposal {
                        valid: *occ.at(to) == 0,
                        to,
                        ..Proposal::new(a, source)
                    };
                }
            }
            m.to = flipped;
            m.valid = local(ri) && *occ.at(flipped) == 0;
        } else if self.weighted_moves != 0 {
            // PairSpinFlip draws from all remaining slots. An opposite
            // spin rejects rather than consuming another partner draw.
            if self.weighted_moves == 2 && n >= 2 && !loc.is_null() {
                m.exchange = true;
                let p = t.index(2, n - 1);
                m.partner = p + i32::from(p >= slot);
                m.pfrom = *ele.at(m.partner);
                let rj = orbital_site(m.pfrom, ns);
                m.to = flipped;
                m.pto = rj + (1 - s) * ns;
                m.valid = orbital_spin(m.pfrom, ns) == s
                    && local(ri)
                    && local(rj)
                    && *occ.at(m.to) == 0
                    && *occ.at(m.pto) == 0;
            }
        } else if self.spin_free && t.spin(1) != 0 {
            m.to = flipped;
            m.valid = itinerant(ri) && *occ.at(flipped) == 0;
        } else {
            let (lo, hi) = if self.spin_free {
                (0, 2 * ns)
            } else {
                (s * ns, (s + 1) * ns)
            };
            let dest = t.select(2, lo, hi, |r| {
                *occ.at(r) == 0 && itinerant(orbital_site(r, ns))
            });
            m.valid = dest.is_some() && itinerant(ri);
            m.to = dest.unwrap_or(0);
        }
        m
    }
}
