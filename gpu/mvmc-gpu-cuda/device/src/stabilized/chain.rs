//! C 1.5.0 power_lanczos_stabilized.c and krylov_positive_sampler.c.
//! Each chain owns an independent stream. One proposal consumes its
//! complete sequence of draws even for repeated configurations and nodes.

use super::*;
use core::num::{NonZeroU32, NonZeroU64};

#[derive(Clone, Copy)]
pub(crate) struct StabilizedRng {
    pub(crate) state: u64,
    pub(crate) draws: u64,
}

impl StabilizedRng {
    const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

    #[inline(always)]
    fn mix(x: u64) -> u64 {
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub(crate) fn new(seed: u64, chain: u64, domain: u64) -> Self {
        let x =
            Self::mix((seed ^ domain ^ chain.wrapping_mul(Self::GAMMA)).wrapping_add(Self::GAMMA));
        let state = x.max(1) ^ Self::mix(domain.wrapping_add(Self::GAMMA));
        Self { state, draws: 0 }
    }

    #[inline(always)]
    fn next(&mut self) -> u64 {
        self.draws = self.draws.wrapping_add(1);
        self.state = self.state.wrapping_add(Self::GAMMA);
        Self::mix(self.state)
    }

    /// The requested sample space is nonempty and fits in i32.
    pub(crate) unsafe fn bounded(&mut self, n: i32) -> i32 {
        let n = NonZeroU64::new_unchecked(n as u64);
        let threshold = n.get().wrapping_neg() % n;
        loop {
            let word = self.next();
            if word >= threshold {
                return (word % n) as i32;
            }
        }
    }

    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(crate) fn bootstrap_domain(independent: bool) -> u64 {
    if independent {
        0x494e_4442_4f4f_5431
    } else {
        0x504c_424f_4f54_5354
    }
}

pub(crate) fn coefficient_domain(independent: bool) -> u64 {
    if independent {
        0x494e_4443_4f45_4631
    } else {
        0x504c_434f_4546_4631
    }
}

pub(crate) fn final_domain(independent: bool) -> u64 {
    if independent {
        0x494e_4446_494e_4131
    } else {
        0x504c_4649_4e41_4c31
    }
}

/// Canonical sectors satisfy 0 < ne < ns and, for local spins, 2*ne == ns.
pub(super) struct Sector {
    pub(super) ns: i32,
    pub(super) ne: i32,
    pub(super) local: bool,
}

impl Sector {
    pub(super) unsafe fn initial<const W: usize>(&self, rng: &mut StabilizedRng) -> Bits<W> {
        let mut occ = Bits::default();
        for s in 0..2 {
            let mut need = self.ne;
            for i in 0..self.ns {
                let take = if self.local && s != 0 {
                    !occ.occupied(i)
                } else {
                    let take =
                        need != 0 && (need == self.ns - i || rng.bounded(self.ns - i) < need);
                    need -= i32::from(take);
                    take
                };
                if take {
                    occ.flip(s * self.ns + i);
                }
            }
        }
        occ
    }

    #[inline(never)]
    pub(super) unsafe fn propose<const W: usize>(
        &self,
        rng: &mut StabilizedRng,
        occ: &Bits<W>,
    ) -> (Bits<W>, f64) {
        let trial = if rng.bounded(16) == 0 {
            self.initial(rng)
        } else {
            let vacancies = self.ns - self.ne;
            let k = rng.bounded(self.ne * vacancies * if self.local { 1 } else { 2 }) as u32;
            let vacancies = NonZeroU32::new_unchecked(vacancies as u32);
            let mut label = (k / vacancies) as i32;
            let mut hole = (k % vacancies) as i32;
            let offset = if label >= self.ne {
                label -= self.ne;
                self.ns
            } else {
                0
            };
            let mut trial = *occ;
            for i in offset..offset + self.ns {
                let rank = if occ.occupied(i) {
                    &mut label
                } else {
                    &mut hole
                };
                if *rank == 0 {
                    trial.flip(i);
                    if self.local {
                        trial.flip(i + self.ns);
                    }
                }
                *rank -= 1;
            }
            trial
        };
        (trial, rng.uniform())
    }
}

pub(super) fn commit<const W: usize>(
    occ: &mut Bits<W>,
    trial: Bits<W>,
    u: f64,
    current: f64,
    proposed: f64,
) -> bool {
    if log(u) < proposed - current {
        *occ = trial;
        true
    } else {
        false
    }
}

/// Keep warm-up and the interval between samples as separate counters.
/// Their total over all proposals need not fit in one word.
pub(crate) struct Schedule {
    pub(crate) remaining: u64,
    interval: u64,
    pub(crate) sample: i32,
}

impl Schedule {
    pub(crate) fn new(warm: u64, interval: u64) -> Self {
        Self {
            remaining: if warm == 0 { interval } else { warm },
            interval,
            sample: if warm == 0 { 0 } else { -1 },
        }
    }

    pub(crate) fn measure(&self) -> bool {
        self.sample >= 0 && self.remaining == 1
    }

    pub(crate) fn advance(&mut self) {
        self.remaining = self.remaining.wrapping_sub(1);
        if self.remaining == 0 {
            self.sample += 1;
            self.remaining = self.interval;
        }
    }
}
