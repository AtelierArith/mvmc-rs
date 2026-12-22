//! Symmetric proposals from gc_krylov_proposal.c. The acceptance draw
//! follows the proposal on the same SplitMix stream.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct Sector {
    // -2 for general, -1 for antiparallel, otherwise projected S.
    pub spin: i32,
    triplet: bool,
    ns: i32,
}

impl Sector {
    pub(super) unsafe fn new(model: *const f64, ns: i32) -> Self {
        Self {
            spin: *model as i32,
            triplet: *model.at(1) != 0.,
            ns,
        }
    }

    #[inline(never)]
    pub(super) unsafe fn start<const W: usize>(&self, n: i32, rng: &mut StabilizedRng) -> Bits<W> {
        let mut key = Bits::default();
        let ns = self.ns;
        if self.spin > 0 {
            let low = max(n - ns, 0);
            let high = n / 2 - self.spin;
            let doubles = low
                + if high == low {
                    0
                } else {
                    rng.bounded(high - low + 1)
                };
            let mut available = ns;
            for group in 0..3 {
                let mut need = if group == 0 { doubles } else { n / 2 - doubles };
                let mut free = available;
                for i in 0..ns {
                    if need == 0 {
                        break;
                    }
                    if key.occupied(i) || key.occupied(ns + i) {
                        continue;
                    }
                    if need == free || rng.bounded(free) < need {
                        if group != 2 {
                            key.flip(i);
                        }
                        if group != 1 {
                            key.flip(ns + i);
                        }
                        available -= 1;
                        need -= 1;
                    }
                    free -= 1;
                }
            }
        } else {
            let (groups, width, initial) = if self.spin == -2 {
                (1, 2 * ns, n)
            } else {
                (2, ns, n / 2)
            };
            for group in 0..groups {
                let mut need = initial;
                for i in 0..width {
                    // Keep drawing through the last orbital even when
                    // the remaining occupations are already determined.
                    if rng.bounded(width - i) < need {
                        key.flip(ns * group + i);
                        need -= 1;
                    }
                }
            }
        }
        key
    }

    pub(super) unsafe fn uniform<const W: usize>(&self, rng: &mut StabilizedRng) -> Bits<W> {
        let mut key = Bits::default();
        let ns = self.ns;
        if self.spin == -2 {
            for i in 0..2 * ns - 1 {
                if rng.bounded(2) != 0 {
                    key.flip(i);
                }
            }
            if key.count() & 1 != 0 {
                key.flip(2 * ns - 1);
            }
        } else {
            let mut need = ns;
            for i in 0..2 * ns {
                let take = rng.bounded(2 * ns - i) < need;
                need -= take as i32;
                if take == (i < ns) {
                    key.flip(i);
                }
            }
        }
        key
    }

    #[inline(never)]
    pub(super) unsafe fn propose<const W: usize>(
        &self,
        current: &Bits<W>,
        rng: &mut StabilizedRng,
    ) -> Bits<W> {
        unsafe fn pair(n: i32, rng: &mut StabilizedRng) -> (i32, i32) {
            let a = rng.bounded(n);
            let b = rng.bounded(n - 1);
            (a, b + (b >= a) as i32)
        }

        let kind = rng.bounded(16);
        if kind == 0 {
            return self.uniform(rng);
        }
        let mut key = *current;
        let ns = self.ns;
        if (self.spin > 0 || self.triplet) && kind <= 8 {
            if ns < 2 {
                return key;
            }
            let (a, b) = pair(ns, rng);
            let (c, d) = pair(ns, rng);
            let (c, d) = (c + ns, d + ns);
            let n = key.occupied(a) as i32
                + key.occupied(b) as i32
                + key.occupied(c) as i32
                + key.occupied(d) as i32;
            if n == 0 || n == 4 {
                key.flip(a);
                key.flip(b);
                key.flip(c);
                key.flip(d);
            }
            return key;
        }
        if self.spin > 0 && kind <= 10 {
            let (mut up, mut down) = (0, 0);
            for i in 0..ns {
                if key.occupied(i) != key.occupied(ns + i) {
                    if key.occupied(i) {
                        up += 1;
                    } else {
                        down += 1;
                    }
                }
            }
            if up == 0 || down == 0 {
                return key;
            }
            up = rng.bounded(up);
            down = rng.bounded(down);
            for i in 0..ns {
                if key.occupied(i) != key.occupied(ns + i) {
                    let counter = if key.occupied(i) { &mut up } else { &mut down };
                    if *counter == 0 {
                        key.flip(i);
                        key.flip(ns + i);
                    }
                    *counter -= 1;
                }
            }
            return key;
        }
        let (a, b) = if self.spin == -2 {
            pair(2 * ns, rng)
        } else if rng.bounded(2) == 0 {
            let a = rng.bounded(ns);
            let b = ns + rng.bounded(ns);
            if key.occupied(a) != key.occupied(b) {
                return key;
            }
            (a, b)
        } else {
            let shift = ns * rng.bounded(2);
            // C draws the spin before a one-site exchange becomes a self-loop.
            if ns < 2 {
                return key;
            }
            let (a, b) = pair(ns, rng);
            let (a, b) = (a + shift, b + shift);
            if key.occupied(a) == key.occupied(b) {
                return key;
            }
            (a, b)
        };
        key.flip(a);
        key.flip(b);
        key
    }
}
