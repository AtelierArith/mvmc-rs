//! Grand-canonical initialization, local proposals and GCAntiDrawBridge.

use super::*;

/// One interleaved tape column per walker. The cursor advances only for
/// consumed words. Exhaustion is a sticky hard error and never wraps.
struct Draw {
    words: *const u32,
    stride: usize,
    capacity: i32,
    index: i32,
    error: *mut i32,
}

impl Draw {
    unsafe fn word(&mut self) -> u32 {
        if self.index >= self.capacity {
            atomic_or(self.error, 2);
            return u32::MAX;
        }
        let word = *self.words.at(self.index as usize * self.stride);
        self.index += 1;
        word
    }

    // GCAntiDrawBelow rejects the short interval. The caller has
    // established a nonempty set of available labels.
    unsafe fn below(&mut self, bound: i32) -> i32 {
        let bound = NonZeroU32::new_unchecked(bound as u32);
        let threshold = bound.get().wrapping_neg() % bound;
        loop {
            let x = self.word();
            if x >= threshold {
                return (x % bound) as i32;
            }
        }
    }
}

unsafe fn order(row: *mut i32, width: i32) {
    let mask = row.at(1 + width);
    let mut count = 0;
    for i in 0..width {
        if *mask.at(i) != 0 {
            count += 1;
            *row.at(count) = i;
        }
    }
    *row = count;
    for i in count + 1..=width {
        *row.at(i) = -1;
    }
}

unsafe fn initial_draw(row: *mut i32, ns: i32, spin: i32, n: i32, rng: &mut Draw) {
    let m = n / 2;
    let mask = row.at(1 + 2 * ns);
    *row = n;
    for i in 0..2 * ns {
        *mask.at(i) = 0;
        *row.at(i + 1) = -1;
    }
    if spin > 0 {
        let low = max(n - ns, 0);
        let doubles = low + rng.below(m - spin - low + 1);
        for i in 0..n - doubles {
            let mut k = rng.below(ns - i);
            for site in 0..ns {
                if *mask.at(site) != 0 || *mask.at(site + ns) != 0 {
                    continue;
                }
                if k == 0 {
                    *mask.at(site) = (i < m) as i32;
                    *mask.at(site + ns) = (i < doubles || i >= m) as i32;
                    break;
                }
                k -= 1;
            }
        }
        order(row, 2 * ns);
        return;
    }
    for i in 0..n {
        let id = if spin == -2 {
            kth(mask, 2 * ns, 0, modulo(rng.word(), 2 * ns - i))
        } else {
            let (start, used) = if i >= m { (ns, i - m) } else { (0, i) };
            start + kth(mask.at(start), ns, 0, rng.below(ns - used))
        };
        *row.at(i + 1) = id;
        *mask.at(id) = 1;
    }
}

fn status(ip: Complex) -> i32 {
    if !rc_finite(ip) {
        -1
    } else {
        (!rc_zero(ip)) as i32
    }
}

/// One block retries its own initial sector. Vacuum and full filling
/// each have a single occupation and get one attempt.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_start(
    current: *mut i32,
    tape: *const u32,
    capacity: i32,
    cursors: *mut i32,
    error: *mut i32,
    width: i32,
    sectors: *const i32,
    mut nsectors: i32,
    slater: *const Complex,
    scratch: *mut Complex,
    weights: *const Complex,
    planes: i32,
    empty_zero: i32,
    spin: i32,
    triplet: i32,
    resume: i32,
    replay: i32,
    unchanged: i32,
    requested: i32,
    fresh: *mut i32,
) {
    let w = bid() as usize;
    let lead = tid() == 0;
    let row = current.at(row_offset(w, width));
    let wave = Wave {
        slater,
        matrix: scratch.at(plane_offset(w, width)),
        weights,
        planes,
        symmetry: Symmetry {
            orbitals: width,
            empty_zero,
            spin,
            triplet,
        },
    };
    let mut rng = Draw {
        words: tape.at(w),
        stride: grid_dim() as usize,
        capacity,
        index: if lead && resume != 0 && replay != 0 {
            *cursors.at(w)
        } else {
            0
        },
        error,
    };
    let state = shared!(gc_initial_state, i32);
    let saved = if resume != 0 { *row } else { 0 };
    if lead {
        *fresh.at(w + 1) = 0;
        *cursors.at(w) = rng.index;
    }
    sync();
    if resume != 0 {
        let ip = wave.row_ip(row, saved);
        if lead {
            *state = status(ip);
            if *state < 0 {
                atomic_or(error, 1);
            }
            if *state == 0 {
                if unchanged != 0 {
                    atomic_or(error, 16);
                } else {
                    *fresh.at(w + 1) = 1;
                    atomic_or(fresh, 1);
                }
            }
        }
        sync();
        if *state != 0 || unchanged != 0 {
            return;
        }
        sync();
        nsectors = if spin > 0 { width + 2 } else { 1 };
    }
    for s in 0..nsectors {
        let n = if resume == 0 {
            *sectors.at(s)
        } else if spin > 0 {
            // Try saved N, explicit N, then nearest even neighbors
            // (smaller first), including both edges of the sector.
            let n = match s {
                0 => saved,
                1 => requested,
                _ if s & 1 != 0 => saved + 2 * (s / 2),
                _ => saved - 2 * (s / 2),
            };
            if (s == 1 && n == saved) || (s >= 2 && n == requested) {
                continue;
            }
            if n < 2 * spin || n > width - 2 * spin || (triplet != 0 && (n / 2) % 2 != spin % 2) {
                continue;
            }
            n
        } else if spin == 0 && triplet != 0 && saved % 4 != 0 {
            let mut n = if requested < 0 {
                (width / 2) & !1
            } else {
                requested
            };
            if n % 4 != 0 {
                n = 0;
            }
            if n == 0 && empty_zero != 0 {
                n = 4;
            }
            if n > width {
                break;
            }
            n
        } else {
            saved
        };
        let limit = if n == 0 || n == width { 1 } else { 100 };
        for _ in 0..limit {
            if lead {
                initial_draw(row, width / 2, spin, n, &mut rng);
                *cursors.at(w) = rng.index;
            }
            sync();
            let ip = wave.row_ip(row, n);
            if lead {
                *state = status(ip);
            }
            sync();
            if *state == 1 {
                return;
            }
            if *state < 0 {
                if lead {
                    atomic_or(error, 1);
                }
                return;
            }
            sync();
        }
    }
    if lead {
        atomic_or(error, 4);
    }
}

unsafe fn local(row: *mut i32, ns: i32, rng: &mut Draw) -> f64 {
    let n = *row;
    let m = n / 2;
    let labels = row.at(1);
    let mask = labels.at(2 * ns);
    let u = uniform(rng.word());
    if m != 0 && m < ns && u < 0.5 {
        let offset = rng.below(2) * ns;
        let from = offset + kth(mask.at(offset), ns, 1, rng.below(m));
        let to = offset + kth(mask.at(offset), ns, 0, rng.below(ns - m));
        *labels.at(kth(labels, n, from, 0)) = to;
        *mask.at(from) = 0;
        *mask.at(to) = 1;
        return 1.;
    }
    let add = m == 0 || (m < ns && u < 0.75);
    let from = if add { ns - m } else { m };
    let to = ns - from + 1;
    let up = kth(mask, ns, (!add) as i32, rng.below(from));
    let down = ns + kth(mask.at(ns), ns, (!add) as i32, rng.below(from));
    *mask.at(up) = add as i32;
    *mask.at(down) = add as i32;
    if add {
        *labels.at(n) = up;
        *labels.at(n + 1) = down;
        *row += 2;
    } else {
        let a = kth(labels, n, up, 0);
        let b = kth(labels, n, down, 0);
        swap_cell(labels.at(max(a, b)), labels.at(n - 1));
        swap_cell(labels.at(min(a, b)), labels.at(n - 2));
        *labels.at(n - 1) = -1;
        *labels.at(n - 2) = -1;
        *row -= 2;
    }
    let r = from as f64 / to as f64;
    let probability = |k| if k == ns { 1. } else { 0.25 };
    (probability(to) / probability(from)) * r * r
}

/// A zero ratio means the bridge is unavailable. This consumes neither
/// selection words nor an acceptance word.
unsafe fn anti(row: *mut i32, ns: i32, spin: i32, rng: &mut Draw) -> f64 {
    if spin < 0 {
        return local(row, ns, rng);
    }
    let bridge = uniform(rng.word()) * 64.;
    let mask = row.at(1 + 2 * ns);
    let mut ratio = 1.;
    if bridge < 1. {
        let mut remaining = ns;
        for i in 0..2 * ns {
            let taken = rng.below(2 * ns - i) < remaining;
            remaining -= taken as i32;
            *mask.at(i) = (if i < ns { taken } else { !taken }) as i32;
        }
    } else if bridge < 17. {
        let add = bridge < 9.;
        let available = if add { ns - *row / 2 } else { *row / 2 };
        if available < 2 {
            return 0.;
        }
        let other = ns - available;
        let r =
            (available as f64 / (other + 2) as f64) * ((available - 1) as f64 / (other + 1) as f64);
        ratio = r * r;
        for s in 0..2 {
            let occ = mask.at(s * ns);
            let a = rng.below(available);
            let b = rng.below(available - 1);
            let i = kth(occ, ns, (!add) as i32, a);
            let j = kth(occ, ns, (!add) as i32, b + (b >= a) as i32);
            *occ.at(i) = add as i32;
            *occ.at(j) = add as i32;
        }
    } else if spin > 0 && bridge < 25. {
        let (mut up, mut down) = (0, 0);
        for i in 0..ns {
            up += (*mask.at(i) != 0 && *mask.at(i + ns) == 0) as i32;
            down += (*mask.at(i) == 0 && *mask.at(i + ns) != 0) as i32;
        }
        if up == 0 || down == 0 {
            return 0.;
        }
        let mut a = rng.below(up);
        let mut b = rng.below(down);
        for i in 0..ns {
            if *mask.at(i) == *mask.at(i + ns) {
                continue;
            }
            let counter = if *mask.at(i) != 0 { &mut a } else { &mut b };
            if *counter == 0 {
                swap_cell(mask.at(i), mask.at(i + ns));
            }
            *counter -= 1;
        }
    } else {
        return local(row, ns, rng);
    }
    order(row, 2 * ns);
    ratio
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_step(
    current: *const i32,
    candidate: *mut i32,
    probabilities: *mut f64,
    moves: *mut i32,
    tape: *const u32,
    capacity: i32,
    cursors: *mut i32,
    error: *mut i32,
    width: i32,
    walkers: i32,
    spin: i32,
    fresh: *const i32,
    warm_group: i32,
) {
    let w = thread_index();
    if w >= walkers as usize {
        return;
    }
    if warm_group >= 0 && *fresh.at(w + 1) != warm_group {
        // This walker needs no extra sweep. Leave its row and cursor untouched.
        copy_row(current, candidate, width, w);
        *probabilities.at(2 * w) = 0.;
        *probabilities.at(2 * w + 1) = 1.;
        return;
    }
    let mut rng = Draw {
        words: tape.at(w),
        stride: walkers as usize,
        capacity,
        index: *cursors.at(w),
        error,
    };
    if spin == -2 {
        let words = [rng.word(), rng.word(), rng.word(), rng.word()];
        general_move(current, candidate, moves, probabilities, words, width, w);
    } else {
        let row = copy_row(current, candidate, width, w);
        let ratio = anti(row, width / 2, spin, &mut rng);
        *probabilities.at(2 * w) = ratio;
        *probabilities.at(2 * w + 1) = if ratio == 0. { 1. } else { uniform(rng.word()) };
    }
    *cursors.at(w) = rng.index;
}
