//! An entry can disappear in the *update*, even if both the input and
//! the resulting inverse are normal (#1515). When a uniformly tiny row
//! meets a very large pivot, try C = D A D before elimination. Use binary
//! shifts of opposite signs, with det(D) = 1, so both Pfaffians have the
//! same range. The input must round-trip component by component.

use super::*;

pub(super) mod cycle;
mod path;

#[inline(always)]
fn small<T: PfScalar>() -> f64 {
    ldexp(1.0, 1 - T::Real::MAX_EXPONENT / 2)
}

#[inline(always)]
pub(super) fn tiny_edge<T: PfScalar>(x: T) -> bool {
    let y = x.max_component();
    y > 0.0 && y < small::<T>()
}

/// A finite reciprocal does not guarantee that C P + X Y retains
/// a one-ulp perturbation. Raise both sides of X/P by the same power
/// of two. Even the smallest subnormal becomes normal, and neither
/// scaled component can reach one.
#[inline(always)]
pub(super) fn raise_tiny_pair<T: PfScalar>(x: T, p: T) -> Option<(T, T)> {
    if !tiny_edge(x) || !tiny_edge(p) {
        return None;
    }
    let scale = T::from_real(1.0 / small::<T>());
    Some((x * scale, p * scale))
}

// Up to 1024 rows. Low raises a row and high shrinks it. Membership
// in both is reserved for the double raise beside a large leaf.
// Store the signed shifts in the temporary seed bitset. The batched
// reference solve uses its own dynamic pivot scratch throughout.
const WORDS: i32 = 32;
const CONNECTED: i32 = i32::MIN;
const PLAN: i32 = WORDS - 3;
const _: () = assert!(3 * dense::PAIRED_WARPS <= PLAN);

#[inline(always)]
unsafe fn tags() -> Sets {
    let (values, high) = dense::pivot_scratch();
    let seeds = values.cast::<i32>();
    Sets {
        low: seeds.at(WORDS),
        high,
        seeds,
    }
}

#[inline(always)]
unsafe fn shift(i: i32) -> i32 {
    let Sets { low, high, seeds } = tags();
    if contains(low, i) {
        *seeds.at(PLAN) * (1 + i32::from(contains(high, i)))
    } else if contains(high, i) {
        *seeds.at(PLAN + 1)
    } else {
        0
    }
}

#[inline(always)]
fn power<T: PfScalar>(k: i32) -> T {
    // Each power of two lies within the normal exponent range.
    T::from_real(f64::from_bits(((1023 + k) as u64) << 52))
}

#[inline(always)]
unsafe fn count(rows: *const i32, n: i32) -> u32 {
    let mut sum = 0;
    for j in 0..(n + 31) / 32 {
        sum += (*rows.at(j)).count_ones();
    }
    sum
}

#[inline(always)]
unsafe fn contains(rows: *const i32, i: i32) -> bool {
    *rows.at(i >> 5) & (1 << (i & 31)) != 0
}
#[inline(always)]
unsafe fn mark(rows: *mut i32, i: i32) {
    atomic_or(rows.at(i >> 5), 1 << (i & 31));
}

/// The upper triangle is authoritative for both layouts.
#[derive(Clone, Copy)]
struct Matrix<T> {
    a: *const T,
    n: i32,
}

impl<T: PfScalar> Matrix<T> {
    #[inline(always)]
    unsafe fn edge(self, i: i32, j: i32) -> T {
        product::edge(self.a, self.n, i, j)
    }

    /// Largest off-diagonal entry, optionally excluding a second column.
    #[inline(always)]
    unsafe fn peak(self, i: i32, except: i32) -> (T, i32) {
        let mut best = (T::ZERO, i);
        for j in 0..self.n {
            if j != i && j != except {
                let x = self.edge(i, j);
                if x.max_component() > best.0.max_component() {
                    best = (x, j);
                }
            }
        }
        best
    }

    /// Screen both ends of a large pivot. If a numerator on *each*
    /// side would be subnormal after division, reversing the traversal
    /// just changes which multiplier is lost.
    unsafe fn classify(self, sets: Sets, order: &mut panel::Order) -> Option<(bool, bool)> {
        let n = self.n;
        let limit = T::Real::MAX_EXPONENT;
        let mut bad = false;
        let mut candidate = false;
        let mut front = false;
        let mut back = false;
        let mut before = false;
        let mut after = false;
        for i in block_range(0, n) {
            let mut peak = T::ZERO;
            let mut degree = 0;
            let mut other = i;
            for j in 0..n {
                if i != j {
                    let x = self.edge(i, j);
                    bad |= !x.finite();
                    if x.max_component() > peak.max_component() {
                        peak = x;
                        other = j;
                    }
                    degree += i32::from(x != T::ZERO);
                }
            }
            if degree > 1 && peak.max_component() < small::<T>() {
                candidate = true;
                mark(sets.seeds, i);
            } else if peak.max_component() > ldexp(1., limit / 2) && peak.axial() {
                let threshold = peak.max_component() * ldexp(1., 2 - limit);
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let x = self.edge(i, j);
                    if x.nonzero_below(threshold) {
                        before |= j < min(i, other);
                        after |= j > max(i, other);
                        // A competing numerator may still require the original
                        // order after a different, tiny row is raised (#1467).
                        if !tiny_edge(x) {
                            front |= j < min(i, other);
                            back |= j > max(i, other);
                        }
                    }
                }
            }
        }
        if sync_or(bad) {
            return None;
        }
        let both = sync_or(before) && sync_or(after);
        if !sync_or(candidate) && !both {
            return None;
        }
        let (left, right) = (sync_or(front), sync_or(back));
        if left != right {
            *order = if left {
                panel::Order::FromStart
            } else {
                panel::Order::FromEnd
            };
        }
        Some((left != right, both))
    }

    /// Lift uniformly tiny rows and non-large neighbors together. Shrink
    /// only adjacent large rows. Moving an unrelated pivot can spoil a
    /// different component of the inverse.
    unsafe fn group(self, sets: Sets) {
        for large in [false, true] {
            let (source, target) = if large {
                (sets.low, sets.high)
            } else {
                (sets.seeds, sets.low)
            };
            for i in block_range(0, self.n) {
                let mut adjacent = !large && contains(source, i);
                let mut peak = 0.;
                for j in 0..self.n {
                    if i != j {
                        let x = self.edge(i, j);
                        adjacent |= x != T::ZERO && contains(source, j);
                        peak = fmax(peak, x.max_component());
                    }
                }
                if adjacent && (peak >= ldexp(1., T::Real::MAX_EXPONENT / 4)) == large {
                    mark(target, i);
                }
            }
            sync();
        }
    }

    /// For one large axial edge flanked by two risky numerators,
    /// raise their opposite endpoints and shrink the two endpoints
    /// of the pivot. The two numerators are unchanged, the denominator
    /// falls by twice the shift, and det(D) stays one.
    unsafe fn flanked<const FULL: bool>(
        self,
        sets: Sets,
        width: i32,
        order: &mut i32,
    ) -> Option<(i32, i32)> {
        let (mut i, mut j) = (0, 1);
        let mut peak = self.edge(i, j).max_component();
        for c in 1..self.n {
            for r in 0..c {
                let x = self.edge(r, c).max_component();
                if x > peak {
                    peak = x;
                    i = r;
                    j = c;
                }
            }
        }
        if peak < ldexp(1., 2 * width) || !self.edge(i, j).axial() {
            return None;
        }
        let threshold = peak * ldexp(1., 2 - T::Real::MAX_EXPONENT);
        let mut first = None;
        let mut last = None;
        for k in 0..self.n {
            if k == i || k == j {
                continue;
            }
            if self.edge(i, k).nonzero_below(threshold) || self.edge(j, k).nonzero_below(threshold)
            {
                if k < i && first.is_none() {
                    first = Some(k);
                } else if k > j && last.is_none() {
                    last = Some(k);
                } else {
                    return None;
                }
            }
        }
        let (before, after) = (first?, last?);
        // Leave the shifted pivot above unit magnitude. Raising by
        // only the missing quotient bits can still lose a later
        // tridiagonal product or a cancellation in the opposite solve.
        let step = if T::Real::MAX_EXPONENT == f64::MAX_EXP {
            width
        } else {
            min(54, (product::split(peak).1 - 2) / 2)
        };
        // A path outside the pivot can contribute an arbitrarily
        // small cofactor between the lifted rows. The path a,u,b
        // contributes u/(a*b), and even u can itself be a Schur
        // complement. Keep the original solve in this case.
        if self.connected_outside(sets, i, j, before, after) {
            *sets.low = i;
            *sets.low.at(1) = j;
            *sets.low.at(2) = before;
            *sets.low.at(3) = after;
            *order = CONNECTED;
            return Some((0, 0));
        }
        // Start on the side with just one exterior edge. Forming
        // the update from the double connection first can round the
        // two contributions to the last subnormal independently.
        let single = |k| self.edge(i, k) == T::ZERO || self.edge(j, k) == T::ZERO;
        *order = i32::from(single(before)) - i32::from(single(after));
        // If the two rows each meet just one endpoint, look for a
        // side without any other contact. The corresponding two
        // multiplier columns cannot make a rank-two update there.
        // The lone multiplier can still enter the inverse recurrence.
        if *order == 0 && single(before) {
            let isolated = |k, lo, hi| {
                (lo..hi).all(|r| {
                    r == k
                        || r == i
                        || r == j
                        || (self.edge(r, i) == T::ZERO && self.edge(r, j) == T::ZERO)
                })
            };
            *order = i32::from(isolated(after, i + 1, self.n)) - i32::from(isolated(before, 0, j));
        }
        sets.clear();
        mark(sets.high, i);
        mark(sets.high, j);
        // A second product by a shrunken edge can cost another
        // factor d before division by a small terminal pair. Give
        // both raises to the exposed row if all its entries are
        // bounded. Leave the shrunken pivot above one.
        if T::Real::MAX_EXPONENT == f64::MAX_EXP && *order != 0 {
            let (k, p) = if *order > 0 {
                (after, before)
            } else {
                (before, after)
            };
            let outer_peak = self.peak(k, k).0.max_component();
            let bounded = outer_peak <= 1.;
            if !single(k) && single(p) {
                if let Some((code, leaf)) = self.pivot_path::<FULL>(sets, (i, j), k, p) {
                    if bounded {
                        *order = code;
                    } else if let Some(r) = leaf {
                        if self.edge(i, k).max_component() <= 1.
                            && self.edge(j, k).max_component() <= 1.
                            && self.peak(p, p).0.max_component() <= 1.
                        {
                            let d = path::leaf_step::<FULL>(peak, outer_peak);
                            if d > 0 {
                                // The leaf and both pivot rows donate one
                                // shift each. Leave the edge at p unchanged.
                                mark(sets.low, p);
                                mark(sets.low, k);
                                mark(sets.high, k);
                                mark(sets.high, r);
                                *order = code;
                                return Some((d, -d));
                            }
                        }
                    }
                }
            }
            let at_risk = |bits| {
                let bound = threshold * ldexp(1., -bits);
                self.edge(i, k).nonzero_below(bound) || self.edge(j, k).nonzero_below(bound)
            };
            if at_risk(step) && bounded {
                let shift = if at_risk(2 * step) {
                    (product::split(peak).1 - 2) / 2
                } else {
                    step
                };
                // On a single bridge the tail can have an independent
                // inverse entry at k. For edges t,t,g it is -1/g,
                // which a double raise can erase even if t round-trips.
                let donor = if self.edge(i, k) != T::ZERO { i } else { j };
                if !single(k) || self.lift_room(k, donor, 2 * shift) == 2 * shift {
                    mark(sets.low, k);
                    return Some((2 * shift, -shift));
                }
            }
        }
        mark(sets.low, before);
        mark(sets.low, after);
        Some((step, -step))
    }

    /// Check for an indirect path between before and after without
    /// traversing the pivot. The two bitsets are free once the isolated
    /// pivot has been identified. Only the deciding thread uses them.
    unsafe fn connected_outside(self, sets: Sets, i: i32, j: i32, before: i32, after: i32) -> bool {
        sets.clear();
        let (visited, queued) = (sets.low, sets.high);
        mark(visited, i);
        mark(visited, j);
        mark(queued, before);
        loop {
            let mut found = false;
            for w in 0..(self.n + 31) / 32 {
                let pending = *queued.at(w) & !*visited.at(w);
                if pending == 0 {
                    continue;
                }
                found = true;
                let r = 32 * w + pending.trailing_zeros() as i32;
                mark(visited, r);
                for c in 0..self.n {
                    if contains(visited, c) || self.edge(r, c) == T::ZERO {
                        continue;
                    }
                    if c != after {
                        mark(queued, c);
                    } else if r != before {
                        return true;
                    }
                }
            }
            if !found {
                return false;
            }
        }
    }

    /// Raising one row by s also divides each exterior inverse entry
    /// in that row by 2^s. For a path g,b,h ending in the raised row,
    /// protect the cofactor b/(g*h) even when all inputs round-trip.
    unsafe fn lift_room(self, row: i32, donor: i32, mut cap: i32) -> i32 {
        // A small nonzero component of a divisor can also be the
        // only source of one output lane after complex division.
        let divisor = |x: T| {
            let high = product::split(x.max_component()).1;
            high + (high - product::split(x.min_nonzero_component()).1)
        };
        for j in 0..self.n {
            if j == row || j == donor {
                continue;
            }
            let peak = self.peak(j, j).0;
            if peak == T::ZERO {
                continue;
            }
            let room = T::Real::MAX_EXPONENT - 3 - divisor(peak);
            for i in 0..self.n {
                if i == row || i == donor || i == j {
                    continue;
                }
                let h = self.edge(row, i);
                if h == T::ZERO {
                    continue;
                }
                // Both lanes of the numerator must survive the shift.
                let b = self.edge(i, j).min_nonzero_component();
                if b > 0. {
                    cap = min(cap, room + product::split(b).1 - divisor(h));
                }
            }
        }
        max(0, cap)
    }

    /// Choose the shifts in one thread. The seed words are free after
    /// the decision, and can hold the two signed exponents.
    unsafe fn plan<const FULL: bool>(
        self,
        sets: Sets,
        mixed: bool,
        both: bool,
        order: &mut i32,
    ) -> (i32, i32) {
        let Sets { low, high, seeds } = sets;
        let n = self.n;
        let limit = T::Real::MAX_EXPONENT;
        let wide = if limit == f64::MAX_EXP { 640 } else { 96 };
        if both {
            if let Some(shifts) = self.flanked::<FULL>(sets, wide / 2, order) {
                return shifts;
            }
        }
        let down = count(high, n) as i32;
        let up = count(low, n) as i32;
        if down == 0 || up == 0 {
            return (0, 0);
        }
        let single = count(seeds, n) == 1;
        let mut cap = wide / 2;
        let mut direct = None;
        let mut donors = 0;
        let mut first = (0, 0);
        for i in 0..n {
            if !contains(high, i) {
                continue;
            }
            let exponent = product::split(self.peak(i, i).0.max_component()).1 - 1;
            cap = min(cap, exponent - 1);
            if FULL && exponent > first.0 {
                first = (exponent, i);
            }
            if exponent >= wide {
                for j in 0..n {
                    if contains(seeds, j) && self.edge(i, j) != T::ZERO {
                        donors += 1;
                        direct = Some((j, i));
                    }
                }
            }
        }
        // A single very large neighbor can absorb the whole shift.
        // Raising additional rows could shrink B25=−6/f out of range.
        if donors == 1 && single {
            if let Some((row, donor)) = direct {
                sets.clear();
                mark(low, row);
                mark(high, donor);
                let step = self.lift_room(row, donor, wide);
                return (step, -step);
            }
        }
        if single {
            let mut seed = 0;
            for i in 0..n {
                if contains(seeds, i) {
                    seed = i;
                    break;
                }
            }
            let peak = self.peak(seed, seed).0.max_component();
            if !FULL && limit == 128 && up == 2 && down == 2 {
                for donor in 0..n {
                    if contains(high, donor)
                        && self.peak(donor, donor).0.max_component() >= ldexp(1., wide)
                    {
                        *order = if donor < seed { 1 } else { -1 };
                    }
                }
            }
            // Keep a shrunken pivot above a unit neighbor. Two raises
            // bounded by that pivot may still leave the tiny edge below
            // one. Give both shifts to the uniformly tiny row instead.
            if down > 1 && up == 2 && peak < ldexp(1., -2 * cap) {
                sets.only_seed();
                let step = min(cap, wide.checked_div(down).unwrap_or(0));
                return (step * down, -step);
            }
            if up > 2 && down == 1 && (!mixed || FULL) {
                sets.only_seed();
                let width = min(1 - product::split(peak).1, limit - 2);
                return (width, -width);
            }
        }
        if !FULL && mixed {
            return (0, 0);
        }
        let extend = down < up;
        sets.reset_scratch();
        for i in 0..n {
            if contains(high, i) {
                self.donor(sets, i, extend, &mut cap);
            }
        }
        sets.use_scratch();
        // Include both ends of a connected large pair when a net
        // negative shift would shrink an already tiny pivot.
        if extend && (count(high, n) as i32) < up {
            for i in 0..n {
                if contains(high, i) {
                    for j in 0..n {
                        if i != j && self.edge(i, j).max_component() >= ldexp(1., limit / 4) {
                            mark(seeds, j);
                        }
                    }
                }
            }
            sets.use_scratch();
        }
        let down = count(high, n) as i32;
        if up >= 3 && up == down {
            cap = 3 * limit / 8;
        }
        if FULL && mixed {
            for j in 1..n {
                for i in 0..j {
                    let peak = self.edge(i, j).max_component();
                    cap = min(cap, max(0, limit - 2 - product::split(peak).1));
                }
            }
        }
        // With one tiny row and two donors the opposite elimination order
        // can create a small Schur entry, then divide it by the larger
        // pivot. Keep a competing range constraint in its chosen order.
        if FULL && single && !mixed && !both && up == 2 && down == 2 && first.0 >= limit / 2 {
            sets.donor_first(n, first.1, order);
        }
        // up * raise == down * shrink leaves the Pfaffian unchanged.
        let step = cap.checked_div(max(up, down)).unwrap_or(0);
        (down * step, -up * step)
    }
    /// Shrinking just one end of a large edge can erase b/(a*c) on
    /// the incident path a,b,c, even when b itself round-trips. Keep
    /// that quotient normal when possible and shift the other end.
    unsafe fn donor(self, sets: Sets, i: i32, extend: bool, cap: &mut i32) {
        let Sets { low, high, seeds } = sets;
        let limit = T::Real::MAX_EXPONENT;
        let (peak, strongest) = self.peak(i, i);
        let peak = peak.max_component();
        let movable = !extend && !contains(low, strongest) && !contains(high, strongest);
        let mut fragile = false;
        for j in 0..self.n {
            if i == j {
                continue;
            }
            let x = self.edge(i, j);
            if extend && x.max_component() >= ldexp(1., limit / 4) {
                mark(seeds, j);
            }
            if !movable || !contains(low, j) || !tiny_edge(x) {
                continue;
            }
            let other = self.peak(j, i).0.max_component();
            let threshold = peak * ldexp(1., 2 - limit + *cap);
            if x * power::<T>(-*cap) * power::<T>(*cap) != x || x.nonzero_below(threshold * other) {
                fragile = true;
                if other > 0. {
                    // frexp gives upper bounds on the two factors
                    // and a lower bound on the numerator after -1.
                    let room = limit - 3 + product::split(x.min_nonzero_component()).1
                        - product::split(peak).1
                        - product::split(other).1;
                    // A smaller shift must still lift b/a out of the
                    // subnormal range before the first division.
                    let bound = peak * ldexp(1., 2 - limit);
                    if room > 0 && !x.nonzero_below(bound * ldexp(1., -2 * room)) {
                        *cap = min(*cap, room);
                    }
                }
            }
        }
        mark(seeds, if fragile { strongest } else { i });
    }
}

#[derive(Clone, Copy)]
struct Sets {
    low: *mut i32,
    high: *mut i32,
    seeds: *mut i32,
}

impl Sets {
    unsafe fn clear(self) {
        for j in 0..WORDS {
            *self.low.at(j) = 0;
            *self.high.at(j) = 0;
        }
    }
    unsafe fn only_seed(self) {
        for j in 0..WORDS {
            *self.low.at(j) = *self.seeds.at(j);
        }
    }
    unsafe fn reset_scratch(self) {
        for j in 0..WORDS {
            *self.seeds.at(j) = 0;
        }
    }
    unsafe fn use_scratch(self) {
        for j in 0..WORDS {
            *self.high.at(j) = *self.seeds.at(j);
        }
    }
}

/// The strict upper triangle is authoritative. The resident solver
/// also consumes its negative transpose, so it needs both triangles.
#[inline(never)]
unsafe fn prepare<T: PfScalar, const FULL: bool>(
    a: *mut T,
    n: i32,
    order: &mut panel::Order,
) -> bool {
    if !(6..=1024).contains(&n) {
        return false;
    }
    let sets = tags();
    for j in block_range(0, WORDS) {
        *sets.low.at(j) = 0;
        *sets.high.at(j) = 0;
        *sets.seeds.at(j) = 0;
    }
    sync();
    let matrix = Matrix { a, n };
    let Some((mixed, both)) = matrix.classify(sets, order) else {
        return false;
    };
    matrix.group(sets);
    let mut scaled = false;
    let mut connected = false;
    if tid() == 0 {
        let mut side = 0;
        let (raise, shrink) = matrix.plan::<FULL>(sets, mixed, both, &mut side);
        *sets.seeds.at(PLAN + 2) = side;
        *sets.seeds.at(PLAN) = raise;
        *sets.seeds.at(PLAN + 1) = shrink;
        scaled = raise != 0;
        connected = side == CONNECTED;
    }
    // Publish the plan without rereading a slot that an unscaled block's
    // first pivot reduction can immediately overwrite.
    if !sync_or(scaled) {
        if (FULL || *order == panel::Order::Unchanged) && sync_or(connected) {
            *order = panel::Order::ScaledRows;
        }
        return false;
    }
    let mut bad = false;
    for (index, i, j) in plane_cells(n) {
        if i < j {
            let k = shift(i) + shift(j);
            let x = *a.at(index);
            let y = x * power::<T>(k);
            bad |= y * power::<T>(-k) != x;
        }
    }
    if sync_or(bad) {
        return false;
    }
    {
        let side = *sets.seeds.at(PLAN + 2);
        if side != 0 {
            *order = if side > 0 {
                panel::Order::FromStart
            } else {
                panel::Order::FromEnd
            };
        }
    }
    for (index, i, j) in plane_cells(n) {
        if i < j {
            let y = *a.at(index) * power::<T>(shift(i) + shift(j));
            *a.at(index) = y;
            if FULL {
                *a.at(j + i * n) = -y;
            }
        }
    }
    sync();
    true
}

/// A large pivot in another component can still require the opposite
/// order after balancing. If the changed entries mask a risky quotient,
/// keep its original ordering to also protect the following product.
#[inline(always)]
pub(super) unsafe fn ordered<T: PfScalar, const FULL: bool>(
    a: *mut T,
    scratch: *mut T,
    n: i32,
) -> (panel::Order, bool) {
    let double = T::Real::MAX_EXPONENT == f64::MAX_EXP;
    let mut first = if double {
        panel::direct_order(a, n)
    } else {
        panel::Order::Unchanged
    };
    if !prepare::<T, FULL>(a, n, &mut first) {
        return (first, false);
    }
    if double && path::mapped() {
        path::apply::<T, FULL, false>(a, scratch, n);
        // The path is already in the elimination order of this solver.
        return (panel::Order::Unchanged, true);
    }
    let next = panel::direct_order(a, n);
    (
        if next == panel::Order::Unchanged {
            first
        } else {
            next
        },
        true,
    )
}

/// Restore physical row labels before using the stored singleton
/// constraints or the row scales. Only balanced planes carry a plan.
#[inline(always)]
pub(super) unsafe fn restore_order<T: PfScalar>(out: *mut T, scratch: *mut T, n: i32) {
    if T::Real::MAX_EXPONENT == f64::MAX_EXP && path::mapped() {
        path::apply::<T, true, true>(out, scratch, n);
    }
}

/// Return A^-1 = D C^-1 D. Underflow here is rounding of the final
/// component, not of a multiplier that still has to be amplified.
#[inline(never)]
pub(super) unsafe fn restore<T: PfScalar>(out: *mut T, n: i32) -> bool {
    let mut bad = false;
    sync();
    for (index, i, j) in plane_cells(n) {
        let k = if i == j { 0 } else { shift(i) + shift(j) };
        let y = *out.at(index) * power::<T>(k);
        bad |= !y.finite();
        *out.at(index) = y;
    }
    !sync_or(bad)
}
