//! General-orbital proposal and commit from mVMC 1.5.0 vmcmake_gc.c.

use super::*;

#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
enum Move {
    Hop,
    Add,
    Remove,
}

#[inline(always)]
pub(super) fn uniform(word: u32) -> f64 {
    word as f64 * (1. / 4_294_967_296.)
}

fn probability(movement: Move, n: i32, orbitals: i32) -> f64 {
    let hop = if n > 0 && n < orbitals { 0.5 } else { 0. };
    let add = if orbitals - n >= 2 { 0.25 } else { 0. };
    let remove = if n >= 2 { 0.25 } else { 0. };
    let total = hop + add + remove;
    let weight = match movement {
        Move::Hop => hop,
        Move::Add => add,
        Move::Remove => remove,
    };
    weight / total
}

fn choose_two(n: i32) -> f64 {
    0.5 * n as f64 * (n - 1) as f64
}

pub(super) unsafe fn kth(mask: *const i32, n: i32, value: i32, mut k: i32) -> i32 {
    for i in 0..n {
        if *mask.at(i) == value {
            if k == 0 {
                return i;
            }
            k -= 1;
        }
    }
    -1
}

/// General proposals take a simple remainder, unlike the antiparallel
/// sampler. The chosen move has at least `bound` > 0 available labels.
#[inline(always)]
pub(super) unsafe fn modulo(word: u32, bound: i32) -> i32 {
    (word % NonZeroU32::new_unchecked(bound as u32)) as i32
}

pub(super) unsafe fn copy_row(
    current: *const i32,
    candidate: *mut i32,
    width: i32,
    w: usize,
) -> *mut i32 {
    let offset = row_offset(w, width);
    let row = candidate.at(offset);
    for i in 0..1 + 2 * width {
        *row.at(i) = *current.at(offset + i as usize);
    }
    row
}

pub(super) unsafe fn general_move(
    current: *const i32,
    candidate: *mut i32,
    moves: *mut i32,
    probabilities: *mut f64,
    words: [u32; 4],
    orbitals: i32,
    w: usize,
) {
    let row = copy_row(current, candidate, orbitals, w);
    let n = *row;
    let empty = orbitals - n;
    let ordered = row.at(1);
    let occupation = ordered.at(orbitals);
    let u = uniform(words[0]);
    let hop = probability(Move::Hop, n, orbitals);
    let add = probability(Move::Add, n, orbitals);
    let (movement, a, b, ratio) = if u < hop {
        let a = modulo(words[1], n);
        let b = kth(occupation, orbitals, 0, modulo(words[2], empty));
        *occupation.at(*ordered.at(a)) = 0;
        *occupation.at(b) = 1;
        *ordered.at(a) = b;
        (Move::Hop, a, b, 1.)
    } else {
        let adding = u < hop + add;
        let count = if adding { empty } else { n };
        let first = modulo(words[1], count);
        let second = modulo(words[2], count - 1);
        let second = second + (second >= first) as i32;
        let (a, b) = (min(first, second), max(first, second));
        if adding {
            let a = kth(occupation, orbitals, 0, a);
            let b = kth(occupation, orbitals, 0, b);
            *ordered.at(n) = a;
            *ordered.at(n + 1) = b;
            *occupation.at(a) = 1;
            *occupation.at(b) = 1;
            *row = n + 2;
            let ratio = (probability(Move::Remove, n + 2, orbitals) / add)
                * (choose_two(empty) / choose_two(n + 2));
            (Move::Add, a, b, ratio)
        } else {
            // Move the second removal to the tail first. The endpoint
            // Pfaffian depends on this ordering.
            swap_cell(ordered.at(b), ordered.at(n - 1));
            swap_cell(ordered.at(a), ordered.at(n - 2));
            *occupation.at(*ordered.at(n - 2)) = 0;
            *occupation.at(*ordered.at(n - 1)) = 0;
            *ordered.at(n - 2) = -1;
            *ordered.at(n - 1) = -1;
            *row = n - 2;
            let ratio = (probability(Move::Add, n - 2, orbitals)
                / probability(Move::Remove, n, orbitals))
                * (choose_two(n) / choose_two(empty + 2));
            (Move::Remove, a, b, ratio)
        }
    };
    let selected = moves.at(3 * w);
    *selected = movement as i32;
    *selected.at(1) = a;
    *selected.at(2) = b;
    *probabilities.at(2 * w) = ratio;
    *probabilities.at(2 * w + 1) = uniform(words[3]);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_general_propose(
    current: *const i32,
    candidate: *mut i32,
    moves: *mut i32,
    probabilities: *mut f64,
    tape: *const u32,
    orbitals: i32,
    walkers: i32,
) {
    let w = thread_index();
    if w < walkers as usize {
        let words = *tape.at(4 * w).cast::<[u32; 4]>();
        general_move(current, candidate, moves, probabilities, words, orbitals, w);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_general_commit(
    current: *mut i32,
    candidate: *const i32,
    probabilities: *const f64,
    endpoints: *const f64,
    decisions: *mut i32,
    orbitals: i32,
    walkers: i32,
) {
    let w = thread_index();
    if w >= walkers as usize {
        return;
    }
    let [old_re, old_im, new_re, new_im, projection] = *endpoints.at(5 * w).cast::<[f64; 5]>();
    let ratio = *probabilities.at(2 * w);
    let draw = *probabilities.at(2 * w + 1);
    // C distinguishes an exactly zero candidate from invalid endpoint data.
    let decision = decisions.at(w);
    if !old_re.is_finite() || !old_im.is_finite() || !new_im.is_finite() || !projection.is_finite()
    {
        *decision = -1;
        return;
    }
    if !new_re.is_finite() {
        *decision = if new_re < 0. { 0 } else { -1 };
        return;
    }
    let log_weight = 2. * (projection + new_re - old_re) + log(ratio);
    if log_weight.is_nan() {
        *decision = -1;
        return;
    }
    let accepted = log_weight >= 0. || draw == 0. || log(draw) < log_weight;
    *decision = accepted as i32;
    if accepted {
        copy_row(candidate, current, orbitals, w);
    }
}
