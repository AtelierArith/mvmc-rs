//! Local first and second powers and the first-step support diagnostics.
use super::*;
use core::ptr::null;

// H = D + T. Emit T T or T G on the original configuration. The Green
// evaluator applies the right string first, through intermediate nodes.
// Use two inline triples or pack spin-site pairs after the full header tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_products(
    tile: *mut i32,
    ops: *const i32,
    nd: i32,
    nt: i32,
    right: i32,
    ns: i32,
    first: i32,
    count: i32,
) {
    let k = thread_index();
    if k >= count || nt <= 0 {
        return;
    }
    let t = first + k;
    let left = ops.at(offset(nd + t % nt, 7));
    let rhs = ops.at(offset(right + t / nt, 7));
    let header = tile.at(7 * k);
    let pairs = *left.at(6) + *rhs.at(6);
    if pairs == 2 {
        for a in 0..3 {
            *header.at(a) = *left.at(a);
            *header.at(3 + a) = *rhs.at(a);
        }
        *header.at(6) = 2;
    } else {
        *header = 8 * k;
        *header.at(6) = -pairs;
        let payload = tile.at(7 * count + 8 * k);
        for a in 0..pairs {
            let pair = if a < *left.at(6) {
                left.at(3 * a)
            } else {
                rhs.at(3 * (a - *left.at(6)))
            };
            *payload.at(2 * a) = *pair + ns * *pair.at(2);
            *payload.at(2 * a + 1) = *pair.at(1) + ns * *pair.at(2);
        }
    }
}

// Extra guided output follows the ordinary 16 moments and 16 block pairs.
// One thread preserves C's walker order for the diagnostic sums and extrema.
// Keep the pre-measurement guide separate from the refactored amplitude.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_guide_weights(
    stats: *mut f64,
    weights: *mut f64,
    saved: *const f64,
    projection: *const f64,
    overlap: *mut f64,
    pf: *const f64,
    qp: *const f64,
    valid: *const i32,
    floor_scale: f64,
    nq: i32,
    walkers: i32,
    window: i32,
    error: *const i32,
) {
    if *error != 0 {
        return;
    }
    if window == 0 {
        for i in 0..8 {
            *stats.at(i) = 0.0;
        }
        *stats.at(6) = f64::INFINITY;
    }
    for w in 0..walkers {
        *stats += 1.0;
        let mut a = 0.0;
        let mut ready = true;
        for q in 0..nq {
            let j = w * nq + q;
            ready &= *valid.at(j) != 0;
            a += (*qp.at(q) * *pf.at(j)).abs();
        }
        let p = (*overlap.at(w)).abs();
        *weights.at(w) = 0.0;
        // Supply the shared Green kernel a harmless denominator on skipped
        // rows, including exact nodes. The ratios never enter a reduction.
        if !ready {
            *stats.at(3) += 1.0;
            *overlap.at(w) = 1.0;
            continue;
        }
        if p < floor_scale * a {
            *stats.at(1) += 1.0;
        }
        if p == 0.0 {
            *stats.at(2) += 1.0;
            *stats.at(6) = 0.0;
            *overlap.at(w) = 1.0;
            continue;
        }
        let x = *projection.at(w);
        let weight = exp(2.0 * (log(p) + x) - 2.0 * (*saved.at(w) + x));
        if weight <= 0.0 || !weight.is_finite() {
            *stats.at(3) += 1.0;
            *overlap.at(w) = 1.0;
            continue;
        }
        *weights.at(w) = weight;
        *stats.at(4) += weight;
        *stats.at(5) += weight * weight;
        *stats.at(6) = fmin(*stats.at(6), weight);
        *stats.at(7) = fmax(*stats.at(7), a / p);
    }
}

// Number only valid rows. In split bins the two shards alternate in
// window-major order, so each device needs just the peer's window counts.
#[inline(always)]
unsafe fn support_blocks(
    out: *mut f64,
    rows: *const f64,
    walkers: i32,
    steps: i32,
    complex_mode: i32,
    counts: *const i32,
    rank: i32,
) {
    let stride = 3 + complex_mode;
    let (mut local, mut other) = (0, 0);
    let peer = if counts.is_null() {
        for k in 0..walkers * steps {
            local += i32::from(*rows.at(offset(k, stride)) > 0.0);
        }
        null()
    } else {
        let peer = counts.at((1 - rank) * steps);
        for t in 0..steps {
            local += *counts.at(rank * steps + t);
            other += *peer.at(t);
        }
        peer
    };
    let count = local + other;
    let blocks = min(count / 8, 16);
    *out.at(56) = f64::from(local);
    for k in 57..75 {
        *out.at(k) = 0.0;
    }
    for k in 16..48 {
        *out.at(k) = 0.0;
    }
    if blocks < 4 {
        return;
    }
    let mut ordinal = 0;
    for t in 0..steps {
        if !peer.is_null() && rank != 0 {
            ordinal += *peer.at(t);
        }
        for w in 0..walkers {
            let row = rows.at((offset(t, walkers) + w as usize) * stride as usize);
            let weight = *row;
            if weight == 0.0 {
                continue;
            }
            let b = (i64::from(ordinal) * i64::from(blocks) / i64::from(count)) as i32;
            ordinal += 1;
            *out.at(57) += weight;
            *out.at(58) += weight * weight;
            *out.at(59 + b) += weight;
            *out.at(16 + 2 * b) += *row.at(1);
            *out.at(17 + 2 * b) += *row.at(2);
            if complex_mode != 0 {
                *out.at(76 + b) += *row.at(3);
            }
        }
        if !peer.is_null() && rank == 0 {
            ordinal += *peer.at(t);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_split_support(
    out: *mut f64,
    rows: *const f64,
    walkers: i32,
    steps: i32,
    complex_mode: i32,
    counts: *const i32,
    rank: i32,
    error: *const i32,
) {
    if *error == 0 {
        support_blocks(out, rows, walkers, steps, complex_mode, counts, rank);
    }
}

// Guided H2 failures remove only the QQQQ and support rows (vmccal.c).
// FSZ and BackFlow failures remove the entire sample before summation.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_weighted_rows(
    out: *mut f64,
    weights: *mut f64,
    total: *mut f64,
    rows: *mut f64,
    powers: *mut f64,
    walkers: i32,
    window: i32,
    steps: i32,
    error: *mut i32,
    check_rows: i32,
    inject: i32,
    complex_mode: i32,
    real_bf_fsz: i32,
    drift: *mut f64,
    guided: i32,
    counts: *mut i32,
    rank: i32,
) {
    if *error != 0 {
        return;
    }
    let stats = out.at(48);
    // Complex storage adds Im M02 for the bin and for each of its 16 blocks.
    let stride = 3 + complex_mode;
    let imag = out.at(75);
    if complex_mode != 0 && window == 0 {
        for i in 0..17 {
            *imag.at(i) = 0.0;
        }
    }
    if guided == 0 && window == 0 {
        for i in 0..8 {
            *stats.at(i) = 0.0;
        }
    }
    let mut valid = 0;
    *total = 0.0;
    for w in 0..walkers {
        let row = rows.at((offset(window, walkers) + w as usize) * stride as usize);
        *row = 0.0;
        let weight = *weights.at(w);
        if weight == 0.0 {
            continue;
        }
        let a = offset(w, 2 * (1 + complex_mode));
        let b = a + (1 + complex_mode) as usize;
        let h1 = *powers.at(a);
        let mut h2 = *powers.at(b);
        let (mut im1, mut im2) = if complex_mode != 0 {
            (*powers.at(a + 1), *powers.at(b + 1))
        } else {
            (0.0, 0.0)
        };
        if !h1.is_finite() || !im1.is_finite() {
            if check_rows == 0 {
                *stats.at(3) += 1.0;
            }
            *weights.at(w) = 0.0;
            continue;
        }
        if check_rows != 0 {
            if weight == -2.0 {
                atomic_cas(error, 0, RESIDENT_REBUILD);
                return;
            }
            *stats += 1.0;
            if window * walkers + w == inject {
                if complex_mode != 0 {
                    im2 = f64::NAN;
                } else {
                    h2 = f64::NAN;
                }
            }
            if weight < 0.0 || !h2.is_finite() || !im2.is_finite() {
                // C reports the first three rejected ordinals and reasons.
                if *stats.at(1) < 3.0 {
                    let pos = 2 + 2 * (*stats.at(1) as i32);
                    *stats.at(pos) = f64::from(window * walkers + w);
                    *stats.at(pos + 1) = f64::from(i32::from(weight == -1.0));
                }
                if !drift.is_null() {
                    *drift.at(if weight == -1.0 { 6 } else { 7 }) += 1.0;
                }
                *stats.at(1) += 1.0;
                *weights.at(w) = 0.0;
                continue;
            }
            if real_bf_fsz != 0 {
                if im1.abs() > 1e-10 + 1e-9 * h1.abs() || im2.abs() > 1e-10 + 1e-9 * h2.abs() {
                    atomic_cas(error, 0, RESIDENT_BF_IMAG);
                    return;
                }
                im1 = 0.0;
                im2 = 0.0;
                *powers.at(a + 1) = 0.0;
                *powers.at(b + 1) = 0.0;
            }
        }
        *total += weight;
        if !h2.is_finite() || !im2.is_finite() {
            if guided == 0 {
                atomic_cas(error, 0, RESIDENT_ENERGY);
                return;
            }
            *stats.at(3) += 1.0;
            continue;
        }
        *row = weight;
        valid += 1;
        *row.at(1) = weight * h2;
        *row.at(2) = weight * h1 * h1;
        if complex_mode != 0 {
            *row.at(2) += weight * im1 * im1;
            *row.at(3) = weight * im2;
            *imag += *row.at(3);
        }
    }
    if !counts.is_null() {
        *counts.at(rank * steps + window) = valid;
    } else if window + 1 == steps {
        support_blocks(out, rows, walkers, steps, complex_mode, null(), 0);
    }
}

/// The real and complex power kernels use the same density terms and
/// accumulator order. Third powers explicitly promote real terms to complex.
pub(super) trait Moment: Field + ResidentScalar {
    fn as_complex(self) -> Complex;
    fn from_complex(value: Complex) -> Self;
}

impl Moment for f64 {
    #[inline(always)]
    fn as_complex(self) -> Complex {
        rc(self, 0.0)
    }
    #[inline(always)]
    fn from_complex(value: Complex) -> Self {
        value.re
    }
}
impl Moment for Complex {
    #[inline(always)]
    fn as_complex(self) -> Complex {
        self
    }
    #[inline(always)]
    fn from_complex(value: Complex) -> Self {
        value
    }
}

// Normal triples store sites and a common spin. FSZ triples already
// contain spin-site indices and have zero in the spin field. Apply both
// changes before evaluating products at shared sites.
#[inline(always)]
unsafe fn change(rs: i32, ns: i32, op: *const i32) -> i32 {
    let mut n = 0;
    if !op.is_null() {
        for a in 0..*op.at(6) {
            let pair = op.at(3 * a);
            let shift = *pair.at(2) * ns;
            n += i32::from(*pair + shift == rs) - i32::from(*pair.at(1) + shift == rs);
        }
    }
    n
}

// In second-step exchange paths the second diagonal insertion follows
// two complete exchanges. Account for both spin hops of each bond.
#[inline(always)]
unsafe fn occupation(
    x: *const i32,
    ns: i32,
    site: i32,
    spin: i32,
    op: *const i32,
    next: *const i32,
) -> i32 {
    let rs = site + spin * ns;
    *x.at(rs) + change(rs, ns, op) + change(rs, ns, next)
}

// Model expands the three diagonal families into 1, 4 and 2 density
// products. Regroup each interaction in C order. Hund already has -J.
// Density couplings are real even in a complex Hamiltonian.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn diagonal<T: Field>(
    x: *const i32,
    ns: i32,
    ops: *const i32,
    coeff: *const T,
    intra: i32,
    inter: i32,
    nd: i32,
    op: *const i32,
    next: *const i32,
) -> f64 {
    let occ = |site, spin| occupation(x, ns, site, spin, op, next);
    let mut d = 0.0;
    for j in 0..intra {
        let i = *ops.at(offset(j, 7));
        d += (*coeff.at(j)).real() * f64::from(occ(i, 0)) * f64::from(occ(i, 1));
    }
    let mut j = intra;
    while j < nd {
        let term = ops.at(offset(j, 7));
        let (a, b) = (occ(*term, 0), occ(*term, 1));
        let (c, e) = (occ(*term.at(3), 0), occ(*term.at(3), 1));
        if j < intra + 4 * inter {
            d += (*coeff.at(j)).real() * f64::from(a + b) * f64::from(c + e);
            j += 4;
        } else {
            d += (*coeff.at(j)).real() * f64::from(a * c + b * e);
            j += 2;
        }
    }
    d
}

// Lane w owns a column of two powers, or three for the second step.
// Complex powers use the interleaved layout of opt_energy_terms_c.
// D H and T D retain the transfer phase until the moment products.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn begin<T: Moment>(
    powers: *mut T,
    values: *const T,
    coeff: *const T,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    nt: i32,
    stride: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    let w = thread_index();
    if w >= walkers || *error != 0 || (!mask.is_null() && *mask.at(w) == 0.0) {
        return;
    }
    let v = values.at(offset(w, stride));
    let x = occ.at(offset(w, 2 * ns));
    let d = diagonal(x, ns, ops, coeff, intra, inter, nd, null(), null());
    let mut h1 = T::from_complex(rc(d, 0.0));
    for a in nd..nd + nt {
        h1 = h1 + *coeff.at(a) * *v.at(a);
    }
    let mut h2 = h1.scaled(d);
    for a in nd..nd + nt {
        let hop = ops.at(offset(a, 7));
        let (to, from) = (*hop, *hop.at(1));
        let mut moved = d;
        // The onsite shortcut assumes a shared spin and bare site indices.
        // An FSZ down-spin endpoint (including a local flip) needs both spins.
        if T::COMPLEX || *hop.at(6) == 2 || (to != from && (nd != intra || to >= ns || from >= ns))
        {
            moved = diagonal(x, ns, ops, coeff, intra, inter, nd, hop, null());
        } else if to != from {
            // Keep the original onsite-only update for the Hubbard benchmark.
            let other = (1 - *hop.at(2)) * ns;
            for j in 0..nd {
                let r = *ops.at(offset(j, 7));
                if r == to {
                    moved += (*coeff.at(j)).real() * f64::from(*x.at(other + r));
                }
                if r == from {
                    moved -= (*coeff.at(j)).real() * f64::from(*x.at(other + r));
                }
            }
        }
        h2 = h2 + *coeff.at(a) * (*v.at(a)).scaled(moved);
    }
    let dst = powers.at(offset(w, power_count));
    *dst = h1;
    *dst.at(1) = h2;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_begin(
    powers: *mut f64,
    values: *const f64,
    coeff: *const f64,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    nt: i32,
    stride: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    begin(
        powers,
        values,
        coeff,
        ops,
        occ,
        ns,
        intra,
        inter,
        nd,
        nt,
        stride,
        walkers,
        power_count,
        error,
        mask,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_begin_c(
    powers: *mut Complex,
    values: *const Complex,
    coeff: *const Complex,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    intra: i32,
    inter: i32,
    nd: i32,
    nt: i32,
    stride: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    begin(
        powers,
        values,
        coeff,
        ops,
        occ,
        ns,
        intra,
        inter,
        nd,
        nt,
        stride,
        walkers,
        power_count,
        error,
        mask,
    );
}

// C calHCA/calHCACA project the right operator before H acts. Testing the
// final product alone would allow H to undo a forbidden move. The input is
// already in the sector, so only the touched sites need checking. A legal
// intermediate node with zero overlap must still contribute to the product.
#[inline(always)]
unsafe fn allowed(x: *const i32, ns: i32, path: i32, op: *const i32) -> bool {
    for a in 0..*op.at(6) {
        for b in 0..2 {
            let r = *op.at(3 * a + b);
            let up = occupation(x, ns, r, 0, op, null());
            let down = occupation(x, ns, r, 1, op, null());
            if !opt_sector_site(path, up, down) {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn for_allowed(
    x: *const i32,
    ns: i32,
    path: i32,
    ops: *const i32,
    right: i32,
    nt: i32,
    first: i32,
    count: i32,
    mut add: impl FnMut(i32, i32, i32),
) {
    if nt <= 0 {
        return;
    }
    let mut legal = true;
    for i in 0..count {
        let t = first + i;
        // A tile may begin partway through a row of left operators.
        if path != 0 && (i == 0 || t % nt == 0) {
            legal = allowed(x, ns, path, ops.at(offset(right + t / nt, 7)));
        }
        if legal {
            add(i, t / nt, t % nt);
        }
    }
}

// The same intermediate sector restriction applies to complex normal orbitals.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn add<T: Moment>(
    powers: *mut T,
    pairs: *const T,
    coeff: *const T,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    path: i32,
    nd: i32,
    nt: i32,
    first: i32,
    count: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    let w = thread_index();
    if w >= walkers || *error != 0 || (!mask.is_null() && *mask.at(w) == 0.0) {
        return;
    }
    let dst = powers.at(offset(w, power_count) + 1);
    let mut sum = *dst;
    let pairs = pairs.at(offset(w, count));
    let x = occ.at(offset(w, 2 * ns));
    for_allowed(x, ns, path, ops, nd, nt, first, count, |i, row, col| {
        sum = sum + *coeff.at(row) * (*coeff.at(col) * *pairs.at(i));
    });
    *dst = sum;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_add(
    powers: *mut f64,
    pairs: *const f64,
    coeff: *const f64,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    path: i32,
    nd: i32,
    nt: i32,
    first: i32,
    count: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    add(
        powers,
        pairs,
        coeff,
        ops,
        occ,
        ns,
        path,
        nd,
        nt,
        first,
        count,
        walkers,
        power_count,
        error,
        mask,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_add_c(
    powers: *mut Complex,
    pairs: *const Complex,
    coeff: *const Complex,
    ops: *const i32,
    occ: *const i32,
    ns: i32,
    path: i32,
    nd: i32,
    nt: i32,
    first: i32,
    count: i32,
    walkers: i32,
    power_count: i32,
    error: *const i32,
    mask: *const f64,
) {
    add(
        powers,
        pairs,
        coeff,
        ops,
        occ,
        ns,
        path,
        nd,
        nt,
        first,
        count,
        walkers,
        power_count,
        error,
        mask,
    );
}

#[inline(always)]
fn power<T: Moment>(k: i32, h1: T, h2: T) -> T {
    match k {
        0 => T::ONE,
        1 | 2 => h1,
        _ => h2,
    }
}

// In QQQQ order j=10 holds H² and j=3 holds H times H. Store the block
// anchors in C support order (M02, M11), matching ls_weighted_rows.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_accumulate(
    out: *mut f64,
    powers: *const f64,
    walkers: i32,
    window: i32,
    steps: i32,
    error: *mut i32,
    weights: *const f64,
    complex_mode: i32,
    window_walkers: i32,
    first_walker: i32,
) {
    let j = tid();
    if block_failed(error) {
        return;
    }
    let mut sum = if window != 0 { *out.at(j) } else { 0.0 };
    let n = i64::from(steps) * i64::from(window_walkers);
    let blocks = min(n / 8, 16);
    if weights.is_null() && window == 0 {
        *out.at(16 + 2 * j) = 0.0;
        *out.at(17 + 2 * j) = 0.0;
        if complex_mode != 0 {
            if j == 0 {
                *out.at(48) = 0.0;
            }
            *out.at(49 + j) = 0.0;
        }
    }
    sync();
    let left = 2 * (j / 8) + (j / 2) % 2;
    let right = 2 * ((j / 4) % 2) + j % 2;
    for w in 0..walkers {
        let weight = if weights.is_null() {
            1.0
        } else {
            *weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let (term, im2) = if complex_mode != 0 {
            let h = powers.cast::<Complex>().at(offset(w, 2));
            let (h1, h2) = (*h, *h.at(1));
            // C prints Re QQQQ. Its support test needs the full complex M02.
            // M02 is H², while QQQQ[10] contains its conjugate.
            let a = rc_scale(rc_conj(power(left, h1, h2)), weight);
            let b = power(right, h1, h2);
            if weights.is_null() && j == 10 {
                *out.at(48) += h2.im;
            }
            ((a * b).re, h2.im)
        } else {
            let h = powers.at(offset(w, 2));
            let (h1, h2) = (*h, *h.at(1));
            if !weights.is_null() && !h2.is_finite() {
                continue;
            }
            (weight * power(left, h1, h2) * power(right, h1, h2), 0.0)
        };
        sum += term;
        if weights.is_null() && blocks >= 4 && (j == 3 || j == 10) {
            let sample = i64::from(window) * i64::from(window_walkers)
                + i64::from(first_walker)
                + i64::from(w);
            let b = (sample * blocks / n) as i32;
            *out.at(16 + 2 * b + i32::from(j == 3)) += term;
            if complex_mode != 0 && j == 10 {
                *out.at(49 + b) += im2;
            }
        }
    }
    if !sum.is_finite() {
        atomic_cas(error, 0, RESIDENT_ENERGY);
    }
    *out.at(j) = sum;
}
