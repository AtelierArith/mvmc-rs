//! Observables and saved-sample weights for the fluctuating sector.

use super::*;

/// Latch a bad endpoint even if later moves overwrite this decision.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_check(decisions: *const i32, error: *mut i32, walkers: i32) {
    let w = thread_index();
    if w < walkers as usize && *decisions.at(w) < 0 {
        atomic_or(error, 1);
    }
}

#[derive(Clone, Copy, Default)]
struct Applied {
    sign: i32,
    count: i32,
    changed: bool,
}

/// Normal and pair products use signed one-based orbitals. Apply right
/// to left, crossing one fermion per occupied lower orbital.
unsafe fn apply(
    op: *const i32,
    length: i32,
    occ: *const i32,
    y: *mut i32,
    orbitals: i32,
    sorted: *mut i32,
) -> Applied {
    let mut sign = 1;
    for i in 0..orbitals {
        *y.at(i) = *occ.at(i);
    }
    for j in (0..length).rev() {
        let operator = *op.at(j);
        if operator == 0 {
            continue;
        }
        let id = operator.abs() - 1;
        if *y.at(id) == (operator > 0) as i32 {
            return Applied::default();
        }
        for i in 0..id {
            if *y.at(i) != 0 {
                sign = -sign;
            }
        }
        *y.at(id) ^= 1;
    }
    let mut count = 0;
    let mut changed = false;
    for i in 0..orbitals {
        if *y.at(i) != 0 {
            *sorted.at(count) = i;
            count += 1;
        }
        changed |= *y.at(i) != *occ.at(i);
    }
    Applied {
        sign,
        count,
        changed,
    }
}

struct Observables {
    wave: Wave,
    projection: Projection,
    ip: Complex,
    occ: *const i32,
    y: *mut i32,
    sorted: *mut i32,
    local: *mut Complex,
    coefficients: *const Complex,
    error: *mut i32,
}

impl Observables {
    /// A leading zero in the packed product selects a special observable.
    unsafe fn value(&self, op: *const i32, length: i32) -> Complex {
        let lead = tid() == 0;
        let orbitals = self.wave.symmetry.orbitals;
        let occ = self.occ;
        let kind = if length != 0 && *op == 0 {
            *op.at(1)
        } else {
            0
        };
        let mut value = rc(0., 0.);
        match kind {
            4 => {
                if lead {
                    let mut turns = 0.;
                    let weights = self.coefficients.at(*op.at(2));
                    for j in 0..orbitals {
                        turns += (*weights.at(j)).re * *occ.at(*op.at(3 + j)) as f64;
                    }
                    let phase = core::f64::consts::TAU * turns;
                    value = rc(cos(phase), sin(phase));
                    if !rc_finite(value) {
                        atomic_or(self.error, 1);
                    }
                }
            }
            5 => {
                if lead {
                    value = *self.local.at(*op.at(2)) * rc_conj(*self.local.at(*op.at(3)));
                }
            }
            1 | 2 => {
                let (i, j, ns) = (*op.at(2), *op.at(3), orbitals / 2);
                let pair = if kind == 1 {
                    (*occ.at(i) + *occ.at(i + ns)) * (*occ.at(j) + *occ.at(j + ns))
                } else {
                    *occ.at(i) * *occ.at(j) + *occ.at(i + ns) * *occ.at(j + ns)
                };
                value.re = pair as f64;
            }
            _ => {
                let applied = shared!(gc_applied_product, Applied);
                let products = if kind == 3 { 2 } else { 1 };
                for part in 0..products {
                    sync();
                    if lead {
                        let (product, size) = if kind == 3 {
                            (op.at(2 + 4 * part), 4)
                        } else {
                            (op, length)
                        };
                        *applied = apply(product, size, occ, self.y, orbitals, self.sorted);
                    }
                    sync();
                    let Applied {
                        sign,
                        count,
                        changed,
                    } = *applied;
                    if sign == 0 {
                        continue;
                    }
                    let mut term = rc(sign as f64, 0.);
                    if changed {
                        let ratio = self.projection.ratio(occ, self.y);
                        let other = self.wave.ip(self.sorted, self.y, count);
                        if lead {
                            term = rc_conj(rc_scale(other, sign as f64 * exp(ratio)) / self.ip);
                        }
                    }
                    if lead {
                        value = value + term;
                    }
                }
            }
        }
        value
    }
}

/// One block per walker. Reuse the proposal row and the Pfaffian and
/// projection scratch after commit. Accumulate in sweep order.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_measure(
    current: *const i32,
    candidate: *mut i32,
    slater: *const Complex,
    terms: *const i32,
    parameters: *const f64,
    difference: *mut i32,
    scratch: *mut Complex,
    orbitals: i32,
    nterms: i32,
    nproj: i32,
    spin_offset: i32,
    weights: *const Complex,
    planes: i32,
    empty_zero: i32,
    spin: i32,
    triplet: i32,
    ops: *const i32,
    coefficients: *const Complex,
    nh: i32,
    nop: i32,
    nlocal: i32,
    sums: *mut f64,
    error: *mut i32,
    index: *const i32,
    scale: *const f64,
    d: *mut f64,
    e: *mut f64,
    dim: i32,
    samples: i32,
    first: i32,
    cofactors: *mut Complex,
    endpoints: *const f64,
    decisions: *const i32,
    sample_weights: *mut f64,
    begin: i32,
    walkers: i32,
) {
    let w = begin as usize + bid() as usize;
    let lead = tid() == 0;
    let offset = row_offset(w, orbitals);
    let row = current.at(offset);
    let occ = row.at(1 + orbitals);
    let n = *row;
    let sorted = candidate.at(offset + 1);
    let y = sorted.at(orbitals);
    let wave = Wave {
        slater,
        matrix: scratch.at(plane_offset(w, orbitals)),
        weights,
        planes,
        symmetry: Symmetry {
            orbitals,
            empty_zero,
            spin,
            triplet,
        },
    };
    let projection = Projection {
        terms,
        nterms,
        parameters,
        delta: difference.at(w * nproj as usize),
        nproj,
        ns: orbitals / 2,
        spin_offset,
    };
    let sample = first as usize + w;
    let fields = 7 + 2 * (nop - nh) as usize + usize::from(!endpoints.is_null());
    let out = sums.at(w * fields);
    // A separate tail holds unaveraged one-body values. Only the lead
    // thread accesses its row, in operator order.
    let local = sums
        .at(walkers as usize * fields)
        .cast::<Complex>()
        .at(w * nlocal as usize);
    let mut up = 0;
    let mut reorder = false;
    if lead {
        let mut k = 0;
        for i in 0..orbitals {
            if *occ.at(i) == 0 {
                continue;
            }
            reorder |= !endpoints.is_null() && *row.at(1 + k) != i;
            *sorted.at(k) = i;
            k += 1;
            up += (i < orbitals / 2) as i32;
        }
    }
    let reorder = sync_or(reorder);
    let ip = wave.ip(sorted, occ, n);
    if lead && (!rc_finite(ip) || rc_zero(ip)) {
        atomic_or(error, 1);
    }

    // saveEleConfigGC uses the last committed amplitude in sampler
    // label order. vmccal_gc.c rebuilds in that order for the weight.
    // Operator ratios use sorted labels. Rejection keeps the old log.
    let mut weight = 1.;
    if !endpoints.is_null() {
        let measured = if reorder { wave.row_ip(row, n) } else { ip };
        let x = projection.ratio(null(), occ);
        if lead {
            let saved = *endpoints.at(5 * w + if *decisions.at(w) == 1 { 2 } else { 0 });
            weight = exp(2. * (log(rc_abs(measured)) + x) - 2. * (x + saved));
            if !rc_finite(measured) || rc_zero(measured) || !weight.is_finite() {
                atomic_or(error, 1);
            }
            *out.at(fields - 1) += weight;
            if !sample_weights.is_null() {
                *sample_weights.at(sample) = weight;
            }
        }
    }
    if lead {
        let sz = up as f64 - 0.5 * n as f64;
        *out.at(3) += weight * sz;
        *out.at(4) += weight * sz * sz;
        *out.at(5) += weight * n as f64;
        *out.at(6) += weight * n as f64 * n as f64;
    }
    if !d.is_null() {
        let work = if cofactors.is_null() {
            null_mut()
        } else {
            cofactors.at(w * orbitals as usize * (orbitals as usize + 1))
        };
        derivatives(
            sorted,
            occ,
            n,
            &wave,
            &projection,
            ip,
            index,
            scale,
            d,
            dim,
            samples,
            sample,
            error,
            work,
        );
    }
    let state = Observables {
        wave,
        projection,
        ip,
        occ,
        y,
        sorted,
        local,
        coefficients,
        error,
    };
    let mut energy = rc(0., 0.);
    for k in 0..nop {
        let start = *ops.at(k);
        let value = state.value(ops.at(start), *ops.at(k + 1) - start);
        if lead {
            if k < nh {
                energy = energy + *coefficients.at(k) * value;
            } else {
                let j = 7 + 2 * (k - nh) as usize;
                if k - nh < nlocal {
                    *local.at(k - nh) = value;
                }
                *out.at(j) += weight * value.re;
                *out.at(j + 1) += weight * value.im;
            }
        }
    }
    if lead {
        if !rc_finite(energy) {
            atomic_or(error, 1);
        }
        *out += weight * energy.re;
        // C calculateOO_Store accumulates e O, so Re(e O) uses -Im(e)
        // against the imaginary derivative rows, as in complex Opt.
        if !e.is_null() {
            *e.at(sample) = energy.re;
            *e.at(samples as usize + sample) = -energy.im;
        }
        *out.at(1) += weight * energy.im;
        *out.at(2) += weight * energy.re * energy.re + weight * energy.im * energy.im;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_means(
    sums: *const f64,
    error: *const i32,
    result: *mut f64,
    fields: i32,
    walkers: i32,
    mut count: f64,
    weighted: i32,
    total: *mut f64,
) {
    let i = thread_index();
    if i >= fields as usize {
        return;
    }
    let mut sum = 0.;
    if weighted != 0 {
        count = 0.;
    }
    for w in 0..walkers {
        let row = sums.at(w as usize * fields as usize);
        sum += *row.at(i);
        if weighted != 0 {
            count += *row.at(fields - 1);
        }
    }
    if weighted != 0 && i + 1 == fields as usize {
        *result.at(i) = count;
        if !total.is_null() {
            *total = count;
        }
    } else {
        *result.at(i) = if count > 0. { sum / count } else { 0. };
    }
    if i == 0 {
        *result.at(fields) = atomic_load(error) as f64;
    }
}
