//! Mean over walkers followed by ordered measurement windows. Each block
//! owns one output, preserving Hamiltonian order and each walker's products
//! of factored Green operators without floating-point atomics.
use super::*;

mod corrected;
mod lanczos;
mod second_moments;
mod third_power;

/// One partial sum per warp in a 256-thread block.
#[inline(always)]
unsafe fn store_partials(partial: *mut f64, value: f64) {
    let sum = opt_warp_sum(value);
    if tid() % 32 == 0 {
        *partial.at(tid() / 32) = sum;
    }
}

#[inline(always)]
unsafe fn fold_partials(partial: *const f64) -> f64 {
    opt_warp_sum(if tid() < 8 { *partial.at(tid()) } else { 0.0 })
}

/// Add two real moments or one complex observable.
#[inline(always)]
unsafe fn add_pair(dst: *mut f64, first: f64, second: f64, walkers: i32, weights: *const f64) {
    let partial = shared!(physcal_pair_partial, [f64; 16]).cast::<f64>();
    store_partials(partial, first);
    store_partials(partial.at(8), second);
    sync();
    if tid() < 32 {
        let first = fold_partials(partial);
        let second = fold_partials(partial.at(8));
        if tid() == 0 {
            *dst += if weights.is_null() {
                first / f64::from(walkers)
            } else {
                first
            };
            *dst.at(1) += if weights.is_null() {
                second / f64::from(walkers)
            } else {
                second
            };
        }
    }
}

// General orbitals can change spin sector. One extra block computes the
// two spin moments of indexed bins, following C calculate_sz and the same
// weighted numerator or unweighted window mean as energy and Greens.
#[inline(always)]
unsafe fn bin_spin(bin: *mut f64, occ: *const i32, sites: i32, walkers: i32, weights: *const f64) {
    let (mut first, mut second) = (0.0, 0.0);
    for w in block_items(walkers) {
        let weight = if weights.is_null() {
            1.0
        } else {
            *weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let row = occ.at(offset(w, 2 * sites));
        let mut sz = 0;
        for j in 0..sites {
            sz += *row.at(j) - *row.at(j + sites);
        }
        first += weight * f64::from(sz);
        second += weight * f64::from(sz) * f64::from(sz);
    }
    add_pair(bin.at(2), first, second, walkers, weights);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn physcal_reduce(
    means: *mut f64,
    values: *const f64,
    coefficients: *const f64,
    energy_terms: i32,
    greens: i32,
    ex: i32,
    terms: i32,
    walkers: i32,
    error: *mut i32,
    window_energy: *mut f64,
    window_greens: *mut f64,
    weights: *const f64,
    total: *const f64,
    bin_occ: *const i32,
    sites: i32,
) {
    if block_failed(error) {
        return;
    }
    let row = bid();
    if !bin_occ.is_null() && row > greens + ex {
        bin_spin(window_energy, bin_occ, sites, walkers, weights);
        return;
    }
    let partial = shared!(physcal_partial, [f64; 16]).cast::<f64>();
    let (mut sum, mut square) = (0.0, 0.0);
    for w in block_items(walkers) {
        let weight = if weights.is_null() {
            1.0
        } else {
            *weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let v = values.at(offset(w, terms));
        let value = if row == 0 {
            let mut energy = 0.0;
            for t in 0..energy_terms {
                energy += *coefficients.at(t) * *v.at(t);
            }
            square += weight * energy * energy;
            energy
        } else if row <= greens {
            *v.at(energy_terms + row - 1)
        } else {
            let k = energy_terms + greens + 2 * (row - greens - 1);
            *v.at(k) * *v.at(k + 1)
        };
        if !value.is_finite() || (row == 0 && !square.is_finite()) {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        }
        sum += weight * value;
    }
    store_partials(partial, sum);
    if row == 0 {
        store_partials(partial.at(8), square);
    }
    sync();
    if tid() < 32 {
        sum = fold_partials(partial);
        if row == 0 {
            square = fold_partials(partial.at(8));
        }
        if tid() == 0 {
            let divisor = if total.is_null() {
                f64::from(walkers)
            } else {
                *total
            };
            // An all-node window contributes nothing to the bin.
            let mean = if divisor > 0.0 { sum / divisor } else { 0.0 };
            *means.at(row) += if total.is_null() { mean } else { sum };
            if row == 0 && !bin_occ.is_null() {
                *window_energy += if total.is_null() {
                    square / divisor
                } else {
                    square
                };
                *window_energy.at(1) += if total.is_null() { 1.0 } else { divisor };
            } else if row == 0 {
                *window_energy = mean;
                *window_energy.at(1) = 0.0;
                *window_energy.at(2) = if divisor > 0.0 { square / divisor } else { 0.0 };
                if !total.is_null() {
                    *window_energy.at(3) = divisor;
                }
            } else if !window_greens.is_null() {
                *window_greens.at(row - 1) = mean;
            }
        }
    }
}

// C calham.c sums the complex coefficients times the operator values.
// Each TwoBodyGEx row is LocalCisAjs[idx0] * conj(LocalCisAjs[idx1])
// (calgrn.c). Values and means hold interleaved real/imaginary components.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn physcal_reduce_c(
    means: *mut f64,
    values: *const f64,
    coefficients: *const f64,
    energy_terms: i32,
    greens: i32,
    ex: i32,
    terms: i32,
    walkers: i32,
    error: *mut i32,
    window_energy: *mut f64,
    window_greens: *mut f64,
    sample_weights: *const f64,
    sample_total: *const f64,
    bin_occ: *const i32,
    sites: i32,
) {
    if block_failed(error) {
        return;
    }
    let row = bid();
    if !bin_occ.is_null() && row > greens + ex {
        bin_spin(window_energy, bin_occ, sites, walkers, sample_weights);
        return;
    }
    let partial = shared!(physcal_partial_c, [f64; 24]).cast::<f64>();
    let mut sum = rc(0.0, 0.0);
    let mut square = 0.0;
    for w in block_items(walkers) {
        let weight = if sample_weights.is_null() {
            1.0
        } else {
            *sample_weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let v = values.cast::<Complex>().at(offset(w, terms));
        let value = if row == 0 {
            let mut energy = rc(0.0, 0.0);
            for t in 0..energy_terms {
                energy = energy + *coefficients.cast::<Complex>().at(t) * *v.at(t);
            }
            // C vmccal.c accumulates w * conj(e) * e.
            let norm = energy.re * energy.re + energy.im * energy.im;
            square += if sample_weights.is_null() {
                norm
            } else {
                weight * norm
            };
            energy
        } else if row <= greens {
            *v.at(energy_terms + row - 1)
        } else {
            let k = energy_terms + greens + 2 * (row - greens - 1);
            *v.at(k) * rc_conj(*v.at(k + 1))
        };
        if !rc_finite(value) || (row == 0 && !square.is_finite()) {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        }
        sum.re += if sample_weights.is_null() {
            value.re
        } else {
            weight * value.re
        };
        sum.im += if sample_weights.is_null() {
            value.im
        } else {
            weight * value.im
        };
    }
    store_partials(partial, sum.re);
    store_partials(partial.at(8), sum.im);
    if row == 0 {
        store_partials(partial.at(16), square);
    }
    sync();
    if tid() < 32 {
        sum.re = fold_partials(partial);
        sum.im = fold_partials(partial.at(8));
        if row == 0 {
            square = fold_partials(partial.at(16));
        }
        if tid() == 0 {
            let divisor = if sample_total.is_null() {
                f64::from(walkers)
            } else {
                *sample_total
            };
            let average = |x| if divisor != 0.0 { x / divisor } else { 0.0 };
            let mean = rc(average(sum.re), average(sum.im));
            let dest = means.cast::<Complex>().at(row);
            *dest = *dest + if sample_total.is_null() { mean } else { sum };
            if row == 0 && !bin_occ.is_null() {
                *window_energy += if sample_total.is_null() {
                    square / divisor
                } else {
                    square
                };
                *window_energy.at(1) += if sample_total.is_null() { 1.0 } else { divisor };
            } else if row == 0 {
                *window_energy = mean.re;
                *window_energy.at(1) = mean.im;
                *window_energy.at(2) = average(square);
                if !sample_total.is_null() {
                    *window_energy.at(3) = divisor;
                }
            } else if !window_greens.is_null() {
                *window_greens.cast::<Complex>().at(row - 1) = mean;
            }
        }
    }
}

// One block owns a Twist value. Input rows follow the C definition's
// order and use the same walker/window reductions as other observables.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn twist_sum(
    means: *mut f64,
    occupations: *const i32,
    indices: *const i32,
    phases: *const f64,
    slots: i32,
    walkers: i32,
    error: *mut i32,
    weights: *const f64,
) {
    if block_failed(error) {
        return;
    }
    let row = bid();
    let start = offset(row, slots);
    let (mut real, mut imag) = (0.0, 0.0);
    for w in block_items(walkers) {
        let weight = if weights.is_null() {
            1.0
        } else {
            *weights.at(w)
        };
        if weight == 0.0 {
            continue;
        }
        let occupied = occupations.at(offset(w, slots));
        let mut turns = 0.0;
        for k in 0..slots {
            let slot = *indices.at(start).at(k);
            turns += *phases.at(start).at(k) * f64::from(*occupied.at(slot));
        }
        let (sine, cosine) = libm::sincos(core::f64::consts::TAU * turns);
        if !sine.is_finite() || !cosine.is_finite() {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        }
        real += weight * cosine;
        imag += weight * sine;
    }
    add_pair(means.at(offset(row, 2)), real, imag, walkers, weights);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn physcal_twist(
    means: *mut f64,
    occupations: *const i32,
    indices: *const i32,
    phases: *const f64,
    slots: i32,
    walkers: i32,
    error: *mut i32,
) {
    twist_sum(
        means,
        occupations,
        indices,
        phases,
        slots,
        walkers,
        error,
        core::ptr::null(),
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn physcal_twist_guided(
    means: *mut f64,
    occupations: *const i32,
    indices: *const i32,
    phases: *const f64,
    slots: i32,
    walkers: i32,
    error: *mut i32,
    weights: *const f64,
) {
    twist_sum(
        means,
        occupations,
        indices,
        phases,
        slots,
        walkers,
        error,
        weights,
    );
}

// C SamplerRepairMeasure compares full log weights. Include the projection
// before subtraction. One warp reduces integer counts and a finite maximum.
// ls_weighted_rows later accumulates its two B counters in slots 6 and 7.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn physcal_bf_drift(
    out: *mut f64,
    sampled: *const f64,
    projection: *const f64,
    pf: *const Complex,
    status: *const i32,
    qp: *const Complex,
    walkers: i32,
    nq: i32,
    first: i32,
    error: *const i32,
) {
    if *error != 0 {
        return;
    }
    let (mut n, mut bad, mut maxd) = (0.0, 0.0, 0.0);
    let (mut gt6, mut gt3, mut gt1) = (0.0, 0.0, 0.0);
    for w in strided(tid(), walkers, 32) {
        let mut ip = rc(0.0, 0.0);
        let mut valid = true;
        for q in 0..nq {
            let k = offset(w, nq) + q as usize;
            valid &= *status.at(k) == 0;
            ip = rc_add(ip, rc_mul(*qp.at(q), *pf.at(k)));
        }
        if !valid {
            continue;
        }
        n += 1.0;
        let saved = 2.0 * (*projection.at(w) + *sampled.at(w));
        let d = (2.0 * (*projection.at(w) + log(rc_abs(ip))) - saved).abs();
        if !d.is_finite() {
            bad += 1.0;
            continue;
        }
        maxd = fmax(maxd, d);
        gt6 += f64::from(i32::from(d > 1e-6));
        gt3 += f64::from(i32::from(d > 1e-3));
        gt1 += f64::from(i32::from(d > 1.0));
    }
    for step in 0..5 {
        maxd = fmax(maxd, shfl_down(maxd, 16 >> step));
    }
    n = opt_warp_sum(n);
    bad = opt_warp_sum(bad);
    gt6 = opt_warp_sum(gt6);
    gt3 = opt_warp_sum(gt3);
    gt1 = opt_warp_sum(gt1);
    if tid() == 0 {
        if first != 0 {
            for j in 0..8 {
                *out.at(j) = 0.0;
            }
        }
        *out += n;
        *out.at(1) += bad;
        *out.at(2) = fmax(*out.at(2), maxd);
        *out.at(3) += gt6;
        *out.at(4) += gt3;
        *out.at(5) += gt1;
    }
}
