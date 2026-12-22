//! Chronological averaging over an optimization restart window.
use super::*;

// Record Im(E) and <|E_local|²> before SR multiplies by sqrt(weight).
// The second lane of the stacked SR vector holds −Im(E).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_window_energy(
    row: *mut f64,
    energy: *const f64,
    weights: *const f64,
    total: *const f64,
    samples: i32,
    lanes: i32,
) {
    let mut sum = 0.0;
    for j in block_elements(samples as usize) {
        let w = if weights.is_null() {
            1.0
        } else {
            *weights.at(j)
        };
        if w == 0.0 {
            continue;
        }
        let re = *energy.at(j);
        let im = if lanes == 2 {
            -*energy.at(samples as usize + j)
        } else {
            0.0
        };
        sum += w * if bid() == 0 { im } else { re * re + im * im };
    }
    let sum = sum_256(sum);
    if tid() == 0 {
        *row.at(1 + bid()) = sum
            / if total.is_null() {
                f64::from(samples)
            } else {
                *total
            };
    }
}

// [re/im, quantity, step]. Each thread owns one quantity through both
// passes of C CalcAveVar (avevar.c), without an inter-block dependency.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_window_record(
    window: *mut f64,
    result: *mut f64,
    params: *const f64,
    history: *const f64,
    np: i32,
    lanes: i32,
    step: i32,
    slot: i32,
    count: i32,
) {
    let k = offset(bid(), block_dim()) + tid() as usize;
    let width = np as usize + 2;
    if k >= width {
        return;
    }
    let field = window.at(2 * k);
    let row = field.at(2 * width * slot as usize);
    match k {
        0 => *row = *history.at(step),
        1 => *row.at(1) = 0.0,
        _ => {
            let parameter = params.at((k - 2) * lanes as usize);
            *row = *parameter;
            *row.at(1) = if lanes == 2 { *parameter.at(1) } else { 0.0 };
        }
    }
    if slot != count - 1 {
        return;
    }
    // The final snapshot already exports the real energy and parameters.
    if k == 0 {
        *result.at(3 * width) = *row.at(1);
    }
    if k == 1 {
        *result.at(3 * width + 1) = *row;
    }
    let mut re = 0.0;
    let mut im = 0.0;
    for j in 0..count {
        let value = field.at(2 * width * j as usize);
        re += *value;
        im += *value.at(1);
    }
    re /= f64::from(count);
    im /= f64::from(count);
    let mut var = 0.0;
    for j in 0..count {
        let value = field.at(2 * width * j as usize);
        let dr = *value - re;
        let di = *value.at(1) - im;
        var += dr * dr + di * di;
    }
    *result.at(3 * k) = re;
    *result.at(3 * k + 1) = im;
    *result.at(3 * k + 2) = if count == 1 {
        0.0
    } else {
        sqrt(var / f64::from(count - 1))
    };
}
