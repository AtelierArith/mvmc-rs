//! Entry points used by the independent GPU regression tests.

use super::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_cofactor_probe(
    x: *const Complex,
    labels: *const i32,
    matrix: *mut Complex,
    work: *mut Complex,
    status: *mut i32,
    n: i32,
    paired: i32,
) {
    if paired != 0 {
        rc_gather(matrix, labels, n, -1, -1, x, 0, n);
        let ok = inverse_cofactors(matrix, work, n, x, labels, 0, n);
        if tid() == 0 {
            *status = ok as i32;
        }
        return;
    }
    let vectors = matrix.at(n * n);
    for i in 0..n {
        for j in i + 1..n {
            let value = signed_minor(matrix, vectors, n, x, labels, 0, n, i, j);
            if tid() == 0 {
                *work.at(i + j * n) = value;
            }
            sync();
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn probe_gc_rows(p: *const f64, output: *mut f64) {
    let key = Bits {
        words: [tid() as u64],
    };
    let out = output.at(54 * tid());
    let mut row = Row::new(p, 4, &key);
    *out = row.projection;
    *out.at(1) = row.forbidden as i32 as f64;
    let mut target = Bits::default();
    let mut count = 0;
    while let Some(z) = row.next(&mut target) {
        if count == 17 {
            *out.at(2) = -1.;
            return;
        }
        *out.at(3 + 3 * count) = target.words[0] as f64;
        *out.at(4 + 3 * count) = z.re;
        *out.at(5 + 3 * count) = z.im;
        count += 1;
    }
    *out.at(2) = count as f64;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn probe_wide(p: *const f64, output: *mut f64) {
    let key = Bits { words: [2, 33, 16] };
    let mut row = Row::new(p, 67, &key);
    let mut target = Bits::default();
    let mut count = 0;
    while let Some(z) = row.next(&mut target) {
        if count == 15 {
            *output = -1.;
            return;
        }
        let entry = output.at(1 + 8 * count);
        for (w, word) in target.words.iter().enumerate() {
            *entry.at(2 * w) = *word as u32 as f64;
            *entry.at(2 * w + 1) = (*word >> 32) as u32 as f64;
        }
        *entry.at(6) = z.re;
        *entry.at(7) = z.im;
        count += 1;
    }
    *output = count as f64;
}
