//! mVMC 1.5.0 physcal_lanczos2.c. Each sum has a single writer per
//! device. Center all shards about the same energy before forming products.
use super::*;

// Map a global prefix of window-major rows to this contiguous walker shard.
#[inline(always)]
fn local_prefix(end: usize, width: usize, first: usize, walkers: usize) -> usize {
    let part = (end % width).saturating_sub(first);
    (end / width) * walkers + min(part, walkers)
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn center_second(
    out: *mut f64,
    rows: *mut Complex,
    walkers: usize,
    width: usize,
    first: usize,
    steps: usize,
    complex_mode: i32,
    error: *mut i32,
) {
    if width == 0 {
        return;
    }
    let transform = shared!(physcal_shift_transform, [f64; 16]).cast::<f64>();
    let n = walkers * steps;
    let total = width * steps;
    let inv = 1.0 / total as f64;
    if tid() == 0 {
        let energy = if width == walkers {
            *out
        } else {
            *out + *out.at(1)
        };
        let shift = energy * inv;
        *out = shift;
        // BuildShiftTransform. The coefficient of H^j in (H-shift)^k is
        // binom(k,j) times the (k-j)-th power of minus the global mean.
        for k in 0..4 {
            for j in 0..=k {
                let binomial = if j == 0 || j == k { 1.0 } else { f64::from(k) };
                *transform.at(k + 4 * j) = binomial * pow(-shift, f64::from(k - j));
            }
        }
    }

    // Raw anchors precede centering. Group zero covers all rows. Group b+1
    // contains precisely the ordinals with floor(i*blocks/total)==b.
    if (1..=17 * 4).contains(&tid()) {
        let group = (tid() - 1) as usize / 4;
        let anchor = (tid() - 1) % 4;
        let blocks = min(total / 8, 16);
        let (begin, end) = if group == 0 {
            (0, n)
        } else if group <= blocks {
            let boundary =
                |g: usize| local_prefix((g * total).div_ceil(blocks), width, first, walkers);
            (boundary(group - 1), boundary(group))
        } else {
            (0, 0)
        };
        let mut sum = rc(0.0, 0.0);
        for i in begin..end {
            let row = rows.at(3 * i);
            // M02, M11, M03, M12. Only the left power is conjugated.
            let value = match anchor {
                0 => *row.at(1),
                2 => *row.at(2),
                _ => rc_conj(*row) * *row.at(if anchor == 1 { 0 } else { 1 }),
            };
            sum = sum + value;
        }
        if !rc_finite(sum) {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        }
        *out.at(33 + 2 * (tid() - 1)) = sum.re;
        *out.at(34 + 2 * (tid() - 1)) = sum.im;
    }
    sync();

    // TransformLocalPower uses explicit FMA in increasing j order. Shift
    // each row before forming products to avoid subtracting large raw moments.
    for i in block_elements(n) {
        let row = rows.at(3 * i);
        // Keep the original powers in registers as this row is overwritten.
        let (h1, h2, h3) = (*row, *row.at(1), *row.at(2));
        for k in 1..=3 {
            let mut z = rc(0.0, 0.0);
            for j in 0..=k {
                let value = match j {
                    0 => rc(1.0, 0.0),
                    1 => h1,
                    2 => h2,
                    _ => h3,
                };
                let factor = *transform.at(k + 4 * j);
                z.re = fma(factor, value.re, z.re);
                if complex_mode != 0 {
                    z.im = fma(factor, value.im, z.im);
                }
            }
            if !rc_finite(z) {
                atomic_cas(error, 0, RESIDENT_ENERGY);
            }
            *row.at(k - 1) = z;
        }
    }
    sync();

    // Column-major 4x4 Gram matrix, matching lanczos::second::moments.
    if tid() < 16 {
        let (a, b) = (tid() % 4, tid() / 4);
        let mut sum = rc(0.0, 0.0);
        for i in 0..n {
            let row = rows.at(3 * i);
            let left = if a != 0 { *row.at(a - 1) } else { rc(1.0, 0.0) };
            let right = if b != 0 { *row.at(b - 1) } else { rc(1.0, 0.0) };
            sum = sum + rc_conj(left) * right;
        }
        if !rc_finite(sum) {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        }
        *out.at(1 + 2 * tid()) = sum.re * inv;
        *out.at(2 + 2 * tid()) = sum.im * inv;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_second_moments(
    out: *mut f64,
    rows: *mut Complex,
    powers: *const f64,
    walkers: i32,
    window: i32,
    steps: i32,
    complex_mode: i32,
    error: *mut i32,
    split: i32,
    rank: i32,
) {
    if block_failed(error) {
        return;
    }
    // Store only the three nonconstant powers. Complete each sample before
    // moving on to the next window. No host download of the sample table.
    let n = offset(walkers, steps);
    for w in block_elements(walkers as usize) {
        let row = rows.at(3 * (offset(window, walkers) + w));
        for k in 0..3 {
            let j = 3 * w + k;
            let value = if complex_mode != 0 {
                *powers.cast::<Complex>().at(j)
            } else {
                rc(*powers.at(j), 0.0)
            };
            *row.at(k) = value;
            if !rc_finite(value) {
                atomic_cas(error, 0, RESIDENT_ENERGY);
            }
        }
    }
    if window + 1 != steps {
        return;
    }
    sync();
    if tid() == 0 {
        let mut energy = 0.0;
        for i in 0..n {
            energy += (*rows.at(3 * i)).re;
        }
        // The zeroed output doubles as a two-scalar exchange buffer until
        // the shift is known. The Gram matrix overwrites slot 1 afterwards.
        *out.at(rank) = energy;
    }
    if split == 0 {
        center_second(
            out,
            rows,
            walkers as usize,
            walkers as usize,
            0,
            steps as usize,
            complex_mode,
            error,
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ls_split_second(
    out: *mut f64,
    rows: *mut Complex,
    walkers: i32,
    width: i32,
    first: i32,
    steps: i32,
    complex_mode: i32,
    error: *mut i32,
) {
    if !block_failed(error) {
        center_second(
            out,
            rows,
            walkers as usize,
            width as usize,
            first as usize,
            steps as usize,
            complex_mode,
            error,
        );
    }
}
