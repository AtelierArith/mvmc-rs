//! Accumulate independent Green and Lanczos entries in sample order.
use num_complex::Complex64;

use crate::sr::tenferro::add_weighted_row;

// See the row timings in docs/design/tenferro-015.md (#1528). Dispatch
// costs more of the total time when no local sample needs saving.
const ADD_MIN: usize = 32 * 1024;
const STORE_MIN: usize = 2 * 1024;

/// N-body and Lanczos arrays accumulate only the common prefix.
pub(crate) fn accumulate_row(sum: &mut [Complex64], sample: &[Complex64], weight: f64) {
    let n = sum.len().min(sample.len());
    if n >= ADD_MIN {
        add_weighted_row(weight, &sample[..n], &mut sum[..n])
            .expect("Green row accumulation failed");
    } else if weight == 1. {
        for (dst, &src) in sum.iter_mut().zip(sample) {
            *dst += src;
        }
    } else {
        for (dst, &src) in sum.iter_mut().zip(sample) {
            *dst += weight * src;
        }
    }
}

/// Store the unweighted local Green values and add this sample to the total.
pub(crate) fn store_and_accumulate_row(
    local: &mut [Complex64],
    sum: &mut [Complex64],
    sample: &[Complex64],
    weight: f64,
) {
    let n = sample.len();
    // Preserve the original indexed bounds checks for short destinations.
    if n < STORE_MIN || local.len() < n || sum.len() < n {
        for (i, &value) in sample.iter().enumerate() {
            local[i] = value;
            sum[i] += weight * value;
        }
    } else {
        local[..n].copy_from_slice(sample);
        add_weighted_row(weight, sample, &mut sum[..n]).expect("Green row accumulation failed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C;

    fn close(value: C, expected: C) {
        // The controls are dyadic. Allow a roundoff per product and addition.
        assert!((value - expected).norm() <= 4. * f64::EPSILON * expected.norm());
    }

    #[test]
    fn weighted_and_unit_updates_follow_the_common_prefix_in_sample_order() {
        for weight in [0.25, 1.] {
            for n in [0, 1, ADD_MIN - 1, ADD_MIN, ADD_MIN + 1] {
                let first = C::new(1., -2.);
                let big = C::new(2_f64.powi(60), -2_f64.powi(60));
                let mut sum = vec![big; n + 1];
                // Cancel the starting row before adding a much smaller one.
                accumulate_row(&mut sum, &vec![-big; n], 1.);
                accumulate_row(&mut sum, &vec![first; n], weight);
                for &value in &sum[..n] {
                    close(value, weight * first);
                }
                close(sum[n], big);
                accumulate_row(&mut sum[..n], &vec![first; n + 1], weight);
                for &value in &sum[..n] {
                    close(value, (2. * weight) * first);
                }
                close(sum[n], big);
            }
        }
    }

    #[test]
    fn local_row_keeps_the_last_unweighted_sample_and_spare_storage() {
        for n in [0, 1, STORE_MIN - 1, STORE_MIN, STORE_MIN + 1] {
            let mut local = vec![C::I; n + 2];
            let mut sum = vec![C::ONE; n + 1];
            let row: Vec<_> = (0..n).map(|i| C::new(i as f64, -2.)).collect();
            store_and_accumulate_row(&mut local, &mut sum, &row, 0.25);
            store_and_accumulate_row(&mut local, &mut sum, &vec![-C::I; n], 0.);
            for i in 0..n {
                close(local[i], -C::I);
                close(sum[i], C::new(1. + 0.25 * i as f64, -0.5));
            }
            close(sum[n], C::ONE);
            close(local[n], C::I);
            close(local[n + 1], C::I);
        }
    }

    #[test]
    fn real_weights_preserve_signed_zeros_and_keep_nonfinite_lanes_independent() {
        for n in [4, ADD_MIN + 1] {
            let mut row = vec![C::ZERO; n];
            row[0] = C::new(f64::INFINITY, 2.);
            row[1] = C::new(-2., f64::NAN);
            row[2] = C::new(-0., 0.);
            row[3] = C::new(4., -1.);
            for w in [0., 0.5, 1.] {
                for save in [false, true] {
                    let mut sum = vec![C::new(-0., -0.); n];
                    sum[3].im = f64::NEG_INFINITY;
                    if save {
                        let mut local = vec![C::ZERO; n];
                        store_and_accumulate_row(&mut local, &mut sum, &row, w);
                        assert!(local[0].re.is_infinite() && local[1].im.is_nan());
                        assert!(local[2].re.is_sign_negative());
                    } else {
                        accumulate_row(&mut sum, &row, w);
                    }
                    if w == 0. {
                        assert!(sum[0].re.is_nan());
                    } else {
                        assert!(sum[0].re.is_infinite() && sum[0].re.is_sign_positive());
                    }
                    assert!(sum[1].im.is_nan());
                    close(C::new(sum[0].im, sum[1].re), C::new(2. * w, -2. * w));
                    close(sum[2], C::ZERO);
                    assert!(sum[2].re.is_sign_negative() && sum[2].im.is_sign_positive());
                    assert!(sum[3].im.is_infinite() && sum[3].im.is_sign_negative());
                    close(C::from(sum[3].re), C::from(4. * w));
                }
            }
        }
    }

    #[test]
    fn local_updates_require_both_destinations_to_cover_the_sample() {
        for n in [2, STORE_MIN] {
            for (local_len, sum_len) in [(n - 1, n), (n, n - 1)] {
                assert!(std::panic::catch_unwind(|| {
                    store_and_accumulate_row(
                        &mut vec![C::ZERO; local_len],
                        &mut vec![C::ZERO; sum_len],
                        &vec![C::ONE; n],
                        1.,
                    );
                })
                .is_err());
            }
        }
    }
}
