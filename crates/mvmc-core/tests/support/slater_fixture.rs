//! Fixed four-site fixtures serialize two 8 × 8 Slater planes in row order.
use num_complex::Complex64;

pub fn column_major(mut values: Vec<Complex64>) -> Vec<Complex64> {
    assert_eq!(values.len(), 2 * 8 * 8);
    for plane in values.as_chunks_mut::<64>().0 {
        for i in 0..8 {
            for j in 0..i {
                plane.swap(i * 8 + j, j * 8 + i);
            }
        }
    }
    values
}
