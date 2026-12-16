//! Fixed-sector bounded C 1.5.0 rows after applying all fermionic signs.
#[path = "support/issue1142.rs"]
mod fixture;
use mvmc_core::lanczos::{ClassicDiagonal, ClassicRows};

#[test]
fn stabilized_classic_rows_match_c_destinations_and_weights() {
    let mut total = 0;
    for (data, source, expected) in fixture::cases() {
        let n = data.modpara.nsite as usize;
        let header = format!("sites={n} source={source:?}");
        let num: Vec<_> = (0..2 * n)
            .map(|i| ((source[i / 64] >> (i % 64)) & 1) as i64)
            .collect();
        let x: Vec<_> = (0..2 * n).filter(|&i| num[i] != 0).collect();
        let diagonal = ClassicDiagonal::new(&data).evaluate(&num).unwrap();
        let mut actual = Vec::new();
        let rows = ClassicRows::new(&data);
        let count = rows.visit_row(&x, diagonal, |y, w| {
            let mut key = vec![0u64; source.len()];
            for &i in y {
                key[i / 64] |= 1 << (i % 64);
            }
            actual.push((key, w));
        });
        assert_eq!(count, expected.len());
        assert_eq!(actual.len(), expected.len(), "{header}");
        total += actual.len();
        for ((key, w), (target, z)) in actual.into_iter().zip(expected) {
            assert_eq!(key, target, "{header}");
            // Dyadic coefficients and at most one crossing sign per pair.
            assert!((w - z).norm() <= 8. * f64::EPSILON, "{header} {w} != {z}");
        }
    }
    assert_eq!(total, 20);
}
