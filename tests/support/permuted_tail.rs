//! Sparse path with two extra links and one dominant pivot (#1515).

pub fn permuted_tail(perm: [usize; 8], [h, f, t, z]: [f64; 4], x: f64, a35: f64) -> [f64; 64] {
    let mut a = [0.; 64];
    let mut put = |i: usize, j: usize, v| {
        let (r, c) = (perm[i], perm[j]);
        a[r + 8 * c] = v;
        a[c + 8 * r] = -v;
    };
    for (i, v) in [1., 1., h, 6. * h, f, t, z].into_iter().enumerate() {
        put(i, i + 1, v);
    }
    put(0, 5, -0.5);
    put(2, 5, 0.5);
    put(4, 6, x);
    put(3, 5, a35);
    a
}
