//! Test helpers shared by the root tests and the CUDA gate: deterministic plane generators,
//! a dense LU determinant and the invariants (`Pf^2 = det`, `||A A^-1 - I||`, skew
//! structure) used by all backends. Not part of the stable API.
#![allow(missing_docs)]

use crate::{BatchedPfaffian, PfScalar, PlaneStatus};
use num_complex::Complex64;

/// Scalar helpers needed by the generic test code.
pub trait TestScalar:
    PfScalar
    + std::ops::Mul<Output = Self>
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    const COMPLEX: bool;
    fn from_pair(re: f64, im: f64) -> Self;
    fn modulus(self) -> f64;
    fn zero() -> Self;
    fn one() -> Self;
}

impl TestScalar for f64 {
    const COMPLEX: bool = false;
    fn from_pair(re: f64, _im: f64) -> Self {
        re
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
}

impl TestScalar for Complex64 {
    const COMPLEX: bool = true;
    fn from_pair(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
    fn modulus(self) -> f64 {
        self.norm()
    }
    fn zero() -> Self {
        Complex64::new(0.0, 0.0)
    }
    fn one() -> Self {
        Complex64::new(1.0, 0.0)
    }
}

/// A tiny real right-hand side in a skew solve with a large complex
/// component (#1467). The remaining pairs do not affect the first six
/// sites. Reverse with -P A Pᵀ to exercise the other solve order while
/// preserving the Pfaffian, where P reverses every site index.
pub fn small_rhs_plane<T: TestScalar>(n: usize, q: i32, phased: bool, reversed: bool) -> Vec<T> {
    assert!(n >= 6 && n.is_multiple_of(2));
    let h = 2_f64.powi(-275);
    let delta = f64::from(q) * f64::from_bits(1);
    let mut a = vec![T::zero(); n * n];
    let mut put = |i: usize, j: usize, x: T| {
        let (i, j) = if reversed {
            (n - 1 - j, n - 1 - i)
        } else {
            (i, j)
        };
        a[i + n * j] = x;
        a[j + n * i] = -x;
    };
    put(0, 1, T::from_pair(2_f64.powi(800), 0.));
    put(1, 2, T::from_pair(6. * h, if phased { 1. / h } else { 0. }));
    put(2, 3, T::from_pair(h, 0.));
    put(3, 4, T::one());
    put(4, 5, T::one());
    put(0, 3, T::from_pair(0.5, 0.));
    put(0, 5, T::from_pair(-0.5, 0.));
    put(2, 5, T::from_pair(-delta, 0.));
    for i in (6..n).step_by(2) {
        put(i, i + 1, T::one());
    }
    a
}

/// Worst componentwise-scaled residual of AB and BA for a sparse skew
/// input A. Use each dot product and one unit of I as its own scale.
/// A global condition bound can conceal a lost multiplier. The two
/// inverse triangles can come from different recurrences.
pub fn skew_inverse_residuals<T: TestScalar>(a: &[T], b: &[f64], n: usize) -> [f64; 2] {
    assert_eq!(a.len(), n * n);
    assert_eq!(b.len(), a.len() * T::lanes());
    let read = |i: usize, j: usize| {
        let v = &b[(i + n * j) * T::lanes()..];
        T::from_pair(v[0], if T::COMPLEX { v[1] } else { 0. })
    };
    let mut worst = [0_f64; 2];
    let mut support = Vec::new();
    for i in 0..n {
        support.clear();
        support.extend((0..n).filter(|&k| a[i + k * n] != T::zero()));
        for j in 0..n {
            let mut r = [if i == j { -T::one() } else { T::zero() }; 2];
            let mut scale = [1.; 2];
            for &k in &support {
                let terms = [a[i + k * n] * read(k, j), read(j, k) * a[k + i * n]];
                for t in 0..2 {
                    r[t] = r[t] + terms[t];
                    scale[t] += terms[t].modulus();
                }
            }
            for t in 0..2 {
                assert!(
                    scale[t].is_finite() && r[t].modulus().is_finite(),
                    "({i},{j})"
                );
                worst[t] = worst[t].max(r[t].modulus() / scale[t]);
            }
        }
    }
    worst
}

/// Check the two independent component scales in the mixed six-site
/// cofactor. The inverse lanes are in column-major, interleaved order.
pub fn check_small_rhs_inverse<T: TestScalar>(
    a: &[T],
    b: &[f64],
    n: usize,
    q: i32,
    phased: bool,
    reversed: bool,
) {
    let tag = (n, q, phased, reversed, T::COMPLEX);
    assert!(b.iter().all(|x| x.is_finite()), "{tag:?}");
    // Three factors in Pf and at most three nonzero terms in a row
    // of the six-site block. Allow rounding of complex arithmetic.
    let tol = 16. * f64::EPSILON;
    let [ab, ba] = skew_inverse_residuals(a, b, n);
    assert!(ab <= tol && ba <= tol, "{tag:?} AB={ab:e} BA={ba:e}");
    // B34 = -(A01 A25 + A05 A12)/Pf. The denominator correction
    // is below one ulp. For -P A Pᵀ, B'(n-5,n-4) equals B(3,4).
    let re = f64::from(3 + 2 * q) * 2_f64.powi(-800);
    let im = if phased { 2_f64.powi(-251) } else { 0. };
    let r = if reversed { n - 5 } else { 3 };
    for (i, j, sign) in [(r, r + 1, 1.), (r + 1, r, -1.)] {
        let offset = T::lanes() * (i + n * j);
        for (&x, y) in b[offset..][..T::lanes()].iter().zip([re, im]) {
            assert!(
                (x - sign * y).abs() <= tol * y.abs(),
                "{tag:?} B({i},{j}) got {x:e}, expected {:e}",
                sign * y
            );
        }
    }
}

/// Four-by-four plane with Pfaffian `-z` and inverse entry (0,1) equal to
/// `4 / z`. The first ZSKR2 step must cancel the two unit terms first.
pub fn cancelling_plane<T: TestScalar>(z: T) -> [T; 16] {
    let mut a = [T::zero(); 16];
    for (i, j, value) in [
        (0, 1, T::one()),
        (0, 2, T::one()),
        (0, 3, T::from_pair(-2., 0.)),
        (1, 2, T::from_pair(2., 0.)),
        (1, 3, z),
        (2, 3, T::from_pair(4., 0.)),
    ] {
        a[i + 4 * j] = value;
        a[j + 4 * i] = -value;
    }
    a
}

/// Nonsingular and singular planes with one overflowing rank-two
/// coefficient. The first pivot is p. The product x * ((1/p) * y)
/// equals 13 * 2^53, but (x/p) * y rounds down by 16. Only the
/// coefficient of big overflows. It is unused in the 4x4 upper triangle
/// and contributes to a different column in the 6x6 case.
pub fn rank_two_overflow_planes<T: TestScalar>(n: usize) -> Vec<T> {
    assert!(matches!(n, 4 | 6));
    let p = 23. / 128.;
    let x = 13. / 128.;
    let y = 23. * 2_f64.powi(53);
    let big = 2_f64.powi(1023);
    let mut planes = vec![T::zero(); 2 * n * n];
    for (plane, delta) in planes.chunks_exact_mut(n * n).zip([16., 0.]) {
        let mut set = |i, j, value| {
            let a = T::from_pair(value, 0.);
            plane[i + n * j] = a;
            plane[j + n * i] = -a;
        };
        set(0, 1, -13. * 2_f64.powi(53) + delta);
        set(0, n - 1, x);
        set(1, n - 2, y);
        set(n - 2, n - 1, p);
        if n == 4 {
            set(0, 2, big);
        } else {
            set(0, 3, -(x / p) * big);
            set(2, 3, 2_f64.powi(1000));
            set(3, 4, big);
        }
    }
    planes
}

/// Expanding along row 2 in the 6x6 case leaves one extra pair.
/// Pf = pair * (A01 * p + x * y) = pair * delta * p.
pub fn check_rank_two_overflow<T: TestScalar>(
    n: usize,
    inv: &[T],
    pf: &[T],
    status: &[PlaneStatus],
) {
    assert!(matches!(n, 4 | 6));
    let pair = if n == 4 { 1. } else { 2_f64.powi(1000) };
    assert_eq!(
        status,
        [PlaneStatus::Ok, PlaneStatus::ZeroPivot { row: 1 }],
        "n={n}"
    );
    assert_eq!(inv.len(), 2 * n * n);
    assert_eq!(pf.len(), 2);
    // The cancellation is exact. Allow rounding for the pivot products
    // and the cofactor inv[1,0] = pair * p / Pf.
    let tol = 8. * f64::EPSILON;
    let expected = 2.875 * pair;
    assert!((pf[0] - T::from_pair(expected, 0.)).modulus() <= tol * expected);
    assert!((inv[1] - T::from_pair(1. / 16., 0.)).modulus() <= tol / 16.);
    assert_eq!(pf[1], T::zero());
    assert!(inv[n * n..].iter().all(|&v| v == T::zero()));
}

/// Column-major plane, Pfaffian and true inverse for Julia-mVMC#150.
/// The first rank-two update on the six core indices forms h + h/2.
/// Setting connected=false and n=10 gives the original C reproducer.
pub fn rank_two_growth<T: TestScalar>(
    n: usize,
    connected: bool,
    h: f64,
    phased: bool,
) -> (Vec<T>, T, Vec<T>) {
    rank_two_growth_with_x(n, connected, h, phased, 2.)
}

/// As [`rank_two_growth`], with A01 = x before the optional phases.
/// This rescales row and column 1, so only row and column 1 of the
/// inverse depend on x. Values close to 2^1022 stress both range limits.
pub fn rank_two_growth_with_x<T: TestScalar>(
    n: usize,
    connected: bool,
    h: f64,
    phased: bool,
    x: f64,
) -> (Vec<T>, T, Vec<T>) {
    growth_case(n, connected, h, phased, x, 0.)
}

/// The connected growth case with a second, tiny nonzero in row 1.
/// Before phasing, A15 = 2^-512 and B04 = 2^-515 for B = A⁻¹.
pub fn small_nonzero_inverse<T: TestScalar>(n: usize, phased: bool) -> (Vec<T>, T, Vec<T>) {
    growth_case(n, true, 1., phased, 2., 2_f64.powi(-512))
}

fn growth_case<T: TestScalar>(
    n: usize,
    connected: bool,
    h: f64,
    phased: bool,
    x: f64,
    y: f64,
) -> (Vec<T>, T, Vec<T>) {
    assert!(n >= 6 && n.is_multiple_of(2));
    let mut a = vec![T::zero(); n * n];
    let mut inv = a.clone();
    let mut set = |i, j, x, y| {
        a[i + j * n] = T::from_pair(x, 0.);
        a[j + i * n] = T::from_pair(-x, 0.);
        inv[i + j * n] = T::from_pair(y, 0.);
        inv[j + i * n] = T::from_pair(-y, 0.);
    };
    let p = if connected { 2 } else { n - 4 };
    let (q, r, s) = (p + 1, p + 2, p + 3);
    // Row q forces pq, which in turn forces rs and 01, giving
    // Pf = x * 1 * 4. The fourth arguments are the signed cofactors / Pf.
    set(0, 1, x, -1. / x);
    set(p, q, 1., -1.);
    set(r, s, 4., -0.25);
    set(0, s, 2., 0.);
    set(p, r, h, 0.);
    set(0, p, h, 0.);
    set(1, q, 0., 1.5 * (h / x));
    set(1, r, 0., -0.5 / x);
    set(q, s, 0., 0.25 * h);
    if y != 0. {
        // A1s changes three cofactors. Pf stays 4x since pairing
        // 1 with s would leave r without a partner after pq.
        let b = 0.25 * (y / x);
        set(1, s, y, 0.);
        set(0, q, 0., -h * b);
        set(0, r, 0., b);
        set(q, r, 0., h * b);
    }
    if connected {
        // Extending the chain by a unit pair copies column s of the
        // core inverse into every new odd column above the chain.
        for i in (6..n).step_by(2) {
            set(i - 1, i, 1., 0.);
            set(q, i + 1, 0., 0.25 * h);
            set(r, i + 1, 0., -0.25);
            for j in (i + 1..n).step_by(2) {
                set(i, j, if j == i + 1 { 1. } else { 0. }, -1.);
            }
        }
    } else {
        for i in (2..p).step_by(2) {
            set(i, i + 1, 1., -1.);
        }
    }
    let mut pf = T::from_pair(4. * x, 0.);
    if phased && T::COMPLEX {
        // A -> DAD, inverse -> D^-1 A^-1 D^-1, det(D) = i.
        let z = T::from_pair(0., 1.);
        let minus = -T::one();
        for (i, d, di) in [
            (0, z, -z),
            (1, minus, minus),
            (q, -z, z),
            (r, minus, minus),
            (s, z, -z),
        ] {
            for j in 0..n {
                for k in [i + n * j, j + n * i] {
                    a[k] = a[k] * d;
                    inv[k] = inv[k] * di;
                }
            }
        }
        pf = T::from_pair(0., 4. * x);
    }
    (a, pf, inv)
}

/// Check every entry of the true inverse and a finite, componentwise
/// scaled identity residual for [`rank_two_growth`] (both triangles).
pub fn check_rank_two_growth<T: TestScalar>(n: usize, a: &[T], inv: &[T], expected: &[T]) {
    assert_eq!([a.len(), inv.len(), expected.len()], [n * n; 3]);
    // Each cofactor uses at most three products and one division.
    // Allow for complex arithmetic and subnormal intermediate pivots.
    let tol = 16. * f64::EPSILON;
    for (&x, &y) in inv.iter().zip(expected) {
        // A01 near the finite limit produces subnormal cofactors.
        // Keep a rounding unit at that scale and an absolute bound for zeros.
        let bound = if y == T::zero() {
            tol
        } else {
            16. * (f64::EPSILON * y.modulus() + f64::from_bits(1))
        };
        assert!((x - y).modulus() <= bound, "{x:?} vs {y:?}");
    }
    // (A/4) B = I/4 avoids forming 2 * (3h/4). Compare the backward
    // error to the sum of absolute products, including the identity.
    let quarter = T::from_pair(0.25, 0.);
    let mut row = Vec::new();
    for i in 0..n {
        row.clear();
        for k in 0..n {
            let x = a[i + k * n];
            if x != T::zero() {
                row.push((k, x * quarter));
            }
        }
        for j in 0..n {
            let mut residual = if i == j { -quarter } else { T::zero() };
            let mut scale = residual.modulus();
            for &(k, x) in &row {
                let term = x * inv[k + j * n];
                residual = residual + term;
                scale += term.modulus();
            }
            assert!(
                scale.is_finite() && residual.modulus() <= tol * scale,
                "n={n} ({i},{j}) residual={residual:?} scale={scale}"
            );
        }
    }
}

/// Tridiagonal inputs from Julia-mVMC#148. Reversing the endpoint
/// scales exchanges the affected forward and backward recurrences.
pub fn tridiagonal_planes<T: TestScalar>(n: usize) -> Vec<T> {
    assert!(n >= 4 && n.is_multiple_of(2));
    let small = f64::MIN_POSITIVE;
    let large = small.recip();
    let p = 2_f64.powi(-500);
    let triples = [
        (1., 8., 1.),
        (small, 8., large),
        (large, 8., small),
        (2_f64.powi(-1020), 1024., 2_f64.powi(1020)),
        (2_f64.powi(1020), 1024., 2_f64.powi(-1020)),
        (p, 2_f64.powi(30), p),
    ];
    let mut data = vec![T::zero(); triples.len() * n * n];
    for (a, (x, y, t)) in data.chunks_exact_mut(n * n).zip(triples) {
        for i in 0..n - 1 {
            let value = match i {
                0 => T::from_pair(x, 0.),
                1 => T::from_pair(y, 0.5 * y),
                2 => T::from_pair(t, 0.),
                _ => T::one(),
            };
            a[i + (i + 1) * n] = value;
            a[(i + 1) + i * n] = -value;
        }
    }
    data
}

/// Closed-form entries avoid overflowing either side of a residual check
/// for the largest off-diagonal products. The inverse here is A^-1.
pub fn check_tridiagonal_inverses<T: TestScalar>(
    n: usize,
    input: &[T],
    inv: &[T],
    pf: &[T],
    status: &[PlaneStatus],
) {
    use PlaneStatus::{NonFinite, Ok};
    assert_eq!(status, [Ok, Ok, Ok, Ok, Ok, NonFinite], "n={n}");
    assert_eq!(inv.len(), 6 * n * n);
    assert_eq!(pf.len(), 6);
    for (q, plane) in inv.chunks_exact(n * n).enumerate() {
        let a = &input[q * n * n..(q + 1) * n * n];
        let (x, y, t) = (a[n], a[1 + 2 * n], a[2 + 3 * n]);
        let expected_pf = x * t;
        assert!((pf[q] - expected_pf).modulus() <= 8. * f64::EPSILON * expected_pf.modulus());
        if status[q] == NonFinite {
            // |A^-1[0,3]| >= 2^1030. The failed plane still has finite Pf.
            assert!(plane.iter().all(|&v| v == T::zero()));
            continue;
        }
        // For xt = 1 the first pairs have inverses t and x. Every later
        // edge is a unit, so each upper cofactor repeats along the odd columns.
        let upper = |i: usize, j: usize| {
            if !i.is_multiple_of(2) || j.is_multiple_of(2) {
                return T::zero();
            }
            match (i, j) {
                (0, 1) => -t,
                (0, _) => -y,
                (2, _) => -x,
                _ => -T::one(),
            }
        };
        for (k, &actual) in plane.iter().enumerate() {
            let (i, j) = (k % n, k / n);
            let expected = if i < j { upper(i, j) } else { -upper(j, i) };
            // The nonzero entries use at most two divisions and a complex
            // product. Allow for final subnormal rounding in the small pair.
            let tol = 8. * (f64::EPSILON * expected.modulus() + f64::from_bits(1));
            assert!(
                (actual - expected).modulus() <= tol,
                "n={n}, q={q}, ({i},{j}): got {actual:?}, expected {expected:?}"
            );
        }
    }
}

/// Mixed batch for the subnormal pivot in tmisawa/Julia-mVMC#147.
/// Unit spectator pairs connected by single edges preserve the leading
/// 4×4 Pfaffian and inverse block while avoiding artificial zero pivots.
pub fn bounded_pivot_planes<T: TestScalar>(n: usize) -> Vec<T> {
    assert!(n >= 4 && n.is_multiple_of(2));
    let p = f64::MIN_POSITIVE / 256.;
    let large = 2_f64.powi(1000);
    let u = f64::from_bits(1);
    let mut data = vec![T::zero(); 8 * n * n];
    for (q, a) in data.chunks_exact_mut(n * n).enumerate() {
        let mut pair = |i: usize, j: usize, x: T| {
            a[i + n * j] = x;
            a[j + n * i] = -x;
        };
        for i in 3..n - 1 {
            pair(
                i,
                i + 1,
                T::from_pair(if i % 2 == 0 { 1. } else { 0.5 }, 0.),
            );
        }
        let real = |x| T::from_pair(x, 0.);
        let (a01, a02, a12, a13, a23) = match q {
            0 => (real(1.), real(1.), real(0.5), real(0.), real(1.)),
            1 => (real(1.), real(p), real(p / 2.), real(0.), real(1.)),
            2 => continue, // A23 is zero, above an all-zero 4x4 prefix.
            3 => (real(large), real(large), real(0.), real(p / 2.), real(p)),
            4 => (real(f64::MAX), real(1.), real(0.), real(0.), real(2.)),
            5 => (real(-1.), real(p), real(-p), real(0.), real(1.)),
            // In the complex plane A12/A02 = -i/2, without conjugation.
            6 => (
                if T::COMPLEX {
                    T::from_pair(0., -1.)
                } else {
                    real(-1.)
                },
                T::from_pair(p, p),
                T::from_pair(p / 2., -p / 2.),
                real(0.),
                real(1.),
            ),
            // In the complex plane A12/A02 = (5+i)/13. An unscaled
            // Smith division rounds to 1/2 and loses the imaginary part.
            _ => (
                real(1.),
                T::from_pair(3. * u, 2. * u),
                T::from_pair(u, u),
                real(0.),
                real(f64::MIN_POSITIVE),
            ),
        };
        for (i, j, x) in [
            (0, 1, a01),
            (0, 2, a02),
            (1, 2, a12),
            (1, 3, a13),
            (2, 3, a23),
        ] {
            pair(i, j, x);
        }
    }
    data
}

/// Analytic checks shared by the CPU and resident CUDA tests (#1441).
pub fn check_bounded_pivots<T: TestScalar>(
    n: usize,
    input: &[T],
    inv: &[T],
    pf: &[T],
    status: &[PlaneStatus],
) {
    use PlaneStatus::{NonFinite, Ok, ZeroPivot};
    assert_eq!(
        status,
        [
            Ok,
            Ok,
            ZeroPivot { row: 3 },
            NonFinite,
            NonFinite,
            Ok,
            Ok,
            Ok
        ]
    );
    for (q, plane) in inv.chunks_exact(n * n).enumerate() {
        let a = &input[q * n * n..(q + 1) * n * n];
        // Pf = A01 A23 - A02 A13. Plane 3 has Pf=2^-31 and
        // |inv[2,3]|=2^1031. Plane 4 overflows the Pfaffian itself.
        if q == 4 {
            assert!(!pf[q].modulus().is_finite());
        } else {
            let expected = a[n] * a[2 + 3 * n] - a[2 * n] * a[1 + 3 * n];
            assert!((pf[q] - expected).modulus() <= 8. * f64::EPSILON * expected.modulus());
        }
        if status[q] != Ok {
            assert!(plane.iter().all(|&x| x == T::zero()));
            continue;
        }
        assert!(plane.iter().all(|x| x.modulus().is_finite()));
        // Bound the residual by eight roundings per row
        // and check both tiny cofactors on their own scale as well.
        let residual = identity_residual(a, plane, n);
        assert!(
            residual <= 8. * n as f64 * f64::EPSILON,
            "q={q} residual={residual}"
        );
        for (i, cofactor) in [(0, -a[1 + 2 * n]), (1, a[2 * n])] {
            // Compare the last plane in inverse units. Multiplying back
            // by its tiny Pfaffian would round away the error of interest.
            let (actual, expected) = if q == 7 {
                (
                    plane[i + 3 * n],
                    cofactor * T::from_pair(1. / f64::MIN_POSITIVE, 0.),
                )
            } else {
                (plane[i + 3 * n] * pf[q], cofactor)
            };
            let err = (actual - expected).modulus();
            assert!(
                err <= 8. * (f64::EPSILON * expected.modulus() + f64::from_bits(1)),
                "q={q} row={i} err={err}"
            );
        }
    }
}

/// Small LCG, uniform in (-1, 1).
pub struct Lcg(pub u64);

impl Lcg {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// `planes` random skew-symmetric `n x n` planes (column-major, both triangles filled).
pub fn random_planes<T: TestScalar>(n: usize, planes: usize, seed: u64) -> Vec<T> {
    let mut rng = Lcg(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut out = vec![T::zero(); n * n * planes];
    for p in 0..planes {
        let a = &mut out[p * n * n..(p + 1) * n * n];
        for j in 0..n {
            for i in 0..j {
                let v = T::from_pair(rng.uniform(), if T::COMPLEX { rng.uniform() } else { 0.0 });
                a[i + j * n] = v;
                a[j + i * n] = -v;
            }
        }
    }
    out
}

/// Dense LU determinant with partial pivoting (column-major `n x n`, consumed).
pub fn det<T: TestScalar>(mut a: Vec<T>, n: usize) -> T {
    let mut det = T::one();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k + k * n].modulus();
        for i in k + 1..n {
            let v = a[i + k * n].modulus();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best == 0.0 {
            return T::zero();
        }
        if piv != k {
            for j in 0..n {
                a.swap(k + j * n, piv + j * n);
            }
            det = -det;
        }
        let d = a[k + k * n];
        det = det * d;
        for i in k + 1..n {
            let f = a[i + k * n] / d;
            for j in k + 1..n {
                let t = f * a[k + j * n];
                a[i + j * n] = a[i + j * n] - t;
            }
        }
    }
    det
}

/// Frobenius norm.
pub fn fro<T: TestScalar>(a: &[T]) -> f64 {
    a.iter().map(|x| x.modulus().powi(2)).sum::<f64>().sqrt()
}

/// `max_ij |(A B)_ij - delta_ij|` (column-major).
pub fn identity_residual<T: TestScalar>(a: &[T], b: &[T], n: usize) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut acc = T::zero();
            for k in 0..n {
                acc = acc + a[i + k * n] * b[k + j * n];
            }
            let want = if i == j { T::one() } else { T::zero() };
            worst = worst.max((acc - want).modulus());
        }
    }
    worst
}

/// Largest `|A[i,j] + A[j,i]|` relative to the matrix scale.
pub fn skew_defect<T: TestScalar>(a: &[T], n: usize) -> f64 {
    let scale = a
        .iter()
        .map(|x| x.modulus())
        .fold(0.0, f64::max)
        .max(f64::MIN_POSITIVE);
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            worst = worst.max((a[i + j * n] + a[j + i * n]).modulus());
        }
    }
    worst / scale
}

/// Invariant report for one backend result against its input.
pub struct Invariants {
    pub max_identity_residual: f64,
    pub max_skew_defect: f64,
    pub max_pf2_det_rel: f64,
}

/// Check `Pf^2 = det`, `A * inv = I`, skew structure of `inv` for every `Ok` plane.
pub fn invariants<T: TestScalar>(planes: &[T], out: &BatchedPfaffian<T>) -> Invariants {
    let n = out.n;
    let nn = n * n;
    let mut inv = Invariants {
        max_identity_residual: 0.0,
        max_skew_defect: 0.0,
        max_pf2_det_rel: 0.0,
    };
    for p in 0..out.planes() {
        if out.status[p] != PlaneStatus::Ok {
            continue;
        }
        let a = &planes[p * nn..(p + 1) * nn];
        let ainv = &out.inv[p * nn..(p + 1) * nn];
        inv.max_identity_residual = inv.max_identity_residual.max(identity_residual(a, ainv, n));
        inv.max_skew_defect = inv.max_skew_defect.max(skew_defect(ainv, n));
        let d = det(a.to_vec(), n);
        let pf2 = out.pf[p] * out.pf[p];
        let rel = (pf2 - d).modulus() / d.modulus().max(f64::MIN_POSITIVE);
        inv.max_pf2_det_rel = inv.max_pf2_det_rel.max(rel);
    }
    inv
}
