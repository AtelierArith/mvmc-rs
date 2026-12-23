//! Off-axis cancellation next to a tridiagonal tail (#1521).
use super::super::{
    ratios::{binary_pivot, EDGES},
    rebuild, PfScalar,
};
use super::{cuda_devices, probe, sentinel, CudaEngine, Mode};
use num_complex::Complex64 as Z;

const N: usize = 8;
type Matrix = [Z; N * N];

struct Plane {
    a: Matrix,
    pf: Z,
    cofactor: Matrix,
    info: i32,
    separator: bool,
}

fn detached_cases(fp32: bool) -> Vec<([Z; 6], Z, bool)> {
    let mut cases = Vec::new();
    // At the largest scales M01/T01 underflows before multiplication
    // by T12 brings the result back in range.
    for p in [Z::new(5., 19.), Z::new(19., 5.)] {
        for power in if fp32 {
            [32, -32, 88, -88]
        } else {
            [64, -320, 575, -900]
        } {
            cases.extend(
                binary_pivot::permuted_cases(p, power, fp32)
                    .into_iter()
                    .map(|(a, pf)| (a, pf, false)),
            );
        }
    }
    cases.extend(limit_cases(fp32));
    cases
}

fn limit_cases(fp32: bool) -> Vec<([Z; 6], Z, bool)> {
    let mut cases = Vec::new();
    // B02 = q/(g d). The imaginary component reaches 2^1024
    // (2^128 in FP32) at the smaller g. One step in q.re+d away
    // from q brings it back inside the range, for either sign.
    let (p, q) = (Z::new(5., 19.), Z::new(1., 4.));
    let (limit, h) = if fp32 {
        (-115, 2f64.powi(-11))
    } else {
        (-998, 2f64.powi(-24))
    };
    for e in [limit, limit + 1] {
        let g = 2f64.powi(e);
        let mut add = |r: f64| {
            let d = r - q.re;
            let overflow = e == limit && d != 0. && d.abs() <= h;
            cases.push((
                [p * g, Z::from(g), Z::ZERO, Z::ONE, p * q, Z::new(r, q.im)],
                p * (g * d),
                overflow,
            ));
        };
        add(q.re);
        for d in [h, -h] {
            let r = q.re + d;
            add(r);
            if fp32 {
                add(f64::from((r as f32).next_down()));
                add(f64::from((r as f32).next_up()));
            } else {
                add(r.next_down());
                add(r.next_up());
            }
        }
    }
    cases
}

// Put the quartet first, last or between two unit paths.
fn linked(upper: [Z; 6], pf: Z, start: usize, bridge: f64, info: i32) -> Plane {
    linked_paths(upper, pf, start, [bridge; 2], info)
}

fn linked_paths(upper: [Z; 6], pf: Z, start: usize, [left, right]: [f64; 2], info: i32) -> Plane {
    let mut a = [Z::ZERO; N * N];
    let mut cofactor = [Z::ZERO; N * N];
    let put = |m: &mut Matrix, i: usize, j: usize, z: Z| {
        m[i + j * N] = z;
        m[j + i * N] = -z;
    };
    for i in 0..start {
        put(
            &mut a,
            i,
            i + 1,
            if i + 1 == start {
                Z::from(left)
            } else {
                Z::ONE
            },
        );
    }
    for i in (0..start).step_by(2) {
        for j in (i + 1..start).step_by(2) {
            put(&mut cofactor, i, j, -pf);
        }
    }
    let end = start + 4;
    for j in end..N {
        put(
            &mut a,
            j - 1,
            j,
            if j == end { Z::from(right) } else { Z::ONE },
        );
    }
    for i in (end..N).step_by(2) {
        for j in (i + 1..N).step_by(2) {
            put(&mut cofactor, i, j, -pf);
        }
    }
    let [x, y, z, d, e, f] = upper;
    for (((i, j), v), w) in EDGES.into_iter().zip(upper).zip([-f, e, -d, -z, y, -x]) {
        put(&mut a, start + i, start + j, v);
        put(&mut cofactor, start + i, start + j, w);
        if j == 3 {
            for l in (end + 1..N).step_by(2) {
                put(&mut cofactor, start + i, l, w * right);
            }
        }
        if i == 0 {
            for k in (0..start).step_by(2) {
                put(&mut cofactor, k, start + j, w * left);
                if j == 3 {
                    for l in (end + 1..N).step_by(2) {
                        put(&mut cofactor, k, l, w * left * right);
                    }
                }
            }
        }
    }
    Plane {
        a,
        pf,
        cofactor,
        info,
        separator: false,
    }
}

fn cases(fp32: bool) -> Vec<Plane> {
    let (step, small, large, neighbours) = if fp32 {
        (
            -11,
            -72,
            44,
            [2f32.next_down() as f64, 2f32.next_up() as f64],
        )
    } else {
        (-24, -575, 350, [2f64.next_down(), 2f64.next_up()])
    };
    let mut planes = Vec::new();
    let mut tails = vec![(1., 1.), (2f64.powi(small), 2f64.powi(large))];
    if !fp32 {
        // g/h overflows but the solution only needs the quotient (g/h)/g.
        tails.push((2f64.powi(-900), 2f64.powi(350)));
    }
    for (h, g) in tails {
        for reflected in [false, true] {
            // -J A J preserves Pf. Its upper cofactors undergo the same reflection.
            let put = |m: &mut Matrix, i, j, z: Z| {
                let (r, c) = if reflected {
                    (N - 1 - j, N - 1 - i)
                } else {
                    (i, j)
                };
                m[r + c * N] = z;
                m[c + r * N] = -z;
            };
            let mut add = |head: [Z; 6], pf: Z, right: bool| {
                let [a, b, c, d, e, f] = head;
                let mut input = [Z::ZERO; N * N];
                let mut cofactor = [Z::ZERO; N * N];
                for (((i, j), v), w) in EDGES.into_iter().zip(head).zip([-f, e, -d, -c, b, -a]) {
                    put(&mut input, i, j, v);
                    // B[i,5] = B[i,7] = B[i,3] since A34/A45 = A56/A67 = 1.
                    let c = w * (h * g);
                    put(&mut cofactor, i, j, c);
                    if j == 3 {
                        put(&mut cofactor, i, 5, c);
                        put(&mut cofactor, i, 7, c);
                    }
                }
                for (i, z) in [(3, h), (4, h), (5, g), (6, g)] {
                    put(&mut input, i, i + 1, z.into());
                }
                put(&mut cofactor, 4, 5, -pf * g);
                put(&mut cofactor, 4, 7, -pf * g);
                put(&mut cofactor, 6, 7, -pf * h);
                // Descending elimination reaches an empty column at 5
                // for the reflected left product and at 1 otherwise.
                let info = if pf != Z::ZERO {
                    0
                } else if reflected && !right {
                    5
                } else {
                    1
                };
                planes.push(Plane {
                    a: input,
                    pf: pf * (h * g),
                    separator: false,
                    cofactor,
                    info,
                });
            };
            for (p, q) in [
                (Z::new(5., 19.), Z::new(1., 4.)),
                (Z::new(1., 12.), Z::new(1., 4.)),
                (Z::new(5., 19.), Z::new(1.5, 1.5)),
                (Z::new(12., 1.), Z::new(1., 1.)),
            ] {
                for x in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
                    let y = x.conj() * p * q;
                    for z in [Z::ZERO, Z::ONE] {
                        for delta in [0., 2f64.powi(step), -2f64.powi(step)] {
                            // The competing product vanishes even with z = 1.
                            add([delta - q, Z::ZERO, x, y, z, p], delta * p, false);
                            add([delta + q, y, Z::ZERO, z, x, p], delta * p, true);
                        }
                    }
                }
            }
            // Two contributing products and the nearest representable
            // perturbations on either side of a singular plane.
            let y = Z::new(-71., 39.);
            add(
                [Z::ZERO, y, Z::ONE, y, Z::ONE, Z::new(5., 19.)],
                Z::ZERO,
                false,
            );
            let (p, q) = (Z::from(2.), Z::new(1., 2.));
            for v in neighbours {
                let y = Z::new(v, 4.);
                add([-q, Z::ZERO, Z::ONE, y, Z::ZERO, p], v - p, false);
                add([q, y, Z::ZERO, Z::ZERO, Z::ONE, p], p - v, true);
            }
            if h != 1. || g != 1. {
                continue;
            }
            if !fp32 {
                // A raw product residual can underflow here. Singular
                // and both signed cases still have representable outputs.
                let (p, q) = (Z::new(5., 19.), Z::new(1., 4.));
                let scale = 2f64.powi(-972);
                for d in [0., 2f64.powi(-24), -2f64.powi(-24)] {
                    add(
                        [p * scale, Z::from(scale), Z::ZERO, Z::ONE, p * q, q + d],
                        p * (scale * d),
                        true,
                    );
                }
            }
            // With a connected prefix the original order can mix two
            // rounded updates. Both signs and the final zero pivot must
            // agree with the free-end elimination of this unit chain.
            {
                let (p, q) = (Z::new(5., 19.), Z::new(1., 4.));
                let s = 2f64.powi(if fp32 { -114 } else { -997 });
                let x = Z::from(s);
                for d in [0., 2f64.powi(step), -2f64.powi(step)] {
                    let pf = p * (s * d);
                    add([q + d, Z::ZERO, p * q, x, Z::ONE, -p * s], -pf, true);
                    add([Z::ZERO, q + d, p * q, -x, -p * s, Z::ONE], pf, true);
                }
            }
            // Place the same quartet on either side of two independent
            // unit pairs. The original zero column differs after reflection.
            for (upper, pf, overflow) in detached_cases(fp32) {
                let [a, b, c, d, e, f] = upper;
                let mut input = [Z::ZERO; N * N];
                let mut cofactor = [Z::ZERO; N * N];
                for (((i, j), v), w) in EDGES.into_iter().zip(upper).zip([-f, e, -d, -c, b, -a]) {
                    put(&mut input, i, j, v);
                    put(&mut cofactor, i, j, w);
                }
                for i in [4, 6] {
                    put(&mut input, i, i + 1, Z::ONE);
                    put(&mut cofactor, i, i + 1, -pf);
                }
                let info = if overflow {
                    -1
                } else if pf != Z::ZERO {
                    0
                } else if reflected {
                    5
                } else {
                    6
                };
                planes.push(Plane {
                    a: input,
                    cofactor,
                    pf,
                    info,
                    separator: true,
                });
            }
        }
    }
    for (upper, pf, overflow) in limit_cases(fp32) {
        let [a, b, _, d, e, f] = upper;
        let info = |zero| {
            if overflow {
                -1
            } else if pf == Z::ZERO {
                zero
            } else {
                0
            }
        };
        planes.push(linked(upper, pf, 2, 1., info(3)));
        planes.push(linked([-a, d, e, b, Z::ZERO, f], -pf, 2, 1., info(1)));
    }
    // B03 of the inner block reaches the top binade before a
    // bridge scales it by four. Overflow after the first or second
    // bridge must leave the finite Pfaffian available in both APIs.
    let (p, q) = (Z::new(5., 19.), Z::new(1., 4.));
    for shift in [0, 2, 4] {
        let g = 2f64.powi(if fp32 { -114 + shift } else { -997 + shift });
        for d in [-2f64.powi(step), 2f64.powi(step)] {
            let upper = [p * g, Z::ZERO, Z::from(g), p * q, Z::ONE, -(q + d)];
            let info = if shift < 4 { -1 } else { 0 };
            planes.push(linked(upper, -p * (g * d), 2, 4., info));
        }
    }
    // The central B13 is finite. A single weight of eight takes
    // its imaginary part to 2^128 (FP32) or 2^1024 (FP64). At the
    // next larger scale both triangles must again be available.
    for shift in [0, 1] {
        let g = 2f64.powi(if fp32 { -112 + shift } else { -995 + shift });
        for d in [-2f64.powi(step), 2f64.powi(step)] {
            let upper = [-p * g, p * q, Z::ONE, Z::ZERO, Z::from(g), -(q + d)];
            let info = if shift == 0 { -1 } else { 0 };
            planes.push(linked(upper, p * (g * d), 2, 8., info));
        }
    }
    // With a larger bridge the fourth quartet vertex can be the
    // first zero after two pivot pairs, at column 3 instead of 1 or 5.
    let (p, q, u) = (Z::new(19., 5.), Z::new(1.5, 1.5), -Z::I);
    for d in [0., 2f64.powi(step), -2f64.powi(step)] {
        let upper = [Z::ZERO, -u * (q + d), -p * q, u * 2., p * 2., -u];
        planes.push(linked(
            upper,
            u * p * (2. * d),
            4,
            4.,
            if d == 0. { 3 } else { 0 },
        ));
    }
    if !fp32 {
        // These links are normal in binary64. At one end link/g
        // underflows, at the other the inverse exceeds the range.
        let q = Z::new(-3., 1.);
        for real in [
            q.re,
            q.re.next_down(),
            q.re.next_up(),
            q.re - 2f64.powi(-24),
            q.re + 2f64.powi(-24),
        ] {
            let r = Z::new(real, q.im);
            let d = real - q.re;
            let (p, g) = (Z::new(5., 19.), 2f64.powi(64));
            let upper = [p * g, Z::ZERO, Z::I * g, p * q, Z::I, -Z::I * r];
            planes.push(linked(
                upper,
                -Z::I * p * (g * d),
                4,
                2f64.powi(-1020),
                i32::from(d == 0.),
            ));
            let g = 2f64.powi(-997);
            let upper = [-q * g, Z::I, q * q, Z::I * g, Z::ZERO, Z::I * r];
            planes.push(linked(
                upper,
                -Z::I * q * (g * d),
                4,
                2f64.powi(100),
                if d == 0. { 1 } else { -1 },
            ));
        }
        // The right path can lose an entire component when the link
        // is divided by g during elimination. Verify both orientations
        // and the cross terms between paths of different weights.
        let (p, q, g) = (Z::new(2., -3.), Z::new(1., 4.), 2f64.powi(64));
        let tiny = 2f64.powi(-1020);
        for real in [
            q.re,
            q.re.next_down(),
            q.re.next_up(),
            q.re - 2f64.powi(-24),
            q.re + 2f64.powi(-24),
        ] {
            let r = Z::new(real, q.im);
            let d = real - q.re;
            let upper = [Z::ONE, p * q, -p * g, r, Z::from(-g), Z::ZERO];
            for (start, links) in [
                (0, [1., tiny]),
                (2, [tiny, tiny]),
                (2, [1., tiny]),
                (2, [tiny, 1.]),
                (4, [tiny, 1.]),
            ] {
                let info = if d == 0. { start as i32 + 1 } else { 0 };
                planes.push(linked_paths(upper, -p * (g * d), start, links, info));
            }
        }
        // A subnormal Pf stays finite even when the inverse overflows.
        let (p, g) = (Z::new(1., 12.), 2f64.powi(-997));
        for real in [q.re.next_down(), q.re.next_up()] {
            let upper = [
                p * g,
                Z::from(-g),
                Z::ZERO,
                -Z::ONE,
                p * q,
                -Z::new(real, q.im),
            ];
            for start in [0, 2, 4] {
                planes.push(linked(
                    upper,
                    -p * (g * (real - q.re)),
                    start,
                    2f64.powi(-120),
                    -1,
                ));
            }
        }
    }
    planes
}

#[test]
fn isolated_analytic_cofactors_satisfy_the_skew_identity() {
    for plane in cases(false).into_iter().chain(cases(true)) {
        // A and cof(A) can share a large factor. Divide one by a
        // power of two before their product to avoid overflowing the
        // identity check even though both operands fit.
        let peak = plane.a.iter().map(|v| v.norm()).fold(0., f64::max);
        let divisor = if peak >= 2f64.powi(511) {
            f64::from_bits((peak.to_bits() >> 52) << 52)
        } else {
            1.
        };
        for i in 0..N {
            for j in 0..N {
                let mut dot = Z::ZERO;
                let mut scale = 0.;
                for k in 0..N {
                    let term = (plane.a[i + k * N] / divisor) * plane.cofactor[k + j * N];
                    dot += term;
                    scale += term.norm();
                }
                let expected = if i == j { plane.pf / divisor } else { Z::ZERO };
                assert!((dot - expected).norm() <= 2. * N as f64 * f64::EPSILON * scale);
            }
        }
    }
}

fn check(plane: &Plane, pf: Z, inverse: &[Z], resident: bool, eps: f64, label: &str) {
    // Use the #1521 product/solve bound for every off-diagonal
    // cofactor, including structural zeros. No absolute floor.
    let close = |x: Z, y: Z| (x - y).norm() <= 16. * eps * y.norm();
    // Batch separator recovery clears Pf on inverse overflow.
    // The resident diagnostic still carries the finite Pfaffian.
    let expected = if !resident && plane.separator && plane.info < 0 {
        Z::ZERO
    } else {
        plane.pf
    };
    assert!(close(pf, expected), "{label} Pf={pf:e} want={expected:e}");
    if plane.info != 0 {
        let old = if resident { sentinel::<Z>() } else { Z::ZERO };
        assert!(inverse.iter().all(|&v| v == old), "{label}");
        return;
    }
    for (i, (&b, &c)) in inverse.iter().zip(&plane.cofactor).enumerate() {
        assert!(b.is_finite(), "{label} index={i}");
        let entry = if resident { -b } else { b };
        if c != Z::ZERO && c.norm() < f64::MIN_POSITIVE * plane.pf.norm() {
            // Compare these subnormal entries before multiplying back
            // by Pf. Allow one least significant bit per component for
            // the different rounding order on the two sides of the link.
            let expected = c / plane.pf;
            let ulp = f64::from_bits(1);
            assert!(expected.norm() > ulp && expected.norm() < f64::MIN_POSITIVE);
            assert!(
                (entry.re - expected.re).abs() <= ulp && (entry.im - expected.im).abs() <= ulp,
                "{label} index={i} got={entry:e} want={expected:e}"
            );
            continue;
        }
        let got = entry * plane.pf;
        if i % N != i / N {
            assert!(close(got, c), "{label} index={i} got={got:e} want={c:e}");
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn isolated_complex_tail_preserves_both_inverse_triangles_and_first_zero_column() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for fp32 in [false, true] {
        let planes = cases(fp32);
        let input: Vec<_> = planes.iter().flat_map(|p| p.a).collect();
        let kernels: &[_] = if fp32 {
            &["pfinv_c32"]
        } else {
            &["pfinv_c64", "pfinv_reference_c64"]
        };
        let eps = if fp32 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        for &kernel in kernels {
            let (inv, pf, status) = rebuild(&mut engine, kernel, Z::as_f64_lanes(&input), N, 2);
            for (k, plane) in planes.iter().enumerate() {
                let label = format!("{kernel} plane={k}");
                assert_eq!(status[k], plane.info, "{label}");
                let got = Z::new(pf[2 * k], pf[2 * k + 1]);
                let inverse: Matrix = std::array::from_fn(|i| {
                    let j = 2 * (k * N * N + i);
                    Z::new(inv[j], inv[j + 1])
                });
                check(plane, got, &inverse, false, eps, &label);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn resident_refactor_keeps_axis_ratios_after_a_site_exchange() {
    use super::super::ratios::{planes, ratios};

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut cases = ratios();
    // Ordinary dense input, with both terms active. Pf = (1+i)4 - 2i(1+i) + 3.
    let u = Z::new(1., 1.);
    cases.push((
        [u, 2. * Z::I, Z::ONE, Z::from(3.), u, Z::from(4.)],
        Z::new(9., 2.),
    ));
    // Use the standalone cofactor bound, without an absolute floor.
    let close = |x: Z, y: Z| (x - y).norm() <= 16. * f64::EPSILON * y.norm();
    for n in [4, 6] {
        let input = planes(n, &cases);
        let check = |pf: &[Z], valid: &[i32], inv: &[Z], exchange: bool, initialized: bool| {
            let site = |i| {
                if exchange && (i == 1 || i == 2) {
                    3 - i
                } else {
                    i
                }
            };
            for (q, &([a, b, c, d, e, f], want)) in cases.iter().enumerate() {
                let label = format!("n={n} exchange={exchange} q={q}");
                let mat = &inv[q * n * n..(q + 1) * n * n];
                assert_eq!(valid[q], i32::from(want != Z::ZERO), "{label}");
                assert!(close(pf[q], if exchange { -want } else { want }), "{label}");
                if want == Z::ZERO {
                    if initialized {
                        assert!(mat.iter().all(|&v| v == sentinel::<Z>()), "{label}");
                    }
                    continue;
                }
                // The sampler publishes -A^-1. Undo the site exchange
                // before multiplying by the original Pfaffian.
                for ((i, j), cofactor) in EDGES.into_iter().zip([-f, e, -d, -c, b, -a]) {
                    let (i, j) = (site(i), site(j));
                    assert!(close(mat[i + j * n] * want, -cofactor), "{label} {i},{j}");
                    assert!(close(mat[j + i * n] * want, cofactor), "{label} {j},{i}");
                }
            }
        };
        if n == 4 {
            let (inv, pf, valid) =
                rebuild(&mut engine, "refactor_small", Z::as_f64_lanes(&input), n, 2);
            check(
                crate::complex_pairs(&pf).unwrap(),
                &valid,
                crate::complex_pairs(&inv).unwrap(),
                false,
                false,
            );
        }
        for exchange in [false, true] {
            let out = probe(&mut engine, n, &input, Mode::Refactor, exchange);
            assert_eq!(out.all, 0);
            check(&out.pf, &out.valid, &out.inv, exchange, true);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn resident_trial_corrects_only_proven_zero_disagreements() {
    use super::super::ratios::planes;

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let p = Z::new(5., 19.);
    let d = Z::new(0., 2f64.powi(-56));
    let column = |h: Z| [h - 1., Z::ZERO, Z::ONE, p, Z::ZERO, p];
    let q = Z::new(1., 12.);
    let singular = [0.5.into(), q * 0.5, Z::ZERO, Z::ZERO, Z::ONE, q];
    // With 2d, 19*2^-55 exceeds half a step at 5. The rounded update
    // leaves a real 2^-50 pivot. Keep that finite BackFlow trial even
    // though the exact product 2d*p differs. With d the pivot vanishes.
    let retained = (2. * d - 1.) * 2f64.powi(-50);
    let cases = [
        (column(d), d * p),
        (column(-d), -d * p),
        (column(2. * d), retained),
        (singular, Z::ZERO),
        ([Z::ZERO, q, Z::ONE, q, Z::ONE, q], Z::ZERO),
        // All three products contribute. The third breaks the cancellation.
        ([0.5.into(), q * 0.5, Z::ONE, Z::ONE, Z::ONE, q], Z::ONE),
    ];
    for n in [4, 6, 64, 128] {
        let mut input = planes(n, &cases);
        let mut expected: Vec<_> = cases.iter().map(|&(_, pf)| pf).collect();
        if n > 4 {
            // A04 A15 A23 gives an additional matching of sign minus.
            let mut extra = planes(n, &[(singular, Z::ZERO)]);
            for (i, j, z) in [(3, 4, Z::ZERO), (0, 4, Z::ONE), (1, 5, Z::ONE)] {
                extra[i + j * n] = z;
                extra[j + i * n] = -z;
            }
            input.extend(extra);
            expected.push(-q);
        }
        // A zero factor cannot hide a nonfinite opposite edge or link.
        for (i, j, v) in [(1, 2, f64::INFINITY), (3, 4, f64::NAN)] {
            if j < n {
                let mut bad = planes(n, &[(singular, Z::ZERO)]);
                bad[i + j * n] = Z::from(v);
                bad[j + i * n] = Z::from(-v);
                input.extend(bad);
            }
        }
        for exchange in [false, true] {
            let out = probe(&mut engine, n, &input, Mode::Pfaffian, exchange);
            assert_eq!(out.all, -7);
            assert!(out.valid.iter().all(|&v| v == -7));
            assert!(out.inv.iter().all(|&v| v == sentinel::<Z>()));
            assert!(out.pf[expected.len()..].iter().all(|v| !v.is_finite()));
            for (k, &pf) in expected.iter().enumerate() {
                let want = if exchange { -pf } else { pf };
                let got = out.pf[k];
                // Same short-product bound as the refactor checks.
                assert!(
                    (got - want).norm() <= 16. * f64::EPSILON * want.norm(),
                    "n={n} exchange={exchange} k={k} Pf={got:e} expected={want:e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn resident_isolated_complex_tail_publishes_only_valid_negative_inverses() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let planes = cases(false);
    let input: Vec<_> = planes.iter().flat_map(|p| p.a).collect();
    let out = probe(&mut engine, N, &input, Mode::Refactor, false);
    assert_eq!(out.all, 0);
    let (inverses, rest) = out.inv.as_chunks::<{ N * N }>();
    assert!(rest.is_empty());
    assert_eq!(inverses.len(), planes.len());
    for (k, (plane, inverse)) in planes.iter().zip(inverses).enumerate() {
        let label = format!("resident plane={k}");
        assert_eq!(out.valid[k], i32::from(plane.info == 0), "{label}");
        check(plane, out.pf[k], inverse, true, f64::EPSILON, &label);
    }
    // A nonfinite component outside the quartet must not masquerade
    // as an exactly singular pivot or overwrite the previous inverse.
    let good = planes.iter().find(|p| p.info == 0).unwrap();
    let mut input = Vec::new();
    for (j, value) in [(5, f64::NAN), (7, f64::INFINITY)] {
        let mut a = good.a;
        a[4 + N * j] = Z::from(value);
        a[j + N * 4] = Z::from(-value);
        input.extend(a);
    }
    let bad = probe(&mut engine, N, &input, Mode::Refactor, false);
    assert_eq!(bad.all, 0);
    assert_eq!(bad.valid, [0, 0]);
    assert!(bad.pf.iter().all(|v| !v.is_finite()));
    assert!(bad.inv.iter().all(|&v| v == sentinel::<Z>()));
}
