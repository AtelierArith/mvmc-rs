//! Cofactors at a large pivot with small edges on both sides (#1515).
use super::super::rebuild;
use super::*;
use num_complex::Complex64 as C;

#[path = "../../../tests/support/mixed_rank_update.rs"]
mod mixed;

fn skew(n: usize, site: usize, phase: C, reversed: bool, upper: &[(usize, usize, f64)]) -> Vec<C> {
    let mut a = vec![C::ZERO; n * n];
    for &(i, j, x) in upper {
        // A phase on one vertex multiplies Pf by phase and the inverse
        // row and column by its conjugate. -P A P^T preserves upper signs.
        let z = if i == site || j == site {
            phase * x
        } else {
            C::from(x)
        };
        let (r, c) = if reversed {
            (n - 1 - j, n - 1 - i)
        } else {
            (i, j)
        };
        a[r + n * c] = z;
        a[c + n * r] = -z;
    }
    a
}

fn bridges(phase: C, reversed: bool) -> Vec<Case<C>> {
    let t = 2_f64.powi(-275);
    let f = 2_f64.powi(800);
    // At e=-950 the chord correction is -2^-1074. Multiplying
    // it by 1/2 at the midpoint would round it to zero.
    let tiny = -2_f64.powi(-124);
    let above = 2_f64.next_up();
    let mut samples = Vec::new();
    // Pf=f*(1+z*u), plus u*t^2 if the small edges touch different vertices.
    // B14=-u*f/Pf rounds to -u in either case. At z<0 only, t/Pf
    // exceeds the midpoint t/f=2^-1075. Rounding Pf to f first loses
    // both incident cofactors, including B03=-t/Pf.
    // Scaling vertices 1 and 4 by 2^320 makes 2^-434 the last recoverable
    // power of two even though all transformed inputs round-trip exactly.
    for e in [-434, -435, -500, -530, -640, -800, -950] {
        let u = 2_f64.powi(e);
        for k in [2, 3] {
            // A dominant chord z between the raised vertices hides the
            // exterior path from a test of just the largest neighbors.
            for z in [-2., -1., tiny, 0., 2., above, 10., 2_f64.powi(180)] {
                let a = [
                    (0, 1, 1.),
                    (1, 2, t),
                    (2, 3, f),
                    (k, 4, t),
                    (4, 5, 1.),
                    (0, 5, u),
                    (1, 4, z),
                ];
                let unit = if z < 0. { f64::from_bits(1) } else { 0. };
                let b = [
                    (0, 1, -1.),
                    (0, 3, -unit),
                    (0, 5, -z),
                    (1, 4, -u),
                    (2, 3, -1. / f),
                    (5 - k, 5, if k == 2 { unit } else { -unit }),
                    (4, 5, -1.),
                ];
                samples.push((
                    skew(6, 1, phase, reversed, &a),
                    phase * f,
                    skew(6, 1, phase.conj(), reversed, &b),
                ));
            }
        }
    }
    // The two matchings each contribute f*(1/f)*y, even though
    // (1/f)/y = 2^-1200 is not representable. The inverse can be
    // recovered while the factor product still misses one matching.
    let y = 2_f64.powi(400);
    let a = [
        (0, 1, 1. / f),
        (0, 5, y),
        (1, 2, t),
        (1, 4, 1. / f),
        (2, 3, f),
        (2, 4, t),
        (4, 5, y),
    ];
    // Signed deletion minors divided by 2*y. B35 = 2^-1476 rounds to zero.
    let b = [
        (0, 1, -f / 2.),
        (0, 3, -t / 2.),
        (0, 5, -0.5 / y),
        (1, 3, t / 2.),
        (1, 4, -f / 2.),
        (2, 3, -1. / f),
        (3, 4, -t / 2.),
        (4, 5, -0.5 / y),
    ];
    samples.push((
        skew(6, 1, phase, reversed, &a),
        phase * (2. * y),
        skew(6, 1, phase.conj(), reversed, &b),
    ));
    // Pf = g*h*f + corner*h/g rounds to 2^770. B03 = -f/(g*Pf)
    // rounds to -2^-470. Raising row 3 by 640 erases it in the solve.
    let (g, h) = (2_f64.powi(500), 2_f64.powi(-530));
    for corner in [0., -0.5] {
        let a = [
            (0, 1, g),
            (1, 2, 1. / g),
            (2, 3, h),
            (3, 4, h),
            (4, 5, f),
            (0, 5, corner),
        ];
        let b = [
            (0, 1, -1. / g),
            (0, 3, -2_f64.powi(-470)),
            (2, 3, -1. / h),
            (2, 5, -1. / f),
            (4, 5, -1. / f),
        ];
        samples.push((
            skew(6, 3, phase, reversed, &a),
            phase * (g * h * f),
            skew(6, 3, phase.conj(), reversed, &b),
        ));
    }
    // A14=-1/2 and A34=-t give Pf=f/2 - g*t. Thus g/Pf is
    // strictly below 2^-1075 while t/Pf rounds to 2^-1074.
    let g = (0.5 * t).next_down();
    let unit = f64::from_bits(1);
    let a = [
        (0, 1, 1.),
        (0, 5, 1.),
        (1, 2, g),
        (1, 4, -0.5),
        (2, 3, f),
        (3, 4, -t),
        (4, 5, 1.),
    ];
    let b = [
        (0, 1, -2.),
        (0, 5, 1.),
        (1, 2, unit),
        (1, 4, -2.),
        (2, 3, -1. / f),
        (2, 5, unit),
        (4, 5, -2.),
    ];
    samples.push((
        skew(6, 1, phase, reversed, &a),
        phase * (0.5 * f),
        skew(6, 1, phase.conj(), reversed, &b),
    ));
    samples
}

fn tails(phase: C, reversed: bool) -> Vec<Case<C>> {
    let h = 2_f64.powi(-275);
    let mut samples = Vec::new();
    for (e, units) in [(799, 6), (800, 3), (801, 2)] {
        let f = 2_f64.powi(e);
        // Vertex 7 forces the final pair. The two extra chords cancel
        // in Pf=h*f. Column 7 above the pair is x*B[:,4]+h*B[:,5] of
        // the six-row inverse. B07=B27=-6h/f, including a tie from
        // -1.5 to -2 least units at e=801. B01=-(1+3/f) rounds to -1.
        let tiny = -f64::from_bits(units);
        for x in [0., 1., h] {
            let a = [
                (0, 1, 1.),
                (1, 2, 1.),
                (2, 3, h),
                (3, 4, 6. * h),
                (4, 5, f),
                (5, 6, h),
                (6, 7, 1.),
                (0, 5, -0.5),
                (2, 5, 0.5),
                (4, 6, x),
            ];
            let b = [
                (0, 1, -1.),
                (0, 3, -1. / h),
                (0, 5, -6. / f),
                (0, 7, tiny),
                (1, 2, 3. / f),
                (1, 4, 0.5 / f),
                (1, 7, 0.5 * x / f),
                (2, 3, -1. / h),
                (2, 5, -6. / f),
                (2, 7, tiny),
                (4, 5, -1. / f),
                (4, 7, -h / f),
                (5, 7, x / f),
                (6, 7, -1.),
            ];
            samples.push((
                skew(8, 7, phase, reversed, &a),
                phase * (h * f),
                skew(8, 7, phase.conj(), reversed, &b),
            ));
        }
    }
    samples
}

fn phases<T: TestScalar>() -> impl Iterator<Item = C> {
    [C::ONE, C::I].into_iter().take(T::lanes())
}

fn run<'a, T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    matrices: impl Iterator<Item = &'a [C]>,
    check: impl Fn(&str, usize, C, &[C]),
) {
    let input: Vec<T> = matrices
        .flatten()
        .map(|x| T::from_pair(x.re, x.im))
        .collect();
    let count = input.len() / (n * n);
    assert!(count > 0);
    let lanes = T::lanes();
    let kernel = if T::COMPLEX { "pfinv_c64" } else { "pfinv_f64" };
    let (inv, pf, status) = rebuild(engine, kernel, T::as_f64_lanes(&input), n, lanes);
    assert_eq!(status, vec![0; count], "{kernel} n={n}");
    let out = probe(engine, n, &input, Mode::Refactor, false);
    assert_eq!(out.valid, vec![1; count], "resident n={n} lanes={lanes}");
    assert_eq!(out.all, 1);
    let elem = |x: &[f64]| C::new(x[0], if T::COMPLEX { x[1] } else { 0. });
    for (name, b, p, sign) in [
        (kernel, inv.as_slice(), pf.as_slice(), 1.),
        (
            "resident",
            T::as_f64_lanes(&out.inv),
            T::as_f64_lanes(&out.pf),
            -1.,
        ),
    ] {
        for q in 0..count {
            let plane = &b[q * n * n * lanes..][..n * n * lanes];
            let values = plane
                .chunks_exact(lanes)
                .map(|x| elem(x) * sign)
                .collect::<Vec<_>>();
            check(name, q, elem(&p[q * lanes..]), &values);
        }
    }
}

fn assert_componentwise(got: C, want: C, name: &str, q: usize, i: usize, j: usize) {
    // Allow the same short products as the other rank-update checks.
    // No absolute floor can hide a missing subnormal or a spurious zero.
    for (a, b) in [(got.re, want.re), (got.im, want.im)] {
        assert!(
            (a - b).abs() <= 16. * f64::EPSILON * b.abs(),
            "{name} plane={q} B[{i},{j}]={got:?}, expected {want:?}"
        );
    }
}

fn check_local<T: TestScalar>(
    engine: &mut CudaEngine,
    n: usize,
    generate: fn(C, bool) -> Vec<Case<C>>,
) {
    let mut cases = Vec::new();
    for phase in phases::<T>() {
        for reversed in [false, true] {
            cases.extend(generate(phase, reversed));
        }
    }
    run::<T>(
        engine,
        n,
        cases.iter().map(|c| c.0.as_slice()),
        |name, q, pf, b| {
            let (_, want, expected) = &cases[q];
            check_pf(pf, *want);
            for (k, (&x, &y)) in b.iter().zip(expected).enumerate() {
                assert_componentwise(x, y, name, q, k % n, k / n);
            }
        },
    );
}

// Also vary the terminal pair independently of the internal pivot.
// The phase is on row 3, so it participates in the rank-two update.
fn check_tail_phases<T: TestScalar>(engine: &mut CudaEngine) {
    let mut cases = Vec::new();
    for phase in phases::<T>() {
        mixed::tails(0, phase, |pair| cases.extend(pair));
    }
    assert_eq!(cases.len(), 42 * T::lanes());
    run::<T>(
        engine,
        8,
        cases.iter().map(|p| p.matrix.as_slice()),
        |_, q, pf, b| cases[q].check(pf, |i, j| b[i + 8 * j]),
    );
}

// The real component of b=1+i/g hides the smaller imaginary one.
// For the chain [g,b,h,h,f], B03=-b/(gh). A lift based on max(|b|)
// can keep the real lane and erase the imaginary lane entirely.
fn check_donor_lanes(engine: &mut CudaEngine) {
    for (kernel, eg, eh, ef) in [("pfinv_c64", 500, -530, 800), ("pfinv_c32", 61, -65, 110)] {
        let [g, h, f] = [eg, eh, ef].map(|e| 2_f64.powi(e));
        let mut cases = Vec::new();
        for b in [C::new(1., 1. / g), C::new(1. / g, 1.)] {
            let mut a = skew(
                6,
                3,
                C::ONE,
                false,
                &[(0, 1, g), (2, 3, h), (3, 4, h), (4, 5, f)],
            );
            a[1 + 2 * 6] = b;
            a[2 + 6] = -b;
            cases.push((a, -b / (g * h)));
        }
        let check = |q: usize, pf: C, inv: &[C]| {
            check_pf(pf, C::from(g * h * f));
            let want = cases[q].1;
            for value in [inv[3 * 6], -inv[3]] {
                // Powers of two are exactly representable in both formats.
                assert_componentwise(value, want, kernel, q, 0, 3);
            }
        };
        if kernel == "pfinv_c64" {
            run::<C>(
                engine,
                6,
                cases.iter().map(|(a, _)| a.as_slice()),
                |_, q, pf, inv| check(q, pf, inv),
            );
        } else {
            let input: Vec<_> = cases
                .iter()
                .flat_map(|(a, _)| a.iter())
                .flat_map(|z| [z.re, z.im])
                .collect();
            let (inv, pf, status) = rebuild(engine, kernel, &input, 6, 2);
            assert_eq!(status, vec![0; cases.len()]);
            let unpack = |v: &[f64]| C::new(v[0], v[1]);
            let (planes, rest) = inv.as_chunks::<72>();
            assert!(rest.is_empty());
            assert_eq!(planes.len(), cases.len());
            for (q, plane) in planes.iter().enumerate() {
                let inverse: [C; 36] = std::array::from_fn(|i| unpack(&plane[2 * i..]));
                check(q, unpack(&pf[2 * q..]), &inverse);
            }
        }
    }
}

// Move site four to the first row. The smaller donor can then create a
// Schur entry of order 2^-753 before division by the 2^380 pivot.
// Also interchange the other two endpoints to check the Pfaffian sign.
fn check_donor_order<T: TestScalar>(engine: &mut CudaEngine) {
    let mut cases = Vec::new();
    for phase in phases::<T>() {
        let ring = ring::Ring {
            n: 6,
            left: 700,
            right: 500,
            small: -575,
            phase,
            reversed: false,
        };
        let a = ring.matrix(false);
        for (order, sign) in [([1, 2, 3, 4, 0, 5], 1.), ([2, 1, 3, 4, 0, 5], -1.)] {
            let mut input = [C::ZERO; 36];
            for (k, &x) in a.iter().enumerate() {
                input[order[k % 6] + 6 * order[k / 6]] = x;
            }
            cases.push((input, ring, order, sign));
        }
    }
    run::<T>(
        engine,
        6,
        cases.iter().map(|c| c.0.as_slice()),
        |_, q, pf, b| {
            let (_, ring, order, sign) = &cases[q];
            ring.check(&ring.matrix(false), pf * *sign, |i, j| {
                b[order[i] + 6 * order[j]]
            });
        },
    );
}

fn check_mixed<T: TestScalar>(engine: &mut CudaEngine) {
    const N: usize = 10;
    let mut cases = Vec::new();
    let mut short = Vec::new();
    for phase in phases::<T>() {
        // Keep the unpadded order. A zero bridge has a separator in the
        // CPU API. CUDA recovers all paired pivots on this invertible plane.
        mixed::cases(0, phase, |plane, _| {
            if plane.n == N {
                cases.push(plane);
            } else if plane.n == 6 {
                short.push(plane);
            }
        });
    }
    // Include the all-zero update where the unused f/t would overflow
    // (tmisawa/Julia-mVMC#158). Check both triangles and both orders.
    assert_eq!(short.len(), 22 * T::lanes());
    run::<T>(
        engine,
        6,
        short.iter().map(|p| p.matrix.as_slice()),
        |_, q, pf, b| short[q].check(pf, |i, j| b[i + 6 * j]),
    );
    assert_eq!(cases.len(), 18 * T::lanes());
    run::<T>(
        engine,
        N,
        cases.iter().map(|p| p.matrix.as_slice()),
        |name, q, pf, b| {
            let case = &cases[q];
            case.check(pf, |i, j| b[i + N * j]);
            // A01=1 and A89=2^500 distinguish the two orientations.
            let reversed = case.matrix[N].re > 1.;
            let pos = |i: usize, j: usize| {
                if reversed {
                    (N - 1 - j, N - 1 - i)
                } else {
                    (i, j)
                }
            };
            let at = |i, j| {
                let (i, j) = pos(i, j);
                case.matrix[i + N * j].re
            };
            let cross = (-6. * (at(5, 6) / at(6, 7))) / at(4, 5);
            for (i, j, x) in [(0, 7, cross), (2, 7, cross), (6, 9, -2_f64.powi(-500))] {
                let (i, j) = pos(i, j);
                for got in [b[i + N * j], -b[j + N * i]] {
                    assert_componentwise(got, C::from(x), name, q, i, j);
                }
            }
        },
    );
}

#[test]
#[ignore = "requires CUDA for real and complex flanked pivots"]
fn tiny_rank_update_keeps_the_bridge_cofactor_after_scaling() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_local::<f64>(&mut engine, 6, bridges);
    check_local::<C>(&mut engine, 6, bridges);
    check_donor_order::<f64>(&mut engine);
    check_donor_order::<C>(&mut engine);
    check_donor_lanes(&mut engine);
}

#[test]
#[ignore = "requires CUDA for subnormal tail cofactors"]
fn tiny_rank_update_rounds_the_two_tail_cofactors_once() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_local::<f64>(&mut engine, 8, tails);
    check_local::<C>(&mut engine, 8, tails);
    check_tail_phases::<f64>(&mut engine);
    check_tail_phases::<C>(&mut engine);
}

#[test]
#[ignore = "requires CUDA for mixed and separated projection planes"]
fn tiny_rank_update_recovers_the_separator_and_both_bridges() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_mixed::<f64>(&mut engine);
    check_mixed::<C>(&mut engine);
}
