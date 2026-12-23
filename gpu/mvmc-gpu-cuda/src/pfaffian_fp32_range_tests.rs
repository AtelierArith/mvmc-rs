//! Binary32 range controls for the standalone Pfaffian rebuilds (#1515).

use super::{cuda_devices, rebuild, CudaEngine, Z};

#[derive(Debug, Clone, Copy)]
enum Case {
    Rank(i32),
    Wide,
    Tail(f64),
    Bridge {
        row: usize,
        exponent: i32,
        chord: f64,
    },
    Donor(f64),
}

fn cases(n: usize) -> Vec<Case> {
    if n == 8 {
        return [0., 1., 2f64.powi(-40)].map(Case::Tail).to_vec();
    }
    let mut cases: Vec<_> = (-3..=4).map(Case::Rank).collect();
    cases.push(Case::Wide);
    if n == 6 {
        // A shift of 54 at both endpoints of B14 moves 2^-41 to the
        // minimum subnormal and 2^-42 to the midpoint with zero.
        for row in [3, 2] {
            // Keep 1-u distinguishable from 1 in the binary64 oracle.
            // Then t/Pf is strictly above the binary32 zero midpoint.
            cases.push(Case::Bridge {
                row,
                exponent: -41,
                chord: -1.,
            });
            for exponent in [-41, -42, -53, -54, -70, -74, -89, -110, -132] {
                for chord in [0., 2.] {
                    cases.push(Case::Bridge {
                        row,
                        exponent,
                        chord,
                    });
                }
            }
        }
        cases.extend([0., -0.5].map(Case::Donor));
    }
    cases
}

struct Plane {
    label: String,
    a: Vec<Z>,
    b: Vec<Z>,
    pf: Z,
}

fn skew(matrix: &mut [Z], n: usize, i: usize, j: usize, value: Z) {
    matrix[i + j * n] = value;
    matrix[j + i * n] = -value;
}

fn plane(n: usize, case: Case, reverse: usize, phased: bool) -> Plane {
    let mut a = vec![Z::ZERO; n * n];
    let mut b = a.clone();
    let mut edge = |i, j, x| skew(&mut a, n, i, j, Z::from(x));
    let t = 2f64.powi(-40);
    let f = 2f64.powi(110);
    let (pf, site) = match case {
        Case::Rank(_) | Case::Wide => {
            let (g, f, h) = if let Case::Rank(s) = case {
                (2f64.powi(62), 2f64.powi(61), 2f64.powi(-89 + s))
            } else {
                (2f64.powi(110), 2f64.powi(89), 2f64.powi(-89))
            };
            // Reverse the six-row head before attaching the unit chain,
            // separately from reversing the entire connected matrix below.
            let reverse_head = reverse == 6 && n > 6;
            let mut head = [g, 1., h, 6. * h, f];
            if reverse_head {
                head.reverse();
            }
            for (i, x) in head.into_iter().enumerate() {
                edge(i, i + 1, x);
            }
            edge(0, 5, -0.5);
            // B12 = 3h/P and B25 = -6gh/P even when the update
            // A03 = -3h/f rounds to a subnormal or to zero in binary32.
            (h * (g * f - 3.), if reverse_head { 3 } else { 2 })
        }
        Case::Tail(x) => {
            for (i, y) in [1., 1., t, 6. * t, f, t, 1.].into_iter().enumerate() {
                edge(i, i + 1, y);
            }
            edge(0, 5, -0.5);
            edge(2, 5, 0.5);
            edge(4, 6, x);
            // Pair 67 is forced. B07 = B27 = -6t/f = -3 * 2^-149,
            // while B47 = -t/f = -2^-150 rounds to zero (ties to even).
            (t * f, 7)
        }
        Case::Donor(corner) => {
            let (g, h) = (2f64.powi(61), 2f64.powi(-65));
            for (i, x) in [g, 1. / g, h, h, f].into_iter().enumerate() {
                edge(i, i + 1, x);
            }
            edge(0, 5, corner);
            // B03 = -f/(g*P) rounds to -2^-57. A lift of 96 at row 3
            // would erase this component before reversing the shift.
            (g * h * f + corner * h / g, 3)
        }
        Case::Bridge {
            row,
            exponent,
            chord,
        } => {
            let u = 2f64.powi(exponent);
            edge(0, 1, 1.);
            edge(1, 2, t);
            edge(2, 3, f);
            edge(row, 4, t);
            edge(4, 5, 1.);
            edge(0, 5, u);
            edge(1, 4, chord);
            // B14 = -uf/P rounds to -u for either attachment. Only
            // opposite endpoints of the pivot contribute u*t*t to P.
            let p = f * (1. + chord * u);
            (if row == 3 { p + u * t * t } else { p }, 1)
        }
    };
    // For the six-row head H, use signed 4x4 deletion minors, independent
    // of the elimination and inverse recurrence used on the device.
    let at = |i: usize, j: usize| a[i + j * n].re;
    for i in 0..6 {
        for j in i + 1..6 {
            let mut left = (0..6).filter(|&k| k != i && k != j);
            let [u, v, w, x] = std::array::from_fn(|_| left.next().unwrap());
            let minor = at(u, v) * at(w, x) - at(u, w) * at(v, x) + at(u, x) * at(v, w);
            let sign = if (i + j) % 2 == 0 { 1. } else { -1. };
            skew(&mut b, n, i, j, Z::from(sign * minor / pf));
        }
    }
    // For the connected unit chain T, T^-1 has -1 at even/odd upper
    // positions. The single coupling column v leaves both diagonal
    // inverse blocks unchanged and gives H^-1 v at each odd tail column.
    if n > 6 {
        if matches!(case, Case::Rank(_) | Case::Wide) {
            for i in 5..n - 1 {
                skew(&mut a, n, i, i + 1, Z::ONE);
            }
        }
        for j in (7..n).step_by(2) {
            for i in 0..6 {
                let x = b[i + 4 * n] * a[4 + 6 * n] + b[i + 5 * n] * a[5 + 6 * n];
                skew(&mut b, n, i, j, x);
            }
            for i in (6..j).step_by(2) {
                skew(&mut b, n, i, j, -Z::ONE);
            }
        }
    }
    let phase = if phased { Z::I } else { Z::ONE };
    for (matrix, d) in [(&mut a, phase), (&mut b, phase.conj())] {
        for i in 0..n {
            matrix[i + site * n] *= d;
            matrix[site + i * n] *= d;
        }
        if reverse == n {
            // -J A J preserves the upper-edge signs and the Pfaffian.
            matrix.reverse();
            for x in matrix {
                *x = -*x;
            }
        }
    }
    Plane {
        label: format!("{case:?} n={n} reverse={reverse} phased={phased}"),
        a,
        b,
        pf: phase * pf,
    }
}

fn planes(n: usize, lanes: usize) -> Vec<Plane> {
    let mut batch = Vec::new();
    for case in cases(n) {
        let directions: &[_] = if n >= 64 { &[0, 6, n] } else { &[0, n] };
        for &reverse in directions {
            for phase in 0..lanes {
                batch.push(plane(n, case, reverse, phase == 1));
            }
        }
    }
    batch
}

// At the negative bridge chord, |t/P| exceeds 2^-150 by about 2^-191,
// well above the rounding error of the binary64 reference. Nonnegative
// chords stay at or below that midpoint. Tail midpoints are exact.
fn matches_fp32(actual: &[f64], expected: Z) -> bool {
    let close = |x: f64, y: f64| {
        let rounded = f64::from(y as f32);
        // As in the ordinary controls, allow 16 epsilons after rounding.
        // Check components separately with no absolute floor.
        rounded.is_finite() && (x - rounded).abs() <= 16. * f64::from(f32::EPSILON) * rounded.abs()
    };
    close(actual[0], expected.re) && close(actual.get(1).copied().unwrap_or(0.), expected.im)
}

#[test]
fn fp32_rounding_keeps_restored_components_and_rejects_flushed_subnormals() {
    for case in cases(6) {
        let p = plane(6, case, 0, false);
        match case {
            Case::Wide => {
                // B34 = 1/(2 Pf). Both triangles must survive even though
                // another cofactor B12 is below the binary32 range.
                assert!(matches_fp32(&[2f64.powi(-111)], p.b[3 + 4 * 6]));
                assert!(!matches_fp32(&[0.], p.b[3 + 4 * 6]));
            }
            Case::Rank(_) => {
                let unit = 2f64.powi(-123);
                assert!(matches_fp32(&[3. * unit], p.b[1 + 2 * 6]));
                assert!(!matches_fp32(&[4. * unit], p.b[1 + 2 * 6]));
                assert!(matches_fp32(&[-6. * 2f64.powi(-61)], p.b[2 + 5 * 6]));
            }
            Case::Bridge {
                row,
                exponent,
                chord,
            } => {
                if chord < 0. {
                    let unit = f64::from(f32::from_bits(1));
                    let side = if row == 2 { unit } else { -unit };
                    assert!(matches_fp32(&[-unit], p.b[3 * 6]));
                    assert!(matches_fp32(&[side], p.b[5 - row + 5 * 6]));
                }
                assert!(matches_fp32(&[-2f64.powi(exponent)], p.b[1 + 4 * 6]));
                assert!(!matches_fp32(&[0.], p.b[1 + 4 * 6]));
            }
            Case::Donor(_) => {
                assert!(matches_fp32(&[-2f64.powi(-57)], p.b[3 * 6]));
                assert!(!matches_fp32(&[0.], p.b[3 * 6]));
            }
            Case::Tail(_) => unreachable!(),
        }
    }
    let unit = 2f64.powi(-149);
    for case in cases(8) {
        let p = plane(8, case, 0, true);
        for row in [0, 2] {
            assert!(matches_fp32(&[0., 3. * unit], p.b[row + 7 * 8]));
            assert!(!matches_fp32(&[0., 0.], p.b[row + 7 * 8]));
        }
        assert!(matches_fp32(&[0., 0.], p.b[4 + 7 * 8]));
        assert!(!matches_fp32(&[0., unit], p.b[4 + 7 * 8]));
    }
}

#[test]
fn fp32_rank_tail_and_bridge_cofactors_are_two_sided_inverses_before_rounding() {
    for n in [6, 8, 64, 128] {
        for Plane { label, a, b, .. } in planes(n, 2) {
            // A has at most four neighbors per vertex. Check AB and BA
            // before converting an inverse entry to a binary32 subnormal.
            for i in 0..n {
                let neighbors: Vec<_> = (0..n).filter(|&k| a[i + k * n] != Z::ZERO).collect();
                for j in 0..n {
                    let mut ab = Z::ZERO;
                    let mut ba = Z::ZERO;
                    let mut scale = 0.;
                    for &k in &neighbors {
                        let product = a[i + k * n] * b[k + j * n];
                        scale += product.norm();
                        ab += product;
                        ba += b[j + k * n] * a[k + i * n];
                    }
                    let want = Z::from(f64::from(i == j));
                    let bound = 16. * f64::EPSILON * scale;
                    assert!(
                        (ab - want).norm() <= bound && (ba - want).norm() <= bound,
                        "{label} AB({i},{j})={ab} BA({j},{i})={ba}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA for real and complex single-precision rebuilds"]
fn fp32_rebuild_preserves_subnormal_rank_tail_and_bridge_cofactors() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (kernel, lanes) in [("pfinv_f32", 1), ("pfinv_c32", 2)] {
        for n in [6, 8, 64, 128] {
            let batch = planes(n, lanes);
            let input: Vec<_> = batch
                .iter()
                .flat_map(|p| &p.a)
                .flat_map(|z| [z.re, z.im].into_iter().take(lanes))
                .collect();
            let (inv, pf, status) = rebuild(&mut engine, kernel, &input, n, lanes);
            for (q, p) in batch.iter().enumerate() {
                let label = &p.label;
                assert_eq!(status[q], 0, "{kernel} {label}");
                let got = &pf[q * lanes..(q + 1) * lanes];
                assert!(
                    matches_fp32(got, p.pf),
                    "{kernel} {label} Pf={got:?} expected {}",
                    p.pf
                );
                for (k, &expected) in p.b.iter().enumerate() {
                    let i = q * n * n + k;
                    let got = &inv[i * lanes..(i + 1) * lanes];
                    assert!(
                        matches_fp32(got, expected),
                        "{kernel} {label} B({},{})={got:?} expected {expected:e} before rounding",
                        k % n,
                        k / n,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA for real and complex single-precision rebuilds"]
fn fp32_rebuild_rounds_cycle_midpoints_and_their_neighbors() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (f, t, u) = (2f64.powi(110), 2f64.powi(-40), 2f64.powi(-4));
    let unit = 2f64.powi(-149);
    // Before phasing row 0, B03 = -g/Pf by deletion of rows 0 and 3.
    // Pf = f(1+uz) for row 2, plus ugh for row 3. With g = t(1+uz)
    // times an odd integer, |B03| in units of 2^-149 is exactly half
    // that integer on row 2. On row 3 the sign of h moves it below
    // or above the midpoint even though f64 addition loses ugh.
    let cases = [
        // (u, z, g, row, h, nearest units)
        (u, -1., t * (1. - u), 2, t, 0.),
        (u, 1., 3. * t * (1. + u), 2, t, 2.),
        (u, -1., 5. * t * (1. - u), 2, t, 2.),
        (u, -1., t * (1. - u), 3, t, 0.),
        (u, 1., t * (1. + u), 3, -t, 1.),
        // (2^23 - 1/2)/(1+uz) is just below the first normal midpoint.
        (
            2f64.powi(-132),
            2. - 2f64.powi(-23),
            t * 16_777_215.,
            2,
            t,
            8_388_607.,
        ),
    ];
    for (kernel, lanes, phase) in [("pfinv_f32", 1, Z::ONE), ("pfinv_c32", 2, Z::I)] {
        let mut a = vec![Z::ZERO; 36 * cases.len()];
        for (plane, &(u, z, g, row, h, _)) in a.as_chunks_mut::<36>().0.iter_mut().zip(&cases) {
            skew(plane, 6, 0, 1, phase);
            skew(plane, 6, 0, 5, phase * u);
            skew(plane, 6, 1, 2, Z::from(g));
            skew(plane, 6, 1, 4, Z::from(z));
            skew(plane, 6, 2, 3, Z::from(f));
            skew(plane, 6, row, 4, Z::from(h));
            skew(plane, 6, 4, 5, Z::ONE);
        }
        let input: Vec<_> = a
            .iter()
            .flat_map(|z| [z.re, z.im].into_iter().take(lanes))
            .collect();
        let (inv, pf, status) = rebuild(&mut engine, kernel, &input, 6, lanes);
        for (q, &(u, z, _, _, _, units)) in cases.iter().enumerate() {
            assert_eq!(status[q], 0, "{kernel} case {q}");
            assert!(matches_fp32(
                &pf[q * lanes..(q + 1) * lanes],
                phase * (f * (1. + u * z))
            ));
            for (i, j, sign) in [(0, 3, -1.), (3, 0, 1.)] {
                let k = (q * 36 + i + j * 6) * lanes;
                let got = Z::new(inv[k], if lanes == 2 { inv[k + 1] } else { 0. });
                let want = phase.conj() * (sign * units * unit);
                // Half a subnormal step excludes either adjacent binary32 value.
                assert!(
                    (got - want).norm() < 0.5 * unit,
                    "{kernel} case {q} B({i},{j})={got:e} expected {want:e}"
                );
            }
        }
    }
}
