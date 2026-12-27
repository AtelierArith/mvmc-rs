//! Exact isolated ratios in the complex upper rank-two update (#1478).

use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64 as Z;

#[path = "../../../tests/support/binary_pivot.rs"]
mod binary_pivot;

fn plane(n: usize, p: Z, u: Z, delta: Z) -> Vec<Z> {
    let mut a = vec![Z::ZERO; n * n];
    a[n] = delta - 1.;
    a[3 * n] = u.conj();
    a[1 + 2 * n] = u * p;
    a[2 + 3 * n] = p;
    // A connected tridiagonal tail contributes unit paired pivots and
    // leaves the leading four rows unchanged after elimination.
    for j in 4..n {
        a[j - 1 + j * n] = Z::ONE;
    }
    for j in 0..n {
        a[j + j * n..(j + 1) * n].fill(Z::new(f64::NAN, f64::NAN));
    }
    a
}

fn check_unit_ratios(n: usize, p: Z, u: Z) {
    // A03 * (A12 / A23) = conj(u) * u = 1.  The new A01 must be
    // delta even when its only component is smaller than one ulp of 1.
    let deltas = [
        Z::from(2_f64.powi(-24)),
        Z::ZERO,
        Z::I * 2_f64.powi(-55),
        -Z::I * 2_f64.powi(-55),
        Z::I * 2_f64.powi(-56),
        -Z::I * 2_f64.powi(-56),
    ];
    let input = deltas
        .into_iter()
        .flat_map(|d| plane(n, p, u, d))
        .collect::<Vec<_>>();
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &input, n, 2, 3).unwrap();
        for (q, &d) in deltas.iter().enumerate() {
            let b = &out.inv[q * n * n..(q + 1) * n * n];
            let case = format!("{backend:?} n={n} p={p} u={u} d={d}");
            if d == Z::ZERO {
                assert_eq!(out.status[q], PlaneStatus::ZeroPivot { row: 1 }, "{case}");
                assert_eq!(out.pf[q], Z::ZERO, "{case}");
                assert!(b.iter().all(|&v| v == Z::ZERO), "{case}");
                continue;
            }
            assert_eq!(out.status[q], PlaneStatus::Ok, "{case}");
            // Pf = delta*p. Test both inverse triangles against the
            // analytic cofactors, allowing for the complex products and
            // two divisions. The scale is the small result itself.
            let tol = 16. * f64::EPSILON;
            let pf = d * p;
            assert!((out.pf[q] - pf).norm() <= tol * pf.norm(), "{case}");
            for (i, j, scale, cofactor) in [
                (0, 1, d, -Z::ONE),
                (0, 3, d, -u),
                (1, 2, pf, -u.conj()),
                (2, 3, pf, Z::ONE - d),
            ] {
                assert!((b[i + n * j] * scale - cofactor).norm() <= tol, "{case}");
                assert!((b[j + n * i] * scale + cofactor).norm() <= tol, "{case}");
            }
        }
    }
}

#[test]
fn singular_and_tiny_nonzero_pivots_are_distinct_in_one_batch() {
    // Rounding 1/p then multiplying by p can miss unity for different
    // pivots in the scaled, squared-modulus and Smith quotients.
    for p in [
        Z::new(5., 19.),
        Z::new(19., 5.),
        Z::new(1., 12.),
        Z::new(1., 15.),
    ] {
        for u in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            check_unit_ratios(4, p, u);
        }
    }
    check_unit_ratios(6, Z::new(5., 19.), Z::I);
    check_unit_ratios(64, Z::new(1., 15.), -Z::ONE);
}

#[test]
fn only_isolated_exact_ratios_are_corrected() {
    let p = Z::new(5., 19.);
    let mut a = plane(4, p, Z::ONE, Z::ONE);
    // X0=X1=1 and Y0=Y1=p. Both products round the same way and
    // cancel. Replacing just the first one would invent a pivot.
    a[8] = p;
    a[13] = Z::ONE;
    // Even one representable step away from unity is significant.
    let mut b = plane(4, Z::from(2.), Z::ONE, Z::ZERO);
    b[9] = Z::from(2_f64.next_up());
    a.extend(b);
    // A disconnected pair has a zero separator before the last pivot.
    let mut c = plane(6, p, Z::ONE, Z::ZERO);
    c[3 + 4 * 6] = Z::ZERO;
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &a, 4, 1, 2).unwrap();
        assert_eq!(
            out.status,
            [PlaneStatus::ZeroPivot { row: 1 }, PlaneStatus::Ok]
        );
        assert_eq!(out.pf[0], Z::ZERO);
        assert!(out.inv[..16].iter().all(|&v| v == Z::ZERO));
        let eps = f64::EPSILON;
        assert!((out.pf[1] - 2. * eps).norm() <= 4. * eps * eps);
        assert!((out.inv[16 + 4] * eps + 1.).norm() <= 4. * eps);
        let out = pfaffian_inverse_batched(&backend, &c, 6, 1, 1).unwrap();
        assert_eq!(out.status, [PlaneStatus::ZeroPivot { row: 4 }]);
        assert_eq!(out.pf[0], Z::ZERO);
        assert!(out.inv.iter().all(|&v| v == Z::ZERO));
    }
}

#[test]
fn a_repaired_column_keeps_the_neighbouring_cancellation_in_one_plane() {
    // X=(1,0,1,0), Y=(p,0,p,p). Column 3 needs Y3/p = 1, while
    // column 2 needs both products to round together at (0,2).
    // Eliminating A45 leaves a four-row skew matrix with A03=d,
    // A12=A13=1 and all other strict upper entries zero. Pf = d*p.
    let p = Z::new(5., 19.);
    let d = Z::I * 2_f64.powi(-56);
    let mut a = [Z::ZERO; 36];
    for (i, j) in [(1, 2), (1, 3), (0, 5), (2, 5)] {
        a[i + 6 * j] = Z::ONE;
    }
    for (i, j) in [(0, 4), (2, 4), (3, 4), (4, 5)] {
        a[i + 6 * j] = p;
    }
    a[3 * 6] = -Z::ONE;
    a[2 + 3 * 6] = -Z::ONE;
    let mut batch = a.to_vec();
    a[3 * 6] += d;
    batch.extend(a);
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &batch, 6, 2, 1).unwrap();
        assert_eq!(
            out.status,
            [PlaneStatus::ZeroPivot { row: 3 }, PlaneStatus::Ok]
        );
        assert_eq!(out.pf[0], Z::ZERO);
        assert!(out.inv[..36].iter().all(|&v| v == Z::ZERO));
        let tol = 16. * f64::EPSILON;
        assert!((out.pf[1] - d * p).norm() <= tol * (d * p).norm());
        assert!((out.inv[36 + 3 * 6] * d + 1.).norm() <= tol);
    }
}

#[test]
fn an_isolated_term_in_either_orientation_uses_the_original_lanes() {
    // X_i * Y_j / p - Y_i * X_j / p can have either sign. One
    // vanishing factor suffices, including X_i or Y_i in a mixed column.
    let h = Z::I * 2_f64.powi(-56);
    for p in [Z::new(1., 12.), Z::new(5., 19.)] {
        let mut cases = Vec::new();
        for u in [Z::ONE, -Z::I] {
            for scale in [0.5, 1., 1.5, 2., 3.] {
                for d in [Z::ZERO, h, -h, 2. * h, -2. * h] {
                    for neighbor in [Z::ZERO, Z::ONE] {
                        for upper in [
                            [d - scale, Z::ZERO, u.conj(), u * p * scale, neighbor, p],
                            [d + scale, u * p * scale, Z::ZERO, neighbor, u.conj(), p],
                        ] {
                            cases.push((upper, d * p));
                        }
                    }
                }
            }
        }
        check_four_rows(p, &cases);
    }
}

#[test]
fn isolated_complex_ratios_preserve_both_sides_of_zero() {
    // In the first case Y = (1+4i)(5+19i) = -71+39i. The rounded
    // reciprocal times Y need not equal q, even though Y = q*p exactly.
    let h = Z::from(2_f64.powi(-24));
    for (p, base) in [
        (Z::new(5., 19.), Z::new(1., 4.)),
        (Z::new(19., 5.), Z::new(4., 1.)),
        (Z::new(1., 12.), Z::new(1., 1.)),
        (Z::new(12., 1.), Z::new(1., 1.)),
    ] {
        let mut cases = Vec::new();
        for x in [Z::ONE, -Z::ONE, Z::I, -Z::I] {
            for scale in [0.5, 1., 1.5, 2., 3.] {
                let q = base * scale;
                let y = x.conj() * q * p;
                for d in [Z::ZERO, h, -h] {
                    for other in [Z::ZERO, Z::ONE] {
                        cases.push(([d - q, Z::ZERO, x, y, other, p], d * p));
                        cases.push(([d + q, y, Z::ZERO, other, x, p], d * p));
                        // Reversing the strict upper table leaves Pf unchanged.
                        // The exact ratio now divides by the entry being
                        // updated or uses the pivot as its numerator.
                        cases.push(([p, other, x, y, Z::ZERO, d - q], d * p));
                        cases.push(([p, x, Z::ZERO, other, y, d + q], d * p));
                    }
                }
            }
        }
        // Both terms contribute and must still cancel each other.
        let y = base * p;
        cases.push(([Z::ZERO, y, Z::ONE, y, Z::ONE, p], Z::ZERO));
        check_four_rows(p, &cases);
    }

    let p = Z::from(2.);
    let q = Z::new(1., 2.);
    for re in [2_f64.next_down(), 2_f64.next_up()] {
        let y = Z::new(re, 4.);
        let pf = Z::from(re - 2.);
        check_four_rows(
            p,
            &[
                ([-q, Z::ZERO, Z::ONE, y, Z::ZERO, p], pf),
                ([q, y, Z::ZERO, Z::ZERO, Z::ONE, p], -pf),
                ([p, Z::ZERO, Z::ONE, y, Z::ZERO, -q], pf),
                ([p, Z::ONE, Z::ZERO, Z::ZERO, y, q], -pf),
            ],
        );
    }
}

#[test]
fn permuted_binary_pivots_keep_both_signs_and_adjacent_inputs() {
    for p in [Z::new(5., 19.), Z::new(19., 5.)] {
        for e in [64, -320, -900, -512, 512, 900] {
            check_four_rows(p, &binary_pivot::permuted_cases(p, e, false));
        }
    }
}

#[test]
fn subnormal_last_pivot_distinguishes_a_large_inverse_from_true_overflow() {
    let p = Z::new(5., 19.);
    let q = Z::new(1., 4.);
    let h = 2_f64.powi(-24);
    // Pf = p g d and B02 = q / (g d). A one-bit decrease in g takes
    // |Im B02| from 2^1023 to exactly 2^1024. An attached unit pair
    // at either end cannot change the inverse inside this quartet.
    for (n, start) in [(4, 0), (6, 0), (6, 2)] {
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for d in [h, -h] {
            for e in [-997, -998] {
                let g = 2_f64.powi(e);
                let upper = [p * g, Z::from(g), Z::ZERO, Z::ONE, p * q, q + d];
                let pf = p * g * d;
                if n == 4 && e == -997 {
                    check_four_rows(p, &[(upper, pf)]);
                }
                let mut a = vec![Z::ZERO; n * n];
                for ((i, j), v) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
                    .into_iter()
                    .zip(upper)
                {
                    a[start + i + (start + j) * n] = v;
                }
                for j in (1..=start).chain(start + 4..n) {
                    a[j - 1 + j * n] = Z::ONE;
                }
                inputs.extend(a);
                expected.push(pf);
            }
        }
        for &backend in Backend::AVAILABLE {
            let out = pfaffian_inverse_batched(&backend, &inputs, n, 2, 2).unwrap();
            let tol = 16. * f64::EPSILON;
            for (k, &pf) in expected.iter().enumerate() {
                assert!((out.pf[k] - pf).norm() <= tol * pf.norm(), "{backend:?}");
                let b = &out.inv[k * n * n..][..n * n];
                if k % 2 == 0 {
                    assert_eq!(out.status[k], PlaneStatus::Ok, "{backend:?}");
                    let minor = b[start + (start + 2) * n] * pf;
                    assert!(
                        (minor - p * q).norm() <= tol * (p * q).norm(),
                        "{backend:?}"
                    );
                } else {
                    assert_eq!(out.status[k], PlaneStatus::NonFinite, "{backend:?}");
                    assert!(b.iter().all(|&z| z == Z::ZERO));
                }
            }
        }
    }
}

fn check_four_rows(p: Z, cases: &[([Z; 6], Z)]) {
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for &(upper, pf) in cases {
        let [a, b, c, e, f, g] = upper;
        let mut m = [Z::ZERO; 16];
        for (j, v) in [4, 8, 12, 9, 13, 14].into_iter().zip(upper) {
            m[j] = v;
        }
        inputs.extend(m);
        expected.push((pf, [-g, f, -e, -c, b, -a]));
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &inputs, 4, 1, expected.len()).unwrap();
        for (q, &(pf, cofactors)) in expected.iter().enumerate() {
            let plane = &out.inv[q * 16..(q + 1) * 16];
            if pf == Z::ZERO {
                assert_eq!(
                    out.status[q],
                    PlaneStatus::ZeroPivot { row: 1 },
                    "{backend:?} p={p} q={q}"
                );
                assert_eq!(out.pf[q], Z::ZERO);
                assert!(plane.iter().all(|v| *v == Z::ZERO));
                continue;
            }
            assert_eq!(out.status[q], PlaneStatus::Ok, "{backend:?} p={p} q={q}");
            let tol = 16. * f64::EPSILON;
            assert!(
                (out.pf[q] - pf).norm() <= tol * pf.norm(),
                "{backend:?} p={p} q={q}"
            );
            for ((i, j), c) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
                .into_iter()
                .zip(cofactors)
            {
                for (ix, want) in [(i + 4 * j, c), (j + 4 * i, -c)] {
                    let got = plane[ix] * pf;
                    assert!(
                        (got - want).norm() <= tol * want.norm(),
                        "{backend:?} p={p} q={q} ix={ix} got={got} want={want}"
                    );
                }
            }
        }
    }
}

#[test]
fn one_column_can_need_both_a_corrected_and_an_unmodified_entry() {
    // X = (1,0,1,1) and Y = (0,0,sp,sp). In column 3 the
    // (0,3) entry needs the exact scale s. At (2,3) two identical
    // products must still cancel. Eliminating A45 leaves A01=A12=1
    // and A03=d. Hence Pf = dp and d B03 = -1 for B = A^-1.
    // Full SKTF2 next picks row 2 before row 3 in the tied Y
    // column. After the swap A12 moves into column 3. At d=0 the
    // subsequent nonzero columns leave the final pair singular.
    let p = Z::new(1., 12.);
    let h = Z::I * 2_f64.powi(-56);
    for s in [0.5, 1., 1.5, 2., 3.] {
        let mut batch = Vec::new();
        for d in [Z::ZERO, h, -h] {
            let mut a = [Z::ZERO; 36];
            for (i, j) in [(0, 1), (1, 2), (0, 5), (2, 5), (3, 5)] {
                a[i + 6 * j] = Z::ONE;
            }
            a[2 * 6] = Z::from(-s);
            a[3 * 6] = d - s;
            a[2 + 4 * 6] = s * p;
            a[3 + 4 * 6] = s * p;
            a[4 + 5 * 6] = p;
            batch.extend(a);
        }
        for &backend in Backend::AVAILABLE {
            let out = pfaffian_inverse_batched(&backend, &batch, 6, 3, 1).unwrap();
            assert_eq!(
                out.status,
                [
                    PlaneStatus::ZeroPivot { row: 1 },
                    PlaneStatus::Ok,
                    PlaneStatus::Ok
                ]
            );
            assert_eq!(out.pf[0], Z::ZERO);
            assert!(out.inv[..36].iter().all(|&z| z == Z::ZERO));
            let tol = 16. * f64::EPSILON;
            for (q, d) in [(1, h), (2, -h)] {
                assert!((out.pf[q] - d * p).norm() <= tol * (d * p).norm());
                let b = &out.inv[q * 36..(q + 1) * 36];
                assert!((d * b[3 * 6] + 1.).norm() <= tol);
                assert!((d * b[3] - 1.).norm() <= tol);
            }
        }
    }
}

#[test]
fn isolated_products_keep_the_phase_after_equilibration() {
    for p in [Z::new(5., 19.), Z::new(1., 12.)] {
        for e in [-320, 320] {
            check_four_rows(p, &binary_pivot::cases(p, e));
        }
    }
}

#[test]
fn reflected_pivot_preserves_zero_minors_in_the_final_triangular_product() {
    let p = Z::new(5., 19.);
    let q = Z::new(1., 4.);
    let h = Z::from(2_f64.powi(-24));
    let g = 2_f64.powi(-320);
    // A03=0 gives B12=0 even when two terms of size 2^26 cancel.
    check_four_rows(
        p,
        &[h, -h].map(|d| {
            (
                [p * g, Z::from(g), Z::ZERO, Z::ONE, p * q, q + d],
                p * g * d,
            )
        }),
    );

    // Attach a chain to the reflected head. A row supported on j,k
    // forces B[j,k]=0. Thus B02=B24=0. Rows 1 and 2 then propagate
    // B24=0 and B17=0 to B04 and B37 respectively.
    let q = Z::new(1.5, 1.5);
    let mut planes = Vec::new();
    for z in [Z::ZERO, Z::ONE] {
        let mut a = [Z::ZERO; 64];
        for (j, x) in (1..8).zip([Z::ONE, Z::ONE, Z::ONE, Z::ONE, p, z, q + h]) {
            a[j - 1 + j * 8] = x;
        }
        a[4 + 6 * 8] = Z::ONE;
        a[5 + 7 * 8] = p * q;
        planes.extend(a);
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &planes, 8, 1, 2).unwrap();
        for k in 0..2 {
            assert_eq!(out.status[k], PlaneStatus::Ok);
            assert!((out.pf[k] - h * p).norm() <= 16. * f64::EPSILON * (h * p).norm());
            let b = &out.inv[k * 64..][..64];
            for (i, j) in [(0, 2), (2, 4), (0, 4), (3, 7)] {
                assert_eq!(b[i + 8 * j], Z::ZERO);
                assert_eq!(b[j + 8 * i], Z::ZERO);
            }
        }
    }
}

// A unit chain ending at a quartet, optionally followed by another
// unit pair, leaves Pf and the six quartet cofactors unchanged. The
// prefix inverse has B10 = 1 and, for four rows, B30 = B32 = 1.
fn check_linked_quartet(
    start: usize,
    link: f64,
    q: Z,
    singular_row: usize,
    case: impl Fn(Z, f64) -> ([Z; 6], Z, bool),
) {
    const N: usize = 8;
    let cells =
        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)].map(|(i, j)| start + i + (start + j) * N);
    let h = 2_f64.powi(-24);
    let cases = [q.re, q.re.next_down(), q.re.next_up(), q.re - h, q.re + h]
        .map(|r| case(Z::new(r, q.im), r - q.re));
    let mut batch = Vec::new();
    for (upper, _, _) in cases {
        let mut a = [Z::ZERO; N * N];
        for j in (1..=start).chain(start + 4..N) {
            a[j - 1 + j * N] = if j == start { Z::from(link) } else { Z::ONE };
        }
        for (i, v) in cells.into_iter().zip(upper) {
            a[i] = v;
        }
        batch.extend(a);
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &batch, N, 1, cases.len()).unwrap();
        let tol = 16. * f64::EPSILON;
        for (k, ([a, b, c, d, e, f], pf, overflow)) in cases.into_iter().enumerate() {
            let status = if k == 0 {
                PlaneStatus::ZeroPivot { row: singular_row }
            } else if overflow {
                PlaneStatus::NonFinite
            } else {
                PlaneStatus::Ok
            };
            let inv = &out.inv[k * N * N..][..N * N];
            assert_eq!(out.status[k], status, "{backend:?} link={link:e} pf={pf}");
            assert!(
                (out.pf[k] - pf).norm() <= tol * pf.norm(),
                "got {} want {pf}",
                out.pf[k]
            );
            if status != PlaneStatus::Ok {
                assert!(inv.iter().all(|&v| v == Z::ZERO));
                continue;
            }
            for i in (0..start).step_by(2) {
                for j in (i + 1..start).step_by(2) {
                    assert!((inv[j + i * N] - 1.).norm() <= tol);
                    assert!((inv[i + j * N] + 1.).norm() <= tol);
                }
            }
            for (pos, minor) in cells.into_iter().zip([-f, e, -d, -c, b, -a]) {
                for v in [inv[pos], -inv[pos % N * N + pos / N]] {
                    assert!((v * pf - minor).norm() <= tol * minor.norm());
                }
            }
        }
    }
}

#[test]
fn a_leading_unit_chain_preserves_a_tiny_trailing_pivot() {
    let p = Z::new(5., 19.);
    let g = 2_f64.powi(-900);
    for q in [Z::new(1., 4.), Z::new(2., -1.)] {
        check_linked_quartet(4, 1., q, 1, |r, d| {
            (
                [-p * g, Z::ONE, p * q, Z::from(g), Z::ZERO, r],
                -p * g * d,
                false,
            )
        });
    }
}

#[test]
fn a_larger_bridge_changes_the_first_zero_column_but_never_the_pfaffian() {
    // In upper elimination, selecting row 3 for the bridge and then
    // row 3 again leaves column 3 empty in the first two orderings.
    let (p, q, u) = (Z::new(19., 5.), Z::new(1.5, 1.5), -Z::I);
    check_linked_quartet(4, 4., q, 3, |r, d| {
        (
            [Z::ZERO, -u * r, -p * q, 2. * u, 2. * p, -u],
            2. * u * p * d,
            false,
        )
    });
    let (p, q, g) = (Z::new(-3., 1.), Z::new(1., 1.), 2_f64.powi(-512));
    check_linked_quartet(4, 8., q, 3, |r, d| {
        (
            [Z::ONE, p * q, -p * g, r, Z::from(-g), Z::ZERO],
            -p * g * d,
            false,
        )
    });
    check_linked_quartet(4, 8., q, 1, |r, d| {
        (
            [Z::ZERO, -p * q, -r, p * g, Z::from(g), Z::ONE],
            -p * g * d,
            false,
        )
    });
}

#[test]
fn a_tiny_link_preserves_the_original_pivot_status() {
    // link / g rounds to zero even though the link is normal.
    let (p, q) = (Z::new(5., 19.), Z::new(-3., 1.));
    for (e, t) in [(64, -1020), (1000, -120)] {
        let g = 2_f64.powi(e);
        check_linked_quartet(4, 2_f64.powi(t), q, 1, |r, d| {
            (
                [p * g, Z::ZERO, Z::I * g, p * q, Z::I, -Z::I * r],
                -Z::I * p * g * d,
                false,
            )
        });
    }
}

#[test]
fn a_vanishing_product_can_still_connect_the_two_inverse_blocks() {
    // link*g underflows, but B05 = link/(p*d) or -link/d remains
    // normal. Exchanging the final two vertices in the first case
    // leaves a genuine zero separator at column 2 of the upper solve.
    let (p, q) = (Z::new(-3., 1.), Z::new(2., -1.));
    let (link, g, d) = (2_f64.powi(-1020), 2_f64.powi(-900), 2_f64.powi(-24));
    let h = Z::from(g);
    let mut batch = Vec::new();
    // Conversely, for a large pivot, t/G is subnormal and can
    // lose significant bits before B05 = -t/(p*G*delta) is recovered.
    let (t, big, delta) = (2_f64.powi(-16), 2_f64.powi(1022), 2_f64.powi(-54));
    let r = Z::new(0.25, 0.25);
    for (weight, upper) in [
        (link, [-p * g, Z::ONE, p * q, h, Z::ZERO, q + d]),
        (link, [-h, -Z::ONE, q + d, p * g, Z::ZERO, p * q]),
        (
            t,
            [p * big, Z::from(big), Z::ZERO, Z::ONE, p * r, r + delta],
        ),
        (link, [-p * g, p * q, Z::ONE, Z::ZERO, h, -(q + d)]),
    ] {
        let mut a = [Z::ZERO; 36];
        a[6] = Z::ONE;
        a[13] = Z::from(weight);
        for (i, v) in [20, 26, 32, 27, 33, 34].into_iter().zip(upper) {
            a[i] = v;
        }
        batch.extend(a);
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &batch, 6, 1, 4).unwrap();
        assert_eq!(
            out.status,
            [
                PlaneStatus::Ok,
                PlaneStatus::Ok,
                PlaneStatus::Ok,
                PlaneStatus::ZeroPivot { row: 2 }
            ]
        );
        for (k, v) in [(link / d) / p, Z::from(-link / d), (-t / delta / big) / p]
            .into_iter()
            .enumerate()
        {
            let inv = &out.inv[k * 36..];
            assert!((inv[30] - v).norm() <= 16. * f64::EPSILON * v.norm());
            assert!((inv[5] + v).norm() <= 16. * f64::EPSILON * v.norm());
        }
        assert_eq!(out.pf[3], Z::ZERO);
        assert!(out.inv[108..].iter().all(|&v| v == Z::ZERO));
    }
}

#[test]
fn a_weak_link_preserves_inverse_entries_on_either_side_of_a_quartet() {
    // Pf(Q) = -p*g*d, Q^-1[0,3] = 1/d and Q^-1[0,2] = -1/(p*d).
    // Multiplying the full inverse by Pf can lose even a normal
    // entry here, so compare the inverse itself in both triangles.
    const N: usize = 8;
    let (p, q, d) = (Z::new(-3., 1.), Z::new(2., -1.), 2_f64.powi(-24));
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for (start, e, left, right) in [
        (0, 64, 0, -1020),
        (2, -997, -1020, -10),
        (2, 900, -10, -1020),
        (4, -997, -120, 0),
    ] {
        let (g, l, r) = (2_f64.powi(e), 2_f64.powi(left), 2_f64.powi(right));
        let mut a = [Z::ZERO; N * N];
        let upper = [Z::ZERO, -p * q, -(q + d), p * g, Z::from(g), Z::ONE];
        for ((i, j), x) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            .into_iter()
            .zip(upper)
        {
            a[start + i + (start + j) * N] = x;
        }
        for j in (1..=start).chain(start + 4..N) {
            a[j - 1 + j * N] = Z::from(if j == start {
                l
            } else if j == start + 4 {
                r
            } else {
                1.
            });
        }
        inputs.extend(a);
        expected.push((start, -p * g * d, (l / d) * r, (-l / d) / p));
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &inputs, N, 2, 2).unwrap();
        let tol = 16. * f64::EPSILON;
        for (k, &(start, pf, corner, other)) in expected.iter().enumerate() {
            assert_eq!(out.status[k], PlaneStatus::Ok);
            assert!((out.pf[k] - pf).norm() <= tol * pf.norm());
            let b = &out.inv[k * N * N..];
            for (j, v) in [(N - 1, Z::from(corner)), (start + 2, other)] {
                assert!(
                    (b[j * N] - v).norm() <= tol * v.norm(),
                    "{backend:?} {k} {j}"
                );
                assert!((b[j] + v).norm() <= tol * v.norm(), "{backend:?} {k} {j}");
            }
        }
    }
}

#[test]
fn the_quartet_determines_overflow_after_peeling_forced_pairs() {
    // The middle quartet has B02 = q/(g*d). Its imaginary part
    // reaches 2^1024 at e=-998 for the larger perturbation. Either
    // adjacent representable q.re overflows even at e=-997.
    let (p, q) = (Z::new(5., 19.), Z::new(1., 4.));
    for e in [-997, -998] {
        let g = 2_f64.powi(e);
        check_linked_quartet(2, 1., q, 3, |r, d| {
            (
                [p * g, Z::from(g), Z::ZERO, Z::ONE, p * q, r],
                p * g * d,
                e == -998 || d.abs() < 2_f64.powi(-24),
            )
        });
    }
    // A large link amplifies a finite quartet entry beyond the range.
    let (p, g) = (Z::new(-3., 1.), 2_f64.powi(-997));
    check_linked_quartet(4, 2_f64.powi(100), p, 1, |r, d| {
        (
            [-p * g, Z::I, p * p, Z::I * g, Z::ZERO, Z::I * r],
            -Z::I * p * g * d,
            true,
        )
    });
}

#[test]
fn a_tiny_attached_pair_preserves_the_isolated_head() {
    // Pair 67 is forced, then 45. The attachment to row 3 cannot
    // change B01, but it triggers equilibration of the pivot column.
    const N: usize = 8;
    let h = Z::from(2f64.powi(-575));
    let f = Z::from(2f64.powi(350));
    for p in [Z::new(5., 19.), Z::new(1., 12.)] {
        let cases = binary_pivot::cases(p, 0);
        let mut inputs = Vec::new();
        for &(upper, _) in &cases {
            let mut a = [Z::ZERO; N * N];
            for (k, x) in [N, 2 * N, 3 * N, 1 + 2 * N, 1 + 3 * N, 2 + 3 * N]
                .into_iter()
                .zip(upper)
            {
                a[k] = x;
            }
            for (j, x) in (4..8).zip([h, h, f, f]) {
                a[(j - 1) + j * N] = x;
            }
            inputs.extend(a);
        }
        for &backend in Backend::AVAILABLE {
            let out = pfaffian_inverse_batched(&backend, &inputs, N, 1, cases.len()).unwrap();
            for (i, &(_, base_pf)) in cases.iter().enumerate() {
                let pf = base_pf * (h * f);
                if pf == Z::ZERO {
                    assert_eq!(out.status[i], PlaneStatus::ZeroPivot { row: 1 });
                    assert_eq!(out.pf[i], Z::ZERO);
                    continue;
                }
                assert_eq!(out.status[i], PlaneStatus::Ok);
                let tol = 16. * f64::EPSILON;
                assert!((out.pf[i] - pf).norm() <= tol * pf.norm());
                let b = &out.inv[i * N * N..][..N * N];
                // Pf B01 = -p h f from the minor obtained by deleting 0,1.
                let minor = p * (h * f);
                for value in [b[N], -b[1]] {
                    assert!((value * pf + minor).norm() <= tol * minor.norm());
                }
            }
        }
    }
}

#[path = "../../../tests/support/bounded_ratio.rs"]
mod bounded_ratio;

#[test]
fn bounded_ratio_preserves_the_original_columns_in_a_mixed_batch() {
    let cases = bounded_ratio::cases();
    for reverse in [false, true] {
        check_bounded_batch(&cases, reverse);
    }
}

fn check_bounded_batch(cases: &[([Z; 6], f64, bool)], reverse: bool) {
    let mut inputs = Vec::new();
    for &(upper, _, _) in cases {
        let mut a = [Z::ZERO; 16];
        for (i, x) in [4, 8, 12, 9, 13, 14].into_iter().zip(upper) {
            // -J A J preserves Pf and sends B_ij to B_(3-j,3-i).
            let index = if reverse { 15 - 4 * (i % 4) - i / 4 } else { i };
            a[index] = x;
        }
        inputs.extend(a);
    }
    for &backend in Backend::AVAILABLE {
        let out = pfaffian_inverse_batched(&backend, &inputs, 4, 2, cases.len() / 2).unwrap();
        for (k, &(upper, d, overflow)) in cases.iter().enumerate() {
            let status = if d == 0. {
                PlaneStatus::ZeroPivot { row: 1 }
            } else if overflow {
                PlaneStatus::NonFinite
            } else {
                PlaneStatus::Ok
            };
            let case = format!("{backend:?} reverse={reverse} {upper:?}");
            assert_eq!(out.status[k], status, "{case}");
            // Scale the subnormal expected value before bounding roundoff.
            let scale = f64::MIN_POSITIVE.recip();
            let want = upper[5] * d * scale;
            let tol = 16. * f64::EPSILON;
            assert!(
                (out.pf[k] * scale - want).norm() <= tol * want.norm(),
                "{case}"
            );
            let b = &out.inv[16 * k..16 * k + 16];
            if status == PlaneStatus::Ok {
                let pf = upper[5] * d;
                // |Y/Pf| reaches 2^1023 with all-normal inputs.
                for (i, minor) in [(0, -upper[3]), (1, upper[1]), (2, -upper[0])] {
                    let (row, col) = if reverse { (0, 3 - i) } else { (i, 3) };
                    for v in [b[row + 4 * col], -b[col + 4 * row]] {
                        assert!((v * pf - minor).norm() <= tol * minor.norm(), "{case}");
                    }
                }
            } else {
                assert!(b.iter().all(|&x| x == Z::ZERO), "{case}");
            }
        }
    }
}
