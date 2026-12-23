//! Exact unit ratios in the complex upper rank-two update (#1478).

use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64 as Z;

const BACKENDS: [Backend; 2] = [Backend::CpuPfapack, Backend::TenferroNative];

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
    for backend in BACKENDS {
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
    for backend in BACKENDS {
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
    for backend in BACKENDS {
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
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for u in [Z::ONE, -Z::I] {
            for scale in [0.5, 1., 1.5, 2., 3.] {
                for d in [Z::ZERO, h, -h, 2. * h, -2. * h] {
                    for neighbor in [Z::ZERO, Z::ONE] {
                        for upper in [
                            [d - scale, Z::ZERO, u.conj(), u * p * scale, neighbor, p],
                            [d + scale, u * p * scale, Z::ZERO, neighbor, u.conj(), p],
                        ] {
                            let [a, b, c, e, f, g] = upper;
                            let mut m = [Z::ZERO; 16];
                            for (j, v) in [4, 8, 12, 9, 13, 14].into_iter().zip(upper) {
                                m[j] = v;
                            }
                            inputs.extend(m);
                            expected.push((d * p, [-g, f, -e, -c, b, -a]));
                        }
                    }
                }
            }
        }
        for backend in BACKENDS {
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
        for backend in BACKENDS {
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
