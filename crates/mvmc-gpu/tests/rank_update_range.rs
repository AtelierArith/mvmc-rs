//! Exercise both CPU providers with unrelated and failed planes (#1515).
#[path = "../../../tests/support/rank_update_range.rs"]
mod fixture;
#[path = "../../../tests/support/mixed_rank_update.rs"]
mod mixed;
#[path = "../../../tests/support/raised_cofactor.rs"]
mod raised;
#[path = "../../../tests/support/permuted_tail.rs"]
mod tail;

use fixture::Ring;
use mvmc_gpu::{pfaffian_inverse_batched, testkit::TestScalar, Backend, PlaneStatus};
use num_complex::Complex64 as C;
use tail::permuted_tail;

fn check<T: TestScalar + Into<C>>(n: usize) {
    let mut cases = Vec::new();
    let mut planes = Vec::new();
    let mut push = |a: &[C]| planes.extend(a.iter().map(|x| T::from_pair(x.re, x.im)));
    let shapes = [501, 700, 1000]
        .map(|left| (left, 500, -575))
        .into_iter()
        .chain(fixture::wider(n));
    for (left, right, small) in shapes {
        for reversed in [false, true] {
            let phase = if T::COMPLEX { C::I } else { C::ONE };
            let ring = Ring {
                n,
                left,
                right,
                small,
                phase,
                reversed,
            };
            let matrix = ring.matrix(true);
            push(&matrix);
            cases.push((ring, matrix));
        }
    }
    // An ordinary tridiagonal plane and a true inverse overflow.
    for pivot in [1., f64::from_bits(1)] {
        let mut a = vec![C::ZERO; n * n];
        for i in 0..n - 1 {
            let x = C::from(if i == 0 { pivot } else { 1. });
            a[i + n * (i + 1)] = x;
            a[i + 1 + n * i] = -x;
        }
        push(&a);
    }
    // Only the strict upper triangle is input, also on a retry.
    for a in planes.chunks_exact_mut(n * n) {
        for (j, col) in a.chunks_exact_mut(n).enumerate() {
            col[j..].fill(T::from_pair(f64::NAN, f64::NAN));
        }
    }
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let count = cases.len();
        let batch = pfaffian_inverse_batched(&backend, &planes, n, count / 2 + 1, 2).unwrap();
        for (q, (ring, original)) in cases.iter().enumerate() {
            let inv = &batch.inv[q * n * n..][..n * n];
            if n > 6 && ring.reversed && ring.left == 501 {
                // The original order reports an unpaired separator
                // here. #423 retains that diagnostic even if the
                // sampler can use every paired pivot.
                assert_eq!(batch.status[q], PlaneStatus::ZeroPivot { row: n - 6 });
                assert!(inv.iter().all(|&x| x == T::zero()));
            } else {
                assert_eq!(batch.status[q], PlaneStatus::Ok, "{backend:?} {ring:?}");
                ring.check(original, batch.pf[q].into(), |i, j| inv[i + n * j].into());
            }
        }
        assert_eq!(
            batch.status[count..],
            [PlaneStatus::Ok, PlaneStatus::NonFinite]
        );
        assert!((batch.pf[count] - T::one()).modulus() <= f64::EPSILON);
        assert!((batch.inv[count * n * n + n] + T::one()).modulus() <= f64::EPSILON);
        assert!(batch.inv[(count + 1) * n * n..]
            .iter()
            .all(|&x| x == T::zero()));
    }
}

#[test]
fn tiny_rank_updates_preserve_cofactors_and_other_plane_statuses() {
    for n in [6, 64, 128] {
        check::<f64>(n);
        check::<C>(n);
    }
}

#[test]
fn a_separate_tiny_row_preserves_the_one_sided_update_and_separator() {
    fn verify<T: TestScalar + Into<C>>(phase: C) {
        mixed::cases(0, phase, |plane, separator| {
            let n = plane.n;
            let a: Vec<T> = plane
                .matrix
                .iter()
                .map(|z| T::from_pair(z.re, z.im))
                .collect();
            for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
                let batch = pfaffian_inverse_batched(&backend, &a, n, 1, 1).unwrap();
                if let Some(row) = separator {
                    assert_eq!(batch.status[0], PlaneStatus::ZeroPivot { row });
                    assert!(batch.inv.iter().all(|&x| x == T::zero()));
                } else {
                    assert_eq!(batch.status[0], PlaneStatus::Ok);
                    plane.check(batch.pf[0].into(), |i, j| batch.inv[i + n * j].into());
                }
            }
        });
    }
    verify::<f64>(C::ONE);
    verify::<C>(C::I);
}

#[test]
fn keep_the_first_solve_when_scaling_loses_a_cofactor() {
    fn verify<T: TestScalar + Into<C>>(phase: C) {
        raised::cases(6, phase, |a, i, j, want| {
            let input: Vec<T> = a.iter().map(|z| T::from_pair(z.re, z.im)).collect();
            for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
                let batch = pfaffian_inverse_batched(&backend, &input, 6, 1, 1).unwrap();
                assert_eq!(batch.status[0], PlaneStatus::Ok);
                for got in [batch.inv[i + 6 * j], -batch.inv[j + 6 * i]] {
                    assert!((got.into() - want).norm() <= 16. * f64::EPSILON * want.norm());
                }
            }
        });
    }
    verify::<f64>(C::ONE);
    verify::<C>(C::I);
}

#[test]
fn keep_the_binary_scale_until_both_inverse_triangles_are_complete() {
    // With the last two rows exchanged the upper U02 factor would
    // be -3 h/(A01 A45) = -1.5*2^-1575 in the original scale. The
    // corresponding inverse cofactor is still representable. Moving
    // row 2 to the end instead exercises the tiny pivot next to 1.
    for (perm, sign) in [
        ([0, 1, 2, 3, 5, 4], -1.),
        ([0, 1, 5, 2, 3, 4], -1.),
        ([0, 5, 1, 2, 3, 4], 1.),
    ] {
        for left in [501, 700, 1000] {
            let ring = Ring {
                n: 6,
                left,
                right: 500,
                small: -575,
                phase: C::I,
                reversed: false,
            };
            let matrix = ring.matrix(true);
            let mut a = [C::ZERO; 36];
            for i in 0..6 {
                for j in 0..6 {
                    a[perm[i] + 6 * perm[j]] = matrix[i + 6 * j];
                }
            }
            for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
                let batch = pfaffian_inverse_batched(&backend, &a, 6, 1, 1).unwrap();
                assert_eq!(batch.status[0], PlaneStatus::Ok);
                ring.check(&matrix, batch.pf[0] * sign, |i, j| {
                    batch.inv[perm[i] + 6 * perm[j]]
                });
            }
        }
    }
}

#[test]
fn replay_a_rounded_quotient_before_an_adjacent_pivot_amplifies_it() {
    // For X=0 the safe elimination order gives T upper diagonal
    // [1, h, f, 6h, h, 1, 1]. C30 = h/f can round to zero
    // before C50 = 6 h C30 / h becomes representable again.
    // With X≠0 there is a small multiplier in both orders.
    fn verify<T: TestScalar + Into<C>>(phase: C) {
        mixed::tails(8, phase, |pair| {
            let n = pair[0].n;
            let mut planes: Vec<T> = pair
                .iter()
                .flat_map(|plane| plane.matrix.iter().map(|z| T::from_pair(z.re, z.im)))
                .collect();
            // Retries must also respect strict upper triangle input.
            for plane in planes.chunks_exact_mut(n * n) {
                for (j, col) in plane.chunks_exact_mut(n).enumerate() {
                    col[j..].fill(T::from_pair(f64::NAN, f64::NAN));
                }
            }
            for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
                let batch = pfaffian_inverse_batched(&backend, &planes, n, 2, 1).unwrap();
                assert_eq!(batch.status, [PlaneStatus::Ok; 2]);
                for (q, plane) in pair.iter().enumerate() {
                    let inv = &batch.inv[q * n * n..];
                    plane.check(batch.pf[q].into(), |i, j| inv[i + n * j].into());
                }
            }
        });
    }
    verify::<f64>(C::ONE);
    verify::<C>(C::I);
}

#[test]
fn retain_the_first_separator_on_exact_cancellation() {
    let [h, f, t, z] = [-400, 800, -500, -960].map(|e| 2_f64.powi(e));
    let order = std::array::from_fn(|i| i);
    let planes = [
        // The update A35 - 6 h t is exactly zero in both cases.
        permuted_tail(order, [h, f, 0., z], 1., 0.),
        permuted_tail(order, [h, f, t, z], 1., 6. * h * t),
        // A path reorder could complete the solve, but the original
        // order has a genuine separator at the reported position.
        permuted_tail([4, 2, 6, 7, 3, 1, 0, 5], [h, f, t * t, z], t * t, 0.),
        permuted_tail([4, 1, 0, 2, 5, 6, 7, 3], [h, f, t * t, z], t * t, 0.),
        permuted_tail(
            [4, 1, 0, 2, 5, 6, 7, 3],
            [-450, 1000, -700, -800].map(|e| 2_f64.powi(e)),
            2_f64.powi(-700),
            0.,
        ),
    ];
    for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
        let batch =
            pfaffian_inverse_batched(&backend, planes.as_flattened(), 8, planes.len(), 1).unwrap();
        assert_eq!(
            batch.status,
            [2, 2, 2, 6, 4].map(|row| PlaneStatus::ZeroPivot { row })
        );
        assert!(batch.pf.iter().chain(&batch.inv).all(|&x| x == 0.));
    }
}

#[test]
fn a_damaged_cofactor_cannot_override_a_separator() {
    let [h, f, t, z] = [-400, 800, -1000, -960].map(|e| 2_f64.powi(e));
    let a = permuted_tail([1, 2, 0, 3, 5, 4, 6, 7], [h, f, t, z], 1., 0.);
    let (plan, candidate) = pfapack::range::RankUpdate::prepare(8, &a).unwrap();
    let batch = pfaffian_inverse_batched(&Backend::CpuPfapack, &candidate, 8, 1, 1).unwrap();
    assert_eq!(batch.status, [PlaneStatus::Ok]);
    let mut good = batch.inv.clone();
    let pf = plan
        .restore_after_separator(batch.pf[0], &mut good, &a, 2)
        .unwrap();
    assert!((pf / (h * f * z) + 1.).abs() <= 16. * f64::EPSILON);
    assert!((good[2] * f - 3.).abs() <= 16. * f64::EPSILON);
    // Neither endpoint of B20 = 3/f is scaled. Erasing either one
    // of its two occurrences must fail a product check.
    for sign in [-1., 1.] {
        let mut damaged = batch.inv.clone();
        let x = damaged
            .iter_mut()
            .find(|x| (**x * f - sign * 3.).abs() <= 16. * f64::EPSILON)
            .unwrap();
        *x = 0.;
        assert!(plan
            .restore_after_separator(batch.pf[0], &mut damaged, &a, 2)
            .is_none());
    }
}

#[test]
fn reorder_a_pivot_path_without_changing_the_pfaffian_sign_or_a_successful_status() {
    fn verify<T: TestScalar + Into<C>>(phase: C) {
        // The first three have a rounded separator, with one or two
        // possible partners of the last vertex. In the other two a
        // cancellation left a nonzero pivot, so the first solve
        // succeeded but lost a representable cofactor.
        for (perm, sign, exponents) in [
            ([1, 2, 0, 3, 5, 4, 6, 7], -1., [-400, 800, -1000, -960, 0]),
            (
                [1, 7, 0, 2, 5, 4, 6, 3],
                -1.,
                [-400, 800, -1000, -960, -1000],
            ),
            (
                [6, 7, 3, 5, 2, 1, 0, 4],
                1.,
                [-400, 800, -1000, -960, -1000],
            ),
            ([4, 2, 6, 7, 3, 1, 0, 5], -1., [-511, 640, -700, -800, 0]),
            (
                [1, 0, 4, 3, 5, 6, 7, 2],
                -1.,
                [-450, 1000, -700, -800, -700],
            ),
        ] {
            let [h, f, t, z, x] = exponents.map(|e| 2_f64.powi(e));
            let a = permuted_tail(perm, [h, f, t, z], x, 0.);
            let mut input = vec![T::from_pair(f64::NAN, f64::NAN); 64];
            for j in 1..8 {
                for i in 0..j {
                    let mut v = C::from(a[i + 8 * j]);
                    if i == perm[1] || j == perm[1] {
                        v *= phase;
                    }
                    input[i + 8 * j] = T::from_pair(v.re, v.im);
                }
            }
            for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
                let batch = pfaffian_inverse_batched(&backend, &input, 8, 1, 1).unwrap();
                assert_eq!(batch.status, [PlaneStatus::Ok]);
                let close = |got: C, want: C| {
                    assert!(
                        (got - want).norm() <= 16. * f64::EPSILON * want.norm(),
                        "{backend:?} {perm:?}: {got} vs {want}"
                    );
                };
                close(batch.pf[0].into(), phase * (sign * h * f * z));
                for (i, j, want) in [
                    (1, 2, phase.conj() * (3. / f)),
                    (1, 7, phase.conj() * (x / (2. * f * z))),
                    (0, 7, C::from(-6. * t / (f * z))),
                ] {
                    close(batch.inv[perm[i] + 8 * perm[j]].into(), want);
                    close(batch.inv[perm[j] + 8 * perm[i]].into(), -want);
                }
            }
        }
    }
    verify::<f64>(C::ONE);
    verify::<C>(C::I);
}

#[test]
fn a_retry_preserves_the_cofactor_when_the_tail_crosses_the_pivot_or_changes_order() {
    let f = 2_f64.powi(800);
    let t = 1. / f;
    // Two permutations of the same eight-row construction. In the
    // first, the 67 edge spans the pivot. In the second, an earlier
    // product can vanish on the retry even though B12 is normal.
    for (perm, h, z) in [
        ([1, 7, 3, 2, 5, 4, 6, 0], 2_f64.powi(-275), 2_f64.powi(-500)),
        ([1, 0, 3, 2, 4, 5, 6, 7], 2_f64.powi(-240), 2_f64.powi(-960)),
    ] {
        let a = permuted_tail(perm, [h, f, t, z], t, 0.);
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let batch = pfaffian_inverse_batched(&backend, &a, 8, 1, 1).unwrap();
            assert_eq!(batch.status, [PlaneStatus::Ok]);
            let (i, j) = (perm[1], perm[2]);
            for x in [batch.inv[i + 8 * j], -batch.inv[j + 8 * i]] {
                assert!((x * f - 3.).abs() <= 16. * f64::EPSILON);
            }
        }
    }
}

#[test]
fn two_more_path_vertices_preserve_success_and_exact_separators() {
    // Attach a unit edge on either side of the eight-site graph. It
    // belongs to every matching of A and of the minor for B12. The
    // first two inputs reported false separators, the third had a
    // spurious B37 in both triangles and the last separates exactly.
    for (s, powers, start, root, sign) in [
        (
            [1, 2, 0, 3, 5, 4, 6, 7],
            [-511, 640, -700, -800, 0],
            2,
            7,
            Some(-1.),
        ),
        (
            [1, 7, 0, 2, 5, 4, 6, 3],
            [-400, 800, -1000, -960, -1000],
            2,
            0,
            Some(-1.),
        ),
        (
            [5, 1, 7, 6, 3, 4, 2, 0],
            [-450, 1000, -700, -800, -700],
            0,
            0,
            Some(1.),
        ),
        (
            [1, 2, 0, 3, 5, 4, 6, 7],
            [-400, 800, -1000, -960, -1000],
            0,
            0,
            None,
        ),
    ] {
        let [h, f, t, z, x] = powers.map(|e| 2_f64.powi(e));
        let a = permuted_tail(s, [h, f, t, z], x, 0.);
        let edge = if start == 0 { 8 } else { 0 };
        let mut input = [0.; 100];
        for (k, &v) in a.iter().enumerate() {
            input[k % 8 + start + 10 * (k / 8 + start)] = v;
        }
        let mut put = |i: usize, j: usize| {
            input[i + 10 * j] = 1.;
            input[j + 10 * i] = -1.;
        };
        put(edge, edge + 1);
        if root == 7 {
            put(start + s[7], edge);
        } else {
            put(edge + 1, start + s[0]);
        }
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let batch = pfaffian_inverse_batched(&backend, &input, 10, 1, 1).unwrap();
            let Some(sign) = sign else {
                assert_eq!(batch.status, [PlaneStatus::ZeroPivot { row: 2 }]);
                assert!(batch.pf.iter().chain(&batch.inv).all(|&x| x == 0.));
                continue;
            };
            assert_eq!(batch.status, [PlaneStatus::Ok]);
            assert!((batch.pf[0] / (h * f * z) - sign).abs() <= 16. * f64::EPSILON);
            let value = |i: usize, j: usize| batch.inv[start + s[i] + 10 * (start + s[j])];
            assert!((value(1, 2) * f - 3.).abs() <= 16. * f64::EPSILON);
            assert!((value(2, 1) * f + 3.).abs() <= 16. * f64::EPSILON);
            assert!(value(3, 7).abs() < f64::from_bits(1));
        }
    }
}
