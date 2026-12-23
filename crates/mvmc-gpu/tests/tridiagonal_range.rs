//! Left and right inverse checks for a rounded tridiagonal numerator (#1467).
use mvmc_gpu::{
    pfaffian_inverse_batched,
    testkit::{check_small_rhs_inverse, small_rhs_plane, TestScalar},
    Backend, PlaneStatus,
};
use num_complex::Complex64;

fn check<T: TestScalar>(n: usize, backend: Backend) {
    let one = T::one();
    let phase = if T::COMPLEX {
        T::from_pair(0., 1.)
    } else {
        one
    };
    let real = |x| T::from_pair(x, 0.);
    let mut cases = Vec::new();
    // Include ordinary planes alongside the exceptional ones. The
    // 274 control has an exact intermediate of three subnormal quanta.
    for (exponent, shift, factor) in [(0, 0, 1.), (800, 274, 3.), (800, 275, 3.), (800, 400, 1.)] {
        let x = 2_f64.powi(exponent);
        let h = 2_f64.powi(-shift);
        let mut edges = [
            phase * real(x),
            real(factor * h),
            real(h),
            real(h),
            real(h.recip()),
        ];
        // The unique matching gives Pf = phase*x. For the leading
        // four rows B03 = -A12/(A01 A23) = -factor/(phase*x).
        let cofactor = real(-factor / x) / phase;
        cases.push((edges, phase * real(x), 0, cofactor));
        edges.reverse();
        cases.push((edges, phase * real(x), 2, cofactor));
    }
    let count = cases.len() + 2;
    let mut input = vec![T::zero(); count * n * n];
    for (q, a) in input.chunks_exact_mut(n * n).enumerate() {
        for i in 0..n - 1 {
            let edge = if q < cases.len() {
                cases[q].0.get(i).copied().unwrap_or(one)
            } else if i == 0 {
                // A true zero pivot and a true inverse overflow.
                real(if q == cases.len() {
                    0.
                } else {
                    f64::from_bits(1)
                })
            } else {
                one
            };
            a[i + n * (i + 1)] = edge;
            a[i + 1 + n * i] = -edge;
        }
    }
    let out = pfaffian_inverse_batched(&backend, &input, n, count / 2, 2).unwrap();
    assert_eq!(
        out.status[cases.len()..],
        [PlaneStatus::ZeroPivot { row: 1 }, PlaneStatus::NonFinite]
    );
    assert!(out.inv[cases.len() * n * n..]
        .iter()
        .all(|&x| x == T::zero()));
    // Three dyadic factors and at most two complex products at each
    // identity entry. No absolute floor for a tiny nonzero cofactor.
    let tol = 16. * f64::EPSILON;
    for (q, (_, pf, base, upper)) in cases.into_iter().enumerate() {
        let tag = (backend, n, q);
        assert_eq!(out.status[q], PlaneStatus::Ok, "{tag:?}");
        assert!((out.pf[q] - pf).modulus() <= tol * pf.modulus(), "{tag:?}");
        let a = &input[q * n * n..][..n * n];
        let b = &out.inv[q * n * n..][..n * n];
        let r = base;
        let c = base + 3;
        assert!(
            (b[r + n * c] - upper).modulus() <= tol * upper.modulus(),
            "{tag:?} B{r}{c}"
        );
        assert!(
            (b[c + n * r] + upper).modulus() <= tol * upper.modulus(),
            "{tag:?} B{c}{r}"
        );
        for i in 0..n {
            for j in 0..n {
                let mut left = if i == j { -one } else { T::zero() };
                let mut right = left;
                for k in [i.wrapping_sub(1), i + 1] {
                    if k < n {
                        left = left + a[i + n * k] * b[k + n * j];
                        right = right + b[j + n * k] * a[k + n * i];
                    }
                }
                assert!(left.modulus() <= tol, "{tag:?} AB({i},{j})={left:?}");
                assert!(right.modulus() <= tol, "{tag:?} BA({j},{i})={right:?}");
            }
        }
    }
}

#[test]
fn tridiagonal_underflow_keeps_normal_inverse_entries_in_mixed_batches() {
    for n in [6, 64, 128] {
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            check::<f64>(n, backend);
            check::<Complex64>(n, backend);
        }
    }
}

#[test]
fn a_nonzero_rhs_and_an_ordinary_complex_lane_survive_the_same_step() {
    // The inverse cofactor is -(A01 A25 + A05 A12)/Pf. For this
    // six-site graph Pf = 2^525 up to relative corrections below
    // 2^-790. The solve first adds a subnormal RHS to 3*2^-1075.
    fn check<T: TestScalar>(n: usize, phased: bool, reversed: bool) {
        let offsets = [0, 1, -1, 2, -2];
        let planes: Vec<T> = offsets
            .into_iter()
            .flat_map(|q| {
                let mut a = small_rhs_plane(n, q, phased, reversed);
                // Connect the extra unit pairs. They have a unique matching
                // and leave Pf and this cofactor unchanged.
                for i in (5..n - 1).step_by(2) {
                    let i = if reversed { n - 2 - i } else { i };
                    a[i + (i + 1) * n] = T::one();
                    a[i + 1 + i * n] = -T::one();
                }
                a
            })
            .collect();
        let tol = 16. * f64::EPSILON;
        for backend in [Backend::CpuPfapack, Backend::TenferroNative] {
            let out = pfaffian_inverse_batched(&backend, &planes, n, offsets.len(), 1).unwrap();
            for (q, r) in offsets.into_iter().enumerate() {
                let tag = (backend, n, r, phased, reversed);
                assert_eq!(out.status[q], PlaneStatus::Ok, "{tag:?}");
                let pf = T::from_pair(2_f64.powi(525), 0.);
                assert!((out.pf[q] - pf).modulus() <= tol * pf.modulus(), "{tag:?}");
                let b = &out.inv[q * n * n..][..n * n];
                let a = &planes[q * n * n..][..n * n];
                check_small_rhs_inverse(a, T::as_f64_lanes(b), n, r, phased, reversed);
            }
        }
    }
    for n in [6, 64, 128] {
        for reversed in [false, true] {
            check::<f64>(n, false, reversed);
            check::<Complex64>(n, false, reversed);
            check::<Complex64>(n, true, reversed);
        }
    }
}
