//! Finite cofactors and exact inverse zeros in direct and scaled solves.
//! The 10x10 block case is the C reproducer in tmisawa/Julia-mVMC#150.
//! Removing the two isolated unit pairs leaves a connected six-site test.
use mvmc_core::batched_pfaffian::{pfaffian_inverse_in_place, PlaneOutcome};
use mvmc_core::{
    calc_m_all_complex, calc_m_all_fsz_complex, calc_m_all_fsz_real, calc_m_all_real,
    CalcMAllError, SlaterMatrixData, ThreadedPfaPackWorkspace,
};
use num_complex::Complex64 as C;

struct Example {
    n: usize,
    a: Vec<f64>,
    inverse: Vec<f64>,
}

impl Example {
    fn new(n: usize, h: f64, connected: bool) -> Self {
        fn put(a: &mut [f64], n: usize, i: usize, j: usize, v: f64) {
            a[i + n * j] = v;
            a[j + n * i] = -v;
        }
        let mut a = vec![0.; n * n];
        let mut inverse = a.clone();
        let k = if connected { 2 } else { 6 };
        let (l, u, v) = (k + 1, k + 2, k + 3);
        for i in (0..n).step_by(2) {
            put(&mut a, n, i, i + 1, 1.);
            put(&mut inverse, n, i, i + 1, -1.);
        }
        // The full upper update requires h + 2*(h/4), but the unique
        // perfect matching has product 2*1*4 = 8. Expanding the minors
        // gives the following non-unit entries of A⁻¹.
        for (i, j, x) in [(0, 1, 2.), (u, v, 4.), (0, v, 2.), (k, u, h), (0, k, h)] {
            put(&mut a, n, i, j, x);
        }
        for (i, j, x) in [
            (0, 1, -0.5),
            (1, l, 0.75 * h),
            (1, u, -0.25),
            (l, v, 0.25 * h),
            (u, v, -0.25),
        ] {
            put(&mut inverse, n, i, j, x);
        }
        if connected {
            // Append an even unit chain. Its inverse repeats -1 in the
            // even-to-odd upper entries. The link at (5,6) repeats the
            // sixth inverse column in each new odd column.
            for i in (5..n - 1).step_by(2) {
                put(&mut a, n, i, i + 1, 1.);
            }
            for j in (7..n).step_by(2) {
                for i in (6..j).step_by(2) {
                    put(&mut inverse, n, i, j, -1.);
                }
                put(&mut inverse, n, l, j, h * 0.25);
                put(&mut inverse, n, u, j, -0.25);
            }
        }
        Self { n, a, inverse }
    }

    // Row 1 has only one neighbor, so rescaling it changes just A01,
    // the Pfaffian and the corresponding inverse row and column.
    fn with_first(mut self, x: f64) -> Self {
        self.a[self.n] = x;
        self.a[1] = -x;
        for j in 0..self.n {
            self.inverse[1 + j * self.n] *= 2. / x;
            self.inverse[j + self.n] = -self.inverse[1 + j * self.n];
        }
        self
    }

    fn load(&self, m: &mut SlaterMatrixData, qp: usize, phase: C) {
        // M[i,j] = -Slater[j,i]. Poison the opposite half and diagonal.
        let n = self.n;
        for j in 0..n {
            for i in 0..n {
                let x = if i < j { self.a[i + j * n] } else { f64::NAN };
                let z = if i == 0 { phase * x } else { C::from(x) };
                m.slater_elm_real.set(qp, j, i, -x);
                m.slater_elm.set(qp, j, i, -z);
            }
        }
    }

    fn check(&self, phase: C, pf: C, inv: impl Fn(usize, usize) -> C) {
        let n = self.n;
        // All coefficients are dyadic. The full factorization includes
        // a subnormal reciprocal and a short sequence of cancellations.
        // Allow 32 roundoffs on each entry's scale, never on the scale
        // of an unrelated large cofactor.
        let tol = 32. * f64::EPSILON;
        let expected = phase * (4. * self.a[n]);
        assert!(
            (pf - expected).norm() <= tol * expected.norm(),
            "n={n} pf={pf}"
        );
        for i in 0..n {
            let nonzero: Vec<_> = (0..n).filter(|&k| self.a[i + k * n] != 0.).collect();
            for j in 0..n {
                // Changing the first row and column by i multiplies
                // Pf by i and the first inverse row/column by -i.
                let factor = if i == 0 || j == 0 {
                    phase.conj()
                } else {
                    C::ONE
                };
                let want = factor * self.inverse[i + j * n];
                let actual = inv(i, j);
                assert!(
                    (actual - want).norm() <= tol * want.norm().max(f64::MIN_POSITIVE),
                    "n={n} ({i},{j}) got {actual}, expected {want}"
                );
                // Scale before the products. A single term can overflow
                // in the unscaled cancellation at (0,l). Each row has
                // at most three terms, so scale by the largest local one.
                let mut sum = C::ZERO;
                let mut scale = 1. / 16_f64;
                for &k in &nonzero {
                    let f = if i == 0 || k == 0 { phase } else { C::ONE };
                    let term = (self.a[i + k * n] / 16.) * f * inv(k, j);
                    sum += term;
                    scale = scale.max(term.norm());
                }
                let residual = (sum - f64::from(i == j) / 16.).norm();
                assert!(
                    residual <= 4. * tol * scale,
                    "n={n} ({i},{j}) residual={residual}"
                );
            }
        }
    }

    fn exercise(&self) {
        let n = self.n;
        let ne = n / 2;
        let sites: Vec<_> = (0..n).map(|i| (i % ne) as i64).collect();
        let spins: Vec<_> = (0..n).map(|i| (i / ne) as i64).collect();
        let pool = ThreadedPfaPackWorkspace::new(n, 1);
        let mut m = SlaterMatrixData::zeros(1, ne, ne, false);
        let accepted = |result: Result<(), CalcMAllError>| {
            if (4. * self.a[n]).is_finite() {
                result.unwrap();
                true
            } else {
                assert!(
                    matches!(
                        result,
                        Err(CalcMAllError::ZeroPivot { .. }
                            | CalcMAllError::NonFinitePfaffian { .. })
                    ),
                    "n={n} A01={} status={result:?}",
                    self.a[n]
                );
                false
            }
        };
        self.load(&mut m, 0, C::ONE);
        if accepted(calc_m_all_real(
            &sites,
            &m.slater_elm_real,
            &mut m.inv_m_real,
            &mut m.pf_m_real,
            0,
            1,
            ne,
            ne,
            &pool,
        )) {
            self.check(C::ONE, m.pf_m_real[0].into(), |i, j| {
                (-m.inv_m_real.get(0, i, j)).into()
            });
        }
        if accepted(calc_m_all_fsz_real(
            &sites, &spins, &mut m, 0, 1, ne, ne, &pool,
        )) {
            self.check(C::ONE, m.pf_m_real[0].into(), |i, j| {
                (-m.inv_m_real.get(0, i, j)).into()
            });
            self.check(C::ONE, m.pf_m[0], |i, j| -m.inv_m.get(0, i, j));
        }
        self.load(&mut m, 0, C::I);
        if accepted(calc_m_all_complex(
            &sites,
            &m.slater_elm,
            &mut m.inv_m,
            &mut m.pf_m,
            0,
            1,
            ne,
            ne,
            &pool,
        )) {
            self.check(C::I, m.pf_m[0], |i, j| -m.inv_m.get(0, i, j));
        }
        if accepted(calc_m_all_fsz_complex(
            &sites,
            &spins,
            &m.slater_elm,
            &mut m.inv_m,
            &mut m.pf_m,
            0,
            1,
            ne,
            ne,
            &pool,
        )) {
            self.check(C::I, m.pf_m[0], |i, j| -m.inv_m.get(0, i, j));
        }
    }

    fn upper(&self) -> Vec<f64> {
        let mut a = self.a.clone();
        for (j, col) in a.chunks_exact_mut(self.n).enumerate() {
            col[j..].fill(f64::NAN);
        }
        a
    }
}

#[test]
fn sampler_and_fsz_recover_the_full_update_across_provider_boundaries() {
    for n in [6, 10, 62, 64, 126, 128, 130] {
        for h in [1., 2f64.powi(1023), 1.5 * 2f64.powi(1023)] {
            Example::new(n, h, true).exercise();
            if n >= 10 {
                Example::new(n, h, false).exercise();
            }
        }
    }
}

#[test]
fn singleton_rows_force_zeros_on_both_sides_of_direct_inverses() {
    // tmisawa/Julia-mVMC#152. At e=64 and 512 an unconstrained solve
    // returned B05 = -2^-55 but B50 = 0. Row 1 has only column 0, so
    // (AB)15 = -A01 * B05 can have a relative residual of one.
    for (n, connected) in [
        (6, true),
        (10, false),
        (64, true),
        (128, true),
        (130, false),
    ] {
        let examples = [1, 64, 512, 1022].map(|e| {
            let edge = 2f64.powi(e);
            Example::new(n, 1.5 * edge, connected).with_first(f64::from_bits(edge.to_bits() - 16))
        });
        let mut batch = examples[0].upper();
        batch.extend(vec![0.; n * n]);
        batch.extend(examples[1].upper());
        let mut invalid = examples[2].upper();
        invalid[n] = f64::INFINITY;
        batch.extend(invalid);
        batch.extend(examples[2].upper());
        batch.extend(examples[3].upper());
        let out = pfaffian_inverse_in_place(&mut batch, n, 6);
        assert!(matches!(out.outcome[1], PlaneOutcome::ZeroPivot { .. }));
        assert_ne!(out.outcome[3], PlaneOutcome::Ok);
        for p in [1, 3] {
            assert!(batch[p * n * n..(p + 1) * n * n].iter().all(|&x| x == 0.));
        }
        for (p, input) in [0, 2, 4, 5].into_iter().zip(&examples) {
            assert_eq!(out.outcome[p], PlaneOutcome::Ok, "n={n} plane={p}");
            input.check(C::ONE, out.pf[p].into(), |i, j| {
                batch[p * n * n + i + j * n].into()
            });
            input.exercise();
        }
    }
}

#[test]
fn failed_real_shadow_keeps_recovered_complex_planes_private_and_reusable() {
    let large = Example::new(6, 1.5 * 2f64.powi(1023), true);
    let sites = [0, 1, 2, 0, 1, 2];
    let spins = [0, 0, 0, 1, 1, 1];
    let pool = ThreadedPfaPackWorkspace::new(6, 1);
    let mut m = SlaterMatrixData::zeros(12, 3, 3, false);
    let run = |m: &mut SlaterMatrixData| calc_m_all_fsz_real(&sites, &spins, m, 1, 11, 3, 3, &pool);
    let pad = C::new(19., -7.);
    m.pf_m.fill(pad);
    m.pf_m_real.fill(pad.re);
    m.inv_m.as_mut_slice().fill(pad);
    m.inv_m_real.as_mut_slice().fill(pad.re);
    for qp in 1..11 {
        large.load(&mut m, qp, C::ONE);
    }
    // Every complex plane recovers. The real projection drops row 0 on QP 8.
    large.load(&mut m, 8, C::I);
    assert!(matches!(
        run(&mut m),
        Err(CalcMAllError::ZeroPivot { qp: 8, .. })
    ));
    assert!(m.pf_m.iter().all(|&p| p == pad));
    assert!(m.pf_m_real.iter().all(|&p| p == pad.re));
    assert!(m.inv_m.as_slice().iter().all(|&p| p == pad));
    assert!(m.inv_m_real.as_slice().iter().all(|&p| p == pad.re));
    large.load(&mut m, 8, C::ONE);
    for _ in 0..2 {
        run(&mut m).unwrap();
        for qp in 1..11 {
            large.check(C::ONE, m.pf_m[qp], |i, j| -m.inv_m.get(qp, i, j));
            large.check(C::ONE, m.pf_m_real[qp].into(), |i, j| {
                (-m.inv_m_real.get(qp, i, j)).into()
            });
            assert_eq!(m.inv_m.pad_slot(qp), pad);
            assert_eq!(m.inv_m_real.pad_slot(qp), pad.re);
        }
    }
}

#[test]
fn distinguish_signed_max_from_overflow_of_the_unique_matching() {
    // The same exact product 4*x may round several ULPs below 2^1024 in
    // the combined provider, or in the upper solve with h = 2^1023.
    let x = 2f64.powi(1022);
    for (n, connected) in [
        (6, true),
        (10, false),
        (64, true),
        (128, true),
        (130, false),
    ] {
        for sign in [1., -1.] {
            for h in [
                0.75 * 2f64.powi(1023),
                2f64.powi(1023),
                1.5 * 2f64.powi(1023),
            ] {
                // One and two ULPs below x the complex factors can be
                // finite but their product infinite. At 6 and 16 ULPs,
                // an error of 2^-55 in B05 makes (AB)15 about 2^967.
                // At h = 0.75·2^1023 this also affects direct real
                // solves. Rows 3 and 1 force B24 and B05 to zero.
                for ulps in [0, 1, 2, 6, 16] {
                    let first = f64::from_bits(x.to_bits() - ulps);
                    let a = Example::new(n, h, connected).with_first(sign * first);
                    a.exercise();
                    let mut batch = a.upper();
                    let out = pfaffian_inverse_in_place(&mut batch, n, 1);
                    if first < x {
                        assert_eq!(out.outcome[0], PlaneOutcome::Ok);
                        a.check(C::ONE, out.pf[0].into(), |i, j| batch[i + j * n].into());
                    } else {
                        assert_ne!(out.outcome[0], PlaneOutcome::Ok);
                        assert!(batch.iter().all(|&x| x == 0.));
                    }
                }
            }
        }
    }
}

#[test]
fn batch_recovery_preserves_other_planes_and_rejects_unrepresentable_outputs() {
    for n in [10, 64, 128, 130] {
        let large = Example::new(n, 1.5 * 2f64.powi(1023), false);
        let ordinary = Example::new(n, 1., true);
        let mut batch = large.upper();
        // Setting A01 to zero makes the matrix singular. At 1, the
        // inverse cofactor at (1,7) doubles and no longer fits. At
        // 1.5·2^1022, the restored Pfaffian would be 1.5·2^1024.
        for x in [0., 1., 1.5 * 2f64.powi(1022), f64::INFINITY] {
            let mut a = large.upper();
            a[n] = x;
            batch.extend(a);
        }
        batch.extend(ordinary.upper());
        let out = pfaffian_inverse_in_place(&mut batch, n, 6);
        for (p, input) in [(0, &large), (5, &ordinary)] {
            assert_eq!(out.outcome[p], PlaneOutcome::Ok, "n={n} plane={p}");
            input.check(C::ONE, out.pf[p].into(), |i, j| {
                batch[p * n * n + i + j * n].into()
            });
        }
        for p in 1..5 {
            assert_ne!(out.outcome[p], PlaneOutcome::Ok, "n={n} plane={p}");
            assert!(batch[p * n * n..(p + 1) * n * n].iter().all(|&x| x == 0.));
        }
    }
}
