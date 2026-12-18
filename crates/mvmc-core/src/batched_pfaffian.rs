//! Batched Pfaffian and inverse of the real, non-FSZ measurement (issues #613, #785).
//!
//! Each worker shares the sampler’s provider selection, including the colmat
//! dispatch at n >= 128 and C-order recovery on provider failure (#1048).
//! The bounded inner Rayon pool distributes independent planes in input order.

use crate::pfaffian::{rebuild_real, RealRebuildError};
use crate::state::{PfaPackMode, PfaPackWorkspace};

/// Outcome of one plane (pfapack semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneOutcome {
    /// Factorization succeeded and the Pfaffian is finite.
    Ok,
    /// `dsktf2` found an exactly zero pivot column (1-based row of pfapack's `INFO`).
    ZeroPivot {
        /// 1-based row.
        row: usize,
    },
    /// The Pfaffian or a recovered inverse entry is not finite.
    NonFinite,
}

/// Pfaffian and outcome of each plane, in input order.
#[derive(Debug, Clone, PartialEq)]
pub struct PfBatch {
    /// Pfaffian per plane.
    pub pf: Vec<f64>,
    /// Outcome per plane.
    pub outcome: Vec<PlaneOutcome>,
}

thread_local! {
    static PLANE_SCRATCH: std::cell::RefCell<PfaPackWorkspace> =
        std::cell::RefCell::new(PfaPackWorkspace::new(2, PfaPackMode::RealOnly));
}

/// Replace each of the `planes` column-major `n x n` skew-symmetric planes in `x` by its true
/// inverse `X^-1` (mVMC's stored `invM` is its negation) and return the Pfaffians and outcomes.
/// `n` is even and at least 2; like PfaPack, only the strict upper triangle is read. A plane
/// whose outcome is not `Ok` is zero-filled; a zero-pivot plane reports `pf = 0`.
///
/// # Panics
///
/// When `n` is odd or zero, or `x.len() != n * n * planes`.
pub fn pfaffian_inverse_in_place(x: &mut [f64], n: usize, planes: usize) -> PfBatch {
    assert!(
        n >= 2 && n.is_multiple_of(2),
        "matrix side {n} is not even and >= 2"
    );
    assert_eq!(x.len(), n * n * planes, "buffer length");
    let plane_len = n * n;
    let mut results = vec![(0.0, PlaneOutcome::Ok); planes];
    crate::threading::qp_update(
        &mut results,
        x,
        plane_len,
        plane_len,
        0,
        planes,
        crate::pfaffian::pfaffian_qp_cost_ns(n),
        || (),
        |_, _, result_slot, a| {
            PLANE_SCRATCH.with_borrow_mut(|ws| {
                *result_slot = match rebuild_real::<false>(a, n, ws) {
                    Ok(value) => (value, PlaneOutcome::Ok),
                    Err(RealRebuildError::ZeroPivot(row)) => {
                        a.fill(0.0);
                        (0.0, PlaneOutcome::ZeroPivot { row })
                    }
                    Err(RealRebuildError::NonFinite(value)) => {
                        a.fill(0.0);
                        (value, PlaneOutcome::NonFinite)
                    }
                };
            })
        },
    );
    let (pf, outcome) = results.into_iter().unzip();
    PfBatch { pf, outcome }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pfapack::{dsktf2, utu2inv_real, utu2pfa_real, PivotIndex1Based, SqMat};

    /// The C `CalculateMAll` PfaPack sequence, one plane at a time on the calling thread: the
    /// test reference of the batched, Rayon-distributed stage. Returns the Pfaffians, the
    /// plane outcomes and the true inverses (`X^-1`).
    fn reference(x: &[f64], n: usize, planes: usize) -> (PfBatch, Vec<f64>) {
        let mut inv = x.to_vec();
        let mut pf = Vec::new();
        let mut outcome = Vec::new();
        for a in inv.chunks_mut(n * n).take(planes) {
            let mut pivots = vec![PivotIndex1Based(0); n];
            let factored = {
                let mut view = SqMat::new(&mut *a, n);
                dsktf2(&mut view, &mut pivots).map(|_| utu2pfa_real(&view, &pivots))
            };
            match factored {
                Err(row) => {
                    a.fill(0.0);
                    pf.push(0.0);
                    outcome.push(PlaneOutcome::ZeroPivot { row });
                }
                Ok(value) => {
                    let mut vt = vec![0.0; n - 1];
                    let mut work = vec![0.0; n * n];
                    let mut view = SqMat::new(&mut *a, n);
                    let mut m_work = SqMat::new(&mut work, n);
                    utu2inv_real(&mut view, &pivots, &mut vt, &mut m_work);
                    pf.push(value);
                    outcome.push(if value.is_finite() {
                        PlaneOutcome::Ok
                    } else {
                        PlaneOutcome::NonFinite
                    });
                }
            }
        }
        (PfBatch { pf, outcome }, inv)
    }

    /// Deterministic skew-symmetric planes from a 64-bit LCG (values in `[-1, 1)`).
    fn skew_planes(n: usize, planes: usize, seed: u64) -> Vec<f64> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut x = vec![0.0; n * n * planes];
        for p in 0..planes {
            let a = &mut x[p * n * n..(p + 1) * n * n];
            for j in 0..n {
                for i in 0..j {
                    let v = next();
                    a[i + j * n] = v;
                    a[j + i * n] = -v;
                }
            }
        }
        x
    }

    /// Small planes use the C-order PfaPack sequence. The large analytic
    /// examples use powers of two, with exact products and reciprocals.
    /// Allow two epsilons at the largest reference magnitude (#190).
    fn assert_close(label: &str, got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{label}: length");
        let scale = want
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let bound = 2.0 * f64::EPSILON * scale;
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= bound,
                "{label}[{k}]: {g} vs {w} (bound {bound:e})"
            );
        }
    }

    #[test]
    fn batch_matches_the_serial_pfapack_reference() {
        for (n, planes) in [(2, 1), (4, 3), (8, 5), (16, 2), (30, 4), (64, 3)] {
            let mut x = skew_planes(n, planes, (n * 31 + planes) as u64);
            let (want, want_inv) = reference(&x, n, planes);
            let got = pfaffian_inverse_in_place(&mut x, n, planes);
            assert_eq!(got.outcome, want.outcome, "n={n}");
            assert!(got.outcome.iter().all(|o| *o == PlaneOutcome::Ok));
            assert_close(&format!("pf n={n}"), &got.pf, &want.pf);
            for (p, (got, want)) in x.chunks(n * n).zip(want_inv.chunks(n * n)).enumerate() {
                assert_close(&format!("inv n={n} p={p}"), got, want);
            }
        }
    }

    #[test]
    fn singular_and_non_finite_planes_report_the_c_order_status() {
        let n = 4;
        let mut x = skew_planes(n, 3, 11);
        // Plane 1: exactly zero (pfapack reports the first zero pivot column).
        x[n * n..2 * n * n].fill(0.0);
        // Plane 2: overflowing entries give a non-finite Pfaffian.
        for v in &mut x[2 * n * n..] {
            *v *= 1e300;
        }
        let (want, want_inv) = reference(&x, n, 3);
        let got = pfaffian_inverse_in_place(&mut x, n, 3);
        assert_eq!(got.outcome, want.outcome);
        assert_eq!(got.outcome[0], PlaneOutcome::Ok);
        assert!(matches!(got.outcome[1], PlaneOutcome::ZeroPivot { .. }));
        assert_eq!(got.outcome[2], PlaneOutcome::NonFinite);
        assert_eq!(got.pf[1], 0.0);
        assert!(
            x[n * n..].iter().all(|&v| v == 0.0),
            "failed planes are zero-filled"
        );
        assert_close("pf ok", &got.pf[..1], &want.pf[..1]);
        assert_close("inv ok", &x[..n * n], &want_inv[..n * n]);
    }

    /// `Pf([[0, a], [-a, 0]]) = a` with inverse `[[0, -1/a], [1/a, 0]]` (column-major).
    #[test]
    fn analytic_two_by_two_plane() {
        let mut x = [0.0, -1.5, 1.5, 0.0];
        let got = pfaffian_inverse_in_place(&mut x, 2, 1);
        assert_close("pf", &got.pf, &[1.5]);
        assert_close("inv", &x, &[0.0, 1.0 / 1.5, -1.0 / 1.5, 0.0]);
    }

    #[test]
    fn large_batch_preserves_upper_authority_inverse_sign_and_c_failure_status() {
        // Both parities of n/2 must return the Pfaffian of the same skew completion.
        // Use 2x2 blocks with exactly representable Pfaffians and reciprocals.
        for n in [128, 130] {
            let nn = n * n;
            let mut x = vec![0.0; 4 * nn];
            let mut expected = vec![0.0; 4 * nn];
            for (plane, scale) in [(0, -2.0), (3, 0.5)] {
                let offset = plane * nn;
                for j in 0..n {
                    x[offset + j * n + j..offset + (j + 1) * n].fill(f64::NAN);
                }
                for i in (0..n).step_by(2) {
                    let v = if i == 0 { scale } else { 1.0 };
                    let upper = offset + i + (i + 1) * n;
                    x[upper] = v;
                    expected[upper] = -1.0 / v;
                    expected[offset + i + 1 + i * n] = 1.0 / v;
                }
            }
            // Plane 1 is zero. Its C INFO is n-1, unlike colmat's zero-based
            // column. Plane 2 has no finite Pfaffian. Both must be zero-filled.
            x[2 * nn..3 * nn].fill(f64::NAN);
            let got = pfaffian_inverse_in_place(&mut x, n, 4);
            assert_eq!(
                got.outcome,
                [
                    PlaneOutcome::Ok,
                    PlaneOutcome::ZeroPivot { row: n - 1 },
                    PlaneOutcome::NonFinite,
                    PlaneOutcome::Ok,
                ]
            );
            assert_close("block Pfaffian", &got.pf[..2], &[-2.0, 0.0]);
            assert!(!got.pf[2].is_finite());
            assert_close("Pfaffian after failure", &got.pf[3..], &[0.5]);
            assert_close("true block inverse", &x, &expected);
            assert!(x[nn..3 * nn].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn large_batch_recovers_a_finite_inverse_on_pfaffian_product_underflow() {
        // Each 2x2 block has Pfaffian 2^-20. The product 2^-1280 rounds
        // to zero, but the true inverse has finite off-diagonals ±2^20.
        // colmat reports NumericalFailure, so the C-order rebuild must run.
        let n = 128;
        let mut x = vec![0.0; n * n];
        let mut expected = vec![0.0; n * n];
        for i in (0..n).step_by(2) {
            x[i + (i + 1) * n] = 2.0_f64.powi(-20);
            expected[i + (i + 1) * n] = -2.0_f64.powi(20);
            expected[i + 1 + i * n] = 2.0_f64.powi(20);
        }
        let got = pfaffian_inverse_in_place(&mut x, n, 1);
        assert_eq!(got.outcome, [PlaneOutcome::Ok]);
        assert_close("underflowed Pfaffian", &got.pf, &[0.0]);
        assert_close("recovered inverse", &x, &expected);
    }

    #[test]
    fn an_empty_batch_is_a_no_op() {
        let got = pfaffian_inverse_in_place(&mut [], 4, 0);
        assert!(got.pf.is_empty() && got.outcome.is_empty());
    }

    #[test]
    #[should_panic(expected = "not even")]
    fn odd_sides_are_rejected() {
        pfaffian_inverse_in_place(&mut [0.0; 9], 3, 1);
    }
}
