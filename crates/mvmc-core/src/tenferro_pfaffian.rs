//! The batched measurement Pfaffian stage (issues #613, #775).
//!
//! tenferro 0.13 has no skew-symmetric factorization or Pfaffian operation
//! (tensor4all/colmat-rs#389), so [`TenferroPfaffian`] runs the pure-Rust PfaPack kernel of C
//! `CalculateMAll` ([`pfapack_pfaffian_in_place`], `dsktf2`/`utu2pfa_real`/`utu2inv_real`) on
//! the caller's planes in place. It is the only [`PfaffianStages`] implementation, selected by
//! `MVMC_RS_MEASURE_PF_BACKEND=tenferro`.
//!
//! # Contract
//!
//! The input is a compact column-major `[n, n, NQP, B]` batch of real skew-symmetric planes
//! (`n` even and at least 2; like PfaPack, only the strict upper triangle is read). For each
//! plane the stage returns the Pfaffian, the true inverse `X^-1` (mVMC's stored `invM` is its
//! negation) and a [`PlaneOutcome`]. Inverse planes whose outcome is not `Ok` are
//! zero-filled; a zero-pivot plane reports `pf = 0`. Each plane keeps the scalar C operation
//! order; independent planes are distributed over the bounded inner Rayon pool.
//!
//! There is no silent fallback: unsupported shapes are typed errors.

use pfapack::{dsktf2, utu2inv_real, utu2pfa_real, PivotIndex1Based, SqMat};

use crate::stage_backend::{PfBatch, PfInvBatch, PfaffianStages, PlaneOutcome, StageError};

/// Zero-fill the inverse of every failed plane.
fn zero_failed_planes(outcome: &[PlaneOutcome], inv: &mut [f64], n: usize) {
    let nn = n * n;
    for (p, outcome) in outcome.iter().enumerate() {
        if *outcome != PlaneOutcome::Ok {
            inv[p * nn..(p + 1) * nn].fill(0.0);
        }
    }
}

fn stage_error(error: impl std::fmt::Display) -> StageError {
    StageError::Failed(format!("tenferro Pfaffian: {error}"))
}

/// Counters of one [`TenferroPfaffian`] stage.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TenferroPfaffianStats {
    /// Batched stage calls with at least one plane.
    pub calls: u64,
    /// Planes evaluated by those calls.
    pub planes: u64,
}

/// [`PfaffianStages`] behind `MVMC_RS_MEASURE_PF_BACKEND=tenferro`, with the contract of the
/// module docs.
///
/// The stage runs the operation's CPU kernel directly on the caller's planes (issue #753): no
/// program is compiled or prepared per `(n, planes)` shape, no default input leaf is kept, and
/// the in-place batch writes each inverse over its input plane without a copy. tenferro 0.13
/// has no Pfaffian, so the former extension program added only compile cost and copies around
/// the same PfaPack sequence; #775 removed it. This is the only
/// Pfaffian stage (issue #775): the measurement, the CPU reference backend of the validation
/// harness and the batched engines' oracle all use it.
#[derive(Debug, Default)]
pub struct TenferroPfaffian {
    stats: TenferroPfaffianStats,
}

impl TenferroPfaffian {
    /// Counters since construction.
    pub fn stats(&self) -> TenferroPfaffianStats {
        self.stats
    }

    fn validate(len: usize, n: usize, planes: usize) -> Result<(), StageError> {
        let expected = n
            .checked_mul(n)
            .and_then(|nn| nn.checked_mul(planes))
            .ok_or_else(|| stage_error("n*n*planes overflows"))?;
        if len != expected {
            return Err(stage_error(format!(
                "buffer length {len} != n*n*planes = {expected}"
            )));
        }
        if n < 2 || !n.is_multiple_of(2) {
            return Err(StageError::Unsupported(format!(
                "tenferro Pfaffian needs an even matrix side >= 2, got {n}"
            )));
        }
        Ok(())
    }
}

impl PfaffianStages for TenferroPfaffian {
    fn label(&self) -> String {
        "tenferro-cpu".to_string()
    }

    fn provider(&self) -> String {
        "pfapack dsktf2/utu2pfa_real/utu2inv_real in place (C order)".to_string()
    }

    fn pfaffian_inverse_batch(
        &mut self,
        x: &[f64],
        n: usize,
        planes: usize,
    ) -> Result<PfInvBatch, StageError> {
        Self::validate(x.len(), n, planes)?;
        let mut inv = x.to_vec();
        let out = self
            .pfaffian_inverse_batch_in_place(&mut inv, n, planes)?
            .expect("the tenferro Pfaffian stage implements the in-place batch");
        Ok(PfInvBatch {
            pf: out.pf,
            inv,
            outcome: out.outcome,
        })
    }

    fn pfaffian_inverse_batch_in_place(
        &mut self,
        x: &mut [f64],
        n: usize,
        planes: usize,
    ) -> Result<Option<PfBatch>, StageError> {
        Self::validate(x.len(), n, planes)?;
        if planes == 0 {
            return Ok(Some(PfBatch {
                pf: Vec::new(),
                outcome: Vec::new(),
            }));
        }
        let out = pfapack_pfaffian_in_place(x, n, planes)?;
        // The operation contract zero-fills every failed plane (the kernel keeps the computed
        // inverse of a non-finite plane; the measurement discards every failed plane).
        zero_failed_planes(&out.outcome, x, n);
        self.stats.calls += 1;
        self.stats.planes += planes as u64;
        Ok(Some(out))
    }
}

type PlaneScratch = (Vec<PivotIndex1Based>, Vec<f64>, Vec<f64>);
thread_local! {
    // Each worker retains only its pivots and inversion scratch. dsktf2 resets
    // pivots and utu2inv resets its full workspace before reading it, so failed
    // planes and changes of matrix size cannot supply numerical input later.
    static PLANE_SCRATCH: std::cell::RefCell<PlaneScratch> = const {
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()))
    };
}

/// The per-plane PfaPack sequence of C `CalculateMAll` (`dsktf2`, `utu2pfa_real`, `utu2inv_real`) over
/// `planes` column-major `n x n` planes, each replaced by its true inverse `X^-1`. A zero-pivot
/// plane is zero-filled with `pf = 0`; a non-finite Pfaffian keeps the computed inverse.
/// Independent planes are distributed over the bounded inner Rayon pool (#586); every plane
/// keeps the scalar C operation order, so the results do not depend on the thread count.
pub(crate) fn pfapack_pfaffian_in_place(
    x: &mut [f64],
    n: usize,
    planes: usize,
) -> Result<PfBatch, StageError> {
    if x.len() != n * n * planes {
        return Err(StageError::Failed(format!(
            "buffer length {} != n*n*planes = {}",
            x.len(),
            n * n * planes
        )));
    }
    let plane_len = n * n.max(1);
    assert_ne!(plane_len, 0, "chunk size must be non-zero");
    // Each plane has its own factorization, inverse and status. Keep the
    // scalar PfaPack sequence, but distribute independent planes across the
    // same bounded inner pool used by calc_m_all (#586). The disjoint output
    // windows retain input order, including failed/non-finite planes.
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
            PLANE_SCRATCH.with_borrow_mut(|(pivots, vt, work)| {
                pivots.resize(n, PivotIndex1Based(0));
                let result = {
                    let mut view = SqMat::new(&mut *a, n);
                    dsktf2(&mut view, pivots).map(|_| utu2pfa_real(&view, pivots))
                };
                match result {
                    Err(info) => {
                        a.fill(0.0);
                        *result_slot = (0.0, PlaneOutcome::ZeroPivot { row: info });
                    }
                    Ok(value) => {
                        // Worker-local scratch is reused across batches.
                        // utu2inv resets its full matrix workspace;
                        // failed/non-finite planes cannot leak into the next one.
                        vt.resize(n.saturating_sub(1), 0.0);
                        work.resize(n * n, 0.0);
                        {
                            let mut view = SqMat::new(&mut *a, n);
                            let mut m_work = SqMat::new(work, n);
                            utu2inv_real(&mut view, pivots, vt, &mut m_work);
                        }
                        // `a` now holds X^-1 (X * invM = I) for the matrix as given
                        *result_slot = (
                            value,
                            if value.is_finite() {
                                PlaneOutcome::Ok
                            } else {
                                PlaneOutcome::NonFinite
                            },
                        );
                    }
                }
            })
        },
    );
    let (pf, outcome) = results.into_iter().unzip();
    Ok(PfBatch { pf, outcome })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C `CalculateMAll` PfaPack sequence, one plane at a time on the calling thread: the
    /// test reference of the batched, Rayon-distributed stage. Returns the Pfaffians, the
    /// true inverses (`X^-1`) and the plane outcomes.
    fn reference(x: &[f64], n: usize, planes: usize) -> PfInvBatch {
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
        PfInvBatch { pf, inv, outcome }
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

    /// Bound of one compared value: the stage runs the C-order PfaPack sequence
    /// itself (same scalar operation order), so no roundoff difference is expected; allow two
    /// ulps of the plane's largest reference magnitude so the check does not rely on bitwise
    /// equality of computed floating-point values (#190).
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
    fn tenferro_pfaffian_matches_the_serial_pfapack_reference() {
        let mut stage = TenferroPfaffian::default();
        for (n, planes) in [(2, 1), (4, 3), (8, 5), (16, 2), (30, 4), (64, 3)] {
            let x = skew_planes(n, planes, (n * 31 + planes) as u64);
            let want = reference(&x, n, planes);
            let got = stage.pfaffian_inverse_batch(&x, n, planes).unwrap();
            assert_eq!(got.outcome, want.outcome, "n={n}");
            assert!(got.outcome.iter().all(|o| *o == PlaneOutcome::Ok));
            assert_close(&format!("pf n={n}"), &got.pf, &want.pf);
            for p in 0..planes {
                let r = p * n * n..(p + 1) * n * n;
                assert_close(
                    &format!("inv n={n} p={p}"),
                    &got.inv[r.clone()],
                    &want.inv[r],
                );
            }
        }
    }

    #[test]
    fn in_place_batch_matches_the_copying_batch_and_counts_planes() {
        let mut stage = TenferroPfaffian::default();
        let x = skew_planes(6, 2, 7);
        let want = stage.pfaffian_inverse_batch(&x, 6, 2).unwrap();
        let mut planes = x.clone();
        let got = stage
            .pfaffian_inverse_batch_in_place(&mut planes, 6, 2)
            .unwrap()
            .expect("in-place batch is implemented");
        // Same kernel on the same input: identical by construction, compared with the
        // C-order bound anyway.
        assert_eq!(got.outcome, want.outcome);
        assert_close("in-place pf", &got.pf, &want.pf);
        assert_close("in-place inv", &planes, &want.inv);
        stage.pfaffian_inverse_batch(&x[..36], 6, 1).unwrap();
        let stats = stage.stats();
        assert_eq!(stats.calls, 3);
        assert_eq!(stats.planes, 5);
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
        let want = reference(&x, n, 3);
        let got = TenferroPfaffian::default()
            .pfaffian_inverse_batch(&x, n, 3)
            .unwrap();
        assert_eq!(got.outcome, want.outcome);
        assert_eq!(got.outcome[0], PlaneOutcome::Ok);
        assert!(matches!(got.outcome[1], PlaneOutcome::ZeroPivot { .. }));
        assert_eq!(got.outcome[2], PlaneOutcome::NonFinite);
        assert_eq!(got.pf[1], 0.0);
        // Failed planes are zero-filled by the operation contract.
        assert!(got.inv[n * n..].iter().all(|&v| v == 0.0));
        assert_close("pf ok", &got.pf[..1], &want.pf[..1]);
        assert_close("inv ok", &got.inv[..n * n], &want.inv[..n * n]);
    }

    #[test]
    fn invalid_shapes_are_typed_errors_and_empty_batches_succeed() {
        let mut stage = TenferroPfaffian::default();
        assert!(matches!(
            stage.pfaffian_inverse_batch(&[0.0; 9], 3, 1),
            Err(StageError::Unsupported(_))
        ));
        assert!(matches!(
            stage.pfaffian_inverse_batch(&[0.0; 15], 4, 1),
            Err(StageError::Failed(_))
        ));
        let empty = stage.pfaffian_inverse_batch(&[], 4, 0).unwrap();
        assert!(empty.pf.is_empty() && empty.inv.is_empty() && empty.outcome.is_empty());
        assert_eq!(stage.stats().calls, 0);
    }
}
