//! The tenferro measurement Pfaffian stage (issue #613).
//!
//! tenferro 0.13 has no skew-symmetric factorization or Pfaffian operation. This module
//! supplies one as a tenferro *extension operation*: [`PfaffianInverseOp`] is a multi-output
//! node of a tenferro program whose CPU executor runs the pure-Rust PfaPack kernel with the C
//! operation order. [`TenferroPfaffian`] is the [`PfaffianStages`] implementation selected by
//! `MVMC_RS_MEASURE_PF_BACKEND=tenferro`: it compiles and prepares the program once per
//! `(n, planes)` shape on its own tenferro `Runtime`/`CpuEngine`, binds the caller's planes
//! zero-copy as the program input and returns the program outputs.
//!
//! # Operation contract
//!
//! The input is a compact column-major `[n, n, NQP, B]` tensor of skew-symmetric planes
//! (`f64` or `Complex64`, `n` even and at least 2; like PfaPack, only the strict upper triangle
//! is read). The three outputs are
//!
//! * `pf [NQP, B]`: the Pfaffian of each plane,
//! * `inv [n, n, NQP, B]`: the true inverse `X^-1` (mVMC's stored `invM` is its negation),
//! * `status [NQP, B]` (`i32`): `0` success, `k > 0` zero pivot at one-based row `k`, `-1`
//!   non-finite Pfaffian.
//!
//! Inverse planes whose status is not `0` are zero-filled; a zero-pivot plane reports
//! `pf = 0`. The real executor is the PfaPack sequence of C `CalculateMAll`
//! ([`pfapack_pfaffian_in_place`], `dsktf2`/`utu2pfa_real`/`utu2inv_real`) and the
//! complex executor is `zsktf2`/`utu2pfa_complex`/`utu2inv_complex`, so each plane is computed
//! with the scalar C operation order. Independent planes are distributed over the bounded
//! inner Rayon pool exactly like the C-order stage; no other thread team is used.
//!
//! There is no silent fallback: unsupported dtypes or shapes are typed errors.

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use num_complex::Complex64;
use pfapack::{
    dsktf2, utu2inv_complex, utu2inv_real, utu2pfa_complex, utu2pfa_real, zsktf2, PivotIndex1Based,
    SqMat,
};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionExecutionContext, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{DType, EngineId, SymDim, Tensor};
use tenferro_tensor::{Engine, TensorRead};

use crate::stage_backend::{PfBatch, PfInvBatch, PfaffianStages, PlaneOutcome, StageError};

/// Operation family shared by every executor of [`PfaffianInverseOp`].
pub const FAMILY: &str = "mvmc.pfaffian-inverse.v1";

/// Batched Pfaffian and true inverse with per-plane `i32` status (see the module docs).
#[derive(Clone, Debug)]
pub struct PfaffianInverseOp;

impl ExtensionOp for PfaffianInverseOp {
    fn family_id(&self) -> &'static str {
        FAMILY
    }
    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(0);
    }
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn input_count(&self) -> usize {
        1
    }
    fn output_count(&self) -> usize {
        3
    }
    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }
    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        let shape = ctx.input_shape(0)?.to_vec();
        if shape.len() != 4 {
            return Err(invalid("shape", "expected [n,n,NQP,B]"));
        }
        if let (Some(rows), Some(cols)) = (shape[0].constant_value(), shape[1].constant_value()) {
            if rows != cols || rows < 2 || !rows.is_multiple_of(2) {
                return Err(invalid("shape", "expected an even square matrix side >= 2"));
            }
        }
        if !matches!(dtype, DType::F64 | DType::C64) {
            return Err(invalid("dtype", "expected f64 or complex f64"));
        }
        let planes = shape[2..].to_vec();
        Ok(vec![
            (dtype, planes.clone()),
            (dtype, shape),
            (DType::I32, planes),
        ])
    }
}

fn invalid(field: &'static str, message: &'static str) -> tenferro_tensor::Error {
    tenferro_tensor::Error::invalid_argument(FAMILY, field, message)
}

/// The CPU executor of [`PfaffianInverseOp`], for installation on a runtime builder whose CPU
/// Engine was registered with `engine_id`.
///
/// # Errors
///
/// The tenferro configuration error of the module definition.
pub fn cpu_extension_module(
    engine_id: EngineId,
) -> Result<Arc<dyn tenferro_runtime::ExtensionModule>, tenferro_runtime::RuntimeConfigError> {
    runtime_impl::extension_module::<CpuEngine>(engine_id)
}

mod runtime_impl {
    use super::*;

    define_extension_runtime! {
        runtime = PfaffianInverseRuntime,
        family_id = FAMILY,
        op_type = PfaffianInverseOp,
        execute_reads = execute_reads,
    }
}

fn execute_reads<B: Engine + ?Sized + 'static>(
    _op: &PfaffianInverseOp,
    inputs: &[TensorRead<'_>],
    _ctx: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let input = &inputs[0];
    let shape = input.shape().to_vec();
    if shape.len() != 4 || shape[0] != shape[1] || shape[0] < 2 || !shape[0].is_multiple_of(2) {
        return Err(invalid("shape", "expected even square [n,n,NQP,B]"));
    }
    let n = shape[0];
    let planes = shape[2]
        .checked_mul(shape[3])
        .ok_or_else(|| invalid("shape", "plane count overflows"))?;
    n.checked_mul(n)
        .and_then(|nn| nn.checked_mul(planes))
        .ok_or_else(|| invalid("shape", "tensor size overflows"))?;
    let plane_shape = shape[2..].to_vec();
    match input.dtype() {
        DType::F64 => {
            // The output inverse is a fresh tensor (`AllFresh`): copy, then factorize in place.
            let mut inv = input.as_slice::<f64>()?.to_vec();
            let out = pfapack_pfaffian_in_place(&mut inv, n, planes).map_err(backend_error)?;
            let status = encode_status(&out.outcome, &mut inv, n);
            Ok(vec![
                Tensor::from_vec_col_major(plane_shape.clone(), out.pf)?,
                Tensor::from_vec_col_major(shape, inv)?,
                Tensor::from_vec_col_major(plane_shape, status)?,
            ])
        }
        DType::C64 => {
            let mut inv = input.as_slice::<Complex64>()?.to_vec();
            let (pf, outcome) = complex_planes_in_place(&mut inv, n, planes);
            let status = encode_status(&outcome, &mut inv, n);
            Ok(vec![
                Tensor::from_vec_col_major(plane_shape.clone(), pf)?,
                Tensor::from_vec_col_major(shape, inv)?,
                Tensor::from_vec_col_major(plane_shape, status)?,
            ])
        }
        other => Err(backend_error(format!("unsupported dtype {other:?}"))),
    }
}

fn backend_error(error: impl std::fmt::Display) -> tenferro_tensor::Error {
    tenferro_tensor::Error::backend_source(FAMILY, std::io::Error::other(error.to_string()))
}

/// Status codes of the operation; zero-fills the inverse of every failed plane.
fn encode_status<T: Copy + Default>(outcome: &[PlaneOutcome], inv: &mut [T], n: usize) -> Vec<i32> {
    let nn = n * n;
    outcome
        .iter()
        .enumerate()
        .map(|(p, outcome)| match *outcome {
            PlaneOutcome::Ok => 0,
            PlaneOutcome::ZeroPivot { row } => {
                inv[p * nn..(p + 1) * nn].fill(T::default());
                i32::try_from(row).unwrap_or(i32::MAX)
            }
            PlaneOutcome::NonFinite => {
                inv[p * nn..(p + 1) * nn].fill(T::default());
                -1
            }
        })
        .collect()
}

type ComplexPlaneScratch = (Vec<PivotIndex1Based>, Vec<Complex64>, Vec<Complex64>);
thread_local! {
    static COMPLEX_PLANE_SCRATCH: std::cell::RefCell<ComplexPlaneScratch> = const {
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()))
    };
}

/// `zsktf2`, `utu2pfa_complex`, `utu2inv_complex` per plane (the complex PfaPack sequence).
fn complex_planes_in_place(
    x: &mut [Complex64],
    n: usize,
    planes: usize,
) -> (Vec<Complex64>, Vec<PlaneOutcome>) {
    let nn = n * n;
    let zero = Complex64::new(0.0, 0.0);
    let mut results = vec![(zero, PlaneOutcome::Ok); planes];
    crate::threading::qp_update(
        &mut results,
        x,
        nn,
        nn,
        0,
        planes,
        // Complex arithmetic is roughly four real multiply-adds per element operation.
        4 * crate::pfaffian::pfaffian_qp_cost_ns(n),
        || (),
        |_, _, slot, a| {
            COMPLEX_PLANE_SCRATCH.with_borrow_mut(|(pivots, vt, work)| {
                pivots.resize(n, PivotIndex1Based(0));
                let result = {
                    let mut view = SqMat::new(&mut *a, n);
                    zsktf2(&mut view, pivots).map(|_| utu2pfa_complex(&view, pivots))
                };
                *slot = match result {
                    Err(row) => (zero, PlaneOutcome::ZeroPivot { row }),
                    Ok(value) if !(value.re.is_finite() && value.im.is_finite()) => {
                        (value, PlaneOutcome::NonFinite)
                    }
                    Ok(value) => {
                        vt.resize(n - 1, zero);
                        work.resize(nn, zero);
                        let mut view = SqMat::new(&mut *a, n);
                        let mut m_work = SqMat::new(work, n);
                        utu2inv_complex(&mut view, pivots, vt, &mut m_work);
                        (value, PlaneOutcome::Ok)
                    }
                };
            })
        },
    );
    results.into_iter().unzip()
}

/// Decode a status code of the operation.
pub fn outcome_from_code(code: i32) -> PlaneOutcome {
    match code {
        0 => PlaneOutcome::Ok,
        c if c > 0 => PlaneOutcome::ZeroPivot { row: c as usize },
        _ => PlaneOutcome::NonFinite,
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

/// [`PfaffianStages`] behind `MVMC_RS_MEASURE_PF_BACKEND=tenferro`, with the operation contract
/// of [`PfaffianInverseOp`] (module docs).
///
/// The stage runs the operation's CPU kernel directly on the caller's planes (issue #753): no
/// program is compiled or prepared per `(n, planes)` shape, no default input leaf is kept, and
/// the in-place batch writes each inverse over its input plane without a copy. tenferro 0.13
/// has no Pfaffian, so the extension program added only compile cost and copies around the
/// same PfaPack sequence. [`PfaffianInverseOp`] stays defined for `mvmc-gpu`. This is the only
/// Pfaffian stage (issue #775): the measurement, the CPU reference backend of the validation
/// harness and the batched engines' oracle all use it.
#[derive(Debug, Default)]
pub struct TenferroPfaffian {
    stats: TenferroPfaffianStats,
}

impl TenferroPfaffian {
    /// The stage (no runtime or engine to build).
    ///
    /// # Errors
    ///
    /// None today; the signature matches the other stage constructors.
    pub fn new_cpu() -> Result<Self, StageError> {
        Ok(Self::default())
    }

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
        format!("{FAMILY} CPU kernel in place (pfapack C order)")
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
        encode_status(&out.outcome, x, n);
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
        let mut stage = TenferroPfaffian::new_cpu().unwrap();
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
        let mut stage = TenferroPfaffian::new_cpu().unwrap();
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
        let got = TenferroPfaffian::new_cpu()
            .unwrap()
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
        let mut stage = TenferroPfaffian::new_cpu().unwrap();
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
