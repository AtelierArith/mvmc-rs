//! CPU references for batched Pfaffian and inverse validation (issue #423).
//!
//! Resident CUDA execution lives in the standalone `gpu/mvmc-gpu-cuda`
//! workspace. Its tests use this crate with default features disabled.
//! The default `tensor-reference` feature also builds the portable CPU
//! formulation and enables the `tenferro_native_bench` example.
//!
//! The API works on a `[n, n, NQP, B]` column-major layout: plane `p = q + NQP * b`
//! occupies `data[p*n*n .. (p+1)*n*n]` and is itself column-major (`A[i, j] =
//! data[p*n*n + i + j*n]`). For every plane the result is
//!
//! * `pf[p]`: the Pfaffian of `A` (`utu2pfa` after the skew LTL^T factorization),
//! * `inv[p]`: the true inverse `A^-1` (`utu2inv`; the production sampler stores `-A^-1`,
//!   see the sign flip in `mvmc_core::pfaffian::calc_m_all_child_real`, which is applied by
//!   the caller and not here),
//! * `status[p]`: [`PlaneStatus`], with the pfapack semantics (`dsktf2`/`zsktf2` `INFO > 0`
//!   is [`PlaneStatus::ZeroPivot`], a non-finite Pfaffian or inverse is [`PlaneStatus::NonFinite`]).
//!
//! For `status != Ok` the inverse plane is zero-filled; a zero-pivot plane reports `pf = 0`
//! (pfapack's `pfaffian_ltl` contract) and a non-finite plane reports the computed value.
//! When a rank-two update leaves the binary64 range, the same backend can retry
//! that plane with reversible diagonal scaling. Keep the first zero separator
//! unless exact cofactors rule it out and both inverse products pass.
//! If the scaled inverse overflows, a recovered finite Pfaffian is returned
//! with [`PlaneStatus::NonFinite`] and a zero-filled inverse.
//! A row with one nonzero enforces exact zeros in both inverse triangles.
//! A finite approximation to a provably overflowing Pfaffian is reported as NaN.
//!
//! Backends ([`Backend`]):
//!
//! * [`Backend::CpuPfapack`]: a loop over `pfapack` per plane. The CUDA kernel of the standalone
//!   workspace `gpu/mvmc-gpu-cuda` is validated against it.
//! * `Backend::TenferroNative`: the same algorithm expressed as batched tenferro tensor
//!   operations on `CpuEngine` (reference for a device-portable formulation).
//!
//! Nothing here is wired into the production sampler.

#![warn(missing_docs)]

mod cpu;
mod scalar;
#[cfg(feature = "tensor-reference")]
mod tenferro_native;

#[doc(hidden)]
pub mod testkit;

pub use scalar::PfScalar;

/// Per-plane outcome, mirroring pfapack and `CalcMAllError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneStatus {
    /// Factorization succeeded and the Pfaffian and inverse are finite.
    Ok,
    /// `dsktf2`/`zsktf2` found an exactly zero pivot column (`INFO > 0`, 1-based row).
    ZeroPivot {
        /// The 1-based row reported by pfapack (the first zero column met, scanning from `n`).
        row: usize,
    },
    /// The Pfaffian or an inverse entry is not finite.
    NonFinite,
}

impl PlaneStatus {
    /// Wire encoding used by the device kernels: `0` ok, `k > 0` zero pivot at row `k`,
    /// `-1` non-finite.
    pub fn to_code(self) -> i32 {
        match self {
            Self::Ok => 0,
            Self::ZeroPivot { row } => row as i32,
            Self::NonFinite => -1,
        }
    }

    /// Inverse of [`PlaneStatus::to_code`].
    pub fn from_code(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            c if c > 0 => Self::ZeroPivot { row: c as usize },
            _ => Self::NonFinite,
        }
    }
}

/// Errors of the batched API. There is no silent CPU fallback: asking for a backend that is
/// unavailable is an error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The matrix side or the buffer length is not usable.
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    /// A backend failed at run time.
    #[error("backend failure: {0}")]
    Backend(String),
}

/// Result alias.
pub type Result<T> = std::result::Result<T, Error>;

/// Execution backend of [`pfaffian_inverse_batched`].
#[derive(Debug, Clone, Copy)]
pub enum Backend {
    /// pfapack per plane, one thread.
    CpuPfapack,
    /// Batched tenferro tensor operations on a serial `CpuEngine`.
    #[cfg(feature = "tensor-reference")]
    TenferroNative,
}

/// Output of [`pfaffian_inverse_batched`]. All buffers use the plane order `p = q + NQP * b`.
#[derive(Debug, Clone)]
pub struct BatchedPfaffian<T> {
    /// Matrix side `n`.
    pub n: usize,
    /// QP planes per batch element.
    pub nqp: usize,
    /// Batch size `B`.
    pub batch: usize,
    /// Pfaffians, `[NQP, B]`.
    pub pf: Vec<T>,
    /// Inverses, `[n, n, NQP, B]` column-major.
    pub inv: Vec<T>,
    /// Per-plane status, `[NQP, B]`.
    pub status: Vec<PlaneStatus>,
}

impl<T> BatchedPfaffian<T> {
    /// Number of planes `NQP * B`.
    pub fn planes(&self) -> usize {
        self.nqp * self.batch
    }
}

/// `(pf, inv, status)` of a batch, plane order `p = q + NQP * b`.
pub type BatchOutput<T> = (Vec<T>, Vec<T>, Vec<PlaneStatus>);

// One forced product may reach 2^1024 even when the rounded Pfaffian
// lands just below it. Inspect the original strict upper triangle.
fn exceeds_range<T: PfScalar>(pf: T, input: &[T], n: usize) -> bool {
    // A later complex product can turn an infinite component into NaN.
    (pf.has_top_exponent() || !pf.finite())
        && pfapack::range::forced_pair_overflow(n, |i, j| input[i + j * n])
}

impl Backend {
    /// CPU backends compiled into this build.
    pub const AVAILABLE: &'static [Self] = &[
        Self::CpuPfapack,
        #[cfg(feature = "tensor-reference")]
        Self::TenferroNative,
    ];

    fn run<T: PfScalar>(&self, planes: Vec<T>, n: usize, count: usize) -> Result<BatchOutput<T>> {
        match self {
            Self::CpuPfapack => Ok(cpu::run(planes, n, count)),
            #[cfg(feature = "tensor-reference")]
            Self::TenferroNative => tenferro_native::run(planes, n, count),
        }
    }

    // Keep the #423 diagnostic unless exact cofactors rule it out.
    // Retry the same provider through the inverse before restoring
    // the order or binary scale.
    #[cold]
    fn retry_rank_update<T: PfScalar>(
        &self,
        (plan, candidate): (pfapack::range::RankUpdate, Vec<T>),
        input: &[T],
        n: usize,
        pf: &mut T,
        inv: &mut [T],
        status: &mut PlaneStatus,
    ) -> Result<()> {
        use pfapack::range::RankUpdate;
        if *status != PlaneStatus::Ok && !matches!(plan, RankUpdate::Reordered(_)) {
            return Ok(());
        }
        let (values, mut inverse, outcomes) = self.run(candidate, n, 1)?;
        if outcomes[0] != PlaneStatus::Ok || exceeds_range(values[0], input, n) {
            return Ok(());
        }
        let value = match *status {
            PlaneStatus::ZeroPivot { row } => {
                plan.restore_after_separator(values[0], &mut inverse, input, row)
            }
            _ => plan.restore(values[0], &mut inverse, inv),
        };
        let Some(value) = value else {
            return Ok(());
        };
        // A balanced restoration already verified both triangles
        // against its original support, including every finite lane.
        if !matches!(plan, RankUpdate::Reverse)
            || pfapack::range::restore_forced_zeros(n, |r, c| input[r + c * n], &mut inverse)
        {
            *pf = value;
            inv.copy_from_slice(&inverse);
            *status = PlaneStatus::Ok;
        }
        Ok(())
    }

    // Reuse the selected backend on just the failed plane.
    #[cold]
    fn retry_growth<T: PfScalar>(
        &self,
        input: &[T],
        n: usize,
        pf: &mut T,
        inv: &mut [T],
        status: &mut PlaneStatus,
    ) -> Result<()> {
        let Some(scale) = pfapack::range::SkewScale::from_upper(input, n) else {
            return Ok(());
        };
        let mut scaled = input.to_vec();
        if !scale.apply_upper(&mut scaled) {
            return Ok(());
        }
        let (values, mut inverse, outcomes) = self.run(scaled, n, 1)?;
        match outcomes[0] {
            PlaneStatus::Ok if *status == PlaneStatus::NonFinite => {
                // Both backends report finite Pf(C) independently of C⁻¹.
                // An overflow in C⁻¹ can propagate as NaN. Keep the original
                // failure if a finite C⁻¹ loses a component on restoration.
                let nonfinite_inverse = inverse.iter().any(|x| !x.finite());
                let restored = if nonfinite_inverse {
                    scale.restore_pfaffian(values[0])
                } else {
                    scale.restore(values[0], &mut inverse)
                };
                if let Some(value) = restored.filter(|&x| !exceeds_range(x, input, n)) {
                    if !pf.finite() {
                        *pf = value;
                    }
                    if !nonfinite_inverse {
                        inv.copy_from_slice(&inverse);
                        *status = PlaneStatus::Ok;
                    }
                }
            }
            // An overflowing intermediate can obscure a block separator
            // or create a spurious paired zero before it. Preserve the
            // original diagnostic for an unrepresentable inverse (#1438).
            PlaneStatus::ZeroPivot { row }
                if row.is_multiple_of(2)
                    && (!pf.finite() || matches!(*status, PlaneStatus::ZeroPivot { .. })) =>
            {
                *pf = T::ZERO;
                *status = outcomes[0];
            }
            _ => {}
        }
        Ok(())
    }
}

fn validate(len: usize, n: usize, nqp: usize, batch: usize) -> Result<usize> {
    if n < 2 || !n.is_multiple_of(2) {
        return Err(Error::InvalidShape(format!(
            "matrix side n must be even and >= 2, got {n}"
        )));
    }
    let planes = nqp
        .checked_mul(batch)
        .ok_or_else(|| Error::InvalidShape("NQP * B overflows usize".into()))?;
    let want = n
        .checked_mul(n)
        .and_then(|nn| nn.checked_mul(planes))
        .ok_or_else(|| Error::InvalidShape("n*n*NQP*B overflows usize".into()))?;
    if len != want {
        return Err(Error::InvalidShape(format!(
            "buffer length {len} != n*n*NQP*B = {want}"
        )));
    }
    Ok(planes)
}

/// Pfaffian, inverse and status of every plane of a `[n, n, NQP, B]` skew-symmetric batch.
///
/// `planes` is column-major with plane order `p = q + NQP * b`. `n` must be even and `>= 2`.
/// Like pfapack, the factorization trusts the strict upper triangle of each plane.
/// If either batch axis is empty, the output retains both dimensions and has no planes.
///
/// # Errors
///
/// [`Error::InvalidShape`] for an unusable shape, [`Error::Backend`] for run-time failures. Numerical failures
/// of a plane are reported in [`BatchedPfaffian::status`], not as an error.
pub fn pfaffian_inverse_batched<T: PfScalar>(
    backend: &Backend,
    planes: &[T],
    n: usize,
    nqp: usize,
    batch: usize,
) -> Result<BatchedPfaffian<T>> {
    let count = validate(planes.len(), n, nqp, batch)?;
    // An empty plane axis has no valid gather window. It also needs no solver scratch.
    if count == 0 {
        return Ok(BatchedPfaffian {
            n,
            nqp,
            batch,
            pf: Vec::new(),
            inv: Vec::new(),
            status: Vec::new(),
        });
    }
    let mut data = planes.to_vec();
    let mut bridges = Vec::new();
    if T::IS_COMPLEX {
        for (i, a) in data.chunks_exact_mut(n * n).enumerate() {
            if let Some(scale) = pfapack::range::BridgeScale::lift(n, a) {
                bridges.push((i, scale));
            }
        }
    }
    let (mut pf, mut inv, mut status) = backend.run(data, n, count)?;
    for (i, scale) in bridges {
        scale.restore(&mut inv[i * n * n..][..n * n]);
    }
    // A bounded pivot can recover a finite Pfaffian even when its
    // inverse exceeds the representable range (#1438).
    for (i, (plane, outcome)) in inv.chunks_exact_mut(n * n).zip(&mut status).enumerate() {
        let input = &planes[i * n * n..][..n * n];
        if exceeds_range(pf[i], input, n) {
            // The overflow is genuine. A different pivot order on retry
            // could otherwise obscure it behind a zero separator.
            if pf[i].finite() {
                pf[i] = T::from_parts(f64::NAN, f64::NAN);
            }
            *outcome = PlaneStatus::NonFinite;
            plane.fill(T::zero_value());
            continue;
        }
        // Roundoff in a forced zero can spoil A * inv even when
        // every intermediate is far below overflow (#1454).
        if *outcome == PlaneStatus::Ok
            && !pfapack::range::restore_forced_zeros(n, |r, c| input[r + c * n], plane)
        {
            *outcome = PlaneStatus::NonFinite;
            plane.fill(T::zero_value());
        }
        if *outcome == PlaneStatus::Ok
            || matches!(*outcome, PlaneStatus::ZeroPivot { row } if row.is_multiple_of(2))
        {
            if let Some(retry) = pfapack::range::RankUpdate::prepare(n, input) {
                backend.retry_rank_update(retry, input, n, &mut pf[i], plane, outcome)?;
            }
            if *outcome == PlaneStatus::Ok {
                continue;
            }
        }
        backend.retry_growth(input, n, &mut pf[i], plane, outcome)?;
        if T::IS_COMPLEX
            && (*outcome == PlaneStatus::NonFinite
                || matches!(*outcome, PlaneStatus::ZeroPivot { row } if row % 2 == 1))
        {
            if let Some(value) =
                pfapack::range::InverseSupport::from_upper(n, |r, c| input[r + c * n])
                    .and_then(|s| s.overflowing_inverse_pfaffian())
            {
                *outcome = PlaneStatus::NonFinite;
                pf[i] = T::from_parts(value.re, value.im);
                plane.fill(T::ZERO);
            }
        }
    }
    Ok(BatchedPfaffian {
        n,
        nqp,
        batch,
        pf,
        inv,
        status,
    })
}
