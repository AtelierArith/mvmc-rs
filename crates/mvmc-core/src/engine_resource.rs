//! Ownership of an execution Engine and its optional CPU worker reservation.

use std::ops::{Deref, DerefMut};
use tenferro_runtime::ExecutionEngine;

use crate::cpu_worker_budget::{ReservedResource, WorkerReservation};

/// An Engine together with its resource accounting lease.
///
/// The Engine is destroyed before capacity is returned. CUDA and externally
/// supplied Engines can use [`Self::new`] without a CPU reservation.
pub struct EngineResource {
    owned: ReservedResource<Box<dyn ExecutionEngine + Send>>,
}

impl EngineResource {
    /// Own an externally supplied Engine without reserving CPU workers.
    pub fn new(engine: Box<dyn ExecutionEngine + Send>) -> Self {
        Self {
            owned: ReservedResource::new(engine, None),
        }
    }

    pub(crate) fn reserved(
        engine: Box<dyn ExecutionEngine + Send>,
        reservation: WorkerReservation,
    ) -> Self {
        Self {
            owned: ReservedResource::new(engine, Some(reservation)),
        }
    }
}

impl Deref for EngineResource {
    type Target = Box<dyn ExecutionEngine + Send>;

    fn deref(&self) -> &Self::Target {
        &self.owned.resource
    }
}

impl DerefMut for EngineResource {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.owned.resource
    }
}

/// Clear the upper halves of the AVX registers after a tenferro engine borrow.
///
/// tenferro 0.13's CPU matrix-vector `dot_general` can return with the upper halves of the
/// vector registers still in use. The rest of mvmc-rs is compiled for baseline x86_64 (SSE2),
/// and every non-VEX SSE instruction that follows must then merge into that state: measured on
/// an AMD Ryzen 9 9955HX, the PhysCal Green-function measurement after the tenferro local
/// energy ran 2x slower and a plain SSE loop 3x slower (issue #753). Call this once after each
/// borrow; it is a no-op on CPUs without AVX and on other architectures.
#[inline]
pub(crate) fn clear_upper_vector_state() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the CPU supports AVX, checked above.
        unsafe { zero_upper() };
    }
}

/// `vzeroupper` through the intrinsic, so the compiler treats the upper register halves as
/// clobbered even where it is allowed to use them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn zero_upper() {
    std::arch::x86_64::_mm256_zeroupper();
}
