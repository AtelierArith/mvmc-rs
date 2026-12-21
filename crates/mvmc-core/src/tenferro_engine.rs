//! Shared tensor views and contractions for the serial tenferro CPU engine.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{DotGeneralConfig, Engine, TypedTensorView};

/// Contract one axis of each operand, keeping the remaining axes in order.
pub(crate) fn contract_axis(lhs: usize, rhs: usize) -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [lhs].into_iter().collect(),
        rhs_contracting_dims: [rhs].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

/// Borrow the real components of a compact column-major complex array.
pub(crate) fn real_part_view<'a>(
    shape: &[usize],
    values: &'a [Complex64],
) -> tenferro_tensor::Result<TypedTensorView<'a, f64>> {
    let lanes = TypedTensorView::from_col_major(shape, values)?.as_real_view()?;
    // Select lane zero and retain the strides of all original axes.
    TypedTensorView::from_slice(shape, &lanes.strides()[1..], 0, lanes.as_slice()?)
}

/// A tenferro stage failed; the message states why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageError(pub String);

impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StageError {}

impl From<tenferro_tensor::Error> for StageError {
    fn from(error: tenferro_tensor::Error) -> Self {
        Self(error.to_string())
    }
}

/// A CPU engine owned by one stage. It is serial (issue #775): inner CPU threading stays on
/// Rayon (`docs/PROJECT_DECISIONS.md`, "CPU threading: Rayon only").
pub(crate) struct SerialEngine(CpuEngine);

impl SerialEngine {
    pub(crate) fn new() -> Self {
        Self(CpuEngine::serial())
    }

    /// Run `f` with the engine borrowed once.
    pub(crate) fn exec<T>(
        &mut self,
        f: impl FnOnce(&mut dyn Engine) -> tenferro_tensor::Result<T>,
    ) -> Result<T, StageError> {
        self.exec_cpu(|cpu| f(cpu))
    }

    /// CPU-specific entry for replaying prepared dots in a single execution scope.
    pub(crate) fn exec_cpu<T>(
        &mut self,
        f: impl FnOnce(&mut CpuEngine) -> tenferro_tensor::Result<T>,
    ) -> Result<T, StageError> {
        let result = f(&mut self.0);
        clear_upper_vector_state();
        Ok(result?)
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
fn clear_upper_vector_state() {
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

#[test]
fn real_part_view_preserves_column_major_axes() {
    let values = [Complex64::new(1., f64::NAN); 6];
    let view = real_part_view(&[2, 3], &values).unwrap();
    assert_eq!(view.shape(), &[2, 3]);
    assert_eq!(view.strides(), &[2, 4]);
    for (k, z) in values.iter().enumerate() {
        assert!(std::ptr::eq(view.get(&[k % 2, k / 2]).unwrap(), &z.re));
    }
    assert!(real_part_view(&[3, 3], &values).is_err());
}
