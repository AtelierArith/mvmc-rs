//! The two direct SR products on the resident derivative and energy columns.
use super::gpu_error;
use mvmc_core::sr::tenferro::SrProduct;
use tenferro_ext::raw_exec::{dot_general_f64_into, DeviceBuffer, Op, RawExec};
use tenferro_gpu::gpu::GpuError;
use tenferro_tensor::{Engine, Error, Result};

/// Only an unavailable implementation permits replay on the active stream.
pub(super) fn tensor_supported(result: Result<()>) -> Result<bool> {
    match result {
        Ok(()) => Ok(true),
        Err(Error::Unsupported { .. }) => Ok(false),
        Err(Error::RuntimeStateSource { source, .. })
            if matches!(
                source.downcast_ref::<GpuError>(),
                Some(GpuError::Unavailable { .. })
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

pub(crate) struct DirectSr {
    gram: SrProduct,
    ho: SrProduct,
}

impl DirectSr {
    pub(crate) fn new(dim: usize, lanes: usize, samples: usize) -> Self {
        let columns = lanes * samples;
        Self {
            gram: SrProduct::gram(dim, columns),
            ho: SrProduct::energy(dim, columns),
        }
    }

    // Tensor outputs require exclusive borrows. Raw submissions borrow the
    // same resident buffers through shared handles in an existing scope.
    fn submit<I: Copy, O>(
        &self,
        [derivatives, energy]: [I; 2],
        [gram, ho]: [O; 2],
        mut product: impl FnMut(&SrProduct, I, I, O) -> Result<()>,
    ) -> Result<()> {
        product(&self.gram, derivatives, derivatives, gram)?;
        product(&self.ho, derivatives, energy, ho)
    }

    /// False asks the caller to replay both products in its own raw scope.
    pub(crate) fn tensor<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        inputs: [&DeviceBuffer; 2],
        outputs: [&mut DeviceBuffer; 2],
    ) -> Result<bool> {
        tensor_supported(self.submit(inputs, outputs, |plan, lhs, rhs, out| {
            dot_general_f64_into(backend, lhs, rhs, &plan.dot, out)
        }))
    }

    pub(crate) fn raw(
        &self,
        exec: &RawExec<'_, '_>,
        inputs: [&DeviceBuffer; 2],
        outputs: [&DeviceBuffer; 2],
    ) -> Result<()> {
        self.submit(inputs, outputs, |plan, lhs, rhs, out| {
            sr_product(exec, plan, lhs, rhs, out)
        })
    }
}

// Lower the shared tenferro dot configuration on the active CUDA stream. Calling
// back into the engine here would leave the raw scope and synchronize the device.
fn sr_product(
    exec: &RawExec<'_, '_>,
    product: &SrProduct,
    lhs: &DeviceBuffer,
    rhs: &DeviceBuffer,
    out: &DeviceBuffer,
) -> Result<()> {
    let SrProduct {
        lhs: a,
        rhs: b,
        dot,
    } = product;
    let shape = tenferro_tensor::backend::dot_general_output_shape(a, b, dot, "SR product")?;
    let ([1], [axis @ (0 | 1)], [m, n]) = (
        dot.lhs_contracting_dims.as_slice(),
        dot.rhs_contracting_dims.as_slice(),
        shape.as_slice(),
    ) else {
        return Err(gpu_error("unsupported SR contraction"));
    };
    let fits = |buffer: &DeviceBuffer, [rows, cols]: [usize; 2]| {
        rows.checked_mul(cols)
            .is_some_and(|len| len <= buffer.byte_len() / size_of::<f64>())
    };
    if !fits(lhs, *a)
        || !fits(rhs, *b)
        || !fits(out, [*m, *n])
        || std::ptr::eq(out, lhs)
        || std::ptr::eq(out, rhs)
    {
        return Err(gpu_error("invalid resident SR buffers"));
    }
    let op = if *axis == 1 { Op::T } else { Op::N };
    // SAFETY: the checked FP64 spans belong to the resident state for the entire scope.
    unsafe {
        exec.dgemm(
            Op::N,
            op,
            *m,
            *n,
            a[1],
            1.,
            exec.ptr(lhs)?,
            a[0],
            exec.ptr(rhs)?,
            b[0],
            0.,
            exec.ptr(out)?,
            *m,
        )
    }
}

#[test]
fn direct_sr_contracts_real_and_stacked_complex_samples_in_order() {
    use tenferro_tensor::backend::dot_general_output_shape;
    // Real canonical SR has one column per sample. Complex canonical and
    // GC SR concatenate the real and imaginary sample columns.
    for (dim, lanes, columns) in [(3, 1, 5), (6, 2, 10)] {
        let products = DirectSr::new(dim, lanes, 5);
        let mut calls = Vec::new();
        let [mut gram, mut ho] = [[0; 2]; 2];
        let result = products.submit(["O", "E"], [&mut gram, &mut ho], |plan, lhs, rhs, out| {
            let shape = dot_general_output_shape(&plan.lhs, &plan.rhs, &plan.dot, "test SR")?;
            out.copy_from_slice(&shape);
            assert_eq!(plan.lhs, [dim, columns]);
            assert_eq!(plan.dot.lhs_contracting_dims.as_slice(), &[1]);
            calls.push((
                lhs,
                rhs,
                plan.rhs,
                plan.dot.rhs_contracting_dims.as_slice()[0],
            ));
            Ok(())
        });
        assert!(tensor_supported(result).unwrap());
        assert_eq!(
            calls,
            [("O", "O", [dim, columns], 1), ("O", "E", [columns, 1], 0)]
        );
        assert_eq!(gram, [dim, dim]);
        assert_eq!(ho, [dim, 1]);
    }
}

#[test]
fn direct_sr_stops_at_the_failed_product_and_preserves_the_error() {
    let products = DirectSr::new(6, 2, 5);
    for failed in 0..2 {
        let mut calls = Vec::new();
        let result = products.submit(["O", "E"], [0, 1], |_, _, _, out| {
            calls.push(out);
            if out == failed {
                Err(Error::runtime_state_source(
                    "test SR",
                    GpuError::Backpressure { bytes: 42 },
                ))
            } else {
                Ok(())
            }
        });
        assert_eq!(calls, [0, 1][..=failed]);
        let Error::RuntimeStateSource { op, source } = tensor_supported(result).unwrap_err() else {
            panic!("lost the SR backend failure");
        };
        assert_eq!(op, "test SR");
        assert_eq!(
            source.downcast_ref::<GpuError>(),
            Some(&GpuError::Backpressure { bytes: 42 })
        );
    }
}

#[test]
fn direct_sr_fallback_requires_an_unavailable_tensor_operation() {
    let status = |source| tensor_supported(Err(Error::runtime_state_source("test SR", source)));
    assert!(!tensor_supported(Err(Error::unsupported("test SR", "unsupported"))).unwrap());
    assert!(!status(GpuError::Unavailable {
        detail: "no cuTENSOR".into()
    })
    .unwrap());
    assert!(status(GpuError::OutOfMemory {
        bytes: 42,
        detail: "out of memory".into()
    })
    .is_err());
    assert!(status(GpuError::ForeignDomain).is_err());
    assert!(tensor_supported(Err(Error::runtime_state("test SR", "unavailable"))).is_err());
}
