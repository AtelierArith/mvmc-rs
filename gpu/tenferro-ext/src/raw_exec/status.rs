//! Map vendor allocation failures to tenferro without losing the cudarc cause.
//! Library handles and workspaces do not report the failed allocation's size.

use cudarc::cublas::{result::CublasError, sys::cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED};
use cudarc::curand::{result::CurandError, sys::curandStatus_t::CURAND_STATUS_ALLOCATION_FAILED};
use cudarc::cusolver::{
    result::CusolverError, sys::cusolverStatus_t::CUSOLVER_STATUS_ALLOC_FAILED,
};
use tenferro_tensor::Error;

fn translate<E>(op: &'static str, allocation_failed: E) -> impl Fn(E) -> Error
where
    E: std::error::Error + Send + Sync + PartialEq + 'static,
{
    move |source| {
        if source == allocation_failed {
            Error::out_of_memory(op, None, source)
        } else {
            Error::runtime_state_source(op, source)
        }
    }
}

pub(super) fn blas(op: &'static str) -> impl Fn(CublasError) -> Error {
    translate(op, CublasError(CUBLAS_STATUS_ALLOC_FAILED))
}

pub(super) fn solver(op: &'static str) -> impl Fn(CusolverError) -> Error {
    translate(op, CusolverError(CUSOLVER_STATUS_ALLOC_FAILED))
}

pub(super) fn rand(op: &'static str) -> impl Fn(CurandError) -> Error {
    translate(op, CurandError(CURAND_STATUS_ALLOCATION_FAILED))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;
    use tenferro_tensor::ErrorKind;

    fn check<E>(convert: impl Fn(E) -> Error, oom: E, other: E)
    where
        E: std::error::Error + Copy + PartialEq + 'static,
    {
        for (status, kind) in [
            (oom, ErrorKind::OutOfMemory),
            (other, ErrorKind::RuntimeState),
        ] {
            let error = convert(status);
            assert_eq!(error.kind(), kind);
            assert_eq!(error.requested_bytes(), None);
            assert_eq!(error.source().unwrap().downcast_ref::<E>(), Some(&status));
        }
    }

    #[test]
    fn vendor_errors_keep_their_status_without_inventing_a_size() {
        use cudarc::cublas::sys::cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        use cudarc::curand::sys::curandStatus_t::CURAND_STATUS_TYPE_ERROR;
        use cudarc::cusolver::sys::cusolverStatus_t::CUSOLVER_STATUS_INVALID_VALUE;

        check(
            blas("cublasCreate"),
            CublasError(CUBLAS_STATUS_ALLOC_FAILED),
            CublasError(CUBLAS_STATUS_INVALID_VALUE),
        );
        check(
            solver("cusolverDnCreate"),
            CusolverError(CUSOLVER_STATUS_ALLOC_FAILED),
            CusolverError(CUSOLVER_STATUS_INVALID_VALUE),
        );
        check(
            rand("curandCreateGenerator"),
            CurandError(CURAND_STATUS_ALLOCATION_FAILED),
            CurandError(CURAND_STATUS_TYPE_ERROR),
        );
    }
}
