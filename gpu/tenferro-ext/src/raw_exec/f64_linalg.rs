//! FP64 BLAS and resident direct solves on the raw scope's stream.
use super::{backend, cublas, require_current, status, DevPtr, Op, RawExec};
use cudarc::cusolver::{result as solver, sys};
use std::sync::Arc;
use tenferro_gpu::cuda::CudaRuntime;

struct Solver {
    handle: sys::cusolverDnHandle_t,
    runtime: CudaRuntime,
}

// SAFETY: only an exclusive engine session may invoke this private handle.
// Its retained runtime activates the creation context for destruction.
unsafe impl Send for Solver {}
unsafe impl Sync for Solver {}

impl Drop for Solver {
    fn drop(&mut self) {
        let _ = self
            .runtime
            .with_current_context("raw_exec::solver_drop", || {
                // SAFETY: last owner, with the creation context current.
                unsafe { solver::dn_destroy(self.handle) }
            });
    }
}

impl RawExec<'_, '_> {
    /// FP64 column-major GEMM, with the same operand contract as `gemm`.
    /// # Safety
    /// Every operand address/leading dimension must be in range and remain alive
    /// until the raw scope synchronizes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dgemm(
        &self,
        op_a: Op,
        op_b: Op,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: DevPtr,
        lda: usize,
        b: DevPtr,
        ldb: usize,
        beta: f64,
        c: DevPtr,
        ldc: usize,
    ) -> tenferro_tensor::Result<()> {
        let Some(blas) = &self.blas else {
            return Err(backend(
                "raw_exec::dgemm",
                "scope was opened without cuBLAS",
            ));
        };
        if [m, n, k, lda, ldb, ldc]
            .iter()
            .any(|&v| v > i32::MAX as usize)
        {
            return Err(backend(
                "raw_exec::dgemm",
                "dimension exceeds CUDA integer capacity",
            ));
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        unsafe {
            cublas::dgemm(
                blas.handle,
                op_a.sys(),
                op_b.sys(),
                m as i32,
                n as i32,
                k as i32,
                &alpha,
                a as *const f64,
                lda as i32,
                b as *const f64,
                ldb as i32,
                &beta,
                c as *mut f64,
                ldc as i32,
            )
        }
        .map_err(status::blas("raw_exec::dgemm"))
    }

    fn solver(&self) -> tenferro_tensor::Result<Arc<Solver>> {
        // Session::resource inserts a newly created handle before set_stream
        // can fail. Check the owner before creation and before rebinding a hit.
        require_current(self.context, "raw_exec::solver")?;
        let solver = Arc::clone(&*self.raw.resource(|| {
            let handle = solver::dn_create().map_err(status::solver("cusolverDnCreate"))?;
            Ok(Arc::new(Solver {
                handle,
                runtime: self.runtime.clone(),
            }))
        })?);
        // SAFETY: this session exclusively submits to the retained runtime.
        unsafe { solver::dn_set_stream(solver.handle, self.stream as sys::cudaStream_t) }
            .map_err(status::solver("cusolverDnSetStream"))?;
        Ok(solver)
    }

    /// Required FP64 workspace for an upper Cholesky factorization.
    /// Returns `RuntimeState` before accessing cuSOLVER if a nested session
    /// has made another CUDA context current.
    /// # Safety
    /// `matrix` addresses an `n*n` FP64 device matrix on this scope's context.
    pub unsafe fn dpotrf_workspace(
        &self,
        matrix: DevPtr,
        n: usize,
    ) -> tenferro_tensor::Result<usize> {
        if n == 0 || n > i32::MAX as usize {
            return Err(backend(
                "raw_exec::dpotrf_workspace",
                "invalid matrix dimension",
            ));
        }
        let mut count = 0;
        unsafe {
            sys::cusolverDnDpotrf_bufferSize(
                self.solver()?.handle,
                sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                n as i32,
                matrix as *mut f64,
                n as i32,
                &mut count,
            )
            .result()
        }
        .map_err(status::solver("raw_exec::dpotrf_workspace"))?;
        usize::try_from(count)
            .map_err(|_| backend("raw_exec::dpotrf_workspace", "negative workspace size"))
    }

    /// Factor `matrix` and solve one RHS in place. Both status words stay on the
    /// device. The consumer must inspect them before applying the update.
    /// Like [`Self::dpotrf_workspace`], this requires the owner's context to
    /// be current and returns `RuntimeState` before submission on mismatch.
    /// # Safety
    /// `matrix` is `n*n`, `rhs` is `n`, `work` has the queried FP64 workspace size,
    /// and `info` holds two device i32 words. All buffers outlive the raw scope.
    pub unsafe fn dpotrf_solve(
        &self,
        matrix: DevPtr,
        rhs: DevPtr,
        n: usize,
        work: DevPtr,
        work_len: usize,
        info: DevPtr,
    ) -> tenferro_tensor::Result<()> {
        if n == 0 || n > i32::MAX as usize || work_len > i32::MAX as usize {
            return Err(backend(
                "raw_exec::dpotrf_solve",
                "invalid matrix/workspace dimension",
            ));
        }
        let solver = self.solver()?;
        let uplo = sys::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        unsafe {
            sys::cusolverDnDpotrf(
                solver.handle,
                uplo,
                n as i32,
                matrix as *mut f64,
                n as i32,
                work as *mut f64,
                work_len as i32,
                info as *mut i32,
            )
            .result()
            .map_err(status::solver("raw_exec::dpotrf"))?;
            sys::cusolverDnDpotrs(
                solver.handle,
                uplo,
                n as i32,
                1,
                matrix as *const f64,
                n as i32,
                rhs as *mut f64,
                n as i32,
                (info + 4) as *mut i32,
            )
            .result()
            .map_err(status::solver("raw_exec::dpotrs"))?;
        }
        Ok(())
    }
}
