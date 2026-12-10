// Sticky resident status word (#573). The first failing stage wins via
// atomicCAS(error, 0, code); later kernels observe a nonzero word and return.
// Keep these values identical to `ResidentFailure::from_status` in
// src/interval/resident.rs (checked by a host unit test).
#ifndef MVMC_RESIDENT_STATUS
#define MVMC_RESIDENT_STATUS
enum {
  RESIDENT_REBUILD = 1,      // singular/nonfinite QP plane or zero/nonfinite overlap
  RESIDENT_ENERGY = 2,       // nonfinite local energy or observable
  RESIDENT_SR = 3,           // SR Cholesky failure
  RESIDENT_PARAMETERS = 4,   // nonfinite parameter update
  RESIDENT_SCHEDULE = 5,     // a walker did not finish its scheduled hops
  RESIDENT_DERIVATIVES = 6,  // nonfinite log-derivative
  RESIDENT_CG = 7,           // nonfinite SR-CG increment (C StcOpt info=1)
  RESIDENT_CG_FAILED = 8,    // SR-CG solve failed with NSRCGAbortOnFail (C 1.4.0 MPI_Abort)
};

// Contraction probe (#763): with --fmad=false, a*b + c rounds the product first. For
// a = 1 + 2^-30, b = 1 - 2^-30, c = -1 the exact product 1 - 2^-60 rounds to 1, so the
// separately rounded result is 0 and a fused one is -2^-60.
extern "C" __global__ void fmad_probe(const double* in, double* out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = in[0] * in[1] + in[2];
}
#endif
