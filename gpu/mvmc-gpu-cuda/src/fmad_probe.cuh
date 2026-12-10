#ifndef MVMC_FMAD_PROBE
#define MVMC_FMAD_PROBE
// Contraction probe (#763): with --fmad=false, a*b + c rounds the product first. For
// a = 1 + 2^-30, b = 1 - 2^-30, c = -1 the exact product 1 - 2^-60 rounds to 1, so the
// separately rounded result is 0 and a fused one is -2^-60.
extern "C" __global__ void fmad_probe(const double* in, double* out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = in[0] * in[1] + in[2];
}
#endif
