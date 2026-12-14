// C near_zero_guide.c. The ordered projection and absolute sum share the
// same rounded terms. A node of the projected wave function can be sampled
// when the individual planes do not vanish. Never mask a nonfinite sum.
__device__ __forceinline__ double sampling_magnitude(
    const double *pf, const double *weights, int nq, double sqrt_eps) {
  double ip = 0., total = 0.;
  for (int q = 0; q < nq; ++q) {
    const double term = __dmul_rn(weights[q], pf[q]);
    ip = __dadd_rn(ip, term);
    if (sqrt_eps > 0.) total = __dadd_rn(total, fabs(term));
  }
  return sqrt_eps > 0. && isfinite(ip) ? fmax(fabs(ip), sqrt_eps * total) : fabs(ip);
}
