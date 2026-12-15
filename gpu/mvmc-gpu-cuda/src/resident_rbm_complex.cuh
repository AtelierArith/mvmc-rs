// C rbm.c for complex normal orbitals. Physical counters and hidden fields
// have the same ordered site updates as real RBM, independently in each lane.
#ifndef RESIDENT_RBM_COMPLEX_CUH
#define RESIDENT_RBM_COMPLEX_CUH

template<typename Occ>
__device__ inline rcx resident_rbm_make(const int* rbm, const rcx* wt, Occ occ,
                                        int ns, int H, int h) {
  const double* p = reinterpret_cast<const double*>(wt);
  return rc(resident_rbm_make<2>(rbm, p, occ, ns, H, h),
            resident_rbm_make<2>(rbm, p + 1, occ, ns, H, h));
}

__device__ inline rcx resident_rbm_hop(const int* rbm, const rcx* wt, int ns, int H, int h,
                                       rcx theta, int ri, int rj, int s) {
  const double* p = reinterpret_cast<const double*>(wt);
  return rc(resident_rbm_hop<2>(rbm, p, ns, H, h, theta.re, ri, rj, s),
            resident_rbm_hop<2>(rbm, p + 1, ns, H, h, theta.im, ri, rj, s));
}

__device__ inline rcx resident_rbm_phys_delta(const int* rbm, const rcx* wt, int ns,
    const int* ri, const int* rj, const int* s, int hops) {
  const double* p = reinterpret_cast<const double*>(wt);
  return rc(resident_rbm_phys_delta<2>(rbm, p, ns, ri, rj, s, hops),
            resident_rbm_phys_delta<2>(rbm, p + 1, ns, ri, rj, s, hops));
}

// C LogRBMRatio folds each field to a nonnegative real part before
// evaluating 1 + exp(-2 theta). Only exp(delta) uses the phase, so a
// multiple of 2 pi from taking separate principal logs cancels.
__device__ inline rcx resident_rbm_factor(rcx z) {
  const double a = exp(-2.0 * z.re);
  return rc(1.0 + a * cos(-2.0 * z.im), a * sin(-2.0 * z.im));
}

__device__ inline rcx resident_rbm_log_cosh_ratio(rcx a, rcx b) {
  if (a.re <= 0.0) a = rc_neg(a);
  if (b.re <= 0.0) b = rc_neg(b);
  const rcx ratio = rc_div(resident_rbm_factor(a), resident_rbm_factor(b));
  return rc_add(rc_sub(a,b), rc(log(rc_abs(ratio)), atan2(ratio.im, ratio.re)));
}

__device__ inline rcx resident_rbm_hidden_delta(const int* rbm, const rcx* wt,
    const rcx* theta_w, int ns, int H, const int* ri, const int* rj, const int* s,
    int hops, int first, int stride) {
  rcx z = rc(0, 0);
  for (int h = first; h < H; h += stride) {
    rcx t = theta_w[h];
    for (int k = 0; k < hops; ++k)
      t = resident_rbm_hop(rbm, wt, ns, H, h, t, ri[k], rj[k], s[k]);
    z = rc_add(z, resident_rbm_log_cosh_ratio(t, theta_w[h]));
  }
  return z;
}
#endif
