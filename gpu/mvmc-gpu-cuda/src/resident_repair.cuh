// Real first-step Lanczos only. One CTA owns each walker's history.
// The first eight words are bin-wide counters, updated by CTA leaders.
struct RepairHistory {
  double *reference, *minimum, *old, *mask;
  unsigned long long *counts;
  int size;

  __device__ RepairHistory(double *storage, int w, int nq, int logging) {
    size = nq;
    counts = logging ? reinterpret_cast<unsigned long long*>(storage) : nullptr;
    if (storage) {
      reference = storage + 8 + (size_t)w * 4 * nq;
      minimum = reference + nq;
      old = minimum + nq;
      mask = old + nq;
    }
  }
  __device__ void count(int index) {
    if (counts) atomicAdd(counts + index, 1ULL);
  }
  __device__ double maximum(const double *p) {
    double m = 0;
    for (int q = 0; q < size; ++q) m = fmax(m, fabs(p[q]));
    return m;
  }
  __device__ double kappa(double p, double m) {
    return m > 0 && isfinite(m) && isfinite(p) ? fabs(p) / m : 0.;
  }
  __device__ void reset(const double *pf) {
    const double m = maximum(pf);
    for (int q = 0; q < size; ++q)
      reference[q] = minimum[q] = kappa(pf[q], m);
  }
  __device__ bool select(const double *pf, const double *proposal) {
    const double a = maximum(old), b = maximum(proposal), c = maximum(pf);
    bool finite = true, any = false;
    for (int q = 0; q < size; ++q)
      finite &= isfinite(old[q]) && isfinite(proposal[q]);
    for (int q = 0; q < size; ++q) {
      const double x = kappa(old[q], a), y = kappa(proposal[q], b), z = kappa(pf[q], c);
      if (finite) minimum[q] = fmin(minimum[q], x);
      const bool grown = reference[q] <= 0 || z > 1000 * reference[q];
      const bool step = finite && y > 1000 * x;
      const bool low = finite && y > 1000 * minimum[q];
      mask[q] = grown + 2 * step + 4 * low;
      if (mask[q]) {
        reference[q] = z; // C retains the value before refactorization.
        any = true;
        count(1);
        if (grown) count(2);
        if (step) count(3);
        if (low) count(4);
      }
    }
    if (any) count(0);
    return any;
  }
  __device__ void finish(const double *pf) {
    const double m = maximum(pf);
    for (int q = 0; q < size; ++q) {
      const double k = kappa(pf[q], m);
      if (mask[q] || k < minimum[q]) minimum[q] = k;
    }
  }
};

__device__ double repair_log_ip(const double *pf, const double *weights, int nq) {
  double ip = 0.;
  for (int q = 0; q < nq; ++q) ip = __dadd_rn(ip, __dmul_rn(weights[q], pf[q]));
  return log(fabs(ip));
}
