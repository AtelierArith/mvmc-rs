// Scaled power-Lanczos guide and measurement primitives. The caller supplies
// d+1 amplitudes Psi ... H^d Psi for d=2 or 3. A zero phase represents a
// node. Keep each phase and log magnitude together through every product.
struct KrylovValue {
  rcx phase;
  double log_abs;
};

struct KrylovPilot {
  double peak, sum;

  __device__ void add(KrylovValue x) {
    if (rc_zero(x.phase)) return;
    double t = 2 * x.log_abs;
    if (sum == 0.0 || t > peak) {
      sum = sum == 0.0 ? 1.0 : sum * exp(peak - t) + 1.0;
      peak = t;
    } else {
      sum += exp(t - peak);
    }
  }

  __device__ double scale(int samples) const {
    return sum == 0.0 ? 0.0 : -0.5 * (peak + log(sum) - log(double(samples)));
  }
};

__device__ double krylov_guide(const KrylovValue* x, int d, const double* scale) {
  // A null scale denotes the pilot. The small prefactor on Psi applies
  // only in that phase. The floor stays positive even at a common node.
  const double eps = 1.0 / (1ULL << 40);
  double g = log(scale ? eps * (d + 1) : eps);
  for (int k = 0; k <= d; ++k) {
    if (rc_zero(x[k].phase)) continue;
    double t = scale ? 2 * (x[k].log_abs + scale[k])
                     : 2 * x[k].log_abs + (k == 0 ? log(eps) : 0.0);
    g = fmax(g, t) + log1p(exp(-fabs(t - g)));
  }
  return g;
}

// The C matrix measurement normalizes each product before taking exp.
// An unweighted outer product can overflow even for bounded moments.
// Use C's packed order S_ij, K_ij, K_ji, H2_ij (i <= j).
__device__ rcx krylov_moment(const KrylovValue* x, const double* scale,
                             double guide, int i, int j, int kind) {
  const int a = kind == 2 ? j : i + (kind == 3);
  const int b = kind == 2 ? i + 1 : j + (kind != 0);
  if (rc_zero(x[a].phase) || rc_zero(x[b].phase)) return rc(0, 0);
  double adjust = 0;
  if (kind == 1) adjust = scale[j] - scale[j+1];
  if (kind == 2) adjust = scale[i] - scale[i+1];
  if (kind == 3) adjust = scale[i] - scale[i+1] + scale[j] - scale[j+1];
  double z = (x[a].log_abs + scale[a]) + (x[b].log_abs + scale[b]) + adjust - guide;
  return rc_mul(rc_scale(rc_conj(x[a].phase), exp(z)), x[b].phase);
}

// For the final chain, a common normalization of coefficients cancels in
// log-density differences and local energies. Normalize Phi and H Phi
// separately so small nonzero denominators remain representable.
__device__ KrylovValue krylov_combine(const KrylovValue* x, const rcx* coeff,
                                      const double* scale, int d) {
  rcx sum = rc(0, 0);
  double peak = 0;
  for (int k = 0; k < d; ++k) {
    if (rc_zero(coeff[k]) || rc_zero(x[k].phase)) continue;
    double mag = rc_abs(coeff[k]);
    double t = x[k].log_abs + (scale[k] + log(mag));
    rcx term = rc_mul(x[k].phase, rc(coeff[k].re / mag, coeff[k].im / mag));
    if (rc_zero(sum)) {
      sum = term;
      peak = t;
    } else if (t > peak) {
      sum = rc_add(rc_scale(sum, exp(peak - t)), term);
      peak = t;
    } else {
      sum = rc_add(sum, rc_scale(term, exp(t - peak)));
    }
  }
  if (rc_zero(sum)) return {sum, log(0.0)};
  double mag = rc_abs(sum);
  return {rc(sum.re / mag, sum.im / mag), peak + log(mag)};
}
