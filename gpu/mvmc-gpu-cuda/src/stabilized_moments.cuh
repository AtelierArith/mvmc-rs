// Scaled power-Lanczos guide and measurement primitives. The caller supplies
// d+1 amplitudes Psi ... H^d Psi for d=2 or 3. A zero phase represents a
// node. Keep each phase and log magnitude together through every product.
struct KrylovValue {
  rcx phase;
  double log_abs;
#ifdef CANONICAL_BOUNDS
  double log_error;
#endif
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

  // Use future energy slots as scratch until combine_stabilized_pilot.
  // Slot 3 is also the GC particle count, so the sums start at slot 4.
  __device__ void save(double* output, int k) const {
    output[k] = sum == 0. ? log(0.) : peak;
    output[4+k] = sum;
  }

  __device__ double scale(int samples) const {
    return sum == 0.0 ? 0.0 : -0.5 * (peak + log(sum) - log(double(samples)));
  }
};

__device__ double krylov_guide(const KrylovValue* x, int d, const double* scale, bool independent = false) {
  // A null scale denotes the pilot. The small prefactor on Psi applies
  // only in that phase. The floor stays positive even at a common node.
  const double eps = 1.0 / (1ULL << 40);
  double g = log(scale && !independent ? eps * (d + 1) : eps);
  for (int k = 0; k <= d; ++k) {
    if (rc_zero(x[k].phase)) continue;
    double t = scale ? 2 * (x[k].log_abs + scale[k])
                     : 2 * x[k].log_abs + (k == 0 ? log(eps) : 0.0);
    g = fmax(g, t) + log1p(exp(-fabs(t - g)));
  }
  return g;
}

// Compensate each chain's local block before reducing across chains.
// C krylov_streaming_statistics.c compares component magnitudes separately.
// power_lanczos_independent_driver.c uses one complex norm comparison.
struct KrylovBlockSum {
  rcx sum = {}, correction = {};

  __device__ static double residual(double a, double b, double next) {
    return fabs(a) >= fabs(b) ? (a-next)+b : (b-next)+a;
  }

  __device__ void add(rcx term, bool independent) {
    const rcx next = rc_add(sum, term);
    const rcx delta = independent
        ? (rc_abs(sum) >= rc_abs(term)
           ? rc_add(rc_sub(sum, next), term) : rc_add(rc_sub(term, next), sum))
        : rc(residual(sum.re, term.re, next.re), residual(sum.im, term.im, next.im));
    correction = rc_add(correction, delta);
    sum = next;
  }

  __device__ rcx value() const { return rc_add(sum, correction); }
};

// The C matrix measurement normalizes each product before taking exp.
// An unweighted outer product can overflow even for bounded moments.
// The basis is (Psi ... H^(d-1) Psi), and H shifts its index by one.
__device__ rcx krylov_moment(const KrylovValue* x, const double* scale,
                             double guide, int i, int j, int kind, int shift) {
  const int a = i + shift * (kind == 2);
  const int b = j + shift * (kind != 0);
  if (rc_zero(x[a].phase) || rc_zero(x[b].phase)) return rc(0, 0);
  double adjust = 0;
  if (shift == 1 && kind == 1) adjust = scale[j] - scale[j+1];
  if (shift == 1 && kind == 2) adjust = scale[i] - scale[i+1] + scale[j] - scale[j+1];
  double z = shift == 2 ? x[a].log_abs + x[b].log_abs - guide
      : (x[a].log_abs + scale[a]) + (x[b].log_abs + scale[b]) + adjust - guide;
  return rc_mul(rc_scale(rc_conj(x[a].phase), exp(z)), x[b].phase);
}

// Add terms after applying coefficients in log scale. Both H^k and
// the final trial wave function can involve widely separated exponents.
struct KrylovSum {
  KrylovBlockSum center;
  double peak = log(0.);

  // The streamed traversal cannot revisit an arbitrary row without
  // recomputing its children. Keep both parts at the running maximum,
  // including when the uncorrected subtotal cancels.
  __device__ void add(KrylovValue x, rcx coeff, double scale, bool independent = false) {
    if (rc_zero(coeff) || rc_zero(x.phase)) return;
    const double mag = rc_abs(coeff);
    const double t = x.log_abs + (scale + log(mag));
    const rcx term = rc_mul(x.phase, rc(coeff.re / mag, coeff.im / mag));
    if (t > peak) {
      const double factor = exp(peak-t);
      center.sum = rc_scale(center.sum, factor);
      center.correction = rc_scale(center.correction, factor);
      peak = t;
    }
    center.add(rc_scale(term, exp(t-peak)), independent);
  }

  __device__ KrylovValue value() const {
    const rcx sum = center.value();
    if (rc_zero(sum)) return {sum, log(0.0)};
    const double mag = rc_abs(sum);
    return {rc(sum.re / mag, sum.im / mag), peak + log(mag)};
  }
};
