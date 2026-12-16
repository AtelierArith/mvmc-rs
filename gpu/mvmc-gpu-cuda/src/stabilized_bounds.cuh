// C 1.5.0 absolute_pfaffian.c: each product and ordered sum contributes
// 32 unit epsilons. Keep a separate absolute radius even at a zero center.
constexpr double krylov_round = 32. / (1ULL << 52);
__device__ double radius_sum(double a, double b) {
  return a == log(0.) ? b : b == log(0.) ? a : fmax(a,b) + log1p(exp(-fabs(a-b)));
}

struct CanonicalSum {
  KrylovSum center = {};
  double error = log(0.);

  __device__ void add(KrylovValue x, rcx weight, double scale) {
    if (rc_zero(weight)) return;
    center.add(x, weight, scale);
    const double w = scale + log(rc_abs(weight));
    // Multiplication by the exact coefficient, then addition to the row.
    const double term = radius_sum(x.log_error, x.log_abs + log(2*krylov_round));
    error = radius_sum(error, term + w);
  }

  __device__ KrylovValue value(bool independent = false) const {
    KrylovValue x = center.value();
    x.log_error = error;
    if (!independent && isfinite(error) && x.log_abs <= error) {
      x.log_error = radius_sum(error,x.log_abs);
      x.phase = rc(0.,0.);
      x.log_abs = log(0.);
    }
    return x;
  }
};

__device__ void canonical_project(KrylovValue& x, double projection) {
  if (projection == 0.) return;
  x.log_error = radius_sum(x.log_error, x.log_abs + log(krylov_round)) + projection;
  x.log_abs += projection;
}

__device__ KrylovValue canonical_combine(const KrylovValue* x, const rcx* coeff,
                                         const double* scale, int d) {
  CanonicalSum total;
  for (int k = 0; k < d; ++k) total.add(x[k], coeff[k], scale[k]);
  return total.value();
}

// -inf is a structural node, NaN is an unresolved trial. The bootstrap
// retries either. A proposal at the latter must stop the final chain.
__device__ double canonical_density(KrylovValue p, KrylovValue h) {
  if (rc_zero(p.phase)) return isfinite(p.log_error) ? nan("") : log(0.);
  if (rc_zero(h.phase) && isfinite(h.log_error)) return nan("");
  return 2*p.log_abs;
}
