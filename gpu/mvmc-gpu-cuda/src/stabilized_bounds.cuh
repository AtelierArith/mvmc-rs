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

  __device__ KrylovValue value() const {
    KrylovValue x = center.value();
    x.log_error = error;
    if (isfinite(error) && x.log_abs <= error) {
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

// power_lanczos_independent.c:147-214 uses a different accumulator
// for the physical images H Psi and H H' Psi. A cancelled stream keeps
// its error radius, including when the compensated center is zero.
struct IndependentImage {
  rcx sum = {}, correction = {};
  double peak = log(0.), error = log(0.);

  __device__ void add(KrylovValue x, rcx weight, double scale) {
    if (rc_zero(weight)) return;
    const double mag = rc_abs(weight), w = log(mag) + scale;
    error = radius_sum(error, w + radius_sum(x.log_error, x.log_abs + log(krylov_round)));
    if (rc_zero(x.phase)) return;
    const double t = x.log_abs + w;
    const rcx phase = rc_mul(x.phase, rc(weight.re/mag, weight.im/mag));
    if (t > peak) {
      const double factor = exp(peak-t);
      sum = rc_scale(sum, factor);
      correction = rc_scale(correction, factor);
      peak = t;
    }
    const rcx term = rc_scale(phase, exp(t-peak));
    const rcx next = rc_add(sum, term);
    const rcx residual = rc_abs(sum) >= rc_abs(term)
      ? rc_add(rc_sub(sum, next), term) : rc_add(rc_sub(term, next), sum);
    correction = rc_add(correction, residual);
    sum = next;
  }

  __device__ KrylovValue value() const {
    const rcx z = rc_add(sum, correction);
    const double mag = rc_abs(z);
    if (!mag) return {rc(0.,0.),log(0.),error};
    const double t = peak + log(mag);
    return {rc(z.re/mag,z.im/mag),t,radius_sum(error, t + log(4*krylov_round))};
  }
};

// -inf is a structural node, NaN is an unresolved trial. The bootstrap
// retries either. A proposal at the latter must stop the final chain.
__device__ double canonical_density(KrylovValue p, KrylovValue h, bool independent = false) {
  // Independent chains also reject unresolved Phi as a node.
  if (rc_zero(p.phase)) return !independent && isfinite(p.log_error) ? nan("") : log(0.);
  if (rc_zero(h.phase) && isfinite(h.log_error)) return nan("");
  return 2*p.log_abs;
}

// Julia-mVMC #140. Only certify an identically vanishing physical row
// when every applicable string has the same endpoint and every component
// addition is exact. A small or rounded residual is insufficient.
template<class Key> struct ExactRow {
  Key dest = {};
  rcx total = {};
  bool seen = false, exact = true;

  __device__ void component(double& a, double b) {
    const double s = a + b;
    const double y = s - a;
    const double residual = (a - (s-y)) + (b-y);
    exact &= isfinite(s) && residual == 0.;
    a = s;
  }
  __device__ void add(const Key& key, rcx weight) {
    if (!seen) dest = key;
    seen = true;
    exact &= dest == key;
    component(total.re, weight.re);
    component(total.im, weight.im);
  }
  __device__ bool zero() const { return seen && exact && rc_zero(total); }
};
