// Latch a bad endpoint even if later moves would overwrite the decision.
extern "C" __global__ void gc_check(const int* decisions, int* error, int walkers) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < (unsigned)walkers && decisions[w] < 0) atomicOr(error, 1);
}

// Normal and pair products use signed one-based orbitals. Apply right to left,
// crossing one fermion per occupied lower orbital in the sorted Fock basis.
__device__ int gc_apply(const int* op, int length, const int* occ, int* y, int orbitals, int* sorted,
    int* changed, int* count) {
  int sign = 1;
  *changed = 0;
  for (int i = 0; i < orbitals; ++i) y[i] = occ[i];
  for (int j = length - 1; j >= 0; --j) {
    if (!op[j]) continue;
    const int id = abs(op[j]) - 1;
    if (y[id] == (op[j] > 0)) return 0;
    for (int i = 0; i < id; ++i) if (y[i]) sign = -sign;
    y[id] ^= 1;
  }
  int n = 0;
  for (int i = 0; i < orbitals; ++i) {
    if (y[i]) sorted[n++] = i;
    if (y[i] != occ[i]) *changed = 1;
  }
  *count = n;
  return sign;
}

// One block per walker. Reuse the proposal row, Pfaffian and projection scratch
// after commit. Accumulate in sweep order without storing the history.
extern "C" __global__ void gc_measure(const int* current, int* candidate,
    const rcx* slater, const int* terms, const double* parameters, int* difference,
    rcx* scratch, int orbitals, int nterms, int nproj, int spin_offset,
    const rcx* weights, int planes, int empty_zero, int spin, int triplet, const int* ops, const rcx* coefficients,
    int nh, int nop, int nlocal, double* sums, int* error,
    const int* index, const double* scale, double* D, double* E, int dim, int samples, int first, rcx* cofactors,
    const double* endpoints, const int* decisions, double* sample_weights,
    int begin, int walkers) {
  const size_t w = begin + blockIdx.x;
  const bool lead = threadIdx.x == 0;
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const int* row = current + w * stride;
  const int* occ = row + 1 + orbitals;
  const int n = row[0];
  int* sorted = candidate + w * stride + 1;
  int* y = sorted + orbitals;
  rcx* A = scratch + w * orbitals * (orbitals + 2);
  const size_t fields = 7 + 2 * (size_t)(nop - nh) + (endpoints != nullptr);
  double* out = sums + w * fields;
  // A separate per-walker tail holds unaveraged one-body values. Only
  // the lead thread reads and writes its row, in operator order.
  rcx* local = reinterpret_cast<rcx*>(sums + walkers * fields) + w * nlocal;
  __shared__ int reorder;
  int up = 0;
  if (lead) {
    reorder = 0;
    int k = 0;
    for (int i = 0; i < orbitals; ++i) if (occ[i]) {
      if (endpoints && row[1+k] != i) reorder = 1;
      sorted[k++] = i;
      up += i < orbitals / 2;
    }
  }
  __syncthreads();
  const rcx ip = gc_ip(sorted, occ, n, slater, orbitals, A, weights, planes, empty_zero, spin, triplet);
  if (lead && (!rc_finite(ip) || rc_zero(ip))) atomicOr(error, 1);
  // saveEleConfigGC uses the last committed amplitude in sampler label
  // order. vmccal_gc.c rebuilds in that same order for the weight, even
  // though operator ratios here use sorted labels. Rejection keeps the old log.
  double weight = 1.;
  if (endpoints) {
    const rcx measured = reorder ? gc_ip(row + 1, occ, n, slater, orbitals, A,
        weights, planes, empty_zero, spin, triplet) : ip;
    const double x = gc_ratio(nullptr, occ, terms, parameters, difference + w*nproj,
                              orbitals, nterms, nproj, spin_offset);
    if (lead) {
      const double saved = endpoints[5 * w + (decisions[w] == 1 ? 2 : 0)];
      weight = exp(2. * (log(rc_abs(measured)) + x) - 2. * (x + saved));
      if (!rc_finite(measured) || rc_zero(measured) || !isfinite(weight)) atomicOr(error, 1);
      out[fields - 1] += weight;
      if (sample_weights) sample_weights[first + w] = weight;
    }
  }
  if (lead) {
    const double sz = up - 0.5 * n;
    out[3] += weight * sz;
    out[4] += weight * sz * sz;
    out[5] += weight * n;
    out[6] += weight * n * n;
  }
  if (D) gc_derivatives(sorted, occ, n, slater, terms, nterms, nproj, spin_offset,
      orbitals, A, ip, weights, planes, index, scale, D, dim, samples, first + w, error,
      cofactors ? cofactors + w * orbitals * (orbitals + 1) : nullptr);
  __shared__ int sign, changed, count;
  rcx energy = rc(0., 0.);
  for (int k = 0; k < nop; ++k) {
    // The offset table precedes the packed products. A leading zero
    // selects a diagonal density pair, Hund pair or grouped exchange.
    const int* op = ops + ops[k];
    const int length = ops[k + 1] - ops[k];
    const int kind = length && op[0] == 0 ? op[1] : 0;
    rcx value = rc(0., 0.);
    if (kind == 4) {
      if (lead) {
        double turns = 0.;
        const rcx* weights = coefficients + op[2];
        for (int j = 0; j < orbitals; ++j) turns += weights[j].re * occ[op[3+j]];
        sincos(6.2831853071795864769 * turns, &value.im, &value.re);
        if (!rc_finite(value)) atomicOr(error, 1);
      }
    } else if (kind == 5) {
      if (lead) value = rc_mul(local[op[2]], rc_conj(local[op[3]]));
    } else if (kind == 1 || kind == 2) {
      const int i = op[2], j = op[3], ns = orbitals / 2;
      value.re = kind == 1
          ? (occ[i] + occ[i + ns]) * (occ[j] + occ[j + ns])
          : occ[i] * occ[j] + occ[i + ns] * occ[j + ns];
    } else {
      const int products = kind == 3 ? 2 : 1;
      for (int part = 0; part < products; ++part) {
        __syncthreads();
        if (lead) sign = gc_apply(kind == 3 ? op + 2 + 4 * part : op,
            kind == 3 ? 4 : length, occ, y, orbitals, sorted, &changed, &count);
        __syncthreads();
        if (!sign) continue;
        rcx term = rc(sign, 0.);
        if (changed) {
          const double ratio = gc_ratio(occ, y, terms, parameters, difference + w * nproj,
                                         orbitals, nterms, nproj, spin_offset);
          const rcx other = gc_ip(sorted, y, count, slater, orbitals, A, weights,
                                   planes, empty_zero, spin, triplet);
          if (lead) term = rc_conj(rc_div(rc_scale(other, sign * exp(ratio)), ip));
        }
        if (lead) value = rc_add(value, term);
      }
    }
    if (lead) {
      if (k < nh) energy = rc_add(energy, rc_mul(coefficients[k], value));
      else {
        const size_t j = 7 + 2 * (size_t)(k - nh);
        if (k - nh < nlocal) local[k - nh] = value;
        out[j] += weight * value.re;
        out[j + 1] += weight * value.im;
      }
    }
  }
  if (lead) {
    if (!rc_finite(energy)) atomicOr(error, 1);
    out[0] += weight * energy.re;
    // C calculateOO_Store accumulates e O, so Re(e O) uses -Im(e)
    // against the imaginary derivative rows, just as in opt/complex.cu.
    if (E) { E[first + w] = energy.re; E[samples + first + w] = -energy.im; }
    out[1] += weight * energy.im;
    out[2] += weight * energy.re * energy.re + weight * energy.im * energy.im;
  }
}

extern "C" __global__ void gc_means(const double* sums, const int* error,
    double* result, int fields, int walkers, double count, int weighted, double* total) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (unsigned)fields) return;
  double sum = 0.;
  if (weighted) count = 0.;
  for (int w = 0; w < walkers; ++w) {
    const double* row = sums + (size_t)w * fields;
    sum += row[i];
    if (weighted) count += row[fields-1];
  }
  if (weighted && i == fields-1) {
    result[i] = count;
    if (total) *total = count;
  } else {
    result[i] = count > 0. ? sum / count : 0.;
  }
  if (i == 0) result[fields] = *error;
}
