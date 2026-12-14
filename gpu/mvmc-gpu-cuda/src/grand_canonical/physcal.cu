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
    const int* index, const double* scale, double* D, double* E, int dim, int samples, int first) {
  const size_t w = blockIdx.x;
  const bool lead = threadIdx.x == 0;
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const int* row = current + w * stride;
  const int* occ = row + 1 + orbitals;
  const int n = row[0];
  int* sorted = candidate + w * stride + 1;
  int* y = sorted + orbitals;
  rcx* A = scratch + w * orbitals * (orbitals + 2);
  double* out = sums + w * (7 + 2 * (size_t)(nop - nh));
  // A separate per-walker tail holds unaveraged one-body values. Only
  // the lead thread reads and writes its row, in operator order.
  rcx* local = reinterpret_cast<rcx*>(sums + gridDim.x * (7 + 2 * (size_t)(nop - nh))) + w * nlocal;
  if (lead) {
    int up = 0, k = 0;
    for (int i = 0; i < orbitals; ++i) if (occ[i]) {
      sorted[k++] = i;
      up += i < orbitals / 2;
    }
    const double sz = up - 0.5 * n;
    out[3] += sz;
    out[4] += sz * sz;
    out[5] += n;
    out[6] += (double)n * n;
  }
  __syncthreads();
  const rcx ip = gc_ip(sorted, occ, n, slater, orbitals, A, weights, planes, empty_zero, spin, triplet);
  if (lead && (!rc_finite(ip) || rc_zero(ip))) atomicOr(error, 1);
  if (D) gc_derivatives(sorted, occ, n, slater, terms, nterms, nproj, spin_offset,
      orbitals, A, ip, weights, planes, index, scale, D, dim, samples, first + w, error);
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
        out[j] += value.re;
        out[j + 1] += value.im;
      }
    }
  }
  if (lead) {
    out[0] += energy.re;
    // C calculateOO_Store accumulates e O, so Re(e O) uses -Im(e)
    // against the imaginary derivative rows, just as in opt/complex.cu.
    if (E) { E[first + w] = energy.re; E[samples + first + w] = -energy.im; }
    out[1] += energy.im;
    out[2] += energy.re * energy.re + energy.im * energy.im;
  }
}

extern "C" __global__ void gc_means(const double* sums, const int* error,
    double* result, int fields, int walkers, double count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (unsigned)fields) return;
  double sum = 0.;
  for (int w = 0; w < walkers; ++w) sum += sums[(size_t)w * fields + i];
  result[i] = sum / count;
  if (i == 0) result[fields] = *error;
}
