// Start from empty rows. Preserve the order of C's draws without replacement.
extern "C" __global__ void gc_start(int* current, const unsigned* tape,
    int orbitals, int n, int walkers) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= (unsigned)walkers) return;
  int* row = current + w * (1 + 2 * (size_t)orbitals);
  int* occ = row + 1 + orbitals;
  row[0] = n;
  for (int i = 0; i < n; ++i) {
    const int k = tape[(size_t)w * n + i] % (unsigned)(orbitals - i);
    const int id = find_empty(occ, orbitals, k);
    row[1 + i] = id;
    occ[id] = 1;
  }
}

// Latch a bad endpoint even if later moves would overwrite the decision.
extern "C" __global__ void gc_check(const int* decisions, int* error, int walkers) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < (unsigned)walkers && decisions[w] < 0) atomicExch(error, 1);
}

// Normal products use signed one-based orbitals. Apply right to left,
// crossing one fermion per occupied lower orbital in the sorted Fock basis.
__device__ int gc_apply(const int* op, const int* occ, int* y, int orbitals, int* sorted,
    int* changed) {
  int sign = 1;
  *changed = 0;
  for (int i = 0; i < orbitals; ++i) y[i] = occ[i];
  for (int j = 3; j >= 0; --j) {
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
  return sign;
}

// One block per walker. Reuse the proposal row, Pfaffian and projection scratch
// after commit. Accumulate in sweep order without storing the history.
extern "C" __global__ void gc_measure(const int* current, int* candidate,
    const rcx* slater, const int* terms, const double* parameters, int* difference,
    rcx* scratch, int orbitals, int nterms, int nproj, int spin_offset,
    double weight_re, double weight_im, const int* ops, const rcx* coefficients,
    int nh, int nop, double* sums, int* error) {
  const size_t w = blockIdx.x;
  const bool lead = threadIdx.x == 0;
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const int* row = current + w * stride;
  const int* occ = row + 1 + orbitals;
  const int n = row[0];
  int* sorted = candidate + w * stride + 1;
  int* y = sorted + orbitals;
  rcx* A = scratch + w * orbitals * (orbitals + 2);
  rcx* vec = A + (size_t)orbitals * orbitals;
  double* out = sums + w * (7 + 2 * (size_t)(nop - nh));
  const rcx weight = rc(weight_re, weight_im);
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
  rc_gather(A, sorted, n, -1, -1, slater, 0, orbitals);
  const rcx ip = rc_mul(weight, n ? rc_block_pfaffian(A, n, vec, vec + n) : rc(1., 0.));
  if (lead && (!rc_finite(ip) || rc_zero(ip))) atomicExch(error, 1);
  __shared__ int sign, changed;
  rcx energy = rc(0., 0.);
  for (int k = 0; k < nop; ++k) {
    __syncthreads();
    if (lead) sign = gc_apply(ops + 4 * (size_t)k, occ, y, orbitals, sorted, &changed);
    __syncthreads();
    if (!sign) continue;
    rcx value = rc(sign, 0.);
    if (changed) {
      const double log_ratio = gc_ratio(occ, y, terms, parameters, difference + w * nproj,
                                        orbitals, nterms, nproj, spin_offset);
      rc_gather(A, sorted, n, -1, -1, slater, 0, orbitals);
      const rcx other = rc_mul(weight, rc_block_pfaffian(A, n, vec, vec + n));
      if (lead) value = rc_conj(rc_div(rc_scale(other, sign * exp(log_ratio)), ip));
    }
    if (lead) {
      if (k < nh) energy = rc_add(energy, rc_mul(coefficients[k], value));
      else {
        const size_t j = 7 + 2 * (size_t)(k - nh);
        out[j] += value.re;
        out[j + 1] += value.im;
      }
    }
  }
  if (lead) {
    out[0] += energy.re;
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
