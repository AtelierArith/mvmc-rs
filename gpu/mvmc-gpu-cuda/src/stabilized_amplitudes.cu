using CanonicalWord = unsigned long long;
using CanonicalBits = Occupation<canonical_side>;
// One block cooperates on a single endpoint. Thread zero owns the log scale.
__device__ KrylovValue canonical_base(const double* planes, int nq, int ns, const CanonicalBits& bits,
                                          rcx* scratch = nullptr, bool independent = false) {
  const int tid = threadIdx.x, side = 2*ns;
  int sites[canonical_side], n = 0;
  for (int s = 0; s < side; ++s) if (bits.occupied(s)) sites[n++] = s;
  __shared__ rcx local[canonical_shared*canonical_shared];
  rcx* A = n > canonical_shared ? scratch : local;
  CanonicalSum sum;
  const StabilizedPlanes batch = {reinterpret_cast<const rcx*>(planes), side, nq};
  for (int q = 0; q < nq; ++q) {
    for (int k = tid; k < n*n; k += blockDim.x) {
      // Reversal contributes (-1)^ne, the orientation factor used by
      // CPU Amplitude::pfaffian for the negated occupied block.
      int i = sites[n-1-k%n], j = sites[n-1-k/n];
      A[k] = rc_neg(batch.element(q, i, j));
    }
    __syncthreads();
    double scale;
    rcx pf = stabilized_pfaffian<canonical_side>(A, n, &scale);
    if (tid == 0 && !rc_zero(pf))
      sum.add({pf, scale, scale + log((n/2)*krylov_round)}, batch.weight(q), 0.);
    __syncthreads();
  }
  return sum.value(independent);
}

// The host validates 2 <= ns <= canonical_side / 2. Each warp handles a single Fock key.
extern "C" __global__ void stabilized_base(
    const double* model, int nq, int ns, int stride, int spin, int independent, const double* masks, KrylovValue* table) {
  const int key = blockIdx.x;
  if (threadIdx.x < 4) table[4*key + threadIdx.x] = {rc(0, 0), log(0.)};
  __syncthreads();
  const unsigned up = unsigned(masks[key % stride]);
  const unsigned down = spin ? ((1ULL << ns)-1) ^ up : unsigned(masks[key / stride]);
  const CanonicalBits bits = {{up | (CanonicalWord(down) << ns)}};
  const int keys = spin ? stride : stride * stride;
  KrylovValue psi = canonical_base(model + keys, nq, ns, bits, nullptr, independent);
  if (!threadIdx.x) {
    canonical_project(psi, model[key]);
    table[key * 4] = psi;
  }
}

// Each sparse row retains the shared canonical visitor's operator order.
__device__ KrylovValue stabilized_row(const double* rows, int keys, int key,
                                      const KrylovValue* table, int k, bool independent = false) {
  CanonicalSum sum;
  for (int j = int(rows[key]); j < int(rows[key+1]); ++j) {
    const double* entry = rows + keys + 1 + 3*j;
    sum.add(table[4*int(entry[0])+k], rc(entry[1], entry[2]), 0);
  }
  return sum.value(independent);
}

// One launch per level on the tenferro stream supplies the grid-wide
// dependency between successive powers. Rows within a level are independent.
extern "C" __global__ void stabilized_powers(
    const double* model, int nq, int ns, int keys, int independent, int level, KrylovValue* table) {
  const int key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key >= keys) return;
  const double* rows = model + keys + 2ULL*(4*ns*ns+1)*nq;
  if (!independent) {
    table[4*key+level+1] = stabilized_row(rows, keys, key, table, level);
  } else if (level == 0) {
    const double* prime = rows + keys + 1 + 3*int(rows[keys]);
    table[4*key+1] = stabilized_row(prime, keys, key, table, 0, true);
  } else {
    for (int k = 0; k < 2; ++k)
      table[4*key+2+k] = stabilized_row(rows, keys, key, table, k, true);
  }
}
