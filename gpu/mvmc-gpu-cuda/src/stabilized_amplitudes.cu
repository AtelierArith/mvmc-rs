using CanonicalWord = unsigned long long;
// C packs all up orbitals followed by all down orbitals, without padding
// between spins. Only the last word may have unused high bits.
struct CanonicalBits {
  CanonicalWord word[(canonical_side+63)/64];

  __device__ bool occupied(int i) const { return (word[i/64] >> (i%64)) & 1; }
  __device__ void flip(int i) { word[i/64] ^= 1ULL << (i%64); }
  __device__ int below(int i) const {
    int count = __popcll(word[i/64] & ((1ULL << (i%64))-1));
    for (int w = 0; w < i/64; ++w) count += __popcll(word[w]);
    return count;
  }
};

// One warp cooperates on a single endpoint. Lane zero owns the log scale.
__device__ KrylovValue canonical_base(const double* planes, int nq, int ns, const CanonicalBits& bits,
                                          rcx* scratch = nullptr) {
  const int tid = threadIdx.x, side = 2*ns;
  int sites[canonical_side], n = 0;
  for (int s = 0; s < side; ++s) if (bits.occupied(s)) sites[n++] = s;
  __shared__ rcx local[canonical_shared*canonical_shared], tau[canonical_side], u[canonical_side];
  rcx* A = n > canonical_shared ? scratch : local;
  KrylovSum sum = {};
  for (int q = 0; q < nq; ++q) {
    const rcx* plane = reinterpret_cast<const rcx*>(planes) + (size_t)q * (side*side+1);
    for (int k = tid; k < n*n; k += blockDim.x) {
      // Reversal contributes (-1)^ne, the orientation factor used by
      // CPU Amplitude::pfaffian for the negated occupied block.
      int i = sites[n-1-k%n], j = sites[n-1-k/n];
      A[k] = rc_neg(plane[side*i+j]);
    }
    __syncthreads();
    double scale;
    rcx pf = rc_block_pfaffian_unblocked(A, n, tau, u, &scale);
    if (tid == 0) sum.add({pf, scale}, plane[side*side], 0.);
    __syncthreads();
  }
  return sum.value();
}

// The host validates 2 <= ns <= canonical_side / 2. Each warp handles a single Fock key.
extern "C" __global__ void stabilized_base(
    const double* model, int nq, int ns, int stride, int spin, const double* masks, KrylovValue* table) {
  const int key = blockIdx.x;
  if (threadIdx.x < 4) table[4*key + threadIdx.x] = {rc(0, 0), log(0.)};
  __syncthreads();
  const unsigned up = unsigned(masks[key % stride]);
  const unsigned down = spin ? ((1ULL << ns)-1) ^ up : unsigned(masks[key / stride]);
  const CanonicalBits bits = {{up | (CanonicalWord(down) << ns)}};
  const int keys = spin ? stride : stride * stride;
  KrylovValue psi = canonical_base(model + 2*keys, nq, ns, bits);
  if (!threadIdx.x) {
    psi.log_abs += model[2*key];
    table[key * 4] = psi;
  }
}

// Each sparse row retains the shared canonical visitor's operator order.
__device__ KrylovValue stabilized_row(const double* rows, int keys, int key,
                                      const KrylovValue* table, int k, double diag) {
  KrylovSum sum = {};
  for (int j = int(rows[key]); j < int(rows[key+1]); ++j) {
    const double* entry = rows + keys + 1 + 3*j;
    sum.add(table[4*int(entry[0])+k], rc(entry[1], entry[2]), 0);
  }
  sum.add(table[4*key+k], rc(diag, 0), 0);
  return sum.value();
}

// One launch per level on the tenferro stream supplies the grid-wide
// dependency between successive powers. Rows within a level are independent.
extern "C" __global__ void stabilized_powers(
    const double* model, int nq, int ns, int keys, int independent, int level, KrylovValue* table) {
  const int key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key >= keys) return;
  const double* rows = model + 2*keys + 2ULL*(4*ns*ns+1)*nq;
  if (!independent) {
    table[4*key+level+1] = stabilized_row(rows, keys, key, table, level, model[2*key+1]);
  } else if (level == 0) {
    const double* prime = rows + keys + 1 + 3*int(rows[keys]);
    table[4*key+1] = stabilized_row(prime, keys, key, table, 0, 0.);
  } else {
    for (int k = 0; k < 2; ++k)
      table[4*key+2+k] = stabilized_row(rows, keys, key, table, k, 0.);
  }
}
