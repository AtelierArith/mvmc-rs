// The host validates 2 <= ns <= canonical_side / 2. Each warp handles a single Fock key.
__device__ bool canonical_key(int key, int ns, int ne) {
  return __popc(key & ((1 << ns)-1)) == ne && __popc(key >> ns) == ne;
}

extern "C" __global__ void stabilized_base(
    const double* model, int nq, int ns, int ne, KrylovValue* table) {
  const int key = blockIdx.x;
  if (threadIdx.x < 4) table[4*key + threadIdx.x] = {rc(0, 0), log(0.)};
  __syncthreads();
  if (!canonical_key(key, ns, ne)) return;
  const int tid = threadIdx.x, side = 2*ns, keys = 1 << side;
  int sites[canonical_side], n = 0;
  for (int s = 0; s < side; ++s) if (key & (1 << s)) sites[n++] = s;
  __shared__ rcx A[canonical_side*canonical_side], tau[canonical_side], u[canonical_side];
  KrylovSum sum = {};
  for (int q = 0; q < nq; ++q) {
    const rcx* plane = reinterpret_cast<const rcx*>(model + 2*keys) + q * (side*side+1);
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
  if (tid == 0) {
    KrylovValue psi = sum.value();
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

extern "C" __global__ void stabilized_powers(
    const double* model, int nq, int ns, int ne, int independent, int d, KrylovValue* table) {
  const int keys = 1 << (2*ns);
  const double* rows = model + 2*keys + 2*(4*ns*ns+1)*nq;
  if (independent) {
    const double* prime = rows + keys + 1 + 3*int(rows[keys]);
    for (int key = threadIdx.x; key < keys; key += blockDim.x)
      if (canonical_key(key, ns, ne))
        table[4*key+1] = stabilized_row(prime, keys, key, table, 0, 0.);
    __syncthreads();
    for (int key = threadIdx.x; key < keys; key += blockDim.x)
      if (canonical_key(key, ns, ne)) for (int k = 0; k < 2; ++k)
        table[4*key+2+k] = stabilized_row(rows, keys, key, table, k, 0.);
    return;
  }
  for (int k = 0; k < d; ++k) {
    for (int key = threadIdx.x; key < keys; key += blockDim.x)
      if (canonical_key(key, ns, ne))
        table[4*key+k+1] = stabilized_row(rows, keys, key, table, k, model[2*key+1]);
    __syncthreads();
  }
}
