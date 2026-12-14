// The four-site canonical sector has only 36 occupied sets. Use one warp
// for each key and the resident Pfaffian kernel on its sorted Fock basis.
extern "C" __global__ void stabilized_base(const double* model, int nq, KrylovValue* table) {
  const int key = blockIdx.x;
  if (threadIdx.x < 4) table[4*key + threadIdx.x] = {rc(0, 0), log(0.)};
  __syncthreads();
  if (__popc(key & 15) != 2 || __popc(key >> 4) != 2) return;
  const int tid = threadIdx.x;
  int sites[4], n = 0;
  for (int s = 0; s < 8; ++s) if (key & (1 << s)) sites[n++] = s;
  __shared__ rcx A[16], tau[4], u[4];
  KrylovSum sum = {};
  for (int q = 0; q < nq; ++q) {
    const rcx* plane = reinterpret_cast<const rcx*>(model + 8) + q * 65;
    if (tid < 16) {
      // Reverse both axes so the resident lower elimination starts at
      // the last occupied column. Four reversed indices have even parity.
      int i = sites[3 - tid % 4], j = sites[3 - tid / 4];
      A[tid] = rc_neg(plane[8 * i + j]);
    }
    __syncthreads();
    rcx pf = rc_block_pfaffian(A, 4, tau, u);
    if (tid == 0) sum.add({rc(1, 0), 0}, rc_mul(pf, plane[64]), 0);
  }
  if (tid == 0) {
    KrylovValue psi = sum.value();
    const int pairs = key & (key >> 4);
    double projection = 0;
    for (int s = 0; s < 4; ++s) if (pairs & (1 << s)) projection += model[s];
    psi.log_abs += projection;
    table[key * 4] = psi;
  }
}

// Apply rows prepared by the shared canonical visitor. Store the basis
// followed by its physical image for independent first-step operators.
__device__ KrylovValue stabilized_row(const double* rows, int key,
                                      const KrylovValue* table, int k, double diag) {
  KrylovSum sum = {};
  for (int j = int(rows[key]); j < int(rows[key+1]); ++j) {
    const double* entry = rows + 257 + 3*j;
    sum.add(table[4*int(entry[0])+k], rc(entry[1], entry[2]), 0);
  }
  sum.add(table[4*key+k], rc(diag, 0), 0);
  return sum.value();
}

extern "C" __global__ void stabilized_powers(
    const double* model, int nq, int independent, int d, KrylovValue* table) {
  const int key = threadIdx.x;
  const bool active = __popc(key & 15) == 2 && __popc(key >> 4) == 2;
  const double* rows = model + 8 + 130 * nq;
  if (independent) {
    const double* prime = rows + 257 + 3*int(rows[256]);
    if (active) table[4*key+1] = stabilized_row(prime, key, table, 0, 0.);
    __syncthreads();
    if (active) for (int k = 0; k < 2; ++k)
      table[4*key+2+k] = stabilized_row(rows, key, table, k, 0.);
    return;
  }
  double diag = 0;
  const int pairs = key & (key >> 4);
  for (int s = 0; s < 4; ++s) if (pairs & (1 << s)) diag += model[4+s];
  for (int k = 0; k < d; ++k) {
    if (active) table[4*key+k+1] = stabilized_row(rows, key, table, k, diag);
    __syncthreads();
  }
}
