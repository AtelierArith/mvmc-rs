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

// Apply H in the sorted occupation basis. One block evaluates every
// balanced key, so a block barrier separates consecutive powers.
extern "C" __global__ void stabilized_powers(
    const double* model, int nq, int nt, int d, KrylovValue* table) {
  const int key = threadIdx.x;
  const bool active = __popc(key & 15) == 2 && __popc(key >> 4) == 2;
  double diag = 0;
  const int pairs = key & (key >> 4);
  for (int s = 0; s < 4; ++s) if (pairs & (1 << s)) diag += model[4+s];
  for (int k = 0; k < d; ++k) {
    if (active) {
      KrylovSum sum = {};
      const double* t = model + 8 + 130 * nq;
      for (int j = 0; j < nt; ++j, t += 4) {
        // Apply the adjoint of c^+_a c_b to the bra. The two population
        // counts also handle diagonal transfer terms (a == b).
        const int a = 1 << int(t[0]), b = 1 << int(t[1]);
        const int removed = key ^ a;
        if (!(key & a) || (removed & b)) continue;
        int parity = __popc(key & (a-1)) + __popc(removed & (b-1));
        rcx weight = rc(t[2], t[3]);
        sum.add(table[4*(removed | b)+k], (parity & 1) ? weight : rc_neg(weight), 0);
      }
      sum.add(table[4*key+k], rc(diag, 0), 0);
      table[4*key+k+1] = sum.value();
    }
    __syncthreads();
  }
}
