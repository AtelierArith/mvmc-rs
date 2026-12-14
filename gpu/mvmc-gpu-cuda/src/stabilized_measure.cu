// Four-site validation driver for the canonical C fixtures. All 36
// configurations have C Krylov values, but no guide or sample is supplied.
// The fitted coefficients bypass only the GEVP. One block owns the chain.
extern "C" __global__ void measure_stabilized(
    int d, const double* input, unsigned long long* trace, double* result) {
  using Word = StabilizedRng::Word;
  const Word seed = (2468ULL << 32) ^ 2 ^ 0x504c534c494d5631ULL;
  const StabilizedSector sector{4, 2, false};
  const rcx* coeff = reinterpret_cast<const rcx*>(input);
  const KrylovValue* table = reinterpret_cast<const KrylovValue*>(input + 6);
  rcx* matrix = reinterpret_cast<rcx*>(result + 8);
  const int tid = threadIdx.x;
  const bool balanced = __popc(tid & 15) == 2 && __popc(tid >> 4) == 2;
  const KrylovValue* x = table + 4 * tid;
  __shared__ double guide[256], density[256], scales[4];
  __shared__ rcx local[256];
  __shared__ int samples[256];
  int occ[8], trial[8];
  StabilizedRng chain(seed, 0, 0x504c434f45464631ULL);
  if (balanced) guide[tid] = krylov_guide(x, d, nullptr);
  __syncthreads();
  if (tid == 0) {
    StabilizedRng bootstrap(seed, 0, 0x504c424f4f545354ULL);
    sector.initial(bootstrap, occ);
    KrylovPilot pilot[4] = {};
    for (int step = 0; step < 384; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[mask4(occ)], guide[mask4(trial)]);
      if (step >= 128) {
        for (int k = 0; k <= d; ++k) pilot[k].add(table[4 * mask4(occ) + k]);
      }
    }
    for (int k = 0; k < 4; ++k) result[k] = scales[k] = pilot[k].scale(256);
  }
  __syncthreads();
  if (balanced) {
    guide[tid] = krylov_guide(x, d, scales);
    KrylovValue p = krylov_combine(x, coeff, scales, d);
    KrylovValue h = krylov_combine(x + 1, coeff, scales, d);
    density[tid] = 2 * p.log_abs;
    local[tid] = rc_zero(p.phase) ? rc(0, 0)
        : rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
  }
  __syncthreads();
  if (tid == 0) {
    StabilizedRng final_rng(seed, 0, 0x504c46494e414c31ULL);
    rcx sum = rc(0, 0);
    for (int phase = 0; phase < 2; ++phase) {
      auto& rng = phase ? final_rng : chain;
      const double* log_weight = phase ? density : guide;
      if (phase) {
        for (int attempt = 0; attempt < 1024; ++attempt) {
          sector.initial(rng, occ);
          if (isfinite(density[mask4(occ)])) break;
        }
        if (!isfinite(density[mask4(occ)])) sum = rc(log(0.0), log(0.0));
      }
      for (int step = 1; step <= 1152; ++step) {
        double u = sector.propose(rng, occ, trial);
        sector.commit(occ, trial, u, log_weight[mask4(occ)], log_weight[mask4(trial)]);
        if (step > 128 && step % 4 == 0) {
          const int key = mask4(occ);
          *trace++ = key;
          *trace++ = rng.state;
          *trace++ = rng.draws;
          if (phase) sum = rc_add(sum, local[key]);
          else samples[(step - 128) / 4 - 1] = key;
        }
      }
    }
    result[4] = sum.re / 256;
    result[5] = sum.im / 256;
  }
  __syncthreads();
  // Follow the 16 blocks of 16 samples in the independent C trace.
  if (tid < 4 * d * (d+1) / 2) {
    int i = 0, j = tid / 4;
    while (j >= d - i) {
      j -= d - i;
      ++i;
    }
    j += i;
    rcx sum = rc(0, 0);
    for (int block = 0; block < 16; ++block) {
      rcx part = rc(0, 0);
      for (int k = 0; k < 16; ++k) {
        int key = samples[16 * block + k];
        part = rc_add(part, krylov_moment(table + 4*key, scales, guide[key], i, j, tid % 4));
      }
      sum = rc_add(sum, part);
    }
    matrix[tid] = sum;
  }
  __syncthreads();
  if (tid == 0) {
    // Project the packed S and H^2 matrices with the supplied C eigenvector.
    rcx quadratic[2] = {};
    int pos = 0;
    for (int i = 0; i < d; ++i) {
      for (int j = i; j < d; ++j, pos += 4) {
        for (int m = 0; m < 2; ++m) {
          rcx v = matrix[pos + 3*m];
          rcx term = rc_mul(rc_mul(rc_conj(coeff[i]), v), coeff[j]);
          quadratic[m] = rc_add(quadratic[m], term);
          if (i != j) quadratic[m] = rc_add(quadratic[m], rc_conj(term));
        }
      }
    }
    rcx e = rc(result[4], result[5]);
    rcx variance = rc_sub(rc_div(quadratic[1], quadratic[0]), rc_mul(e, e));
    result[6] = variance.re;
    result[7] = variance.im;
  }
}
