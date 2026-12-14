// Four-site validation driver for the canonical C fixtures. All 36
// configurations have C Krylov values, but no guide or sample is supplied.
// The first kernel writes block sums for the shared CPU tenferro fit.
extern "C" __global__ void measure_stabilized(
    int d, const KrylovValue* table, unsigned long long* trace, double* scales, rcx* blocks) {
  using Word = StabilizedRng::Word;
  const Word seed = (2468ULL << 32) ^ 2 ^ 0x504c534c494d5631ULL;
  const StabilizedSector sector{4, 2, false};
  const int tid = threadIdx.x;
  const bool balanced = __popc(tid & 15) == 2 && __popc(tid >> 4) == 2;
  const KrylovValue* x = table + 4 * tid;
  __shared__ double guide[256];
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
    for (int k = 0; k < 4; ++k) scales[k] = pilot[k].scale(256);
  }
  __syncthreads();
  if (balanced) guide[tid] = krylov_guide(x, d, scales);
  __syncthreads();
  if (tid == 0) {
    for (int step = 1; step <= 1152; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[mask4(occ)], guide[mask4(trial)]);
      if (step > 128 && step % 4 == 0) {
        const int key = mask4(occ);
        *trace++ = key;
        *trace++ = chain.state;
        *trace++ = chain.draws;
        samples[(step - 128) / 4 - 1] = key;
      }
    }
  }
  __syncthreads();
  // Each of the 16 blocks holds column-major S, raw K and H^2.
  // The full unsymmetrized K is required for the GEVP diagnostic.
  for (int idx = tid; idx < 16 * 3 * d * d; idx += blockDim.x) {
    int i = idx % d, j = idx / d % d;
    int kind = idx / (d*d) % 3, block = idx / (3*d*d);
    rcx part = rc(0, 0);
    for (int k = 0; k < 16; ++k) {
      int key = samples[16 * block + k];
      part = rc_add(part, krylov_moment(table + 4*key, scales, guide[key], i, j, kind));
    }
    blocks[idx] = part;
  }
}

// The only new input is the fitted d-component eigenvector. Pilot scales
// and all endpoint amplitudes remain resident between the two kernels.
extern "C" __global__ void final_stabilized(
    int d, const KrylovValue* table, unsigned long long* trace,
    double* result, const rcx* coeff) {
  using Word = StabilizedRng::Word;
  const Word seed = (2468ULL << 32) ^ 2 ^ 0x504c534c494d5631ULL;
  const StabilizedSector sector{4, 2, false};
  const int tid = threadIdx.x;
  const double* scales = result;
  rcx* energy = reinterpret_cast<rcx*>(result + 4);
  __shared__ double density[256], series[256], mean, covariance[256];
  __shared__ rcx local[256];
  if (__popc(tid & 15) == 2 && __popc(tid >> 4) == 2) {
    const KrylovValue* x = table + 4 * tid;
    KrylovValue p = krylov_combine(x, coeff, scales, d);
    KrylovValue h = krylov_combine(x + 1, coeff, scales, d);
    density[tid] = 2 * p.log_abs;
    local[tid] = rc_zero(p.phase) ? rc(0, 0)
        : rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
  }
  __syncthreads();
  if (tid == 0) {
    StabilizedRng rng(seed, 0, 0x504c46494e414c31ULL);
    int occ[8], trial[8];
    for (int attempt = 0; attempt < 1024; ++attempt) {
      sector.initial(rng, occ);
      if (isfinite(density[mask4(occ)])) break;
    }
    mean = isfinite(density[mask4(occ)]) ? 0.0 : log(0.0);
    trace += 3 * 256;
    rcx block = rc(0, 0);
    for (int step = 1; step <= 1152; ++step) {
      double u = sector.propose(rng, occ, trial);
      sector.commit(occ, trial, u, density[mask4(occ)], density[mask4(trial)]);
      if (step > 128 && step % 4 == 0) {
        const int key = mask4(occ);
        *trace++ = key;
        *trace++ = rng.state;
        *trace++ = rng.draws;
        const int sample = (step - 128) / 4 - 1;
        series[sample] = local[key].re;
        mean += series[sample];
        block = rc_add(block, local[key]);
        if (sample % 16 == 15) {
          energy[sample / 16] = block;
          block = rc(0, 0);
        }
      }
    }
    mean /= 256;
  }
  __syncthreads();
  // Geyer's initial positive sequence. Each lane sums one lag in
  // chronological order, with the same divisor at all lags.
  double sum = 0;
  for (int k = 0; k < 256 - tid; ++k)
    sum += (series[k] - mean) * (series[k + tid] - mean);
  covariance[tid] = sum / 256;
  __syncthreads();
  if (tid == 0) {
    double pairs = 0;
    if (covariance[0] > 0) {
      for (int k = 0; k < 256; k += 2) {
        double p = (covariance[k] + covariance[k+1]) / covariance[0];
        if (p <= 0) break;
        pairs += p;
      }
    }
    result[36] = isfinite(mean) ? 256 / fmax(1.0, 2 * pairs - 1) : mean;
  }
}
