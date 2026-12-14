// One block per four-site canonical chain. The first kernel writes block
// sums for the shared CPU tenferro fit.
extern "C" __global__ void measure_stabilized(
    int d, int count, int warm, int interval, int width, double* series,
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace, double* scales, rcx* blocks, const double* rows) {
  using Word = StabilizedRng::Word;
  const StabilizedSector sector{4, 2, false};
  const int tid = threadIdx.x;
  const bool balanced = __popc(tid & 15) == 2 && __popc(tid >> 4) == 2;
  const KrylovValue* x = table + 4 * tid;
  __shared__ double guide[256];
  int* samples = reinterpret_cast<int*>(series);
  int occ[8], trial[8];
  StabilizedRng chain(seed, 0, rows ? 0x494e44434f454631ULL : 0x504c434f45464631ULL);
  if (!rows && balanced) guide[tid] = krylov_guide(x, d, nullptr);
  __syncthreads();
  if (tid == 0) {
    StabilizedRng bootstrap(seed, 0, rows ? 0x494e44424f4f5431ULL : 0x504c424f4f545354ULL);
    sector.initial(bootstrap, occ);
  }
  if (!rows && tid == 0) {
    KrylovPilot pilot[4] = {};
    const int pilot_warm = warm < 256 ? warm : 256;
    const int pilot_size = count < 256 ? count : 256;
    for (int step = 0; step < pilot_warm + pilot_size; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[mask4(occ)], guide[mask4(trial)]);
      if (step >= pilot_warm) {
        for (int k = 0; k <= d; ++k) pilot[k].add(table[4 * mask4(occ) + k]);
      }
    }
    for (int k = 0; k < 4; ++k) scales[k] = pilot[k].scale(pilot_size);
  }
  __syncthreads();
  if (balanced) guide[tid] = krylov_guide(x, rows ? 1 : d, scales, rows != nullptr);
  __syncthreads();
  if (tid == 0) {
    for (int step = 0; step < warm + count * interval; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[mask4(occ)], guide[mask4(trial)]);
      if (step >= warm && (step + 1 - warm) % interval == 0) {
        const int key = mask4(occ);
        if (trace) {
          *trace++ = key;
          *trace++ = chain.state;
          *trace++ = chain.draws;
        }
        samples[(step - warm) / interval] = key;
        // Independent order one needs two zero log scales. The fourth
        // slot holds the count of H terms streamed over the two columns.
        if (rows) scales[3] += 2 * (rows[key+1] - rows[key]);
      }
    }
  }
  __syncthreads();
  // Each block holds column-major S, raw K and H^2.
  // The full unsymmetrized K is required for the GEVP diagnostic.
  for (int idx = tid; idx < (count / width) * 3 * d * d; idx += blockDim.x) {
    int i = idx % d, j = idx / d % d;
    int kind = idx / (d*d) % 3, block = idx / (3*d*d);
    rcx part = rc(0, 0);
    for (int k = 0; k < width; ++k) {
      int key = samples[width * block + k];
      part = rc_add(part, krylov_moment(table + 4*key, scales, guide[key], i, j, kind, rows ? 2 : 1));
    }
    blocks[idx] = part;
  }
}

// The only new input is the fitted d-component eigenvector. Pilot scales
// and all endpoint amplitudes remain resident between the two kernels.
extern "C" __global__ void final_stabilized(
    int d, int count, int warm, int interval, int width, double* series,
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace,
    double* result, const rcx* coeff, int independent) {
  using Word = StabilizedRng::Word;
  const StabilizedSector sector{4, 2, false};
  const int tid = threadIdx.x;
  const double* scales = result;
  rcx* energy = reinterpret_cast<rcx*>(result + 4);
  __shared__ double density[256], mean, covariance[256];
  __shared__ int done;
  __shared__ rcx local[256];
  if (__popc(tid & 15) == 2 && __popc(tid >> 4) == 2) {
    const KrylovValue* x = table + 4 * tid;
    KrylovValue p = krylov_combine(x, coeff, scales, d);
    KrylovValue h = krylov_combine(x + (independent ? 2 : 1), coeff, scales, d);
    density[tid] = 2 * p.log_abs;
    local[tid] = rc_zero(p.phase) ? rc(0, 0)
        : rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
  }
  __syncthreads();
  if (tid == 0) {
    StabilizedRng rng(seed, 0, independent ? 0x494e4446494e4131ULL : 0x504c46494e414c31ULL);
    int occ[8], trial[8];
    for (int attempt = 0; attempt < 1024; ++attempt) {
      sector.initial(rng, occ);
      if (isfinite(density[mask4(occ)])) break;
    }
    mean = isfinite(density[mask4(occ)]) ? 0.0 : log(0.0);
    if (trace) trace += 3ULL * count;
    rcx block = rc(0, 0);
    for (int step = 0; step < warm + count * interval; ++step) {
      double u = sector.propose(rng, occ, trial);
      sector.commit(occ, trial, u, density[mask4(occ)], density[mask4(trial)]);
      if (step >= warm && (step + 1 - warm) % interval == 0) {
        const int key = mask4(occ);
        if (trace) {
          *trace++ = key;
          *trace++ = rng.state;
          *trace++ = rng.draws;
        }
        const int sample = (step - warm) / interval;
        series[sample] = local[key].re;
        mean += series[sample];
        block = rc_add(block, local[key]);
        if (sample % width == width - 1) {
          energy[sample / width] = block;
          block = rc(0, 0);
        }
      }
    }
    mean /= count;
    done = 0;
  }
  __syncthreads();
  // Geyer's initial positive sequence. Each lane sums one lag in
  // chronological order, with the same divisor at all lags.
  double pairs = 0., variance = 0.;
  for (long long base = 0; base < count; base += blockDim.x) {
    const long long lag = base + tid;
    double sum = 0.;
    for (int k = 0; k < count - lag; ++k)
      sum += (series[k] - mean) * (series[k + lag] - mean);
    covariance[tid] = sum / count;
    __syncthreads();
    if (tid == 0) {
      if (!base) variance = covariance[0];
      done = !(variance > 0.);
      // For odd counts the missing last lag contributes zero.
      for (int k = 0; !done && k < blockDim.x && base + k < count; k += 2) {
        double p = (covariance[k] + covariance[k+1]) / variance;
        if (p > 0.) pairs += p;
        else done = 1;
      }
    }
    __syncthreads();
    if (done) break;
  }
  if (!tid) result[36] = isfinite(mean) ? count / fmax(1.0, 2 * pairs - 1) : mean;
}
