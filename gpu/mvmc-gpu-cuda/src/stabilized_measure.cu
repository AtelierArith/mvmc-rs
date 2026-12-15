__device__ StabilizedRng::Word bootstrap_domain(bool independent) {
  return independent ? 0x494e44424f4f5431ULL : 0x504c424f4f545354ULL;
}
__device__ StabilizedRng::Word coefficient_domain(bool independent) {
  return independent ? 0x494e44434f454631ULL : 0x504c434f45464631ULL;
}
__device__ StabilizedRng::Word final_domain(bool independent) {
  return independent ? 0x494e4446494e4131ULL : 0x504c46494e414c31ULL;
}

__device__ void canonical_moments(int count, int width, int d, const int* samples,
    const KrylovValue* table, const double* scales, const double* guide, rcx* blocks, int shift) {
  const int tid = threadIdx.x;
  // Each block holds column-major S, raw K and H^2.
  // The full unsymmetrized K is required for the GEVP diagnostic.
  for (int idx = tid; idx < (count / width) * 3 * d * d; idx += blockDim.x) {
    int i = idx % d, j = idx / d % d;
    int kind = idx / (d*d) % 3, block = idx / (3*d*d);
    rcx part = rc(0, 0);
    for (int k = 0; k < width; ++k) {
      int slot = width * block + k;
      int key = samples ? samples[slot] : slot;
      part = rc_add(part, krylov_moment(table + 4*key, scales, guide[key], i, j, kind, shift));
    }
    blocks[idx] = part;
  }
}


__device__ void canonical_ess(int count, const double* series, double mean, double* result) {
  const int tid = threadIdx.x;
  __shared__ double covariance[256];
  __shared__ int done;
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

__device__ CanonicalWord canonical_mask(const int* occ, int ns) {
  CanonicalWord mask = 0;
  for (int i = 0; i < 2*ns; ++i) mask |= CanonicalWord(occ[i]) << i;
  return mask;
}

// Proposals preserve each population. Trace the original Fock word,
// not the compact row used for resident arrays.
struct CanonicalIndex {
  int ns, stride;
  const double* rank;
  bool spin;

  __device__ int row(const int* occ) const {
    const CanonicalWord bits = canonical_mask(occ, ns);
    const int up = int(rank[bits & ((1ULL << ns)-1)]);
    return spin ? up : up + stride * int(rank[bits >> ns]);
  }
};

// One block per canonical chain. The first kernel writes block
// sums for the shared CPU tenferro fit.
extern "C" __global__ void measure_stabilized(
    int d, int count, int warm, int interval, int width, double* series, int ns, int ne, int spin,
    int stride, const double* rank,
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace, double* scales, rcx* blocks, const double* rows) {
  using Word = StabilizedRng::Word;
  const StabilizedSector sector{ns, ne, spin != 0};
  const int keys = spin ? stride : stride * stride;
  const CanonicalIndex index{ns, stride, rank, spin != 0};
  const int tid = threadIdx.x;
  double* guide = series + count;
  int* samples = reinterpret_cast<int*>(series);
  int occ[canonical_side], trial[canonical_side];
  StabilizedRng chain(seed, 0, coefficient_domain(rows));
  if (!rows) for (int key = tid; key < keys; key += blockDim.x)
    guide[key] = krylov_guide(table + 4*key, d, nullptr);
  __syncthreads();
  if (tid == 0) {
    StabilizedRng bootstrap(seed, 0, bootstrap_domain(rows));
    sector.initial(bootstrap, occ);
  }
  if (!rows && tid == 0) {
    KrylovPilot pilot[4] = {};
    const int pilot_warm = warm < 256 ? warm : 256;
    const int pilot_size = count < 256 ? count : 256;
    for (int step = 0; step < pilot_warm + pilot_size; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[index.row(occ)], guide[index.row(trial)]);
      if (step >= pilot_warm) {
        for (int k = 0; k <= d; ++k) pilot[k].add(table[4 * index.row(occ) + k]);
      }
    }
    for (int k = 0; k < 4; ++k) scales[k] = pilot[k].scale(pilot_size);
  }
  __syncthreads();
  for (int key = tid; key < keys; key += blockDim.x)
    guide[key] = krylov_guide(table + 4*key, rows ? 1 : d, scales, rows != nullptr);
  __syncthreads();
  if (tid == 0) {
    for (int step = 0; step < warm + count * interval; ++step) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[index.row(occ)], guide[index.row(trial)]);
      if (step >= warm && (step + 1 - warm) % interval == 0) {
        const int key = index.row(occ);
        if (trace) {
          *trace++ = canonical_mask(occ, ns);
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
  canonical_moments(count, width, d, samples, table, scales, guide, blocks, rows ? 2 : 1);
}

// The only new input is the fitted d-component eigenvector. Pilot scales
// and all endpoint amplitudes remain resident between the two kernels.
extern "C" __global__ void final_stabilized(
    int d, int count, int warm, int interval, int width, double* series, int ns, int ne, int spin,
    int stride, const double* rank,
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace,
    double* result, const rcx* coeff, int independent) {
  using Word = StabilizedRng::Word;
  const StabilizedSector sector{ns, ne, spin != 0};
  const int keys = spin ? stride : stride * stride;
  const CanonicalIndex index{ns, stride, rank, spin != 0};
  const int tid = threadIdx.x;
  const double* scales = result;
  rcx* energy = reinterpret_cast<rcx*>(result + 4);
  double* density = series + count;
  __shared__ double mean;
  rcx* local = reinterpret_cast<rcx*>(density + keys);
  for (int key = tid; key < keys; key += blockDim.x) {
    const KrylovValue* x = table + 4*key;
    KrylovValue p = krylov_combine(x, coeff, scales, d);
    KrylovValue h = krylov_combine(x + (independent ? 2 : 1), coeff, scales, d);
    density[key] = 2 * p.log_abs;
    local[key] = rc_zero(p.phase) ? rc(0, 0)
        : rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
  }
  __syncthreads();
  if (tid == 0) {
    StabilizedRng rng(seed, 0, final_domain(independent));
    int occ[canonical_side], trial[canonical_side];
    for (int attempt = 0; attempt < 1024; ++attempt) {
      sector.initial(rng, occ);
      if (isfinite(density[index.row(occ)])) break;
    }
    mean = isfinite(density[index.row(occ)]) ? 0.0 : log(0.0);
    if (trace) trace += 3ULL * count;
    rcx block = rc(0, 0);
    for (int step = 0; step < warm + count * interval; ++step) {
      double u = sector.propose(rng, occ, trial);
      sector.commit(occ, trial, u, density[index.row(occ)], density[index.row(trial)]);
      if (step >= warm && (step + 1 - warm) % interval == 0) {
        const int key = index.row(occ);
        if (trace) {
          *trace++ = canonical_mask(occ, ns);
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
  }
  __syncthreads();
  canonical_ess(count, series, mean, result);
}
