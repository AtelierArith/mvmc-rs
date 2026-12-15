__device__ StabilizedRng::Word bootstrap_domain(bool independent) {
  return independent ? 0x494e44424f4f5431ULL : 0x504c424f4f545354ULL;
}
__device__ StabilizedRng::Word coefficient_domain(bool independent) {
  return independent ? 0x494e44434f454631ULL : 0x504c434f45464631ULL;
}
__device__ StabilizedRng::Word final_domain(bool independent) {
  return independent ? 0x494e4446494e4131ULL : 0x504c46494e414c31ULL;
}

// Each CUDA block owns one chain. Only the immutable compact power table
// is shared. Trace rows are grouped by chain, then coefficient/final phase.
constexpr int canonical_result_size = 37;
constexpr int canonical_checkpoint_size = 10;
static_assert(CanonicalBits::size <= canonical_checkpoint_size - 2, "checkpoint too small");

__device__ CanonicalBits streamed_bits(const int* occ, int ns) {
  CanonicalBits bits = {};
  for (int i = 0; i < 2*ns; ++i) if (occ[i]) bits.flip(i);
  return bits;
}

__device__ void save_stabilized_pilot(CanonicalWord* checkpoint, int ns, const int* occ,
    const StabilizedRng& rng, const KrylovPilot* pilot, double* result) {
  const CanonicalBits bits = streamed_bits(occ, ns);
  for (int w = 0; w < CanonicalBits::size; ++w) checkpoint[w] = bits.word[w];
  checkpoint[8] = rng.state;
  checkpoint[9] = rng.draws;
  for (int k = 0; k < 4; ++k)
    result[k] = pilot[k].sum == 0. ? log(0.) : pilot[k].peak + log(pilot[k].sum);
}

__device__ void restore_stabilized_pilot(const CanonicalWord* checkpoint, int ns, int* occ,
    StabilizedRng& rng) {
  for (int i = 0; i < 2*ns; ++i) occ[i] = (checkpoint[i/64] >> (i%64)) & 1;
  rng.state = checkpoint[8];
  rng.draws = checkpoint[9];
}

// One thread per power. Finish reading every partial for this power
// before replacing it with the global log scale in each chain's row.
extern "C" __global__ void combine_stabilized_pilot(double* output, int chains, int count) {
  const int k = threadIdx.x;
  if (k >= 4) return;
  double total = log(0.);
  for (int c = 0; c < chains; ++c) {
    const double x = output[size_t(c)*canonical_result_size + k];
    if (x != log(0.)) total = fmax(total, x) + log1p(exp(-fabs(total-x)));
  }
  const double samples = double(chains) * (count < 256 ? count : 256);
  const double scale = total == log(0.) ? 0. : 0.5 * (log(samples) - total);
  for (int c = 0; c < chains; ++c) output[size_t(c)*canonical_result_size + k] = scale;
}

// Chain order fixes the summation order. A thread owns the same element
// in every row, so overwriting the first row requires no atomics.
extern "C" __global__ void reduce_stabilized(double* values, int chains, int length,
                                             int final_phase, int independent) {
  // Preserve the scales. Independent fits use slot 3 for a term count.
  const int first = final_phase ? (independent ? 3 : 4) : 0;
  for (int i = first + threadIdx.x; i < length; i += blockDim.x) {
    double sum = values[i];
    for (int c = 1; c < chains; ++c) sum += values[size_t(c)*length + i];
    values[i] = sum;
  }
}

// A chain may end partway through a global jackknife block. In that
// case its last partial and the next chain's first partial share an index.
__device__ void canonical_energy(int count, int width, int sample, rcx local,
                                 rcx& partial, double* result) {
  partial = rc_add(partial, local);
  const size_t global = size_t(blockIdx.x)*count + sample;
  if (sample+1 == count || global % width == width-1) {
    reinterpret_cast<rcx*>(result+4)[global / width] = partial;
    partial = rc(0,0);
  }
}

__device__ void canonical_moments(int count, int width, int d, const int* samples,
    const KrylovValue* table, const double* scales, const double* guide, rcx* blocks, int shift) {
  const int tid = threadIdx.x;
  const int bins = (size_t(gridDim.x)*count) / width;
  const long long offset = (long long)blockIdx.x * count;
  blocks += size_t(blockIdx.x) * bins * 3 * d * d;
  // Each block holds column-major S, raw K and H^2.
  // The full unsymmetrized K is required for the GEVP diagnostic.
  for (int idx = tid; idx < bins * 3 * d * d; idx += blockDim.x) {
    int i = idx % d, j = idx / d % d;
    int kind = idx / (d*d) % 3, block = idx / (3*d*d);
    rcx part = rc(0, 0);
    const long long begin = (long long)width * block - offset;
    const long long end = begin + width;
    for (long long slot = begin < 0 ? 0 : begin; slot < end && slot < count; ++slot) {
      int key = samples ? samples[slot] : slot;
      part = rc_add(part, krylov_moment(table + 4ULL*key, scales, guide[key], i, j, kind, shift));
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
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace,
    double* scales, rcx* blocks, const double* rows,
    unsigned long long* checkpoint, int pilot_only) {
  const StabilizedSector sector{ns, ne, spin != 0};
  const int keys = spin ? stride : stride * stride;
  const CanonicalIndex index{ns, stride, rank, spin != 0};
  const int tid = threadIdx.x;
  const size_t id = blockIdx.x;
  series += id * (count + 3ULL*keys);
  scales += id * canonical_result_size;
  if (trace) trace += 6ULL * id * count;
  if (checkpoint) checkpoint += id * canonical_checkpoint_size;
  const bool resume = checkpoint && !pilot_only;
  double* guide = series + count;
  int* samples = reinterpret_cast<int*>(series);
  int occ[canonical_side], trial[canonical_side];
  StabilizedRng chain(seed, id, coefficient_domain(rows));
  if (!rows && !resume) for (int key = tid; key < keys; key += blockDim.x)
    guide[key] = krylov_guide(table + 4*key, d, nullptr);
  __syncthreads();
  if (tid == 0) {
    if (resume) {
      restore_stabilized_pilot(checkpoint, ns, occ, chain);
    } else {
      StabilizedRng bootstrap(seed, id, bootstrap_domain(rows));
      sector.initial(bootstrap, occ);
    }
  }
  if (!rows && !resume && tid == 0) {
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
    if (pilot_only) save_stabilized_pilot(checkpoint, ns, occ, chain, pilot, scales);
    else for (int k = 0; k < 4; ++k) scales[k] = pilot[k].scale(pilot_size);
  }
  if (pilot_only) return;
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
  const StabilizedSector sector{ns, ne, spin != 0};
  const int keys = spin ? stride : stride * stride;
  const CanonicalIndex index{ns, stride, rank, spin != 0};
  const int tid = threadIdx.x;
  const size_t id = blockIdx.x;
  series += id * (count + 3ULL*keys);
  result += id * canonical_result_size;
  if (trace) trace += (2*id+1) * 3ULL * count;
  const double* scales = result;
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
    StabilizedRng rng(seed, id, final_domain(independent));
    int occ[canonical_side], trial[canonical_side];
    for (int attempt = 0; attempt < 1024; ++attempt) {
      sector.initial(rng, occ);
      if (isfinite(density[index.row(occ)])) break;
    }
    mean = isfinite(density[index.row(occ)]) ? 0.0 : log(0.0);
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
        canonical_energy(count, width, sample, local[key], block, result);
      }
    }
    mean /= count;
  }
  __syncthreads();
  canonical_ess(count, series, mean, result);
}
