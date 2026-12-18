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
// Pilot checkpoints use the same layout as a trace row, even when the
// compiled kernel supports more sites than the current input.
__device__ int canonical_words(int ns) { return (2*ns+63)/64; }

__device__ CanonicalBits streamed_bits(const int* occ, int ns) {
  CanonicalBits bits = {};
  for (int i = 0; i < 2*ns; ++i) if (occ[i]) bits.flip(i);
  return bits;
}

__device__ void save_stabilized_pilot(CanonicalWord* checkpoint, int ns, const int* occ,
    const StabilizedRng& rng, const KrylovPilot* pilot, double* result) {
  const CanonicalBits bits = streamed_bits(occ, ns);
  for (int w = 0; w < canonical_words(ns); ++w) checkpoint[w] = bits.word[w];
  checkpoint[canonical_words(ns)] = rng.state;
  checkpoint[canonical_words(ns)+1] = rng.draws;
  for (int k = 0; k < 4; ++k) pilot[k].save(result, k);
}

__device__ void restore_stabilized_pilot(const CanonicalWord* checkpoint, int ns, int* occ,
    StabilizedRng& rng) {
  for (int i = 0; i < 2*ns; ++i) occ[i] = (checkpoint[i/64] >> (i%64)) & 1;
  rng.state = checkpoint[canonical_words(ns)];
  rng.draws = checkpoint[canonical_words(ns)+1];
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
    const KrylovValue* table, const double* scales, const double* guide, rcx* blocks, int shift, int first_bin=0, int end_bin=-1) {
  const int tid = threadIdx.x;
  const int bins = (size_t(gridDim.x)*count) / width;
  const long long offset = (long long)blockIdx.x * count;
  blocks += size_t(blockIdx.x) * bins * 3 * d * d;
  // Each block holds column-major S, raw K and H^2.
  // The full unsymmetrized K is required for the GEVP diagnostic.
  const int last = end_bin < 0 ? bins : end_bin;
  for (int idx = first_bin*3*d*d + tid; idx < last * 3 * d * d; idx += blockDim.x) {
    int i = idx % d, j = idx / d % d;
    int kind = idx / (d*d) % 3, block = idx / (3*d*d);
    KrylovBlockSum part;
    const long long begin = (long long)width * block - offset;
    const long long end = begin + width;
    for (long long slot = begin < 0 ? 0 : begin; slot < end && slot < count; ++slot) {
      int key = samples ? samples[slot] : slot;
      part.add(krylov_moment(table + 4ULL*key, scales, guide[key], i, j, kind, shift), shift == 2);
    }
    blocks[idx] = part.value();
  }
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
    int d, int count, unsigned long long warm, unsigned long long interval, int width, double* series, int ns, int ne, int spin,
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
  if (checkpoint) checkpoint += id * (canonical_words(ns)+2);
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
    for (StabilizedSchedule step(warm, interval); step.sample < count; step.advance()) {
      double u = sector.propose(chain, occ, trial);
      sector.commit(occ, trial, u, guide[index.row(occ)], guide[index.row(trial)]);
      if (step.measure()) {
        const int key = index.row(occ);
        if (trace) {
          *trace++ = canonical_mask(occ, ns);
          *trace++ = chain.state;
          *trace++ = chain.draws;
        }
        samples[step.sample] = key;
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
    int d, int count, unsigned long long warm, unsigned long long interval, int width, double* series, int ns, int ne, int spin,
    int stride, const double* rank,
    unsigned long long seed, const KrylovValue* table, unsigned long long* trace,
    double* result, const rcx* coeff, int independent, const double* rows) {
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
    KrylovValue p = canonical_combine(x, coeff, scales, d);
    KrylovValue h = canonical_combine(x + (independent ? 2 : 1), coeff, scales, d);
    if (independent && rc_zero(h.phase) && isfinite(h.log_error)) {
      ExactRow<int> check;
      for (int j = int(rows[key]); j < int(rows[key+1]); ++j) {
        const double* entry = rows + keys + 1 + 3*j;
        check.add(int(entry[0]), rc(entry[1], entry[2]));
      }
      if (check.zero()) h.log_error = log(0.);
    }
    density[key] = canonical_density(p,h,independent);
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
    // On exhaustion no series exists. Pass the failure to all lanes
    // through the shared mean before the ESS reduction.
    const bool initialized = isfinite(density[index.row(occ)]);
    mean = initialized ? 0.0 : (independent ? density[index.row(occ)] : log(0.0));
    if (!initialized && trace) {
      trace[0] = canonical_mask(occ, ns);
      trace[1] = rng.state;
      trace[2] = rng.draws;
    }
    rcx block = rc(0, 0);
    for (StabilizedSchedule step(warm, interval); initialized && step.sample < count; step.advance()) {
      StabilizedRng proposed = rng;
      double u = sector.propose(proposed, occ, trial);
      double next = density[index.row(trial)];
      if (isnan(next)) {
        // C independent proposals consume their draw before evaluation.
        // Classic chains retain the previous RNG and occupation.
        if (independent) rng = proposed;
        if (trace) {
          trace[0] = canonical_mask(independent ? trial : occ, ns);
          trace[1] = rng.state;
          trace[2] = rng.draws;
        }
        mean = next;
        break;
      }
      rng = proposed;
      sector.commit(occ, trial, u, density[index.row(occ)], next);
      if (step.measure()) {
        const int key = index.row(occ);
        if (trace) {
          *trace++ = canonical_mask(occ, ns);
          *trace++ = rng.state;
          *trace++ = rng.draws;
        }
        const int sample = step.sample;
        series[sample] = local[key].re;
        mean += series[sample];
        canonical_energy(count, width, sample, local[key], block, result);
      }
    }
    mean /= count;
  }
  __syncthreads();
  stabilized_ess(count, series, mean, result);
}
