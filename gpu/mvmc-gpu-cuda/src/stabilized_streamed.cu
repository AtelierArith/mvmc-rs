// Large canonical sectors. A block follows one chain,
// cooperating on each Pfaffian. Only thread zero accumulates scaled sums.
__device__ double streamed_broadcast(double value) {
  if (blockDim.x == 32) return __shfl_sync(0xffffffffu, value, 0);
  __shared__ double shared_value;
  if (!threadIdx.x) shared_value = value;
  __syncthreads();
  const double result = shared_value;
  __syncthreads(); // All warps must read before the next broadcast.
  return result;
}

struct StreamedColumn {
  KrylovValue x[4];

  __device__ double density(int d, bool independent, const double* scales, const rcx* coeff) const {
    double g = 0.;
    if (!threadIdx.x) {
      if (!coeff) g = krylov_guide(x, independent ? 1 : d, scales, independent);
      else g = canonical_density(canonical_combine(x, coeff, scales, d),
                                 canonical_combine(x+(independent ? 2 : 1), coeff, scales, d), independent);
    }
    return streamed_broadcast(g);
  }
};

// One table per chain and kernel launch. Only thread zero reads and
// writes entries. A miss simply evaluates the original ordered row.
struct StreamedCache {
  struct Entry {
    CanonicalBits bits;
    StreamedColumn column;
    int degree;
    int terms; // physical string count, including both images (#1172)
  };
  // Leave space for the shared Pfaffian matrix and vectors, reductions
  // and ESS. The largest occupation uses 512 words at the input limit.
  static constexpr int slots = canonical_side <= 32 ? 128 :
                               canonical_side <= 128 ? 16 :
                               canonical_side <= 256 ? 8 :
                               canonical_side <= 512 ? 16 :
                               canonical_side <= 1024 ? 8 :
                               4096 / sizeof(Entry) ? 4096 / sizeof(Entry) : 1;
  Entry entries[slots];

  __device__ void clear() {
    for (int i = 0; i < slots; ++i) entries[i].degree = -1;
  }

  static __device__ int index(const CanonicalBits& key) {
    CanonicalWord hash = 0;
    for (int w = 0; w < CanonicalBits::size; ++w)
      hash = (hash ^ key.word[w]) * 0x9e3779b97f4a7c15ULL;
    hash = (hash ^ (hash >> 32)) * 0x9e3779b97f4a7c15ULL;
    return unsigned(hash >> 32) % slots;
  }

  __device__ bool get(const CanonicalBits& key, int degree, StreamedColumn& out) const {
    const Entry& e = entries[index(key)];
    if (e.degree < degree || !(e.bits == key)) return false;
    out = e.column;
    return true;
  }

  // Independent columns contain Psi, H′Psi, H Psi and H H′Psi.
  // Only a complete four-entry column has a physical term count.
  __device__ int image(const CanonicalBits& key, StreamedColumn& out) const {
    if (!get(key, 3, out)) return -1;
    return entries[index(key)].terms;
  }

  __device__ void put(const CanonicalBits& key, int degree, const StreamedColumn& value,
                      int terms = 0) {
    Entry& e = entries[index(key)];
    if (e.degree > degree && e.bits == key) return;
    e.bits = key;
    e.column = value;
    e.degree = degree;
    e.terms = terms;
  }
};

// Same Pauli exclusions and signs for the H and H′ strings.
__device__ bool streamed_term(const double* t, CanonicalBits& bits, rcx& weight) {
  int parity = 0;
  if (!bits.move(int(fabs(t[0]))-1, int(t[1])-1, parity)) return false;
  if (t[2] && !bits.move(int(t[2])-1, int(t[3])-1, parity)) return false;
  rcx w = rc(t[4], t[5]);
  weight = parity & 1 ? rc_neg(w) : w;
  return true;
}

// Within a destination, C merges signed H′ weights before multiplying
// by the amplitude. Spectator occupations determine which terms apply.
struct BasisWeight {
  double sum = 0., correction = 0.;
  __device__ void add(double w) {
    const double next = sum + w;
    correction += fabs(sum) >= fabs(w) ? (sum-next)+w : (w-next)+sum;
    sum = next;
  }
};

// Depth-first evaluation of Psi ... H^d Psi. One stack frame per power,
// preserving row order even when different paths reach the same endpoint.
// Compile the two chain contracts separately. Classic chains never
// evaluate an independent physical image or merge H′ destinations.
#ifdef MVMC_INDEPENDENT_CHAIN
constexpr bool streamed_independent = true;
#else
constexpr bool streamed_independent = false;
#endif
struct StreamedModel {
  const double* planes;
  int ns, nq, d;
  static constexpr bool independent = streamed_independent;
  const double* h;
  const double* basis;
  const double* potential;
  rcx* scratch;
  StreamedCache* cache;
  double* term_count;

  __device__ bool basis_group(const CanonicalBits& source, int& next, int end,
                              CanonicalBits& dest, rcx& weight) const {
    BasisWeight re, im;
    do {
      CanonicalBits bits = source;
      rcx w;
      const double* t = basis + 1 + next;
      next += 6;
      if (!streamed_term(t, bits, w)) continue;
      dest = bits;
      re.add(w.re);
      im.add(w.im);
    } while (next < end && basis[1+next] < 0.);
    weight = rc(re.sum + re.correction, im.sum + im.correction);
    if (!isfinite(weight.re) || !isfinite(weight.im)) {
      // Keep the failure visible through the existing chain reduction.
      if (!threadIdx.x) *term_count = nan("");
      return false;
    }
    return !rc_zero(weight);
  }

  __device__ StreamedColumn evaluate(const CanonicalBits& root) const {
    // Ordinary columns use H through degree d. Independent proposals
    // only need Psi and H′Psi, without the separate diagonal potential.
    const int degree = independent ? 1 : d;
    const int length = int(*basis) * 6;
    struct Frame {
      CanonicalBits bits;
      int next;
      rcx weight;
      CanonicalSum sum[3];
      KrylovValue base;
      double diagonal;
    };
    // If the diagonal ends the row, all smaller powers are available
    // locally. This includes purely diagonal problems.
    const bool diagonal_last = !independent && length && !basis[1 + length - 6];
    const int end = length - (diagonal_last ? 6 : 0);
    Frame path[4] = {};
    path[0].bits = root;
    int depth = 0;
    for (;;) {
      Frame& row = path[depth];
      if (!row.next) {
        StreamedColumn saved = {};
        const bool hit = !threadIdx.x && cache->get(row.bits, degree-depth, saved);
        // The block must take the same branch before any Pfaffian barrier.
        if (streamed_broadcast(hit)) {
          if (!depth) return saved;
          if (!threadIdx.x) for (int k = 0; k <= degree-depth; ++k)
            path[depth-1].sum[k].add(saved.x[k], row.weight, 0.);
          --depth;
          continue;
        }
        if (depth && row.bits == path[depth-1].bits) {
          row.base = path[depth-1].base;
          row.diagonal = path[depth-1].diagonal;
        } else {
          row.base = canonical_base(planes, nq, ns, row.bits, scratch);
          if (!threadIdx.x) {
            double projection;
            streamed_potential_words(potential, ns, row.bits.word, projection, row.diagonal);
            canonical_project(row.base, projection);
          }
        }
      }
      if (depth < degree && row.next < end) {
        const double* t = basis + 1 + row.next;
        CanonicalBits bits = row.bits;
        rcx weight;
        if (independent) {
          if (!basis_group(row.bits, row.next, end, bits, weight)) continue;
        } else row.next += 6;
        if (!t[0]) {
          // Follow the self-edge here, before the larger destinations.
          if (depth+1 == degree) {
            if (!threadIdx.x) row.sum[0].add(row.base, rc(row.diagonal,0), 0.);
            continue;
          }
          const double w = streamed_broadcast(row.diagonal);
          if (w == 0.) continue;
          weight = rc(w,0.);
        } else if (!independent && !streamed_term(t, bits, weight)) continue;
        path[++depth] = {bits, 0, weight, {}, {}, 0.};
        continue;
      }
      StreamedColumn column = {};
      column.x[0] = row.base;
      if (!threadIdx.x) {
        for (int k = 0; k < degree-depth; ++k) {
          if (diagonal_last) row.sum[k].add(column.x[k], rc(row.diagonal,0), 0.);
          column.x[k+1] = row.sum[k].value();
        }
        cache->put(row.bits, degree-depth, column);
        if (depth) for (int k = 0; k <= degree-depth; ++k)
          path[depth-1].sum[k].add(column.x[k], row.weight, 0.);
      }
      if (!depth) return column;
      --depth;
    }
  }

  // Apply H at coefficient measurements and every independent final
  // evaluation, including proposals rejected before the next measurement.
  // Count contributing strings before combining duplicate destinations.
  __device__ int image(const CanonicalBits& root, StreamedColumn& column, bool final) const {
    // A separate launch clears the table before the final chain, so
    // the exact-zero rule cannot leak into coefficient measurements.
    const int cached = threadIdx.x ? -1 : cache->image(root, column);
    if (streamed_broadcast(cached >= 0)) return cached; // Only lane zero consumes the count.
    IndependentImage sums[2];
    ExactRow<CanonicalBits> check;
    int count = 0;
    for (int j = 0; j < int(*h); ++j) {
      CanonicalBits bits = root;
      rcx weight;
      if (!streamed_term(h + 1 + 6*j, bits, weight)) continue;
      StreamedColumn child = evaluate(bits);
      if (!threadIdx.x) {
        for (int k = 0; k < 2; ++k) sums[k].add(child.x[k], weight, 0.);
        if (final) check.add(bits, weight);
        count += 2;
      }
    }
    if (!threadIdx.x) for (int k = 0; k < 2; ++k) column.x[k+2] =
        final && check.zero() ? KrylovValue{rc(0.,0.), log(0.), log(0.)} : sums[k].value();
    if (!threadIdx.x) cache->put(root, 3, column, count);
    return count;
  }
};

extern "C" __global__ void streamed_stabilized(
    int d, int count, unsigned long long warm, unsigned long long interval, int width, int ns, int ne, int nq, int spin,
    unsigned long long seed, const double* planes, KrylovValue* table, double* series,
    unsigned long long* trace, double* result, rcx* blocks, const rcx* coeff,
    unsigned long long* checkpoint, int pilot_only, unsigned long long power_stride, int first, int end, int first_bin, int end_bin) {
  constexpr bool independent = streamed_independent;
  // Global block indices also select the moment and jackknife rows.
  const size_t id = blockIdx.x;
  if (id < first || id >= end) return;
  const int words = canonical_words(ns);
  table = reinterpret_cast<KrylovValue*>(reinterpret_cast<double*>(table) + id*power_stride);
  series += id * count;
  result += id * canonical_result_size;
  if (trace) trace += (2*id + (coeff != nullptr)) * (words+2ULL) * count;
  if (checkpoint) checkpoint += id * (words+2);
  const bool resume = !coeff && checkpoint && !pilot_only;
  const double* h = planes + 2ULL*(4*ns*ns+1)*nq;
  const double* basis = independent ? h + 1 + 6*int(*h) : h;
  const double* potential = basis + 1 + 6*int(*basis);
  __shared__ StreamedCache cache;
  if (!threadIdx.x) cache.clear();
  const StreamedModel model{planes, ns, nq, d, h, basis, potential,
                            reinterpret_cast<rcx*>(table + 4ULL*count), &cache, result + 3};
  const StabilizedSector sector{ns, ne, spin != 0};
  const int tid = threadIdx.x;
  int occ[canonical_side], trial[canonical_side];
  // Every lane follows the same stream and uses thread zero's density.
  StabilizedRng rng(seed, id, coeff ? final_domain(independent) : coefficient_domain(independent));
  StabilizedRng bootstrap(seed, id, bootstrap_domain(independent));
  StreamedColumn current;
  double density;
  if (resume) {
    // Rebuild the accepted endpoint with the combined scales, without
    // drawing another proposal or advancing the pilot stream.
    restore_stabilized_pilot(checkpoint, ns, occ, rng);
    current = model.evaluate(streamed_bits(occ, ns));
    density = current.density(d, independent, result, nullptr);
  } else {
    for (int attempt = 0; attempt < 1024; ++attempt) {
      sector.initial(coeff ? rng : bootstrap, occ);
      current = model.evaluate(streamed_bits(occ, ns));
      if (independent && coeff) model.image(streamed_bits(occ, ns), current, coeff != nullptr);
      density = current.density(d, independent, (coeff || independent) ? result : nullptr, coeff);
      if (!coeff || isfinite(density)) break;
    }
  }
  if (coeff && !isfinite(density)) {
    if (!tid) {
      result[36] = independent ? density : log(0.);
      if (trace) {
        const CanonicalBits bits = streamed_bits(occ, ns);
        for (int w = 0; w < words; ++w) trace[w] = bits.word[w];
        trace[words] = rng.state;
        trace[words+1] = rng.draws;
      }
    }
    return;
  }
  if (!coeff && !independent && !resume) {
    KrylovPilot pilot[4] = {};
    const int skip = warm < 256 ? warm : 256;
    const int size = count < 256 ? count : 256;
    for (int step = 0; step < skip + size; ++step) {
      double u = sector.propose(rng, occ, trial);
      StreamedColumn next = model.evaluate(streamed_bits(trial, ns));
      double g = next.density(d, independent, nullptr, nullptr);
      if (sector.commit(occ, trial, u, density, g)) {
        current = next;
        density = g;
      }
      if (!tid && step >= skip)
        for (int k = 0; k <= d; ++k) pilot[k].add(current.x[k]);
    }
    if (pilot_only) {
      if (!tid) save_stabilized_pilot(checkpoint, ns, occ, rng, pilot, result);
      return;
    }
    if (!tid) for (int k = 0; k < 4; ++k) result[k] = pilot[k].scale(size);
    density = current.density(d, independent, result, nullptr);
  }
  rcx block = rc(0,0);
  double mean = 0.;
  for (StabilizedSchedule step(warm, interval); step.sample < count; step.advance()) {
    StabilizedRng proposed = rng;
    double u = sector.propose(proposed, occ, trial);
    StreamedColumn next = model.evaluate(streamed_bits(trial, ns));
    if (independent && coeff) model.image(streamed_bits(trial, ns), next, true);
    double g = next.density(d, independent, result, coeff);
    if (coeff && isnan(g)) {
      if (independent) rng = proposed;
      if (!tid) {
        if (trace) {
          const CanonicalBits bits = streamed_bits(independent ? trial : occ, ns);
          for (int w = 0; w < words; ++w) trace[w] = bits.word[w];
          trace[words] = rng.state;
          trace[words+1] = rng.draws;
        }
        result[36] = g;
      }
      return;
    }
    rng = proposed;
    if (sector.commit(occ, trial, u, density, g)) {
      current = next;
      density = g;
    }
    if (!step.measure()) continue;
    if (independent && !coeff) {
      int terms = model.image(streamed_bits(occ, ns), current, coeff != nullptr);
      if (!tid) result[3] += terms;
    }
    if (tid) continue;
    const int sample = step.sample;
    if (trace) {
      const CanonicalBits bits = streamed_bits(occ, ns);
      for (int w = 0; w < words; ++w) *trace++ = bits.word[w];
      *trace++ = rng.state;
      *trace++ = rng.draws;
    }
    if (!coeff) {
      for (int k = 0; k < 4; ++k) table[4ULL*sample+k] = current.x[k];
      series[sample] = density;
    } else {
      // A shared single chain has identical proposals on both GPUs. The
      // root needs the complete energy series for the chronological ESS.
      // Only the owner adds a sample to its jackknife block.
      const int bin = (id*count + sample)/width;
      const bool owned = bin >= first_bin && bin < end_bin;
      if (!owned && first_bin) continue;
      KrylovValue p = canonical_combine(current.x, coeff, result, d);
      KrylovValue h = canonical_combine(current.x + (independent ? 2 : 1), coeff, result, d);
      rcx local = rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
      series[sample] = local.re;
      mean += local.re;
      if (owned) canonical_energy(count, width, sample, local, block, result);
    }
  }
  __syncthreads();
  if (coeff) {
    if (first_bin) return;
    mean = streamed_broadcast(mean);
    stabilized_ess(count, series, mean/count, result);
  } else {
    canonical_moments(count, width, d, nullptr, table, result, series, blocks, independent ? 2 : 1, first_bin, end_bin);
  }
}
