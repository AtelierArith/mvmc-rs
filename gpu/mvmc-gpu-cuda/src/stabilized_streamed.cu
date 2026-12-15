// Large canonical sectors. A warp follows one chain,
// cooperating on each Pfaffian. Only lane zero accumulates scaled sums.
struct StreamedColumn {
  KrylovValue x[4];

  __device__ double density(int d, bool independent, const double* scales, const rcx* coeff) const {
    double g = 0.;
    if (!threadIdx.x) g = coeff ? 2 * krylov_combine(x, coeff, scales, d).log_abs
                                : krylov_guide(x, independent ? 1 : d, scales, independent);
    return __shfl_sync(0xffffffffu, g, 0);
  }
};

__device__ bool streamed_move(CanonicalWord& bits, CanonicalWord a, CanonicalWord b, int& parity) {
  if (!(bits & a)) return false;
  bits ^= a;
  if (bits & b) return false;
  parity ^= __popcll(bits & (a-1)) ^ __popcll(bits & (b-1));
  bits |= b;
  return true;
}

// Same Pauli exclusions and signs for the H and H′ strings.
__device__ bool streamed_term(const double* t, CanonicalWord& bits, rcx& weight) {
  int parity = 0;
  if (!streamed_move(bits, CanonicalWord(t[0]), CanonicalWord(t[1]), parity)) return false;
  if (t[2] && !streamed_move(bits, CanonicalWord(t[2]), CanonicalWord(t[3]), parity)) return false;
  rcx w = rc(t[4], t[5]);
  weight = parity & 1 ? rc_neg(w) : w;
  return true;
}

// Depth-first evaluation of Psi ... H^d Psi. One stack frame per power,
// preserving row order even when different paths reach the same endpoint.
struct StreamedModel {
  const double* planes;
  int ns, nq, d;
  bool independent;
  const double* h;
  const double* basis;
  const double* potential;
  rcx* scratch;

  __device__ StreamedColumn evaluate(CanonicalWord root) const {
    // Ordinary columns use H through degree d. Independent proposals
    // only need Psi and H′Psi, without the separate diagonal potential.
    const int degree = independent ? 1 : d;
    const int length = int(*basis) * 6;
    struct Frame {
      CanonicalWord bits;
      int next;
      rcx weight;
      KrylovSum sum[3];
    };
    Frame path[4] = {};
    path[0].bits = root;
    int depth = 0;
    for (;;) {
      Frame& row = path[depth];
      if (depth < degree && row.next < length) {
        const double* t = basis + 1 + row.next;
        row.next += 6;
        CanonicalWord bits = row.bits;
        rcx weight;
        if (!streamed_term(t, bits, weight)) continue;
        path[++depth] = {bits, 0, weight, {}};
        continue;
      }
      StreamedColumn column = {};
      column.x[0] = canonical_base(planes, nq, ns, row.bits, scratch);
      if (!threadIdx.x) {
        double projection, diagonal;
        streamed_potential(potential, ns, row.bits, projection, diagonal);
        column.x[0].log_abs += projection;
        for (int k = 0; k < degree-depth; ++k) {
          if (!independent) row.sum[k].add(column.x[k], rc(diagonal,0), 0.);
          column.x[k+1] = row.sum[k].value();
        }
        if (depth) for (int k = 0; k <= degree-depth; ++k)
          path[depth-1].sum[k].add(column.x[k], row.weight, 0.);
      }
      if (!depth) return column;
      --depth;
    }
  }

  // Apply H to both independent columns only for a saved configuration.
  // Count contributing strings before combining duplicate destinations.
  __device__ int image(CanonicalWord root, StreamedColumn& column) const {
    KrylovSum sums[2] = {};
    int count = 0;
    for (int j = 0; j < int(*h); ++j) {
      CanonicalWord bits = root;
      rcx weight;
      if (!streamed_term(h + 1 + 6*j, bits, weight)) continue;
      StreamedColumn child = evaluate(bits);
      if (!threadIdx.x) {
        for (int k = 0; k < 2; ++k) sums[k].add(child.x[k], weight, 0.);
        count += 2;
      }
    }
    if (!threadIdx.x) for (int k = 0; k < 2; ++k) column.x[k+2] = sums[k].value();
    return count;
  }
};

extern "C" __global__ void streamed_stabilized(
    int d, int count, int warm, int interval, int width, int ns, int ne, int nq, int spin,
    unsigned long long seed, const double* planes, KrylovValue* table, double* series,
    unsigned long long* trace, double* result, rcx* blocks, const rcx* coeff, int independent) {
  const double* h = planes + 2ULL*(4*ns*ns+1)*nq;
  const double* basis = independent ? h + 1 + 6*int(*h) : h;
  const double* potential = basis + 1 + 6*int(*basis);
  const StreamedModel model{planes, ns, nq, d, independent != 0, h, basis, potential,
                            reinterpret_cast<rcx*>(table + 4ULL*count)};
  const StabilizedSector sector{ns, ne, spin != 0};
  const int tid = threadIdx.x;
  int occ[canonical_side], trial[canonical_side];
  // Every lane follows the same stream and uses lane zero's density.
  StabilizedRng rng(seed, 0, coeff ? final_domain(independent) : coefficient_domain(independent));
  StabilizedRng bootstrap(seed, 0, bootstrap_domain(independent));
  StreamedColumn current;
  double density;
  for (int attempt = 0; attempt < 1024; ++attempt) {
    sector.initial(coeff ? rng : bootstrap, occ);
    current = model.evaluate(canonical_mask(occ, ns));
    density = current.density(d, independent, (coeff || independent) ? result : nullptr, coeff);
    if (!coeff || isfinite(density)) break;
  }
  if (coeff && !isfinite(density)) {
    if (!tid) result[36] = log(0.);
    return;
  }
  if (!coeff && !independent) {
    KrylovPilot pilot[4] = {};
    const int skip = warm < 256 ? warm : 256;
    const int size = count < 256 ? count : 256;
    for (int step = 0; step < skip + size; ++step) {
      double u = sector.propose(rng, occ, trial);
      StreamedColumn next = model.evaluate(canonical_mask(trial, ns));
      double g = next.density(d, independent, nullptr, nullptr);
      if (sector.commit(occ, trial, u, density, g)) {
        current = next;
        density = g;
      }
      if (!tid && step >= skip)
        for (int k = 0; k <= d; ++k) pilot[k].add(current.x[k]);
    }
    if (!tid) for (int k = 0; k < 4; ++k) result[k] = pilot[k].scale(size);
    density = current.density(d, independent, result, nullptr);
  }
  if (coeff && trace) trace += 3ULL * count;
  rcx block = rc(0,0);
  double mean = 0.;
  for (int step = 0; step < warm + count * interval; ++step) {
    double u = sector.propose(rng, occ, trial);
    StreamedColumn next = model.evaluate(canonical_mask(trial, ns));
    double g = next.density(d, independent, result, coeff);
    if (sector.commit(occ, trial, u, density, g)) {
      current = next;
      density = g;
    }
    if (step < warm || (step+1-warm) % interval) continue;
    if (independent) {
      int terms = model.image(canonical_mask(occ, ns), current);
      if (!tid && !coeff) result[3] += terms;
    }
    if (tid) continue;
    const int sample = (step-warm)/interval;
    if (trace) {
      *trace++ = canonical_mask(occ, ns);
      *trace++ = rng.state;
      *trace++ = rng.draws;
    }
    if (!coeff) {
      for (int k = 0; k < 4; ++k) table[4*sample+k] = current.x[k];
      series[sample] = density;
    } else {
      KrylovValue p = krylov_combine(current.x, coeff, result, d);
      KrylovValue h = krylov_combine(current.x + (independent ? 2 : 1), coeff, result, d);
      rcx local = rc_scale(rc_div(h.phase, p.phase), exp(h.log_abs - p.log_abs));
      series[sample] = local.re;
      mean += local.re;
      block = rc_add(block, local);
      if (sample % width == width-1) {
        reinterpret_cast<rcx*>(result+4)[sample/width] = block;
        block = rc(0,0);
      }
    }
  }
  __syncthreads();
  if (coeff) {
    mean = __shfl_sync(0xffffffffu, mean, 0);
    canonical_ess(count, series, mean/count, result);
  } else {
    canonical_moments(count, width, d, nullptr, table, result, series, blocks, independent ? 2 : 1);
  }
}
