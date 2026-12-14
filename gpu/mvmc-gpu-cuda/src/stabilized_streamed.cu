// Mobile sectors with large joint populations. A warp follows one chain,
// cooperating on each Pfaffian. Only lane zero accumulates scaled sums.
struct StreamedColumn {
  KrylovValue x[4];

  __device__ double density(int d, const double* scales, const rcx* coeff) const {
    double g = 0.;
    if (!threadIdx.x) g = coeff ? 2 * krylov_combine(x, coeff, scales, d).log_abs
                                : krylov_guide(x, d, scales);
    return __shfl_sync(0xffffffffu, g, 0);
  }
};

__device__ bool streamed_move(unsigned& bits, unsigned a, unsigned b, int& parity) {
  if (!(bits & a)) return false;
  bits ^= a;
  if (bits & b) return false;
  parity ^= __popc(bits & (a-1)) ^ __popc(bits & (b-1));
  bits |= b;
  return true;
}

// Depth-first evaluation of Psi ... H^d Psi. One stack frame per power,
// preserving row order even when different paths reach the same endpoint.
struct StreamedModel {
  const double* planes;
  int ns, nq, d;

  __device__ StreamedColumn evaluate(unsigned root) const {
    const double* terms = planes + 2ULL*(4*ns*ns+1)*nq;
    int length = int(*terms++) * 6;
    struct Frame {
      unsigned bits;
      int next;
      rcx weight;
      KrylovSum sum[3];
    };
    Frame path[4] = {};
    path[0].bits = root;
    int depth = 0;
    for (;;) {
      Frame& row = path[depth];
      if (depth < d && row.next < length) {
        const double* t = terms + row.next;
        row.next += 6;
        unsigned bits = row.bits;
        int parity = 0;
        if (!streamed_move(bits, unsigned(t[0]), unsigned(t[1]), parity)) continue;
        if (t[2] && !streamed_move(bits, unsigned(t[2]), unsigned(t[3]), parity)) continue;
        rcx w = rc(t[4], t[5]);
        path[++depth] = {bits, 0, parity & 1 ? rc_neg(w) : w, {}};
        continue;
      }
      StreamedColumn column = {};
      column.x[0] = canonical_base(planes, nq, ns, row.bits);
      if (!threadIdx.x) {
        double projection, diagonal;
        streamed_potential(terms + length, ns, row.bits, projection, diagonal);
        column.x[0].log_abs += projection;
        for (int k = 0; k < d-depth; ++k) {
          row.sum[k].add(column.x[k], rc(diagonal,0), 0.);
          column.x[k+1] = row.sum[k].value();
        }
        if (depth) for (int k = 0; k <= d-depth; ++k)
          path[depth-1].sum[k].add(column.x[k], row.weight, 0.);
      }
      if (!depth) return column;
      --depth;
    }
  }
};

extern "C" __global__ void streamed_stabilized(
    int d, int count, int warm, int interval, int width, int ns, int ne, int nq,
    unsigned long long seed, const double* planes, KrylovValue* table, double* series,
    unsigned long long* trace, double* result, rcx* blocks, const rcx* coeff) {
  const StreamedModel model{planes, ns, nq, d};
  const StabilizedSector sector{ns, ne, false};
  const int tid = threadIdx.x;
  int occ[canonical_side], trial[canonical_side];
  // Every lane follows the same stream and uses lane zero's density.
  StabilizedRng rng(seed, 0, coeff ? 0x504c46494e414c31ULL : 0x504c434f45464631ULL);
  StabilizedRng bootstrap(seed, 0, 0x504c424f4f545354ULL);
  StreamedColumn current;
  double density;
  for (int attempt = 0; attempt < 1024; ++attempt) {
    sector.initial(coeff ? rng : bootstrap, occ);
    current = model.evaluate(canonical_mask(occ, ns));
    density = current.density(d, coeff ? result : nullptr, coeff);
    if (!coeff || isfinite(density)) break;
  }
  if (coeff && !isfinite(density)) {
    if (!tid) result[36] = log(0.);
    return;
  }
  if (!coeff) {
    KrylovPilot pilot[4] = {};
    const int skip = warm < 256 ? warm : 256;
    const int size = count < 256 ? count : 256;
    for (int step = 0; step < skip + size; ++step) {
      double u = sector.propose(rng, occ, trial);
      StreamedColumn next = model.evaluate(canonical_mask(trial, ns));
      double g = next.density(d, nullptr, nullptr);
      if (sector.commit(occ, trial, u, density, g)) {
        current = next;
        density = g;
      }
      if (!tid && step >= skip)
        for (int k = 0; k <= d; ++k) pilot[k].add(current.x[k]);
    }
    if (!tid) for (int k = 0; k < 4; ++k) result[k] = pilot[k].scale(size);
    density = current.density(d, result, nullptr);
  }
  if (coeff && trace) trace += 3ULL * count;
  rcx block = rc(0,0);
  double mean = 0.;
  for (int step = 0; step < warm + count * interval; ++step) {
    double u = sector.propose(rng, occ, trial);
    StreamedColumn next = model.evaluate(canonical_mask(trial, ns));
    double g = next.density(d, result, coeff);
    if (sector.commit(occ, trial, u, density, g)) {
      current = next;
      density = g;
    }
    if (tid || step < warm || (step+1-warm) % interval) continue;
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
      KrylovValue h = krylov_combine(current.x+1, coeff, result, d);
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
    canonical_moments(count, width, d, nullptr, table, result, series, blocks, 1);
  }
}
