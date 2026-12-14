// Symmetric GC proposals from gc_krylov_proposal.c. The cursor
// and uniform draw belong to the same SplitMix stream as the proposal.
struct GcKrylovSector {
  int spin;  // -2 general, -1 antiparallel, otherwise projected S
  bool triplet;
  int ns;
  __device__ int start(int n, StabilizedRng& rng) const {
    int key = 0;
    if (spin > 0) {
      int low = max(n - ns, 0), high = n / 2 - spin;
      int doubles = low + (high == low ? 0 : rng.bounded(high - low + 1));
      for (int group = 0; group < 3; ++group) {
        int need = group ? n / 2 - doubles : doubles;
        int free = ns - __popc((key | (key >> ns)) & ((1 << ns) - 1));
        for (int i = 0; need && i < ns; ++i) {
          if (key & (((1 << ns) + 1) << i)) continue;
          if (need == free || rng.bounded(free) < need) {
            key |= (group == 0 ? (1 << ns) + 1 : group == 1 ? 1 : (1 << ns)) << i;
            --need;
          }
          --free;
        }
      }
    } else {
      const int groups = spin == -2 ? 1 : 2;
      for (int group = 0; group < groups; ++group) {
        int need = n / groups;
        for (int i = 0; i < 2 * ns / groups; ++i) {
          if (rng.bounded(2 * ns / groups - i) < need) {
            key |= 1 << (ns * group + i);
            --need;
          }
        }
      }
    }
    return key;
  }
  __device__ int uniform(StabilizedRng& rng) const {
    int key = 0;
    if (spin == -2) {
      for (int i = 0; i < 2 * ns - 1; ++i) key |= int(rng.bounded(2)) << i;
      return key | ((__popc(key) & 1) << (2 * ns - 1));
    }
    int need = ns;
    for (int i = 0; i < 2 * ns; ++i) {
      bool take = rng.bounded(2 * ns - i) < need;
      need -= take;
      if (take == (i < ns)) key |= 1 << i;
    }
    return key;
  }
  __device__ int pair(int n, StabilizedRng& rng) const {
    int a = rng.bounded(n);
    int b = rng.bounded(n - 1);
    return (1 << a) | (1 << (b + (b >= a)));
  }
  __device__ int choose(int bits, StabilizedRng& rng) const {
    int k = rng.bounded(__popc(bits));
    while (k--) bits &= bits - 1;
    return bits & -bits;
  }
  __device__ int propose(int key, StabilizedRng& rng) const {
    const int kind = rng.bounded(16);
    if (!kind) return uniform(rng);
    if ((spin > 0 || triplet) && kind <= 8) {
      int mask = pair(ns, rng);
      mask |= pair(ns, rng) << ns;
      return !(key & mask) || (key & mask) == mask ? key ^ mask : key;
    }
    if (spin > 0 && kind <= 10) {
      int up = key & ~(key >> ns) & ((1 << ns) - 1), dn = (key >> ns) & ~key;
      if (!up || !dn) return key;
      int mask = choose(up, rng);
      mask |= choose(dn, rng);
      return key ^ (((1 << ns) + 1) * mask);
    }
    if (spin == -2) return key ^ pair(2 * ns, rng);
    if (rng.bounded(2) == 0) {
      int mask = 1 << rng.bounded(ns);
      mask |= (1 << ns) << rng.bounded(ns);
      return !(key & mask) || (key & mask) == mask ? key ^ mask : key;
    }
    int shift = ns * rng.bounded(2);
    int mask = pair(ns, rng) << shift;
    return __popc(key & mask) == 1 ? key ^ mask : key;
  }
};

// GC distinguishes an exact structural zero from an unresolved cancellation.
// Carry the ordered-sum 32-epsilon error disk in the same log scale.
__device__ double gc_log_add(double a, double b) {
  return a == log(0.) ? b : b == log(0.) ? a : fmax(a,b) + log1p(exp(-fabs(a-b)));
}
struct GcKrylovSum {
  KrylovSum sum = {};
  double error = log(0.);
  __device__ void add(KrylovValue child, double child_error, rcx h, double scale) {
    if (rc_zero(h)) return;
    sum.add(child, h, scale);
    const double log_h = scale + log(rc_abs(h));
    error = gc_log_add(error, gc_log_add(log_h + child_error,
                         log(32. / (1ULL << 52)) + log_h + child.log_abs));
  }
  __device__ bool unresolved(KrylovValue value) const {
    return error > log(0.) && value.log_abs <= error;
  }
  __device__ void store(KrylovValue* table, double* errors, int k, double projection) {
    KrylovValue value = sum.value();
    if (unresolved(value)) {
      error = gc_log_add(error, value.log_abs);
      value = {rc(0.,0.),log(0.)};
    }
    value.log_abs += projection;
    table[k] = value;
    errors[k] = error + projection;
  }
};

// Compute the QP sum from ordered occupied planes. Reversing both axes
// restores the (-1)^(n/2) sign of Pf(-S) and pivots from the final column.
extern "C" __global__ void gc_pl_base(const double* model, int nq, int ns, KrylovValue* table,
                                       double* errors) {
  const int key = blockIdx.x, tid = threadIdx.x;
  // Rust bounds ns to 2..10. A block owns one occupied skew matrix.
  const int width = 2*ns, states = 1 << width;
  int sites[20], n = 0;
  for (int i = 0; i < width; ++i) if (key & (1 << i)) sites[n++] = i;
  const double* projections = model + (ns+4) + 2*(width*width+1)*nq;
  __shared__ rcx A[400], tau[20], u[20];
  GcKrylovSum total;
  if (!projections[states + key]) {
    for (int q = 0; q < nq; ++q) {
      const rcx* plane = reinterpret_cast<const rcx*>(model + (ns+4)) + (width*width+1)*q;
      for (int i = tid; i < n*n; i += blockDim.x) {
        int row = sites[n-1-i%n], col = sites[n-1-i/n];
        A[i] = rc_neg(plane[width*row+col]);
      }
      __syncthreads();
      double scale;
      rcx pf = rc_block_pfaffian_unblocked(A,n,tau,u,&scale);
      if (!tid) total.add({pf, rc_zero(pf) ? log(0.) : scale}, log(0.), plane[width*width], 0.);
    }
  }
  if (!tid) total.store(table, errors, 3*key, projections[key]);
}

// One ordered sparse multiply per launch. A row consumes only completed
// entries from the previous power, even when its targets span many blocks.
extern "C" __global__ void gc_pl_powers(const double* model, int nq, int ns,
    KrylovValue* table, double* errors, int step) {
  const int key = blockIdx.x * blockDim.x + threadIdx.x;
  const int width = 2*ns, states = 1 << width;
  if (key >= states) return;
  const double* rows = model + (ns+4) + 2*(width*width+1)*nq + 2*states;
  GcKrylovSum total;
  for (int t = rows[key]; t < rows[key+1]; ++t) {
    const double* term = rows + states + 1 + 3*t;
    const int k = 3*int(term[0]) + step - 1;
    total.add(table[k], errors[k], rc(term[1],term[2]), 0.);
  }
  total.store(table, errors, 3*key+step, 0.);
}

using GcWord = StabilizedRng::Word;
__device__ void gc_pl_trace(GcWord* trace, int i, int key, const StabilizedRng& rng) {
  if (!trace) return;
  trace[3ULL*i] = key;
  trace[3ULL*i+1] = rng.state;
  trace[3ULL*i+2] = rng.draws;
}

extern "C" __global__ void gc_pl_measure(const double* model, const KrylovValue* table,
    int ns, int count, int warm, int interval, int width, GcWord seed, double* series,
    double* output, rcx* blocks, GcWord* trace) {
  const int tid = threadIdx.x;
  GcKrylovSector sector{int(model[0]), model[1] != 0., ns};
  int* saved = reinterpret_cast<int*>(series);
  const int states = 1 << (2*ns);
  // Cache the complete guide when one lane per key fits. Large sectors
  // evaluate visited keys only, keeping the workspace independent of ns.
  __shared__ double guides[256];
  const bool cached = states <= blockDim.x;
  if (cached && tid < states) guides[tid] = krylov_guide(table + 3*tid, 2, nullptr);
  int key = -1;
  bool bad = false;
  for (int k = tid; k < 3*states; k += blockDim.x) {
    KrylovValue v = table[k];
    bad |= !rc_finite(v.phase) || (!rc_zero(v.phase) && !isfinite(v.log_abs));
  }
  if (__syncthreads_or(bad)) {
    if (tid < 12 * (count / width)) blocks[tid] = rc(log(0.),0.);
    return;
  }
  StabilizedRng chain(seed,0,0x504c434f45464631ULL);
  if (!tid) {
    StabilizedRng bootstrap(seed,0,0x504c424f4f545354ULL);

    for (int s = 0; key < 0 && s < model[2]; ++s) {
      const int n = model[3+s];
      for (int trial = 0; trial < 100; ++trial) {
        int k = sector.start(n, bootstrap);
        if (sector.spin <= 0 || !rc_zero(table[3*k].phase)) {
          output[3] = n;
          key = k;
          break;
        }
      }
    }
    if (key >= 0) {
      KrylovPilot pilot[3] = {};
      double guide = cached ? guides[key] : krylov_guide(table + 3*key, 2, nullptr);
      const int skip = min(256,warm), length = min(256,count);
      for (int i = 0; i < skip + length; ++i) {
        int next = sector.propose(key, chain);
        double trial = cached ? guides[next] : krylov_guide(table + 3*next, 2, nullptr);
        if (log(chain.uniform()) < trial - guide) { key = next; guide = trial; }
        if (i >= skip) for (int k = 0; k < 3; ++k) pilot[k].add(table[3*key+k]);
      }
      for (int k = 0; k < 3; ++k) output[k] = pilot[k].scale(length);
    }
  }
  if (__syncthreads_or(!tid && key < 0)) {
    if (tid < 12 * (count / width)) blocks[tid] = rc(log(0.),0.);
    return;
  }
  if (cached && tid < states) guides[tid] = krylov_guide(table + 3*tid, 2, output);
  __syncthreads();
  if (!tid) {
    double guide = cached ? guides[key] : krylov_guide(table + 3*key, 2, output);
    for (int i = 0; i < warm + count*interval; ++i) {
      int next = sector.propose(key, chain);
      double trial = cached ? guides[next] : krylov_guide(table + 3*next, 2, output);
      if (log(chain.uniform()) < trial - guide) { key = next; guide = trial; }
      if (i >= warm && (i-warm+1)%interval == 0) {
        int sample = (i-warm)/interval;
        saved[sample] = key;
        gc_pl_trace(trace,sample,key,chain);
      }
    }
  }
  __syncthreads();
  if (tid < 12 * (count / width)) {
    rcx part = rc(0.,0.);
    for (int i = 0; i < width; ++i) {
      int k = saved[(tid/12)*width+i];
      double guide = cached ? guides[k] : krylov_guide(table+3*k, 2, output);
      part = rc_add(part,krylov_moment(table+3*k, output, guide,
                                       tid%2, (tid/2)%2, (tid/4)%3, 1));
    }
    blocks[tid] = part;
  }
}

// After the fit no other key needs this row. Replace its first phase,
// log and error with the local energy, log density and ambiguity flag.
// The final chain can then resume without repeating any contraction.
extern "C" __global__ void gc_pl_fit(KrylovValue* table, double* errors,
    int states, const rcx* coeff, const double* scales) {
  int key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key >= states) return;
  GcKrylovSum psi, h;
  for (int j = 0; j < 2; ++j) {
    int k = 3*key+j;
    psi.add(table[k],errors[k],coeff[j],scales[j]);
    h.add(table[k+1],errors[k+1],coeff[j],scales[j]);
  }
  KrylovValue a = psi.sum.value(), b = h.sum.value();
  errors[3*key] = psi.unresolved(a) || (!rc_zero(a.phase) && h.unresolved(b));
  rcx energy = rc_zero(a.phase) || rc_zero(b.phase) ? rc(0.,0.) :
      rc_scale(rc_div(b.phase,a.phase),exp(b.log_abs-a.log_abs));
  table[3*key] = {energy,a.log_abs};
}

// Layout: three log scales, selected initial N, up to 16 complex block
// energies, effective sample count, 2*ns+1 histogram bins and 16 number triples.
extern "C" __global__ void gc_pl_final(const double* model, const KrylovValue* table,
    const double* errors, int ns, int count, int warm, int interval, int width, GcWord seed,
    double* series, double* output, GcWord* trace,
    int check_nodes, int resume, double refined_log, double refined_re, double refined_im) {
  const int tid = threadIdx.x;
  GcKrylovSector sector{int(model[0]), model[1] != 0., ns};
  const int numbers = 37 + 2*ns + 1;
  __shared__ double covariance[256], mean;
  __shared__ int done;
  if (!tid) {
    StabilizedRng rng(seed,0,0x504c46494e414c31ULL);
    // Checkpoint stays on device. A resume consumes the host decision for
    // the interrupted step, including its save, without drawing again.
    double* saved = output + numbers + 16*3;
    int key = -1, first = 0;
    double current_log = 0.;
    rcx current_energy = rc(0.,0.);
    if (resume) {
      first = int(saved[0]);
      rng.state = __double_as_longlong(saved[1]);
      rng.draws = __double_as_longlong(saved[2]);
      mean = saved[3];
      key = int(output[resume == 2 ? 34 : 33]);
      current_log = resume == 2 ? refined_log : saved[4];
      current_energy = resume == 2 ? rc(refined_re,refined_im) : rc(saved[5],saved[6]);
      for (int i = 0; i < 3; ++i) output[33+i] = saved[7+i];
    } else {
      for (int attempt = 0; attempt < 1024; ++attempt) {
        const int k = attempt%2 ? sector.uniform(rng) : sector.start(int(output[3]),rng);
        const KrylovValue trial = table[3*k];
        if (!errors[3*k] && isfinite(trial.log_abs) && rc_finite(trial.phase)) {
          key = k;
          current_log = trial.log_abs;
          current_energy = trial.phase;
          break;
        }
      }
      mean = 0.;
    }
    output[36] = key < 0 ? -1. : 0.;
    for (int step = first; key >= 0 && step < warm + count*interval; ++step) {
      if (!resume || step != first) {
        int next = sector.propose(key,rng);
        double draw = rng.uniform();
        const KrylovValue trial = table[3*next];
        if (errors[3*next] || !rc_finite(trial.phase) || (check_nodes && trial.log_abs == log(0.))) {
          saved[0] = step;
          saved[1] = __longlong_as_double(rng.state);
          saved[2] = __longlong_as_double(rng.draws);
          saved[3] = mean;
          saved[4] = current_log;
          saved[5] = current_energy.re;
          saved[6] = current_energy.im;
          for (int i = 0; i < 3; ++i) saved[7+i] = output[33+i];
          output[33] = key;
          output[34] = next;
          output[35] = draw;
          output[36] = -2.;
          break;
        }
        if (log(draw) < 2.*(trial.log_abs-current_log)) {
          key = next;
          current_log = trial.log_abs;
          current_energy = trial.phase;
        }
      }
      if (step >= warm && (step-warm+1)%interval == 0) {
        int sample = (step-warm)/interval;
        int block = sample / width, n = __popc(key);
        series[sample] = current_energy.re;
        mean += series[sample];
        output[4+2*block] += current_energy.re;
        output[5+2*block] += current_energy.im;
        output[37+n] += 1.;
        output[numbers+3*block] += 1.;
        output[numbers+1+3*block] += n;
        output[numbers+2+3*block] += n*n;
        gc_pl_trace(trace,count+sample,key,rng);
      }
    }
    mean /= count;
    done = output[36] < 0.;
  }
  __syncthreads();
  if (done) return;
  // Geyer's paired initial-positive sequence.
  double variance = 0., sum = 0.;
  for (long long base = 0; base < count; base += 256) {
    const long long lag = base + tid;
    double cov = 0.;
    for (int i = 0; i < count-lag; ++i)
      cov += (series[i]-mean)*(series[i+lag]-mean);
    covariance[tid] = cov/count;
    __syncthreads();
    if (!tid) {
      if (!base) variance = covariance[0];
      for (int k = 0; k < 256 && base+k < count; k += 2) {
        const double pair = (covariance[k]+covariance[k+1])/variance;
        if (!(pair > 0.)) { done = 1; break; }
        sum += pair;
      }
    }
    __syncthreads();
    if (done) break;
  }
  if (!tid) output[36] = count / fmax(1.,2.*sum-1.);
}
