// Symmetric GC proposals from gc_krylov_proposal.c. The cursor
// and uniform draw belong to the same SplitMix stream as the proposal.
struct GcKrylovSector {
  int spin;  // -2 general, -1 antiparallel, otherwise projected S
  bool triplet;
  int ns;
  __device__ GcMask start(int n, StabilizedRng& rng) const {
    GcMask key = {};
    if (spin > 0) {
      int low = max(n - ns, 0), high = n / 2 - spin;
      int doubles = low + (high == low ? 0 : rng.bounded(high - low + 1));
      int available = ns;
      for (int group = 0; group < 3; ++group) {
        int need = group ? n / 2 - doubles : doubles;
        int free = available;
        for (int i = 0; need && i < ns; ++i) {
          if (key.occupied(i) || key.occupied(ns+i)) continue;
          if (need == free || rng.bounded(free) < need) {
            if (group != 2) key.flip(i);
            if (group != 1) key.flip(ns+i);
            --available;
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
            key.flip(ns * group + i);
            --need;
          }
        }
      }
    }
    return key;
  }
  __device__ GcMask uniform(StabilizedRng& rng) const {
    GcMask key = {};
    if (spin == -2) {
      for (int i = 0; i < 2 * ns - 1; ++i) if (rng.bounded(2)) key.flip(i);
      if (key.count() & 1) key.flip(2*ns-1);
      return key;
    }
    int need = ns;
    for (int i = 0; i < 2 * ns; ++i) {
      bool take = rng.bounded(2 * ns - i) < need;
      need -= take;
      if (take == (i < ns)) key.flip(i);
    }
    return key;
  }
  __device__ void pair(int n, StabilizedRng& rng, int& a, int& b) const {
    a = rng.bounded(n);
    b = rng.bounded(n-1);
    b += b >= a;
  }
  __device__ GcMask propose(GcMask key, StabilizedRng& rng) const {
    const int kind = rng.bounded(16);
    if (!kind) return uniform(rng);
    int a, b;
    if ((spin > 0 || triplet) && kind <= 8) {
      if (ns < 2) return key;
      int c, d;
      pair(ns, rng, a, b);
      pair(ns, rng, c, d);
      c += ns; d += ns;
      const int n = key.occupied(a)+key.occupied(b)+key.occupied(c)+key.occupied(d);
      if (n == 0 || n == 4) { key.flip(a); key.flip(b); key.flip(c); key.flip(d); }
      return key;
    }
    if (spin > 0 && kind <= 10) {
      int up = 0, down = 0;
      for (int i = 0; i < ns; ++i) {
        if (key.occupied(i) != key.occupied(ns+i)) {
          if (key.occupied(i)) ++up;
          else ++down;
        }
      }
      if (!up || !down) return key;
      up = rng.bounded(up);
      down = rng.bounded(down);
      for (int i = 0; i < ns; ++i) {
        if (key.occupied(i) != key.occupied(ns+i) &&
            (key.occupied(i) ? up-- : down--) == 0) {
          key.flip(i); key.flip(ns+i);
        }
      }
      return key;
    }
    if (spin == -2) {
      pair(2*ns,rng,a,b);
    } else if (rng.bounded(2) == 0) {
      a = rng.bounded(ns);
      b = ns + rng.bounded(ns);
      if (key.occupied(a) != key.occupied(b)) return key;
    } else {
      const int shift = ns * rng.bounded(2);
      // C draws the spin before a one-site exchange becomes a self-loop.
      if (ns < 2) return key;
      pair(ns,rng,a,b);
      a += shift; b += shift;
      if (key.occupied(a) == key.occupied(b)) return key;
    }
    key.flip(a); key.flip(b);
    return key;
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
__device__ __noinline__ void gc_base_value(const double* model, int nq, int ns, GcMask key,
    bool forbidden, double projection, KrylovValue* table, double* errors, rcx* scratch = nullptr) {
  const int tid = threadIdx.x, width = 2*ns;
  int sites[gc_side], n = 0;
  for (int i = 0; i < width; ++i) if (key.occupied(i)) sites[n++] = i;
  __shared__ rcx local[gc_shared*gc_shared], tau[gc_side], u[gc_side];
  rcx* A = n > gc_shared ? scratch : local;
  GcKrylovSum total;
  if (!forbidden) {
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
  if (!tid) total.store(table, errors, 0, projection);
}

extern "C" __global__ void gc_pl_base(const double* model, int nq, int ns, KrylovValue* table,
                                       double* errors) {
  const int key = blockIdx.x, states = 1 << (2*ns);
  const double* p = model + ns+4 + 2*(4*ns*ns+1)*nq;
  gc_base_value(model,nq,ns,GcMask{{unsigned(key)}},p[states+key] != 0.,p[key],table+3*key,errors+3*key);
}

// Three consecutive powers and their cancellation disks. Only lane zero
// accumulates sums. One block cooperates on each requested Pfaffian.
struct GcColumn {
  KrylovValue x[3];
  double error[3];

  __device__ void fit(const rcx* coeff, const double* scales) {
    GcKrylovSum psi, h;
    for (int j = 0; j < 2; ++j) {
      psi.add(x[j],error[j],coeff[j],scales[j]);
      h.add(x[j+1],error[j+1],coeff[j],scales[j]);
    }
    KrylovValue a = psi.sum.value(), b = h.sum.value();
    error[0] = psi.unresolved(a) || (!rc_zero(a.phase) && h.unresolved(b));
    rcx energy = rc_zero(a.phase) || rc_zero(b.phase) ? rc(0.,0.) :
        rc_scale(rc_div(b.phase,a.phase),exp(b.log_abs-a.log_abs));
    x[0] = {energy,a.log_abs};
  }
};

struct GcEvaluator {
  const double* model;
  int ns, nq;
  rcx* scratch;

  __device__ GcColumn base(const GcRow& row) const {
    GcColumn v = {};
    gc_base_value(model,nq,ns,row.source,row.forbidden,row.projection,v.x,v.error,scratch);
    return v;
  }

  // Keep coincident diagonal contributions in their sorted row position.
  // A self edge can reuse the base of its parent without a new elimination.
  __device__ __noinline__ GcColumn evaluate(GcMask key) const {
    const double* metadata = model + ns+4 + 2*(4*ns*ns+1)*nq;
    GcRow root(metadata,ns,key);
    GcColumn column = base(root);
    GcKrylovSum first, second;
    GcMask y;
    rcx h;
    while (root.next(y,h)) {
      GcRow row(metadata,ns,y);
      GcColumn child = y == key ? column : base(row);
      GcKrylovSum inner;
      GcMask z;
      rcx w;
      while (row.next(z,w)) {
        GcColumn leaf = z == y ? child : z == key ? column : base(GcRow(metadata,ns,z));
        if (!threadIdx.x) inner.add(leaf.x[0],leaf.error[0],w,0.);
      }
      if (!threadIdx.x) {
        inner.store(child.x,child.error,1,0.);
        first.add(child.x[0],child.error[0],h,0.);
        second.add(child.x[1],child.error[1],h,0.);
      }
    }
    if (!threadIdx.x) {
      first.store(column.x,column.error,1,0.);
      second.store(column.x,column.error,2,0.);
    }
    return column;
  }

  // The compact path runs on lane zero. The streamed path broadcasts the
  // same values to all lanes so the next collective uses a uniform key.
  __device__ __noinline__ GcColumn read(GcMask key, const KrylovValue* table,
                           const double* errors = nullptr, const rcx* coeff = nullptr,
                           const double* scales = nullptr) const {
    if (!nq) {
      GcColumn v = {};
      if (coeff) {
        v.x[0] = table[3*key.word[0]];
        v.error[0] = errors[3*key.word[0]];
      } else {
        for (int j = 0; j < 3; ++j) v.x[j] = table[3*key.word[0]+j];
      }
      return v;
    }
    __shared__ GcColumn shared;
    GcColumn v = evaluate(key);
    if (!threadIdx.x) {
      if (coeff) v.fit(coeff,scales);
      shared = v;
    }
    __syncthreads();
    v = shared;
    __syncthreads();
    return v;
  }
};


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
__device__ void gc_pl_trace(GcWord* trace, int i, const GcMask& key, const StabilizedRng& rng, int ns) {
  if (!trace) return;
  const int words = (2*ns+63)/64;
  trace += (words+2ULL)*i;
  for (int w = 0; w < words; ++w) trace[w] = key.word[w];
  trace[words] = rng.state;
  trace[words+1] = rng.draws;
}

// Every chain owns a report followed by a checkpoint. The end of the
// pilot releases that checkpoint for the final-chain refinement protocol.
__device__ double* gc_pl_checkpoint(double* output, int ns) {
  return output + 37 + (2*ns + 1) + 16*3;
}

__device__ bool gc_pl_invalid(KrylovValue v) {
  return !rc_finite(v.phase) || (!rc_zero(v.phase) && !isfinite(v.log_abs));
}

// The common scale reduction overwrites slots 0..2. Keep a failed start
// in the selected-particle slot so a resume cannot read an invalid key.
__device__ void gc_pl_failed(double* output, rcx* blocks, int nblocks, int pilot_only) {
  if (!threadIdx.x) {
    output[3] = -1.;
    if (pilot_only) {
      for (int k = 0; k < 3; ++k) output[k] = log(0.);
    }
  }
  if (pilot_only) return;
  for (int j = threadIdx.x; j < 12*nblocks; j += blockDim.x) blocks[j] = rc(log(0.),0.);
}

extern "C" __global__ void gc_pl_measure(const double* model, KrylovValue* table,
    int ns, int count, int warm, int interval, int width, GcWord seed, double* series,
    double* output, rcx* blocks, GcWord* trace, int nq,
    int series_stride, int output_stride, int pilot_only) {
  const size_t id = blockIdx.x;
  const int nblocks = (size_t(gridDim.x)*count) / width;
  const int words = (2*ns+63)/64;
  const bool resume = gridDim.x > 1 && !pilot_only;
  series += id * series_stride;
  output += id * output_stride;
  if (!pilot_only) blocks += id * nblocks * 12;
  if (nq) table += id * count * 3;
  if (trace) trace += 2*id * count * (words+2);
  double* checkpoint = gc_pl_checkpoint(output, ns);
  GcEvaluator evaluator{model,ns,nq,reinterpret_cast<rcx*>(series + count)};
  const int tid = threadIdx.x;
  GcKrylovSector sector{int(model[0]), model[1] != 0., ns};
  int* saved = reinterpret_cast<int*>(series);
  const int states = nq ? 0 : 1 << (2*ns);
  // Cache the complete guide when one lane per key fits. Large sectors
  // evaluate visited keys only, keeping the workspace independent of ns.
  __shared__ double guides[256];
  const bool cached = !nq && states <= blockDim.x;
  if (!resume && cached && tid < states) guides[tid] = krylov_guide(table + 3*tid, 2, nullptr);
  GcMask key = {};
  bool initialized = false;
  GcColumn current = {};
  bool bad = resume && output[3] < 0.;
  if (!resume) {
    for (int k = tid; k < 3*states; k += blockDim.x) bad |= gc_pl_invalid(table[k]);
  }
  if (__syncthreads_or(bad)) {
    gc_pl_failed(output, blocks, nblocks, pilot_only);
    return;
  }
  StabilizedRng chain(seed,id,0x504c434f45464631ULL);
  if (resume && (!tid || nq)) {
    // Restore the accepted endpoint without consuming a draw. For
    // streamed chains all lanes must enter the same Pfaffian collective.
    for (int w = 0; w < words; ++w) key.word[w] = __double_as_longlong(checkpoint[w]);
    chain.state = __double_as_longlong(checkpoint[words]);
    chain.draws = __double_as_longlong(checkpoint[words+1]);
    current = evaluator.read(key,table);
    initialized = true;
  } else if (!resume && (!tid || nq)) {
    StabilizedRng bootstrap(seed,id,0x504c424f4f545354ULL);

    for (int s = 0; !initialized && s < model[2]; ++s) {
      const int n = model[3+s];
      for (int trial = 0; trial < 100; ++trial) {
        GcMask k = sector.start(n, bootstrap);
        current = evaluator.read(k,table);
        if (sector.spin <= 0 || !rc_zero(current.x[0].phase)) {
          if (!tid) output[3] = n;
          key = k;
          initialized = true;
          break;
        }
      }
    }
    if (initialized) {
      KrylovPilot pilot[3] = {};
      double guide = cached ? guides[key.word[0]] : krylov_guide(current.x, 2, nullptr);
      bad |= !isfinite(guide);
      const int skip = min(256,warm), length = min(256,count);
      for (int i = 0; i < skip + length; ++i) {
        GcMask next = sector.propose(key, chain);
        GcColumn candidate = evaluator.read(next,table);
        double trial = cached ? guides[next.word[0]] : krylov_guide(candidate.x, 2, nullptr);
        bad |= !isfinite(trial);
        if (log(chain.uniform()) < trial - guide) { key = next; current = candidate; guide = trial; }
        if (!tid && i >= skip) {
          for (int k = 0; k < 3; ++k) {
            bad |= gc_pl_invalid(current.x[k]);
            pilot[k].add(current.x[k]);
          }
        }
      }
      if (!tid && pilot_only) {
        for (int w = 0; w < words; ++w) checkpoint[w] = __longlong_as_double(key.word[w]);
        checkpoint[words] = __longlong_as_double(chain.state);
        checkpoint[words+1] = __longlong_as_double(chain.draws);
        for (int k = 0; k < 3; ++k)
          output[k] = pilot[k].sum == 0. ? log(0.) : pilot[k].peak + log(pilot[k].sum);
      } else if (!tid) {
        for (int k = 0; k < 3; ++k) output[k] = pilot[k].scale(length);
      }
    }
  }
  if (__syncthreads_or(bad || (!tid && !initialized))) {
    gc_pl_failed(output, blocks, nblocks, pilot_only);
    return;
  }
  if (pilot_only) return;
  if (cached && tid < states) guides[tid] = krylov_guide(table + 3*tid, 2, output);
  __syncthreads();
  if (!tid || nq) {
    double guide = cached ? guides[key.word[0]] : krylov_guide(current.x, 2, output);
    for (int i = 0; i < warm + count*interval; ++i) {
      GcMask next = sector.propose(key, chain);
      GcColumn candidate = evaluator.read(next,table);
      double trial = cached ? guides[next.word[0]] : krylov_guide(candidate.x, 2, output);
      if (log(chain.uniform()) < trial - guide) { key = next; current = candidate; guide = trial; }
      if (!tid && i >= warm && (i-warm+1)%interval == 0) {
        int sample = (i-warm)/interval;
        saved[sample] = nq ? sample : int(key.word[0]);
        if (nq) for (int j = 0; j < 3; ++j) {
          KrylovValue v = current.x[j];
          bad |= gc_pl_invalid(v);
          table[3ULL*sample+j] = v;
        }
        gc_pl_trace(trace,sample,key,chain,ns);
      }
    }
  }
  if (__syncthreads_or(bad)) {
    gc_pl_failed(output, blocks, nblocks, pilot_only);
    return;
  }
  // Intersect each global jackknife block with this chain's sample
  // range. Empty intersections write zero for the ordered reduction.
  const long long offset = (long long)id * count;
  for (int idx = tid; idx < 12*nblocks; idx += blockDim.x) {
    rcx part = rc(0.,0.);
    const long long begin = (long long)(idx/12)*width - offset;
    const long long end = begin + width;
    for (long long i = begin < 0 ? 0 : begin; i < end && i < count; ++i) {
      int k = saved[i];
      const KrylovValue* column = table + 3ULL*k;
      double guide = cached ? guides[k] : krylov_guide(column, 2, output);
      part = rc_add(part,krylov_moment(column, output, guide,
                                       idx%2, (idx/2)%2, (idx/4)%3, 1));
    }
    blocks[idx] = part;
  }
}

// After the fit no other key needs this row. Replace its first phase,
// log and error with the local energy, log density and ambiguity flag.
// The final chain can then resume without repeating any contraction.
extern "C" __global__ void gc_pl_fit(KrylovValue* table, double* errors,
    int states, const rcx* coeff, const double* scales) {
  int key = blockIdx.x * blockDim.x + threadIdx.x;
  if (key >= states) return;
  GcColumn v;
  for (int j = 0; j < 3; ++j) {
    v.x[j] = table[3*key+j];
    v.error[j] = errors[3*key+j];
  }
  v.fit(coeff,scales);
  table[3*key] = v.x[0];
  errors[3*key] = v.error[0];
}

// Layout: three log scales, selected initial N, up to 16 complex block
// energies, effective sample count, 2*ns+1 histogram bins and 16 number triples.
extern "C" __global__ void gc_pl_final(const double* model, const KrylovValue* table,
    const double* errors, int ns, int count, int warm, int interval, int width, GcWord seed,
    double* series, double* output, GcWord* trace,
    int check_nodes, int nq, const rcx* coeff, int resume, double refined_log, double refined_re, double refined_im,
    int series_stride, int output_stride, int first_chain) {
  // Resuming a suspended chain launches just its block. Its buffers and
  // global sample indices still use the original chain number.
  const size_t id = size_t(first_chain) + blockIdx.x;
  const int words = (2*ns+63)/64;
  series += id * series_stride;
  output += id * output_stride;
  if (nq) table += id * count * 3;
  if (trace) trace += (2*id+1) * count * (words+2);
  const int tid = threadIdx.x;
  GcKrylovSector sector{int(model[0]), model[1] != 0., ns};
  const int numbers = 37 + 2*ns + 1;
  __shared__ double covariance[256], mean;
  __shared__ int done;
  if (!tid || nq) {
    GcEvaluator evaluator{model,ns,nq,reinterpret_cast<rcx*>(series + count)};
    StabilizedRng rng(seed,id,0x504c46494e414c31ULL);
    // Checkpoint stays on device. A resume consumes the host decision for
    // the interrupted step, including its save, without drawing again.
    double* saved = gc_pl_checkpoint(output, ns);
    // Keep the 4-word mailbox for short chains. Additional word pairs
    // temporarily occupy the first histogram bins and are restored on resume.
    GcMask key = {};
    bool initialized = false;
    int first = 0;
    double current_log = 0.;
    rcx current_energy = rc(0.,0.);
    if (resume) {
      first = int(saved[0]);
      rng.state = __double_as_longlong(saved[1]);
      rng.draws = __double_as_longlong(saved[2]);
      if (!tid) mean = saved[3];
      key.word[0] = __double_as_longlong(output[resume == 2 ? 34 : 33]);
      for (int w = 1; w < words; ++w)
        key.word[w] = __double_as_longlong(output[37+2*(w-1)+(resume == 2)]);
      initialized = true;
      current_log = resume == 2 ? refined_log : saved[4];
      current_energy = resume == 2 ? rc(refined_re,refined_im) : rc(saved[5],saved[6]);
      // Read the entire mailbox before thread zero restores histogram bins.
      if (nq) __syncthreads();
      if (!tid) {
        for (int i = 0; i < 3; ++i) output[33+i] = saved[7+i];
        for (int i = 0; i < 2*(words-1); ++i) output[37+i] = saved[10+i];
      }
    } else {
      for (int attempt = 0; attempt < 1024; ++attempt) {
        const GcMask k = attempt%2 ? sector.uniform(rng) : sector.start(int(output[3]),rng);
        GcColumn v = evaluator.read(k,table,errors,coeff,output);
        const KrylovValue trial = v.x[0];
        if (!v.error[0] && isfinite(trial.log_abs) && rc_finite(trial.phase)) {
          key = k;
          initialized = true;
          current_log = trial.log_abs;
          current_energy = trial.phase;
          break;
        }
      }
      if (!tid) mean = 0.;
    }
    if (!tid) output[36] = !initialized ? -1. : 0.;
    for (int step = first; initialized && step < warm + count*interval; ++step) {
      if (!resume || step != first) {
        GcMask next = sector.propose(key,rng);
        double draw = rng.uniform();
        GcColumn v = evaluator.read(next,table,errors,coeff,output);
        const KrylovValue trial = v.x[0];
        if (v.error[0] || !rc_finite(trial.phase) || (check_nodes && trial.log_abs == log(0.))) {
          if (tid) break;
          saved[0] = step;
          saved[1] = __longlong_as_double(rng.state);
          saved[2] = __longlong_as_double(rng.draws);
          saved[3] = mean;
          saved[4] = current_log;
          saved[5] = current_energy.re;
          saved[6] = current_energy.im;
          for (int i = 0; i < 3; ++i) saved[7+i] = output[33+i];
          // These are raw words, including masks with all exponent bits set.
          output[33] = __longlong_as_double(key.word[0]);
          output[34] = __longlong_as_double(next.word[0]);
          for (int w = 1; w < words; ++w) {
            int i = 2*(w-1);
            saved[10+i] = output[37+i];
            saved[11+i] = output[38+i];
            output[37+i] = __longlong_as_double(key.word[w]);
            output[38+i] = __longlong_as_double(next.word[w]);
          }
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
      if (!tid && step >= warm && (step-warm+1)%interval == 0) {
        int sample = (step-warm)/interval;
        int block = (id * count + sample) / width, n = key.count();
        series[sample] = current_energy.re;
        mean += series[sample];
        output[4+2*block] += current_energy.re;
        output[5+2*block] += current_energy.im;
        output[37+n] += 1.;
        output[numbers+3*block] += 1.;
        output[numbers+1+3*block] += n;
        output[numbers+2+3*block] += n*n;
        gc_pl_trace(trace,sample,key,rng,ns);
      }
    }
    if (!tid) {
      mean /= count;
      done = output[36] < 0.;
    }
  }
  __syncthreads();
  if (done) return;
  // Geyer's paired initial-positive sequence.
  double variance = 0., sum = 0.;
  for (long long base = 0; base < count; base += blockDim.x) {
    const long long lag = base + tid;
    double cov = 0.;
    for (int i = 0; i < count-lag; ++i)
      cov += (series[i]-mean)*(series[i+lag]-mean);
    covariance[tid] = cov/count;
    __syncthreads();
    if (!tid) {
      if (!base) variance = covariance[0];
      for (int k = 0; k < blockDim.x && base+k < count; k += 2) {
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
