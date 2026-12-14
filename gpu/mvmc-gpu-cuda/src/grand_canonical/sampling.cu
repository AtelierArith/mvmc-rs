// One interleaved tape column per walker. Only the words actually used by
// that chain advance its cursor. Exhaustion is a hard error, never a wrap.
struct GcDraw {
  const unsigned* words;
  int stride, capacity, index;
  int* error;

  __device__ unsigned word() {
    if (index >= capacity) {
      atomicOr(error, 2);
      return ~0u;
    }
    return words[(size_t)index++ * stride];
  }

  // GCAntiDrawBelow rejects the short interval. General uses modulo directly.
  __device__ int below(unsigned bound) {
    const unsigned threshold = -bound % bound;
    unsigned x;
    do { x = word(); } while (x < threshold);
    return x % bound;
  }
};

__device__ int gc_kth(const int* mask, int n, int value, int k) {
  for (int i = 0; i < n; ++i) if (mask[i] == value && k-- == 0) return i;
  return -1;
}

__device__ void gc_order(int* row, int width) {
  const int* mask = row + 1 + width;
  int count = 0;
  for (int i = 0; i < width; ++i) if (mask[i]) row[++count] = i;
  row[0] = count;
  while (count < width) row[++count] = -1;
}

__device__ void gc_initial_draw(int* row, int ns, int spin, int n, GcDraw& rng) {
  const int m = n / 2;
  int* mask = row + 1 + 2 * ns;
  row[0] = n;
  for (int i = 0; i < 2 * ns; ++i) {
    mask[i] = 0;
    row[i + 1] = -1;
  }
  if (spin > 0) {
    const int low = max(n - ns, 0);
    const int doubles = low + rng.below(m - spin - low + 1);
    for (int i = 0; i < n - doubles; ++i) {
      int k = rng.below(ns - i);
      for (int site = 0; site < ns; ++site) {
        if (mask[site] || mask[site + ns] || k-- != 0) continue;
        mask[site] = i < m;
        mask[site + ns] = i < doubles || i >= m;
        break;
      }
    }
    gc_order(row, 2 * ns);
    return;
  }
  for (int i = 0; i < n; ++i) {
    const int id = spin == -2
        ? find_empty(mask, 2 * ns, rng.word() % (2 * ns - i))
        : (i >= m) * ns + find_empty(mask + (i >= m) * ns, ns, rng.below(ns - i % m));
    row[i + 1] = id;
    mask[id] = 1;
  }
}

// One block retries its own initial sector before sampling. Vacuum and
// full filling each have just one occupation and get a single attempt.
extern "C" __global__ void gc_start(int* current, const unsigned* tape,
    int capacity, int* cursors, int* error, int width, const int* sectors, int nsectors,
    const rcx* slater, rcx* scratch, const rcx* weights, int planes, int empty_zero,
    int spin, int triplet, int resume, int replay, int unchanged, int requested,
    int* fresh) {
  const size_t w = blockIdx.x;
  int* row = current + w * (1 + 2 * width);
  rcx* A = scratch + w * width * (width + 2);
  GcDraw rng{tape + w, (int)gridDim.x, capacity, threadIdx.x == 0 && resume && replay ? cursors[w] : 0, error};
  __shared__ int status, saved;
  if (threadIdx.x == 0) {
    fresh[w + 1] = 0;
    saved = row[0];
    cursors[w] = rng.index;
  }
  __syncthreads();
  if (resume) {
    const rcx ip = gc_ip(row + 1, row + 1 + width, saved, slater, width, A, weights,
                         planes, empty_zero, spin, triplet);
    if (threadIdx.x == 0) {
      status = !rc_finite(ip) ? -1 : !rc_zero(ip);
      if (status < 0) atomicOr(error, 1);
      if (!status && unchanged) atomicOr(error, 16);
      if (!status && !unchanged) {
        fresh[w + 1] = 1;
        atomicOr(fresh, 1);
      }
    }
    __syncthreads();
    if (status || unchanged) return;
    __syncthreads();
    // Finite spin tries saved N, explicit initial N, then nearest allowed
    // neighbors (smaller first). Enumerate even distances to either edge.
    nsectors = spin > 0 ? width + 2 : 1;
  }
  for (int s = 0; s < nsectors; ++s) {
    int n;
    if (!resume) {
      n = sectors[s];
    } else if (spin > 0) {
      n = s == 0 ? saved : s == 1 ? requested :
          saved + ((s & 1) ? 1 : -1) * (2 * (s / 2));
      if ((s == 1 && n == saved) || (s >= 2 && n == requested)) continue;
      if (n < 2 * spin || n > width - 2 * spin ||
          (triplet && (n / 2) % 2 != spin % 2)) continue;
    } else {
      n = saved;
      if (spin == 0 && triplet && n % 4 != 0) {
        n = requested < 0 ? (width / 2) & ~1 : requested;
        if (n % 4 != 0) n = 0;
        if (n == 0 && empty_zero) n = 4;
        if (n > width) break;
      }
    }
    const int limit = (n == 0 || n == width) ? 1 : 100;
    for (int attempt = 0; attempt < limit; ++attempt) {
      if (threadIdx.x == 0) {
        gc_initial_draw(row, width / 2, spin, n, rng);
        cursors[w] = rng.index;
      }
      __syncthreads();
      const rcx ip = gc_ip(row + 1, row + 1 + width, n, slater, width, A, weights,
                           planes, empty_zero, spin, triplet);
      if (threadIdx.x == 0) status = !rc_finite(ip) ? -1 : !rc_zero(ip);
      __syncthreads();
      if (status == 1) return;
      if (status < 0) {
        if (threadIdx.x == 0) atomicOr(error, 1);
        return;
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) atomicOr(error, 4);
}

__device__ double gc_local(int* row, int ns, GcDraw& rng) {
  const int n = row[0], m = n / 2;
  int* labels = row + 1;
  int* mask = labels + 2 * ns;
  const double u = uniform(rng.word());
  if (m && m < ns && u < 0.5) {
    const int offset = rng.below(2) * ns;
    const int from = offset + gc_kth(mask + offset, ns, 1, rng.below(m));
    const int to = offset + gc_kth(mask + offset, ns, 0, rng.below(ns - m));
    labels[gc_kth(labels, n, from, 0)] = to;
    mask[from] = 0;
    mask[to] = 1;
    return 1.;
  }
  const bool add = !m || (m < ns && u < 0.75);
  const int from = add ? ns - m : m, to = ns - from + 1;
  const int up = gc_kth(mask, ns, !add, rng.below(from));
  const int down = ns + gc_kth(mask + ns, ns, !add, rng.below(from));
  mask[up] = mask[down] = add;
  if (add) {
    labels[n] = up;
    labels[n + 1] = down;
    row[0] += 2;
  } else {
    const int a = gc_kth(labels, n, up, 0), b = gc_kth(labels, n, down, 0);
    swap_indices(labels, max(a, b), n - 1);
    swap_indices(labels, min(a, b), n - 2);
    labels[n - 1] = labels[n - 2] = -1;
    row[0] -= 2;
  }
  const double r = (double)from / to;
  return ((to == ns ? 1. : .25) / (from == ns ? 1. : .25)) * r * r;
}

// GCAntiDrawBridge. Zero ratio denotes an unavailable move, consuming
// neither selection words nor an acceptance word.
__device__ double gc_anti(int* row, int ns, int spin, GcDraw& rng) {
  if (spin < 0) return gc_local(row, ns, rng);
  const double bridge = uniform(rng.word()) * 64.;
  int* mask = row + 1 + 2 * ns;
  double ratio = 1.;
  if (bridge < 1.) {
    int remaining = ns;
    for (int i = 0; i < 2 * ns; ++i) {
      const bool taken = rng.below(2 * ns - i) < remaining;
      remaining -= taken;
      mask[i] = i < ns ? taken : !taken;
    }
  } else if (bridge < 17.) {
    const bool add = bridge < 9.;
    const int available = add ? ns - row[0] / 2 : row[0] / 2;
    if (available < 2) return 0.;
    const int other = ns - available;
    const double r = ((double)available / (other + 2)) * ((double)(available - 1) / (other + 1));
    ratio = r * r;
    for (int s = 0; s < 2; ++s) {
      int* occ = mask + s * ns;
      const int a = rng.below(available);
      const int b = rng.below(available - 1);
      const int i = gc_kth(occ, ns, !add, a);
      const int j = gc_kth(occ, ns, !add, b + (b >= a));
      occ[i] = occ[j] = add;
    }
  } else if (spin > 0 && bridge < 25.) {
    int up = 0, down = 0;
    for (int i = 0; i < ns; ++i) {
      if (mask[i] && !mask[i + ns]) ++up;
      if (!mask[i] && mask[i + ns]) ++down;
    }
    if (!up || !down) return 0.;
    int a = rng.below(up);
    int b = rng.below(down);
    for (int i = 0; i < ns; ++i) {
      if (mask[i] == mask[i + ns]) continue;
      if ((mask[i] ? a-- : b--) == 0) swap_indices(mask, i, i + ns);
    }
  } else {
    return gc_local(row, ns, rng);
  }
  gc_order(row, 2 * ns);
  return ratio;
}

extern "C" __global__ void gc_step(const int* current, int* candidate,
    double* probabilities, int* moves, const unsigned* tape, int capacity,
    int* cursors, int* error, int width, int walkers, int spin,
    const int* fresh, int warm_group) {
  const size_t w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= (size_t)walkers) return;
  GcDraw rng{tape + w, walkers, capacity, cursors[w], error};
  if (warm_group >= 0 && fresh[w + 1] != warm_group) {
    // This walker needs no extra sweep. Leave its row and cursor untouched.
    const int stride = 1 + 2 * width;
    for (int i = 0; i < stride; ++i) candidate[w * stride + i] = current[w * stride + i];
    probabilities[2 * w] = 0.;
    probabilities[2 * w + 1] = 1.;
    return;
  }
  if (spin == -2) {
    unsigned words[4];
    for (int j = 0; j < 4; ++j) words[j] = rng.word();
    gc_general_move(current, candidate, moves, probabilities, words, width, w);
  } else {
    const int stride = 1 + 2 * width;
    int* row = candidate + w * stride;
    for (int i = 0; i < stride; ++i) row[i] = current[w * stride + i];
    const double ratio = gc_anti(row, width / 2, spin, rng);
    probabilities[2 * w] = ratio;
    probabilities[2 * w + 1] = ratio == 0. ? 1. : uniform(rng.word());
  }
  cursors[w] = rng.index;
}
