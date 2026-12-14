// General-orbital proposal and commit from mVMC 1.5.0 vmcmake_gc.c.
enum Move { Hop, Add, Remove };

__device__ double uniform(unsigned word) {
  return (double)word * (1.0 / 4294967296.0);
}

__device__ double class_probability(Move move, int n, int orbitals) {
  const double hop = n > 0 && n < orbitals ? 0.5 : 0.0;
  const double add = orbitals - n >= 2 ? 0.25 : 0.0;
  const double remove = n >= 2 ? 0.25 : 0.0;
  const double total = hop + add + remove;
  return (move == Hop ? hop : move == Add ? add : remove) / total;
}

__device__ double choose_two(int n) {
  return 0.5 * (double)n * (double)(n - 1);
}

__device__ int find_empty(const int* occupation, int orbitals, int k) {
  for (int rs = 0; rs < orbitals; ++rs) {
    if (occupation[rs] == 0 && k-- == 0) return rs;
  }
  return -1;
}

__device__ void swap_indices(int* ordered, int a, int b) {
  const int first = ordered[a];
  ordered[a] = ordered[b];
  ordered[b] = first;
}

__device__ void gc_general_move(const int* current, int* candidate,
    int* moves, double* probabilities, const unsigned* words, int orbitals, unsigned w) {
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const int* from = current + (size_t)w * stride;
  int* to = candidate + (size_t)w * stride;
  for (size_t i = 0; i < stride; ++i) to[i] = from[i];
  const int n = from[0], empty = orbitals - n;
  int* ordered = to + 1;
  int* occupation = ordered + orbitals;
  const double u = uniform(words[0]);
  const double hop = class_probability(Hop, n, orbitals);
  const double add = class_probability(Add, n, orbitals);
  const Move move = u < hop ? Hop : u < hop + add ? Add : Remove;
  int a, b;
  double ratio = 1.0;
  if (move == Hop) {
    a = words[1] % (unsigned)n;
    b = find_empty(occupation, orbitals, words[2] % (unsigned)empty);
    occupation[ordered[a]] = 0;
    occupation[b] = 1;
    ordered[a] = b;
  } else {
    const int count = move == Add ? empty : n;
    a = words[1] % (unsigned)count;
    b = words[2] % (unsigned)(count - 1);
    if (b >= a) ++b;
    if (a > b) {
      const int first = a;
      a = b;
      b = first;
    }
    if (move == Add) {
      a = find_empty(occupation, orbitals, a);
      b = find_empty(occupation, orbitals, b);
      ordered[n] = a;
      ordered[n + 1] = b;
      occupation[a] = occupation[b] = 1;
      to[0] = n + 2;
      ratio = (class_probability(Remove, n + 2, orbitals) / add)
          * (choose_two(empty) / choose_two(n + 2));
    } else {
      // C swaps the second removal to the tail first. Use that
      // ordering for the Pfaffian endpoint.
      swap_indices(ordered, b, n - 1);
      swap_indices(ordered, a, n - 2);
      occupation[ordered[n - 2]] = occupation[ordered[n - 1]] = 0;
      ordered[n - 2] = ordered[n - 1] = -1;
      to[0] = n - 2;
      ratio = (class_probability(Add, n - 2, orbitals)
          / class_probability(Remove, n, orbitals)) * (choose_two(n) / choose_two(empty + 2));
    }
  }
  int* selected = moves + 3 * (size_t)w;
  selected[0] = move;
  selected[1] = a;
  selected[2] = b;
  probabilities[2 * (size_t)w] = ratio;
  probabilities[2 * (size_t)w + 1] = uniform(words[3]);
}

extern "C" __global__ void gc_general_propose(const int* current, int* candidate,
    int* moves, double* probabilities, const unsigned* tape, int orbitals, int walkers) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < (unsigned)walkers)
    gc_general_move(current, candidate, moves, probabilities, tape + 4 * (size_t)w, orbitals, w);
}

extern "C" __global__ void gc_general_commit(int* current, const int* candidate,
    const double* probabilities, const double* endpoints, int* decisions,
    int orbitals, int walkers) {
  const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= (unsigned)walkers) return;
  const double* access = endpoints + 5 * (size_t)w;
  const double old_real = access[0], old_imag = access[1];
  const double new_real = access[2], new_imag = access[3], projection = access[4];
  const double ratio = probabilities[2 * (size_t)w];
  const double draw = probabilities[2 * (size_t)w + 1];
  // C distinguishes an exactly zero candidate from invalid endpoint data.
  if (!isfinite(old_real) || !isfinite(old_imag) || !isfinite(new_imag)
      || !isfinite(projection)) {
    decisions[w] = -1;
    return;
  }
  if (!isfinite(new_real)) {
    decisions[w] = new_real < 0.0 ? 0 : -1;
    return;
  }
  const double log_weight = 2.0 * (projection + new_real - old_real) + log(ratio);
  if (isnan(log_weight)) {
    decisions[w] = -1;
    return;
  }
  const bool accepted = log_weight >= 0.0 || draw == 0.0 || log(draw) < log_weight;
  decisions[w] = accepted;
  if (!accepted) return;
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const size_t offset = stride * w;
  for (size_t i = 0; i < stride; ++i) current[offset + i] = candidate[offset + i];
}
