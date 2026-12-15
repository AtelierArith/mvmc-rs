// C 1.5 power_lanczos_stabilized.c and krylov_positive_sampler.c.
// A chain owns its stream and both occupancy buffers. There is no limit
// tied to machine-word width. One thread draws a whole proposal in C order.
struct StabilizedRng {
  using Word = unsigned long long;
  static constexpr Word gamma = 0x9e3779b97f4a7c15ULL;
  Word state, draws;

  __device__ static Word mix(Word x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  __device__ StabilizedRng(Word seed, Word chain, Word domain) {
    Word x = mix((seed ^ domain ^ (chain * gamma)) + gamma);
    state = (x ? x : 1) ^ mix(domain + gamma);
    draws = 0;
  }
  __device__ Word next() {
    ++draws;
    return mix(state += gamma);
  }
  __device__ Word bounded(Word n) {
    Word x;
    do { x = next(); } while (x < (-n) % n);
    return x % n;
  }
  __device__ double uniform() {
    return double(next() >> 11) / double(1ULL << 53);
  }
};

struct StabilizedSector {
  // The canonical caller checks 0 < ne < ns and, for local spins, 2*ne == ns.
  int ns, ne;
  bool local;

  __device__ void initial(StabilizedRng& rng, int* occ) const {
    for (int s = 0; s < 2; ++s) {
      int need = ne;
      for (int i = 0; i < ns; ++i) {
        if (local && s) {
          occ[ns+i] = 1 - occ[i];
        } else {
          const bool take = need && (need == ns-i || rng.bounded(ns-i) < need);
          occ[s*ns+i] = take;
          need -= take;
        }
      }
    }
  }
  // The uniform is consumed even for repeated configurations and nodes.
  __device__ double propose(StabilizedRng& rng, const int* occ, int* trial) const {
    if (!rng.bounded(16)) {
      initial(rng, trial);
    } else {
      const auto k = rng.bounded((unsigned long long)ne * (ns-ne) * (local ? 1 : 2));
      int label = k / (ns-ne), hole = k % (ns-ne);
      int offset = label >= ne ? ns : 0;
      label %= ne;
      for (int i = 0; i < 2*ns; ++i) trial[i] = occ[i];
      for (int i = offset; i < offset+ns; ++i) {
        if (occ[i] ? label-- == 0 : hole-- == 0) {
          trial[i] ^= 1;
          if (local) trial[i+ns] ^= 1;
        }
      }
    }
    return rng.uniform();
  }

  // Guide and final evaluators supply log densities, so large scales cancel
  // in the difference. A final-state node has density zero (log = -inf).
  __device__ bool commit(int* occ, const int* trial, double u, double current, double proposed) const {
    if (!(log(u) < proposed - current)) return false;
    for (int i = 0; i < 2*ns; ++i) occ[i] = trial[i];
    return true;
  }
};
__device__ int mask4(const int* occ) {
  int word = 0;
  for (int k=0; k<8; ++k) word |= occ[k] << k;
  return word;
}

// vmcmain.c checks the warm-up and one sweep as separate size_t values.
// The total number of proposals across all samples need not fit in a word.
struct StabilizedSchedule {
  using Word = unsigned long long;
  Word remaining, interval;
  int sample; // -1 during warm-up

  __device__ StabilizedSchedule(Word warm, Word sweep)
      : remaining(warm ? warm : sweep), interval(sweep), sample(warm ? -1 : 0) {}

  __device__ bool measure() const { return sample >= 0 && remaining == 1; }

  __device__ void advance() {
    if (--remaining == 0) {
      ++sample;
      remaining = interval;
    }
  }
};
