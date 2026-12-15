// C packs all up orbitals followed by all down orbitals, without padding
// between spins. Only the last word may have unused high bits.
template<int Side>
struct Occupation {
  static constexpr int size = (Side+63)/64;
  unsigned long long word[size];

  __device__ int count() const {
    int n = 0;
    for (int w = 0; w < size; ++w) n += __popcll(word[w]);
    return n;
  }
  __device__ bool operator==(const Occupation& other) const {
    for (int w = 0; w < size; ++w) if (word[w] != other.word[w]) return false;
    return true;
  }
  __device__ bool move(int a, int b, int& parity) {
    if (!occupied(a)) return false;
    flip(a);
    if (occupied(b)) return false;
    parity ^= below(a) ^ below(b);
    flip(b);
    return true;
  }

  __device__ bool occupied(int i) const { return (word[i/64] >> (i%64)) & 1; }
  __device__ void flip(int i) { word[i/64] ^= 1ULL << (i%64); }
  __device__ int below(int i) const {
    int count = __popcll(word[i/64] & ((1ULL << (i%64))-1));
    for (int w = 0; w < i/64; ++w) count += __popcll(word[w]);
    return count;
  }
};
