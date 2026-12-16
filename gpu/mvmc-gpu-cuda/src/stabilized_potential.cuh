// Layout built in stabilized/potential.rs. No per-Fock-state projection table.
__device__ inline int streamed_occ(const unsigned* mask, int i) {
  return (mask[i/32] >> (i%32)) & 1u;
}

// Extract at most 32 bits, including an unaligned down-spin population.
template<int N>
__device__ unsigned streamed_chunk(const unsigned long long (&bits)[N], int i, int width) {
  const int offset = i%64;
  unsigned x = bits[i/64] >> offset;
  if (offset + width > 64) x |= unsigned(bits[i/64+1]) << (64-offset);
  return x & (0xffffffffu >> (32-width));
}

template<bool canonical = false, int N>
__device__ void streamed_potential_words(const double *p, int ns,
    const unsigned long long (&bits)[N], double &projection, double &diagonal) {
  unsigned up[N], down[N], doubles[N], holes[N];
  const int chunks = (ns+31)/32;
  for (int w = 0; w < chunks; ++w) {
    const int i = 32*w, width = min(ns-i,32);
    up[w] = streamed_chunk(bits,i,width);
    down[w] = streamed_chunk(bits,ns+i,width);
    doubles[w] = up[w] & down[w];
    holes[w] = ~(up[w] | down[w]) & (0xffffffffu >> (32-width));
  }
  const int ng = int(p[0]), nj = int(p[1]), nspin = int(p[2]);
  const int n2 = int(p[3]), n4 = int(p[4]);
  const int intra = int(p[5]), inter = int(p[6]), hund = int(p[7]);
  p += 8;
  projection = 0.;
  for (int k = 0; k < ng; ++k, p += 1+chunks) {
    int count = 0;
    for (int w = 0; w < chunks; ++w) count += __popc(doubles[w] & unsigned(p[1+w]));
    projection = __dadd_rn(projection, __dmul_rn(p[0], count));
  }
  for (int kind = 0; kind < 2; ++kind) {
    // n_up+n_down-1 = doublon-hole, n_up-n_down gives the spin.
    const unsigned *positive = kind ? up : doubles, *negative = kind ? down : holes;
    for (int k = 0; k < (kind ? nspin : nj); ++k) {
      double value = *p++;
      int terms = int(*p++), count = 0;
      for (int t = 0; t < terms; ++t, p += 2) {
        int i = int(p[0]), j = int(p[1]);
        count += (streamed_occ(positive,i) - streamed_occ(negative,i))
               * (streamed_occ(positive,j) - streamed_occ(negative,j));
      }
      projection = __dadd_rn(projection, __dmul_rn(value, count));
    }
  }
  const double *neighbors = p + 6ULL*n2 + 10ULL*n4;
  for (int width = 2; width <= 4; width += 2) {
    int defs = width == 2 ? n2 : n4;
    // class = center_is_double + 2*opposite_neighbors. Visit in parameter
    // order, retaining repeated neighbors and self references as in C.
    for (int cls = 0; cls < 2*(width+1); ++cls) {
      const unsigned *centers = cls & 1 ? doubles : holes;
      const unsigned *opposite = cls & 1 ? holes : doubles;
      for (int d = 0; d < defs; ++d) {
        int count = 0;
        for (int w = 0; w < chunks; ++w) {
          for (unsigned rest = centers[w]; rest; rest &= rest-1) {
            int i = 32*w + __ffs(rest)-1;
            const double *row = neighbors + ((size_t)d*ns+i)*width;
            int found = 0;
            for (int j = 0; j < width; ++j) found += streamed_occ(opposite, int(row[j]));
            count += found == cls/2;
          }
        }
        projection = __dadd_rn(projection, __dmul_rn(*p++, count));
      }
    }
    neighbors += (size_t)defs*ns*width;
  }
  p = neighbors;
  diagonal = 0.;
  if (canonical) {
    // C bounded Krylov merges all same-key transitions before scaling.
    // The first count covers every signed triple in canonical term order.
    double compensation = 0.;
    for (int t = 0; t < intra; ++t, p += 3) {
      const int i = int(p[0]), j = int(p[1]);
      if (!((bits[i/64] >> (i%64)) & (bits[j/64] >> (j%64)) & 1ULL)) continue;
      const double value = p[2], updated = __dadd_rn(diagonal, value);
      const double residual = fabs(diagonal) >= fabs(value)
          ? __dadd_rn(__dsub_rn(diagonal, updated), value)
          : __dadd_rn(__dsub_rn(value, updated), diagonal);
      compensation = __dadd_rn(compensation, residual);
      diagonal = updated;
    }
    diagonal = __dadd_rn(diagonal, compensation);
    return;
  }
  for (int t = 0; t < intra; ++t, p += 2)
    diagonal = __dadd_rn(diagonal, __dmul_rn(p[1], streamed_occ(doubles,int(p[0]))));
  for (int t = 0; t < inter; ++t, p += 3) {
    int i = int(p[0]), j = int(p[1]);
    double a = __dmul_rn(p[2], streamed_occ(up,i)+streamed_occ(down,i));
    diagonal = __dadd_rn(diagonal, __dmul_rn(a, streamed_occ(up,j)+streamed_occ(down,j)));
  }
  for (int t = 0; t < hund; ++t, p += 3) {
    int i = int(p[0]), j = int(p[1]);
    int aligned = streamed_occ(up,i)*streamed_occ(up,j) + streamed_occ(down,i)*streamed_occ(down,j);
    diagonal = __dsub_rn(diagonal, __dmul_rn(p[2], aligned));
  }
}

__device__ void streamed_potential(const double* p, int ns, unsigned long long key,
                                    double& projection, double& diagonal) {
  const unsigned long long bits[] = {key};
  streamed_potential_words(p, ns, bits, projection, diagonal);
}
