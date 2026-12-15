// Layout built in stabilized/potential.rs. No per-Fock-state projection table.
__device__ inline int streamed_occ(unsigned mask, int i) {
  return (mask >> i) & 1u;
}

__device__ void streamed_potential(const double *p, int ns, unsigned long long bits,
                                    double &projection, double &diagonal) {
  const unsigned full = (1ULL << ns) - 1, up = bits & full, down = bits >> ns;
  const unsigned doubles = up & down, holes = ~(up | down) & full;
  const int ng = int(p[0]), nj = int(p[1]), nspin = int(p[2]);
  const int n2 = int(p[3]), n4 = int(p[4]);
  const int intra = int(p[5]), inter = int(p[6]), hund = int(p[7]);
  p += 8;
  projection = 0.;
  for (int k = 0; k < ng; ++k, p += 2) {
    int count = __popc(doubles & unsigned(p[1]));
    projection = __dadd_rn(projection, __dmul_rn(p[0], count));
  }
  for (int kind = 0; kind < 2; ++kind) {
    // n_up+n_down-1 = doublon-hole, n_up-n_down gives the spin.
    unsigned positive = kind ? up : doubles, negative = kind ? down : holes;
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
      unsigned centers = cls & 1 ? doubles : holes;
      unsigned opposite = cls & 1 ? holes : doubles;
      for (int d = 0; d < defs; ++d) {
        int count = 0;
        for (unsigned rest = centers; rest; rest &= rest-1) {
          int i = __ffs(rest)-1;
          const double *row = neighbors + ((size_t)d*ns+i)*width;
          int found = 0;
          for (int j = 0; j < width; ++j) found += streamed_occ(opposite, int(row[j]));
          count += found == cls/2;
        }
        projection = __dadd_rn(projection, __dmul_rn(*p++, count));
      }
    }
    neighbors += (size_t)defs*ns*width;
  }
  p = neighbors;
  diagonal = 0.;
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
