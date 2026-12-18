// Immutable BackFlow data. The header contains the parameter start and size
// of the triangular coefficient table, then a CSR row pointer for BFRange.
// Bond records are (site, shell, seam phase). The remaining entries are
// interleaved (parameter index, sign) pairs for the projected orbitals.
struct ResidentBackflow {
  const int* data;
  const rcx* params;
  int ns;
  bool fsz;

  __device__ int occupation(const int* occ, const int* rs, int n, int site) const {
    if (occ) return occ[site];
    for (int p = 0; p < n; ++p) if (rs[p] == site) return 1;
    return 0;
  }

  __device__ int channel(int r, int rs, int center, int neighbor) const {
    if (r == rs) return 0;
    if (center == 3 && neighbor == 0) return 1;
    if (center == 1 && neighbor == 2) return 2;
    if ((center == 3 && neighbor == 2) || (center == 1 && neighbor == 0)) return 3;
    return -1;
  }

  __device__ int mask(const int* occ, const int* rs, int n, int r, int s) const {
    return occupation(occ, rs, n, r + s * ns)
        + 2 * occupation(occ, rs, n, r + (1 - s) * ns);
  }

  __device__ rcx term(const int* orb, int k, int l, int s, int t, int p,
                      int sign, int derivative) const {
    int width = fsz ? 2 * ns : ns;
    int u = fsz ? k + s * ns : (s == 0 ? k : l);
    int v = fsz ? l + t * ns : (s == 0 ? l : k);
    // Model packs interleaved (parameter, sign) pairs in Slater plane order.
    const size_t slot = 2 * (u + (size_t)width * v);
    const int a = orb[slot];
    sign *= orb[slot + 1];
    rcx coefficient = p < 0 ? rc(1., 0.) : params[p];
    if (p == data[0]) coefficient.im = 0.;
    if (derivative < 0) return rc_scale(rc_mul(coefficient, params[a]), sign);
    if (derivative == a) return rc_scale(coefficient, sign);
    if (derivative == p) return rc_scale(params[a], sign);
    return rc(0., 0.);
  }

  __device__ rcx directed(const int* occ, const int* rs, int n, int q, int i, int j,
                          int s, int t, int derivative) const {
    const int* offsets = data + 2;
    const int* bonds = offsets + ns + 1;
    const int width = fsz ? 2 * ns : ns;
    const int* orb = bonds + 3 * offsets[ns] + (size_t)2 * q * width * width;
    const int ci = mask(occ, rs, n, i, s), cj = mask(occ, rs, n, j, t);
    bool eta = false;
    rcx total = rc(0., 0.);
    for (int x = 0; x < 4; ++x) {
      for (int y = x == 0; y < 4; ++y) {
        for (int a = offsets[i]; a < offsets[i + 1]; ++a) {
          const int* A = bonds + 3 * a;
          if (channel(i, A[0], ci, mask(occ, rs, n, A[0], s)) != x) continue;
          eta |= x == 1;
          for (int b = offsets[j]; b < offsets[j + 1]; ++b) {
            const int* B = bonds + 3 * b;
            if (channel(j, B[0], cj, mask(occ, rs, n, B[0], t)) != y) continue;
            eta |= y == 1;
            int xi = 3 * max(0, A[1] - 1) + x;
            int yi = 3 * max(0, B[1] - 1) + y;
            int left = min(xi, yi), right = max(xi, yi);
            int p = data[0] + (int)((long long)left * data[1]
                - (long long)left * (left + 1) / 2 + right);
            total = rc_add(total, term(orb, A[0], B[0], s, t, p, -A[2] * B[2], derivative));
          }
        }
      }
    }
    return rc_add(total, term(orb, i, j, s, t, eta ? data[0] : -1, 1, derivative));
  }

  // Upper occupied triangle of A = -S(rs,rs), in slot order.
  __device__ rcx upper(const int* occ, const int* rs, int n, int q, int i, int j,
                       int derivative = -1) const {
    int s = i / ns, t = j / ns;
    if (!fsz) {
      if (s == t) return rc(0., 0.);
      return directed(occ, rs, n, q, j % ns, i % ns, t, s, derivative);
    }
    return rc_sub(directed(occ, rs, n, q, i % ns, j % ns, s, t, derivative),
                  directed(occ, rs, n, q, j % ns, i % ns, t, s, derivative));
  }

  __device__ int gather(rcx* a, const int* occ, const int* rs, int n,
                        int skip_a, int skip_b, int q) const {
    const int m = n - (skip_a >= 0) - (skip_b >= 0);
    for (int k = threadIdx.x; k < m * m; k += blockDim.x) {
      int i = k % m, j = k / m;
      i += skip_a >= 0 && i >= skip_a;
      i += skip_b >= 0 && i >= skip_b;
      j += skip_a >= 0 && j >= skip_a;
      j += skip_b >= 0 && j >= skip_b;
      a[k] = i < j ? upper(occ, rs, n, q, rs[i], rs[j])
           : i > j ? rc_neg(upper(occ, rs, n, q, rs[j], rs[i])) : rc(0., 0.);
    }
    __syncthreads();
    return m;
  }

  __device__ int refactor(rcx* inv, rcx* pf, const rcx* trial, int* valid, const int* occ,
                          const int* rs, int n, int nq, rcx* fac, rcx* work, rcx* vec) const {
    for (int q = 0; q < nq; ++q) {
      // Keep every prepared inverse in the candidate scratch until all
      // projection sectors have succeeded.
      rcx* candidate = fac + (size_t)q * n * n;
      gather(candidate, occ, rs, n, -1, -1, q);
      if (!rc_block_inverse(candidate, work, n, vec)
          || !rc_publish_inverse(candidate, work, n)) return 0;
    }
    for (size_t k = threadIdx.x; k < (size_t)nq * n * n; k += blockDim.x) inv[k] = fac[k];
    for (int q = threadIdx.x; q < nq; q += blockDim.x) {
      pf[q] = trial[q];
      valid[q] = 1;
    }
    __syncthreads();
    return 1;
  }
};
