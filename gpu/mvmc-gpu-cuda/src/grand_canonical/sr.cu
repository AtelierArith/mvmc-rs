// One saved configuration, in the sorted Fock order used for gc_measure.
// Rows [Re O; Im O] follow the resident complex SR product layout. The
// orbital components are interleaved real and imaginary parameter slots.
__device__ void gc_derivatives(const int* labels, const int* occ, int n,
    const rcx* slater, const int* terms, int nterms, int nproj, int spin_offset,
    int orbitals, rcx* A, rcx ip, const rcx* weights, int planes,
    const int* index, const double* scale, double* D, int dim, int samples,
    int sample, int* error) {
  const bool lead = threadIdx.x == 0;
  double* re = D + (size_t)sample * dim;
  double* im = re + (size_t)samples * dim;
  for (int k = threadIdx.x; k < dim; k += blockDim.x) re[k] = im[k] = 0.;
  __syncthreads();
  if (lead) {
    for (int t = 0; t < nterms; ++t) {
      const int* term = terms + 3 * (size_t)t;
      re[2 * term[0]] += gc_count(occ, term[1], term[2], orbitals / 2, term[0] >= spin_offset);
    }
    const GcDh dh{terms + 3 * (size_t)nterms, orbitals / 2};
    for (int k = 0; k < dh.size(); ++k) {
      const int p = dh.index(occ, k);
      if (p >= 0) re[2 * p] += 1.;
    }
  }
  rcx* vec = A + (size_t)orbitals * orbitals;
  // A single plane can be singular even when the summed amplitude is
  // nonzero. Signed Pfaffian minors give the derivative in either case.
  // Each entry of the skew table contributes in both label orders.
  for (int q = 0; q < planes; ++q) {
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        const int m = rc_gather(A, labels, n, i, j, slater, q, orbitals);
        const rcx minor = m ? rc_block_pfaffian(A, m, vec, vec + m) : rc(1., 0.);
        if (lead) {
          const rcx cofactor = rc_mul(weights[q], ((i+j)&1) ? minor : rc_neg(minor));
          for (int side = 0; side < 2; ++side) {
            const int a = labels[side ? j : i], b = labels[side ? i : j];
            const size_t t = ((size_t)q * orbitals + a) * orbitals + b;
            const int k = index[t];
            const rcx z = rc_scale(cofactor, side ? -scale[t] : scale[t]);
            re[k] += z.re;
            im[k] += z.im;
          }
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();
  // Projection derivatives are already normalized and real. Their
  // imaginary parameter slots have zero derivative in the C GC path.
  if (lead) {
    const rcx inverse = rc_div(rc(1., 0.), ip);
    for (int k = 2 * nproj; k < dim; k += 2) {
      const rcx z = rc_mul(rc(re[k], im[k]), inverse);
      if (!rc_finite(z)) atomicOr(error, 8);
      re[k] = im[k+1] = z.re;
      im[k] = z.im;
      re[k+1] = -z.im;
    }
  }
}
