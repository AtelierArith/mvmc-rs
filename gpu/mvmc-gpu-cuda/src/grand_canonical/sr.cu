struct GcFactorOps : ResidentComplexPfOps {
  __device__ static bool finite(T x) { return rc_finite(x); }
};

// A contains the occupied S in column-major order followed by two vectors.
// Work holds L, then inv(S), then the signed minors -Pf(S) inv(S). The
// extra n complex slots hold n/2 pivots and n permutation indices.
__device__ bool gc_inverse_cofactors(rcx* A, rcx* work, int n, const rcx* slater,
    const int* labels, int q, int orbitals) {
  const int nn = n * n;
  const int peak = rc_block_argmax(A, 0, nn);
  if (peak < 0) return false;
  const double scale = rc_abs1(A[peak]);
  __syncthreads();
  rcx* diagonal = work + nn;
  int* permutation = reinterpret_cast<int*>(diagonal + n/2);
  __shared__ int status;
  const rcx pf = resident_panel_pfaffian<GcFactorOps,true>(
      A, n, A + nn, A + nn + n, work, diagonal, permutation, &status);
  if (status || !rc_finite(pf) || rc_zero(pf)) return false;
  // As in gc/wave.rs, recover by explicit minors for small scaled
  // pivots and for a failed backward-error check. Use the pivot 1-norm.
  const double eps = 2.220446049250313e-16;
  int bad = 0;
  for (int i = threadIdx.x; i < n/2; i += blockDim.x)
    bad |= rc_abs1(diagonal[i]) / scale < 64. * eps * n;
  if (__syncthreads_or(bad)) return false;
  if (!resident_panel_inverse<GcFactorOps>(A, work, diagonal, permutation, n)) return false;
  const int largest = rc_block_argmax(work, 0, nn);
  if (largest < 0) return false;
  const double norm = n * scale * rc_abs1(work[largest]);
  if (!isfinite(norm)) return false;
  rc_gather(A, labels, n, -1, -1, slater, q, orbitals);
  for (int t = threadIdx.x; t < nn; t += blockDim.x) {
    const int i = t % n, j = t / n;
    rcx z = rc(0., 0.);
    for (int k = 0; k < n; ++k)
      z = rc_add(z, rc_mul(A[i + k*n], work[k + j*n]));
    z.re -= i == j;
    bad |= !rc_finite(z) || rc_abs1(z) / fmax(1., norm) > 256. * eps * n;
  }
  if (__syncthreads_or(bad)) return false;
  for (int t = threadIdx.x; t < nn; t += blockDim.x) {
    work[t] = rc_neg(rc_mul(pf, work[t]));
    bad |= !rc_finite(work[t]);
  }
  return !__syncthreads_or(bad);
}

// One saved configuration, in the sorted Fock order used for gc_measure.
// Rows [Re O; Im O] follow the resident complex SR product layout. The
// orbital components are interleaved real and imaginary parameter slots.
__device__ void gc_derivatives(const int* labels, const int* occ, int n,
    const rcx* slater, const int* terms, int nterms, int nproj, int spin_offset,
    int orbitals, rcx* A, rcx ip, const rcx* weights, int planes,
    const int* index, const double* scale, double* D, int dim, int samples,
    int sample, int* error, rcx* work) {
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
  // Small planes use direct minors. A singular plane can still have
  // nonzero cofactors, even when the projected amplitude is regular.
  for (int q = 0; q < planes; ++q) {
    bool paired = false;
    if (n >= 8) {
      rc_gather(A, labels, n, -1, -1, slater, q, orbitals);
      paired = gc_inverse_cofactors(A, work, n, slater, labels, q, orbitals);
    }
    // Preserve pair and side order for shared parameter indices.
    if (!paired || lead) {
      for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
          rcx value;
          if (paired) {
            value = work[i + j*n];
          } else {
            const int m = rc_gather(A, labels, n, i, j, slater, q, orbitals);
            const rcx minor = m ? rc_block_pfaffian(A, m, vec, vec + m) : rc(1., 0.);
            value = ((i+j)&1) ? minor : rc_neg(minor);
          }
          if (lead) {
            const rcx cofactor = rc_mul(weights[q], value);
            for (int side = 0; side < 2; ++side) {
              const int a = labels[side ? j : i], b = labels[side ? i : j];
              const size_t t = a + (size_t)orbitals * (b + (size_t)orbitals * q);
              const int k = index[t];
              const rcx z = rc_scale(cofactor, side ? -scale[t] : scale[t]);
              re[k] += z.re;
              im[k] += z.im;
            }
          }
          if (!paired) __syncthreads();
        }
      }
    }
    __syncthreads();
  }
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
