// C v1.5.0 MakeProjCnt. Indices point to the packed real projection table.
// Equal site indices denote a Gutzwiller term.
__device__ int gc_count(const int* occ, int i, int j, int ns, bool spin) {
  if (i == j) return occ[i] * occ[i + ns];
  if (spin) return (occ[i] - occ[i + ns]) * (occ[j] - occ[j + ns]);
  return (occ[i] + occ[i + ns] - 1) * (occ[j] + occ[j + ns] - 1);
}
// DH terms select a parameter slot using the current occupation. Reuse the
// canonical resident index and keep integer counts until the ordered dot.
struct GcDh {
  const int* header;
  int ns;
  __device__ int size() const { return (header[0] + header[1]) * ns; }
  __device__ int index(const int* occ, int k) const {
    return resident_dh_index(ResidentOcc{occ, ns}, header + 3,
                             header[0], header[1], ns, header[2], k);
  }
};
// A null previous occupation asks for LogProjVal itself at measurement.
__device__ double gc_ratio(const int* old_occ, const int* new_occ, const int* terms,
    const double* parameters, int* delta, int orbitals, int nterms, int nproj, int spin_offset) {
  const int tid = threadIdx.x;
  for (size_t p = tid; p < (size_t)nproj; p += blockDim.x) delta[p] = 0;
  __syncthreads();
  for (int t = tid; t < nterms; t += blockDim.x) {
    const int* term = terms + 3 * (size_t)t;
    const int p = term[0], i = term[1], j = term[2];
    const bool spin = p >= spin_offset;
    atomicAdd(delta + p, gc_count(new_occ, i, j, orbitals / 2, spin)
                       - (old_occ ? gc_count(old_occ, i, j, orbitals / 2, spin) : 0));
  }
  const GcDh dh{terms + 3 * (size_t)nterms, orbitals / 2};
  for (int k = tid; k < dh.size(); k += blockDim.x) {
    const int before = old_occ ? dh.index(old_occ, k) : -1, after = dh.index(new_occ, k);
    if (before >= 0) atomicSub(delta + before, 1);
    if (after >= 0) atomicAdd(delta + after, 1);
  }
  __syncthreads();
  if (tid == 0) {
    double ratio = 0.0;
    for (int p = 0; p < nproj; ++p) ratio += parameters[p] * (double)delta[p];
    return ratio;
  }
  return 0.0; // only thread zero consumes the result
}

__device__ rcx gc_plane(const int* labels, int n, const rcx* slater,
    int orbitals, rcx* A, int q) {
  rcx* vec = A + (size_t)orbitals * orbitals;
  rc_gather(A, labels, n, -1, -1, slater, q, orbitals);
  return n ? rc_block_pfaffian(A, n, vec, vec + n) : rc(1., 0.);
}

// Mask proven symmetry zeros only after reduction and preserve nonfinite sums.
__device__ rcx gc_apply_symmetry(rcx ip, const int* occ, int n, int orbitals,
    int empty_zero, int spin, int triplet) {
  if (!rc_finite(ip)) return ip;
  if (empty_zero && (n == 0 || n == orbitals)) return rc(0., 0.);
  // -2 is general, -1 is antiparallel without spin integration, S >= 0
  // selects the Gauss-Legendre projection. See Wave::forbidden.
  if (spin >= -1) {
    int up = 0, singles = 0;
    for (int i = 0; i < orbitals / 2; ++i) {
      up += occ[i];
      singles += occ[i] != occ[i + orbitals / 2];
    }
    if (2 * up != n || singles < 2 * spin ||
        (triplet && (n / 2) % 2 != spin % 2)) return rc(0., 0.);
  }
  return ip;
}

// Accumulate in C projection order with one scratch plane. rc_gather
// reads -S[col,row] = S[row,col], including C's (-1)^(n/2) conversion.
__device__ rcx gc_ip(const int* labels, const int* occ, int n, const rcx* slater, int orbitals,
    rcx* A, const rcx* weights, int planes, int empty_zero, int spin, int triplet) {
  rcx ip = rc(0., 0.);
  for (int q = 0; q < planes; ++q) {
    const rcx pf = gc_plane(labels, n, slater, orbitals, A, q);
    ip = rc_add(ip, rc_mul(weights[q], pf));
    __syncthreads();
  }
  return gc_apply_symmetry(ip, occ, n, orbitals, empty_zero, spin, triplet);
}

// One block per walker. No inverse is needed for an endpoint, including
// singular candidates. Reuse the same storage for the two occupied planes.
extern "C" __global__ void gc_general_endpoints(const int* current, const int* candidate,
    const rcx* slater, const int* terms, const double* parameters, int* difference,
    rcx* scratch, double* endpoints, int orbitals, int nterms, int nproj, int spin_offset,
    const rcx* weights, int planes, int empty_zero, int spin, int triplet) {
  const size_t w = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t stride = 1 + 2 * (size_t)orbitals;
  const int* from = current + w * stride;
  const int* to = candidate + w * stride;
  const int* old_occ = from + 1 + orbitals;
  const int* new_occ = to + 1 + orbitals;
  int* delta = difference + w * nproj;
  double* out = endpoints + 5 * w;
  const double ratio = gc_ratio(old_occ, new_occ, terms, parameters, delta, orbitals, nterms, nproj, spin_offset);
  if (tid == 0) out[4] = ratio;
  rcx* A = scratch + w * orbitals * (orbitals + 2);
  for (int side = 0; side < 2; ++side) {
    const int* row = side ? to : from;
    const int n = row[0];
    const rcx ip = gc_ip(row + 1, row + 1 + orbitals, n, slater, orbitals, A, weights, planes, empty_zero, spin, triplet);
    if (tid == 0) {
      out[2 * side] = log(rc_abs(ip));
      out[2 * side + 1] = atan2(ip.im, ip.re);
    }
  }
}

// C VMCMakeSampleGC partitions projection planes. Each walker owns a
// column of endpoint pairs in its rank's slice of the exchange buffer.
extern "C" __global__ void gc_split_planes(const int* current, const int* candidate,
    const rcx* slater, rcx* scratch, rcx* packet, int orbitals, int first, int end) {
  const size_t w = blockIdx.x;
  const size_t offset = w * (1 + 2 * (size_t)orbitals);
  rcx* A = scratch + w * orbitals * (orbitals + 2);
  for (int side = 0; side < 2; ++side) {
    const int* row = (side ? candidate : current) + offset;
    for (int q = first; q < end; ++q) {
      const rcx pf = gc_plane(row + 1, row[0], slater, orbitals, A, q);
      if (!threadIdx.x) packet[2 * split_owned_slot(q, first, end) + side] = pf;
      __syncthreads();
    }
  }
}

// Reproduce gc_ip's weighted sum in the original plane order, including
// the phases of zero endpoints and the final symmetry filter.
extern "C" __global__ void gc_split_reduce(const int* current, const int* candidate,
    const rcx* packet, const int* terms, const double* parameters, int* difference,
    double* endpoints, int orbitals, int nterms, int nproj, int spin_offset,
    const rcx* weights, int planes, int cut, int empty_zero, int spin, int triplet) {
  const size_t w = blockIdx.x;
  const size_t offset = w * (1 + 2 * (size_t)orbitals);
  const int* from = current + offset;
  const int* to = candidate + offset;
  const double ratio = gc_ratio(from + 1 + orbitals, to + 1 + orbitals, terms,
      parameters, difference + w * nproj, orbitals, nterms, nproj, spin_offset);
  if (threadIdx.x) return;
  double* out = endpoints + 5 * w;
  out[4] = ratio;
  for (int side = 0; side < 2; ++side) {
    const int* row = side ? to : from;
    rcx ip = rc(0., 0.);
    for (int q = 0; q < planes; ++q) {
      const rcx pf = packet[2 * split_plane_slot(q, cut, planes) + side];
      ip = rc_add(ip, rc_mul(weights[q], pf));
    }
    ip = gc_apply_symmetry(ip, row + 1 + orbitals, row[0], orbitals, empty_zero, spin, triplet);
    out[2 * side] = log(rc_abs(ip));
    out[2 * side + 1] = atan2(ip.im, ip.re);
  }
}
