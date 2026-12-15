// pack_planes stores [row, column, QP] followed by the complex weights.
struct StabilizedPlanes {
  const rcx* data;
  int side, nq;
  __device__ rcx element(int q, int row, int col) const {
    return data[row + (size_t)side * (col + (size_t)side * q)];
  }
  __device__ rcx weight(int q) const {
    return data[(size_t)side * side * nq + q];
  }
};

// Shared by canonical and GC endpoints. Keep the same ordered pivot and
// scaling routine even when two vectors no longer fit in shared memory.
template<int Side>
__device__ rcx stabilized_pfaffian(rcx* A, int n, double* scale) {
  constexpr int capacity = Side < 1024 ? Side : 1024;
  __shared__ rcx tau[capacity], u[capacity];
  if (n <= capacity) return rc_block_pfaffian_unblocked(A, n, tau, u, scale);

  // A is destroyed by elimination. After each pivot swap, tau is read
  // from row k and u from column k+1 at indices c >= k+2. At k=0,
  // writing u back to its own location is safe. Column 0 receives tau.
  // All later trailing updates exclude both columns, and the barrier
  // after each update protects reuse during the next pivot swap.
  return rc_block_pfaffian_unblocked(A, n, A, A+n, scale);
}
