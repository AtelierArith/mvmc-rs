// The per-chain rows include live checkpoints. Keep a separate report
// after all rows so a suspended chain can resume without clobbering any
// other chain's mailbox, energy sums or particle histogram.
extern "C" __global__ void gc_pl_reduce_final(double* rows, int chains, int stride, int length) {
  double* report = rows + size_t(chains)*stride;
  __shared__ int pending;
  if (!threadIdx.x) {
    pending = -1;
    for (int c = 0; c < chains; ++c) {
      const double status = rows[size_t(c)*stride + 36];
      if (status == -2.) {
        if (pending < 0) pending = c;
      } else if (!(status > 0.) || !isfinite(status)) {
        pending = -2;
        break;
      }
    }
  }
  __syncthreads();
  if (pending == -2) {
    if (!threadIdx.x) report[36] = -1.;
    return;
  }
  // During suspension encode the source as -(chain+2) in the status
  // slot, preserving the single-chain transfer size. Copy raw mask bits.
  for (int i = threadIdx.x; i < length; i += blockDim.x) {
    if (pending >= 0) {
      report[i] = i == 36 ? -2. - pending : rows[size_t(pending)*stride + i];
    } else {
      double sum = rows[i];
      if (i >= 4) for (int c = 1; c < chains; ++c) sum += rows[size_t(c)*stride+i];
      report[i] = sum;
    }
  }
}
