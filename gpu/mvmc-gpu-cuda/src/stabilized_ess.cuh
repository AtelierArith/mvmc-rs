__device__ void stabilized_ess(int count, const double* series, double mean, double* result) {
  const int tid = threadIdx.x;
  // A failed bootstrap leaves the series unwritten. All lanes see the
  // same mean, including the negative infinity failure sentinel.
  if (!isfinite(mean)) {
    if (!tid) result[36] = mean;
    return;
  }
  // The accumulated mean can drift even for a constant chain (#1086).
  bool constant = isfinite(series[0]);
  for (long long i = tid; i < count; i += blockDim.x)
    constant &= series[i] == series[0];
  if (__syncthreads_and(constant)) {
    if (!tid) result[36] = count;
    return;
  }
  __shared__ double covariance[256];
  __shared__ int done;
  // Geyer's initial positive sequence. Each lane sums one lag in
  // chronological order, with the same divisor at all lags.
  double pairs = 0., variance = 0.;
  for (long long base = 0; base < count; base += blockDim.x) {
    const long long lag = base + tid;
    double sum = 0.;
    for (int k = 0; k < count - lag; ++k)
      sum += (series[k] - mean) * (series[k + lag] - mean);
    covariance[tid] = sum / count;
    __syncthreads();
    if (tid == 0) {
      if (!base) variance = covariance[0];
      done = !(variance > 0.);
      // For odd counts the missing last lag contributes zero.
      for (int k = 0; !done && k < blockDim.x && base + k < count; k += 2) {
        double p = (covariance[k] + covariance[k+1]) / variance;
        if (p > 0.) pairs += p;
        else done = 1;
      }
    }
    __syncthreads();
    if (done) break;
  }
  if (!tid) result[36] = count / fmax(1.0, 2 * pairs - 1);
}
