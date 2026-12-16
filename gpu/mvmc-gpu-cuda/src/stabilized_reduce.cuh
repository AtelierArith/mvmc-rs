// One thread per power. Finish reading every partial for this power
// before replacing it with the global log scale in each chain's row.
extern "C" __global__ void combine_stabilized_pilot(double* output, int chains, int count,
                                                      int stride, int powers) {
  const int k = threadIdx.x;
  if (k >= powers) return;
  // C power_lanczos_stabilized.c:1308-1342 reduces maxima first. A
  // local log followed by log_add loses small chains at large exponents.
  double peak = log(0.);
  for (int c = 0; c < chains; ++c)
    peak = fmax(peak, output[size_t(c)*stride + k]);
  double total = 0.;
  for (int c = 0; c < chains; ++c) {
    double* row = output + size_t(c)*stride;
    if (row[k] != log(0.)) total += row[4+k] * exp(row[k] - peak);
    row[4+k] = 0.; // Final GC energies accumulate into these slots.
  }
  const double samples = double(chains) * (count < 256 ? count : 256);
  const double scale = peak == log(0.) ? 0. : -0.5 * (peak + log(total) - log(samples));
  for (int c = 0; c < chains; ++c) output[size_t(c)*stride + k] = scale;
}

// Chain order fixes the summation order. A thread owns the same element
// in every row, so overwriting the first row requires no atomics.
extern "C" __global__ void reduce_stabilized(double* values, int chains, int length,
                                             int final_phase, int independent) {
  // Preserve the scales. Independent fits use slot 3 for a term count.
  const int first = final_phase ? (independent ? 3 : 4) : 0;
  for (int i = first + threadIdx.x; i < length; i += blockDim.x) {
    double sum = values[i];
    for (int c = 1; c < chains; ++c) sum += values[size_t(c)*length + i];
    values[i] = sum;
  }
}
