// Store the imaginary energy and <|E_local|²> before the SR code multiplies
// energy lanes by sqrt(weight). The second lane is -Im(E) in the SR stack.
extern "C" __global__ void opt_window_energy(
    double* row, const double* energy, const double* weights, const double* total,
    int samples, int lanes) {
  const int tid = threadIdx.x;
  __shared__ double partial[8];
  double sum = 0.;
  for (size_t j = tid; j < samples; j += blockDim.x) {
    const double w = weights ? weights[j] : 1.;
    if (!w) continue;
    const double re = energy[j], im = lanes == 2 ? -energy[samples+j] : 0.;
    sum += w * (blockIdx.x == 0 ? im : re*re + im*im);
  }
  sum = opt_warp_sum(sum);
  if (tid % 32 == 0) partial[tid/32] = sum;
  __syncthreads();
  if (tid < 32) {
    sum = opt_warp_sum(tid < 8 ? partial[tid] : 0.);
    if (!tid) row[1+blockIdx.x] = sum / (total ? *total : (double)samples);
  }
}

// [re/im, quantity, step]. Each thread owns one quantity through both
// chronological passes of C avevar.c CalcAveVar. No inter-block dependency.
extern "C" __global__ void opt_window_record(
    double* window, double* result, const double* params, const double* history,
    int np, int lanes, int step, int slot, int count) {
  const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t width = (size_t)np + 2;
  if (k >= width) return;
  double* field = window + 2*k;
  double* row = field + 2*width*slot;
  if (k == 0) row[0] = history[step];
  else if (k == 1) row[1] = 0.;
  else {
    row[0] = params[(k-2)*lanes];
    row[1] = lanes == 2 ? params[(k-2)*lanes+1] : 0.;
  }
  if (slot != count-1) return;
  // The existing final snapshot already exports the real energy and parameters.
  if (k == 0) result[3*width] = row[1];
  if (k == 1) result[3*width+1] = row[0];
  double re = 0., im = 0., var = 0.;
  for (int j = 0; j < count; ++j) {
    re += field[2*width*j];
    im += field[2*width*j+1];
  }
  re /= count;
  im /= count;
  for (int j = 0; j < count; ++j) {
    const double dr = field[2*width*j] - re;
    const double di = field[2*width*j+1] - im;
    var += dr*dr + di*di;
  }
  result[3*k] = re;
  result[3*k+1] = im;
  result[3*k+2] = count == 1 ? 0. : sqrt(var / (count-1));
}
