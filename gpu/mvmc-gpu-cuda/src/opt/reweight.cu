// Non-FSZ BackFlow uses the sampled log amplitude and independently refactors
// the saved configuration (C vmcmake.c saveEleConfig and vmccal.c VMCMainCal).
// The sampling inverse, Pfaffians and overlap history remain resident and unchanged.
extern "C" __global__ void opt_reweight(double* sample_weights, rcx* overlaps,
    rcx* inverse, const rcx* pf, const int* status, const rcx* qp_weights,
    const double* projection_logs, const double* sampled_log, const int* error,
    int n, int nq) {
  const int w=blockIdx.x, tid=threadIdx.x;
  if (*error) return;
  if (!tid) {
    rcx overlap=rc(0.0,0.0);
    bool valid=true;
    for (int q=0; q<nq; ++q) {
      const size_t plane=(size_t)w*nq+q;
      valid &= status[plane]==0;
      overlap=rc_add(overlap,rc_mul(qp_weights[q],pf[plane]));
    }
    const double projection=projection_logs[w];
    const double saved=2.0*(projection+sampled_log[w]);
    const double measured=2.0*(log(rc_abs(overlap))+projection);
    const double weight=exp(measured-saved);
    overlaps[w]=overlap;
    sample_weights[w]=valid && isfinite(weight) ? weight : 0.0;
  }
  const size_t entries=(size_t)n*n*nq;
  rcx* table=inverse+entries*w;
  for (size_t k=tid; k<entries; k+=blockDim.x) table[k]=rc_neg(table[k]);
}

extern "C" __global__ void opt_reweight_total(double* total, const double* weights, int walkers, int* error) {
  if (threadIdx.x || blockIdx.x || *error) return;
  double sum=0.0;
  for (int w=0; w<walkers; ++w) sum+=weights[w];
  *total=sum;
  if (!(sum>0.0) || !isfinite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
}

// C stores sqrt(w)*O and uses it for OO and HO. The two complex stacks
// both represent the same sample weights.
extern "C" __global__ void opt_scale_sr_samples(double* deriv, double* energy,
    const double* weights, int width, int walkers, const int* error) {
  const int row=blockIdx.x, tid=threadIdx.x;
  if (*error) return;
  const double root=sqrt(weights[row%walkers]);
  if (!tid) energy[row]=root==0.0 ? 0.0 : root*energy[row];
  double* values=deriv+(size_t)row*width;
  for (int column=tid; column<width; column+=blockDim.x) {
    values[column]=root==0.0 ? 0.0 : root*values[column];
  }
}
