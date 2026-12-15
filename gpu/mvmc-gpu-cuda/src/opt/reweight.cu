// vmcmake.c saves the squared log amplitude including the real part of
// LogWeightRBM. vmccal.c uses the same saved counters for the new value.
__device__ double opt_rbm_log_weight(const int* occ, const int* rbm,
    const double* coefficients, const double* theta, int nh, int ns, int lanes, int w) {
  if (!rbm) return 0.;
  const int* x=occ+(size_t)w*2*ns;
  double z=0.;
  for (int k=0;k<4*ns;++k) {
    const int index=rbm[k];
    if (index<0) continue;
    const int r=k%ns;
    const int value=k<ns ? x[r]+x[r+ns]-1 :
        k<2*ns ? x[r]-x[r+ns] : 2*x[k-2*ns]-1;
    z+=coefficients[index*lanes]*value;
  }
  for (int h=0;h<nh;++h) {
    const size_t k=((size_t)w*nh+h)*lanes;
    const double a=theta[k], b=lanes==2 ? theta[k+1] : 0.;
    z+=log(hypot(cosh(a)*cos(b),sinh(a)*sin(b)));
  }
  return z;
}

// Refactor detached planes. Preserve the sampling inverse, Pfaffians,
// overlap history and validity mask for the next interval.
extern "C" __global__ void opt_reweight(double* sample_weights, double* overlaps,
    double* inverse, const double* pf, const int* status, const double* qp_weights,
    const double* projection_logs, const double* sampled_log, const int* error,
    int n, int nq, int lanes, int ns, const int* occ, const int* rbm,
    const double* coefficients, const double* theta, int nh) {
  const int w=blockIdx.x, tid=threadIdx.x;
  if (*error) return;
  if (!tid) {
    rcx overlap=rc(0.0,0.0);
    bool valid=true;
    for (int q=0; q<nq; ++q) {
      const size_t plane=(size_t)w*nq+q;
      if (status[plane]!=0) { valid=false; break; }
      if (lanes==1) overlap.re+=qp_weights[q]*pf[plane];
      else overlap=rc_add(overlap,rc_mul(reinterpret_cast<const rcx*>(qp_weights)[q],
                                        reinterpret_cast<const rcx*>(pf)[plane]));
    }
    const double projection=projection_logs[w];
    const double corr=2.*opt_rbm_log_weight(occ,rbm,coefficients,theta,nh,ns,lanes,w);
    const double saved=2.0*(projection+sampled_log[w])+corr;
    const double measured=2.0*(log(rc_abs(overlap))+projection)+corr;
    const double weight=exp(measured-saved);
    overlaps[w*lanes]=overlap.re;
    if (lanes==2) overlaps[2*w+1]=overlap.im;
    sample_weights[w]=valid && isfinite(weight) ? weight : 0.0;
  }
  const size_t entries=(size_t)n*n*nq*lanes;
  double* table=inverse+entries*w;
  for (size_t k=tid; k<entries; k+=blockDim.x) table[k]=-table[k];
}

extern "C" __global__ void opt_reweight_total(double* total, const double* weights, int walkers, int* error, int require_positive) {
  if (threadIdx.x || blockIdx.x || *error) return;
  double sum=0.0;
  for (int w=0; w<walkers; ++w) sum+=weights[w];
  *total=sum;
  if ((require_positive && !(sum>0.0)) || !isfinite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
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

// Filter all observable rows together before forming the PhysCal denominator.
extern "C" __global__ void opt_reweight_filter(double* weights,const double* values,
    const double* coefficients,int terms,int energies,int walkers,int lanes,const int* error) {
  const int w=blockIdx.x*blockDim.x+threadIdx.x;
  if(w>=walkers || *error || !weights[w]) return;
  rcx e=rc(0.,0.);
  for(int t=0;t<energies;++t) {
    const size_t k=(size_t)w*terms+t;
    if(lanes==1) e.re+=coefficients[t]*values[k];
    else e=rc_add(e,rc_mul(reinterpret_cast<const rcx*>(coefficients)[t],
                           reinterpret_cast<const rcx*>(values)[k]));
  }
  if(!isfinite(e.re+e.im)) weights[w]=0.;
}
