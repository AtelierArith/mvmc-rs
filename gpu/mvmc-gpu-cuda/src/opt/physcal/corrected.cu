// Expand H G on the original configuration. H's diagonal acts after G,
// so count the net occupation changes of both pairs (including shared sites).
// For a forbidden G the local ratio is already zero.
extern "C" __global__ void ls_green_begin(double* hg, const double* local,
    const int* ops, const int* occ, const double* coeff, int ns, int nd, int energy,
    int stride, int greens, int entries, const int* error) {
  if (*error) return;
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=entries) return;
  int w=k/greens, g=k%greens;
  const int* op=ops+7*(size_t)(energy+g);
  const int* x=occ+(size_t)w*2*ns;
  double d=0.;
  for (int j=0;j<nd;++j) {
    int r=ops[7*(size_t)j];
    int n[2]={x[r],x[r+ns]};
    for (int a=0;a<3*op[6];a+=3)
      n[op[a+2]]+=(op[a]==r)-(op[a+1]==r);
    d+=coeff[j]*n[0]*n[1];
  }
  hg[k]=d*local[(size_t)w*stride+energy+g];
}

// The transfer is leftmost. Existing two-pair and variable-length Green
// evaluators apply pairs right to left, including through a projected node.
extern "C" __global__ void ls_green_ops(int* tile, const int* ops, int nd, int nt,
    int ns, int first, int count) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=count) return;
  int t=first+k;
  const int* hop=ops+7*(size_t)(nd+t%nt);
  const int* g=ops+7*(size_t)(nd+nt+t/nt);
  int* header=tile+7*k;
  if (g[6]==1) {
    for (int j=0;j<3;++j) { header[j]=hop[j]; header[3+j]=g[j]; }
    header[6]=2;
  } else {
    header[0]=6*k;
    header[6]=-3;
    int* payload=tile+7*count+6*k;
    for (int a=0;a<3;++a) {
      const int* pair=a?g+3*(a-1):hop;
      payload[2*a]=pair[0]+ns*pair[2];
      payload[2*a+1]=pair[1]+ns*pair[2];
    }
  }
}

// One thread owns a walker and accumulates in Transfer order across tiles.
extern "C" __global__ void ls_green_add(double* hg, const double* values,
    const double* coeff, int nd, int nt, int greens, int first, int count, int walkers, const int* error) {
  if (*error) return;
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers) return;
  for (int k=0;k<count;++k) {
    int t=first+k;
    hg[w*greens+t/nt]+=coeff[nd+t%nt]*values[(size_t)w*count+k];
  }
}

// Four C blocks per family, rp + 2*rq. TwoBodyGEx selects two one-body
// factors on the same walker before the sum. Only bin totals leave CUDA.
extern "C" __global__ void ls_green_sum(double* out, const double* local,
    const double* hg, const double* powers, const int* indices, int energy,
    int stride, int one, int two, int ex, int walkers, int window, const int* error) {
  if (*error) return;
  int j=blockIdx.x*blockDim.x+threadIdx.x;
  int greens=one+two;
  if (j>=greens+ex) return;
  bool factored=j>=greens;
  int a=factored?indices[2*(j-greens)]:j;
  int b=factored?indices[2*(j-greens)+1]:0;
  int width=j<one?one:(factored?ex:two);
  int base=j<one?0:(factored?greens:one);
  double* dst=out+4*(size_t)base+(j-base);
  double sums[4];
  for (int r=0;r<4;++r) sums[r]=window?dst[(size_t)r*width]:0.;
  for (int w=0;w<walkers;++w) {
    const double* g=local+(size_t)w*stride+energy;
    const double* h=hg+(size_t)w*greens;
    double v=factored?g[b]:1., u=factored?h[b]:powers[w];
    sums[0]+=g[a]*v;
    sums[1]+=g[a]*u;
    sums[2]+=h[a]*v;
    sums[3]+=h[a]*u;
  }
  for (int r=0;r<4;++r) dst[(size_t)r*width]=sums[r];
}
