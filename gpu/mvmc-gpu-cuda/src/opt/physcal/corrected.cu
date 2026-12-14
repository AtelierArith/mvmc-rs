// Expand H G on the original configuration. H's diagonal acts after G,
// so count the net occupation changes of both pairs (including shared sites).
// For a forbidden G the local ratio is already zero.
extern "C" __global__ void ls_green_begin(double* hg, const double* local,
    const int* ops, const int* occ, const double* coeff, int ns, int intra, int inter, int nd, int energy,
    int stride, int greens, int entries, const int* error) {
  if (*error) return;
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=entries) return;
  int w=k/greens, g=k%greens;
  const int* op=ops+7*(size_t)(energy+g);
  const int* x=occ+(size_t)w*2*ns;
  double d=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,op);
  hg[k]=d*local[(size_t)w*stride+energy+g];
}

// One thread owns a walker and accumulates in Hamiltonian order across tiles.
extern "C" __global__ void ls_green_add(double* hg, const double* values,
    const double* coeff, const int* ops, const int* occ, int ns, int path,
    int nd, int nt, int greens, int first, int count, int walkers, const int* error) {
  if (*error) return;
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers) return;
  bool allowed=true;
  for (int k=0;k<count;++k) {
    int t=first+k;
    if (path && (!k || t%nt==0))
      allowed=ls_allowed(occ+(size_t)w*2*ns,ns,path,ops+7*(size_t)(nd+nt+t/nt));
    if (!allowed) continue;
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
