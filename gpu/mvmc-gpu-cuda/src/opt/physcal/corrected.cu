// Expand H G on the original configuration. H's diagonal acts after G,
// so count the net occupation changes of both pairs (including shared sites).
// For a forbidden G the local ratio is already zero.
extern "C" __global__ void ls_green_begin(double* hg, const double* local,
    const int* ops, const int* occ, const double* coeff, int ns, int intra, int inter, int nd, int energy,
    int stride, int greens, int entries, const int* error, int complex_mode, const double* weights) {
  if (*error) return;
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=entries) return;
  int w=k/greens, g=k%greens;
  if (weights && !weights[w]) return;
  const int* op=ops+7*(size_t)(energy+g);
  const int* x=occ+(size_t)w*2*ns;
  size_t i=(size_t)w*stride+energy+g;
  if (complex_mode) {
    double d=ls_diagonal(x,ns,ops,reinterpret_cast<const rcx*>(coeff),intra,inter,nd,op);
    reinterpret_cast<rcx*>(hg)[k]=rc_scale(reinterpret_cast<const rcx*>(local)[i],d);
  } else {
    hg[k]=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,op)*local[i];
  }
}

// One thread owns a walker and accumulates in Hamiltonian order across tiles.
extern "C" __global__ void ls_green_add(double* hg, const double* values,
    const double* coeff, const int* ops, const int* occ, int ns, int path,
    int nd, int nt, int greens, int first, int count, int walkers, const int* error,
    int complex_mode, const double* weights) {
  if (*error) return;
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || (weights && !weights[w])) return;
  bool allowed=true;
  for (int k=0;k<count;++k) {
    int t=first+k;
    if (path && (!k || t%nt==0))
      allowed=ls_allowed(occ+(size_t)w*2*ns,ns,path,ops+7*(size_t)(nd+nt+t/nt));
    if (!allowed) continue;
    int j=w*greens+t/nt;
    size_t i=(size_t)w*count+k;
    if (complex_mode) {
      rcx* dst=reinterpret_cast<rcx*>(hg);
      rcx c=reinterpret_cast<const rcx*>(coeff)[nd+t%nt];
      dst[j]=rc_add(dst[j],rc_mul(c,reinterpret_cast<const rcx*>(values)[i]));
    } else {
      hg[j]+=coeff[nd+t%nt]*values[i];
    }
  }
}

// Four C blocks per family, rp + 2*rq. TwoBodyGEx selects two one-body
// factors on the same walker before the sum. Only bin totals leave CUDA.
extern "C" __global__ void ls_green_sum(double* out, const double* local,
    const double* hg, const double* powers, const int* indices, int energy,
    int stride, int one, int two, int ex, int walkers, int window, const int* error,
    int complex_mode, const double* weights) {
  if (*error) return;
  int j=blockIdx.x*blockDim.x+threadIdx.x;
  int greens=one+two;
  if (j>=greens+ex) return;
  bool factored=j>=greens;
  int a=factored?indices[2*(j-greens)]:j;
  int b=factored?indices[2*(j-greens)+1]:0;
  int width=j<one?one:(factored?ex:two);
  int base=j<one?0:(factored?greens:one);
  size_t start=4*(size_t)base+(j-base);
  if (complex_mode) {
    rcx* dst=reinterpret_cast<rcx*>(out)+start;
    rcx sums[4];
    for (int r=0;r<4;++r) sums[r]=window?dst[(size_t)r*width]:rc(0.,0.);
    for (int w=0;w<walkers;++w) {
      double weight=weights?weights[w]:1.;
      if (weight==0.) continue;
      const rcx* g=reinterpret_cast<const rcx*>(local)+(size_t)w*stride+energy;
      const rcx* h=reinterpret_cast<const rcx*>(hg)+(size_t)w*greens;
      // C lslocgrn.c conjugates the left OneBodyG and TwoBodyGEx
      // entries. The direct TwoBodyG uses its left entry unchanged.
      rcx left=j<one || factored ? rc_conj(g[a]) : g[a];
      rcx moved=j<one || factored ? rc_conj(h[a]) : h[a];
      rcx v=factored?g[b]:rc(1.,0.);
      rcx u=factored?h[b]:reinterpret_cast<const rcx*>(powers)[2*(size_t)w];
      // C vmccal.c calculateQCACAQDC weights the power before multiplying
      // by the direct two-body value. The other families weight the left side.
      if (j<one || factored) {
        left=rc_scale(left,weight);
        moved=rc_scale(moved,weight);
      } else {
        v=rc_scale(v,weight);
        u=rc_scale(u,weight);
      }
      sums[0]=rc_add(sums[0],rc_mul(left,v));
      sums[1]=rc_add(sums[1],rc_mul(left,u));
      sums[2]=rc_add(sums[2],rc_mul(moved,v));
      sums[3]=rc_add(sums[3],rc_mul(moved,u));
    }
    for (int r=0;r<4;++r) dst[(size_t)r*width]=sums[r];
    return;
  }
  double* dst=out+start;
  double sums[4];
  for (int r=0;r<4;++r) sums[r]=window?dst[(size_t)r*width]:0.;
  for (int w=0;w<walkers;++w) {
    double weight=weights?weights[w]:1.;
    if (weight==0.) continue;
    const double* g=local+(size_t)w*stride+energy;
    const double* h=hg+(size_t)w*greens;
    double v=factored?g[b]:1., u=factored?h[b]:powers[2*(size_t)w];
    double left=g[a], moved=h[a];
    if (j<one || factored) {
      left*=weight;
      moved*=weight;
    } else {
      v*=weight;
      u*=weight;
    }
    sums[0]+=left*v;
    sums[1]+=left*u;
    sums[2]+=moved*v;
    sums[3]+=moved*u;
  }
  for (int r=0;r<4;++r) dst[(size_t)r*width]=sums[r];
}
