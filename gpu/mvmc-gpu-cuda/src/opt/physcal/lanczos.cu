// H = D + T. Use ordered two-hop Green ratios directly, even when the
// intermediate configuration is a node. No division by its amplitude.
extern "C" __global__ void ls_pairs(int* pairs, const int* hops, int nt, int first, int count) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if (t>=count) return;
  int a=(first+t)/nt, b=(first+t)%nt;
  // opt_resolve applies its right pair first.
  for (int k=0;k<3;++k) {
    pairs[7*t+k]=hops[7*b+k];
    pairs[7*t+3+k]=hops[7*a+k];
  }
  pairs[7*t+6]=2;
}

// Extra guided output follows the ordinary 16 moments and 16 block pairs.
// One thread preserves C's walker order for the diagnostic sums and extrema.
// Keep the pre-measurement guide separate from the refactored amplitude.
extern "C" __global__ void ls_guide_weights(double* stats, double* weights,
    const double* saved, const double* projection, double* overlap,
    const double* pf, const double* qp, const int* valid,
    double floor_scale, int nq, int walkers, int window, const int* error) {
  if (*error) return;
  if (!window) {
    for (int i=0;i<8;++i) stats[i]=0.;
    stats[6]=1./0.;
  }
  for (int w=0;w<walkers;++w) {
    ++stats[0];
    double a=0.;
    bool ready=true;
    for (int q=0;q<nq;++q) {
      int j=w*nq+q;
      ready &= valid[j]!=0;
      a+=fabs(qp[q]*pf[j]);
    }
    const double p=fabs(overlap[w]);
    weights[w]=0.;
    // Ratios from skipped rows never enter a reduction. Supply a harmless
    // denominator to the shared batched Green kernel even at an exact node.
    if (!ready) {
      ++stats[3]; overlap[w]=1.; continue;
    }
    if (p<floor_scale*a) ++stats[1];
    if (p==0.) {
      ++stats[2]; stats[6]=0.; overlap[w]=1.; continue;
    }
    const double x=projection[w];
    double weight=exp(2.*(log(p)+x)-2.*(saved[w]+x));
    if (!(weight>0.) || !isfinite(weight)) {
      ++stats[3]; overlap[w]=1.; continue;
    }
    weights[w]=weight;
    stats[4]+=weight;
    stats[5]+=weight*weight;
    stats[6]=fmin(stats[6],weight);
    stats[7]=fmax(stats[7],a/p);
  }
}

// H1 skips also remove the ordinary energy and Green rows. H2 failures
// only remove the QQQQ and support rows (C vmccal.c).
extern "C" __global__ void ls_guide_rows(double* out, double* weights, double* total,
    double* rows, const double* powers, int walkers, int window, int steps, const int* error) {
  if (*error) return;
  double* stats=out+48;
  *total=0.;
  for (int w=0;w<walkers;++w) {
    double* row=rows+3*((size_t)window*walkers+w);
    row[0]=0.;
    if (weights[w]==0.) continue;
    double h1=powers[w], h2=powers[walkers+w];
    if (!isfinite(h1)) {
      ++stats[3]; weights[w]=0.; continue;
    }
    double weight=weights[w];
    *total+=weight;
    if (!isfinite(h2)) { ++stats[3]; continue; }
    row[0]=weight;
    row[1]=weight*h2;
    row[2]=weight*h1*h1;
  }
  if (window+1!=steps) return;
  // C partitions by the ordinal among valid samples. Their count becomes
  // known only at the end of the bin. No support rows leave the device.
  int n=walkers*steps, count=0;
  for (int k=0;k<n;++k) count+=rows[3*(size_t)k]>0.;
  int blocks=min(count/8,16);
  out[56]=count;
  for (int k=57;k<75;++k) out[k]=0.;
  for (int k=16;k<48;++k) out[k]=0.;
  if (blocks<4) return;
  int ordinal=0;
  for (int k=0;k<n;++k) {
    const double* row=rows+3*(size_t)k;
    double weight=row[0];
    if (weight==0.) continue;
    int b=(int)((long long)ordinal*blocks/count);
    ++ordinal;
    out[57]+=weight;
    out[58]+=weight*weight;
    out[59+b]+=weight;
    out[16+2*b]+=row[1];
    out[17+2*b]+=row[2];
  }
}

// A normal operator contains one or two (destination, source, spin)
// triples. Apply both changes before evaluating products at shared sites.
__device__ int ls_occupation(const int* x, int ns, int site, int spin, const int* op) {
  int n=x[site+spin*ns];
  if (op) for (int a=0;a<3*op[6];a+=3)
    if (op[a+2]==spin) n+=(op[a]==site)-(op[a+1]==site);
  return n;
}

// Model expands the three diagonal families into 1, 4 and 2 density
// products. Regroup each interaction in C order. Hund already has -J.
__device__ double ls_diagonal(const int* x, int ns, const int* ops, const double* coeff,
    int intra, int inter, int nd, const int* op) {
  double d=0.;
  int j=0;
  for (;j<intra;++j) {
    int i=ops[7*(size_t)j];
    d+=coeff[j]*ls_occupation(x,ns,i,0,op)*ls_occupation(x,ns,i,1,op);
  }
  for (;j<nd;) {
    const int* term=ops+7*(size_t)j;
    int a=ls_occupation(x,ns,term[0],0,op), b=ls_occupation(x,ns,term[0],1,op);
    int c=ls_occupation(x,ns,term[3],0,op), e=ls_occupation(x,ns,term[3],1,op);
    if (j<intra+4*inter) {
      d+=coeff[j]*(a+b)*(c+e);
      j+=4;
    } else {
      d+=coeff[j]*(a*c+b*e);
      j+=2;
    }
  }
  return d;
}

// Lane w owns both powers for one walker.
extern "C" __global__ void ls_begin(double* powers, const double* values, const double* coeff,
    const int* ops, const int* occ, int ns, int intra, int inter, int nd, int nt, int stride, int walkers, const int* error) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error) return;
  const double* v=values+(size_t)w*stride;
  const int* x=occ+(size_t)w*2*ns;
  double d=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,nullptr);
  double h1=d;
  for (int a=nd;a<nd+nt;++a) h1+=coeff[a]*v[a];
  double h2=d*h1;
  for (int a=nd;a<nd+nt;++a) {
    const int* hop=ops+7*(size_t)a;
    int to=hop[0], from=hop[1], other=(1-hop[2])*ns;
    double moved=d;
    if (to!=from && nd!=intra) {
      moved=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,hop);
    } else if (to!=from) {
      // Keep the original onsite-only update for the Hubbard benchmark.
      for (int j=0;j<nd;++j) {
        int r=ops[7*(size_t)j];
        if (r==to) moved+=coeff[j]*x[other+r];
        if (r==from) moved-=coeff[j]*x[other+r];
      }
    }
    h2+=coeff[a]*(moved*v[a]);
  }
  powers[w]=h1;
  powers[walkers+w]=h2;
}

extern "C" __global__ void ls_add(double* powers, const double* pairs, const double* coeff,
    int nt, int first, int count, int walkers, const int* error) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error) return;
  double sum=powers[walkers+w];
  for (int i=0;i<count;++i) {
    int t=first+i;
    sum+=coeff[t/nt]*(coeff[t%nt]*pairs[(size_t)w*count+i]);
  }
  powers[walkers+w]=sum;
}

// Each slot has exactly one writer. Rows 3 and 10 are the two support
// anchors. Global ordering is window-major, then walker-major.
extern "C" __global__ void ls_accumulate(double* out, const double* powers, int walkers,
    int window, int steps, int* error, const double* weights) {
  int j=threadIdx.x;
  if (*error) return;
  double sum=window?out[j]:0;
  long long n=(long long)steps*walkers;
  int blocks=n>=128?16:(int)(n/8);
  if (!weights && !window) { out[16+2*j]=0; out[17+2*j]=0; }
  __syncthreads();
  for (int w=0;w<walkers;++w) {
    double weight=weights?weights[w]:1.;
    double h1=powers[w], h2=powers[walkers+w];
    if (weights && (weight==0. || !isfinite(h2))) continue;
    double q[4]={1,h1,h1,h2};
    double term=weight*q[2*(j/8)+(j/2)%2]*q[2*((j/4)%2)+j%2];
    sum+=term;
    if (!weights && blocks>=4 && (j==3 || j==10)) {
      int b=(int)((((long long)window*walkers+w)*blocks)/n);
      out[16+2*b+(j==10)]+=term;
    }
  }
  if (!isfinite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
  out[j]=sum;
}
