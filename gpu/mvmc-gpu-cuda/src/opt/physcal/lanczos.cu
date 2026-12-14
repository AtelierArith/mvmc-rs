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

// Unit weights. Lane w owns both powers for one walker.
extern "C" __global__ void ls_begin(double* powers, const double* values, const double* coeff,
    const int* ops, const int* occ, int ns, int nd, int nt, int stride, int walkers, const int* error) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error) return;
  const double* v=values+(size_t)w*stride;
  const int* x=occ+(size_t)w*2*ns;
  double d=0;
  for (int j=0;j<nd;++j) d+=coeff[j]*v[j];
  double h1=d;
  for (int a=nd;a<nd+nt;++a) h1+=coeff[a]*v[a];
  double h2=d*h1;
  for (int a=nd;a<nd+nt;++a) {
    int to=ops[7*a], from=ops[7*a+1], other=(1-ops[7*a+2])*ns;
    double moved=d;
    if (to!=from) {
      for (int j=0;j<nd;++j) {
        int r=ops[7*j];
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
    int window, int steps, int* error) {
  int j=threadIdx.x;
  if (*error) return;
  double sum=window?out[j]:0;
  long long n=(long long)steps*walkers;
  int blocks=n>=128?16:(int)(n/8);
  if (!window) { out[16+2*j]=0; out[17+2*j]=0; }
  __syncthreads();
  for (int w=0;w<walkers;++w) {
    double h1=powers[w], h2=powers[walkers+w];
    double q[4]={1,h1,h1,h2};
    double term=q[2*(j/8)+(j/2)%2]*q[2*((j/4)%2)+j%2];
    sum+=term;
    if (blocks>=4 && (j==3 || j==10)) {
      int b=(int)((((long long)window*walkers+w)*blocks)/n);
      out[16+2*b+(j==10)]+=term;
    }
  }
  if (!isfinite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
  out[j]=sum;
}
