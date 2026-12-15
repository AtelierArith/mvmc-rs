// C 1.5 CalculateLS2LocalPower. T includes the minus sign in -Transfer.
// Products C B A act on the original sample, A first, even if A or B A
// ends at a node. opt_nbody keeps the electron labels and permutation sign.
extern "C" __global__ void ls_triples(int* tile, const int* ops, int nd, int nt,
    int ns, long long first, int count) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=count) return;
  long long t=first+k;
  int* header=tile+7*k;
  // The C contract admits only transfers or only exchanges in a bin.
  const int pairs=ops[7*(size_t)nd+6];
  header[0]=6*pairs*k;
  header[6]=-3*pairs;
  int* payload=tile+7*count+header[0];
  for (int j=0;j<3;++j,t/=nt) {
    const int* op=ops+7*(nd+t%nt);
    for (int p=0;p<pairs;++p,op+=3) {
      *payload++=op[0]+ns*op[2];
      *payload++=op[1]+ns*op[2];
    }
  }
}

__device__ rcx ls3_value(double x) { return rc(x,0.); }
__device__ rcx ls3_value(rcx x) { return x; }
__device__ void ls3_store(double& dst, rcx x) { dst=x.re; }
__device__ void ls3_store(rcx& dst, rcx x) { dst=x; }

// After ls_begin the partial H² is D H + T D. Use it for D(D H + T D).
// Add T D² here, (D T T + T D T + T T D) from each pair tile,
// and T T T from the longer strings. Each lane keeps walker order fixed.
template<class T>
__device__ void ls3_fold(T* powers, const T* values, const T* coeff,
    const int* ops, const int* x, int ns, int intra, int inter, int nd, int nt,
    int degree, long long first, int count, int stride, int walkers, int w) {
  T& target=powers[2*(size_t)walkers+w];
  const double d=degree==3 ? 0. : ls_diagonal(x,ns,ops,coeff,intra,inter,nd,nullptr);
  rcx sum=degree==1 ? rc_scale(ls3_value(powers[walkers+w]),d) : ls3_value(target);
  for (int k=0;k<count;++k) {
    long long t=first+k;
    const int c=nd+t%nt, b=nd+(t/nt)%nt, a=nd+(t/nt/nt);
    rcx term=ls3_value(values[(size_t)w*stride+k+(degree==1 ? nd : 0)]);
    if (rc_zero(term)) continue;
    if (degree==1) {
      double dc=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,ops+7*(size_t)c);
      term=rc_scale(term,dc*dc);
    } else if (degree==2) {
      const int* right=ops+7*(size_t)b;
      const int* left=ops+7*(size_t)c;
      double db=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,right);
      double dcb=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,right,left);
      term=rc_scale(term,d+db+dcb);
    }
    term=rc_mul(ls3_value(coeff[c]),term);
    if (degree>=2) term=rc_mul(ls3_value(coeff[b]),term);
    if (degree==3) term=rc_mul(ls3_value(coeff[a]),term);
    sum=rc_add(sum,term);
  }
  ls3_store(target,sum);
}

extern "C" __global__ void ls_third_add(double* powers, const double* values,
    const double* coeff, const int* ops, const int* occ, int ns, int intra,
    int inter, int nd, int nt, int degree, long long first, int count,
    int stride, int walkers, int complex_mode, const int* error) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error) return;
  const int* x=occ+(size_t)w*2*ns;
  if (complex_mode)
    ls3_fold(reinterpret_cast<rcx*>(powers),reinterpret_cast<const rcx*>(values),
        reinterpret_cast<const rcx*>(coeff),ops,x,ns,intra,inter,nd,nt,degree,first,count,stride,walkers,w);
  else
    ls3_fold(powers,values,coeff,ops,x,ns,intra,inter,nd,nt,degree,first,count,stride,walkers,w);
}
