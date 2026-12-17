// Shared paired factorization for the complete Pfaffian/inverse rebuild.
// Exactly the existing A/W/OUT matrices are used; no extra device allocation.
// Real n=64..126 and complex n>=64 select this path. The existing Julia
// paired real n>=128 path is faster and keeps its independent C fallback.
#ifndef MVMC_PFAFFIAN_INVERSE_PANEL
#define MVMC_PFAFFIAN_INVERSE_PANEL
struct PfinvRealPanelOps : ResidentRealPfOps {
  __device__ static bool finite(T x) { return isfinite(x); }
  __device__ static void reference(T*,T*,T*,T*,int*,int);
};
struct PfinvComplexPanelOps : ResidentComplexPfOps {
  __device__ static bool finite(T x) { return rc_finite(x); }
  __device__ static void reference(T*,T*,T*,T*,int*,int);
};

template <typename Ops>
__device__ void pfinv_panel_plane(typename Ops::T* A, typename Ops::T* W,
    typename Ops::T* OUT, typename Ops::T* PF, int* ST, int n) {
  typedef typename Ops::T T;
  extern __shared__ char panel_mem[];
  T* tau=reinterpret_cast<T*>(panel_mem);
  T* u=tau+n;
  T* diagonal=u+n;
  int* permutation=reinterpret_cast<int*>(diagonal+n/2);
  __shared__ int status;
  const int tid=threadIdx.x, nt=blockDim.x;
  const size_t nn=(size_t)n*n;
  // Preserve input for the exact reference failure/status path.
  for (size_t i=tid;i<nn;i+=nt) W[i]=A[i];
  __syncthreads();
  const T pf=resident_panel_pfaffian<Ops,true>(A,n,tau,u,OUT,diagonal,permutation,&status);
  if (status!=0 || !Ops::finite(pf)
      || !resident_panel_inverse<Ops>(A,OUT,diagonal,permutation,n)) {
    for (size_t i=tid;i<nn;i+=nt) A[i]=W[i];
    __syncthreads();
    Ops::reference(A,W,OUT,PF,ST,n);
    return;
  }
  if (tid==0) { *PF=pf; *ST=0; }
}
#endif
