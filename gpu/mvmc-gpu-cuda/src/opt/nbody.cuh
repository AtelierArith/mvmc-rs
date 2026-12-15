// Ordered products act on the ket from right to left. Replacing the removed
// spin-orbital in its own slot cancels the two fermionic reorderings. The
// final slot order (including permutations) carries the sign into the Pfaffian.
struct NBodyOcc {
  const int* rs;
  int ns, n;
  __device__ int operator[](int slot) const {
    for (int i=0; i<n; ++i) if (rs[i]==slot) return 1;
    return 0;
  }
  __device__ int operator()(int r, int s) const { return (*this)[r+ns*s]; }
};

__device__ bool opt_nbody(const int* op, const int* payload, int* rs, const int* cfg,
    int n, int split, const int* occ, int ns, int ng, int nj,
    const int* gutz, const int* jast, const double* params, double& delta,
    int projected=0, const int* dh=nullptr, int n2=0, int n4=0,
    const int* rbm=nullptr, const double* wt=nullptr, const double* theta=nullptr, int nh=0) {
  for (int i=0; i<n; ++i) rs[i]=cfg[i]+(i>=split ? ns : 0);
  const int* pairs=payload+op[0];
  for (int k=-op[6]-1;k>=0;--k) {
    int dst=pairs[2*k], src=pairs[2*k+1], slot=-1;
    for (int i=0;i<n;++i) {
      if (rs[i]==src) slot=i;
      else if (rs[i]==dst) return false;
    }
    if (slot<0) return false;
    rs[slot]=dst;
  }
  const ResidentOcc before{occ,ns};
  const NBodyOcc after{rs,ns,n};
  delta=0;
  for (int r=0;r<ns;++r) {
    int a=before(r,0), b=before(r,1), u=after(r,0), d=after(r,1);
    if (!opt_sector_site(projected,u,d)) return false;
    if (gutz[r]>=0) delta+=params[gutz[r]]*(u*d-a*b);
    if (nj) for (int s=r+1;s<ns;++s) {
      int c=before(s,0), e=before(s,1), v=after(s,0), f=after(s,1);
      int p=jast[r+ns*s];
      if (p>=0) delta+=params[ng+p]*((u+d-1)*(v+f-1)-(a+b-1)*(c+e-1));
      if (jast[0]==-2) {
        int q=jast[s+ns*r];
        if (q>=0) delta+=params[ng+q]*((u-d)*(v-f)-(a-b)*(c-e));
      }
    }
  }
  if (n2+n4) delta+=resident_dh_delta(before,after,dh,n2,n4,ns,ng+nj,params,0,1);
  if (rbm) {
    // Normal, spin-conserving pairs. Apply all changes to each hidden
    // field before evaluating its nonlinear log-cosh ratio.
    for (int k=-op[6]-1;k>=0;--k) {
      int a=pairs[2*k+1]%ns,b=pairs[2*k]%ns,s=pairs[2*k]/ns;
      delta+=resident_rbm_phys_delta(rbm,wt,ns,&a,&b,&s,1);
    }
    for (int h=0;h<nh;++h) {
      double x=theta[h];
      for (int k=-op[6]-1;k>=0;--k)
        x=resident_rbm_hop(rbm,wt,ns,nh,h,x,pairs[2*k+1]%ns,pairs[2*k]%ns,pairs[2*k]/ns);
      delta+=resident_rbm_log_cosh_ratio(x,theta[h]);
    }
  }
  return true;
}
