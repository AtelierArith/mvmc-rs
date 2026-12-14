// C lslocgrn_fsz.c lsOuterReal. The endpoint product evaluator need not
// divide by intermediate amplitudes. Check the C rebuild status separately,
// using the resident factorization scratch without touching the live inverse.
// Output 0 = skipped before checking, -1 = rejected, 1 = eligible.
extern "C" __global__ void opt_fsz_lanczos_candidates(double* eligible,
    const int* ops, const int* ele, const int* lookup, const int* valid,
    const double* slater, const double* inv, const double* pf, const double* qp,
    const double* overlap, double* tmp_inv, double* tmp_pf, int* tmp_valid,
    double* fac, double* work, int ns, int n, int nq, int transfers, const int* error) {
  const int w=blockIdx.x, tid=threadIdx.x, n2=2*ns;
  if (*error) return;
  if (!opt_all_valid(valid,w,nq)) {
    if (!tid) eligible[w]=0.;
    return;
  }
  extern __shared__ char candidate_mem[];
  int* rs=reinterpret_cast<int*>(candidate_mem);
  double* vec=reinterpret_cast<double*>(rs+((n+1)&~1));
  const int* cfg=ele+(size_t)w*n;
  const int* map=lookup+(size_t)w*n2;
  const size_t plane=(size_t)w*nq, offset=plane*n*n;
  __shared__ int rebuild;
  for (int t=0;t<transfers;++t) {
    const int* op=ops+7*(size_t)t;
    int dst=op[0], slot=map[op[1]];
    if (slot<0 || map[dst]>=0) continue;
    if (tid<32) {
      // Branch on the bare projected Pfaffian ratio, before Gutzwiller
      // and Jastrow factors. At a node C uses direct two-hop products.
      double ip=0.;
      for (int q=0;q<nq;++q) {
        const double* row=inv+(plane+q)*n*n+(size_t)slot*n;
        const double* s=slater+((size_t)q*n2+dst)*n2;
        double ratio=opt_single_ratio(row,s,cfg,n,n,ns,tid);
        ip+=qp[q]*(ratio*pf[plane+q]);
      }
      if (!tid) rebuild=fabs(ip/overlap[w])>1.e-12;
    }
    for (int j=tid;j<n;j+=blockDim.x) rs[j]=j==slot?dst:cfg[j];
    __syncthreads();
    const int needed=rebuild;
    __syncthreads();
    if (needed && !resident_refactor_walker(tmp_inv+offset,tmp_pf+plane,tmp_valid+plane,
        rs,slater,n,nq,n2,fac+offset,work+offset,vec)) {
      if (!tid) eligible[w]=-1.;
      return;
    }
  }
  if (!tid) eligible[w]=1.;
}
