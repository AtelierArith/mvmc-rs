// Same one-hop ratio as opt_energy_terms_c. FSZ uses spin-orbital labels
// directly, so split=n and no additional spin offset is applied.
__device__ rcx opt_single_ratio(const rcx* inverse_row, const rcx* slater_row,
    const int* e, int n, int split, int ns, int lane) {
  rcx sum=rc(0.,0.);
  for (int j=lane;j<n;j+=32)
    sum=rc_add(sum,rc_mul(inverse_row[j],slater_row[(size_t)(e[j]+(j>=split?ns:0))*(2*ns)]));
  return rc_neg(rc_warp_sum(sum));
}

__device__ double fsz_accumulate(double ip, double qp, double ratio, double pf) {
  return ip+qp*(ratio*pf);
}
__device__ rcx fsz_accumulate(rcx ip, rcx qp, rcx ratio, rcx pf) {
  return rc_add(ip,rc_mul(qp,rc_mul(ratio,pf)));
}
__device__ double fsz_ratio_abs(double ip, double overlap) {
  return fabs(ip/overlap);
}
__device__ double fsz_ratio_abs(rcx ip, rcx overlap) {
  return rc_abs(rc_div(ip,overlap));
}
__device__ int resident_refactor_walker(rcx* inv, rcx* pf, int* valid, const int* rs,
    const rcx* slater, int n, int nq, int n2, rcx* fac, rcx* work, rcx* vec) {
  return rc_refactor_walker(inv,pf,valid,rs,slater,n,nq,n2,fac,work,vec);
}

// C lslocgrn_fsz.c. The endpoint product evaluator need not
// divide by intermediate amplitudes. Check the C rebuild status separately,
// using the resident factorization scratch without touching the live inverse.
// Output 0 = skipped before checking, -1 = rejected, 1 = eligible.
template <class T>
__device__ void fsz_lanczos_candidates(double* eligible,
    const int* ops, const int* ele, const int* lookup, const int* valid,
    const T* slater, const T* inv, const T* pf, const T* qp,
    const T* overlap, T* tmp_inv, T* tmp_pf, int* tmp_valid,
    T* fac, T* work, int ns, int n, int nq, int transfers, const int* error) {
  const int w=blockIdx.x, tid=threadIdx.x, n2=2*ns;
  if (*error) return;
  if (!opt_all_valid(valid,w,nq)) {
    if (!tid) eligible[w]=0.;
    return;
  }
  extern __shared__ char candidate_mem[];
  int* rs=reinterpret_cast<int*>(candidate_mem);
  T* vec=reinterpret_cast<T*>(rs+((n+1)&~1));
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
      T ip{};
      for (int q=0;q<nq;++q) {
        const T* row=inv+(plane+q)*n*n+(size_t)slot*n;
        const T* s=slater+(size_t)q*n2*n2+dst;
        T ratio=opt_single_ratio(row,s,cfg,n,n,ns,tid);
        ip=fsz_accumulate(ip,qp[q],ratio,pf[plane+q]);
      }
      if (!tid) rebuild=fsz_ratio_abs(ip,overlap[w])>1.e-12;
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

extern "C" __global__ void opt_fsz_lanczos_candidates(double* eligible,
    const int* ops, const int* ele, const int* lookup, const int* valid,
    const double* slater, const double* inv, const double* pf, const double* qp,
    const double* overlap, double* tmp_inv, double* tmp_pf, int* tmp_valid,
    double* fac, double* work, int ns, int n, int nq, int transfers, const int* error) {
  fsz_lanczos_candidates(eligible,ops,ele,lookup,valid,slater,inv,pf,qp,overlap,tmp_inv,
      tmp_pf,tmp_valid,fac,work,ns,n,nq,transfers,error);
}

extern "C" __global__ void opt_complex_fsz_lanczos_candidates(double* eligible,
    const int* ops, const int* ele, const int* lookup, const int* valid,
    const rcx* slater, const rcx* inv, const rcx* pf, const rcx* qp,
    const rcx* overlap, rcx* tmp_inv, rcx* tmp_pf, int* tmp_valid,
    rcx* fac, rcx* work, int ns, int n, int nq, int transfers, const int* error) {
  fsz_lanczos_candidates(eligible,ops,ele,lookup,valid,slater,inv,pf,qp,overlap,tmp_inv,
      tmp_pf,tmp_valid,fac,work,ns,n,nq,transfers,error);
}

// BackFlow changes all occupied matrix entries after a hop. Reconstruct
// the bare trial overlap on the moved configuration, then use the same
// detached inverse check as the sampler without committing a move.
// C lslocgrn_bf.c and lslocgrn_bf_fsz.c use distinct nodal branches.
extern "C" __global__ void opt_bf_lanczos_candidates(double* eligible,
    const int* ops, const int* ele, const int* lookup, const int* valid,
    const int* bf_data, const rcx* bf_params, const rcx* qp, const rcx* overlap,
    rcx* tmp_inv, rcx* tmp_pf, int* tmp_valid, rcx* fac, rcx* work,
    int ns, int n, int nq, int transfers, const int* error, int fsz,
    int canonical, const double* weights) {
  const int w=blockIdx.x, tid=threadIdx.x;
  if (*error) return;
  // Reweighting has already checked the detached factorization.
  const double weight=weights ? weights[w] : 1.;
  if (!(weight>0.) || !isfinite(weight) || (!weights && !opt_all_valid(valid,w,nq))
      || (fsz && !rc_finite(overlap[w]))) {
    if (!tid) eligible[w]=0.;
    return;
  }
  if (fsz && rc_zero(overlap[w])) {
    if (!tid) eligible[w]=-2.;
    return;
  }
  extern __shared__ char bf_candidate_mem[];
  int* rs=reinterpret_cast<int*>(bf_candidate_mem);
  rcx* vec=reinterpret_cast<rcx*>(rs+((n+1)&~1));
  const ResidentBackflow bf{bf_data,bf_params,ns,fsz!=0};
  const int* cfg=ele+(size_t)w*n;
  const int* map=lookup+(size_t)w*2*ns;
  const int split=fsz?n:n/2;
  const size_t plane=(size_t)w*nq, offset=plane*n*n;
  bool nonfinite=false;
  for (int t=0;t<transfers;++t) {
    const int* op=ops+7*(size_t)t;
    const int dst=op[0]+op[2]*ns, slot=map[op[1]+op[2]*ns];
    if (slot<0 || map[dst]>=0) continue;
    for (int j=tid;j<n;j+=blockDim.x)
      rs[j]=j==slot ? dst : cfg[j]+(j>=split ? ns : 0);
    __syncthreads();
    rcx ip=rc(0.,0.);
    bool singular=false;
    for (int q=0;q<nq;++q) {
      bf.gather(fac+offset,nullptr,rs,n,-1,-1,q);
      const rcx p=rc_block_pfaffian(fac+offset,n,vec,vec+n);
      if (!tid) tmp_pf[plane+q]=p;
      singular |= rc_zero(p);
      ip=rc_add(ip,rc_mul(qp[q],p));
    }
    // Only normal canonical BackFlow unconditionally rebuilds. At a
    // legacy or FSZ node C instead evaluates direct two-hop products.
    const bool rebuild=(!fsz && canonical) || fsz_ratio_abs(ip,overlap[w])>1.e-12;
    const bool ok=!rebuild || (!singular && bf.refactor(tmp_inv+offset,tmp_pf+plane,
        tmp_pf+plane,tmp_valid+plane,nullptr,rs,n,nq,fac+offset,work+offset,vec));
    if (!rc_finite(ip) || !ok) {
      if (!tid) eligible[w]=-1.;
      return;
    }
    // When invertible planes cancel, C's canonical candidate energy
    // divides by zero only for a Pauli-allowed off-diagonal inner hop
    // (backflow_measure.c GreenFunc1BFWorkspace and its real counterpart).
    // A later failed rebuild takes precedence over the vector check.
    if (!fsz && canonical && rc_zero(ip)) {
      const int src=op[1]+op[2]*ns;
      for (int u=0;u<transfers;++u) {
        const int* inner=ops+7*(size_t)u;
        const int a=inner[0]+inner[2]*ns, b=inner[1]+inner[2]*ns;
        const bool empty=a==src || (a!=dst && map[a]<0);
        const bool filled=b==dst || (b!=src && map[b]>=0);
        if (empty && filled) { nonfinite=true; break; }
      }
    }
  }
  if (!tid) eligible[w]=nonfinite ? -3. : weight;
}
