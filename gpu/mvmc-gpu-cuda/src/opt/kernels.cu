// GPU Opt state transitions. All matrices/configurations remain on one stream.

__device__ double opt_warp_sum(double x) {
  for (int d=16; d; d>>=1) x += __shfl_down_sync(0xffffffff, x, d);
  return __shfl_sync(0xffffffff, x, 0);
}

extern "C" __global__ void opt_fill(int* out, int value, int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) out[i]=value;
}

__device__ int opt_bounded(const unsigned int* tape, int& cursor, int length, int bound, int& good) {
  unsigned int threshold=(0u-(unsigned int)bound)%(unsigned int)bound;
  while (cursor<length) {
    unsigned int word=tape[cursor++];
    if (word>=threshold) return word%(unsigned int)bound;
  }
  good=0; return 0;
}

// Julia initial_configuration_kernel! (cuda_initial_sampling.jl:13-80). A
// uniform permutation of electron labels assigns the local-spin sites in site
// order; each spin then shuffles the nonlocal sites (cumulatively) and fills
// its unassigned labels in order. `loc` is null when there are no local spins,
// which consumes the same words in the same order.
//
// FSZ walkers (#714) take the spins of C makeInitialSample_fsz: labels below
// `nup` (Ne + 2Sz/2, or Ne for 2Sz=-1) are up, the others down, and each slot
// is published as rs = site + spin*ns. With nup = ne the draws are those of
// the normal contract.
extern "C" __global__ void opt_initial(int* cfg, int* scratch, const unsigned int* tape,
    const int* pending, int* candidate, const int* loc, int ns, int ne, int batch,
    int nup, int fsz, int projected_path) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=batch || !pending[w]) return;
  int n=2*ne, words=n+2*ns+16, cursor=0, good=1;
  int* e=cfg+w*n; int* s=scratch+w*(n+ns);
  const unsigned int* t=tape+w*words;
  if (projected_path) {
    // One site pool for both spin labels. A doublon uses the same site twice.
    const int occupied=projected_path==6?ne:n;
    for (int r=0;r<ns;++r) s[r]=r;
    for (int a=0;a<occupied;++a) {
      int j=a+opt_bounded(t,cursor,words,ns-a,good);
      e[a]=s[j];
      s[j]=s[a];
    }
    if (!good) for (int a=0;a<occupied;++a) e[a]=a;
    if (projected_path==6) for (int a=0;a<ne;++a) e[a+ne]=e[a];
    if (fsz) for (int a=nup;a<n;++a) e[a]+=ns;
    candidate[w]=good;
    return;
  }
  for (int a=0;a<n;++a) { e[a]=-1; s[a]=a; }
  for (int k=n;k>=2;--k) {
    int j=opt_bounded(t,cursor,words,k,good), v=s[k-1]; s[k-1]=s[j]; s[j]=v;
  }
  int nlocal=0, nonlocal=0;
  for (int r=0;r<ns;++r) {
    if (loc!=nullptr && loc[r]==1) {
      // The host checks nlocal <= 2Ne; keep every address valid regardless.
      if (nlocal<n) e[s[nlocal]]=r; else good=0;
      ++nlocal;
    } else {
      s[n+nonlocal++]=r;
    }
  }
  for (int spin=0;spin<2;++spin) {
    const int lo=spin?nup:0, hi=spin?n:nup;
    int unused=0;
    for (int a=lo;a<hi;++a) unused+=e[a]==-1;
    if (unused>nonlocal) good=0;
    for (int k=nonlocal;k>=2;--k) {
      int j=opt_bounded(t,cursor,words,k,good), v=s[n+k-1]; s[n+k-1]=s[n+j]; s[n+j]=v;
    }
    int next=0;
    for (int a=lo;a<hi;++a) {
      if (e[a]==-1) {
        if (next<nonlocal) e[a]=s[n+next];
        ++next;
      }
    }
  }
  if (!good) for (int a=0;a<n;++a) e[a]=fsz?a:a%ne;
  else if (fsz) for (int a=nup;a<n;++a) e[a]+=ns;
  candidate[w]=good;
}

// An unsuccessful initialization is retried, rather than poisoning the run.
extern "C" __global__ void opt_initial_commit(int* pending, const int* candidate,
    const int* status, const double* out, const double* newpf, const double* weights,
    const double* logs, double* inv, double* pf, double* logip, int* aw,
    int* remaining, int n, int nq, double guide_scale) {
  int w=blockIdx.x;
  if (!pending[w]) return;
  __shared__ int good; __shared__ double ip;
  if (!threadIdx.x) {
    good=candidate[w] && isfinite(logs[w]);
    for (int q=0;q<nq;++q) {
      double p=newpf[w*nq+q];
      good &= status[w*nq+q]==0 && isfinite(p) && p!=0;
    }
    ip=sampling_magnitude(newpf+w*nq,weights,nq,guide_scale);
    good &= isfinite(ip) && ip!=0;
    if (!good) atomicAdd(remaining,1);
  }
  __syncthreads();
  if (!good) return;
  size_t base=(size_t)w*nq*n*n;
  for (size_t k=threadIdx.x;k<(size_t)nq*n*n;k+=blockDim.x) inv[base+k]=-out[base+k];
  for (int q=threadIdx.x;q<nq;q+=blockDim.x) pf[w*nq+q]=newpf[w*nq+q];
  if (!threadIdx.x) { logip[w]=log(ip + (guide_scale > 0. ? 0. : 1e-100)); aw[w]=0; pending[w]=0; }
}

extern "C" __global__ void opt_slater(double* slater, const double* params,
    const int* pa, const int* pb, const int* sa, const int* sb,
    const double* cs, const double* cc, const double* ss, int ns, int nq) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=ns*ns*nq) return;
  int q=k/(ns*ns), r=k%ns, c=(k/ns)%ns, n2=2*ns;
  double a=__dmul_rn(params[pa[k]],(double)sa[k]), b=__dmul_rn(params[pb[k]],(double)sb[k]);
  double d=__dsub_rn(a,b);
  double* s=slater+(size_t)q*n2*n2;
  s[r+c*n2]=-__dmul_rn(d,cs[q]);
  s[r+(c+ns)*n2]=__dadd_rn(__dmul_rn(a,cc[q]),__dmul_rn(b,ss[q]));
  s[r+ns+c*n2]=__dsub_rn(-__dmul_rn(a,ss[q]),__dmul_rn(b,cc[q]));
  s[r+ns+(c+ns)*n2]=__dmul_rn(d,cs[q]);
}

// C UpdateSlaterElm_fsz (slater_fsz.c:31-106): every entry of the general
// 2ns x 2ns orbital matrix, S[q][rsi][rsj] = F[a] s_a - F[b] s_b with the
// translated orbital indices and signs of the model tables (#714).
extern "C" __global__ void opt_slater_f(double* slater, const double* params,
    const int* pa, const int* pb, const int* sa, const int* sb, int ns, int nq) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=4*ns*ns*nq) return;
  double a=__dmul_rn(params[pa[k]],(double)sa[k]), b=__dmul_rn(params[pb[k]],(double)sb[k]);
  slater[k]=__dsub_rn(a,b);
}

// Integer counts and electron-label lookup are rebuilt without downloading cfg.
// `split` is the first slot with the down-spin offset (ne, or n for FSZ).
extern "C" __global__ void opt_counts(const int* cfg, int* occ, int* lookup,
    int* counts, const int* gutz, const int* jast, const double* params,
    const double* pf, const double* weights, double* overlaps, double* logs,
    int ns, int ne, int nq, int ng, int nj, const int* dh, int n2, int n4, int split) {
  int w=blockIdx.x, tid=threadIdx.x, n=2*ne, nproj=ng+nj+6*n2+10*n4;
  int* o=occ+w*2*ns; int* map=lookup+w*2*ns; int* cnt=counts+w*nproj;
  for (int r=tid;r<2*ns;r+=blockDim.x) { o[r]=0; map[r]=-1; }
  for (int p=tid;p<nproj;p+=blockDim.x) cnt[p]=0;
  __syncthreads();
  for (int a=tid;a<n;a+=blockDim.x) { int r=cfg[w*n+a]+(a>=split?ns:0); o[r]=1; map[r]=a; }
  __syncthreads();
  for (int r=tid;r<ns;r+=blockDim.x) {
    if (gutz[r]>=0) atomicAdd(cnt+gutz[r],o[r]*o[r+ns]);
    if (nj) for (int s=r+1;s<ns;++s) {
      int p=jast[r+ns*s];
      if (p>=0) atomicAdd(cnt+ng+p,(o[r]+o[r+ns]-1)*(o[s]+o[s+ns]-1));
      if (jast[0]==-2) {
        int spin=jast[s+ns*r];
        if (spin>=0) atomicAdd(cnt+ng+spin,(o[r]-o[r+ns])*(o[s]-o[s+ns]));
      }
    }
  }
  // C MakeProjCnt DH2/DH4 counters (integers, so atomic order is irrelevant).
  if (n2+n4) {
    const ResidentOcc occupation{o,ns};
    for (int k=tid;k<(n2+n4)*ns;k+=blockDim.x) {
      int p=resident_dh_index(occupation,dh,n2,n4,ns,ng+nj,k);
      if (p>=0) atomicAdd(cnt+p,1);
    }
  }
  __syncthreads();
  if (!tid) {
    double logc=0, ip=0;
    for (int p=0;p<nproj;++p) logc=__dadd_rn(logc,__dmul_rn(params[p],(double)cnt[p]));
    for (int q=0;q<nq;++q) ip=__dadd_rn(ip,__dmul_rn(weights[q],pf[w*nq+q]));
    logs[w]=logc; overlaps[w]=ip;
  }
}

extern "C" __global__ void opt_derivatives(double* O, const int* counts,
    const int* lookup, const int* columns, const int* xyz, const double* coeff,
    const double* inv, const double* pf, const double* weights, const double* overlaps,
    int np, int nproj, int ns, int ne, int nq, int batch, int* error, const int* valid, int nrbm,
    const double* fix, int nfix, int nopt, const double* sample_weights) {
  int lane=threadIdx.x%32;
  unsigned int index=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (index>=np*batch || *error) return;
  int w=index%batch, p=index/batch, n=2*ne, output=w*np+p;
  if (sample_weights && !sample_weights[w]) return;
  if (p<nproj) { if (!lane) O[output]=counts[w*nproj+p]; return; }
  if (p<nproj+nrbm) return;  // opt_rbm_diff writes the RBM block
  if (p>=np-nopt) {
    // C calculateOptTransDiff (vmccal.c:652-665): the sector's fixed-weight
    // overlap over the total, O_i = sum_j QPFixWeight[j] PfM[i*NQPFix+j] / ip.
    // An invalid plane publishes Pf = 0, its exact value.
    if (!lane) {
      const double* pf_w=pf+(size_t)w*nq+(size_t)(p-(np-nopt))*nfix;
      double ip=0;
      for (int j=0;j<nfix;++j) ip=__dadd_rn(ip,__dmul_rn(fix[j],pf_w[j]));
      const double value=ip/overlaps[w];
      O[output]=value;
      if (!isfinite(value)) atomicCAS(error,0,RESIDENT_DERIVATIVES);
    }
    return;
  }
  double sum=0, reciprocal=1.0/overlaps[w];
  for (int k=columns[p]+lane;k<columns[p+1];k+=32) {
    // Julia CSC rows decode to (C column, C row) in its column-major view.
    size_t coordinate=(size_t)3*k;
    int i=lookup[w*2*ns+xyz[coordinate+1]], j=lookup[w*2*ns+xyz[coordinate]], q=xyz[coordinate+2];
    if (i>=0 && i<j) {
      // An invalid plane stores its exact minor cofactor here (opt_cofactors).
      double stored=inv[((size_t)w*nq+q)*n*n+j*n+i];
      double cofactor=valid[w*nq+q] ? pf[w*nq+q]*stored : stored;
      double sensitivity=isfinite(reciprocal) && fabs(reciprocal)>=2.2250738585072014e-308
          ? -weights[q]*cofactor*reciprocal : -weights[q]*cofactor/overlaps[w];
      sum += coeff[k]*sensitivity;
    }
  }
  sum=opt_warp_sum(sum);
  if (!lane) {
    O[output]=sum;
    // A nonfinite derivative would otherwise reach SR as a generic solve failure.
    if (!isfinite(sum)) atomicCAS(error,0,RESIDENT_DERIVATIVES);
  }
}

__device__ int opt_site(const int* e,int i,int a,int k,int da,int dk) {
  return i==a?da:(i==k?dk:e[i]);
}

// Correlation difference for at most two moves. Merge coincident sites first;
// include each touched/untouched and touched/touched Jastrow pair exactly once.
// Returns this lane's partial sum. `sites`/`spins` are the creation and
// annihilation positions in operator order with occupation changes +1/-1.
__device__ double opt_delta_moves(const int* occ,const int* gutz,const int* jast,
    const double* params,const int* sites,const int* spins,const int* change,
    int ns,int ng,int nj,int lane,const int* dh,int n2,int n4) {
  int s[4],du[4],dd[4],count=0;
  for(int t=0;t<4;++t) {
    int i=0; for(;i<count && s[i]!=sites[t];++i) {}
    if (i==count) {s[count]=sites[t];du[count]=0;dd[count]=0;++count;}
    if(spins[t]) dd[i]+=change[t]; else du[i]+=change[t];
  }
  double result=0;
  if(!lane) for(int i=0;i<count;++i) {
    int r=s[i],u=occ[r],d=occ[r+ns],p=gutz[r];
    if(p>=0) result+=params[p]*((u+du[i])*(d+dd[i])-u*d);
  }
  if(nj) for(int r=lane;r<ns;r+=32) {
    int t=0; for(;t<count && s[t]!=r;++t) {}
    if(t<count) continue;
    int charge=occ[r]+occ[r+ns]-1;
    for(int i=0;i<count;++i) {
      int lo=r<s[i]?r:s[i],hi=r<s[i]?s[i]:r,p=jast[lo+ns*hi];
      if(p>=0) result+=params[ng+p]*(du[i]+dd[i])*charge;
      if(jast[0]==-2) {
        int spin=jast[hi+ns*lo];
        if(spin>=0) result+=params[ng+spin]*(du[i]-dd[i])*(occ[r]-occ[r+ns]);
      }
    }
  }
  if(nj && !lane) for(int i=0;i<count;++i) for(int j=i+1;j<count;++j) {
    int lo=s[i]<s[j]?s[i]:s[j],hi=s[i]<s[j]?s[j]:s[i],p=jast[lo+ns*hi];
    int a=occ[s[i]]+occ[s[i]+ns]-1,b=occ[s[j]]+occ[s[j]+ns]-1;
    if(p>=0) result+=params[ng+p]*((a+du[i]+dd[i])*(b+du[j]+dd[j])-a*b);
    if(jast[0]==-2) {
      int spin=jast[hi+ns*lo];
      int x=occ[s[i]]-occ[s[i]+ns],y=occ[s[j]]-occ[s[j]+ns];
      if(spin>=0) result+=params[ng+spin]*((x+du[i]-dd[i])*(y+du[j]-dd[j])-x*y);
    }
  }
  // C UpdateProjCnt recounts DH2/DH4 for the moved configuration.
  if(n2+n4) {
    const ResidentOcc before{occ,ns};
    const ResidentOccMoved after{occ,ns,count,s,du,dd};
    result+=resident_dh_delta(before,after,dh,n2,n4,ns,ng+nj,params,lane,32);
  }
  return result;
}

// Called after opt_resolve has checked the occupancies and handled constants.
// C GreenFunc2 reduces same-spin j=k and i=l to GreenFunc1. Routing the
// hidden field through the intermediate site can round away the saved bias.
// The i=l sign is already in the permutation of the Pfaffian slots.
__device__ inline int opt_rbm_hops(const int* op, int* ri, int* rj, int* spin) {
  ri[0] = op[1]; rj[0] = op[0]; spin[0] = op[2];
  if (op[6] != 2) return 1;
  if (op[2] == op[5]) {
    if (op[1] == op[3]) { ri[0] = op[4]; return 1; }
    if (op[0] == op[4]) { rj[0] = op[3]; return 1; }
  }
  // Two independent hops, right before left.
  ri[1] = ri[0]; rj[1] = rj[0]; spin[1] = spin[0];
  ri[0] = op[4]; rj[0] = op[3]; spin[0] = op[5];
  return 2;
}

__device__ double opt_delta(const int* occ,const int* gutz,const int* jast,
    const double* params,const int* op,int ns,int ng,int nj,int lane,
    const int* dh,int n2,int n4,const int* rbm,const double* rbmw,const double* theta_w,int nh) {
  const int sites[4]={op[0],op[1],op[3],op[4]}, spins[4]={op[2],op[2],op[5],op[5]};
  const int change[4]={1,-1,op[6]==2?1:0,op[6]==2?-1:0};
  double result=opt_delta_moves(occ,gutz,jast,params,sites,spins,change,ns,ng,nj,lane,dh,n2,n4);
  // C calham.c/calgrn.c: UpdateRBMCnt for the right pair, then the left pair,
  // and the RBM ratio of the moved configuration (LogRBMRatio).
  if(rbm!=nullptr) {
    int ri[2],rj[2],sp[2];
    const int hops=opt_rbm_hops(op,ri,rj,sp);
    result+=resident_rbm_hidden_delta(rbm,rbmw,theta_w,ns,nh,ri,rj,sp,hops,lane,32);
    if(!lane) result+=resident_rbm_phys_delta(rbm,rbmw,ns,ri,rj,sp,hops);
  }
  return opt_warp_sum(result);
}

// Resolve one operator against a walker's labels: -1 gives value 0, 1 gives
// value 1, 0 leaves moved slots a (to da) and optionally k (to dk). Electron
// labels encode operator signs; applying the right pair then the left avoids a
// mutable per-term configuration.
__device__ int opt_resolve(const int* op,const int* map,const int* e,int ne,int ns,
    int& a,int& k,int& da,int& dk) {
  k=-1;a=-1;da=op[0];dk=op[3];
  if(op[6]==2) {
    k=map[op[4]+op[5]*ns];
    if(k<0 || (op[3]!=op[4] && map[op[3]+op[5]*ns]>=0)) return -1;
  }
  // The right operation may have changed the source/destination of the left.
  for(int i=op[2]*ne;i<(op[2]+1)*ne;++i) {
    int r=i==k?op[3]:e[i];
    if(r==op[1]) a=i;
    if(op[0]!=op[1] && r==op[0]) return -1;
  }
  if(a<0) return -1;
  // Ignore unchanged electron slots; the left pair wins if labels coincide.
  if(k==a) k=-1;
  if(k>=0 && dk==e[k]) k=-1;
  if(da==e[a]) a=-1;
  if(a<0 && k<0) return 1;
  if(a<0) {a=k;da=dk;k=-1;}
  return 0;
}

// FSZ operators (#714) hold rs = site + spin*ns positions,
// (dest1, src1, -, dest2, src2, -, pairs), so a pair may flip a spin
// (C GreenFunc1_fsz2, GreenFunc2_fsz2). The slot search covers all n slots;
// otherwise this is opt_resolve.
__device__ int opt_resolve_rs(const int* op,const int* map,const int* e,int n,
    int& a,int& k,int& da,int& dk) {
  k=-1;a=-1;da=op[0];dk=op[3];
  if(op[6]==2) {
    k=map[op[4]];
    if(k<0 || (op[3]!=op[4] && map[op[3]]>=0)) return -1;
  }
  for(int i=0;i<n;++i) {
    int r=i==k?op[3]:e[i];
    if(r==op[1]) a=i;
    if(op[0]!=op[1] && r==op[0]) return -1;
  }
  if(a<0) return -1;
  if(k==a) k=-1;
  if(k>=0 && dk==e[k]) k=-1;
  if(da==e[a]) a=-1;
  if(a<0 && k<0) return 1;
  if(a<0) {a=k;da=dk;k=-1;}
  return 0;
}

// opt_delta for an FSZ operator: the projection change of the moved
// rs positions (C UpdateProjCnt_fsz). FSZ models have no RBM factors.
__device__ double opt_delta_rs(const int* occ,const int* gutz,const int* jast,
    const double* params,const int* op,int ns,int ng,int nj,int lane,
    const int* dh,int n2,int n4) {
  const int moved[4]={op[0],op[1],op[3],op[4]};
  int sites[4],spins[4];
  for(int t=0;t<4;++t) {sites[t]=moved[t]%ns;spins[t]=moved[t]/ns;}
  const int change[4]={1,-1,op[6]==2?1:0,op[6]==2?-1:0};
  return opt_warp_sum(opt_delta_moves(occ,gutz,jast,params,sites,spins,change,ns,ng,nj,lane,
      dh,n2,n4));
}

// One operator against a walker: opt_resolve for normal walkers, the rs form
// for FSZ walkers.
__device__ int opt_resolve_any(const int* op,const int* map,const int* e,int ne,int ns,int fsz,
    int& a,int& k,int& da,int& dk, int projected_path=0) {
  int resolved=fsz?opt_resolve_rs(op,map,e,2*ne,a,k,da,dk):opt_resolve(op,map,e,ne,ns,a,k,da,dk);
  if (resolved || !projected_path) return resolved;
  if (projected_path==6) {
    // The completed nontrivial operator must move both spins together.
    return k>=0 && ((a<ne)!=(k<ne)) && e[a]==e[k] && da==dk ? 0 : -1;
  }
  // C WouldPreserve_2hopPre projects the complete operator. The opposite-spin
  // slot can vacate a destination at the same time, as in a spin exchange.
  if (fsz) {
    // FSZ destinations are spin-site indices. A spin flip can also
    // vacate its own opposite-spin slot.
    int other=map[da<ns ? da+ns : da-ns];
    if (other>=0 && other!=a && other!=k) return -1;
    if (k>=0) {
      if (da%ns==dk%ns) return -1;
      other=map[dk<ns ? dk+ns : dk-ns];
      if (other>=0 && other!=a && other!=k) return -1;
    }
    return 0;
  }
  int other=map[da+(a<ne ? ns : 0)];
  if ((other>=0 && other!=k) || (k>=0 && da==dk)) return -1;
  if (k>=0) {
    other=map[dk+(k<ne ? ns : 0)];
    if (other>=0 && other!=a) return -1;
  }
  return 0;
}

// A singular translated plane can acquire a tiny nonzero pivot from
// elimination. Its contribution to the total overlap is small, but the
// two-move formula subtracts products of large inverse entries. Fall back
// to endpoint Pfaffians when n*eps*max|A|*max|inv| reaches one. Component
// maxima give a scale-invariant lower bound on the condition number.
// Keep the measurement decision separate from sampler and cofactor flags.
extern "C" __global__ void opt_ratio_planes(int* usable, const int* valid,
    const int* cfg, const double* slater, const double* inv,
    int ns, int n, int split, int nq, int lanes, const int* error) {
  const int plane = blockIdx.x, w = plane / nq, q = plane % nq;
  const int lane = threadIdx.x;
  if (*error || !valid[plane]) {
    if (!lane) usable[plane] = 0;
    return;
  }
  const int* e = cfg + (size_t)w * n;
  double a = 0., b = 0.;
  for (int k = lane; k < n*n; k += 32) {
    const int i = k / n, j = k % n;
    const int r = e[i] + (i >= split ? ns : 0);
    const int c = e[j] + (j >= split ? ns : 0);
    const size_t pos = r + (2*ns) * (c + (size_t)q * (2*ns));
    for (int part = 0; part < lanes; ++part) {
      a = fmax(a, fabs(slater[pos * lanes + part]));
      b = fmax(b, fabs(inv[((size_t)plane * n*n + k) * lanes + part]));
    }
  }
  for (int d = 16; d; d >>= 1) {
    a = fmax(a, __shfl_down_sync(0xffffffff, a, d));
    b = fmax(b, __shfl_down_sync(0xffffffff, b, d));
  }
  if (!lane) usable[plane] = (a * b) * (n * 2.2204460492503131e-16) < 1.;
}

__device__ int opt_all_valid(const int* valid,int w,int nq) {
  int all=1;
  for(int q=0;q<nq;++q) all&=valid[w*nq+q]!=0;
  return all;
}

// Single-slot Pfaffian ratio, before any diagonal projection factors.
__device__ double opt_single_ratio(const double* inverse_row, const double* slater_row,
    const int* e, int n, int split, int ns, int lane) {
  double sum=0;
  for (int j=lane;j<n;j+=32) sum+=inverse_row[j]*slater_row[(size_t)(e[j]+(j>=split?ns:0))*(2*ns)];
  return -opt_warp_sum(sum);
}

// A warp owns each Hamiltonian term. Walkers with an invalid QP plane are
// evaluated by opt_energy_fallback instead.
extern "C" __global__ void opt_energy_terms(double* values,const int* ops,
    const int* cfg,const int* occ,const int* lookup,const double* overlaps,
    const int* gutz,const int* jast,const double* params,const double* slater,
    const double* weights,const double* inv,const double* pf,
    int ns,int ne,int nq,int ng,int nj,int terms,int batch,const int* error,
    const int* valid,const int* dh,int n2dh,int n4dh,const int* rbm,const double* rbmw,
    const double* theta,int nh,int fsz,int projected_path,const double* sample_weights) {
  int lane=threadIdx.x%32;
  unsigned int index=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if(index>=terms*batch || *error) return;
  int t=index%terms,w=index/terms,n=2*ne,n2=2*ns;
  if((sample_weights && !sample_weights[w]) || !opt_all_valid(valid,w,nq)) return;
  const int* op=ops+(size_t)7*t;
  if (op[6]<0) return; const int* map=lookup+w*n2; const int* e=cfg+w*n;
  // FSZ slots hold rs: no spin offset (split = n).
  const int split=fsz?n:ne;
  int a,k,da,dk;
  int resolved=opt_resolve_any(op,map,e,ne,ns,fsz,a,k,da,dk,projected_path);
  if(resolved) {if(!lane) values[index]=resolved>0?1:0;return;}
  double delta=fsz?opt_delta_rs(occ+w*n2,gutz,jast,params,op,ns,ng,nj,lane,dh,n2dh,n4dh)
      :opt_delta(occ+w*n2,gutz,jast,params,op,ns,ng,nj,lane,dh,n2dh,n4dh,
      rbm,rbmw,rbm?theta+(size_t)w*nh:nullptr,nh),newip=0;
  for(int q=0;q<nq;++q) {
    const double* S=slater+(size_t)q*n2*n2;
    const double* M=inv+((size_t)w*nq+q)*n*n;
    int ra=da+(a>=split?ns:0),rk=dk+(k>=split?ns:0);
    double ratio=0;
    if(k<0) {
      ratio=opt_single_ratio(M+a*n,S+ra,e,n,split,ns,lane);
    } else {
      double pa=0,pb=0,qa=0,qb=0,bma=0;
      for(int i=lane;i<n;i+=32) {
        int ri=opt_site(e,i,a,k,da,dk)+(i>=split?ns:0);
        double av=S[ra+ri*n2],bv=S[rk+ri*n2],tmp=0;
        for(int j=0;j<n;++j) {
          int rj=opt_site(e,j,a,k,da,dk)+(j>=split?ns:0);
          tmp+=M[i*n+j]*S[ra+rj*n2];
        }
        bma+=bv*tmp; pa+=M[i*n+a]*av; pb+=M[i*n+k]*av;
        qa+=M[i*n+a]*bv; qb+=M[i*n+k]*bv;
      }
      pa=opt_warp_sum(pa);pb=opt_warp_sum(pb);qa=opt_warp_sum(qa);qb=opt_warp_sum(qb);bma=opt_warp_sum(bma);
      ratio=M[a*n+k]*S[rk+ra*n2]+M[a*n+k]*bma+pa*qb-pb*qa;
    }
    newip+=weights[q]*(ratio*pf[w*nq+q]);
  }
  if(!lane) values[index]=exp(delta)*newip/overlaps[w];
}

// Julia observable_kernel!(fallback_only=true) with updated_overlap!: one
// block per walker that has an invalid plane evaluates every term with full
// Pfaffians of the moved configuration (cuda_observables.jl:109-122,283-295).
// All-valid walkers return immediately. `fac` is per-walker nq*n*n scratch.
// Dynamic shared memory: n ints of moved sites (rounded to even), 2n doubles.
extern "C" __global__ void opt_energy_fallback(double* values,const int* ops,
    const int* cfg,const int* occ,const int* lookup,const double* overlaps,
    const int* gutz,const int* jast,const double* params,const double* slater,
    const double* weights,const int* valid,double* fac,
    int ns,int ne,int nq,int ng,int nj,int terms,int batch,const int* error,
    const int* dh,int n2dh,int n4dh,const int* rbm,const double* rbmw,const double* theta,int nh,
    int fsz,int projected_path, int has_nbody,const double* sample_weights) {
  int w=blockIdx.x,tid=threadIdx.x,n=2*ne,n2=2*ns,split=fsz?n:ne;
  if (w>=batch || *error || (sample_weights && !sample_weights[w])) return;
  const bool fast=opt_all_valid(valid,w,nq);
  if (fast && !has_nbody) return;
  extern __shared__ char fallback_mem[];
  int* rs=reinterpret_cast<int*>(fallback_mem);
  double* vec=reinterpret_cast<double*>(rs+((n+1)&~1));
  __shared__ int s_resolved,s_a,s_k,s_da,s_dk;
  __shared__ double s_delta,s_ip;
  double* A=fac+(size_t)w*nq*n*n;
  const int* map=lookup+w*n2; const int* e=cfg+w*n;
  for(int t=0;t<terms;++t) {
    const int* op=ops+(size_t)7*t;
    if (fast && op[6]>=0) continue;
    if (op[6]<0) {
      if (!tid) {
        s_ip=0;
        s_resolved=opt_nbody(op,ops+7*(size_t)terms,rs,e,n,split,occ+w*n2,
            ns,ng,nj,gutz,jast,params,s_delta,
            projected_path,dh,n2dh,n4dh,rbm,rbmw,rbm?theta+(size_t)w*nh:nullptr,nh) ? 0 : -1;
      }
      __syncthreads();
      if (s_resolved) {
        if (!tid) values[(size_t)w*terms+t]=0;
        __syncthreads();
        continue;
      }
    } else {
      if(!tid) {
        int a,k,da,dk;
        s_resolved=opt_resolve_any(op,map,e,ne,ns,fsz,a,k,da,dk,projected_path);
        s_a=a;s_k=k;s_da=da;s_dk=dk;s_ip=0;
      }
      __syncthreads();
      const int resolved=s_resolved;
      if(resolved) {
        if(!tid) values[(size_t)w*terms+t]=resolved>0?1:0;
        __syncthreads();
        continue;
      }
      if(tid<32) {
        double d=fsz?opt_delta_rs(occ+w*n2,gutz,jast,params,op,ns,ng,nj,tid,dh,n2dh,n4dh)
            :opt_delta(occ+w*n2,gutz,jast,params,op,ns,ng,nj,tid,dh,n2dh,n4dh,
            rbm,rbmw,rbm?theta+(size_t)w*nh:nullptr,nh);
        if(!tid) s_delta=d;
      }
      for(int i=tid;i<n;i+=blockDim.x)
        rs[i]=opt_site(e,i,s_a,s_k,s_da,s_dk)+(i>=split?ns:0);
      __syncthreads();
    }
    for(int q=0;q<nq;++q) {
      resident_gather(A,rs,n,-1,-1,slater,q,n2);
      const double p=resident_block_pfaffian(A,n,vec,vec+n);
      if(!tid) s_ip+=weights[q]*p;
    }
    if(!tid) values[(size_t)w*terms+t]=exp(s_delta)*s_ip/overlaps[w];
    __syncthreads();
  }
}

// Exact cofactors of an invalid plane (Julia cuda_sr.jl:154-187):
// dPf(A)/dA(i,j) = (-1)^(i+j+1) Pf(A without rows/columns i,j) for 0-based
// i<j. They are stored where opt_derivatives otherwise reads the inverse
// entry, which no all-valid path reads for an invalid plane. One block per
// (walker, QP); valid planes return. `fac` is per-plane n*n scratch.
// Dynamic shared memory: n ints of sites (rounded to even), then 2n doubles.
extern "C" __global__ void opt_cofactors(double* inv,const int* valid,const int* cfg,
    const double* slater,double* fac,int ns,int ne,int nq,int batch,const int* error,int split) {
  int plane=blockIdx.x,w=plane/nq,q=plane%nq,n=2*ne,n2=2*ns;
  if(w>=batch || *error || valid[plane]) return;
  extern __shared__ char cofactor_mem[];
  int* rs=reinterpret_cast<int*>(cofactor_mem);
  double* vec=reinterpret_cast<double*>(rs+((n+1)&~1));
  for(int i=threadIdx.x;i<n;i+=blockDim.x) rs[i]=cfg[w*n+i]+(i>=split?ns:0);
  __syncthreads();
  double* A=fac+(size_t)plane*n*n;
  double* C=inv+(size_t)plane*n*n;
  for(int j=1;j<n;++j) for(int i=0;i<j;++i) {
    const int m=resident_gather(A,rs,n,i,j,slater,q,n2);
    const double p=m?resident_block_pfaffian(A,m,vec,vec+m):1.0;
    if(!threadIdx.x) C[j*n+i]=((i+j+1)&1)?-p:p;
    __syncthreads();
  }
}

extern "C" __global__ void opt_energy(double* energies,const double* values,
    const double* coefficients,int terms,int batch,int* error,double* sample_weights) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if(w>=batch || *error || (sample_weights && !sample_weights[w])) return;
  double e=0;
  for(int t=0;t<terms;++t) e+=coefficients[t]*values[w*terms+t];
  energies[w]=e;
  if(!isfinite(e)) {
    if (sample_weights) sample_weights[w]=0.;
    else atomicCAS(error,0,RESIDENT_ENERGY);
  }
}

extern "C" __global__ void opt_means(double* mean,const double* O,const double* energy,
    int np,int batch,const double* weights,const double* total) {
  int p=blockIdx.x,tid=threadIdx.x;
  __shared__ double partial[8];
  double sum=0;
  for(int w=tid;w<batch;w+=blockDim.x) {
    if (weights && weights[w]==0.0) continue;
    double value=p==np?energy[w]:O[w*np+p];
    sum+=weights?weights[w]*value:value;
  }
  sum=opt_warp_sum(sum);
  if(tid%32==0) partial[tid/32]=sum;
  __syncthreads();
  if(tid<32) {
    sum=opt_warp_sum(tid<8?partial[tid]:0.0);
    if(!tid) mean[p]=sum/(total?*total:(double)batch);
  }
}

// Julia materializes the mean outer product before covariance subtraction.
// An FMA here invents nonzero variance for one sample: the stored Gram product
// has rounded, while the fused mean product has not. Share the same rounding
// between pruning and the solver matrix, including exactly zero covariance.
__device__ double opt_covariance(double gram,double mi,double mj,double total) {
  return __dsub_rn(gram/total,__dmul_rn(mi,mj));
}

extern "C" __global__ void opt_variance(double* variance,const double* gram,
    const double* mean,int np,int batch,const double* total) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<np) variance[p]=opt_covariance(gram[p*np+p],mean[p],mean[p],total?*total:(double)batch);
}

extern "C" __global__ void opt_cutoff(double* cutoff,const double* variance,
    const double* mean,double* history,int step,int np,double threshold,int gc) {
  if(threadIdx.x || blockIdx.x) return;
  double value=gc?variance[0]:0;
  for(int p=0;p<np;++p) value=fmax(value,gc?variance[p]:fabs(variance[p]));
  *cutoff=value*threshold; history[step]=mean[np];
}

extern "C" __global__ void opt_system(double* gram,double* rhs,const double* ho,
    const double* mean,const double* variance,const double* cutoff,const int* flags,
    int np,int batch,double delta,double dt,const double* total,int gc) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=np) return;
  const double divisor=total?*total:(double)batch;
  // C GC uses stcOptInit (only values strictly below the cutoff are pruned).
  bool active=flags[i] && (gc?variance[i]>=*cutoff:variance[i]>*cutoff);
  rhs[i]=active?-2*dt*__dsub_rn(ho[i]/divisor,__dmul_rn(mean[np],mean[i])):0;
  for(int j=0;j<np;++j) {
    bool other=flags[j] && (gc?variance[j]>=*cutoff:variance[j]>*cutoff);
    double s=opt_covariance(gram[j*np+i],mean[i],mean[j],divisor);
    gram[j*np+i]=active&&other?(i==j?s*(1+delta):s):(i==j?1.0:0.0);
  }
}

// Dense GC embeds inactive components as identity rows. Report the
// compact C stcopt.c indices and first maximum without transferring the
// variance and update vectors. The solver has already applied the cut.
extern "C" __global__ void gc_sr_info(double* out, const double* variance,
    const double* cutoff, const int* flags, const double* update, int np) {
  if (threadIdx.x || blockIdx.x) return;
  int fixed=0, cut=0, imax=-1;
  double high=variance[0], low=variance[0];
  for (int i=0; i<np; ++i) {
    high=fmax(high,variance[i]);
    low=fmin(low,variance[i]);
    if (!flags[i]) ++fixed;
    else if (variance[i]<*cutoff) ++cut;
    else if (imax<0 || fabs(update[imax])<fabs(update[i])) imax=i;
  }
  out[0]=fixed; out[1]=cut; out[2]=high; out[3]=low;
  out[4]=imax<0 ? 0 : update[imax]; out[5]=imax;
}

extern "C" __global__ void opt_update(double* params,const double* update,
    const int* info,int* error,int np) {
  if(info[0] || info[1]) {if(!threadIdx.x && !blockIdx.x) atomicCAS(error,0,RESIDENT_SR);return;}
  if(*error) return;
  int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<np) {
    double value=params[p]+update[p];
    if(!isfinite(value)) atomicCAS(error,0,RESIDENT_PARAMETERS); else params[p]=value;
  }
}

// C shiftDH2 and shiftDH4 operate only on real components. The imaginary
// components of interleaved complex parameters must remain untouched.
template <int Stride>
__device__ inline void opt_shift_dh(double* params, int ng, int dh_start,
    int n2, int n4, int shift2, int shift4) {
  double g=0;
  if(shift2) for(int x=0;x<2*n2;++x) {
    double* d=params+Stride*(dh_start+x);
    double mean=__dadd_rn(__dadd_rn(d[0],d[Stride*2*n2]),d[Stride*4*n2])/3.0;
    for(int b=0;b<3;++b) d[Stride*2*b*n2]=__dsub_rn(d[Stride*2*b*n2],mean);
    g=__dadd_rn(g,mean);
  }
  if(shift4) {
    double g4=0;
    for(int x=0;x<2*n4;++x) {
      double* d=params+Stride*(dh_start+6*n2+x);
      double mean=d[0];
      for(int b=1;b<5;++b) mean=__dadd_rn(mean,d[Stride*2*b*n4]);
      mean/=5.0;
      for(int b=0;b<5;++b) d[Stride*2*b*n4]=__dsub_rn(d[Stride*2*b*n4],mean);
      g4=__dadd_rn(g4,mean);
    }
    g=__dadd_rn(g,g4);
  }
  if(g!=0) for(int p=0;p<ng;++p) params[Stride*p]=__dadd_rn(params[Stride*p],g);
}

// Match the host rescale_amplitudes for each independent gauge block.
// Only the exceptional path modifies the block before the final product.
template <int Stride>
__device__ inline double opt_gauge_scale(double* block, int count, double peak, double target) {
  const double ratio = peak > 0.0 ? __ddiv_rn(target, peak) : 1.0;
  if (isfinite(peak) && isfinite(ratio)) return ratio;
  for (int i = 0; i < Stride * count; ++i)
    if (!isfinite(block[i])) return ratio;

  // Halving finite components bounds hypot by MAX/sqrt(2). Scaling up
  // by 2^1022 brings even the smallest subnormal to 2^-52.
  const double factor = isinf(peak) ? 0.5 : ldexp(1.0, 1022);
  double scaled = 0.0;
  for (int i = 0; i < count; ++i) {
    double* z = block + Stride * i;
    z[0] = __dmul_rn(z[0], factor);
    if (Stride == 2) z[1] = __dmul_rn(z[1], factor);
    scaled = fmax(scaled, Stride == 2 ? hypot(z[0], z[1]) : fabs(z[0]));
  }
  return __ddiv_rn(target, scaled);
}

// C 1.5 UpdateQPWeight (qp.c:232). QPFix is the fast index. Both
// samplers receive the same normalized OptTrans tail, including its signs.
__device__ inline void opt_update_weights(double* weights,const double* opt,
    const double* fix,int nopt,int nfix) {
  for(int i=0;i<nopt;++i) for(int j=0;j<nfix;++j)
    weights[i*nfix+j]=__dmul_rn(opt[i],fix[j]);
}

extern "C" __global__ void opt_peer_weights(double* weights,const double* opt,
    const double* fix,int nopt,int nfix,const int* error) {
  if(!threadIdx.x && !blockIdx.x && !*error)
    opt_update_weights(weights,opt,fix,nopt,nfix);
}

// C SyncModifiedParameter (parameter.c:134-176): shiftDH2/shiftDH4 move each
// d/h generator's mean into the Gutzwiller factors, then shiftGJ. The flags
// follow C SetFlagShift; the Rust C-order sync_modified_parameter matches.
// Slater is rescaled, then OptTrans is normalized to maximum amplitude one,
// and C UpdateQPWeight (qp.c:130-148) rebuilds the full QP weights for the
// next rebuild and sampling interval.
extern "C" __global__ void opt_gauge(double* params,double* projection,
    int np,int ng,int nj,int ncharge,int n2,int n4,int shift,int shift2,int shift4,const int* error,
    double* rbmw,int nrbm,int nopt,double* weights,const double* fix,int nfix) {
  if(threadIdx.x || blockIdx.x || *error) return;
  const int gj=ng+ncharge,dh_start=ng+nj,nproj=dh_start+6*n2+10*n4,slater=nproj+nrbm,trans=np-nopt;
  opt_shift_dh<1>(params,ng,dh_start,n2,n4,shift2,shift4);
  double average=0,largest=0;
  if(shift) {for(int p=0;p<gj;++p) average=__dadd_rn(average,params[p]);average/=gj;}
  // C rescales only Slater (Para + NProj + NRBM); RBM is left unchanged.
  for(int p=slater;p<trans;++p) largest=fmax(largest,fabs(params[p]));
  const double scale=opt_gauge_scale<1>(params+slater,trans-slater,largest,4.0);
  for(int p=0;p<gj;++p) params[p]=__dsub_rn(params[p],average);
  for(int p=0;p<nproj;++p) projection[p]=params[p];
  if(rbmw) for(int p=0;p<nrbm;++p) rbmw[p]=params[nproj+p];
  for(int p=slater;p<trans;++p) params[p]=__dmul_rn(params[p],scale);
  if(nopt) {
    // OptTrans *= 1/max|OptTrans|; a zero maximum is left unscaled, as the
    // Rust C-order sync does (C would divide by zero).
    double xmax=0;
    for(int i=0;i<nopt;++i) xmax=fmax(xmax,fabs(params[trans+i]));
    if(xmax>0) {
      const double ratio=opt_gauge_scale<1>(params+trans,nopt,xmax,1.0);
      for(int i=0;i<nopt;++i) params[trans+i]=__dmul_rn(params[trans+i],ratio);
    }
    opt_update_weights(weights,params+trans,fix,nopt,nfix);
  }
}

// C MakeRBMCnt. Each field uses the same ordered site fold in each lane.
extern "C" __global__ void opt_rbm_theta(double* theta,const int* occ,const int* rbm,
    const double* rbmw,int ns,int nh,int batch,const int* error,int complex_mode) {
  const size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=(size_t)batch*nh || *error) return;
  int w=k/nh,h=k%nh;
  const int* x=occ+(size_t)w*2*ns;
  if(complex_mode)
    reinterpret_cast<rcx*>(theta)[k]=resident_rbm_make(rbm,reinterpret_cast<const rcx*>(rbmw),x,ns,nh,h);
  else theta[k]=resident_rbm_make(rbm,rbmw,x,ns,nh,h);
}

// ctanh(x+iy) with denominator sinh²(x)+cos²(y), scaled by exp(-2|x|)
// to avoid overflow in strongly polarized hidden fields.
__device__ inline rcx opt_rbm_tanh(rcx z) {
  const double scale=exp(-fabs(z.re));
  const double sh=copysign(-0.5*expm1(-2.0*fabs(z.re)),z.re);
  const double ch=0.5*(1.0+scale*scale), c=scale*cos(z.im);
  const double denom=sh*sh+c*c;
  return rc(sh*ch/denom,scale*sin(z.im)*c/denom);
}

// C RBMDiff (rbm.c:325-385). One thread per walker preserves index
// accumulation order for tied parameters. Complex SR stacks Re O and Im O
// over all samples and stores the imaginary parameter derivative i O.
extern "C" __global__ void opt_rbm_diff(double* O,const int* occ,const double* theta,
    const int* rbm,int np,int nproj,int nrbm,int ns,int nh,int batch,int* error,
    int samples,const double* sample_weights) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if(w>=batch || *error || (sample_weights && sample_weights[w]==0.0)) return;
  const int stride=samples?2:1;
  double* o=O+((size_t)w*np+nproj)*stride;
  double* im=samples?o+(size_t)samples*2*np:nullptr;
  const int* x=occ+(size_t)w*2*ns;
  for(int p=0;p<nrbm;++p) {
    o[stride*p]=0.0;
    if(im) im[2*p]=0.0;
  }
  auto add=[&](int p,rcx z) {
    if(p<0) return;
    o[stride*p]+=z.re;
    if(im) im[2*p]+=z.im;
  };
  for(int r=0;r<ns;++r) {
    add(rbm[r],rc(x[r]+x[r+ns]-1,0));
    add(rbm[ns+r],rc(x[r]-x[r+ns],0));
  }
  for(int rs=0;rs<2*ns;++rs) add(rbm[2*ns+rs],rc(2*x[rs]-1,0));
  for(int h=0;h<nh;++h) {
    const int family=resident_rbm_family(rbm,ns,h),b=rbm[4*ns+nh+h];
    const int* c=resident_rbm_coupling(rbm,ns,nh,h);
    const size_t k=(size_t)w*nh+h;
    const rcx t=im?opt_rbm_tanh(reinterpret_cast<const rcx*>(theta)[k]):rc(tanh(theta[k]),0);
    add(b,t);
    if(c[0]<0) continue;
    const int width=family==2?2*ns:ns;
    for(int rs=0;rs<width;++rs) {
      const int xi=family==0?x[rs]+x[rs+ns]-1:family==1?x[rs]-x[rs+ns]:2*x[rs]-1;
      add(c[rs],rc_scale(t,xi));
    }
  }
  for(int p=0;p<nrbm;++p) {
    if(im) {
      o[2*p+1]=-im[2*p];
      im[2*p+1]=o[2*p];
    }
    if(!isfinite(o[stride*p]) || (im && !isfinite(im[2*p])))
      atomicCAS(error,0,RESIDENT_DERIVATIVES);
  }
}

extern "C" __global__ void opt_merge_error(int* error, const int* peer) {
  if (*peer) atomicCAS(error, 0, *peer);
}
