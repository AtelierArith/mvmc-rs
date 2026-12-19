// H = D + T. Emit T T or T G on the original configuration. The Green
// evaluator applies the right string first, through intermediate nodes.
// The fast path uses two inline triples. Longer strings use opt_nbody's
// packed spin-site pairs after the complete tile of seven-word headers.
extern "C" __global__ void ls_products(int* tile, const int* ops, int nd, int nt,
    int right, int ns, int first, int count) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=count) return;
  int t=first+k;
  const int* left=ops+7*(size_t)(nd+t%nt);
  const int* rhs=ops+7*(size_t)(right+t/nt);
  int* header=tile+7*k;
  int pairs=left[6]+rhs[6];
  if (pairs==2) {
    for (int a=0;a<3;++a) { header[a]=left[a]; header[3+a]=rhs[a]; }
    header[6]=2;
  } else {
    header[0]=8*k;
    header[6]=-pairs;
    int* payload=tile+7*count+8*k;
    for (int a=0;a<pairs;++a) {
      const int* pair=a<left[6] ? left+3*a : rhs+3*(a-left[6]);
      payload[2*a]=pair[0]+ns*pair[2];
      payload[2*a+1]=pair[1]+ns*pair[2];
    }
  }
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

// Number only valid rows. In split bins the two shards alternate in
// window-major order, so each device needs just the peer's window counts.
__device__ void ls_support_blocks(double* out, const double* rows, int walkers,
    int steps, int complex_mode, const int* counts, int rank) {
  int stride=3+complex_mode, local=0, other=0;
  const int* peer=counts?counts+(1-rank)*steps:nullptr;
  if (counts) {
    for (int t=0;t<steps;++t) {
      local+=counts[rank*steps+t];
      other+=peer[t];
    }
  } else {
    for (int k=0;k<walkers*steps;++k) local+=rows[stride*(size_t)k]>0.;
  }
  int count=local+other, blocks=min(count/8,16);
  out[56]=local;
  for (int k=57;k<75;++k) out[k]=0.;
  for (int k=16;k<48;++k) out[k]=0.;
  if (blocks<4) return;
  int ordinal=0;
  for (int t=0;t<steps;++t) {
    if (peer && rank) ordinal+=peer[t];
    for (int w=0;w<walkers;++w) {
      const double* row=rows+stride*((size_t)t*walkers+w);
      double weight=row[0];
      if (weight==0.) continue;
      int b=(int)((long long)ordinal*blocks/count);
      ++ordinal;
      out[57]+=weight;
      out[58]+=weight*weight;
      out[59+b]+=weight;
      out[16+2*b]+=row[1];
      out[17+2*b]+=row[2];
      if (complex_mode) out[76+b]+=row[3];
    }
    if (peer && !rank) ordinal+=peer[t];
  }
}

extern "C" __global__ void ls_split_support(double* out, const double* rows,
    int walkers, int steps, int complex_mode, const int* counts, int rank,
    const int* error) {
  if (!*error) ls_support_blocks(out,rows,walkers,steps,complex_mode,counts,rank);
}

// Guided H2 failures remove only the QQQQ and support rows (vmccal.c).
// FSZ and BackFlow failures remove the entire sample before any observable is summed.
extern "C" __global__ void ls_weighted_rows(double* out, double* weights, double* total,
    double* rows, double* powers, int walkers, int window, int steps, int* error,
    int check_rows, int inject, int complex_mode, int real_bf_fsz, double* drift, int guided,
    int* counts, int rank) {
  if (*error) return;
  double* stats=out+48;
  // Complex storage adds Im M02 for the bin and for each of its 16 blocks.
  const int stride=3+complex_mode;
  double* imag=out+75;
  if (complex_mode && !window) for (int i=0;i<17;++i) imag[i]=0.;
  if (!guided && !window) for (int i=0;i<8;++i) stats[i]=0.;
  int valid=0;
  *total=0.;
  for (int w=0;w<walkers;++w) {
    double* row=rows+stride*((size_t)window*walkers+w);
    row[0]=0.;
    if (weights[w]==0.) continue;
    const size_t a=2*(1+complex_mode)*(size_t)w, b=a+(1+complex_mode);
    double h1=powers[a], h2=powers[b];
    double im1=complex_mode?powers[a+1]:0., im2=complex_mode?powers[b+1]:0.;
    if (!isfinite(h1) || !isfinite(im1)) {
      if (!check_rows) ++stats[3];
      weights[w]=0.; continue;
    }
    if (check_rows) {
      if (weights[w]==-2.) { atomicCAS(error,0,RESIDENT_REBUILD); return; }
      ++stats[0];
      if (window*walkers+w==inject) {
        if (complex_mode) im2=0./0.;
        else h2=0./0.;
      }
      if (weights[w]<0. || !isfinite(h2) || !isfinite(im2)) {
        // C reports the first three rejected ordinals and reasons.
        if (stats[1]<3.) {
          int pos=2+2*(int)stats[1];
          stats[pos]=window*walkers+w;
          stats[pos+1]=weights[w]==-1.;
        }
        if (drift) ++drift[weights[w]==-1. ? 6 : 7];
        ++stats[1]; weights[w]=0.; continue;
      }
      if (real_bf_fsz) {
        if (fabs(im1)>1.e-10+1.e-9*fabs(h1) || fabs(im2)>1.e-10+1.e-9*fabs(h2)) {
          atomicCAS(error,0,RESIDENT_BF_IMAG); return;
        }
        powers[a+1]=powers[b+1]=im1=im2=0.;
      }
    }
    double weight=weights[w];
    *total+=weight;
    if (!isfinite(h2) || !isfinite(im2)) {
      if (!guided) { atomicCAS(error,0,RESIDENT_ENERGY); return; }
      ++stats[3]; continue;
    }
    row[0]=weight;
    ++valid;
    row[1]=weight*h2;
    row[2]=weight*h1*h1;
    if (complex_mode) {
      row[2]+=weight*im1*im1;
      row[3]=weight*im2;
      imag[0]+=row[3];
    }
  }
  if (counts) counts[rank*steps+window]=valid;
  else if (window+1==steps)
    ls_support_blocks(out,rows,walkers,steps,complex_mode,nullptr,0);
}

// Normal triples store sites and a common spin. FSZ triples already
// contain spin-site indices and have zero in the spin field. Apply both
// changes before evaluating products at shared sites.
__device__ int ls_change(int rs, int ns, const int* op) {
  int n=0;
  if (op) for (int a=0;a<3*op[6];a+=3) {
    int offset=op[a+2]*ns;
    n+=(op[a]+offset==rs)-(op[a+1]+offset==rs);
  }
  return n;
}

// In second-step exchange paths the second diagonal insertion follows
// two complete exchanges. Account for both spin hops of each bond.
__device__ int ls_occupation(const int* x, int ns, int site, int spin, const int* op,
    const int* next=nullptr) {
  int rs=site+spin*ns;
  return x[rs]+ls_change(rs,ns,op)+ls_change(rs,ns,next);
}

// Model packs real density couplings even in a complex Hamiltonian.
__device__ double ls_density(double c) { return c; }
__device__ double ls_density(rcx c) { return c.re; }

// Model expands the three diagonal families into 1, 4 and 2 density
// products. Regroup each interaction in C order. Hund already has -J.
template <class T>
__device__ double ls_diagonal(const int* x, int ns, const int* ops, const T* coeff,
    int intra, int inter, int nd, const int* op, const int* next=nullptr) {
  double d=0.;
  int j=0;
  for (;j<intra;++j) {
    int i=ops[7*(size_t)j];
    d+=ls_density(coeff[j])*ls_occupation(x,ns,i,0,op,next)*ls_occupation(x,ns,i,1,op,next);
  }
  for (;j<nd;) {
    const int* term=ops+7*(size_t)j;
    int a=ls_occupation(x,ns,term[0],0,op,next), b=ls_occupation(x,ns,term[0],1,op,next);
    int c=ls_occupation(x,ns,term[3],0,op,next), e=ls_occupation(x,ns,term[3],1,op,next);
    if (j<intra+4*inter) {
      d+=ls_density(coeff[j])*(a+b)*(c+e);
      j+=4;
    } else {
      d+=ls_density(coeff[j])*(a*c+b*e);
      j+=2;
    }
  }
  return d;
}

// Lane w owns a column of two powers, or three for the second step.
extern "C" __global__ void ls_begin(double* powers, const double* values, const double* coeff,
    const int* ops, const int* occ, int ns, int intra, int inter, int nd, int nt,
    int stride, int walkers, int power_count, const int* error, const double* mask) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error || (mask && !mask[w])) return;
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
    // The onsite shortcut assumes a shared spin and bare site indices.
    // An FSZ down-spin endpoint (including a local flip) needs both spins.
    if (hop[6]==2 || (to!=from && (nd!=intra || to>=ns || from>=ns))) {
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
  powers[(size_t)w*power_count]=h1;
  powers[(size_t)w*power_count+1]=h2;
}

// Complex powers use the interleaved layout of opt_energy_terms_c.
// D H and T D both retain the transfer phase. No conjugation occurs
// until the moment products. A spin flip can change both occupations.
extern "C" __global__ void ls_begin_c(rcx* powers, const rcx* values, const rcx* coeff,
    const int* ops, const int* occ, int ns, int intra, int inter, int nd, int nt,
    int stride, int walkers, int power_count, const int* error, const double* mask) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error || (mask && !mask[w])) return;
  const rcx* v=values+(size_t)w*stride;
  const int* x=occ+(size_t)w*2*ns;
  double d=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,nullptr);
  rcx h1=rc(d,0.);
  for (int a=nd;a<nd+nt;++a) h1=rc_add(h1,rc_mul(coeff[a],v[a]));
  rcx h2=rc_scale(h1,d);
  for (int a=nd;a<nd+nt;++a) {
    double moved=ls_diagonal(x,ns,ops,coeff,intra,inter,nd,ops+7*(size_t)a);
    h2=rc_add(h2,rc_mul(coeff[a],rc_scale(v[a],moved)));
  }
  powers[(size_t)w*power_count]=h1;
  powers[(size_t)w*power_count+1]=h2;
}

// C calHCA/calHCACA project the right operator before H acts. Testing the
// final product alone would allow H to undo a forbidden move. The input is
// already in the sector, so only the touched sites need checking. A legal
// intermediate node with zero overlap must still contribute to the product.
__device__ bool ls_allowed(const int* x, int ns, int path, const int* op) {
  for (int a=0;a<3*op[6];a+=3) {
    for (int b=0;b<2;++b) {
      int r=op[a+b];
      if (!opt_sector_site(path,ls_occupation(x,ns,r,0,op),ls_occupation(x,ns,r,1,op)))
        return false;
    }
  }
  return true;
}

extern "C" __global__ void ls_add(double* powers, const double* pairs, const double* coeff,
    const int* ops, const int* occ, int ns, int path, int nd, int nt, int first, int count,
    int walkers, int power_count, const int* error, const double* mask) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error || (mask && !mask[w])) return;
  double sum=powers[(size_t)w*power_count+1];
  bool allowed=true;
  for (int i=0;i<count;++i) {
    int t=first+i;
    // A tile may begin partway through a row of left operators.
    if (path && (!i || t%nt==0))
      allowed=ls_allowed(occ+(size_t)w*2*ns,ns,path,ops+7*(size_t)(nd+t/nt));
    if (!allowed) continue;
    sum+=coeff[t/nt]*(coeff[t%nt]*pairs[(size_t)w*count+i]);
  }
  powers[(size_t)w*power_count+1]=sum;
}

// The intermediate sector restriction also applies to complex normal orbitals.
extern "C" __global__ void ls_add_c(rcx* powers, const rcx* pairs, const rcx* coeff,
    const int* ops, const int* occ, int ns, int path, int nd, int nt, int first, int count,
    int walkers, int power_count, const int* error, const double* mask) {
  int w=blockIdx.x*blockDim.x+threadIdx.x;
  if (w>=walkers || *error || (mask && !mask[w])) return;
  rcx sum=powers[(size_t)w*power_count+1];
  bool allowed=true;
  for (int i=0;i<count;++i) {
    int t=first+i;
    if (path && (!i || t%nt==0))
      allowed=ls_allowed(occ+(size_t)w*2*ns,ns,path,ops+7*(size_t)(nd+t/nt));
    if (!allowed) continue;
    sum=rc_add(sum,rc_mul(coeff[t/nt],rc_mul(coeff[t%nt],pairs[(size_t)w*count+i])));
  }
  powers[(size_t)w*power_count+1]=sum;
}

// In QQQQ order j=10 holds H² and j=3 holds H times H. Store the block
// anchors in C support order (M02, M11), matching ls_weighted_rows.
extern "C" __global__ void ls_accumulate(double* out, const double* powers, int walkers,
    int window, int steps, int* error, const double* weights, int complex_mode,
    int window_walkers, int first_walker) {
  int j=threadIdx.x;
  if (*error) return;
  double sum=window?out[j]:0;
  long long n=(long long)steps*window_walkers;
  int blocks=n>=128?16:(int)(n/8);
  if (!weights && !window) {
    out[16+2*j]=0; out[17+2*j]=0;
    if (complex_mode) {
      if (!j) out[48]=0.;
      out[49+j]=0.;
    }
  }
  __syncthreads();
  for (int w=0;w<walkers;++w) {
    double weight=weights?weights[w]:1.;
    if (weight==0.) continue;
    double term, im2=0.;
    if (complex_mode) {
      const rcx* h=reinterpret_cast<const rcx*>(powers)+2*(size_t)w;
      const rcx q[4]={rc(1.,0.),h[0],h[0],h[1]};
      // C prints Re QQQQ. Its support test needs the full complex M02.
      term=rc_mul(rc_scale(rc_conj(q[2*(j/8)+(j/2)%2]),weight),q[2*((j/4)%2)+j%2]).re;
      // M02 is H², while QQQQ[10] contains its conjugate.
      im2=q[3].im;
      if (!weights && j==10) out[48]+=im2;
    } else {
      double h1=powers[2*(size_t)w], h2=powers[2*(size_t)w+1];
      if (weights && !isfinite(h2)) continue;
      double q[4]={1,h1,h1,h2};
      term=weight*q[2*(j/8)+(j/2)%2]*q[2*((j/4)%2)+j%2];
    }
    sum+=term;
    if (!weights && blocks>=4 && (j==3 || j==10)) {
      long long sample=(long long)window*window_walkers+first_walker+w;
      int b=(int)((sample*blocks)/n);
      out[16+2*b+(j==3)]+=term;
      if (complex_mode && j==10) out[49+b]+=im2;
    }
  }
  if (!isfinite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
  out[j]=sum;
}
