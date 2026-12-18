// Map a global prefix of window-major rows to this contiguous walker shard.
__device__ size_t ls_local_prefix(size_t end, size_t width, size_t first, size_t walkers) {
  const size_t tail=end%width;
  const size_t part=tail<=first ? 0 : tail-first;
  return (end/width)*walkers+(part<walkers ? part : walkers);
}

// mVMC 1.5.0 physcal_lanczos2.c. Each sum has a single writer per
// device. Center all shards about the same energy before forming products.
__device__ void ls_center_second(double* out, rcx* rows, size_t walkers,
    size_t width, size_t first, int steps, int complex_mode, int* error) {
  const int tid=threadIdx.x;
  __shared__ double transform[4][4];
  const size_t n=walkers*steps, total=width*steps;
  const double inv=1./(double)total;
  if (!tid) {
    const double energy=width==walkers ? out[0] : out[0]+out[1];
    const double shift=energy*inv;
    out[0]=shift;
    // BuildShiftTransform. The coefficient of H^j in (H-shift)^k is
    // binom(k,j) times the (k-j)-th power of minus the global mean.
    for (int k=0;k<4;++k) {
      for (int j=0;j<=k;++j) {
        const double binomial=(j==0 || j==k) ? 1. : (double)k;
        transform[k][j]=binomial*pow(-shift,(double)(k-j));
      }
    }
  }

  // Raw anchors precede centering. Group zero covers all rows. Group b+1
  // contains precisely the ordinals with floor(i*blocks/total)==b.
  if (tid>=1 && tid<=17*4) {
    const int group=(tid-1)/4, anchor=(tid-1)%4;
    const size_t blocks=total>=128 ? 16 : total/8;
    size_t begin=0,end=n;
    if (group) {
      if ((size_t)group<=blocks) {
        begin=ls_local_prefix(((group-1)*total+blocks-1)/blocks,width,first,walkers);
        end=ls_local_prefix((group*total+blocks-1)/blocks,width,first,walkers);
      } else end=0;
    }
    rcx sum=rc(0.,0.);
    for (size_t i=begin;i<end;++i) {
      const rcx* row=rows+3*i;
      // M02, M11, M03, M12. Only the left power is conjugated.
      const rcx value=anchor==0 ? row[1] : anchor==2 ? row[2] :
          rc_mul(rc_conj(row[0]),row[anchor==1 ? 0 : 1]);
      sum=rc_add(sum,value);
    }
    if (!rc_finite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
    out[33+2*(tid-1)]=sum.re;
    out[34+2*(tid-1)]=sum.im;
  }
  __syncthreads();

  // TransformLocalPower uses explicit FMA in increasing j order. Shift
  // each row before forming products to avoid subtracting large raw moments.
  for (size_t i=tid;i<n;i+=blockDim.x) {
    rcx* row=rows+3*i;
    const rcx h[4]={rc(1.,0.),row[0],row[1],row[2]};
    for (int k=1;k<=3;++k) {
      rcx z=rc(0.,0.);
      for (int j=0;j<=k;++j) {
        z.re=fma(transform[k][j],h[j].re,z.re);
        if (complex_mode) z.im=fma(transform[k][j],h[j].im,z.im);
      }
      if (!rc_finite(z)) atomicCAS(error,0,RESIDENT_ENERGY);
      row[k-1]=z;
    }
  }
  __syncthreads();

  // Column-major 4x4 Gram matrix, matching lanczos::second::moments.
  if (tid<16) {
    const int a=tid%4,b=tid/4;
    rcx sum=rc(0.,0.);
    for (size_t i=0;i<n;++i) {
      const rcx* row=rows+3*i;
      const rcx left=a ? row[a-1] : rc(1.,0.);
      const rcx right=b ? row[b-1] : rc(1.,0.);
      sum=rc_add(sum,rc_mul(rc_conj(left),right));
    }
    if (!rc_finite(sum)) atomicCAS(error,0,RESIDENT_ENERGY);
    out[1+2*tid]=sum.re*inv;
    out[2+2*tid]=sum.im*inv;
  }
}

extern "C" __global__ void ls_second_moments(double* out, rcx* rows,
    const double* powers, int walkers, int window, int steps, int complex_mode, int* error,
    int split, int rank) {
  const int tid=threadIdx.x;
  __shared__ int status;
  if (!tid) status=*error;
  __syncthreads();
  if (status) return;

  // Store only the three nonconstant powers. Complete each sample before
  // moving on to the next window. No host download of the sample table.
  const size_t n=(size_t)walkers*steps;
  for (size_t w=tid;w<(size_t)walkers;w+=blockDim.x) {
    rcx* row=rows+3*((size_t)window*walkers+w);
    for (int k=0;k<3;++k) {
      const size_t j=(size_t)k*walkers+w;
      row[k]=complex_mode ? reinterpret_cast<const rcx*>(powers)[j] : rc(powers[j],0.);
      if (!rc_finite(row[k])) atomicCAS(error,0,RESIDENT_ENERGY);
    }
  }
  if (window+1!=steps) return;
  __syncthreads();

  if (!tid) {
    double energy=0.;
    for (size_t i=0;i<n;++i) energy+=rows[3*i].re;
    // The zeroed output doubles as a two-scalar exchange buffer until
    // the shift is known. The Gram matrix overwrites slot 1 afterwards.
    out[rank]=energy;
  }
  if (!split) ls_center_second(out,rows,walkers,walkers,0,steps,complex_mode,error);
}

extern "C" __global__ void ls_split_second(double* out, rcx* rows, int walkers,
    int width, int first, int steps, int complex_mode, int* error) {
  __shared__ int status;
  if (!threadIdx.x) status=*error;
  __syncthreads();
  if (!status) ls_center_second(out,rows,walkers,width,first,steps,complex_mode,error);
}
