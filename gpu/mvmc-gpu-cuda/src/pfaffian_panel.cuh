// Panelized Parlett-Reid Pfaffian, following the delayed rank-two update
// organization of tensor4all/faer (Wimmer Algorithm 923). A CUDA block owns
// one matrix. Eliminated columns hold panel factors, so caller scratch and
// host/device transfers do not grow. This is a device implementation, not a
// call to faer's CPU-only API.
#ifndef MVMC_PFAFFIAN_PANEL
#define MVMC_PFAFFIAN_PANEL

template <typename Ops, bool Factor = false>
__device__ typename Ops::T resident_panel_pfaffian(
    typename Ops::T* A, int n, typename Ops::T* tau, typename Ops::T* u,
    typename Ops::T* lower = nullptr, typename Ops::T* diagonal = nullptr,
    int* permutation = nullptr, int* factor_status = nullptr) {
  typedef typename Ops::T T;
  __shared__ T product;
  const int tid = threadIdx.x, nt = blockDim.x;
  if (tid == 0) product = Ops::one();
  if (Factor) {
    if (tid == 0) *factor_status = 0;
    for (int i=tid;i<n;i+=nt) permutation[i]=i;
    for (int i=tid;i<n*n;i+=nt) lower[i] = i%n==i/n ? Ops::one() : Ops::zero();
  }
  __syncthreads();
  if (n & 1) return Ops::zero();
  const int panel = 8;
  for (int start = 0; start < n; start += panel) {
    const int end = min(start + panel, n);
    for (int k = start; k + 1 < end; k += 2) {
      // Materialize only this pivot column, with pending panel corrections.
      for (int r = k + 1 + tid; r < n; r += nt) {
        T value = A[r + (size_t)k * n];
        for (int p = start; p < k; p += 2) {
          value = Ops::add(value, Ops::sub(
              Ops::mul(A[r + (size_t)p*n], A[k + (size_t)(p+1)*n]),
              Ops::mul(A[r + (size_t)(p+1)*n], A[k + (size_t)p*n])));
        }
        tau[r] = value;
      }
      __syncthreads();
      const int kp = Ops::argmax(tau, k + 1, n);
      if (kp < 0) {
        if (tid == 0) product = kp == -1 ? Ops::zero() : Ops::nan();
        if (Factor && tid == 0) *factor_status = kp == -1 ? 1 : -1;
        __syncthreads();
        const T value = product;
        __syncthreads();
        return value;
      }
      // Store the current pivot column before its congruence permutation.
      for (int r = k + 1 + tid; r < n; r += nt) A[r + (size_t)k*n] = tau[r];
      __syncthreads();
      if (kp != k + 1) {
        for (int c = tid; c < n; c += nt) {
          const T x = A[k + 1 + (size_t)c*n];
          A[k + 1 + (size_t)c*n] = A[kp + (size_t)c*n];
          A[kp + (size_t)c*n] = x;
        }
        if (Factor) {
          for (int c=tid;c<k;c+=nt) {
            const T x=lower[k+1+(size_t)c*n];
            lower[k+1+(size_t)c*n]=lower[kp+(size_t)c*n];
            lower[kp+(size_t)c*n]=x;
          }
          if (tid==0) { const int p=permutation[k+1]; permutation[k+1]=permutation[kp]; permutation[kp]=p; }
        }
        __syncthreads();
        for (int r = tid; r < n; r += nt) {
          const T x = A[r + (size_t)(k+1)*n];
          A[r + (size_t)(k+1)*n] = A[r + (size_t)kp*n];
          A[r + (size_t)kp*n] = x;
        }
        if (tid == 0) product = Ops::neg(product);
        __syncthreads();
      }
      const T d = A[k + 1 + (size_t)k*n];
      if (tid == 0) product = Ops::mul(product, Ops::neg(d));
      if (Factor && tid==0) diagonal[k/2]=d;
      for (int r = k + 2 + tid; r < n; r += nt) {
        T value = A[r + (size_t)(k+1)*n];
        for (int p = start; p < k; p += 2) {
          value = Ops::add(value, Ops::sub(
              Ops::mul(A[r + (size_t)p*n], A[k+1 + (size_t)(p+1)*n]),
              Ops::mul(A[r + (size_t)(p+1)*n], A[k+1 + (size_t)p*n])));
        }
        u[r] = value;
        tau[r] = Ops::div(A[r + (size_t)k*n], d);
        if (Factor) {
          lower[r+(size_t)k*n]=Ops::neg(Ops::div(value,d));
          lower[r+(size_t)(k+1)*n]=tau[r];
        }
      }
      __syncthreads();
      for (int r = k + 2 + tid; r < n; r += nt) {
        A[r + (size_t)k*n] = tau[r];
        A[r + (size_t)(k+1)*n] = u[r];
      }
      __syncthreads();
    }
    // Fuse every pending pair into one read/write of each trailing entry.
    // Only one triangle is evaluated; the other is its exact negative.
    const int width = n - end;
    for (int index = tid; index < width * width; index += nt) {
      const int r = end + index % width, c = end + index / width;
      if (r <= c) continue;
      T value = A[r + (size_t)c*n];
      for (int p = start; p < end; p += 2) {
        value = Ops::add(value, Ops::sub(
            Ops::mul(A[r + (size_t)p*n], A[c + (size_t)(p+1)*n]),
            Ops::mul(A[r + (size_t)(p+1)*n], A[c + (size_t)p*n])));
      }
      A[r + (size_t)c*n] = value;
      A[c + (size_t)r*n] = Ops::neg(value);
    }
    __syncthreads();
  }
  const T value = product;
  __syncthreads();
  return value;
}

// Consume the paired factors in OUT and diagonal. On success OUT holds
// the column-major inverse in original order. A is disposable scratch.
template <typename Ops>
__device__ bool resident_panel_inverse(typename Ops::T* A, typename Ops::T* OUT,
    typename Ops::T* diagonal, const int* permutation, int n) {
  typedef typename Ops::T T;
  const int tid=threadIdx.x, nt=blockDim.x;
  const size_t nn=(size_t)n*n;
  int bad_reciprocal=0;
  for (int i=tid;i<n/2;i+=nt) {
    diagonal[i]=Ops::div(Ops::one(),diagonal[i]);
    bad_reciprocal |= !Ops::finite(diagonal[i]);
  }
  // Removing products with structural zeros is valid for finite L. Preserve
  // the reference fallback when a factor is nonfinite: the old full dot
  // would encounter nonfinite*0 on its diagonal even if pf stayed finite.
  for (size_t i=tid;i<nn;i+=nt) bad_reciprocal |= !Ops::finite(OUT[i]);
  bad_reciprocal=__syncthreads_or(bad_reciprocal);
  if (bad_reciprocal) return false;
  // Reuse A for B=L^-1, row-major for coalesced accesses across columns.
  for (size_t i=tid;i<nn;i+=nt) A[i]=Ops::zero();
  __syncthreads();
  for (int row=0;row<n;++row) {
    for (int col=tid;col<=row;col+=nt) {
      T value=row==col ? Ops::one() : Ops::zero();
      // Skip complete warp-width runs of structural zeros, retaining a
      // common k across lanes for coalesced B loads and broadcast L loads.
      // Remaining terms stay in their original order, including publication.
      for (int k=col & ~31;k<row;++k)
        value=Ops::sub(value,Ops::mul(OUT[row+(size_t)k*n],A[col+(size_t)k*n]));
      A[col+(size_t)row*n]=value;
    }
    __syncthreads();
  }
  // B^T D^-1 B: only one triangle is evaluated. Pair products avoid
  // materializing D^-1 B and reuse the reciprocal diagonal.
  int bad=0;
  for (int j=tid;j<n;j+=nt) OUT[permutation[j]+(size_t)permutation[j]*n]=Ops::zero();
  for (size_t index=tid;index<nn;index+=nt) {
    const int row=index%n, col=index/n;
    if (row<=col) continue;
    T value=Ops::zero();
    for (int k=row & ~1;k<n;k+=2) {
      const T delta=Ops::sub(Ops::mul(A[row+(size_t)k*n],A[col+(size_t)(k+1)*n]),
                            Ops::mul(A[row+(size_t)(k+1)*n],A[col+(size_t)k*n]));
      value=Ops::add(value,Ops::mul(delta,diagonal[k/2]));
    }
    bad |= !Ops::finite(value);
    OUT[permutation[row]+(size_t)permutation[col]*n]=value;
    OUT[permutation[col]+(size_t)permutation[row]*n]=Ops::neg(value);
  }
  return !__syncthreads_or(bad);
}
#endif
