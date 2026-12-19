// Complex normal-orbital resident Opt/PhysCal kernels (#678, #572 milestone 6).
//
// C's complex normal path: UpdateSlaterElm_fcmp (slater.c), CalculateIP_fcmp
// (qp.c), CalculateHamiltonian/CalculateGreenFunc (calham.c, calgrn.c) with
// complex coefficients, SlaterElmDiff_fcmp (slater.c) and the complex
// direct or iterative SR (stcopt.c, stcopt_cg_impl.c) with 2*NPara real parameters.
// Parameters are interleaved (re, im). Projection factors use the real
// parts (C LogProjVal/LogProjRatio: creal(Proj)); `proj` is the real
// projection copy the sampler also reads.
//
// SR layout. C's real S/g are, for real parameter slots i, j in 0..2*NPara,
//   S_ij = Re<O_i^* O_j> - Re<O_i> Re<O_j>,  g_i = -2 dt (Re<e O_i> - Re<e> Re<O_i>),
// where slot 2k is d/dRe p_k (O_k) and slot 2k+1 is d/dIm p_k (i O_k; C
// writes 0 for projection parameters). With D = [Re O; Im O], the
// 2W x 2NPara stacked real derivative matrix (walker rows, then imaginary
// rows), Re<O_i^* O_j> = (D^T D)_ij / W, Re<O_i> is the mean of the first W
// rows, and Re<e O_i> = (D^T E)_i / W with E = [Re e; -Im e]. The real direct-SR
// kernels therefore solve the complex system unchanged on D, E and 2*NPara.

extern "C" __global__ void opt_slater_c(rcx* slater, const rcx* params, const int* pa,
    const int* pb, const int* sa, const int* sb, const double* cs, const double* cc,
    const double* ss, int ns, int nq) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= ns * ns * nq) return;
  int q = k / (ns * ns), r = k % ns, c = (k / ns) % ns, n2 = 2 * ns;
  const rcx a = rc_scale(params[pa[k]], (double)sa[k]);
  const rcx b = rc_scale(params[pb[k]], (double)sb[k]);
  const rcx d = rc_sub(a, b);
  rcx* s = slater + (size_t)q * n2 * n2;
  s[r + c * n2] = rc_neg(rc_scale(d, cs[q]));
  s[r + (c + ns) * n2] = rc_add(rc_scale(a, cc[q]), rc_scale(b, ss[q]));
  s[r + ns + c * n2] = rc_sub(rc_neg(rc_scale(a, ss[q])), rc_scale(b, cc[q]));
  s[r + ns + (c + ns) * n2] = rc_scale(d, cs[q]);
}

// C UpdateSlaterElm_fsz with complex parameters (#714 (c)): every entry of the
// 2ns x 2ns plane, S = F[a] s_a - F[b] s_b (opt_slater_f).
extern "C" __global__ void opt_slater_f_c(rcx* slater, const rcx* params, const int* pa,
    const int* pb, const int* sa, const int* sb, int ns, int nq) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= 4 * ns * ns * nq) return;
  slater[k] = rc_sub(rc_scale(params[pa[k]], (double)sa[k]),
                     rc_scale(params[pb[k]], (double)sb[k]));
}

// opt_initial_commit with complex tables and weights.
extern "C" __global__ void opt_initial_commit_c(int* pending, const int* candidate,
    const int* status, const rcx* out, const rcx* newpf, const rcx* weights, const double* logs,
    rcx* inv, rcx* pf, double* logip, int* aw, int* remaining, int n, int nq, double /* guide_scale */) {
  int w = blockIdx.x;
  if (!pending[w]) return;
  __shared__ int good;
  __shared__ rcx ip;
  if (!threadIdx.x) {
    good = candidate[w] && isfinite(logs[w]);
    ip = rc(0.0, 0.0);
    for (int q = 0; q < nq; ++q) {
      const rcx p = newpf[w * nq + q];
      good &= status[w * nq + q] == 0 && rc_finite(p) && !rc_zero(p);
      ip = rc_add(ip, rc_mul(weights[q], p));
    }
    good &= rc_finite(ip) && !rc_zero(ip);
    if (!good) atomicAdd(remaining, 1);
  }
  __syncthreads();
  if (!good) return;
  size_t base = (size_t)w * nq * n * n;
  for (size_t k = threadIdx.x; k < (size_t)nq * n * n; k += blockDim.x)
    inv[base + k] = rc_neg(out[base + k]);
  for (int q = threadIdx.x; q < nq; q += blockDim.x) pf[w * nq + q] = newpf[w * nq + q];
  if (!threadIdx.x) {
    logip[w] = log(rc_abs(ip) + 1e-100);
    aw[w] = 0;
    pending[w] = 0;
  }
}

// Complex overlap ip = sum_q QPFullWeight[q] PfM[q] (C CalculateIP_fcmp)
// into overlaps[w] after opt_counts.
extern "C" __global__ void opt_overlaps_c(rcx* overlaps, const rcx* pf, const rcx* weights,
    int nq, int batch) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= batch) return;
  rcx ip = rc(0.0, 0.0);
  for (int q = 0; q < nq; ++q) ip = rc_add(ip, rc_mul(weights[q], pf[(size_t)w * nq + q]));
  overlaps[w] = ip;
}

// Stacked SR derivatives D (see the header): row w holds Re O, row
// samples + w holds Im O, columns 2p (d/dRe p) and 2p+1 (d/dIm p).
// Projection: O = count (real) in column 2p and 0 in column 2p+1 (C vmccal.c).
// Slater: C SlaterElmDiff_fcmp O_k = sum_q W_q sum_{(i,j)} coeff Pf_q dPf/Pf / ip,
// with the cofactor Pf_q invM[j][i] (an invalid plane stores its exact minor),
// and column 2k+1 = i O_k.
extern "C" __global__ void opt_derivatives_c(double* D, const int* counts, const int* lookup,
    const int* columns, const int* xyz, const double* coeff, const rcx* inv, const rcx* pf,
    const rcx* weights, const rcx* overlaps, int np, int nproj, int ns, int ne, int nq,
    int batch, int* error, const int* valid, const int* bf_data, const rcx* bf_params,
    const int* cfg, const int* occ, int fsz, const double* sample_weights,
    const rcx* opt_trans_fix, int nopt, int samples, int nrbm, int real_input) {
  int lane = threadIdx.x % 32;
  unsigned int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (index >= np * batch || *error) return;
  int w = index % batch, p = index / batch, n = 2 * ne;
  if (sample_weights && sample_weights[w] == 0.0) return;
  const size_t width = 2 * (size_t)np;
  double* re = D + (size_t)w * width + 2 * p;
  double* im = D + ((size_t)samples + w) * width + 2 * p;
  if (p < nproj) {
    if (!lane) {
      re[0] = counts[w * nproj + p];
      im[0] = 0.0;
      re[1] = 0.0;
      im[1] = 0.0;
    }
    return;
  }
  if (p < nproj + nrbm) return; // Written by opt_rbm_diff.
  rcx sum = rc(0.0, 0.0);
  const bool sector = p >= np - nopt;
  if (sector) {
    // C calculateOptTransDiff sums the fixed weights of this sector in
    // plane order, without conjugation or its variational coefficient.
    if (!lane) {
      const int nfix = nq / nopt;
      const rcx* block = pf + (size_t)w * nq + (p - (np - nopt)) * nfix;
      for (int j = 0; j < nfix; ++j)
        sum = rc_add(sum, rc_mul(opt_trans_fix[j], block[j]));
    }
  } else if (bf_data) {
    const ResidentBackflow bf{bf_data, bf_params, ns, fsz != 0};
    const int* e = cfg + (size_t)w * n;
    const int* o = occ + (size_t)w * 2 * ns;
    const int split = fsz ? n : ne;
    for (int q = 0; q < nq; ++q) {
      for (int k = lane; k < n * n; k += 32) {
        int i = k % n, j = k / n;
        if (i >= j) continue;
        rcx d = bf.upper(o, nullptr, n, q, e[i] + (i >= split ? ns : 0),
                        e[j] + (j >= split ? ns : 0), p);
        rcx stored = inv[((size_t)w * nq + q) * n * n + k];
        rcx cofactor = valid[w * nq + q] ? rc_mul(pf[w * nq + q], stored) : stored;
        sum = rc_add(sum, rc_mul(rc_mul(weights[q], cofactor), d));
      }
    }
  } else for (int k = columns[p] + lane; k < columns[p + 1]; k += 32) {
    size_t coordinate = (size_t)3 * k;
    int i = lookup[w * 2 * ns + xyz[coordinate + 1]], j = lookup[w * 2 * ns + xyz[coordinate]],
        q = xyz[coordinate + 2];
    if (i >= 0 && i < j) {
      const rcx stored = inv[((size_t)w * nq + q) * n * n + j * n + i];
      const rcx cofactor = valid[w * nq + q] ? rc_mul(pf[w * nq + q], stored) : stored;
      sum = rc_add(sum, rc_scale(rc_mul(weights[q], cofactor), coeff[k]));
    }
  }
  sum = rc_warp_sum(sum);
  if (!lane) {
    const rcx o = rc_div(bf_data || sector ? sum : rc_neg(sum), overlaps[w]);
    re[0] = o.re;
    // BackFlow stores complex pairs even for C's real solver. Padding
    // must not introduce fictitious variances in the global diagonal cut.
    const bool fixed_imag = real_input || (bf_data && p == bf_data[0]);
    im[0] = real_input ? 0.0 : o.im;
    re[1] = fixed_imag ? 0.0 : -o.im;
    im[1] = fixed_imag ? 0.0 : o.re;
    if (!rc_finite(o)) atomicCAS(error, 0, RESIDENT_DERIVATIVES);
  }
}

// C locgrn.c applies the right hop before the left, then takes one RBM
// ratio for the completed operator. GreenFuncN rebuilds the moved hidden
// fields from the final occupation, including for repeated site indices.
__device__ rcx opt_rbm_log_ratio_c(const int* op, const int* payload, const int* rs,
    int n, int ns, const int* rbm, const rcx* wt, const rcx* theta, int nh, int lane) {
  rcx z = rc(0, 0);
  if (op[6] < 0) {
    const int* pairs = payload + op[0];
    const NBodyOcc after{rs, ns, n};
    for (int k = -op[6] - 1 - lane; k >= 0; k -= 32) {
      const int a = pairs[2*k+1] % ns, b = pairs[2*k] % ns, s = pairs[2*k] / ns;
      z = rc_add(z, resident_rbm_phys_delta(rbm, wt, ns, &a, &b, &s, 1));
    }
    for (int h = lane; h < nh; h += 32) {
      const rcx moved = resident_rbm_make(rbm, wt, after, ns, nh, h);
      z = rc_add(z, resident_rbm_log_cosh_ratio(moved, theta[h]));
    }
  } else {
    int ri[2], rj[2], spin[2];
    const int hops = opt_rbm_hops(op, ri, rj, spin);
    z = resident_rbm_hidden_delta(rbm, wt, theta, ns, nh, ri, rj, spin, hops, lane, 32);
    if (!lane) z = rc_add(z, resident_rbm_phys_delta(rbm, wt, ns, ri, rj, spin, hops));
  }
  return rc_warp_sum(z);
}

// C GreenFunc1/2/N conjugate the complete ratio, including the RBM phase.
__device__ rcx opt_green_c(rcx newip, rcx ip, double delta, const rcx* rbm_log) {
  if (!rbm_log) return rc_conj(rc_scale(rc_div(newip, ip), exp(delta)));
  rcx phase;
  sincos(rbm_log->im, &phase.im, &phase.re);
  const rcx proj = rc_scale(rc_scale(phase, exp(rbm_log->re)), exp(delta));
  return rc_conj(rc_div(rc_mul(proj, newip), ip));
}

// opt_energy_terms with complex tables.
extern "C" __global__ void opt_energy_terms_c(rcx* values, const int* ops, const int* cfg,
    const int* occ, const int* lookup, const rcx* overlaps, const int* gutz, const int* jast,
    const double* proj, const rcx* slater, const rcx* weights, const rcx* inv, const rcx* pf,
    int ns, int ne, int nq, int ng, int nj, int terms, int batch, const int* error,
    const int* valid, int fsz, int projected_path, const int* dh, int n2dh, int n4dh,
    const int* rbm, const rcx* rbmw, const rcx* theta, int nh, const double* sample_weights) {
  int lane = threadIdx.x % 32;
  unsigned int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (index >= terms * batch || *error) return;
  int t = index % terms, w = index / terms, n = 2 * ne, n2 = 2 * ns;
  if ((sample_weights && !sample_weights[w]) || !opt_all_valid(valid, w, nq)) return;
  const int* op = ops + (size_t)7 * t;
  if (op[6]<0) return;
  const int* map = lookup + w * n2;
  const int* e = cfg + w * n;
  // Complex FSZ walkers (#714 (c)) hold rs per slot and rs-encoded operators.
  const int split = fsz ? n : ne;
  int a, k, da, dk;
  int resolved = opt_resolve_any(op, map, e, ne, ns, fsz, a, k, da, dk, projected_path);
  if (resolved) {
    if (!lane) values[index] = rc(resolved > 0 ? 1.0 : 0.0, 0.0);
    return;
  }
  double delta = fsz ? opt_delta_rs(occ + w * n2, gutz, jast, proj, op, ns, ng, nj, lane, dh, n2dh, n4dh)
                     : opt_delta(occ + w * n2, gutz, jast, proj, op, ns, ng, nj, lane, dh, n2dh, n4dh, nullptr, nullptr, nullptr, 0);
  rcx newip = rc(0.0, 0.0);
  for (int q = 0; q < nq; ++q) {
    const rcx* S = slater + (size_t)q * n2 * n2;
    const rcx* M = inv + ((size_t)w * nq + q) * n * n;
    int ra = da + (a >= split ? ns : 0), rk = dk + (k >= split ? ns : 0);
    rcx ratio;
    if (k < 0) {
      ratio = opt_single_ratio(M + a * n, S + ra, e, n, split, ns, lane);
    } else {
      rcx pa = rc(0, 0), pb = rc(0, 0), qa = rc(0, 0), qb = rc(0, 0), bma = rc(0, 0);
      for (int i = lane; i < n; i += 32) {
        int ri = opt_site(e, i, a, k, da, dk) + (i >= split ? ns : 0);
        rcx av = S[ra + ri * n2], bv = S[rk + ri * n2], tmp = rc(0, 0);
        for (int j = 0; j < n; ++j) {
          int rj = opt_site(e, j, a, k, da, dk) + (j >= split ? ns : 0);
          tmp = rc_add(tmp, rc_mul(M[i * n + j], S[ra + rj * n2]));
        }
        bma = rc_add(bma, rc_mul(bv, tmp));
        pa = rc_add(pa, rc_mul(M[i * n + a], av));
        pb = rc_add(pb, rc_mul(M[i * n + k], av));
        qa = rc_add(qa, rc_mul(M[i * n + a], bv));
        qb = rc_add(qb, rc_mul(M[i * n + k], bv));
      }
      pa = rc_warp_sum(pa);
      pb = rc_warp_sum(pb);
      qa = rc_warp_sum(qa);
      qb = rc_warp_sum(qb);
      bma = rc_warp_sum(bma);
      ratio = rc_add(rc_add(rc_mul(M[a * n + k], S[rk + ra * n2]), rc_mul(M[a * n + k], bma)),
                     rc_sub(rc_mul(pa, qb), rc_mul(pb, qa)));
    }
    newip = rc_add(newip, rc_mul(weights[q], rc_mul(ratio, pf[w * nq + q])));
  }
  rcx rbm_log;
  if (rbm) rbm_log = opt_rbm_log_ratio_c(op, nullptr, nullptr, n, ns, rbm, rbmw,
                                          theta + (size_t)w * nh, nh, lane);
  if (!lane) values[index] = opt_green_c(newip, overlaps[w], delta, rbm ? &rbm_log : nullptr);
}

// opt_energy_fallback with complex full Pfaffians of the moved configuration.
// Dynamic shared memory: n ints (rounded to even), then 2n complex values.
extern "C" __global__ void opt_energy_fallback_c(rcx* values, const int* ops, const int* cfg,
    const int* occ, const int* lookup, const rcx* overlaps, const int* gutz, const int* jast,
    const double* proj, const rcx* slater, const rcx* weights, const int* valid, rcx* fac,
    int ns, int ne, int nq, int ng, int nj, int terms, int batch, const int* error, int fsz,
    const int* bf_data, const rcx* bf_params, int has_nbody, const double* sample_weights,
    int projected_path, const int* dh, int n2dh, int n4dh,
    const int* rbm, const rcx* rbmw, const rcx* theta, int nh) {
  int w = blockIdx.x, tid = threadIdx.x, n = 2 * ne, n2 = 2 * ns, split = fsz ? n : ne;
  if (w>=batch || *error || (sample_weights && sample_weights[w]==0.0)) return;
  const bool fast=!bf_data && opt_all_valid(valid,w,nq);
  if (fast && !has_nbody) return;
  extern __shared__ char fallback_mem[];
  int* rs = reinterpret_cast<int*>(fallback_mem);
  rcx* vec = reinterpret_cast<rcx*>(rs + ((n + 1) & ~1));
  __shared__ int s_resolved, s_a, s_k, s_da, s_dk;
  __shared__ double s_delta;
  __shared__ rcx s_ip;
  rcx* A = fac + (size_t)w * nq * n * n;
  const ResidentBackflow bf{bf_data, bf_params, ns, fsz != 0};
  const int* map = lookup + w * n2;
  const int* e = cfg + w * n;
  for (int t = 0; t < terms; ++t) {
    const int* op = ops + (size_t)7 * t;
    if (fast && op[6]>=0) continue;
    if (op[6]<0) {
      if (!tid) {
        s_ip=rc(0,0);
        s_resolved=opt_nbody(op,ops+7*(size_t)terms,rs,e,n,split,occ+w*n2,
            ns,ng,nj,gutz,jast,proj,s_delta,projected_path,dh,n2dh,n4dh) ? 0 : -1;
      }
      __syncthreads();
      if (s_resolved) {
        if (!tid) values[(size_t)w*terms+t]=rc(0,0);
        __syncthreads();
        continue;
      }
    } else {
      if (!tid) {
        int a, k, da, dk;
        s_resolved = opt_resolve_any(op, map, e, ne, ns, fsz, a, k, da, dk, projected_path);
        s_a = a;
        s_k = k;
        s_da = da;
        s_dk = dk;
        s_ip = rc(0.0, 0.0);
      }
      __syncthreads();
      const int resolved = s_resolved;
      if (resolved) {
        if (!tid) values[(size_t)w * terms + t] = rc(resolved > 0 ? 1.0 : 0.0, 0.0);
        __syncthreads();
        continue;
      }
      if (tid < 32) {
        double d = fsz ? opt_delta_rs(occ + w * n2, gutz, jast, proj, op, ns, ng, nj, tid, dh, n2dh, n4dh)
                       : opt_delta(occ + w * n2, gutz, jast, proj, op, ns, ng, nj, tid, dh, n2dh, n4dh, nullptr, nullptr, nullptr, 0);
        if (!tid) s_delta = d;
      }
      for (int i = tid; i < n; i += blockDim.x)
        rs[i] = opt_site(e, i, s_a, s_k, s_da, s_dk) + (i >= split ? ns : 0);
      __syncthreads();
    }
    for (int q = 0; q < nq; ++q) {
      if (bf_data) bf.gather(A, nullptr, rs, n, -1, -1, q);
      else rc_gather(A, rs, n, -1, -1, slater, q, n2);
      const rcx p = rc_block_pfaffian(A, n, vec, vec + n);
      if (!tid) s_ip = rc_add(s_ip, rc_mul(weights[q], p));
    }
    rcx rbm_log;
    if (rbm && tid < 32)
      rbm_log = opt_rbm_log_ratio_c(op, ops + 7*(size_t)terms, rs, n, ns, rbm, rbmw,
                                    theta + (size_t)w * nh, nh, tid);
    if (!tid) values[(size_t)w * terms + t] =
        opt_green_c(s_ip, overlaps[w], s_delta, rbm ? &rbm_log : nullptr);
    __syncthreads();
  }
}

// opt_cofactors with complex minors: dPf(A)/dA(i,j) = (-1)^(i+j+1) Pf(minor).
extern "C" __global__ void opt_cofactors_c(rcx* inv, const int* valid, const int* cfg,
    const rcx* slater, rcx* fac, int ns, int ne, int nq, int batch, const int* error, int split) {
  int plane = blockIdx.x, w = plane / nq, q = plane % nq, n = 2 * ne, n2 = 2 * ns;
  if (w >= batch || *error || valid[plane]) return;
  extern __shared__ char cofactor_mem[];
  int* rs = reinterpret_cast<int*>(cofactor_mem);
  rcx* vec = reinterpret_cast<rcx*>(rs + ((n + 1) & ~1));
  for (int i = threadIdx.x; i < n; i += blockDim.x) rs[i] = cfg[w * n + i] + (i >= split ? ns : 0);
  __syncthreads();
  rcx* A = fac + (size_t)plane * n * n;
  rcx* C = inv + (size_t)plane * n * n;
  for (int j = 1; j < n; ++j)
    for (int i = 0; i < j; ++i) {
      const int m = rc_gather(A, rs, n, i, j, slater, q, n2);
      const rcx p = m ? rc_block_pfaffian(A, m, vec, vec + m) : rc(1.0, 0.0);
      if (!threadIdx.x) C[j * n + i] = ((i + j + 1) & 1) ? rc_neg(p) : p;
      __syncthreads();
    }
}

// Complex local energy e = sum_t coefficient_t value_t (C calham.c), stored
// as the SR vector E = [Re e; -Im e] of length 2*samples.
extern "C" __global__ void opt_energy_c(double* energies, const rcx* values,
    const rcx* coefficients, int terms, int batch, int* error, double* sample_weights, int samples) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= batch || *error || (sample_weights && sample_weights[w] == 0.0)) return;
  rcx e = rc(0.0, 0.0);
  for (int t = 0; t < terms; ++t)
    e = rc_add(e, rc_mul(coefficients[t], values[(size_t)w * terms + t]));
  energies[w] = e.re;
  energies[samples + w] = -e.im;
  if (sample_weights && !isfinite(e.re+e.im)) sample_weights[w]=0.;
  else if (!rc_finite(e)) atomicCAS(error, 0, RESIDENT_ENERGY);
}

// Both devices consume the same post-gauge parameters. The sampler uses
// real projection fields and complex products for the signed QP weights.
__device__ inline void opt_tables_c(const double* params, double* projection,
    int np, int nproj, rcx* weights, const rcx* fix, int nq, int nopt) {
  if (nopt) {
    const rcx* opt = reinterpret_cast<const rcx*>(params) + (np - nopt);
    const int nfix = nq / nopt;
    for (int i = 0; i < nopt; ++i)
      for (int j = 0; j < nfix; ++j)
        weights[i * nfix + j] = rc_mul(opt[i], fix[j]);
  }
  for (int p = 0; p < nproj; ++p) projection[p] = params[2 * p];
}

extern "C" __global__ void opt_peer_tables_c(const double* params, double* projection,
    int np, int nproj, rcx* weights, const rcx* fix, int nq, int nopt, const int* error) {
  if (!threadIdx.x && !blockIdx.x && !*error)
    opt_tables_c(params, projection, np, nproj, weights, fix, nq, nopt);
}

// C SyncModifiedParameter for complex parameters (parameter.c:134-176),
// as the Rust C-order sync: shiftGJ subtracts the mean real Gutzwiller and
// Jastrow part from the real parts; Slater is scaled by D_AmpMax / max|z|
// (cabs). The real projection parts refresh the sampler copy.
extern "C" __global__ void opt_gauge_c(double* params, double* projection, int np, int ng,
    int nj, int nproj, int shift, const int* error, int slater_offset,
    rcx* weights, const rcx* opt_trans_fix, int nq, int nopt,
    int n2, int n4, int shift2, int shift4, rcx* rbmw, int nrbm) {
  if (threadIdx.x || blockIdx.x || *error) return;
  // The Slater offset includes BackFlow, so only copy the explicit RBM block.
  for (int p = 0; p < nrbm; ++p)
    rbmw[p] = reinterpret_cast<const rcx*>(params)[nproj + p];
  const int slater_end = np - nopt;
  // nj counts charge Jastrow parameters only. Spin Jastrow precedes DH.
  opt_shift_dh<2>(params, ng, nproj - 6*n2 - 10*n4, n2, n4, shift2, shift4);
  const int gj = ng + nj;
  if (shift) {
    double average = 0;
    for (int p = 0; p < gj; ++p) average = __dadd_rn(average, params[2 * p]);
    average /= gj;
    for (int p = 0; p < gj; ++p) params[2 * p] = __dsub_rn(params[2 * p], average);
  }
  double largest = 0;
  for (int p = slater_offset; p < slater_end; ++p) {
    const double a = hypot(params[2 * p], params[2 * p + 1]);
    if (a > largest) largest = a;
  }
  if (largest > 0) {
    const double ratio = opt_gauge_scale<2>(
        params + 2 * slater_offset, slater_end - slater_offset, largest, 4.0);
    for (int p = slater_offset; p < slater_end; ++p) {
      params[2 * p] = __dmul_rn(params[2 * p], ratio);
      params[2 * p + 1] = __dmul_rn(params[2 * p + 1], ratio);
    }
  }
  if (nopt) {
    // C SyncModifiedParameter normalizes OptTrans independently of Slater.
    rcx* opt = reinterpret_cast<rcx*>(params) + slater_end;
    double amplitude = 0.0;
    for (int i = 0; i < nopt; ++i)
      amplitude = fmax(amplitude, hypot(opt[i].re, opt[i].im));
    const double scale = opt_gauge_scale<2>(params + 2 * slater_end, nopt, amplitude, 1.0);
    for (int i = 0; i < nopt; ++i)
      opt[i] = rc_scale(opt[i], scale);
  }
  opt_tables_c(params, projection, np, nproj, weights, opt_trans_fix, nq, nopt);
}
