#ifndef SLT
#define SLT(tab, qp, row, col, n2) ((tab)[(row) + (n2) * ((col) + (size_t)(qp) * (n2))])
#endif

// Device-resident interval sampler (issue #547).
//
// One block advances one walker's configuration for a whole interval of ordinary
// hopping proposals on the device, with the candidate selection, the Gutzwiller/Jastrow
// projection delta and the Metropolis decision all on the device. This removes the
// per-hop host<->device round trip that dominates the production lock-step sampler
// (`k_propose`/`k_accept` driven once per hop from the host).
//
// The legacy entry retains `k_propose` / `k_accept`'s separate products and
// ordered sums. At n >= 128 the resident entry follows Julia GPU's FMA
// arithmetic and four queued rank-two updates with warp-reduced ratios. The
// supplied tape, projection delta and log-space decision contract are shared.
//
// Proposal contract: the tape is the Julia GPU sampler's device tape
// (MVMCOptimizers.jl/ext/cuda_sampling_update.jl:cached_sampling_kernel!), so a tape can be
// shared with `gpu_sample!(s; tape=...)` for parity. A device u32 tape of 5 words per step,
// laid out [word][walker][step] (word-fastest, then walker, then step), linear index
// 5*(w + W*step) + word:
//   w0 -> source electron slot index: mi = w0 % ne
//   w1 -> spin sector (top bit): spin = w1 >> 31
//   w2 -> hop: destination rank among the empty sites of that spin without a local spin
//         (the Julia `empty_destinations` proposal, the default for nsite >= 64);
//         exchange: opposite-spin partner slot, w2 % ne
//   w3 -> exchange threshold: exchange = w3/2^32 < exchange_fraction (Julia GPU
//         0 / 0.5 / 1 for NExUpdatePath 0 / 1 / 2, cuda_runners.jl:52-58)
//   w4 -> acceptance uniform: u = w4 / 2^32, accept when log(u) < logratio
//   Every step consumes exactly 5 words, valid or not, so the tape length is fixed and
//   decision independent.
//
// Local spins and exchanges follow cuda_sampling_update.jl:215-341 and exist only on
// the resident entry; the legacy entry is hopping-only without local spins. A hop
// from a local-spin site is invalid. An exchange swaps an electron with an
// opposite-spin partner when both sites are singly occupied. Without local spins its
// ratio and inverse update use the stored inverse (C CalculateNewPfMTwo2_real /
// UpdateMAllTwo_real, rank two per plane, #739); local-spin models keep the Julia
// GPU full-Pfaffian/refactor path, which also handles a walker with an invalid plane
// or a singular candidate plane.
// The projection counts (doublons, charges) are unchanged by an exchange.
//
// FSZ walkers (general orbitals, #714) extend the contract. A slot stores its
// rs = site + spin*nsite and carries its spin (C EleIdx/EleSpn):
//   w0 -> slot mi = w0 % n (any of the 2Ne electrons)
//   w1 -> 2Sz=-1 hop kind (top bit, C's genrand_real2() < 0.5 in
//         vmcmake_fsz.c): 0 hop to any empty non-local (site, spin)
//         (makeCandidate_hopping_fsz), 1 in-place conduction spin flip
//         (makeCandidate_LocalSpinFlip_conduction); unused for 2Sz >= 0,
//         whose hop keeps the slot's spin (makeCandidate_hopping_csz)
//   w2 -> hop: destination rank among those empty destinations;
//         exchange: partner slot w2 % n, valid when it has the opposite spin
//         and both sites are singly occupied (makeCandidate_exchange_fsz)
//   w3 -> update type, C getUpdateType with one uniform u3 = w3/2^32:
//         exchange if u3 < exchange_fraction, local spin flip if
//         u3 < exchange_fraction + flip_fraction, hop otherwise. A local spin
//         flip turns the slot's spin in place and is valid on a local-spin
//         site (makeCandidate_LocalSpinFlip_localspin).
//   w4 -> as above.
// An invalid proposal is skipped, so each proposal stays symmetric; C redraws
// until a candidate is valid instead. The projection ratio of an on-site flip
// is exactly one (C UpdateProjCnt_fsz). Only real tables are handled here; the
// caller rejects complex FSZ.

// ---------------------------------------------------------------------------------------------
// One-electron ratio in one QP plane: r = -pf_qp * sum_j inv(j,msa) * S(rsa,rs[j]).
// `rs[j]` is the candidate site index (spin offset included). Parallel products, serial sum.
// ---------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------
// One-electron rank-two inverse update (the k_accept `!two` branch) for one QP plane.
// ---------------------------------------------------------------------------------------------
// All groups reach every block barrier, including an inactive final QP tile.
// Immediate updates retain the original separate products and ascending-j order.
__device__ inline void interval_hop_update(double* invq, const double* tab, int qp, const int* rs,
                                           int n, int n2, int msa, double* v1, double* v2,
                                           double* v3, int tid, int nt, bool active) {
  const int rsa = rs[msa];
  if (active) {
    for (int j = tid; j < n; j += nt) v3[j] = SLT(tab, qp, rsa, rs[j], n2);
  }
  __syncthreads();
  if (active) {
    for (int i = tid; i < n; i += nt) {
      double acc = 0.0;
#pragma unroll 8
      for (int j = 0; j < n; ++j) acc += -invq[(size_t)j * n + i] * v3[j];
      v1[i] = acc;
    }
  }
  __syncthreads();
  if (active) {
    const double inv_vec1_a = -1.0 / v1[msa];
    for (int i = tid; i < n; i += nt) v2[i] = invq[(size_t)msa * n + i] * inv_vec1_a;
  }
  __syncthreads();
  if (active) {
    const int warp = tid >> 5, lane = tid & 31, nwarp = nt >> 5;
    for (int i = warp; i < n; i += nwarp) {
      const double vi1 = v1[i], vi2 = v2[i];
      const int coloff = i * n;
      for (int j = lane; j < n; j += 32) {
        const int e = coloff + j;
        double x = invq[e];
        x += vi1 * v2[j] - v1[j] * vi2;
        if (j == msa) x -= vi2;
        if (i == msa) x += v2[j];
        invq[e] = x;
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Two-electron (exchange) ratio for one QP plane from the stored inverse, C
// `calculateNewPfMTwo_child_real`: vecA/vecB are the post-move Slater rows of
// the two electrons. Dot column i of inv with vecA and vecB to get vecP[i] and vecQ[i].
// ---------------------------------------------------------------------------------------------
__device__ inline void interval_exchange_ratio(
    const double* invq, const double* tab, int qp, const int* rs,
    int n, int n2, int msa, int msb, int rsa, int rsb,
    double* vecA, double* vecB, double* vecP, double* vecQ,
    int tid, int nt, bool active, double pf, double* candidate) {
  if (active) {
    for (int j = tid; j < n; j += nt) {
      vecA[j] = SLT(tab, qp, rsa, rs[j], n2);
      vecB[j] = SLT(tab, qp, rsb, rs[j], n2);
    }
  }
  __syncthreads();
  if (active) {
    for (int i = tid; i < n; i += nt) {
      const double* col = invq + (size_t)i * n;
      double p = 0.0, q = 0.0;
      for (int j = 0; j < n; ++j) {
        p += col[j] * vecA[j];
        q += col[j] * vecB[j];
      }
      vecP[i] = p;
      vecQ[i] = q;
    }
  }
  __syncthreads();
  if (active && tid == 0) {
    double bma = 0.0;
    for (int i = 0; i < n; ++i) bma += vecB[i] * vecP[i];
    const double inv_ab = invq[(size_t)msa * n + msb];
    const double ratio = inv_ab * vecB[msa] + inv_ab * bma
                       + vecP[msa] * vecQ[msb] - vecP[msb] * vecQ[msa];
    *candidate = ratio * pf;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Two-electron (exchange) rank-two inverse update for one QP plane, C
// `updateMAllTwo_child_real`. `rsa`/`rsb` are the post-move rows of the two
// electrons; `rsaOld`/`rsbOld` give the old (a,b) element, which enters through
// vecS[msb] exactly as in C. The caller's `shv` slot receives e.
// ---------------------------------------------------------------------------------------------
__device__ inline void interval_exchange_update(
    double* invq, const double* tab, int qp, const int* rs,
    int n, int n2, int msa, int msb, int rsa, int rsb, int rsa_old, int rsb_old,
    double* vecA, double* vecB, double* vecP, double* vecQ,
    double* shv, int tid, int nt, bool active) {
  // In a partial final tile, inactive groups have no Slater plane but must
  // still participate in every block barrier.
  if (active) {
    for (int j = tid; j < n; j += nt) {
      vecA[j] = SLT(tab, qp, rsa, rs[j], n2);
      vecB[j] = SLT(tab, qp, rsb, rs[j], n2);
    }
  }
  __syncthreads();
  if (active && tid == 0) vecA[msb] = SLT(tab, qp, rsa_old, rsb_old, n2);
  __syncthreads();
  if (active) {
    for (int i = tid; i < n; i += nt) {
      const double* col = invq + (size_t)i * n;
      double p = 0.0, q = 0.0;
      for (int j = 0; j < n; ++j) {
        p += col[j] * vecA[j];
        q += col[j] * vecB[j];
      }
      vecP[i] = p;
      vecQ[i] = q;
    }
  }
  __syncthreads();
  if (active && tid == 0) {
    double bma = 0.0;
    for (int i = 0; i < n; ++i) bma += vecB[i] * vecP[i];
    // Read vecB before the group reuses it as vecT.
    *shv = -bma - vecB[msa];
  }
  __syncthreads();
  double a = 0.0, b = 0.0, c = 0.0, d = 0.0, e = 0.0, f = 0.0;
  double det = 0.0, inv_det = 0.0;
  if (active) {
    a = -vecP[msa];
    b = vecP[msb];
    c = vecQ[msa];
    d = -vecQ[msb];
    e = *shv;
    f = invq[(size_t)msa * n + msb];
    det = a * d - b * c - e * f;
    inv_det = 1.0 / det;
  }
  if (active) {
    for (int i = tid; i < n; i += nt) {
      // vecP/vecQ stay live; vecA/vecB become C's vecS/vecT.
      const double s = inv_det * invq[(size_t)msa * n + i];
      const double t = inv_det * invq[(size_t)msb * n + i];
      vecA[i] = s;
      vecB[i] = t;
    }
  }
  __syncthreads();
  if (active) {
    for (int i = tid; i < n; i += nt) {
      const double p_i = vecP[i], q_i = vecQ[i];
      const double s_i = vecA[i], t_i = vecB[i];
      double* col = invq + (size_t)i * n;
      for (int j = 0; j < n; ++j) {
        const double p_j = vecP[j], q_j = vecQ[j];
        const double s_j = vecA[j], t_j = vecB[j];
        col[j] += a * (q_i * t_j - q_j * t_i)
                + b * (q_i * s_j - q_j * s_i)
                + c * (p_i * t_j - p_j * t_i)
                + d * (p_i * s_j - p_j * s_i)
                + e * det * (s_i * t_j - s_j * t_i)
                + f * inv_det * (p_i * q_j - q_i * p_j);
      }
      col[msa] += -c * t_i - d * s_i - f * inv_det * q_i;
      col[msb] += -a * t_i - b * s_i + f * inv_det * p_i;
    }
  }
  __syncthreads();
  if (active) {
    for (int j = tid; j < n; j += nt) {
      const double p_j = vecP[j], q_j = vecQ[j];
      const double s_j = vecA[j], t_j = vecB[j];
      invq[(size_t)msa * n + j] += c * t_j + d * s_j + f * inv_det * q_j;
      invq[(size_t)msb * n + j] += a * t_j + b * s_j - f * inv_det * p_j;
    }
  }
  __syncthreads();
  if (active && tid == 0) {
    invq[(size_t)msa * n + msb] += f * inv_det;
    invq[(size_t)msb * n + msa] -= f * inv_det;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Gutzwiller/Jastrow projection delta of a hop ri -> rj, using the post-hop occupancy
// `occ` ([site] up then [nsite+site] down). Collapses update_proj_cnt + log_proj_ratio:
// only the touched counters change, so the delta is
//   sum_i params[i] * (new_count[i] - old_count[i]).
// ---------------------------------------------------------------------------------------------
__device__ inline double interval_proj_delta(const int* occ, int nsite, int ngutz, int nproj,
                                             const int* gutz, const int* jast,
                                             const double* params, int ri, int rj) {
  double delta = 0.0;
  const int n0ri = occ[ri], n1ri = occ[nsite + ri];
  const int n0rj = occ[rj], n1rj = occ[nsite + rj];
  if (ngutz > 0) {
    if (gutz != nullptr) {
      const int ii = gutz[ri];
      if (ii >= 0 && ii < nproj) delta -= params[ii] * (double)(n0ri + n1ri);
      const int ij = gutz[rj];
      if (ij >= 0 && ij < nproj) delta += params[ij] * (double)(n0rj * n1rj);
    } else if (nproj > 0) {
      delta += params[0] * (double)(n0rj * n1rj - (n0ri + n1ri));
    }
  }
  if (jast != nullptr) {
    const int offset = ngutz;
    const int xi_ri = n0ri + n1ri, xi_rj = n0rj + n1rj;
    const int a = ri < rj ? ri : rj, b = ri < rj ? rj : ri;
    const int idx = jast[a + nsite * b];
    if (idx >= 0 && offset + idx < nproj) {
      delta += params[offset + idx] * (double)(xi_ri - xi_rj + 1);
    }
    for (int rk = 0; rk < nsite; ++rk) {
      if (rk == ri || rk == rj) continue;
      const double x = (double)(occ[rk] + occ[nsite + rk] - 1);
      if (x == 0.0) continue;
      const int a1 = ri < rk ? ri : rk, b1 = ri < rk ? rk : ri;
      const int ia = jast[a1 + nsite * b1];
      if (ia >= 0 && offset + ia < nproj) delta -= params[offset + ia] * x;
      const int a2 = rj < rk ? rj : rk, b2 = rj < rk ? rk : rj;
      const int ib = jast[a2 + nsite * b2];
      if (ib >= 0 && offset + ib < nproj) delta += params[offset + ib] * x;
    }
  }
  return delta;
}

// For a doublon hop the source and destination charges swap. The mutual
// Jastrow product stays fixed. Every other affected charge changes by two.
__device__ inline double interval_pair_proj_delta(const int* occ, int nsite, int ngutz,
    int nproj, const int* gutz, const int* jast, const double* params, int ri, int rj) {
  double delta = 0.0;
  const int gi = gutz[ri], gj = gutz[rj];
  if (gi >= 0 && gi < ngutz) delta -= params[gi];
  if (gj >= 0 && gj < ngutz) delta += params[gj];
  for (int k = 0; k < nsite; ++k) {
    if (k == ri || k == rj) continue;
    const int a = (ri < k ? ri : k) + nsite * (ri < k ? k : ri);
    const int b = (rj < k ? rj : k) + nsite * (rj < k ? k : rj);
    const int ia = jast[a], ib = jast[b];
    const double x = 2.0 * (occ[k] + occ[k + nsite] - 1);
    if (ia >= 0 && ngutz + ia < nproj) delta -= params[ngutz + ia] * x;
    if (ib >= 0 && ngutz + ib < nproj) delta += params[ngutz + ib] * x;
  }
  return delta;
}

// Post-move magnetizations. An exchange or a pair flip changes each
// endpoint by two. A single on-site flip combines both changes on one site.
__device__ inline double interval_spin_delta(const int* occ, int ns, int ng, const int* jast,
    const double* params, int from, int to, bool exchange, int pair_site = -1) {
  if (jast[0] != -2) return 0.0;
  int a=from%ns, b=to%ns;
  int da=(from<ns ? -1 : 1)*(exchange ? 2 : 1);
  int db=(to<ns ? 1 : -1)*(exchange ? 2 : 1);
  if (pair_site >= 0) { b=pair_site; db=da; }
  double result=0.0;
  if (a==b) { da+=db; db=0; }
  else {
    int p=jast[max(a,b)+ns*min(a,b)];
    int x=occ[a]-occ[a+ns], y=occ[b]-occ[b+ns];
    if(p>=0) result+=params[ng+p]*(x*y-(x-da)*(y-db));
  }
  for(int k=0;k<ns;++k) {
    if(k==a || k==b) continue;
    int m=occ[k]-occ[k+ns];
    if(!m) continue;
    int i=jast[max(a,k)+ns*min(a,k)], j=jast[max(b,k)+ns*min(b,k)];
    if(i>=0) result+=params[ng+i]*da*m;
    if(j>=0) result+=params[ng+j]*db*m;
  }
  return result;
}

// Occupations already include the proposed move. All lanes contribute in
// the same order for real and complex walkers. Only thread zero uses the sum.
__device__ inline double interval_dh_change(const int* occ, const int* dh,
    int n2, int n4, int ns, int nproj, const double* params, int from, int to,
    bool paired, double* scratch) {
  const int tid = threadIdx.x;
  const ResidentOcc after{occ, ns};
  const ResidentOccBeforeHop before{occ, ns, from, to, paired};
  double part = resident_dh_delta(before, after, dh, n2, n4, ns,
                                 nproj - 6 * n2 - 10 * n4, params, tid, blockDim.x);
  for (int d = 16; d; d >>= 1) part += __shfl_down_sync(0xffffffff, part, d);
  if ((tid & 31) == 0) scratch[tid >> 5] = part;
  __syncthreads();
  double delta = 0.0;
  if (tid == 0) for (int i = 0; i < blockDim.x / 32; ++i) delta += scratch[i];
  return delta;
}

// One proposal of the five-word tape (see the header): the normal Julia GPU
// contract, or the FSZ extension (#714). Thread 0 only; reads the walker's
// configuration and occupancy and changes nothing. `from`/`to` (and the
// exchange partner's `pfrom`/`pto`) are rs = site + spin*nsite positions.
struct ResidentMove {
  int valid, msa, exchange, partner, from, to, pfrom, pto;
  int acceptance_word;
};

// C 1.5.0 makeCandidate_spin_hopping. The final destination draw after
// nsite^2+1 failed attempts always rejects and consumes no Metropolis word.
__device__ inline ResidentMove resident_projected_propose(const unsigned int* t,
    const int* ele, const int* occ, int ne, int nsite, int words, int path,
    int fsz, int spin_free) {
  if (path == 6) {
    const int slot = (int)(t[0] % (unsigned)ne);
    const int from = ele[slot];
    int partner = ne;
    while (partner < 2 * ne && ele[partner] != from) ++partner;
    if (partner < 2 * ne) {
      for (int word = 1; word < words - 2; ++word) {
        const int site = (int)(t[word] % (unsigned)nsite);
        if (!occ[site] && !occ[site + nsite])
          return ResidentMove{1, slot, 1, partner, from, site,
                              from + nsite, site + nsite, word + 1};
      }
    }
    return ResidentMove{0, slot, 0, -1, from, 0, 0, 0, 0};
  }
  const int start = path == 5 ? 1 : 0;
  if (fsz) {
    const int slot = (int)(t[start] % (unsigned)(2 * ne));
    const int from = ele[slot], spin = from / nsite;
    if (path == 5 && !(t[0] >> 31)) {
      // Draw directly among opposite-spin slots instead of C's unbounded
      // rejection loop. Each occupied site has exactly one spin.
      int count = 0;
      for (int a = 0; a < 2 * ne; ++a) count += ele[a] / nsite != spin;
      if (count) {
        int rank = (int)(t[2] % (unsigned)count);
        for (int a = 0; a < 2 * ne; ++a) {
          if (ele[a] / nsite != spin && rank-- == 0)
            return ResidentMove{1, slot, 1, a, from, ele[a] % nsite + spin * nsite,
                                ele[a], from % nsite + (1 - spin) * nsite, 3};
        }
      }
    } else {
      const int stride = 1 + spin_free;
      for (int word = start + 1; word < words - 1 - stride; word += stride) {
        const int site = (int)(t[word] % (unsigned)nsite);
        const int dest_spin = spin_free ? (int)(t[word + 1] >> 31) : spin;
        if (!occ[site] && !occ[site + nsite])
          return ResidentMove{1, slot, 0, -1, from, site + dest_spin * nsite,
                              0, 0, word + stride};
      }
    }
    return ResidentMove{0, slot, 0, -1, from, 0, 0, 0, 0};
  }
  const int spin = (int)(t[start + 1] >> 31);
  const int slot = (int)(t[start] % (unsigned)ne) + spin * ne;
  const int from = ele[slot] + spin * nsite;
  if (path == 5 && !(t[0] >> 31)) {
    // The t-J sector has no doublons, so C accepts the first source and
    // opposite-spin partner draws and preserves the charge of both sites.
    const int other = 1 - spin;
    const int partner = (int)(t[3] % (unsigned)ne) + other * ne;
    const int site = ele[partner];
    return ResidentMove{1, slot, 1, partner, from, site + spin * nsite,
                        site + other * nsite, ele[slot] + other * nsite, 4};
  }
  for (int word = start + 2; word < words - 2; ++word) {
    const int site = (int)(t[word] % (unsigned)nsite);
    if (!occ[site] && !occ[site + nsite])
      return ResidentMove{1, slot, 0, -1, from, site + spin * nsite, 0, 0, word + 1};
  }
  return ResidentMove{0, slot, 0, -1, from, 0, 0, 0, 0};
}

__device__ inline ResidentMove resident_propose(const unsigned int* t, const int* ele_w,
                                                const int* occ_w, const int* loc, int n, int ne,
                                                int nsite, double exchange_p,
                                                double flip_fraction, int fsz, int spin_free,
                                                int weighted_moves = 0) {
  int valid = 0, msa = 0, exchange = 0, partner = -1, from = 0, to = 0, pfrom = 0, pto = 0;
  if (fsz) {
    // FSZ contract (#714): the slot is w0 % 2Ne and carries its spin.
    msa = (int)(t[0] % (unsigned)n);
    from = ele_w[msa];
    const int ri = from % nsite, s = from / nsite;
    const double u3 = (double)t[3] / 4294967296.0;
    exchange = u3 < exchange_p;
    const int localflip = !exchange && u3 < exchange_p + flip_fraction;
    if (localflip) {
      if (weighted_moves && loc != nullptr) {
        // Draw directly from the local slots, replacing C's rejection loop.
        int count = 0;
        for (int a = 0; a < n; ++a) count += loc[ele_w[a] % nsite] == 1;
        if (count > 0) {
          int at = (int)(t[0] % (unsigned)count);
          for (int a = 0; a < n; ++a) {
            if (loc[ele_w[a] % nsite] == 1 && at-- == 0) {
              const int source = ele_w[a];
              const int dest = (source + nsite) % (2 * nsite);
              return ResidentMove{!occ_w[dest], a, 0, -1, source, dest, 0, 0, 4};
            }
          }
        }
      }
      // C makeCandidate_LocalSpinFlip_localspin: turn a local spin.
      to = ri + (1 - s) * nsite;
      valid = loc != nullptr && loc[ri] == 1 && occ_w[to] == 0;
    } else if (exchange) {
      // C makeCandidate_exchange_fsz: an opposite-spin partner (w2 % 2Ne),
      // both sites singly occupied.
      partner = (int)(t[2] % (unsigned)n);
      pfrom = ele_w[partner];
      const int rj = pfrom % nsite;
      valid = pfrom / nsite == 1 - s && occ_w[ri + (1 - s) * nsite] == 0 &&
              occ_w[rj + s * nsite] == 0;
      to = rj + s * nsite;
      pto = ri + (1 - s) * nsite;
    } else if (weighted_moves) {
      // The third explicit weight is PairSpinFlip. Draw a different slot
      // uniformly via its rank in the Nsize-1 remaining labels. C rejects
      // opposite-spin partners rather than redrawing them.
      if (weighted_moves == 2 && n >= 2 && loc != nullptr) {
        partner = (int)(t[2] % (unsigned)(n - 1));
        if (partner >= msa) ++partner;
        pfrom = ele_w[partner];
        const int rj = pfrom % nsite;
        to = ri + (1 - s) * nsite;
        pto = rj + (1 - s) * nsite;
        valid = pfrom / nsite == s && loc[ri] == 1 && loc[rj] == 1
            && !occ_w[to] && !occ_w[pto];
        exchange = 1;
      }
    } else if (spin_free && (t[1] >> 31)) {
      // 2Sz=-1, C makeCandidate_LocalSpinFlip_conduction (word 1's top bit
      // is C's genrand_real2() >= 0.5): flip an itinerant spin in place.
      to = ri + (1 - s) * nsite;
      valid = (loc == nullptr || loc[ri] == 0) && occ_w[to] == 0;
    } else {
      // Rank w2 among the empty non-local destinations: any (site, spin)
      // for 2Sz=-1 (C makeCandidate_hopping_fsz), the slot's spin
      // otherwise (makeCandidate_hopping_csz).
      const int lo = spin_free ? 0 : s * nsite, hi = spin_free ? 2 * nsite : lo + nsite;
      int count = 0;
      for (int r = lo; r < hi; ++r) {
        if (occ_w[r] == 0 && (loc == nullptr || loc[r % nsite] == 0)) ++count;
      }
      valid = count > 0 && (loc == nullptr || loc[ri] == 0);
      if (count > 0) {
        int rank = (int)(t[2] % (unsigned)count);
        for (int r = lo; r < hi; ++r) {
          if (occ_w[r] == 0 && (loc == nullptr || loc[r % nsite] == 0)) {
            if (rank == 0) {
              to = r;
              break;
            }
            --rank;
          }
        }
      }
    }
  } else {
    const int mi = (int)(t[0] % (unsigned)ne);
    const int spin = (int)(t[1] >> 31);
    const int ri = ele_w[mi + spin * ne];
    exchange = (double)t[3] / 4294967296.0 < exchange_p;
    int rj = 0;
    if (exchange) {
      // Julia: partner of the other spin; neither site may hold the moved spin's
      // counterpart (cuda_sampling_update.jl:269-279).
      partner = (int)(t[2] % (unsigned)ne) + (1 - spin) * ne;
      rj = ele_w[partner];
      valid = ri != rj && occ_w[rj + spin * nsite] == 0 && occ_w[ri + (1 - spin) * nsite] == 0;
    } else {
      // empty_hopping_destination: empty sites of this spin without a local spin.
      int count = 0;
      for (int r = 0; r < nsite; ++r) {
        if (occ_w[r + spin * nsite] == 0 && (loc == nullptr || loc[r] == 0)) ++count;
      }
      valid = count > 0 && (loc == nullptr || loc[ri] == 0);
      if (count > 0) {
        int rank = (int)(t[2] % (unsigned)count);
        for (int r = 0; r < nsite; ++r) {
          if (occ_w[r + spin * nsite] == 0 && (loc == nullptr || loc[r] == 0)) {
            if (rank == 0) {
              rj = r;
              break;
            }
            --rank;
          }
        }
      }
    }
    msa = mi + spin * ne;
    from = ri + spin * nsite;
    to = rj + spin * nsite;
    pfrom = rj + (1 - spin) * nsite;
    pto = ri + (1 - spin) * nsite;
  }
  return ResidentMove{valid, msa, exchange, partner, from, to, pfrom, pto, 4};
}

// ---------------------------------------------------------------------------------------------
// The fused interval kernel. One block per walker; `threads` should be >= n (clamped).
//
// State (per walker, resident across calls):
//   ele  [n, W]          configuration (site index per electron slot)
//   occ  [2*nsite, W]    occupancy (ele_num)
//   inv  [n, n, nqp, W]  mVMC inverse (invM = -X^-1)
//   pf   [nqp, W]        Pfaffians
//   aw   [W]             accepted moves since the last rebuild (in/out)
//   logip[W]             cached log|inner product| (in/out)
//
// Returns (per walker, written by thread 0):
//   hops_done[W]   hops actually advanced (< max_hops when a rebuild was requested)
//   rebuild[W]     1 when `aw` passed `nsite`, or an accepted move has a zero/nonfinite
//                  candidate plane Pfaffian (host must recompute before continuing)
//
// Shared memory: aligned n ints, nqp+1 doubles, reusable ratio/update scratch, 8 ints.
// ---------------------------------------------------------------------------------------------
// In a split hop both ranks replay one tape packet. Only candidate Pfaffians
// cross devices, in [local planes, walkers] slices. Full factorizations
// still run on both ranks to keep each walker's validity and logip identical.
struct IntervalPartition {
  double* candidates;
  int begin, end;
  bool consume;
};

__device__ inline void interval_restore_move(
    int* ele, int* occ, int nsite, int fsz, int msa, int from, int to,
    int exchange, int partner, int pfrom, int pto) {
  ele[msa] = fsz ? from : from % nsite;
  occ[from] = 1;
  occ[to] = 0;
  if (exchange) {
    ele[partner] = fsz ? pfrom : pfrom % nsite;
    occ[pfrom] = 1;
    occ[pto] = 0;
  }
}

template <bool resident = false, bool allow_projected = false, bool partitioned = false>
__device__ __forceinline__ void interval_hop_impl(
    int* ele, int* occ, double* inv, double* pf, int* aw, double* logip,
    const double* slater, const double* weights, const int* gutz, const int* jast,
    const double* params, const unsigned int* tape, int total_hops, int* hop_off,
    int n, int ne, int nsite, int nqp, int qp_groups, int ngutz, int nproj, double exchange_fraction,
    int* hops_done, int* rebuild, int* accepts, double* delayed = nullptr, double* flush = nullptr,
    int* valid = nullptr, double* fac = nullptr, double* work = nullptr, int* error = nullptr,
    const int* loc = nullptr, const int* dh = nullptr, int n2dh = 0, int n4dh = 0,
    const int* rbm = nullptr, const double* rbmw = nullptr, double* theta = nullptr,
    int nneuron = 0, int fsz = 0, int spin_free = 0, double flip_fraction = 0.0,
    int projected_words = 0, int projected_path = 0, int weighted_moves = 0,
    double *history = nullptr, int repair = 0, int logging = 0, double guide_scale = 0.,
    IntervalPartition part = {nullptr, 0, 0, false}) {
  extern __shared__ char smem_raw[];
  int* rs = reinterpret_cast<int*>(smem_raw);
  double* sh = reinterpret_cast<double*>(rs + ((n + 1) & ~1));
  double* pfnew = sh;        // [nqp]
  double* out = sh + nqp;    // [1]
  double* scratch = out + 1;
  const int w = blockIdx.x;
  const int tid = threadIdx.x, nt = blockDim.x;
  const int nwarp = nt >> 5;
  const int ratio_vectors = nwarp < nqp ? nwarp : nqp;
  const int scratch_vectors = ratio_vectors > 4 * qp_groups ? ratio_vectors : 4 * qp_groups;
  double* shv = scratch + (size_t)scratch_vectors * n;  // [qp_groups]
  int* mvw = reinterpret_cast<int*>(shv + qp_groups);  // [8]
  const int group_threads = nt / qp_groups;
  const int group = tid / group_threads, group_tid = tid % group_threads;
  double* v1 = scratch + (size_t)group * 4 * n;
  double* v2 = v1 + n;
  double* v3 = v2 + n;
  double* v4 = v3 + n;

  const int n2 = 2 * nsite;
  const double* tab = slater;
  int* ele_w = ele + (size_t)w * n;
  int* occ_w = occ + (size_t)w * 2 * nsite;
  double* inv_w = inv + (size_t)w * nqp * n * n;
  double* pf_w = pf + (size_t)w * nqp;
  const bool queue = resident && delayed != nullptr;
  const int packet = 2*INTERVAL_DELAY*n+2*INTERVAL_DELAY+1;
  double* delay_w = queue ? delayed+(size_t)w*nqp*packet : nullptr;
  double* original_inv = inv_w;
  double* alternate = queue ? flush+(size_t)w*nqp*n*n : nullptr;
  int* sites = mvw+8;
  int pending = 0;
  // Both tapes are word-fastest, then walker and step.
  const bool projected = allow_projected && projected_words != 0;
  const bool paired = projected && projected_path == 6;
  const int tape_width = projected ? projected_words : 5;
  const unsigned int* tape_w = tape + (size_t)w * tape_width;
  const size_t tape_stride = (size_t)tape_width * gridDim.x;

  // Per-plane recovery (#573) on the resident path: a walker with an invalid
  // plane proposes with full Pfaffians and refactors in this kernel on every
  // accept, as Julia's cached sampler does (cuda_sampling_update.jl:291-371).
  const bool recover = resident && valid != nullptr;
  int* valid_w = recover ? valid + (size_t)w * nqp : nullptr;
  double* fac_w = recover ? fac + (size_t)w * nqp * n * n : nullptr;
  double* work_w = recover ? work + (size_t)w * nqp * n * n : nullptr;
  const double exchange_p = recover ? exchange_fraction : 0.0;
  if (!recover) loc = nullptr;
  // FSZ walkers (#714) store each slot's rs = site + spin*nsite, so the
  // Slater row needs no spin offset (split = n); normal walkers keep the
  // spin-major slot layout (split = ne).
  const int split = fsz ? n : ne;
  __shared__ int s_rank, s_exchange, s_partner, s_from, s_to, s_pfrom, s_pto, s_acceptance_word;
  if (tid == 0) {
    int all = 1;
    if (recover) for (int q = 0; q < nqp; ++q) all &= valid_w[q] != 0;
    s_rank = all;
  }
  __syncthreads();

  RepairHistory hist(history, w, nqp, logging);
  __shared__ int refresh;
  double log_old = logip[w];
  int window = aw[w];
  int advanced = 0;
  int accepted = 0;
  int need_rebuild = 0;
  mvw[6] = 0;
  const int begin = partitioned ? part.begin : 0;
  const int end = partitioned ? part.end : nqp;
  const int start = partitioned ? 0 : hop_off[w];
  for (int hop = start; hop < total_hops; ++hop) {
    const unsigned int* t = tape_w + (size_t)hop * tape_stride;
    if (tid == 0) {
      const ResidentMove m = projected
          ? resident_projected_propose(t, ele_w, occ_w, ne, nsite, projected_words, projected_path,
                                       fsz, spin_free)
          : resident_propose(t, ele_w, occ_w, loc, n, ne, nsite, exchange_p,
                             flip_fraction, fsz, spin_free, weighted_moves);
      const int valid = m.valid, msa = m.msa, exchange = m.exchange, partner = m.partner;
      const int from = m.from, to = m.to, pfrom = m.pfrom, pto = m.pto;
      s_exchange = exchange;
      s_partner = partner;
      s_from = from;
      s_to = to;
      s_pfrom = pfrom;
      s_pto = pto;
      if (projected) s_acceptance_word = m.acceptance_word;
      mvw[0] = valid;
      mvw[1] = msa;
    }
    __syncthreads();
    const int msa = mvw[1];
    const int exchange = s_exchange, partner = s_partner;
    const int from = s_from, to = s_to, pfrom = s_pfrom, pto = s_pto;
    // C sampler repair needs the proposed and updated Pfaffians for its
    // drift history. Use the rank-two update even for a Kondo exchange,
    // otherwise the unconditional refactor looks like a singular plane.
    // Outside repair keep the Julia full-Pfaffian local-spin exchange.
    const bool fast_exchange = exchange && (loc == nullptr || repair);
    // Sites and spin of the moved electron (normal walkers: spin is fixed).
    const int ri = from % nsite, rj = to % nsite, spin = from / nsite;
    const int pair_site = weighted_moves == 2 && fsz && exchange && ri == rj
        ? pfrom % nsite : -1;
    if (!mvw[0]) {
      if (partitioned && !part.consume) {
        for (int q = begin + tid; q < end; q += nt)
          part.candidates[split_owned_slot(q, begin, end)] = 0.;
        return;
      }
      // Invalid proposals are frequent with local spins and exchanges: every
      // thread must read this step's move before thread 0 writes the next one.
      __syncthreads();
      ++advanced;
      continue;
    }
    if (tid == 0) {
      ele_w[msa] = fsz ? to : rj;
      occ_w[from] = 0;
      occ_w[to] = 1;
      if (exchange) {
        ele_w[partner] = fsz ? pto : pto % nsite;
        occ_w[pfrom] = 0;
        occ_w[pto] = 1;
      }
    }
    __syncthreads();
    for (int j = tid; j < n; j += nt) rs[j] = ele_w[j] + (j >= split ? nsite : 0);
    __syncthreads();

    // An accepted exchange updates the stored inverse with the two-electron
    // rank-two formula (#739), so its ratio must start from that inverse. Hop
    // updates may still be queued (Julia's delayed queue); fold them in first.
    if (queue && fast_exchange && pending) {
      interval_delayed_flush(inv_w, alternate, delay_w, sites, pending, n, nqp, tid, nt);
      pending = 0;
    }

    if (partitioned && part.consume) {
      // Preserve the original signed accumulation order, including zero
      // partial sums. No local denominator or rank-local accept decision.
      const int cut = begin == 0 ? end : begin;
      for (int q = tid; q < nqp; q += nt)
        pfnew[q] = part.candidates[split_plane_slot(q, cut, nqp)];
      __syncthreads();
    } else if (resident && (!s_rank || (exchange && !fast_exchange))) {
      // Julia cooperative_overlap! or a local-spin exchange: full Pfaffians.
      for (int q = begin; q < end; ++q) {
        resident_gather(fac_w, rs, n, -1, -1, tab, q, n2);
        const double p = resident_block_pfaffian(fac_w, n, scratch, scratch + n);
        if (tid == 0) pfnew[q] = p;
      }
      __syncthreads();
    } else if (resident && fast_exchange) {
      // C CalculateNewPfMTwo2_real: rank-two ratio from the stored inverse.
      const int rsa = rs[msa], rsb = rs[partner];
      for (int base = begin; base < end; base += qp_groups) {
        const int q = base + group;
        const bool active = q < end;
        double* invq = active ? inv_w + (size_t)q * n * n : inv_w;
        interval_exchange_ratio(invq, tab, q, rs, n, n2, msa, partner, rsa, rsb,
                                v1, v2, v3, v4, group_tid, group_threads, active,
                                active ? pf_w[q] : 0.0, pfnew + (active ? q : 0));
      }
      __syncthreads();
    } else {
      const int lane = tid & 31, warp = tid >> 5, nwarp = nt >> 5;
      for (int q = begin + warp; q < end; q += nwarp) {
        const double* invq = inv_w + (size_t)q * n * n;
        double* sc = scratch + (size_t)warp * n;
        const int rsa = rs[msa];
        const double* row = tab + (size_t)q * n2 * n2 + rsa;
        const double* inv_col = invq + (size_t)msa * n;
        if (queue) {
          interval_delayed_ratio(invq,delay_w+q*packet,sites,pending,row,rs,n,n2,msa,lane,pf_w[q],pfnew+q);
        } else {
          for (int j = lane; j < n; j += 32) sc[j] = inv_col[j] * row[(size_t)rs[j] * n2];
          __syncwarp();
          if (lane == 0) {
            double ratio = 0.0;
#pragma unroll 8
            for (int j = 0; j < n; ++j) ratio += sc[j];
            pfnew[q] = -ratio * pf_w[q];
          }
        }
        __syncwarp();  // lane 0 must finish reading before the next QP reuses scratch
      }
      __syncthreads();
    }

    if (partitioned && !part.consume) {
      for (int q = begin + tid; q < end; q += nt)
        part.candidates[split_owned_slot(q, begin, end)] = pfnew[q];
      if (tid == 0)
        interval_restore_move(ele_w, occ_w, nsite, fsz, msa, from, to, exchange, partner, pfrom, pto);
      return;
    }

    // Doublon-holon change of a hop (resident only; an exchange keeps every
    // site's charge, so no DH counter changes). Block-parallel over the DH
    // items, then a fixed-order warp and warp-partial reduction. The ratio
    // scratch is free here: the update reuses it only after the decision.
    double dh_delta = 0.0;
    if (resident && dh != nullptr && (!exchange || paired)) {
      dh_delta = interval_dh_change(occ_w, dh, n2dh, n4dh, nsite, nproj,
                                    params, from, to, paired, scratch);
    }

    // RBM log-ratio of the move (resident only): C UpdateRBMCnt applied to
    // the cached hidden fields, then LogRBMRatio. An exchange is C's two hops
    // (ri -> rj with spin s, then rj -> ri with 1-s, vmcmake.c:250-260).
    const bool use_rbm = resident && rbm != nullptr;
    double* theta_w = use_rbm ? theta + (size_t)w * nneuron : nullptr;
    const int hops = exchange ? 2 : 1;
    const int hop_i[2] = {ri, paired ? ri : rj};
    const int hop_j[2] = {rj, paired ? rj : ri};
    const int hop_s[2] = {spin, 1 - spin};
    double rbm_delta = 0.0;
    if (use_rbm) {
      __syncthreads();  // the DH reduction above may still be reading scratch
      double part = resident_rbm_hidden_delta(rbm, rbmw, theta_w, nsite, nneuron, hop_i, hop_j,
                                              hop_s, hops, tid, nt);
      for (int d = 16; d; d >>= 1) part += __shfl_down_sync(0xffffffff, part, d);
      if ((tid & 31) == 0) scratch[tid >> 5] = part;
      __syncthreads();
      if (tid == 0) {
        rbm_delta = resident_rbm_phys_delta(rbm, rbmw, nsite, hop_i, hop_j, hop_s, hops);
        for (int i = 0; i < nwarp; ++i) rbm_delta += scratch[i];
      }
    }

    if (tid == 0) {
      const double ip_new = sampling_magnitude(pfnew, weights, nqp, guide_scale);
      const double log_new = log(ip_new + (repair || guide_scale > 0. ? 0. : 1e-100));
      // An exchange keeps every site's charge and doublon count, and so does
      // an on-site FSZ spin flip (C UpdateProjCnt_fsz returns for ri == rj).
      const double proj = (paired
          ? interval_pair_proj_delta(occ_w, nsite, ngutz, nproj, gutz, jast, params, ri, rj) + dh_delta
          : (exchange || ri == rj ? 0.0
          : interval_proj_delta(occ_w, nsite, ngutz, nproj, gutz, jast, params, ri, rj) + dh_delta)) + rbm_delta
          + (resident && !paired
              ? interval_spin_delta(occ_w,nsite,ngutz,jast,params,from,to,exchange,pair_site) : 0.0);
      const double logratio = 2.0 * (proj + log_new - log_old);
      const double u = (double)t[projected ? s_acceptance_word : 4] / 4294967296.0;
      // Keep log-space decisions for finite overlaps (including u == 0 and
      // extreme ratios), but never publish an overflowed weighted sum (#564).
      const double h = proj + (log_new - log_old);
      // vmcmake_real.c uses a finite exponential for the guide, even at u=0.
      const double guided_ratio = guide_scale > 0. ? exp(2. * h) : 0.;
      const int accept = repair
          ? isfinite(log_old) && isfinite(log_new) && isfinite(proj) && !isnan(h)
              && (h >= 0. || u == 0. || 0.5 * log(u) < h)
          : guide_scale > 0. ? isfinite(guided_ratio) && guided_ratio > u
          : isfinite(ip_new) && ip_new != 0.0 && log(u) < logratio;
      if (logging && (!isfinite(ip_new) || ip_new == 0.)) hist.count(5);
      if (repair && accept)
        for (int q = 0; q < nqp; ++q) hist.old[q] = pf_w[q];
      mvw[5] = accept;
      // A finite nonzero total can hide a candidate plane whose Pfaffian is 0 or
      // nonfinite. Its rank-two update divides by that plane's ratio, so the
      // accept instead requests an immediate walker rebuild (Julia
      // cuda_sampling_update.jl:343-371). The rebuild latches a singular plane.
      // The resident path refactors in this kernel; the legacy host-driven
      // path returns a rebuild request instead.
      int singular = 0;
      if (accept && s_rank) {
        for (int q = 0; q < nqp; ++q) singular |= !isfinite(pfnew[q]) || pfnew[q] == 0.0;
      }
      // A fast exchange updates the inverse in rank-two form; a local-spin
      // exchange, an invalid walker or a singular candidate plane falls back to
      // the refactor (Julia cuda_sampling_update.jl:341-371).
      mvw[7] = accept && (singular || !s_rank || (exchange && !fast_exchange));
      if (accept) {
        out[0] = log_new;
      } else {
        interval_restore_move(ele_w, occ_w, nsite, fsz, msa, from, to, exchange, partner, pfrom, pto);
      }
    }
    __syncthreads();
    // An accepted move advances every hidden field (C copies rbmCntNew).
    // Each thread rewrites the neurons it read above.
    if (use_rbm && mvw[5]) {
      for (int h = tid; h < nneuron; h += nt) {
        double t = theta_w[h];
        for (int k = 0; k < hops; ++k)
          t = resident_rbm_hop(rbm, rbmw, nsite, nneuron, h, t, hop_i[k], hop_j[k], hop_s[k]);
        theta_w[h] = t;
      }
    }
    if (repair && mvw[5] && mvw[7]) {
      // A singular plane is a factorization failure even for finite total overlap.
      if (tid == 0) {
        atomicCAS(error, 0, RESIDENT_REBUILD);
        mvw[6] = 2;
      }
      __syncthreads();
    } else if (mvw[5] && mvw[7] && recover) {
      // Queued updates belong to the replaced inverse; discard, do not flush.
      pending = 0;
      const int all = resident_refactor_walker(inv_w, pf_w, valid_w, rs, tab, n, nqp, n2,
                                               fac_w, work_w, scratch);
      if (tid == 0) {
        const double ip = sampling_magnitude(pf_w, weights, nqp, guide_scale);
        ++accepted;
        if (!isfinite(ip) || ip == 0.0) {
          atomicCAS(error, 0, RESIDENT_REBUILD);
          mvw[6] = 2;
        } else {
          log_old = log(ip + (guide_scale > 0. ? 0. : 1e-100));
          window = 0;
        }
        s_rank = all;
      }
      __syncthreads();
    } else if (mvw[5] && mvw[7]) {
      // No inverse/Pfaffian update; the rebuild refactors the accepted configuration.
      if (tid == 0) {
        log_old = out[0];
        ++accepted;
        ++window;
        mvw[6] = 1;
      }
      __syncthreads();
    } else if (mvw[5] && fast_exchange) {
      // C UpdateMAllTwo_real: rank-two inverse update per plane.
      for (int base = begin; base < end; base += qp_groups) {
        const int q = base + group;
        const bool active = q < end;
        double* invq = active ? inv_w + (size_t)q * n * n : inv_w;
        interval_exchange_update(invq, tab, q, rs, n, n2, msa, partner, to, pto,
                                 from, pfrom, v1, v2, v3, v4, shv + group,
                                 group_tid, group_threads, active);
        if (active && group_tid == 0) pf_w[q] = pfnew[q];
      }
      __syncthreads();
    } else if (mvw[5]) {
      for (int base = begin; base < end; base += qp_groups) {
        const int q = base + group;
        const bool active = q < end;
        double* invq = active ? inv_w + (size_t)q * n * n : inv_w;
        if (queue)
          interval_delayed_update(invq,delay_w+(active?q:0)*packet,sites,pending,tab,q,rs,n,n2,msa,
                                  v1,v2,v3,group_tid,group_threads,active);
        else
          interval_hop_update(invq, tab, q, rs, n, n2, msa, v1, v2, v3,
                                    group_tid, group_threads, active);
        // Publish the Pfaffian with the pivot that updated this inverse. The
        // immediate path follows C UpdateMAll (PfM *= -vec1[msa]); the queue
        // pivots with the proposal ratio itself (Julia). Mixing the column
        // contraction pivot with the row-dot proposal ratio leaves an
        // unrecoverable error after a near-singular plane (#656).
        if (active && group_tid == 0) pf_w[q] = queue ? pfnew[q] : pf_w[q] * -v1[msa];
      }
      __syncthreads();
      if (queue) {
        if (tid == 0) sites[pending] = msa;
        __syncthreads();
        if (++pending == INTERVAL_DELAY) {
          interval_delayed_flush(inv_w,alternate,delay_w,sites,pending,n,nqp,tid,nt);
          pending = 0;
        }
      }
    }
    if (mvw[5] && !mvw[7]) {
      bool rebuilt_current = false;
      if (repair) {
        if (tid == 0) refresh = hist.select(pf_w, pfnew);
        __syncthreads();
        if (refresh) {
          const int ok = resident_refactor_walker(inv_w, pf_w, valid_w, rs, tab, n, nqp, n2,
                                                   fac_w, work_w, scratch, hist.mask);
          if (tid == 0) {
            if (!ok) mvw[6] = 2;
            out[0] = repair_log_ip(pf_w, weights, nqp);
          }
        }
        if (tid == 0) hist.finish(pf_w);
        __syncthreads();
        if (!mvw[6] && !isfinite(out[0])) {
          // Re-evaluate before deciding whether to roll back. Only a zero
          // overlap with successful factorizations can undo the proposal.
          for (int attempt = 0; attempt < 2; ++attempt) {
            if (attempt == 1) {
              if (tid == 0) {
                ele_w[msa] = ri;
                rs[msa] = from;
                occ_w[from] = 1;
                occ_w[to] = 0;
                if (exchange) {
                  ele_w[partner] = pfrom % nsite;
                  rs[partner] = pfrom;
                  occ_w[pfrom] = 1;
                  occ_w[pto] = 0;
                }
              }
              __syncthreads();
            }
            const int ok = resident_refactor_walker(inv_w, pf_w, valid_w, rs, tab, n, nqp, n2,
                                                    fac_w, work_w, scratch);
            if (tid == 0) {
              const double direct = repair_log_ip(pf_w, weights, nqp);
              refresh = ok && !attempt && isinf(direct) && direct < 0.;
              if (ok && isfinite(direct)) {
                hist.reset(pf_w);
                // vmcmake_real.c resets nAccept on both direct recovery
                // and rollback. Only thread zero owns the rebuild window.
                window = 0;
                rebuilt_current = true;
                hist.count(6 + attempt);
                out[0] = direct;
                if (attempt) {
                  mvw[5] = 0;
                  log_old = direct;
                }
              } else if (!refresh) mvw[6] = 2;
            }
            __syncthreads();
            if (!refresh) break;
          }
        }
      }
      if (tid == 0) {
        if (mvw[6] == 2) atomicCAS(error, 0, RESIDENT_REBUILD);
        else if (mvw[5]) {
          log_old = out[0];
          ++accepted;
          if (!rebuilt_current && ++window > nsite) mvw[6] = 1;
        }
      }
      __syncthreads();
    }
    ++advanced;
    if (mvw[6]) {
      need_rebuild = mvw[6] == 1;  // 2: in-kernel refactor failed and latched
      break;
    }
  }

  if (queue) {
    interval_delayed_flush(inv_w,alternate,delay_w,sites,pending,n,nqp,tid,nt);
    if (inv_w != original_inv) {
      for (size_t e=tid; e<(size_t)nqp*n*n; e+=nt) original_inv[e]=inv_w[e];
      __syncthreads();
    }
  }
  if (tid == 0) {
    hop_off[w] = start + advanced;
    hops_done[w] = advanced;
    rebuild[w] = need_rebuild;
    accepts[w] = accepted;
    aw[w] = window;
    logip[w] = log_old;
  }
}

// Compile the common matrix side into the ordered loops and address arithmetic.
// Other geometries retain the same general kernel. No arithmetic is reassociated.
extern "C" __global__ void k_interval_hop(
    int* ele, int* occ, double* inv, double* pf, int* aw, double* logip,
    const double* slater, const double* weights, const int* gutz, const int* jast,
    const double* params, const unsigned int* tape, int total_hops, int* hop_off,
    int n, int ne, int nsite, int nqp, int qp_groups, int ngutz, int nproj, double exchange_fraction,
    int* hops_done, int* rebuild, int* accepts) {
  if (n == 128) {
    interval_hop_impl(
      ele, occ, inv, pf, aw, logip, slater, weights, gutz, jast, params, tape,
      total_hops, hop_off, 128, ne, nsite, nqp, qp_groups, ngutz, nproj,
      exchange_fraction, hops_done, rebuild, accepts);
  } else {
    interval_hop_impl(
      ele, occ, inv, pf, aw, logip, slater, weights, gutz, jast, params, tape,
      total_hops, hop_off, n, ne, nsite, nqp, qp_groups, ngutz, nproj,
      exchange_fraction, hops_done, rebuild, accepts);
  }
}
