//! Endpoint Pfaffian ratios for Hamiltonian terms and Green functions.
//! One warp handles each fast term. A block rebuilds full endpoint
//! Pfaffians when a projection plane is invalid or an operator needs all
//! occupied sites at once (Julia cuda_observables.jl:109-122,283-295).
use super::*;

pub(super) trait Ratio: ResidentScalar {
    unsafe fn warp_sum(self) -> Self;
    fn magnitude(self) -> f64;
}

impl Ratio for f64 {
    #[inline(always)]
    unsafe fn warp_sum(self) -> Self {
        opt_warp_sum(self)
    }
    #[inline(always)]
    fn magnitude(self) -> f64 {
        self.abs()
    }
}

impl Ratio for Complex {
    #[inline(always)]
    unsafe fn warp_sum(self) -> Self {
        rc_warp_sum(self)
    }
    #[inline(always)]
    fn magnitude(self) -> f64 {
        rc_abs(self)
    }
}

// A singular translated plane can acquire a tiny nonzero pivot during
// elimination. Two-move formulas subtract products of large inverse entries.
// Fall back to full Pfaffians when n*eps*max|A|*max|inv| reaches one. The
// component maxima give a scale-invariant lower bound on the condition number.
// Keep this measurement decision separate from sampler and cofactor flags.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_ratio_planes(
    usable: *mut i32,
    valid: *const i32,
    cfg: *const i32,
    slater: *const f64,
    inv: *const f64,
    ns: i32,
    n: i32,
    split: i32,
    nq: i32,
    lanes: i32,
    error: *const i32,
) {
    let plane = bid();
    if nq <= 0 {
        return;
    }
    let (w, q) = (plane / nq, plane % nq);
    let lane = tid();
    if *error != 0 || *valid.at(plane) == 0 {
        if lane == 0 {
            *usable.at(plane) = 0;
        }
        return;
    }
    let e = cfg.at(offset(w, n));
    let mut a = 0.0;
    let mut b = 0.0;
    // The block is one warp. The ratio test visits slot i = k / n first.
    for (k, j, i) in plane_cells(n) {
        let r = *e.at(i) + if i >= split { ns } else { 0 };
        let c = *e.at(j) + if j >= split { ns } else { 0 };
        let pos = r as usize + (2 * ns) as usize * (c as usize + offset(q, 2 * ns));
        let index = plane as usize * offset(n, n) + k as usize;
        for part in 0..lanes {
            a = fmax(a, (*slater.at(pos * lanes as usize).at(part)).abs());
            b = fmax(b, (*inv.at(index * lanes as usize).at(part)).abs());
        }
    }
    for step in 0..5 {
        let d = 16 >> step;
        a = fmax(a, shfl_down(a, d));
        b = fmax(b, shfl_down(b, d));
    }
    if lane == 0 {
        *usable.at(plane) = i32::from((a * b) * (f64::from(n) * f64::EPSILON) < 1.0);
    }
}

#[inline(always)]
pub(super) unsafe fn all_valid(valid: *const i32, w: i32, nq: i32) -> bool {
    let mut all = true;
    for q in 0..nq {
        all &= *valid.at(offset(w, nq)).at(q) != 0;
    }
    all
}

/// Single-slot Pfaffian ratio before diagonal projection. FSZ uses
/// spin-orbital labels directly, so split = n and no offset is added.
#[inline(always)]
pub(super) unsafe fn single_ratio<T: Ratio>(
    inverse_row: *const T,
    slater_row: *const T,
    e: *const i32,
    n: i32,
    split: i32,
    ns: i32,
    lane: i32,
) -> T {
    let mut sum = T::ZERO;
    for j in strided(lane, n, 32) {
        let r = *e.at(j) + if j >= split { ns } else { 0 };
        sum = sum + *inverse_row.at(j) * *slater_row.at(offset(r, 2 * ns));
    }
    -sum.warp_sum()
}

#[derive(Clone, Copy)]
pub(super) struct Walker {
    pub e: *const i32,
    map: *const i32,
    pub projection: Projection,
    n: i32,
    split: i32,
    pub fsz: bool,
    path: i32,
}

impl Walker {
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        w: i32,
        cfg: *const i32,
        occ: *const i32,
        lookup: *const i32,
        gutz: *const i32,
        jast: *const i32,
        params: *const f64,
        ns: i32,
        ne: i32,
        ng: i32,
        nj: i32,
        dh: *const i32,
        n2: i32,
        n4: i32,
        fsz: i32,
        path: i32,
    ) -> Self {
        let n = 2 * ne;
        let occ = occ.at(offset(w, 2 * ns));
        Self {
            e: cfg.at(offset(w, n)),
            map: lookup.at(offset(w, 2 * ns)),
            projection: Projection {
                occ,
                gutz,
                jast,
                params,
                ns,
                ng,
                nj,
                dh,
                n2,
                n4,
            },
            n,
            split: if fsz != 0 { n } else { ne },
            fsz: fsz != 0,
            path,
        }
    }

    #[inline(always)]
    unsafe fn resolve(self, op: *const i32) -> Resolution {
        resolve(
            op,
            self.map,
            self.e,
            self.n / 2,
            self.projection.ns,
            self.fsz,
            self.path,
        )
    }

    /// Negative pair counts encode arbitrary operator products. Leave those
    /// for the fallback, even when every plane has a valid inverse.
    #[inline(always)]
    pub unsafe fn moved<T: Ratio>(
        self,
        op: *const i32,
        lane: i32,
        value: *mut T,
    ) -> Option<Resolution> {
        if *op.at(6) < 0 {
            return None;
        }
        let moved = self.resolve(op);
        if moved.status != 0 {
            if lane == 0 {
                *value = if moved.status > 0 { T::ONE } else { T::ZERO };
            }
            return None;
        }
        Some(moved)
    }

    /// Warp-cooperative one- or two-slot update. The final expression is
    /// grouped differently in the real and complex reference kernels.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    pub unsafe fn updated_overlap<T: Ratio>(
        self,
        moved: Resolution,
        lane: i32,
        first: usize,
        nq: i32,
        slater: *const T,
        weights: *const T,
        inv: *const T,
        pf: *const T,
    ) -> T {
        let Self { n, e, split, .. } = self;
        let ns = self.projection.ns;
        let n2 = 2 * ns;
        let Resolution { a, k, da, dk, .. } = moved;
        let ra = da + if a >= split { ns } else { 0 };
        let rk = dk + if k >= split { ns } else { 0 };
        let site = |i| moved.site(e, i) + if i >= split { ns } else { 0 };
        let mut newip = T::ZERO;
        for q in 0..nq {
            let plane = first + q as usize;
            let s = slater.at(q as usize * offset(n2, n2));
            let m = inv.at(plane * offset(n, n));
            let ratio = if k < 0 {
                single_ratio(m.at(offset(a, n)), s.at(ra), e, n, split, ns, lane)
            } else {
                let (mut pa, mut pb) = (T::ZERO, T::ZERO);
                let (mut qa, mut qb) = (T::ZERO, T::ZERO);
                let mut bma = T::ZERO;
                for i in strided(lane, n, 32) {
                    let ri = site(i);
                    let av = *s.at(ra + ri * n2);
                    let bv = *s.at(rk + ri * n2);
                    let mut tmp = T::ZERO;
                    for j in 0..n {
                        tmp = tmp + *m.at(i * n + j) * *s.at(ra + site(j) * n2);
                    }
                    bma = bma + bv * tmp;
                    pa = pa + *m.at(i * n + a) * av;
                    pb = pb + *m.at(i * n + k) * av;
                    qa = qa + *m.at(i * n + a) * bv;
                    qb = qb + *m.at(i * n + k) * bv;
                }
                let pa = pa.warp_sum();
                let pb = pb.warp_sum();
                let qa = qa.warp_sum();
                let qb = qb.warp_sum();
                let bma = bma.warp_sum();
                let cross = *m.at(a * n + k);
                let base = cross * *s.at(rk + ra * n2) + cross * bma;
                if T::COMPLEX {
                    base + (pa * qb - pb * qa)
                } else {
                    base + pa * qb - pb * qa
                }
            };
            newip = newip + *weights.at(q) * (ratio * *pf.at(plane));
        }
        newip
    }

    /// One block prepares an endpoint in shared memory. Only lane zero
    /// writes the resolution and log ratio. No references to uninitialized
    /// scratch are formed. The caller synchronizes before the next term.
    #[inline(always)]
    pub unsafe fn prepare(
        self,
        op: *const i32,
        payload: *const i32,
        rs: *mut i32,
        rbm: Option<Rbm<f64>>,
        resolution: *mut Resolution,
        delta: *mut f64,
    ) -> i32 {
        let nbody = *op.at(6) < 0;
        if tid() == 0 {
            *resolution = if nbody {
                match self
                    .projection
                    .nbody(op, payload, rs, self.e, self.n, self.split, self.path, rbm)
                {
                    Some(value) => {
                        *delta = value;
                        Resolution::constant(0)
                    }
                    None => Resolution::constant(-1),
                }
            } else {
                self.resolve(op)
            };
        }
        sync();
        let moved = *resolution;
        if moved.status != 0 || nbody {
            return moved.status;
        }
        if tid() < 32 {
            let value = self.projection.delta(op, tid(), self.fsz, rbm);
            if tid() == 0 {
                *delta = value;
            }
        }
        for i in block_items(self.n) {
            *rs.at(i) = moved.site(self.e, i)
                + if i >= self.split {
                    self.projection.ns
                } else {
                    0
                };
        }
        sync();
        0
    }
}

#[inline(always)]
pub(super) fn rbm_for<T>(
    indices: *const i32,
    weights: *const T,
    theta: *const T,
    nh: i32,
    w: i32,
) -> Option<Rbm<T>> {
    if indices.is_null() {
        None
    } else {
        Some(Rbm {
            indices,
            weights,
            theta: theta.at(offset(w, nh)),
            nh,
        })
    }
}

/// Dynamic shared memory holds n moved sites rounded to an even number of
/// integers, followed by two work vectors of n real or complex entries.
#[inline(always)]
pub(super) fn scratch<T>(n: i32) -> (*mut i32, *mut T) {
    let rs = dynamic_shared::<i32>();
    (rs, rs.at((n + 1) & !1).cast())
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy_terms(
    values: *mut f64,
    ops: *const i32,
    cfg: *const i32,
    occ: *const i32,
    lookup: *const i32,
    overlaps: *const f64,
    gutz: *const i32,
    jast: *const i32,
    params: *const f64,
    slater: *const f64,
    weights: *const f64,
    inv: *const f64,
    pf: *const f64,
    ns: i32,
    ne: i32,
    nq: i32,
    ng: i32,
    nj: i32,
    terms: i32,
    batch: i32,
    error: *const i32,
    valid: *const i32,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const f64,
    theta: *const f64,
    nh: i32,
    fsz: i32,
    projected_path: i32,
    sample_weights: *const f64,
) {
    let lane = tid() % 32;
    let index = bid() * (block_dim() / 32) + tid() / 32;
    if terms <= 0 || ns <= 0 || index >= terms * batch || *error != 0 {
        return;
    }
    let (t, w) = (index % terms, index / terms);
    if (!sample_weights.is_null() && *sample_weights.at(w) == 0.0) || !all_valid(valid, w, nq) {
        return;
    }
    let walker = Walker::new(
        w,
        cfg,
        occ,
        lookup,
        gutz,
        jast,
        params,
        ns,
        ne,
        ng,
        nj,
        dh,
        n2dh,
        n4dh,
        fsz,
        projected_path,
    );
    let op = ops.at(offset(t, 7));
    let Some(moved) = walker.moved(op, lane, values.at(index)) else {
        return;
    };
    let rbm = rbm_for(rbm, rbmw, theta, nh, w);
    let delta = walker.projection.delta(op, lane, walker.fsz, rbm);
    let ip = walker.updated_overlap(moved, lane, offset(w, nq), nq, slater, weights, inv, pf);
    if lane == 0 {
        *values.at(index) = exp(delta) * ip / *overlaps.at(w);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy_fallback(
    values: *mut f64,
    ops: *const i32,
    cfg: *const i32,
    occ: *const i32,
    lookup: *const i32,
    overlaps: *const f64,
    gutz: *const i32,
    jast: *const i32,
    params: *const f64,
    slater: *const f64,
    weights: *const f64,
    valid: *const i32,
    fac: *mut f64,
    ns: i32,
    ne: i32,
    nq: i32,
    ng: i32,
    nj: i32,
    terms: i32,
    batch: i32,
    error: *const i32,
    dh: *const i32,
    n2dh: i32,
    n4dh: i32,
    rbm: *const i32,
    rbmw: *const f64,
    theta: *const f64,
    nh: i32,
    fsz: i32,
    projected_path: i32,
    has_nbody: i32,
    sample_weights: *const f64,
) {
    let w = bid();
    if w >= batch
        || ns <= 0
        || *error != 0
        || (!sample_weights.is_null() && *sample_weights.at(w) == 0.0)
    {
        return;
    }
    let fast = all_valid(valid, w, nq);
    if fast && has_nbody == 0 {
        return;
    }
    let walker = Walker::new(
        w,
        cfg,
        occ,
        lookup,
        gutz,
        jast,
        params,
        ns,
        ne,
        ng,
        nj,
        dh,
        n2dh,
        n4dh,
        fsz,
        projected_path,
    );
    let n = 2 * ne;
    let (rs, vec) = scratch::<f64>(n);
    let resolution = shared!(opt_full_move, Resolution);
    let delta = shared!(opt_full_delta, f64);
    let ip = shared!(opt_full_ip, f64);
    let a = fac.at(offset(w, nq) * offset(n, n));
    let rbm = rbm_for(rbm, rbmw, theta, nh, w);
    let payload = ops.at(offset(terms, 7));
    for t in 0..terms {
        let op = ops.at(offset(t, 7));
        if fast && *op.at(6) >= 0 {
            continue;
        }
        let value = values.at(offset(w, terms)).at(t);
        if tid() == 0 {
            *ip = 0.0;
        }
        let status = walker.prepare(op, payload, rs, rbm, resolution, delta);
        if status != 0 {
            if tid() == 0 {
                *value = if status > 0 { 1.0 } else { 0.0 };
            }
            sync();
            continue;
        }
        for q in 0..nq {
            resident_gather(a, rs, n, -1, -1, slater, q, 2 * ns);
            let p = resident_block_pfaffian(a, n, vec, vec.at(n));
            if tid() == 0 {
                *ip += *weights.at(q) * p;
            }
        }
        if tid() == 0 {
            *value = exp(*delta) * *ip / *overlaps.at(w);
        }
        sync();
    }
}

/// Exact cofactors of an invalid plane (Julia cuda_sr.jl:154-187).
/// For i < j, dPf(A)/dA(i,j) = (−1)^(i+j+1) Pf(A without i,j).
/// Store these in the inverse slots consumed by the derivative kernels.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
unsafe fn cofactors<T: ResidentScalar>(
    inv: *mut T,
    valid: *const i32,
    cfg: *const i32,
    slater: *const T,
    fac: *mut T,
    ns: i32,
    ne: i32,
    nq: i32,
    batch: i32,
    error: *const i32,
    split: i32,
) {
    let plane = bid();
    if nq <= 0 {
        return;
    }
    let (w, q) = (plane / nq, plane % nq);
    if w >= batch || *error != 0 || *valid.at(plane) != 0 {
        return;
    }
    let n = 2 * ne;
    let (rs, vec) = scratch::<T>(n);
    for i in block_items(n) {
        *rs.at(i) = *cfg.at(offset(w, n)).at(i) + if i >= split { ns } else { 0 };
    }
    sync();
    let base = plane as usize * offset(n, n);
    let a = fac.at(base);
    for j in 1..n {
        for i in 0..j {
            let m = resident_gather(a, rs, n, i, j, slater, q, 2 * ns);
            let p = if m == 0 {
                T::ONE
            } else {
                resident_block_pfaffian(a, m, vec, vec.at(m))
            };
            if tid() == 0 {
                *inv.at(base).at(j * n + i) = if (i + j + 1) & 1 != 0 { -p } else { p };
            }
            sync();
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_cofactors(
    inv: *mut f64,
    valid: *const i32,
    cfg: *const i32,
    slater: *const f64,
    fac: *mut f64,
    ns: i32,
    ne: i32,
    nq: i32,
    batch: i32,
    error: *const i32,
    split: i32,
) {
    cofactors(
        inv, valid, cfg, slater, fac, ns, ne, nq, batch, error, split,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_cofactors_c(
    inv: *mut Complex,
    valid: *const i32,
    cfg: *const i32,
    slater: *const Complex,
    fac: *mut Complex,
    ns: i32,
    ne: i32,
    nq: i32,
    batch: i32,
    error: *const i32,
    split: i32,
) {
    cofactors(
        inv, valid, cfg, slater, fac, ns, ne, nq, batch, error, split,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn opt_energy(
    energies: *mut f64,
    values: *const f64,
    coefficients: *const f64,
    terms: i32,
    batch: i32,
    error: *mut i32,
    sample_weights: *mut f64,
) {
    let w = thread_index();
    if w >= batch
        || atomic_load(error) != 0
        || (!sample_weights.is_null() && *sample_weights.at(w) == 0.0)
    {
        return;
    }
    let mut e = 0.0;
    for t in 0..terms {
        e += *coefficients.at(t) * *values.at(offset(w, terms)).at(t);
    }
    *energies.at(w) = e;
    if !e.is_finite() {
        if sample_weights.is_null() {
            atomic_cas(error, 0, RESIDENT_ENERGY);
        } else {
            *sample_weights.at(w) = 0.0;
        }
    }
}
