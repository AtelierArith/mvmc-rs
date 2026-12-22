//! Projection counts and full Pfaffian endpoints for fluctuating sectors.

use super::*;

/// Real projection terms followed by the DH2/DH4 descriptor. Keep integer
/// counts until the ordered dot product, as in C v1.5.0 MakeProjCnt.
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub terms: *const i32,
    pub nterms: i32,
    pub parameters: *const f64,
    pub delta: *mut i32,
    pub nproj: i32,
    pub ns: i32,
    pub spin_offset: i32,
}

impl Projection {
    pub(super) unsafe fn term(&self, t: i32) -> [i32; 3] {
        *self.terms.at(3 * t as usize).cast()
    }

    pub(super) unsafe fn count(&self, occ: *const i32, [p, i, j]: [i32; 3]) -> i32 {
        let up = |k: i32| *occ.at(k);
        let down = |k: i32| *occ.at(k + self.ns);
        if i == j {
            // Equal site indices denote a Gutzwiller term.
            up(i) * down(i)
        } else if p >= self.spin_offset {
            (up(i) - down(i)) * (up(j) - down(j))
        } else {
            (up(i) + down(i) - 1) * (up(j) + down(j) - 1)
        }
    }

    pub(super) unsafe fn dh_size(&self) -> i32 {
        let header = self.terms.at(3 * self.nterms as usize);
        (*header + *header.at(1)) * self.ns
    }

    pub(super) unsafe fn dh_index(&self, occ: *const i32, k: i32) -> i32 {
        let header = self.terms.at(3 * self.nterms as usize);
        resident_dh_index(
            ResidentOcc {
                o: occ,
                nsite: self.ns,
            },
            header.at(3),
            *header,
            *header.at(1),
            self.ns,
            *header.at(2),
            k,
        )
    }

    /// A null previous occupation asks for LogProjVal itself at measurement.
    pub(super) unsafe fn ratio(&self, old: *const i32, new: *const i32) -> f64 {
        for p in block_range(0, self.nproj) {
            *self.delta.at(p) = 0;
        }
        sync();
        for t in block_range(0, self.nterms) {
            let term = self.term(t);
            let before = if old.is_null() {
                0
            } else {
                self.count(old, term)
            };
            atomic_add(self.delta.at(term[0]), self.count(new, term) - before);
        }
        for k in block_range(0, self.dh_size()) {
            let before = if old.is_null() {
                -1
            } else {
                self.dh_index(old, k)
            };
            let after = self.dh_index(new, k);
            if before >= 0 {
                atomic_sub(self.delta.at(before), 1);
            }
            if after >= 0 {
                atomic_add(self.delta.at(after), 1);
            }
        }
        sync();
        let mut ratio = 0.;
        if tid() == 0 {
            for p in 0..self.nproj {
                ratio += *self.parameters.at(p) * *self.delta.at(p) as f64;
            }
        }
        ratio
    }
}

/// Symmetry restrictions are applied *after* summation. They must not
/// conceal nonfinite amplitudes on any of the projection planes.
#[derive(Clone, Copy)]
pub(super) struct Symmetry {
    pub orbitals: i32,
    pub empty_zero: i32,
    pub spin: i32,
    pub triplet: i32,
}

impl Symmetry {
    unsafe fn apply(&self, ip: Complex, occ: *const i32, n: i32) -> Complex {
        if !rc_finite(ip) {
            return ip;
        }
        if self.empty_zero != 0 && (n == 0 || n == self.orbitals) {
            return rc(0., 0.);
        }
        // -2 is general, -1 antiparallel without spin integration, and
        // S >= 0 selects the Gauss-Legendre projection. See Wave::forbidden.
        if self.spin >= -1 {
            let ns = self.orbitals / 2;
            let (mut up, mut singles) = (0, 0);
            for i in 0..ns {
                up += *occ.at(i);
                singles += (*occ.at(i) != *occ.at(i + ns)) as i32;
            }
            if 2 * up != n
                || singles < 2 * self.spin
                || (self.triplet != 0 && (n / 2) % 2 != self.spin % 2)
            {
                return rc(0., 0.);
            }
        }
        ip
    }
}

#[derive(Clone, Copy)]
pub(super) struct Wave {
    pub slater: *const Complex,
    pub matrix: *mut Complex,
    pub weights: *const Complex,
    pub planes: i32,
    pub symmetry: Symmetry,
}

pub(super) unsafe fn plane(
    labels: *const i32,
    n: i32,
    slater: *const Complex,
    orbitals: i32,
    matrix: *mut Complex,
    q: i32,
) -> Complex {
    let vectors = matrix.at(orbitals as usize * orbitals as usize);
    rc_gather(matrix, labels, n, -1, -1, slater, q, orbitals);
    if n == 0 {
        rc(1., 0.)
    } else {
        rc_block_pfaffian(matrix, n, vectors, vectors.at(n))
    }
}

impl Wave {
    /// Sum in the C projection order with one scratch plane. The resident
    /// gather reads -S[col, row] = S[row, col], including the (-1)^(n/2) sign.
    pub(super) unsafe fn ip(&self, labels: *const i32, occ: *const i32, n: i32) -> Complex {
        let mut ip = rc(0., 0.);
        for q in 0..self.planes {
            let pf = plane(
                labels,
                n,
                self.slater,
                self.symmetry.orbitals,
                self.matrix,
                q,
            );
            ip = ip + *self.weights.at(q) * pf;
            sync();
        }
        self.symmetry.apply(ip, occ, n)
    }

    pub(super) unsafe fn row_ip(&self, row: *const i32, n: i32) -> Complex {
        self.ip(row.at(1), row.at(1 + self.symmetry.orbitals), n)
    }
}

unsafe fn write_endpoint(out: *mut f64, side: usize, ip: Complex) {
    *out.at(2 * side) = log(rc_abs(ip));
    *out.at(2 * side + 1) = atan2(ip.im, ip.re);
}

/// One block per walker. No inverse is needed, even for singular candidates.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_general_endpoints(
    current: *const i32,
    candidate: *const i32,
    slater: *const Complex,
    terms: *const i32,
    parameters: *const f64,
    difference: *mut i32,
    scratch: *mut Complex,
    endpoints: *mut f64,
    orbitals: i32,
    nterms: i32,
    nproj: i32,
    spin_offset: i32,
    weights: *const Complex,
    planes: i32,
    empty_zero: i32,
    spin: i32,
    triplet: i32,
) {
    let w = bid() as usize;
    let offset = row_offset(w, orbitals);
    let from = current.at(offset);
    let to = candidate.at(offset);
    let projection = Projection {
        terms,
        nterms,
        parameters,
        delta: difference.at(w * nproj as usize),
        nproj,
        ns: orbitals / 2,
        spin_offset,
    };
    let ratio = projection.ratio(from.at(1 + orbitals), to.at(1 + orbitals));
    let out = endpoints.at(5 * w);
    if tid() == 0 {
        *out.at(4) = ratio;
    }
    let wave = Wave {
        slater,
        matrix: scratch.at(plane_offset(w, orbitals)),
        weights,
        planes,
        symmetry: Symmetry {
            orbitals,
            empty_zero,
            spin,
            triplet,
        },
    };
    for side in 0..2 {
        let row = if side == 0 { from } else { to };
        let ip = wave.row_ip(row, *row);
        if tid() == 0 {
            write_endpoint(out, side, ip);
        }
    }
}

/// Partition projection planes as in C VMCMakeSampleGC. Each walker owns
/// a column of endpoint pairs in its rank's slice of the exchange buffer.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_split_planes(
    current: *const i32,
    candidate: *const i32,
    slater: *const Complex,
    scratch: *mut Complex,
    packet: *mut Complex,
    orbitals: i32,
    first: i32,
    end: i32,
) {
    let w = bid() as usize;
    let offset = row_offset(w, orbitals);
    let matrix = scratch.at(plane_offset(w, orbitals));
    for side in 0..2 {
        let row = if side == 0 { current } else { candidate }.at(offset);
        for q in first..end {
            let pf = plane(row.at(1), *row, slater, orbitals, matrix, q);
            if tid() == 0 {
                *packet.at(2 * split_owned_slot(q, first, end) + side) = pf;
            }
            sync();
        }
    }
}

/// Reproduce the original plane order, including phases of zero endpoints.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_split_reduce(
    current: *const i32,
    candidate: *const i32,
    packet: *const Complex,
    terms: *const i32,
    parameters: *const f64,
    difference: *mut i32,
    endpoints: *mut f64,
    orbitals: i32,
    nterms: i32,
    nproj: i32,
    spin_offset: i32,
    weights: *const Complex,
    planes: i32,
    cut: i32,
    empty_zero: i32,
    spin: i32,
    triplet: i32,
) {
    let w = bid() as usize;
    let offset = row_offset(w, orbitals);
    let from = current.at(offset);
    let to = candidate.at(offset);
    let projection = Projection {
        terms,
        nterms,
        parameters,
        delta: difference.at(w * nproj as usize),
        nproj,
        ns: orbitals / 2,
        spin_offset,
    };
    let ratio = projection.ratio(from.at(1 + orbitals), to.at(1 + orbitals));
    if tid() != 0 {
        return;
    }
    let out = endpoints.at(5 * w);
    *out.at(4) = ratio;
    let symmetry = Symmetry {
        orbitals,
        empty_zero,
        spin,
        triplet,
    };
    for side in 0..2 {
        let row = if side == 0 { from } else { to };
        let mut ip = rc(0., 0.);
        for q in 0..planes {
            let pf = *packet.at(2 * split_plane_slot(q, cut, planes) + side);
            ip = ip + *weights.at(q) * pf;
        }
        write_endpoint(out, side, symmetry.apply(ip, row.at(1 + orbitals), *row));
    }
}
