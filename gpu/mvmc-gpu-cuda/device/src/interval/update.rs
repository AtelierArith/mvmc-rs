//! Immediate inverse updates on real walkers. All groups participate in
//! every block barrier, including inactive groups of the last tile.

use super::*;

pub(super) struct Group {
    pub(super) first: i32,
    pub(super) stride: i32,
    pub(super) v1: *mut f64,
    pub(super) v2: *mut f64,
    pub(super) v3: *mut f64,
    pub(super) v4: *mut f64,
    pub(super) scalar: *mut f64,
    pub(super) table: *const f64,
    pub(super) rs: *const i32,
    pub(super) n: i32,
    pub(super) n2: i32,
}

impl Group {
    #[inline(always)]
    fn items(&self) -> impl Iterator<Item = i32> {
        strided(self.first, self.n, self.stride)
    }

    /// Rank-two update for a single hop. Keep products rounded separately
    /// and contract in ascending column order.
    #[inline(always)]
    pub(super) unsafe fn hop(&self, inv: *mut f64, qp: i32, slot: i32, active: bool) {
        let Self {
            v1,
            v2,
            v3,
            n,
            rs,
            table,
            n2,
            ..
        } = *self;
        if active {
            for j in self.items() {
                *v3.at(j) = slater(table, qp, *rs.at(slot), *rs.at(j), n2);
            }
        }
        sync();
        if active {
            for i in self.items() {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += -*inv.at(j * n + i) * *v3.at(j);
                }
                *v1.at(i) = acc;
            }
        }
        sync();
        if active {
            let scale = -1.0 / *v1.at(slot);
            for i in self.items() {
                *v2.at(i) = *inv.at(slot * n + i) * scale;
            }
        }
        sync();
        if active {
            let lane = self.first % 32;
            for i in (self.first / 32..n).step_by((self.stride / 32) as usize) {
                let x = *v1.at(i);
                let y = *v2.at(i);
                for j in (lane..n).step_by(32) {
                    let p = inv.at(i * n + j);
                    let mut value = *p;
                    value += x * *v2.at(j) - *v1.at(j) * y;
                    if j == slot {
                        value -= y;
                    }
                    if i == slot {
                        value += *v2.at(j);
                    }
                    *p = value;
                }
            }
        }
        sync();
    }

    /// Dot each inverse column with the two post-move Slater rows. During
    /// the update only, C uses the old (a,b) entry in the first vector.
    #[inline(always)]
    unsafe fn exchange_columns<const UPDATE: bool>(
        &self,
        inv: *const f64,
        qp: i32,
        m: Proposal,
        active: bool,
    ) -> f64 {
        let Self {
            v1,
            v2,
            v3,
            v4,
            n,
            rs,
            table,
            n2,
            ..
        } = *self;
        if active {
            for j in self.items() {
                *v1.at(j) = slater(table, qp, m.to, *rs.at(j), n2);
                *v2.at(j) = slater(table, qp, m.pto, *rs.at(j), n2);
            }
        }
        sync();
        if UPDATE {
            if active && self.first == 0 {
                *v1.at(m.partner) = slater(table, qp, m.from, m.pfrom, n2);
            }
            sync();
        }
        if active {
            for i in self.items() {
                let col = inv.at(i * n);
                let mut p = 0.0;
                let mut q = 0.0;
                for j in 0..n {
                    p += *col.at(j) * *v1.at(j);
                    q += *col.at(j) * *v2.at(j);
                }
                *v3.at(i) = p;
                *v4.at(i) = q;
            }
        }
        sync();
        let mut bma = 0.0;
        if active && self.first == 0 {
            for i in 0..n {
                bma += *v2.at(i) * *v3.at(i);
            }
        }
        bma
    }

    /// C calculateNewPfMTwo_child_real.
    #[inline(always)]
    pub(super) unsafe fn exchange_ratio(
        &self,
        inv: *const f64,
        qp: i32,
        m: Proposal,
        active: bool,
        pf: *const f64,
        candidate: *mut f64,
    ) {
        let bma = self.exchange_columns::<false>(inv, qp, m, active);
        if active && self.first == 0 {
            let (a, b) = (m.slot, m.partner);
            let inv_ab = *inv.at(a * self.n + b);
            let ratio = inv_ab * *self.v2.at(a) + inv_ab * bma + *self.v3.at(a) * *self.v4.at(b)
                - *self.v3.at(b) * *self.v4.at(a);
            *candidate.at(qp) = ratio * *pf.at(qp);
        }
        sync();
    }

    /// C updateMAllTwo_child_real. The two row buffers are reused as S and T
    /// only after the leader has finished reading B.
    #[inline(always)]
    pub(super) unsafe fn exchange(&self, inv: *mut f64, qp: i32, m: Proposal, active: bool) {
        let bma = self.exchange_columns::<true>(inv, qp, m, active);
        let (ma, mb) = (m.slot, m.partner);
        let Self {
            v1: s,
            v2: t,
            v3: p,
            v4: q,
            n,
            ..
        } = *self;
        if active && self.first == 0 {
            *self.scalar = -bma - *t.at(ma);
        }
        sync();
        let (mut a, mut b, mut c, mut d, mut e, mut f) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut det, mut reciprocal) = (0.0, 0.0);
        if active {
            a = -*p.at(ma);
            b = *p.at(mb);
            c = *q.at(ma);
            d = -*q.at(mb);
            e = *self.scalar;
            f = *inv.at(ma * n + mb);
            det = a * d - b * c - e * f;
            reciprocal = 1.0 / det;
            for i in self.items() {
                *s.at(i) = reciprocal * *inv.at(ma * n + i);
                *t.at(i) = reciprocal * *inv.at(mb * n + i);
            }
        }
        sync();
        if active {
            for i in self.items() {
                let (pi, qi, si, ti) = (*p.at(i), *q.at(i), *s.at(i), *t.at(i));
                let col = inv.at(i * n);
                for j in 0..n {
                    let (pj, qj, sj, tj) = (*p.at(j), *q.at(j), *s.at(j), *t.at(j));
                    *col.at(j) += a * (qi * tj - qj * ti)
                        + b * (qi * sj - qj * si)
                        + c * (pi * tj - pj * ti)
                        + d * (pi * sj - pj * si)
                        + e * det * (si * tj - sj * ti)
                        + f * reciprocal * (pi * qj - qi * pj);
                }
                *col.at(ma) += -c * ti - d * si - f * reciprocal * qi;
                *col.at(mb) += -a * ti - b * si + f * reciprocal * pi;
            }
        }
        sync();
        if active {
            for j in self.items() {
                let (pj, qj, sj, tj) = (*p.at(j), *q.at(j), *s.at(j), *t.at(j));
                *inv.at(ma * n + j) += c * tj + d * sj + f * reciprocal * qj;
                *inv.at(mb * n + j) += a * tj + b * sj - f * reciprocal * pj;
            }
        }
        sync();
        if active && self.first == 0 {
            *inv.at(ma * n + mb) += f * reciprocal;
            *inv.at(mb * n + ma) -= f * reciprocal;
        }
        sync();
    }
}
