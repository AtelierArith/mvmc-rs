//! Classical second power-Lanczos step in C mVMC 1.5.0. Keep Green
//! functions relative to the original sample, including paths that pass
//! through a node where factoring the ratio into two quotients would fail.
use super::{calculate_hamiltonian_diagonal, lanczos_nodal::Reduced, spin_code, NodalContext};
use num_complex::Complex64;

impl NodalContext<'_> {
    pub(crate) fn third_power(&self, h1: Complex64, h2: Complex64) -> Complex64 {
        if self.data.modpara.nex_update_path == 2 {
            return self.exchange_power();
        }
        // lslocgrn.c CalculateLS2LocalPower. Expand H on the left with
        // calHCA2/calHCACA2 so singular intermediate sectors need no inverse.
        let ns = self.data.modpara.nsite as usize;
        let mut h3 = calculate_hamiltonian_diagonal(self.ele_num, self.data) * h2;
        let mut num = self.ele_num.to_vec();
        for a in &self.data.transfer_terms {
            let (i, j, s) = (a.site1 as usize, a.site2 as usize, spin_code(a.spin2));
            let (dst, src) = (i + s as usize * ns, j + s as usize * ns);
            let hca = match self.plan_hca(i, j, s) {
                Reduced::Zero => continue,
                Reduced::H1(_) => h1,
                Reduced::Hop { .. } => self.cal_hca2(i, j, s),
                Reduced::General => unreachable!(),
            };
            num[src] = 0;
            num[dst] = 1;
            let diagonal = calculate_hamiltonian_diagonal(&num, self.data);
            num[dst] = 0;
            num[src] = 1;
            let mut inner = Complex64::ZERO;
            for b in &self.data.transfer_terms {
                let (k, l, t) = (b.site1 as usize, b.site2 as usize, spin_code(b.spin2));
                let value = match self.plan_hcaca(k, l, i, j, t, s) {
                    Reduced::Zero => continue,
                    Reduced::H1(sign) => sign * h1,
                    Reduced::Hop { sign, ri, rj, s } => sign * self.cal_hca2(ri, rj, s),
                    Reduced::General => self.cal_hcaca2(k, l, i, j, t, s),
                };
                inner -= b.value * value;
            }
            h3 -= a.value * (diagonal * hca + inner);
        }
        h3
    }

    // lslocgrn_heisenberg.c composes the rightmost bond first. Each
    // intermediate has exactly one spin per site. Group terms according
    // to the number of exchanges and insert diagonal energies in all gaps.
    fn exchange_power(&self) -> Complex64 {
        let v0 = calculate_hamiltonian_diagonal(self.ele_num, self.data);
        let mut h3 = v0 * v0 * v0;
        let mut ops = [[0; 4]; 6];
        self.exchanges(self.ele_num, |ja, a, na| {
            ops[4..].copy_from_slice(&a);
            let va = calculate_hamiltonian_diagonal(na, self.data);
            h3 += ja * (v0 * v0 + v0 * va + va * va) * self.n_body(&ops[4..], None);
            self.exchanges(na, |jb, b, nb| {
                ops[2..4].copy_from_slice(&b);
                let vb = calculate_hamiltonian_diagonal(nb, self.data);
                h3 += jb * ja * (v0 + va + vb) * self.n_body(&ops[2..], None);
                self.exchanges(nb, |jc, c, _| {
                    ops[..2].copy_from_slice(&c);
                    h3 += jc * jb * ja * self.n_body(&ops, None);
                });
            });
        });
        h3
    }

    fn exchanges(&self, num: &[i64], mut visit: impl FnMut(f64, [[usize; 4]; 2], &[i64])) {
        let ns = num.len() / 2;
        let mut next = num.to_vec();
        for term in &self.data.exchange_terms {
            let (i, j) = (term.site1 as usize, term.site2 as usize);
            if i >= ns || j >= ns || num[i] == num[j] {
                continue;
            }
            let s = num[j + ns] as usize;
            next.swap(i, j);
            next.swap(i + ns, j + ns);
            visit(term.value, [[i, s, j, s], [j, 1 - s, i, 1 - s]], &next);
            next.swap(i, j);
            next.swap(i + ns, j + ns);
        }
    }
}
