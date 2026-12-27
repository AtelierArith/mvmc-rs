//! First power-Lanczos step for explicit spins, mVMC v1.5.0
//! lslocgrn_fsz.c and lslocgrn_bf_fsz.c.
use super::{calculate_hamiltonian_diagonal as diagonal, green_func1_fsz_impl, NodalContext};
use crate::sampling::projection::{log_proj_ratio, make_proj_cnt};
use crate::state::{ThreadedPfaPackWorkspace, VmcOptimizationState};
use num_complex::Complex64 as C;

impl NodalContext<'_> {
    pub(crate) fn fsz_h2(&self, h1: C, spins: &[i64]) -> C {
        let data = self.data;
        let ns = data.modpara.nsite as usize;
        let nq = self.state.slater_matrix.pf_m.len();
        let complex = self.state.all_complex;
        let bf = data.backflow.is_some();
        let mut work = VmcOptimizationState::zeros(
            ns,
            spins.len() / 2,
            self.ele_proj_cnt.len(),
            0,
            nq,
            0,
            complex,
            true,
        );
        if !bf {
            work.slater_matrix
                .slater_elm
                .clone_from(&self.state.slater_matrix.slater_elm);
            work.slater_matrix
                .slater_elm_real
                .clone_from(&self.state.slater_matrix.slater_elm_real);
        }
        let pool = ThreadedPfaPackWorkspace::new(spins.len(), 1);
        let mut h2 = h1 * diagonal(self.ele_num, data);
        let factors = |t: &mvmc_expert_parsers::TransferTerm| {
            [
                t.site1 as usize,
                t.spin1.as_code() as usize,
                t.site2 as usize,
                t.spin2.as_code() as usize,
            ]
        };
        for term in &data.transfer_terms {
            let hop = factors(term);
            let [i, s, j, t] = hop;
            let (dst, src) = (i + s * ns, j + t * ns);
            if dst == src {
                if self.ele_num[dst] != 0 {
                    h2 -= term.value * h1;
                }
                continue;
            }
            if self.ele_num[dst] != 0 || self.ele_num[src] == 0 {
                continue;
            }
            // Branch on the Pfaffian alone, before multiplying the projection factor.
            let green = if complex || bf {
                green_func1_fsz_impl::<true, false, true>
            } else {
                green_func1_fsz_impl::<true, true, true>
            };
            let pf = green(
                i,
                j,
                s as u8,
                t as u8,
                self.ip,
                data,
                self.state,
                self.ele_idx,
                self.ele_cfg,
                self.ele_num,
                self.ele_proj_cnt,
                spins,
            );
            let mut num = self.ele_num.to_vec();
            num[src] = 0;
            num[dst] = 1;
            let mut cnt = vec![0; self.ele_proj_cnt.len()];
            make_proj_cnt(&mut cnt, &num, data);
            let ratio = log_proj_ratio(&cnt, self.ele_proj_cnt, data).exp();
            let outer = if pf.norm() > 1e-12 {
                // The saved state must survive all virtual moves, including singular ones.
                let mut idx = self.ele_idx.to_vec();
                let mut cfg = self.ele_cfg.to_vec();
                let mut spn = spins.to_vec();
                let slot = cfg[src] as usize;
                cfg[dst] = cfg[src];
                cfg[src] = -1;
                idx[slot] = i as i64;
                spn[slot] = s as i64;
                let rebuilt = if bf {
                    crate::backflow::fsz::evaluate(
                        data,
                        &idx,
                        &num,
                        &spn,
                        true,
                        Some(&mut work.slater_matrix),
                    )
                    .map(|_| ())
                } else {
                    crate::run::refresh_fsz_observation_matrix(
                        data,
                        &mut work.slater_matrix,
                        complex,
                        &idx,
                        &spn,
                        &pool,
                    )
                };
                if rebuilt.is_err() {
                    return C::new(f64::NAN, 0.);
                }
                let ip = if complex || bf {
                    super::calculate_ip_complex(&work.slater_matrix.pf_m, 0, nq, data)
                } else {
                    C::from(super::calculate_ip_real(
                        &work.slater_matrix.pf_m_real,
                        0,
                        nq,
                        data,
                    ))
                };
                let energy = super::calculate_local_energy_fsz(
                    ip, data, &mut work, &idx, &cfg, &num, &cnt, &spn,
                );
                energy * crate::c_complex::divide(ratio * ip, self.ip).conj()
            } else {
                // At a node H can still connect the moved configuration to a nonzero one.
                let mut value = ratio * pf * diagonal(&num, data);
                for inner in &data.transfer_terms {
                    value -= inner.value * self.n_body(&[factors(inner), hop], Some(spins));
                }
                value
            };
            h2 -= term.value * outer;
        }
        h2
    }
}
