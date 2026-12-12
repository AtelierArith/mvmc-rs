//! C 1.5.0 locgrn_fsz.c GreenFuncN_fsz. Ordered products use the same
//! anticommutation rules and Pfaffian update as the normal orbital kernel.
//! FSZ allows each creation and annihilation to carry a different spin.

use super::{
    green_func1_fsz, green_func1_fsz_complex, green_func2_fsz, green_func2_fsz_complex,
    NodalContext,
};
use num_complex::Complex64;

impl NodalContext<'_> {
    /// C dispatches orders one and two to the ordinary FSZ kernels, also
    /// when those orders are reached by simplifying a longer product.
    pub(super) fn fsz_reduced(
        &self,
        create: &[usize],
        annihilate: &[usize],
        spins: &[i64],
    ) -> Complex64 {
        let ns = self.data.modpara.nsite as usize;
        let spin = |x: usize| (x / ns) as u8;
        match (create, annihilate) {
            (&[i], &[j]) => {
                let one = if self.data.has_rbm_terms() {
                    green_func1_fsz
                } else {
                    green_func1_fsz_complex
                };
                one(
                    i % ns,
                    j % ns,
                    spin(i),
                    spin(j),
                    self.ip,
                    self.data,
                    self.state,
                    self.ele_idx,
                    self.ele_cfg,
                    self.ele_num,
                    self.ele_proj_cnt,
                    spins,
                )
            }
            (&[i, k], &[j, l]) => {
                let two = if self.data.has_rbm_terms() {
                    green_func2_fsz
                } else {
                    green_func2_fsz_complex
                };
                two(
                    i % ns,
                    j % ns,
                    k % ns,
                    l % ns,
                    spin(i),
                    spin(j),
                    spin(k),
                    spin(l),
                    self.ip,
                    self.data,
                    self.state,
                    self.ele_idx,
                    self.ele_cfg,
                    self.ele_num,
                    self.ele_proj_cnt,
                    spins,
                )
            }
            _ => Complex64::ZERO,
        }
    }
}
