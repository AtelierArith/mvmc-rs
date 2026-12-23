//! C's `|g| <= 1e-12` branch of the Lanczos operators (`calHCA2`, `calHCACA2`; issue #481).
//!
//! `calHCA`/`calHCACA` (`extern/mVMC-1.4.0/src/mVMC/lslocgrn{,_real}.c`) evaluate
//! `<psi|H C_is A_js|x>/<psi|x>` as `<psi|x'>/<psi|x> * <psi|H|x'>/<psi|x'>` (`calHCA1`,
//! `calHCACA1`) only while the hopped Pfaffian ratio `g = checkGF1/checkGF2` is above `1e-12` in
//! magnitude. For a nodal hop (`|g| <= 1e-12`, e.g. the hopped configuration has weight zero)
//! the ratio form is useless and C expands the Hamiltonian instead,
//!
//! ```text
//! <psi|H CA|x>/<psi|x> = g' H0(x') + sum_terms  coef * <psi| (term) CA |x>/<psi|x>
//! ```
//!
//! with the one-, two- and n-body Green functions of the unhopped configuration `x`
//! (`GreenFunc1/2/N`). This module ports `checkGF1/2`, `GreenFuncN` (with its operator
//! reductions and the `calculateNewPfMN` Pfaffian) and `calHCA2/calHCACA2`, in C's operation
//! term order for one thread (the OpenMP `reduction(+:v)` of the term loops is the serial running
//! sum `myValue`, then `val += v`). The child Pfaffian contracts all moved columns together,
//! which can reassociate each electron-slot sum. The support decision still uses `checkGF1/2`.
//!
//! Real wavefunctions use the real kernels (no RBM, real quotient); complex ones use C's complex
//! conventions (`GreenFunc*` return `conj(z/ip)`). C 1.5.0 uses the same
//! `2n` Pfaffian for normal and explicit-spin N-body updates.

use num_complex::Complex64;

use super::*;

/// C's threshold between the ratio form and the Hamiltonian expansion.
pub(super) const NODAL_THRESHOLD: f64 = 1.0e-12;

/// The unhopped configuration and tables the Green functions of one sample read.
pub(crate) struct NodalContext<'a> {
    pub data: &'a ExpertModeData,
    pub state: &'a VmcOptimizationState,
    pub ele_idx: &'a [i64],
    pub ele_cfg: &'a [i64],
    pub ele_num: &'a [i64],
    pub ele_proj_cnt: &'a [i64],
    pub ip: Complex64,
}

impl NodalContext<'_> {
    fn n_site(&self) -> usize {
        self.data.modpara.nsite.max(0) as usize
    }

    fn n_elec(&self) -> usize {
        self.data.modpara.nelec.max(0) as usize
    }

    fn is_real(&self) -> bool {
        !self.state.slater_matrix.pf_m_real.is_empty()
    }

    pub(super) fn green1(&self, ri: usize, rj: usize, spin: u8) -> Complex64 {
        green_func1_impl::<false, false, true>(
            ri,
            rj,
            spin,
            spin,
            self.ip,
            self.data,
            self.state,
            self.ele_idx,
            self.ele_cfg,
            self.ele_num,
            self.ele_proj_cnt,
            &mut GreenScratch::default(),
            &mut CTimer::<false>::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn green2(&self, ri: usize, rj: usize, rk: usize, rl: usize, s: u8, t: u8) -> Complex64 {
        green_func2_impl::<true>(
            ri,
            rj,
            rk,
            rl,
            s,
            t,
            self.ip,
            self.data,
            self.state,
            self.ele_idx,
            self.ele_cfg,
            self.ele_num,
            self.ele_proj_cnt,
        )
    }

    /// `|z/ip|` of the Pfaffian of the configuration with the listed `(electron slot, site)`
    /// hops (no projection factor), via the rank-one / rank-two update formulas.
    fn pfaffian_ratio(&self, hops: &[(usize, usize)]) -> f64 {
        let n_site = self.n_site();
        let n_elec = self.n_elec();
        let n_qp = self.state.slater_matrix.pf_m.len();
        let mut new_idx = self.ele_idx.to_vec();
        for &(slot, site) in hops {
            new_idx[slot] = site as i64;
        }
        let slater = &self.state.slater_matrix;
        let split = |slot: usize| (slot % n_elec, (slot / n_elec) as u8);
        if self.is_real() {
            let mut pf_new = vec![0.0_f64; n_qp];
            match hops {
                [(slot, _)] => {
                    let (ma, spin) = split(*slot);
                    calculate_new_pf_m2_real_flat(
                        ma,
                        spin,
                        &mut pf_new,
                        &new_idx,
                        &slater.slater_elm_real,
                        slater.inv_m_real.as_slice(),
                        slater.inv_m_real.qp_stride(),
                        &slater.pf_m_real,
                        0,
                        n_qp,
                        n_site,
                        n_elec,
                    );
                }
                [(first, _), (second, _)] => {
                    let (ma, sa) = split(*first);
                    let (mb, sb) = split(*second);
                    calculate_new_pf_m_two2_real_flat::<true>(
                        ma,
                        sa,
                        mb,
                        sb,
                        &mut pf_new,
                        &new_idx,
                        &slater.slater_elm_real,
                        slater.inv_m_real.as_slice(),
                        slater.inv_m_real.qp_stride(),
                        &slater.pf_m_real,
                        0,
                        n_qp,
                        n_site,
                        n_elec,
                    );
                }
                _ => unreachable!("checkGF takes one or two hops"),
            }
            let z = calculate_ip_real(&pf_new, 0, n_qp, self.data);
            (z / self.ip.re).abs()
        } else {
            let mut pf_new = vec![Complex64::new(0.0, 0.0); n_qp];
            match hops {
                [(slot, _)] => {
                    let (ma, spin) = split(*slot);
                    calculate_new_pf_m2_complex_flat(
                        ma,
                        spin,
                        &mut pf_new,
                        &new_idx,
                        &slater.slater_elm,
                        slater.inv_m.as_slice(),
                        slater.inv_m.qp_stride(),
                        &slater.pf_m,
                        0,
                        n_qp,
                        n_site,
                        n_elec,
                    );
                }
                [(first, _), (second, _)] => {
                    let (ma, sa) = split(*first);
                    let (mb, sb) = split(*second);
                    calculate_new_pf_m_two2_complex_flat(
                        ma,
                        sa,
                        mb,
                        sb,
                        &mut pf_new,
                        &new_idx,
                        &slater.slater_elm,
                        slater.inv_m.as_slice(),
                        slater.inv_m.qp_stride(),
                        &slater.pf_m,
                        0,
                        n_qp,
                        n_site,
                        n_elec,
                    );
                }
                _ => unreachable!("checkGF takes one or two hops"),
            }
            let z = calculate_ip_complex(&pf_new, 0, n_qp, self.data);
            crate::c_complex::divide(z, self.ip).norm()
        }
    }

    /// C `checkGF1`: `|<psi|x'>/<psi|x>| ` of the single hop `rj -> ri` (no projection).
    fn check_gf1(&self, ri: usize, rj: usize, s: u8) -> f64 {
        let n_site = self.n_site();
        let mj = self.ele_cfg[rj + s as usize * n_site] as usize;
        let slot = mj + s as usize * self.n_elec();
        self.pfaffian_ratio(&[(slot, ri)])
    }

    /// C `checkGF2`: the same for the hops `rl -> rk` (spin `t`) and `rj -> ri` (spin `s`).
    #[allow(clippy::too_many_arguments)]
    fn check_gf2(&self, ri: usize, rj: usize, rk: usize, rl: usize, s: u8, t: u8) -> f64 {
        let n_site = self.n_site();
        let n_elec = self.n_elec();
        let mj = self.ele_cfg[rj + s as usize * n_site] as usize;
        let ml = self.ele_cfg[rl + t as usize * n_site] as usize;
        self.pfaffian_ratio(&[
            (ml + t as usize * n_elec, rk),
            (mj + s as usize * n_elec, ri),
        ])
    }

    pub(super) fn add_n_body_energy(&self, energy: &mut Complex64, spins: Option<&[i64]>) {
        for (factors, coefficient) in &self.data.n_body_inter_all {
            *energy += *coefficient * self.n_body(factors, spins);
        }
    }

    pub(crate) fn n_body(&self, factors: &[[usize; 4]], spins: Option<&[i64]>) -> Complex64 {
        let ns = self.n_site();
        let (mut create, mut annihilate) = factors
            .iter()
            .map(|&[i, s, j, t]| (i + s * ns, j + t * ns))
            .unzip();
        self.green_n(&mut create, &mut annihilate, spins)
    }

    /// C `GreenFuncN`: `<phi| c1 a1 c2 a2 ... cn an |x>/<phi|x>` for creation/annihilation
    /// spin-orbital indices `rsi[k]`/`rsj[k]`.
    fn green_n(
        &self,
        rsi: &mut Vec<usize>,
        rsj: &mut Vec<usize>,
        spins: Option<&[i64]>,
    ) -> Complex64 {
        let n_site = self.n_site();
        let zero = Complex64::new(0.0, 0.0);
        // Expert inputs can contain arbitrarily long products. Reduce
        // iteratively so repeated number operators do not grow the stack.
        let mut sign = 1.0;
        'reduce: loop {
            let n = rsi.len();
            for k in 0..n {
                if spins.is_none() && rsi[k] / n_site != rsj[k] / n_site {
                    return zero;
                }
            }
            if let Some(spins) = spins {
                if n <= 2 {
                    return sign * self.fsz_reduced(rsi, rsj, spins);
                }
            }
            match n {
                0 => return zero,
                1 => {
                    return sign
                        * self.green1(rsi[0] % n_site, rsj[0] % n_site, (rsi[0] / n_site) as u8)
                }
                2 => {
                    return sign
                        * self.green2(
                            rsi[0] % n_site,
                            rsj[0] % n_site,
                            rsi[1] % n_site,
                            rsj[1] % n_site,
                            (rsi[0] / n_site) as u8,
                            (rsi[1] / n_site) as u8,
                        )
                }
                _ => {}
            }
            // Reduction.
            for k in (0..n).rev() {
                let mut rsk = rsj[k];
                for l in (k + 1)..n {
                    if rsk == rsi[l] {
                        rsj[k] = rsj[l];
                        rsi.remove(l);
                        rsj.remove(l);
                        continue 'reduce;
                    }
                    if rsk == rsj[l] {
                        return zero;
                    }
                }
                if self.ele_num[rsk] == 0 {
                    return zero;
                }
                rsk = rsi[k];
                if rsk == rsj[k] {
                    rsi.remove(k);
                    rsj.remove(k);
                    continue 'reduce;
                }
                for l in (k + 1)..n {
                    if rsk == rsi[l] {
                        return zero;
                    }
                    if rsk == rsj[l] {
                        rsi[k] = rsi[l];
                        rsi.remove(l);
                        rsj.remove(l);
                        sign = -sign;
                        continue 'reduce;
                    }
                }
                if self.ele_num[rsk] == 1 {
                    return zero;
                }
            }
            return sign * self.green_n_hopped(rsi, rsj, spins);
        }
    }

    /// The tail of `GreenFuncN` after the reductions: all `n` hops at once and the
    /// `calculateNewPfMN` Pfaffian of every QP.
    fn green_n_hopped(&self, rsi: &[usize], rsj: &[usize], spins: Option<&[i64]>) -> Complex64 {
        let n_site = self.n_site();
        let n_elec = self.n_elec();
        let n = rsi.len();
        let n_qp = self.state.slater_matrix.pf_m.len();
        let mut new_idx = self.ele_idx.to_vec();
        let mut new_num = self.ele_num.to_vec();
        let mut new_spins = spins.map(<[i64]>::to_vec);
        let mut msj = Vec::with_capacity(n);
        for k in 0..n {
            let ri = rsi[k] % n_site;
            let sj = rsj[k] / n_site;
            let mj = self.ele_cfg[rsj[k]];
            if mj < 0 {
                return Complex64::new(0.0, 0.0);
            }
            let slot = if let Some(spins) = &mut new_spins {
                // C GreenFuncN_fsz stores an absolute electron index in EleCfg.
                spins[mj as usize] = (rsi[k] / n_site) as i64;
                mj as usize
            } else {
                mj as usize + sj * n_elec
            };
            msj.push(slot);
            new_idx[slot] = ri as i64;
            new_num[rsj[k]] = 0;
            new_num[rsi[k]] = 1;
        }
        if !super::sector_allowed(self.data, &new_num) {
            return Complex64::ZERO;
        }
        let mut proj_new = vec![0_i64; self.ele_proj_cnt.len()];
        crate::sampling::projection::make_proj_cnt(&mut proj_new, &new_num, self.data);
        let log_ratio =
            crate::sampling::projection::log_proj_ratio(&proj_new, self.ele_proj_cnt, self.data);
        // FSZ NBodyG always reads the complex measurement shadow (calgrn_fsz.c).
        let real = spins.is_none() && self.is_real();
        if self.data.backflow.is_some() {
            let z = if let Some(spins) = &new_spins {
                crate::backflow::fsz::overlap(self.data, &new_idx, &new_num, spins)
            } else {
                crate::backflow::overlap(self.data, &new_idx, &new_num, !real)
            };
            return crate::c_complex::divide(log_ratio.exp() * z, self.ip).conj();
        }
        let x = if real && !self.data.has_rbm_terms() {
            Complex64::new(log_ratio.exp(), 0.0)
        } else {
            with_rbm_ratio(
                log_ratio.exp(),
                &new_num,
                self.ele_num,
                self.state,
                self.data,
            )
        };
        let slater = &self.state.slater_matrix;
        let rs_of = |slot: usize| {
            let spin = new_spins
                .as_ref()
                .map_or_else(|| slot / n_elec, |s| s[slot] as usize);
            new_idx[slot] as usize + spin * n_site
        };
        let mut pivots = vec![pfapack::PivotIndex1Based(0); 2 * n];
        let mut pf_new = vec![Complex64::ZERO; n_qp];
        for (qp, pf) in pf_new.iter_mut().enumerate() {
            *pf = new_pf_child(qp, &msj, rs_of, slater, real, &mut pivots);
        }
        if real {
            let pf_real: Vec<f64> = pf_new.iter().map(|v| v.re).collect();
            let z = calculate_ip_real(&pf_real, 0, n_qp, self.data);
            Complex64::new(x.re * z / self.ip.re, 0.0)
        } else {
            let z = calculate_ip_complex(&pf_new, 0, n_qp, self.data);
            crate::c_complex::divide(x * z, self.ip).conj()
        }
    }

    /// C `CalculateHamiltonian0` of the configuration after the listed occupation changes.
    fn h0_after(&self, creations: &[usize], annihilations: &[usize]) -> Complex64 {
        let mut num = self.ele_num.to_vec();
        for &r in creations {
            num[r] = 1;
        }
        for &r in annihilations {
            num[r] = 0;
        }
        calculate_hamiltonian_diagonal(&num, self.data)
    }

    /// `myValue` of the OpenMP loops: the serial running sum over Transfer, PairHop, Exchange
    /// and InterAll with the operators `extra_i/extra_j` appended to each term's Green function.
    fn expand_terms(&self, extra_i: &[usize], extra_j: &[usize]) -> Complex64 {
        let n_site = self.n_site();
        let real = self.is_real();
        let coef = |value: Complex64| {
            if real {
                Complex64::new(value.re, 0.0)
            } else {
                value
            }
        };
        let mut value = Complex64::new(0.0, 0.0);
        let green_with = |first_i: &[usize], first_j: &[usize]| -> Complex64 {
            let mut rsi: Vec<usize> = first_i.to_vec();
            let mut rsj: Vec<usize> = first_j.to_vec();
            rsi.extend_from_slice(extra_i);
            rsj.extend_from_slice(extra_j);
            self.green_n(&mut rsi, &mut rsj, None)
        };
        // Transfer. With one extra operator pair C calls `GreenFunc2` directly with the term
        // first (`rk, rl, ri, rj`); `green_n` reaches the same function for n == 2.
        for term in &self.data.transfer_terms {
            let (Ok(rk), Ok(rl)) = (usize::try_from(term.site1), usize::try_from(term.site2))
            else {
                continue;
            };
            let first_i = [rk + term.spin1.as_code() as usize * n_site];
            let first_j = [rl + term.spin2.as_code() as usize * n_site];
            value -= coef(term.value) * green_with(&first_i, &first_j);
        }
        for term in &self.data.pair_hop_terms {
            let (Ok(r0), Ok(r1)) = (usize::try_from(term.site1), usize::try_from(term.site2))
            else {
                continue;
            };
            let first_i = [r0, r0 + n_site];
            let first_j = [r1, r1 + n_site];
            value += Complex64::new(term.value, 0.0) * green_with(&first_i, &first_j);
        }
        for term in &self.data.exchange_terms {
            let (Ok(r0), Ok(r1)) = (usize::try_from(term.site1), usize::try_from(term.site2))
            else {
                continue;
            };
            let first_i = [r0, r1 + n_site];
            let first_j = [r1, r0 + n_site];
            value += Complex64::new(term.value, 0.0) * green_with(&first_i, &first_j);
            let first_i = [r0 + n_site, r1];
            let first_j = [r1 + n_site, r0];
            value += Complex64::new(term.value, 0.0) * green_with(&first_i, &first_j);
        }
        for term in &self.data.inter_all_terms {
            let (Ok(a), Ok(b), Ok(c), Ok(d)) = (
                usize::try_from(term.site0),
                usize::try_from(term.site1),
                usize::try_from(term.site2),
                usize::try_from(term.site3),
            ) else {
                continue;
            };
            let s1 = term.spin1 as usize;
            let s3 = term.spin3 as usize;
            let first_i = [a + s1 * n_site, c + s3 * n_site];
            let first_j = [b + s1 * n_site, d + s3 * n_site];
            value += coef(term.value) * green_with(&first_i, &first_j);
        }
        value
    }

    /// C `calHCA2` for the hop `rj -> ri` of spin `s` (`ri != rj`, `ri` empty, `rj` occupied).
    pub(super) fn cal_hca2(&self, ri: usize, rj: usize, s: u8) -> Complex64 {
        let n_site = self.n_site();
        let rsi = ri + s as usize * n_site;
        let rsj = rj + s as usize * n_site;
        let g = self.green1(ri, rj, s);
        let mut val = g * self.h0_after(&[rsi], &[rsj]);
        let v = self.expand_terms(&[rsi], &[rsj]);
        val += v;
        val
    }

    /// C `calHCACA2` for `c†_{ri,si} c_{rj,si} c†_{rk,sk} c_{rl,sk}` with four distinct
    /// spin orbitals (`ri`, `rk` empty, `rj`, `rl` occupied).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cal_hcaca2(
        &self,
        ri: usize,
        rj: usize,
        rk: usize,
        rl: usize,
        si: u8,
        sk: u8,
    ) -> Complex64 {
        let n_site = self.n_site();
        let rsi = ri + si as usize * n_site;
        let rsj = rj + si as usize * n_site;
        let rsk = rk + sk as usize * n_site;
        let rsl = rl + sk as usize * n_site;
        let g = self.green2(ri, rj, rk, rl, si, sk);
        let mut val = g * self.h0_after(&[rsi, rsk], &[rsj, rsl]);
        let v = self.expand_terms(&[rsi, rsk], &[rsj, rsl]);
        val += v;
        val
    }

    /// C `calHCA`'s dispatch: `Some(calHCA2(..))` exactly when C takes the `calHCA2` branch
    /// (the hop is allowed and `|checkGF1| <= 1e-12`), otherwise `None` (the ratio form
    /// `calHCA1`, or one of the trivial early returns, applies).
    pub(super) fn nodal_hca(&self, ri: usize, rj: usize, s: u8) -> Option<Complex64> {
        let n_site = self.n_site();
        if ri >= n_site || rj >= n_site || s > 1 {
            return None;
        }
        let rsi = ri + s as usize * n_site;
        let rsj = rj + s as usize * n_site;
        if rsi == rsj || self.ele_num[rsj] == 0 || self.ele_num[rsi] == 1 {
            return None;
        }
        if !super::sector_allows_hop(self.data, self.ele_num, rsi, rsj) {
            return Some(Complex64::ZERO);
        }
        // C v1.5.0 also uses the direct contraction for step two with
        // projection. A nonzero sum can hide a singular moved component.
        let projected =
            self.data.modpara.lanczos_step == 2 && self.state.slater_matrix.pf_m.len() > 1;
        (projected || self.check_gf1(ri, rj, s) <= NODAL_THRESHOLD)
            .then(|| self.cal_hca2(ri, rj, s))
    }

    fn allows_two(&self, i: usize, j: usize, k: usize, l: usize) -> bool {
        if !matches!(self.data.modpara.nex_update_path, 4..=6) {
            return true;
        }
        let mut num = self.ele_num.to_vec();
        num[l] = 0;
        num[k] = 1;
        num[j] = 0;
        num[i] = 1;
        super::sector_allowed(self.data, &num)
    }

    /// C `calHCACA`'s dispatch with the same convention as [`Self::nodal_hca`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nodal_hcaca(
        &self,
        ri: usize,
        rj: usize,
        rk: usize,
        rl: usize,
        si: u8,
        sk: u8,
    ) -> Option<Complex64> {
        let n_site = self.n_site();
        if [ri, rj, rk, rl].iter().any(|&r| r >= n_site) || si > 1 || sk > 1 {
            return None;
        }
        let rsi = ri + si as usize * n_site;
        let rsj = rj + si as usize * n_site;
        let rsk = rk + sk as usize * n_site;
        let rsl = rl + sk as usize * n_site;
        let occupied = |r: usize| self.ele_num[r] == 1;
        if rsk == rsl {
            return if occupied(rsk) {
                self.nodal_hca(ri, rj, si)
            } else {
                None
            };
        } else if rsj == rsk {
            return if occupied(rsj) {
                None
            } else {
                self.nodal_hca(ri, rl, si)
            };
        } else if rsj == rsl {
            return None;
        } else if rsi == rsj {
            return if occupied(rsi) {
                self.nodal_hca(rk, rl, sk)
            } else {
                None
            };
        } else if rsi == rsk {
            return None;
        } else if rsi == rsl {
            return if occupied(rsi) {
                self.nodal_hca(rk, rj, sk).map(|v| -v)
            } else {
                None
            };
        }
        if !occupied(rsl) || occupied(rsk) || !occupied(rsj) || occupied(rsi) {
            return None;
        }
        if !self.allows_two(rsi, rsj, rsk, rsl) {
            return Some(Complex64::ZERO);
        }
        (self.check_gf2(ri, rj, rk, rl, si, sk) <= NODAL_THRESHOLD)
            .then(|| self.cal_hcaca2(ri, rj, rk, rl, si, sk))
    }
}

/// What C's `calHCA`/`calHCACA` dispatch reduces an operator to before the numerical branch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Reduced {
    /// The operator annihilates the configuration.
    Zero,
    /// `sign * <psi|H|x>/<psi|x>` (the local energy `h1`).
    H1(f64),
    /// `sign * calHCA(ri, rj, s)` with `ri != rj`, `ri` empty and `rj` occupied.
    Hop {
        sign: f64,
        ri: usize,
        rj: usize,
        s: u8,
    },
    /// Four distinct spin orbitals with the required occupations (`calHCACA1/2`).
    General,
}

impl Reduced {
    fn negated(self) -> Self {
        match self {
            Reduced::H1(sign) => Reduced::H1(-sign),
            Reduced::Hop { sign, ri, rj, s } => Reduced::Hop {
                sign: -sign,
                ri,
                rj,
                s,
            },
            other => other,
        }
    }
}

impl NodalContext<'_> {
    /// The early returns of C `calHCA`.
    pub(super) fn plan_hca(&self, ri: usize, rj: usize, s: u8) -> Reduced {
        let n_site = self.n_site();
        if ri >= n_site || rj >= n_site || s > 1 {
            return Reduced::Zero;
        }
        let rsi = ri + s as usize * n_site;
        let rsj = rj + s as usize * n_site;
        if rsi == rsj {
            return if self.ele_num[rsi] == 1 {
                Reduced::H1(1.0)
            } else {
                Reduced::Zero
            };
        }
        if self.ele_num[rsj] == 0 || self.ele_num[rsi] == 1 {
            return Reduced::Zero;
        }
        if !super::sector_allows_hop(self.data, self.ele_num, rsi, rsj) {
            return Reduced::Zero;
        }
        Reduced::Hop {
            sign: 1.0,
            ri,
            rj,
            s,
        }
    }

    /// The coincident-index reductions and early returns of C `calHCACA`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_hcaca(
        &self,
        ri: usize,
        rj: usize,
        rk: usize,
        rl: usize,
        si: u8,
        sk: u8,
    ) -> Reduced {
        let n_site = self.n_site();
        if [ri, rj, rk, rl].iter().any(|&r| r >= n_site) || si > 1 || sk > 1 {
            return Reduced::Zero;
        }
        let rsi = ri + si as usize * n_site;
        let rsj = rj + si as usize * n_site;
        let rsk = rk + sk as usize * n_site;
        let rsl = rl + sk as usize * n_site;
        let occupied = |r: usize| self.ele_num[r] == 1;
        if rsk == rsl {
            return if occupied(rsk) {
                self.plan_hca(ri, rj, si)
            } else {
                Reduced::Zero
            };
        } else if rsj == rsk {
            return if occupied(rsj) {
                Reduced::Zero
            } else {
                self.plan_hca(ri, rl, si)
            };
        } else if rsj == rsl {
            return Reduced::Zero;
        } else if rsi == rsj {
            return if occupied(rsi) {
                self.plan_hca(rk, rl, sk)
            } else {
                Reduced::Zero
            };
        } else if rsi == rsk {
            return Reduced::Zero;
        } else if rsi == rsl {
            return if occupied(rsi) {
                self.plan_hca(rk, rj, sk).negated()
            } else {
                Reduced::Zero
            };
        }
        if !occupied(rsl) || occupied(rsk) || !occupied(rsj) || occupied(rsi) {
            return Reduced::Zero;
        }
        if !self.allows_two(rsi, rsj, rsk, rsl) {
            return Reduced::Zero;
        }
        Reduced::General
    }
}

thread_local! {
    static CHILD_ENGINE: std::cell::RefCell<crate::tenferro_engine::SerialEngine> =
        std::cell::RefCell::new(crate::tenferro_engine::SerialEngine::new());
}

/// Assemble the skew update in C's column-major order. Each moved electron
/// contributes a column of V. The contractions are Y = InvMᵀ V and
/// G = Yᵀ V. Both transposes are nonconjugating, including for FSZ.
fn child_matrix<T>(
    qp: usize,
    msa: &[usize],
    nsize: usize,
    rs_of: impl Fn(usize) -> usize,
    slater: &crate::state::SlaterElmFlat<T>,
    inv: &[T],
) -> Vec<T>
where
    T: tenferro_tensor::TensorScalar
        + Default
        + std::ops::Neg<Output = T>
        + std::ops::Add<Output = T>,
{
    use crate::tenferro_engine::contract_axis;
    use tenferro_runtime::CoreOps;
    use tenferro_tensor::TypedTensorView;

    let n = msa.len();
    let n2 = 2 * n;
    let mut vectors = Vec::with_capacity(nsize * n);
    for &slot in msa {
        let row = rs_of(slot);
        vectors.extend((0..nsize).map(|i| slater.get(qp, row, rs_of(i))));
    }
    let (y, gram) = CHILD_ENGINE.with_borrow_mut(|engine| {
        engine
            .exec(|e| {
                let a = TypedTensorView::from_col_major(&[nsize, nsize], inv)?;
                let v = TypedTensorView::from_col_major(&[nsize, n], &vectors)?;
                let transpose_left = contract_axis(0, 0);
                // Y = inv^T V. Reuse its selected rows for the lower-left block.
                let y = a.dot_general(&v, transpose_left.clone(), e)?;
                let gram = y.dot_general(&v, transpose_left, e)?;
                Ok((y, gram))
            })
            .expect("nodal child contractions must run on the CPU")
    });
    let y = y.host_data().expect("CPU product");
    let gram = gram.host_data().expect("CPU product");
    let mut mat = vec![T::default(); n2 * n2];
    for k in 0..n {
        for l in (k + 1)..n {
            let entry = gram[l + n * k] + vectors[msa[l] + nsize * k];
            mat[l + n2 * k] = entry;
            mat[k + n2 * l] = -entry;
            let entry = inv[msa[k] * nsize + msa[l]];
            mat[n + l + n2 * (n + k)] = entry;
            mat[n + k + n2 * (n + l)] = -entry;
        }
        for l in 0..n {
            let entry = y[msa[l] + nsize * k];
            mat[n + l + n2 * k] = entry;
            mat[k + n2 * (n + l)] = -entry;
        }
    }
    mat
}

/// mVMC 1.5.0 calls DSKPFA/ZSKPFA('U','P') on twice the number of hops.
/// In #1427 colmat's lower-first reduction loses the small real component
/// even when it reports success. Use PfaPack's paired upper pivots after
/// the tenferro contractions in `child_matrix`.
fn new_pf_child(
    qp: usize,
    msa: &[usize],
    rs_of: impl Fn(usize) -> usize,
    slater: &crate::state::SlaterMatrixData,
    real: bool,
    pivots: &mut [pfapack::PivotIndex1Based],
) -> Complex64 {
    let n = msa.len();
    // (-1)^(n*(n-1)/2) has period four.
    let sign = if n % 4 < 2 { 1. } else { -1. };
    if real {
        let inv = &slater.inv_m_real;
        let mut mat = child_matrix(
            qp,
            msa,
            inv.n_size(),
            rs_of,
            &slater.slater_elm_real,
            inv.qp_matrix_slice(qp),
        );
        let pf = pfapack::ltl::dskpfa_upper(&mut pfapack::SqMat::new(&mut mat, 2 * n), pivots);
        Complex64::new(sign * pf * slater.pf_m_real[qp], 0.)
    } else {
        let inv = &slater.inv_m;
        let mut mat = child_matrix(
            qp,
            msa,
            inv.n_size(),
            rs_of,
            &slater.slater_elm,
            inv.qp_matrix_slice(qp),
        );
        let pf = pfapack::ltl::zskpfa_upper(&mut pfapack::SqMat::new(&mut mat, 2 * n), pivots);
        sign * pf * slater.pf_m[qp]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Three distinct moves survive GreenFuncN's one- and two-body reductions.
    // In spin-orbital order the old occupied rows are [0,1,2,3,6,7,8,9].
    // The moves take slots [6,0,1] to rows [10,4,5]. The initial Pfaffian
    // is -1, including the sign of the spectator pair.
    fn check_three_hop_ratio(
        complex: bool,
        pairs: &[(usize, usize, Complex64)],
        expected: Complex64,
    ) {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 6;
        data.modpara.nelec = 4;
        data.qp_weights = Some(mvmc_expert_parsers::QuantumProjectionWeights {
            qp_full_weight: vec![Complex64::ONE],
            ..Default::default()
        });
        let mut state = VmcOptimizationState::zeros(6, 4, 0, 0, 1, 0, complex, false);
        let table = &mut state.slater_matrix;
        for (i, j, x) in [
            (0, 2, Complex64::ONE),
            (1, 3, Complex64::ONE),
            (6, 7, Complex64::ONE),
            (8, 9, Complex64::ONE),
            (5, 7, Complex64::ONE),
            (10, 9, Complex64::ONE),
        ]
        .into_iter()
        .chain(pairs.iter().copied())
        {
            if complex {
                table.slater_elm.set(0, i, j, x);
                table.slater_elm.set(0, j, i, -x);
            } else {
                table.slater_elm_real.set(0, i, j, x.re);
                table.slater_elm_real.set(0, j, i, -x.re);
            }
        }
        let idx = [0, 1, 2, 3, 0, 1, 2, 3];
        let pool = crate::state::ThreadedPfaPackWorkspace::new(8, 1);
        let ip = if complex {
            crate::pfaffian::calc_m_all_complex_c_compat(
                &idx,
                &table.slater_elm,
                &mut table.inv_m,
                &mut table.pf_m,
                0,
                1,
                6,
                4,
                &pool,
            )
            .unwrap();
            table.pf_m[0]
        } else {
            crate::pfaffian::calc_m_all_real(
                &idx,
                &table.slater_elm_real,
                &mut table.inv_m_real,
                &mut table.pf_m_real,
                0,
                1,
                6,
                4,
                &pool,
            )
            .unwrap();
            table.pf_m_real[0].into()
        };
        assert!((ip + 1.).norm() <= 4. * f64::EPSILON);
        let context = NodalContext {
            data: &data,
            state: &state,
            ele_idx: &idx,
            ele_cfg: &[0, 1, 2, 3, -1, -1, 0, 1, 2, 3, -1, -1],
            ele_num: &[1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0],
            ele_proj_cnt: &[],
            ip,
        };
        let hops = [[4, 1, 2, 1], [4, 0, 0, 0], [5, 0, 1, 0]];
        // GreenFuncN returns conj(Pf(new) / Pf(old)). The contractions
        // here are exact. Allow eight roundings on the
        // scale of the result, so losing either component fails (#1427).
        let check = |got: Complex64| {
            assert!(
                (got - expected).norm() <= 8. * f64::EPSILON * expected.norm(),
                "complex={complex} expected={expected} got={got}"
            );
        };
        check(context.n_body(&hops, None));
        if complex {
            // FSZ stores absolute electron slots in the site table.
            let fsz = NodalContext {
                ele_cfg: &[0, 1, 2, 3, -1, -1, 4, 5, 6, 7, -1, -1],
                ..context
            };
            check(fsz.n_body(&hops, Some(&[0, 0, 0, 0, 1, 1, 1, 1])));
        }
    }

    #[test]
    fn three_hop_ratio_preserves_a_cancelling_pivot() {
        let eps = f64::EPSILON;
        for (complex, z) in [
            (false, Complex64::from(eps)),
            (true, Complex64::from(eps)),
            (true, Complex64::new(eps, eps / 2.)),
            (false, Complex64::ZERO),
            (true, Complex64::ZERO),
        ] {
            // The moved Pfaffian is -z.
            let pairs = [
                (2, 3, (-4.).into()),
                (4, 2, Complex64::ONE),
                (4, 3, (-2.).into()),
                (4, 6, Complex64::ONE),
                (5, 2, 2.0.into()),
                (5, 3, z),
            ];
            check_three_hop_ratio(complex, &pairs, z.conj());
        }
    }

    #[test]
    fn three_hop_platform_pivot_preserves_the_singular_boundary() {
        // The GNU ZSKTF2 update forms (1/p)*p = 1 in both ratio branches.
        // The nonzero child entries are (03,12,15,24,45) =
        // (1,-p,p,1-delta,1). Expanding (0,3) gives -delta*p (#1475).
        for p in [Complex64::new(5., 19.), Complex64::new(19., 5.)] {
            for delta in [0., 2_f64.powi(-24)] {
                let pairs = [
                    (2, 3, -Complex64::ONE),
                    (4, 3, p),
                    (4, 6, -p),
                    (5, 2, Complex64::from(1. - delta)),
                ];
                check_three_hop_ratio(true, &pairs, (p * delta).conj());
            }
        }
    }

    #[test]
    fn three_hop_ratio_survives_an_overflowing_pivot_reciprocal() {
        // tmisawa/Julia-mVMC#147. The nonzero upper entries of the child
        // are A03=1, A12=2^1000, A25=z and A45=2^-1030. Expanding the
        // spectator pair gives 2^-30 independently of z. The three-hop
        // sign and the old Pfaffian cancel, then GreenFuncN divides by -1.
        let pivot = f64::MIN_POSITIVE / 256.;
        for z in [0., pivot / 2.] {
            let pairs = [
                (2, 3, (-pivot).into()),
                (4, 6, 2_f64.powi(1000).into()),
                (5, 3, z.into()),
            ];
            for complex in [false, true] {
                check_three_hop_ratio(complex, &pairs, (-2_f64.powi(-30)).into());
            }
        }
    }

    /// `calculateNewPfMN` for n = 1 to 4 moved electrons equals the Pfaffian of the moved
    /// configuration recomputed from scratch (issue #481), including the sign
    /// from the column-major triangle supplied to C's `DSKPFA`.
    #[test]
    fn new_pf_child_matches_full_pfaffian() {
        let (n_site, n_elec, n_qp) = (6usize, 3usize, 2usize);
        let n2 = 2 * n_site;
        let n_size = 2 * n_elec;
        let mut state = VmcOptimizationState::zeros(n_site, n_elec, 0, 0, n_qp, 0, false, false);
        let mut seed = 987_u64;
        let mut rand = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for qp in 0..n_qp {
            for i in 0..n2 {
                for j in (i + 1)..n2 {
                    let v = rand();
                    state.slater_matrix.slater_elm_real.set(qp, i, j, v);
                    state.slater_matrix.slater_elm_real.set(qp, j, i, -v);
                }
            }
        }
        for qp in 0..n_qp {
            for i in 0..n2 {
                for j in (i + 1)..n2 {
                    let z = Complex64::new(rand(), rand());
                    state.slater_matrix.slater_elm.set(qp, i, j, z);
                    state.slater_matrix.slater_elm.set(qp, j, i, -z);
                }
            }
        }
        let pool = crate::state::ThreadedPfaPackWorkspace::new(n_size, 1);
        let base_idx: Vec<i64> = vec![0, 2, 4, 1, 3, 5];
        let recompute = |tables: &mut crate::state::SlaterMatrixData, idx: &[i64]| {
            crate::pfaffian::calc_m_all_real(
                idx,
                &tables.slater_elm_real,
                &mut tables.inv_m_real,
                &mut tables.pf_m_real,
                0,
                n_qp,
                n_site,
                n_elec,
                &pool,
            )
            .unwrap();
            crate::pfaffian::calc_m_all_complex_c_compat(
                idx,
                &tables.slater_elm,
                &mut tables.inv_m,
                &mut tables.pf_m,
                0,
                n_qp,
                n_site,
                n_elec,
                &pool,
            )
            .unwrap();
        };
        recompute(&mut state.slater_matrix, &base_idx);
        let base = state.slater_matrix.clone();
        // (electron slots that move, moved configuration)
        let cases: Vec<(Vec<usize>, Vec<i64>)> = vec![
            (vec![1], vec![0, 3, 4, 1, 3, 5]),
            (vec![0, 3], vec![1, 2, 4, 0, 3, 5]),
            (vec![0, 1, 3], vec![1, 3, 4, 0, 3, 5]),
            (vec![0, 1, 3, 5], vec![1, 3, 4, 0, 3, 2]),
        ];
        for (msa, moved) in cases {
            let mut full = base.clone();
            recompute(&mut full, &moved);
            let n = msa.len();
            let mut pivots = vec![pfapack::PivotIndex1Based(0); 2 * n];
            let rs_of = |i: usize| moved[i] as usize + i / n_elec * n_site;
            for qp in 0..n_qp {
                let child = new_pf_child(qp, &msa, rs_of, &base, true, &mut pivots).re;
                let expected = full.pf_m_real[qp];
                assert!(
                    (child - expected).abs() <= 1e-9 * expected.abs().max(1e-3),
                    "n={n} qp={qp}: child {child} full {expected}"
                );
                let child = new_pf_child(qp, &msa, rs_of, &base, false, &mut pivots);
                let expected = full.pf_m[qp];
                // Same update and Pfaffian orders as the real case. Complex
                // off-diagonal phases expose accidental Hermitian products.
                assert!(
                    (child - expected).norm() <= 1e-9 * expected.norm().max(1e-3),
                    "n={n} qp={qp}: complex child {child} full {expected}"
                );
            }
        }
    }
}
