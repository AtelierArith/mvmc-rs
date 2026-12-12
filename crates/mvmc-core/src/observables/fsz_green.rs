//! General FSZ four-fermion ratios, using explicit spin labels for each operator.

use mvmc_expert_parsers::utils::c_math::exp as c_exp;
use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;

use super::{calculate_ip_complex, calculate_ip_real, green_func1_fsz_impl};
use crate::sampling::projection::{log_proj_ratio, update_proj_cnt};
use crate::sampling::updates::{
    calculate_new_pf_m_two_fsz_complex_flat, calculate_new_pf_m_two_fsz_real_flat,
};
use crate::state::VmcOptimizationState;

/// Ratio for `c†(ri,s) c(rj,t) c†(rk,u) c(rl,v)` in an explicit-spin basis.
///
/// Ports Julia's `green_func2_fsz` and `green_func2_fsz2`, including all
/// coincident spin-site reductions. Both source families evaluate the supplied
/// complex Pfaffian/inverse buffers, including for real-valued Slater tables.
#[allow(clippy::too_many_arguments)]
pub fn green_func2_fsz(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    s: u8,
    t: u8,
    u: u8,
    v: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    green_func2_fsz_impl::<false, false>(
        ri,
        rj,
        rk,
        rl,
        s,
        t,
        u,
        v,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
}

/// Native C complex FSZ four-fermion kernel with independent spin labels.
///
/// Dispatches `GreenFunc2_fsz` when each pair conserves spin and
/// `GreenFunc2_fsz2` otherwise. C projection and quotient arithmetic are used.
/// No RBM factor exists in this upstream kernel.
/// Panics if RBM terms are supplied, before evaluating any operator.
#[allow(clippy::too_many_arguments)]
pub fn green_func2_fsz_complex(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    s: u8,
    t: u8,
    u: u8,
    v: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    assert!(
        !data.has_rbm_terms(),
        "native C FSZ Green kernel does not support RBM"
    );
    green_func2_fsz_impl::<true, false>(
        ri,
        rj,
        rk,
        rl,
        s,
        t,
        u,
        v,
        ip,
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
}

/// Native C real FSZ four-fermion kernel with independent spin labels.
///
/// Uses scalar Pfaffian updates and division with only real Slater/inverse
/// buffers. Panics if RBM terms are supplied, before evaluating any operator.
#[allow(clippy::too_many_arguments)]
pub fn green_func2_fsz_real(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    s: u8,
    t: u8,
    u: u8,
    v: u8,
    ip: f64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> f64 {
    assert!(
        !data.has_rbm_terms(),
        "native C FSZ Green kernel does not support RBM"
    );
    green_func2_fsz_impl::<true, true>(
        ri,
        rj,
        rk,
        rl,
        s,
        t,
        u,
        v,
        Complex64::new(ip, 0.0),
        data,
        state,
        ele_idx,
        ele_cfg,
        ele_num,
        ele_proj_cnt,
        ele_spn,
    )
    .re
}

#[allow(clippy::too_many_arguments)]
fn green_func2_fsz_impl<const C_KERNEL: bool, const C_REAL: bool>(
    ri: usize,
    rj: usize,
    rk: usize,
    rl: usize,
    s: u8,
    t: u8,
    u: u8,
    v: u8,
    ip: Complex64,
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    ele_idx: &[i64],
    ele_cfg: &[i64],
    ele_num: &[i64],
    ele_proj_cnt: &[i64],
    ele_spn: &[i64],
) -> Complex64 {
    let ns = data.modpara.nsite as usize;
    let ne = data.modpara.nelec as usize;
    let nq = if C_REAL {
        state.slater_matrix.pf_m_real.len()
    } else {
        state.slater_matrix.pf_m.len()
    };
    let xi = ri + s as usize * ns;
    let xj = rj + t as usize * ns;
    let xk = rk + u as usize * ns;
    let xl = rl + v as usize * ns;
    let zero = Complex64::new(0.0, 0.0);
    let one = |i, j, a, b, state: &VmcOptimizationState| {
        green_func1_fsz_impl::<C_KERNEL, C_REAL, false>(
            i,
            j,
            a,
            b,
            ip,
            data,
            state,
            ele_idx,
            ele_cfg,
            ele_num,
            ele_proj_cnt,
            ele_spn,
        )
    };
    // BackFlow always dispatches to GreenFunc2BF_fsz2, including for
    // spin-conserving pairs. Its reductions use spin-orbital indices.
    if C_KERNEL && data.backflow.is_none() && s == t && u == v {
        // GreenFunc2_fsz has its own reductions. Their order also preserves
        // the native signs of zero for blocked coincident-index branches.
        if s == u {
            if rk == rl {
                return if ele_num[xk] == 0 {
                    zero
                } else {
                    one(ri, rj, s, s, state)
                };
            } else if rj == rl {
                return zero;
            } else if ri == rl {
                return if ele_num[xi] == 0 {
                    zero
                } else if rj == rk {
                    Complex64::new((1 - ele_num[xj]) as f64, 0.0)
                } else {
                    -one(rk, rj, s, s, state)
                };
            } else if rj == rk {
                return if ele_num[xj] == 1 {
                    zero
                } else {
                    one(ri, rl, s, s, state)
                };
            } else if ri == rk {
                return zero;
            } else if ri == rj {
                return if ele_num[xi] == 0 {
                    zero
                } else {
                    one(rk, rl, s, s, state)
                };
            }
        } else if rk == rl {
            return if ele_num[xk] == 0 {
                zero
            } else if ri == rj {
                Complex64::new(ele_num[xi] as f64, 0.0)
            } else {
                one(ri, rj, s, s, state)
            };
        } else if ri == rj {
            return if ele_num[xi] == 0 {
                zero
            } else {
                one(rk, rl, u, u, state)
            };
        }
    }
    if xi == xj {
        if xj == xk {
            return if xk == xl {
                Complex64::new(ele_num[xi] as f64, 0.0)
            } else if ele_num[xi] == 1 {
                zero
            } else {
                one(rk, rl, u, v, state)
            };
        } else if xj == xl {
            return zero;
        } else if xk == xl {
            return Complex64::new((ele_num[xi] * ele_num[xk]) as f64, 0.0);
        } else {
            return if ele_num[xi] == 0 {
                zero
            } else {
                one(rk, rl, u, v, state)
            };
        }
    } else if xi == xk {
        return zero;
    } else if xi == xl {
        return if xj == xk {
            Complex64::new((ele_num[xi] * (1 - ele_num[xj])) as f64, 0.0)
        } else if ele_num[xi] == 0 {
            zero
        } else {
            -one(rk, rj, u, t, state)
        };
    } else if xj == xk {
        return if xk == xl {
            if ele_num[xj] == 0 {
                zero
            } else {
                one(ri, rj, s, t, state)
            }
        } else if ele_num[xj] == 1 {
            zero
        } else {
            one(ri, rl, s, v, state)
        };
    } else if xj == xl {
        return zero;
    } else if xk == xl {
        return if ele_num[xk] == 0 {
            zero
        } else {
            one(ri, rj, s, t, state)
        };
    }
    if ele_num[xi] == 1 || ele_num[xj] == 0 || ele_num[xk] == 1 || ele_num[xl] == 0 {
        return zero;
    }
    let mj = ele_cfg[xj];
    let ml = ele_cfg[xl];
    if mj < 0 || ml < 0 {
        return zero;
    }
    let (mj, ml) = (mj as usize, ml as usize);
    let mut idx = ele_idx.to_vec();
    let mut spins = ele_spn.to_vec();
    let mut num = ele_num.to_vec();
    let mut mid = vec![0; ele_proj_cnt.len()];
    let mut final_cnt = vec![0; ele_proj_cnt.len()];

    // Rightmost hop precedes the leftmost in both projection and Pfaffian work.
    idx[ml] = rk as i64;
    spins[ml] = u as i64;
    num[xl] = 0;
    num[xk] = 1;
    // The supported Gutzwiller/Jastrow source update depends on site charges,
    // so update_proj_cnt_fsz and update_proj_cnt have identical integer work.
    update_proj_cnt(rl as i64, rk as i64, u, &mut mid, ele_proj_cnt, &num, data);
    idx[mj] = ri as i64;
    spins[mj] = s as i64;
    num[xj] = 0;
    num[xi] = 1;
    if !super::sector_allowed(data, &num) {
        return zero;
    }
    update_proj_cnt(rj as i64, ri as i64, s, &mut final_cnt, &mid, &num, data);
    let log_ratio = log_proj_ratio(&final_cnt, ele_proj_cnt, data);
    if data.backflow.is_some() {
        let z = crate::backflow::fsz::overlap(data, &idx, &num, &spins);
        return crate::c_complex::divide(log_ratio.exp() * z, ip).conj();
    }
    if C_REAL {
        let mut pf = vec![0.0; nq];
        calculate_new_pf_m_two_fsz_real_flat(
            ml,
            u,
            mj,
            s,
            &mut pf,
            &idx,
            &spins,
            &state.slater_matrix.slater_elm_real,
            state.slater_matrix.inv_m_real.as_slice(),
            (2 * ne).pow(2) + 1,
            &state.slater_matrix.pf_m_real,
            0,
            nq,
            ns,
            ne,
        );
        return Complex64::new(
            log_ratio.exp() * calculate_ip_real(&pf, 0, nq, data) / ip.re,
            0.0,
        );
    }
    let ratio = if C_KERNEL {
        Complex64::new(log_ratio.exp(), 0.0)
    } else {
        super::with_rbm_ratio(c_exp(log_ratio), &num, ele_num, data)
    };
    let mut pf = vec![zero; nq];
    calculate_new_pf_m_two_fsz_complex_flat(
        ml,
        u,
        mj,
        s,
        &mut pf,
        &idx,
        &spins,
        &state.slater_matrix.slater_elm,
        state.slater_matrix.inv_m.as_slice(),
        (2 * ne).pow(2) + 1,
        &state.slater_matrix.pf_m,
        0,
        nq,
        ns,
        ne,
    );
    let numerator = ratio * calculate_ip_complex(&pf, 0, nq, data);
    if C_KERNEL {
        crate::c_complex::divide(numerator, ip).conj()
    } else {
        crate::julia_complex::divide(numerator, ip).conj()
    }
}
