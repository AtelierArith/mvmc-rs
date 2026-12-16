//! Phase 4.3.2 — RBM counters and log-cosh ratios.
//!
//! Port target: `make_rbm_cnt`, `update_rbm_cnt_hopping!`,
//! `log_rbm_ratio`, `log_rbm_val`, `_rbm_log_cosh_stable` in
//! `MVMCOptimizers.jl/src/vmc_sampling.jl`.
//!
//! Kernels borrow the nine canonical parser term sections through [`RbmConfig`].
//! Parameter indices and hidden-neuron counter widths are separate layouts.

use super::rbm_math;
use num_complex::Complex64;

use mvmc_expert_parsers::{
    ChargeRBMHiddenLayerTerm, ChargeRBMPhysHiddenTerm, ChargeRBMPhysLayerTerm, ExpertModeData,
    GeneralRBMHiddenLayerTerm, GeneralRBMPhysHiddenTerm, GeneralRBMPhysLayerTerm,
    SpinRBMHiddenLayerTerm, SpinRBMPhysHiddenTerm, SpinRBMPhysLayerTerm,
};

/// Borrow-only view of the RBM terms + scalar config needed by the
/// kernels in this module.
///
/// All slices are allowed to be empty (mirrors Julia's empty-vector
/// branches). When every slice is empty and every `nneuron_*` is zero
/// the kernels short-circuit to the same zero / no-op behaviour as
/// Julia's `has_rbm_terms(data) == false` branch.
#[derive(Debug, Clone, Copy)]
pub struct RbmConfig<'a> {
    /// Declared coefficient widths in C section order.
    pub section_widths: [usize; 9],
    /// `data.modpara.nsite`.
    pub n_site: usize,
    /// Block size for the hidden-layer principal-log batching
    /// (`data.modpara.nblock_size_rbm_ratio`).
    pub nblock_size_rbm_ratio: usize,
    /// C appends this many zero fields after the three named families.
    /// Only the last occupied block's product grouping needs the count.
    pub neutral_tail: usize,
    /// Lower bound on the per-family hidden width (`data.modpara.nneuron_*`).
    pub nneuron_charge: usize,
    /// Lower bound on the per-family hidden width.
    pub nneuron_spin: usize,
    /// Lower bound on the per-family hidden width.
    pub nneuron_general: usize,

    /// Charge RBM physical-layer terms.
    pub charge_phys: &'a [ChargeRBMPhysLayerTerm],
    /// Spin RBM physical-layer terms.
    pub spin_phys: &'a [SpinRBMPhysLayerTerm],
    /// General RBM physical-layer terms.
    pub general_phys: &'a [GeneralRBMPhysLayerTerm],

    /// Charge RBM hidden-layer terms.
    pub charge_hidden: &'a [ChargeRBMHiddenLayerTerm],
    /// Spin RBM hidden-layer terms.
    pub spin_hidden: &'a [SpinRBMHiddenLayerTerm],
    /// General RBM hidden-layer terms.
    pub general_hidden: &'a [GeneralRBMHiddenLayerTerm],

    /// Charge phys-hidden coupling terms.
    pub charge_phys_hidden: &'a [ChargeRBMPhysHiddenTerm],
    /// Spin phys-hidden coupling terms.
    pub spin_phys_hidden: &'a [SpinRBMPhysHiddenTerm],
    /// General phys-hidden coupling terms.
    pub general_phys_hidden: &'a [GeneralRBMPhysHiddenTerm],
}

impl<'a> From<&'a ExpertModeData> for RbmConfig<'a> {
    fn from(data: &'a ExpertModeData) -> Self {
        Self {
            section_widths: data.rbm_section_sizes(),
            n_site: data.modpara.nsite.max(0) as usize,
            nblock_size_rbm_ratio: data.modpara.nblock_size_rbm_ratio.max(1) as usize,
            neutral_tail: data.modpara.nneuron.max(0) as usize,
            nneuron_charge: data.modpara.nneuron_charge.max(0) as usize,
            nneuron_spin: data.modpara.nneuron_spin.max(0) as usize,
            nneuron_general: data.modpara.nneuron_general.max(0) as usize,
            charge_phys: &data.charge_rbm_phys_layer_terms,
            spin_phys: &data.spin_rbm_phys_layer_terms,
            general_phys: &data.general_rbm_phys_layer_terms,
            charge_hidden: &data.charge_rbm_hidden_layer_terms,
            spin_hidden: &data.spin_rbm_hidden_layer_terms,
            general_hidden: &data.general_rbm_hidden_layer_terms,
            charge_phys_hidden: &data.charge_rbm_phys_hidden_terms,
            spin_phys_hidden: &data.spin_rbm_phys_hidden_terms,
            general_phys_hidden: &data.general_rbm_phys_hidden_terms,
        }
    }
}

impl<'a> RbmConfig<'a> {
    /// True iff any RBM term family is non-empty (mirrors `has_rbm_terms`).
    pub fn has_terms(&self) -> bool {
        !self.charge_phys.is_empty()
            || !self.spin_phys.is_empty()
            || !self.general_phys.is_empty()
            || !self.charge_hidden.is_empty()
            || !self.spin_hidden.is_empty()
            || !self.general_hidden.is_empty()
            || !self.charge_phys_hidden.is_empty()
            || !self.spin_phys_hidden.is_empty()
            || !self.general_phys_hidden.is_empty()
    }

    fn n_charge_phys(&self) -> usize {
        self.section_widths[0]
    }
    fn n_spin_phys(&self) -> usize {
        self.section_widths[1]
    }
    fn n_general_phys(&self) -> usize {
        self.section_widths[2]
    }

    fn n_charge_neuron(&self) -> usize {
        rbm_neuron_width(
            self.nneuron_charge,
            self.charge_hidden.iter().map(|t| t.site),
            self.charge_phys_hidden.iter().map(|t| t.site2),
        )
    }
    fn n_spin_neuron(&self) -> usize {
        rbm_neuron_width(
            self.nneuron_spin,
            self.spin_hidden.iter().map(|t| t.site),
            self.spin_phys_hidden.iter().map(|t| t.site2),
        )
    }
    fn n_general_neuron(&self) -> usize {
        rbm_neuron_width(
            self.nneuron_general,
            self.general_hidden.iter().map(|t| t.site),
            self.general_phys_hidden.iter().map(|t| t.site2),
        )
    }
}

fn max_idx_plus_one<I: IntoIterator<Item = i64>>(it: I) -> usize {
    let mut max = -1i64;
    for v in it {
        if v > max {
            max = v;
        }
    }
    if max < 0 {
        0
    } else {
        (max as usize) + 1
    }
}

fn rbm_neuron_width<H, P>(modpara_n: usize, hidden_sites: H, phys_hidden_sites: P) -> usize
where
    H: IntoIterator<Item = i64>,
    P: IntoIterator<Item = i64>,
{
    let nh = max_idx_plus_one(hidden_sites);
    let nph = max_idx_plus_one(phys_hidden_sites);
    modpara_n.max(nh).max(nph)
}

/// `make_rbm_cnt(ele_num, data)` -- build RBM counters from `ele_num`.
/// Returns the empty vector when `cfg.has_terms()` is false (matches
/// upstream `has_rbm_terms == false`).
pub fn make_rbm_cnt(ele_num: &[i64], cfg: &RbmConfig<'_>) -> Vec<Complex64> {
    if !cfg.has_terms() {
        return Vec::new();
    }
    let n_site = cfg.n_site;
    let n_charge_phys = cfg.n_charge_phys();
    let n_spin_phys = cfg.n_spin_phys();
    let n_general_phys = cfg.n_general_phys();
    let n_phys = n_charge_phys + n_spin_phys + n_general_phys;
    let n_charge_neuron = cfg.n_charge_neuron();
    let n_spin_neuron = cfg.n_spin_neuron();
    let n_general_neuron = cfg.n_general_neuron();

    let len = n_phys + n_charge_neuron + n_spin_neuron + n_general_neuron;
    let mut rbm = vec![Complex64::new(0.0, 0.0); len];
    if n_site == 0 || ele_num.len() < 2 * n_site {
        return rbm;
    }

    let spin_phys_offset = n_charge_phys;
    let general_phys_offset = n_charge_phys + n_spin_phys;
    let hidden_offset = n_phys;
    let spin_hidden_offset = hidden_offset + n_charge_neuron;
    let general_hidden_offset = hidden_offset + n_charge_neuron + n_spin_neuron;

    // Physical layer.
    for term in cfg.charge_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site {
            continue;
        }
        let idx = term.idx;
        if idx < 0 || (idx as usize) >= n_charge_phys {
            continue;
        }
        let ri = ri as usize;
        rbm[idx as usize] += Complex64::new((ele_num[ri] + ele_num[ri + n_site] - 1) as f64, 0.0);
    }
    for term in cfg.spin_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site {
            continue;
        }
        let idx = term.idx;
        if idx < 0 || (idx as usize) >= n_spin_phys {
            continue;
        }
        let ri = ri as usize;
        rbm[spin_phys_offset + idx as usize] +=
            Complex64::new((ele_num[ri] - ele_num[ri + n_site]) as f64, 0.0);
    }
    for term in cfg.general_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site || !(0..=1).contains(&term.spin) {
            continue;
        }
        let idx = term.idx;
        if idx < 0 || (idx as usize) >= n_general_phys {
            continue;
        }
        let rsi = (ri as usize) + (term.spin as usize) * n_site;
        rbm[general_phys_offset + idx as usize] +=
            Complex64::new((2 * ele_num[rsi] - 1) as f64, 0.0);
    }

    // Hidden-layer biases.
    for term in cfg.charge_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_charge_neuron {
            continue;
        }
        rbm[hidden_offset + hi as usize] += term.value;
    }
    for term in cfg.spin_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_spin_neuron {
            continue;
        }
        rbm[spin_hidden_offset + hi as usize] += term.value;
    }
    for term in cfg.general_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_general_neuron {
            continue;
        }
        rbm[general_hidden_offset + hi as usize] += term.value;
    }

    // C MakeRBMCnt sums each hidden neuron's couplings separately, then
    // adds that sum to its bias. Adding each term directly to the bias
    // changes rounding, even with the same spatial traversal order.
    let mut coupling =
        vec![Complex64::new(0.0, 0.0); n_charge_neuron + n_spin_neuron + n_general_neuron];
    for term in cfg.charge_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0 || (ri as usize) >= n_site || hi < 0 || (hi as usize) >= n_charge_neuron {
            continue;
        }
        let ri = ri as usize;
        let xi = (ele_num[ri] + ele_num[ri + n_site] - 1) as f64;
        coupling[hi as usize] += term.value * xi;
    }
    for term in cfg.spin_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0 || (ri as usize) >= n_site || hi < 0 || (hi as usize) >= n_spin_neuron {
            continue;
        }
        let ri = ri as usize;
        let xi = (ele_num[ri] - ele_num[ri + n_site]) as f64;
        coupling[n_charge_neuron + hi as usize] += term.value * xi;
    }
    for term in cfg.general_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0
            || (ri as usize) >= n_site
            || !(0..=1).contains(&term.spin)
            || hi < 0
            || (hi as usize) >= n_general_neuron
        {
            continue;
        }
        let rsi = (ri as usize) + (term.spin as usize) * n_site;
        let xi = (2 * ele_num[rsi] - 1) as f64;
        coupling[n_charge_neuron + n_spin_neuron + hi as usize] += term.value * xi;
    }
    for (offset, count, present) in [
        (0, n_charge_neuron, cfg.section_widths[6] != 0),
        (n_charge_neuron, n_spin_neuron, cfg.section_widths[7] != 0),
        (
            n_charge_neuron + n_spin_neuron,
            n_general_neuron,
            cfg.section_widths[8] != 0,
        ),
    ] {
        if present {
            for hi in offset..offset + count {
                rbm[hidden_offset + hi] += coupling[hi];
            }
        }
    }
    rbm
}

/// `update_rbm_cnt_hopping!(rbm_cnt_new, rbm_cnt_old, ri, rj, s, data)`.
///
/// Unlike [`crate::sampling::projection::update_proj_cnt`], this update
/// does **not** read `ele_num`, so the call ordering vs. `update_ele_config`
/// is irrelevant.
pub fn update_rbm_cnt_hopping(
    rbm_cnt_new: &mut [Complex64],
    rbm_cnt_old: &[Complex64],
    ri: i64,
    rj: i64,
    spin: u8,
    cfg: &RbmConfig<'_>,
) {
    let n = rbm_cnt_new.len().min(rbm_cnt_old.len());
    rbm_cnt_new[..n].copy_from_slice(&rbm_cnt_old[..n]);
    apply_hop(rbm_cnt_new, ri, rj, spin, cfg);
}

/// C UpdateRBMCnt with identical source and destination buffers.
pub(crate) fn apply_hop(
    rbm_cnt_new: &mut [Complex64],
    ri: i64,
    rj: i64,
    spin: u8,
    cfg: &RbmConfig<'_>,
) {
    if ri == rj {
        return;
    }
    let n_site = cfg.n_site;
    let rsi = ri + (spin as i64) * (n_site as i64);
    let rsj = rj + (spin as i64) * (n_site as i64);

    let n_charge_phys = cfg.n_charge_phys();
    let n_spin_phys = cfg.n_spin_phys();
    let n_general_phys = cfg.n_general_phys();
    let n_phys = n_charge_phys + n_spin_phys + n_general_phys;
    let n_charge_neuron = cfg.n_charge_neuron();
    let n_spin_neuron = cfg.n_spin_neuron();
    let _ = n_spin_neuron; // used below via offsets

    let spin_phys_offset = n_charge_phys;
    let general_phys_offset = n_charge_phys + n_spin_phys;
    let charge_cnt_offset = n_phys;
    let spin_cnt_offset = n_phys + n_charge_neuron;
    let general_cnt_offset = n_phys + n_charge_neuron + n_spin_neuron;

    let spin_delta = (1i64 - 2 * (spin as i64)) as f64;

    // Physical layer.
    for term in cfg.charge_phys {
        let idx = term.idx;
        if idx < 0 {
            continue;
        }
        let pos = idx as usize;
        if pos >= rbm_cnt_new.len() {
            continue;
        }
        if term.site == ri {
            rbm_cnt_new[pos] -= Complex64::new(1.0, 0.0);
        } else if term.site == rj {
            rbm_cnt_new[pos] += Complex64::new(1.0, 0.0);
        }
    }
    for term in cfg.spin_phys {
        let idx = term.idx;
        if idx < 0 {
            continue;
        }
        let pos = spin_phys_offset + idx as usize;
        if pos >= rbm_cnt_new.len() {
            continue;
        }
        if term.site == ri {
            rbm_cnt_new[pos] -= Complex64::new(spin_delta, 0.0);
        } else if term.site == rj {
            rbm_cnt_new[pos] += Complex64::new(spin_delta, 0.0);
        }
    }
    for term in cfg.general_phys {
        let idx = term.idx;
        if idx < 0 {
            continue;
        }
        let pos = general_phys_offset + idx as usize;
        if pos >= rbm_cnt_new.len() {
            continue;
        }
        let r = term.site + term.spin * (n_site as i64);
        if r == rsi {
            rbm_cnt_new[pos] -= Complex64::new(2.0, 0.0);
        } else if r == rsj {
            rbm_cnt_new[pos] += Complex64::new(2.0, 0.0);
        }
    }

    // C removes every source coupling before adding target couplings. The
    // result must not depend on which site appears first in the mapping rows.
    for (site, remove) in [(ri, true), (rj, false)] {
        for term in cfg
            .charge_phys_hidden
            .iter()
            .filter(|term| term.site1 == site)
        {
            let pos = charge_cnt_offset + term.site2 as usize;
            if pos >= rbm_cnt_new.len() {
                continue;
            }
            if remove {
                rbm_cnt_new[pos] -= term.value;
            } else {
                rbm_cnt_new[pos] += term.value;
            }
        }
    }
    for (site, remove) in [(ri, true), (rj, false)] {
        for term in cfg
            .spin_phys_hidden
            .iter()
            .filter(|term| term.site1 == site)
        {
            let pos = spin_cnt_offset + term.site2 as usize;
            if pos >= rbm_cnt_new.len() {
                continue;
            }
            let delta = spin_delta * term.value;
            if remove {
                rbm_cnt_new[pos] -= delta;
            } else {
                rbm_cnt_new[pos] += delta;
            }
        }
    }
    for (site, remove) in [(rsi, true), (rsj, false)] {
        for term in cfg
            .general_phys_hidden
            .iter()
            .filter(|term| term.site1 + term.spin * n_site as i64 == site)
        {
            let pos = general_cnt_offset + term.site2 as usize;
            if pos >= rbm_cnt_new.len() {
                continue;
            }
            let delta = 2.0 * term.value;
            if remove {
                rbm_cnt_new[pos] -= delta;
            } else {
                rbm_cnt_new[pos] += delta;
            }
        }
    }
}

/// `log(cosh(z))` of the RBM weights: C's `clog(ccosh(z))` (glibc port, issue #470).
#[inline]
pub fn log_cosh_stable(z: Complex64) -> Complex64 {
    rbm_math::log_cosh(z)
}

fn physical_parameters(cfg: &RbmConfig<'_>) -> Vec<Complex64> {
    let n_charge_phys = cfg.n_charge_phys();
    let n_spin_phys = cfg.n_spin_phys();
    let n_general_phys = cfg.n_general_phys();
    let n_phys = n_charge_phys + n_spin_phys + n_general_phys;

    // Materialise the physical-layer parameter vector with the same
    // family ordering as `make_rbm_cnt`.
    let mut phys_params = vec![Complex64::new(0.0, 0.0); n_phys];
    for term in cfg.charge_phys {
        let idx = term.idx;
        if idx >= 0 && (idx as usize) < n_charge_phys {
            phys_params[idx as usize] = term.value;
        }
    }
    for term in cfg.spin_phys {
        let idx = term.idx;
        if idx >= 0 && (idx as usize) < n_spin_phys {
            phys_params[n_charge_phys + idx as usize] = term.value;
        }
    }
    for term in cfg.general_phys {
        let idx = term.idx;
        if idx >= 0 && (idx as usize) < n_general_phys {
            phys_params[n_charge_phys + n_spin_phys + idx as usize] = term.value;
        }
    }

    phys_params
}

/// C LogWeightRBM sums the physical biases by parameter index and the hidden
/// terms by neuron, both using the counters carried through sampling.
pub(super) fn log_weight(rbm_cnt: &[Complex64], cfg: &RbmConfig<'_>) -> f64 {
    let params = physical_parameters(cfg);
    let mut z = Complex64::ZERO;
    for (&p, &count) in params.iter().zip(rbm_cnt) {
        z += p * count;
    }
    for &count in &rbm_cnt[params.len()..] {
        z += rbm_math::log_cosh(count);
    }
    z.re
}

/// C 1.5.0 `LogRBMRatio` in rbm.c, with one principal log per block.
pub fn log_rbm_ratio(
    rbm_cnt_new: &[Complex64],
    rbm_cnt_old: &[Complex64],
    cfg: &RbmConfig<'_>,
) -> Complex64 {
    if !cfg.has_terms() {
        return Complex64::new(0.0, 0.0);
    }
    let phys_params = physical_parameters(cfg);
    let n_phys = phys_params.len();
    let n = rbm_cnt_new.len().min(rbm_cnt_old.len());
    let n_phys_eff = n_phys.min(n);

    let mut z = Complex64::new(0.0, 0.0);
    for i in 0..n_phys_eff {
        z += phys_params[i] * (rbm_cnt_new[i] - rbm_cnt_old[i]);
    }

    let n_hidden = n.saturating_sub(n_phys_eff);
    if n_hidden == 0 {
        return z;
    }

    let block_size = cfg.nblock_size_rbm_ratio.max(1);

    // Per hidden unit: the folded difference and the cosh-ratio factor.
    let unit = |hi: usize| -> (Complex64, Complex64) {
        let idx = n_phys_eff + hi;
        let mut rbm_new = rbm_cnt_new[idx];
        let mut rbm_old = rbm_cnt_old[idx];
        if rbm_new.re <= 0.0 {
            rbm_new = -rbm_new;
        }
        if rbm_old.re <= 0.0 {
            rbm_old = -rbm_old;
        }
        (
            rbm_new - rbm_old,
            crate::c_complex::divide(
                Complex64::new(1.0, 0.0) + rbm_math::exp(-2.0 * rbm_new),
                Complex64::new(1.0, 0.0) + rbm_math::exp(-2.0 * rbm_old),
            ),
        )
    };
    // Only independent terms run in parallel. C's one-thread OpenMP
    // reduction adds a fresh subtotal of differences for each block.
    let pooled = crate::threading::collect_terms(n_hidden, 60, || (), |_, hi| unit(hi));
    for start in (0..n_hidden).step_by(block_size) {
        let len = (n_hidden - start).min(block_size);
        // The implicit tail contributes differences of zero and factors
        // of one. It can complete a group, but never needs to be visited.
        let width = len + cfg.neutral_tail.min(block_size - len);
        let mut shift = Complex64::ZERO;
        let mut product = Complex64::ONE;
        let mut group = Complex64::ONE;
        for offset in 0..len {
            let hi = start + offset;
            let (difference, factor) = match &pooled {
                Some(values) => values[hi],
                None => unit(hi),
            };
            shift += difference;
            if width.is_multiple_of(8) {
                group *= factor;
                if offset % 8 == 7 || offset + 1 == len {
                    product *= group;
                    group = Complex64::ONE;
                }
            } else {
                product *= factor;
            }
        }
        z += shift;
        z += rbm_math::log(product);
    }
    z
}

/// `log_rbm_val(ele_num, data)` -- principal log of the RBM weight.
pub fn log_rbm_val(ele_num: &[i64], cfg: &RbmConfig<'_>) -> Complex64 {
    if !cfg.has_terms() {
        return Complex64::new(0.0, 0.0);
    }
    let n_site = cfg.n_site;
    if n_site == 0 || ele_num.len() < 2 * n_site {
        return Complex64::new(0.0, 0.0);
    }
    let n_charge = cfg.nneuron_charge;
    let n_spin = cfg.nneuron_spin;
    let n_general = cfg.nneuron_general;

    let mut hidden_charge = vec![Complex64::new(0.0, 0.0); n_charge];
    let mut hidden_spin = vec![Complex64::new(0.0, 0.0); n_spin];
    let mut hidden_general = vec![Complex64::new(0.0, 0.0); n_general];
    let mut z = Complex64::new(0.0, 0.0);

    // Physical layer biases.
    for term in cfg.charge_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site {
            continue;
        }
        let ri = ri as usize;
        z += term.value * Complex64::new((ele_num[ri] + ele_num[ri + n_site] - 1) as f64, 0.0);
    }
    for term in cfg.spin_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site {
            continue;
        }
        let ri = ri as usize;
        z += term.value * Complex64::new((ele_num[ri] - ele_num[ri + n_site]) as f64, 0.0);
    }
    for term in cfg.general_phys {
        let ri = term.site;
        if ri < 0 || (ri as usize) >= n_site || !(0..=1).contains(&term.spin) {
            continue;
        }
        let rsi = (ri as usize) + (term.spin as usize) * n_site;
        z += term.value * Complex64::new((2 * ele_num[rsi] - 1) as f64, 0.0);
    }

    // Hidden-layer biases.
    for term in cfg.charge_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_charge {
            continue;
        }
        hidden_charge[hi as usize] += term.value;
    }
    for term in cfg.spin_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_spin {
            continue;
        }
        hidden_spin[hi as usize] += term.value;
    }
    for term in cfg.general_hidden {
        let hi = term.site;
        if hi < 0 || (hi as usize) >= n_general {
            continue;
        }
        hidden_general[hi as usize] += term.value;
    }

    // Physical <-> hidden couplings.
    for term in cfg.charge_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0 || (ri as usize) >= n_site || hi < 0 || (hi as usize) >= n_charge {
            continue;
        }
        let ri = ri as usize;
        let xi = (ele_num[ri] + ele_num[ri + n_site] - 1) as f64;
        hidden_charge[hi as usize] += term.value * Complex64::new(xi, 0.0);
    }
    for term in cfg.spin_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0 || (ri as usize) >= n_site || hi < 0 || (hi as usize) >= n_spin {
            continue;
        }
        let ri = ri as usize;
        let xi = (ele_num[ri] - ele_num[ri + n_site]) as f64;
        hidden_spin[hi as usize] += term.value * Complex64::new(xi, 0.0);
    }
    for term in cfg.general_phys_hidden {
        let ri = term.site1;
        let hi = term.site2;
        if ri < 0
            || (ri as usize) >= n_site
            || !(0..=1).contains(&term.spin)
            || hi < 0
            || (hi as usize) >= n_general
        {
            continue;
        }
        let rsi = (ri as usize) + (term.spin as usize) * n_site;
        let xi = (2 * ele_num[rsi] - 1) as f64;
        hidden_general[hi as usize] += term.value * Complex64::new(xi, 0.0);
    }

    // C `rbm.c:56` `omp parallel for ... reduction(+:z)` over the hidden units: the
    // pooled path evaluates log cosh per unit concurrently and sums the values
    // serially in unit order (charge, spin, general), equal to the serial loops.
    if crate::threading::inner_parallel_work(n_charge + n_spin + n_general, 40) {
        let hidden: Vec<Complex64> = hidden_charge
            .into_iter()
            .chain(hidden_spin)
            .chain(hidden_general)
            .collect();
        let values = crate::threading::collect_terms(
            hidden.len(),
            40,
            || (),
            |_, i| log_cosh_stable(hidden[i]),
        )
        .expect("gate checked above");
        for value in values {
            z += value;
        }
        return z;
    }
    for v in hidden_charge {
        z += log_cosh_stable(v);
    }
    for v in hidden_spin {
        z += log_cosh_stable(v);
    }
    for v in hidden_general {
        z += log_cosh_stable(v);
    }
    z
}

/// Write RBM derivatives into a view starting after the projection block.
/// Physical slots are assigned; hidden/coupling contributions accumulate,
/// including shared indices. Short views remain untouched as in Julia.
pub fn set_rbm_diff(
    out: &mut [Complex64],
    cnt: &[Complex64],
    ele_num: &[i64],
    cfg: &RbmConfig<'_>,
) {
    let widths = cfg.section_widths;
    let total = widths.iter().sum::<usize>();
    if total == 0 || out.len() < 2 * total {
        return;
    }
    let physical = widths[..3].iter().sum::<usize>();
    let hidden = widths[3..6].iter().sum::<usize>();
    let neurons = [
        cfg.n_charge_neuron(),
        cfg.n_spin_neuron(),
        cfg.n_general_neuron(),
    ];
    let cnt_offsets = [
        physical,
        physical + neurons[0],
        physical + neurons[0] + neurons[1],
    ];
    let imaginary = Complex64::new(0.0, 1.0);
    // C `rbm.c` evaluates the per-neuron `tanh` under `omp parallel for`. The pooled
    // path computes every hidden counter's `tanh` concurrently; the accumulation into
    // `out` below stays serial in term order (shared indices add in input order), so
    // the result is identical to the serial path, which evaluates `tanh` per term.
    let hidden_counters = neurons.iter().sum::<usize>();
    let pooled_tanh = crate::threading::collect_terms(
        hidden_counters,
        20,
        || (),
        |_, k| cnt.get(physical + k).map(|&value| rbm_math::tanh(value)),
    );
    let tanh_of = |counter: usize, value: Complex64| -> Complex64 {
        match &pooled_tanh {
            Some(values) => values[counter - physical].unwrap_or_else(|| rbm_math::tanh(value)),
            None => rbm_math::tanh(value),
        }
    };
    for (index, &value) in cnt.iter().take(physical).enumerate() {
        out[2 * index] = value;
        out[2 * index + 1] = imaginary * value;
    }
    for term in cfg.charge_hidden {
        let (hi, index) = (term.site, term.idx);
        if hi < 0 || index < 0 || hi as usize >= neurons[0] || index as usize >= widths[3] {
            continue;
        }
        let counter = cnt_offsets[0] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let value = tanh_of(counter, value);
        let parameter = physical + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
    for term in cfg.spin_hidden {
        let (hi, index) = (term.site, term.idx);
        if hi < 0 || index < 0 || hi as usize >= neurons[1] || index as usize >= widths[4] {
            continue;
        }
        let counter = cnt_offsets[1] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let value = tanh_of(counter, value);
        let parameter = physical + widths[3] + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
    for term in cfg.general_hidden {
        let (hi, index) = (term.site, term.idx);
        if hi < 0 || index < 0 || hi as usize >= neurons[2] || index as usize >= widths[5] {
            continue;
        }
        let counter = cnt_offsets[2] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let value = tanh_of(counter, value);
        let parameter = physical + widths[3] + widths[4] + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
    for term in cfg.charge_phys_hidden {
        let (ri, hi, index) = (term.site1, term.site2, term.idx);
        if ri < 0
            || ri as usize >= cfg.n_site
            || hi < 0
            || index < 0
            || hi as usize >= neurons[0]
            || index as usize >= widths[6]
        {
            continue;
        }
        let counter = cnt_offsets[0] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let xi = (ele_num[ri as usize] + ele_num[ri as usize + cfg.n_site] - 1) as f64;
        let value = xi * tanh_of(counter, value);
        let parameter = physical + hidden + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
    for term in cfg.spin_phys_hidden {
        let (ri, hi, index) = (term.site1, term.site2, term.idx);
        if ri < 0
            || ri as usize >= cfg.n_site
            || hi < 0
            || index < 0
            || hi as usize >= neurons[1]
            || index as usize >= widths[7]
        {
            continue;
        }
        let counter = cnt_offsets[1] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let xi = (ele_num[ri as usize] - ele_num[ri as usize + cfg.n_site]) as f64;
        let value = xi * tanh_of(counter, value);
        let parameter = physical + hidden + widths[6] + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
    for term in cfg.general_phys_hidden {
        let (ri, hi, index) = (term.site1, term.site2, term.idx);
        if ri < 0
            || ri as usize >= cfg.n_site
            || hi < 0
            || index < 0
            || hi as usize >= neurons[2]
            || index as usize >= widths[8]
            || !(0..=1).contains(&term.spin)
        {
            continue;
        }
        let counter = cnt_offsets[2] + hi as usize;
        let Some(&value) = cnt.get(counter) else {
            continue;
        };
        let xi = (2 * ele_num[ri as usize + term.spin as usize * cfg.n_site] - 1) as f64;
        let value = xi * tanh_of(counter, value);
        let parameter = physical + hidden + widths[6] + widths[7] + index as usize;
        out[2 * parameter] += value;
        out[2 * parameter + 1] += imaginary * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_cfg<'a>() -> RbmConfig<'a> {
        RbmConfig {
            section_widths: [0; 9],
            n_site: 4,
            nblock_size_rbm_ratio: 16,
            neutral_tail: 0,
            nneuron_charge: 0,
            nneuron_spin: 0,
            nneuron_general: 0,
            charge_phys: &[],
            spin_phys: &[],
            general_phys: &[],
            charge_hidden: &[],
            spin_hidden: &[],
            general_hidden: &[],
            charge_phys_hidden: &[],
            spin_phys_hidden: &[],
            general_phys_hidden: &[],
        }
    }

    #[test]
    fn make_rbm_cnt_no_terms_returns_empty() {
        let cfg = empty_cfg();
        let ele_num = vec![1, 0, 0, 0, 0, 1, 0, 0];
        assert!(make_rbm_cnt(&ele_num, &cfg).is_empty());
    }

    #[test]
    fn log_rbm_val_no_terms_is_zero() {
        let cfg = empty_cfg();
        let ele_num = vec![1, 0, 0, 0, 0, 1, 0, 0];
        assert_eq!(log_rbm_val(&ele_num, &cfg), Complex64::new(0.0, 0.0));
    }

    #[test]
    fn log_rbm_ratio_no_terms_is_zero() {
        let cfg = empty_cfg();
        let new = vec![Complex64::new(1.0, 0.0); 3];
        let old = vec![Complex64::new(0.5, 0.0); 3];
        assert_eq!(log_rbm_ratio(&new, &old, &cfg), Complex64::new(0.0, 0.0));
    }

    #[test]
    fn make_rbm_cnt_charge_phys_only() {
        // 2 sites, 2 charge-phys terms (one per site, both idx=0 so the
        // single counter sums (n0+n1-1) over both sites).
        let terms = vec![
            ChargeRBMPhysLayerTerm {
                site: 0,
                idx: 0,
                value: Complex64::new(0.3, 0.0),
                is_complex: false,
            },
            ChargeRBMPhysLayerTerm {
                site: 1,
                idx: 0,
                value: Complex64::new(0.7, 0.0),
                is_complex: false,
            },
        ];
        let cfg = RbmConfig {
            section_widths: [1, 0, 0, 0, 0, 0, 0, 0, 0],
            n_site: 2,
            nblock_size_rbm_ratio: 16,
            neutral_tail: 0,
            nneuron_charge: 0,
            nneuron_spin: 0,
            nneuron_general: 0,
            charge_phys: &terms,
            spin_phys: &[],
            general_phys: &[],
            charge_hidden: &[],
            spin_hidden: &[],
            general_hidden: &[],
            charge_phys_hidden: &[],
            spin_phys_hidden: &[],
            general_phys_hidden: &[],
        };
        // Up at 0, down at 1 -> site 0: 1+0-1=0, site 1: 0+1-1=0.
        let ele_num = vec![1, 0, 0, 1];
        let cnt = make_rbm_cnt(&ele_num, &cfg);
        assert_eq!(cnt, vec![Complex64::new(0.0, 0.0)]);
        // Doublon at 0, empty at 1 -> 2-1 + 0-1 = 0.
        let ele_num = vec![1, 0, 1, 0];
        let cnt = make_rbm_cnt(&ele_num, &cfg);
        assert_eq!(cnt, vec![Complex64::new(0.0, 0.0)]);
        // Doublon at 0, doublon at 1 -> 1 + 1 = 2.
        let ele_num = vec![1, 1, 1, 1];
        let cnt = make_rbm_cnt(&ele_num, &cfg);
        assert_eq!(cnt, vec![Complex64::new(2.0, 0.0)]);
    }

    #[test]
    fn update_then_make_match_for_charge_phys() {
        let terms = vec![
            ChargeRBMPhysLayerTerm {
                site: 0,
                idx: 0,
                value: Complex64::new(0.3, 0.0),
                is_complex: false,
            },
            ChargeRBMPhysLayerTerm {
                site: 1,
                idx: 0,
                value: Complex64::new(0.7, 0.0),
                is_complex: false,
            },
        ];
        let cfg = RbmConfig {
            section_widths: [1, 0, 0, 0, 0, 0, 0, 0, 0],
            n_site: 2,
            nblock_size_rbm_ratio: 16,
            neutral_tail: 0,
            nneuron_charge: 0,
            nneuron_spin: 0,
            nneuron_general: 0,
            charge_phys: &terms,
            spin_phys: &[],
            general_phys: &[],
            charge_hidden: &[],
            spin_hidden: &[],
            general_hidden: &[],
            charge_phys_hidden: &[],
            spin_phys_hidden: &[],
            general_phys_hidden: &[],
        };
        // Start: up at 0, down at 0 (doublon at site 0, hole at site 1).
        let mut ele_num = vec![1, 0, 1, 0];
        let old = make_rbm_cnt(&ele_num, &cfg);
        // Hop up from site 0 -> 1 (post-hop ele_num for projection updates,
        // but RBM update only reads ri/rj/spin so we don't actually need
        // ele_num to match -- we just update it for the parity check).
        let mut new = old.clone();
        update_rbm_cnt_hopping(&mut new, &old, 0, 1, 0, &cfg);
        ele_num[0] = 0;
        ele_num[1] = 1;
        let fresh = make_rbm_cnt(&ele_num, &cfg);
        assert_eq!(new, fresh);
    }

    #[test]
    fn log_cosh_stable_matches_log_cosh_for_simple_args() {
        use approx::assert_relative_eq;
        let z = Complex64::new(0.5, 0.25);
        let direct = z.cosh().ln();
        let ours = log_cosh_stable(z);
        assert_relative_eq!(direct.re, ours.re, max_relative = 1e-12);
        // Imaginary parts can disagree by 2π because of the principal-log
        // branch flip; just verify the modulus difference.
        let diff = (direct - ours).norm();
        assert!(diff < 1e-12);
    }
}
