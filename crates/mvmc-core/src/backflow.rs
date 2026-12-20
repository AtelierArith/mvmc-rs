//! Configuration-dependent pairing for C mVMC 1.5.0 BackFlow.
//!
//! Normal orbitals use NSPGaussLeg=1 and no OptTrans, so only opposite-spin
//! blocks survive in `MakeSlaterElmBF_fcmp_qp_to`. FSZ antisymmetrizes
//! directed entries for all four spin blocks in `MakeSlaterElmBF_fsz_qp`.
//! Keep both directions in C summation order even if roundoff makes the
//! resulting blocks slightly different from exact negative transposes.

use crate::pfaffian::CalcMAllError;
use mvmc_expert_parsers::{Backflow, ExpertModeData};
use num_complex::Complex64;

use crate::state::SlaterMatrixData;

pub(crate) mod fsz;

#[derive(Clone, Copy)]
struct Entry {
    site: usize,
    coordinate: usize,
    phase: i64,
}

/// Sparse groups 0 and 1 of C's MakeProjBFCnt. For either spin the four
/// channels are self, doublon-hole, opposite singles, and the two mixed cases.
/// Group by channel while preserving the BFRange file order inside each group.
struct Counts {
    entries: Vec<Entry>,
    offsets: Vec<usize>,
}

impl Counts {
    fn new(bf: &Backflow, ele_num: &[i64]) -> Self {
        let n = bf.ranges.len();
        let mut entries = Vec::with_capacity(2 * n);
        let mut offsets = Vec::with_capacity(8 * n + 1);
        let mut groups: [Vec<Entry>; 4] = std::array::from_fn(|_| Vec::new());
        for (i, bonds) in bf.ranges.iter().enumerate() {
            for s in 0..2 {
                let occupancy = |r: usize| (ele_num[s * n + r], ele_num[(1 - s) * n + r]);
                let center = occupancy(i);
                for bond in bonds {
                    let channel = match (center, occupancy(bond.site)) {
                        ((1, 1), (0, 0)) => 1,
                        ((1, 0), (0, 1)) => 2,
                        ((1, 1), (0, 1)) | ((1, 0), (0, 0)) => 3,
                        _ if i == bond.site => 0,
                        _ => continue,
                    };
                    groups[channel].push(Entry {
                        site: bond.site,
                        coordinate: 3 * bond.shell.saturating_sub(1) + channel,
                        phase: bond.phase,
                    });
                }
                for group in &mut groups {
                    offsets.push(entries.len());
                    entries.append(group);
                }
            }
        }
        offsets.push(entries.len());
        Self { entries, offsets }
    }

    fn group(&self, i: usize, spin: usize, channel: usize) -> &[Entry] {
        let pos = 8 * i + 4 * spin + channel;
        &self.entries[self.offsets[pos]..self.offsets[pos + 1]]
    }
}

/// BFSetupIndex numbers the upper triangle in row order.
fn parameter_index(size: usize, left: usize, right: usize) -> usize {
    let (a, b) = (left.min(right), left.max(right));
    a * size - a * (a + 1) / 2 + b
}

pub(super) struct Pairing<'a> {
    data: &'a ExpertModeData,
    bf: &'a Backflow,
    counts: Counts,
    translated: Vec<(usize, i64)>,
}

impl<'a> Pairing<'a> {
    pub(super) fn new(data: &'a ExpertModeData, ele_num: &[i64]) -> Self {
        let bf = data.backflow.as_ref().expect("validated BackFlow");
        Self {
            data,
            bf,
            counts: Counts::new(bf, ele_num),
            translated: vec![(0, 0); bf.ranges.len()],
        }
    }

    pub(super) fn project(&mut self, qp: usize) {
        for (i, mapped) in self.translated.iter_mut().enumerate() {
            *mapped = crate::qp::translated_site(self.data, i, 0, qp, true);
        }
    }

    /// Visit signed products of an orbital and one BackFlow parameter.
    /// None denotes a constant coefficient of one on the bare orbital.
    fn terms(
        &self,
        i: usize,
        j: usize,
        spin: usize,
        fsz_spin: Option<usize>,
        mut visit: impl FnMut(usize, Option<usize>, f64),
    ) {
        let n = self.bf.ranges.len();
        let other = fsz_spin.unwrap_or(1 - spin);
        let indices = self.data.orbital_idx_matrix.as_ref().unwrap();
        let signs = self.data.orbital_sgn_matrix.as_ref().unwrap();
        let mut emit = |left: Entry, right: Entry, parameter, scale: i64| {
            let (k, sk) = self.translated[left.site];
            let (l, sl) = self.translated[right.site];
            let (u, v) = match fsz_spin {
                Some(t) => (k + spin * n, l + t * n),
                None if spin == 0 => (k, l),
                None => (l, k),
            };
            // BFValidateSeamTransforms guarantees phase(Ti,Tk)=si*sk*phase(i,k).
            // Both center signs cancel against the QP endpoint signs.
            let sign = scale * left.phase * right.phase * sk * sl * signs[(u, v)];
            visit(indices[(u, v)] as usize, parameter, sign as f64);
        };
        for xn in 0..4 {
            let left = self.counts.group(i, spin, xn);
            if left.is_empty() {
                continue;
            }
            for xm in usize::from(xn == 0)..4 {
                let right = self.counts.group(j, other, xm);
                for &k in left {
                    for &l in right {
                        let p = parameter_index(self.bf.n_range_idx, k.coordinate, l.coordinate);
                        emit(k, l, Some(p), -1);
                    }
                }
            }
        }
        let eta =
            !self.counts.group(i, spin, 1).is_empty() || !self.counts.group(j, other, 1).is_empty();
        emit(
            self.counts.group(i, spin, 0)[0],
            self.counts.group(j, other, 0)[0],
            eta.then_some(0),
            1,
        );
    }

    fn coefficient(&self, p: Option<usize>) -> Complex64 {
        match p {
            None => Complex64::ONE,
            Some(0) => self.bf.params[0].re.into(),
            Some(k) => self.bf.params[k],
        }
    }

    fn oriented(&self, i: usize, j: usize, spin: usize, fsz_spin: Option<usize>) -> Complex64 {
        let mut value = Complex64::ZERO;
        self.terms(i, j, spin, fsz_spin, |orb, p, sign| {
            value += self.coefficient(p) * sign * self.data.slater_params[orb];
        });
        value
    }

    fn value(&self, i: usize, j: usize, spin: usize) -> Complex64 {
        let value = self.oriented(i, j, spin, None);
        if spin == 0 {
            value
        } else {
            -value
        }
    }

    pub(super) fn value_fsz(&self, i: usize, j: usize, s: usize, t: usize) -> Complex64 {
        self.oriented(i, j, s, Some(t)) - self.oriented(j, i, t, Some(s))
    }

    fn write_normal_block(&self, idx: &[i64], n: usize, f: &mut [Complex64]) {
        let ne = idx.len() / 2;
        for (column, &down) in f.chunks_exact_mut(n).zip(&idx[ne..]) {
            for (entry, &up) in column.iter_mut().zip(&idx[..ne]) {
                *entry = -self.value(down as usize, up as usize, 1);
            }
        }
    }

    fn write_general_block(&self, idx: &[i64], spins: &[i64], f: &mut [Complex64]) {
        let n = idx.len();
        for j in 0..n {
            f[j * n + j] = Complex64::ZERO;
            for i in 0..j {
                let z = self.value_fsz(
                    idx[i] as usize,
                    idx[j] as usize,
                    spins[i] as usize,
                    spins[j] as usize,
                );
                f[j * n + i] = z;
                f[i * n + j] = -z;
            }
        }
    }

    /// C SlaterElmBFDiff_fsz and BackFlowDiff_fsz contract each directed
    /// entry with the skew inverse. Both orientations are visited, so
    /// antisymmetrization cancels the Pfaffian derivative's factor 1/2.
    fn derivatives_fsz(
        &mut self,
        idx: &[i64],
        spins: &[i64],
        matrix: &SlaterMatrixData,
        ip: Complex64,
        orbital_out: &mut [Complex64],
        bf_out: &mut [Complex64],
    ) {
        let inv_ip = crate::c_complex::divide(Complex64::ONE, ip);
        let mut orbital = vec![Complex64::ZERO; self.data.slater_params.len()];
        let mut bf = vec![Complex64::ZERO; 2 * self.bf.params.len()];
        orbital_out.fill(Complex64::ZERO);
        bf_out.fill(Complex64::ZERO);
        let weights = &self.data.qp_weights.as_ref().unwrap().qp_full_weight;
        for (qp, &weight) in weights.iter().enumerate() {
            self.project(qp);
            orbital.fill(Complex64::ZERO);
            bf.fill(Complex64::ZERO);
            for (i, &ri) in idx.iter().enumerate() {
                for (j, &rj) in idx.iter().enumerate() {
                    let pref = -matrix.inv_m.get(qp, j, i) * matrix.pf_m[qp];
                    self.terms(
                        ri as usize,
                        rj as usize,
                        spins[i] as usize,
                        Some(spins[j] as usize),
                        |orb, p, sign| {
                            orbital[orb] += pref * (self.coefficient(p) * sign);
                            if let Some(k) = p {
                                let term = pref * (sign * self.data.slater_params[orb]);
                                bf[2 * k] += term;
                                // Eta only depends on Re(ProjBF[0]).
                                if k != 0 {
                                    bf[2 * k + 1] += term * Complex64::I;
                                }
                            }
                        },
                    );
                }
            }
            // C applies 1/ip inside the QP reduction for BackFlow,
            // and after the reduction for Slater parameters.
            for (out, &z) in orbital_out.as_chunks_mut::<2>().0.iter_mut().zip(&orbital) {
                out[0] += weight * z;
                out[1] += weight * z * Complex64::I;
            }
            let scale = weight * inv_ip;
            for (out, &z) in bf_out.iter_mut().zip(&bf) {
                *out += scale * z;
            }
        }
        for out in orbital_out {
            *out *= inv_ip;
        }
    }
}

/// Rebuild both Slater tables for the current sample or candidate.
pub fn rebuild(data: &ExpertModeData, ele_num: &[i64], matrix: &mut SlaterMatrixData) {
    let mut pairing = Pairing::new(data, ele_num);
    let n = pairing.bf.ranges.len();
    let slater = matrix.slater_elm.as_mut_slice();
    slater.fill(Complex64::ZERO);
    for (qp, plane) in slater.chunks_exact_mut(4 * n * n).enumerate() {
        pairing.project(qp);
        if data.i_flg_orbital_general != 0 {
            for a in 0..2 * n {
                for b in a + 1..2 * n {
                    let z = pairing.value_fsz(a % n, b % n, a / n, b / n);
                    plane[a + 2 * n * b] = z;
                    plane[b + 2 * n * a] = -z;
                }
            }
            continue;
        }
        for i in 0..n {
            for j in 0..n {
                plane[i + 2 * n * (n + j)] = pairing.value(i, j, 0);
                plane[i + n + 2 * n * j] = pairing.value(i, j, 1);
            }
        }
    }
    matrix.refresh_real_slater();
}

// C BFStableFactor uses (-1)^(Ne*(Ne-1)/2) det F for the normal block.
// tenferro 0.15 CPU uses tlinalg 0.16 lu.rs (P F = L U). Solve L Y = P, U X = Y.
// Keep one serial engine on each worker across proposal and commit calls.
thread_local! {
    static ENGINE: std::cell::RefCell<crate::tenferro_engine::SerialEngine> =
        std::cell::RefCell::new(crate::tenferro_engine::SerialEngine::new());
}

#[derive(Clone, Copy, PartialEq)]
enum FactorMode {
    Proposal,
    Committed,
    GeneralInverse,
}

// C checks the first zero pivot even when the determinant itself is unused.
// A proposal stops before solving, so its occupied block stays untouched.
fn finish_lu<T: tenferro_linalg::LinalgScalar + Into<Complex64>>(
    lu: &mut tenferro_linalg::Lu<tenferro_tensor::TypedTensor<T>>,
    mode: FactorMode,
    qp: usize,
    engine: &mut dyn tenferro_tensor::Engine,
    output: Option<&mut [T]>,
) -> tenferro_tensor::Result<Result<Complex64, CalcMAllError>> {
    use tenferro_linalg::{LinalgOps, TriangularSolveOptions, Uplo};
    use tenferro_tensor::{Dest, TypedTensorViewMut};
    let n = lu.u.shape()[0];
    let u = lu.u.host_data()?;
    let mut det = lu.parity.host_data()?[0].into();
    for i in 0..n {
        let diag = u[i * (n + 1)].into();
        if diag == Complex64::ZERO {
            return Ok(if mode == FactorMode::Proposal {
                Ok(Complex64::ZERO)
            } else {
                Err(CalcMAllError::ZeroPivot { qp, info: i + 1 })
            });
        }
        if mode != FactorMode::GeneralInverse {
            det *= diag;
        }
    }
    if n & 2 != 0 {
        det = -det;
    }
    if mode != FactorMode::Proposal {
        let y = lu.l.triangular_solve(&lu.p, engine)?;
        let upper = TriangularSolveOptions::default().uplo(Uplo::Upper);
        // After L Y = P, the compact P buffer is free for the real inverse.
        let dst = match output {
            Some(block) => Dest::overwrite(TypedTensorViewMut::from_col_major(&[n, n], block)?),
            None => Dest::overwrite(&mut lu.p),
        };
        lu.u.triangular_solve_into(&y, &upper, engine, dst)?;
    }
    Ok(Ok(det))
}

fn factor(
    f: &mut [Complex64],
    n: usize,
    complex: bool,
    mode: FactorMode,
    qp: usize,
) -> Result<Complex64, CalcMAllError> {
    use tenferro_linalg::LinalgOps;
    use tenferro_tensor::TypedTensorView;
    let invert = mode != FactorMode::Proposal;
    assert_eq!(f.len(), n * n);
    if n == 0 {
        return Err(CalcMAllError::InputShape {
            reason: "BackFlow requires at least one pair",
        });
    }
    if f.iter().any(|z| !z.is_finite()) {
        return Err(CalcMAllError::NonFinitePfaffian { qp });
    }
    let shape = [n, n];
    let pf = ENGINE
        .with_borrow_mut(|engine| {
            engine.exec(|e| {
                if complex {
                    let mut lu = TypedTensorView::from_col_major(&shape, &*f)?.lu(e)?;
                    finish_lu(&mut lu, mode, qp, e, Some(f))
                } else {
                    let mut lu = crate::tenferro_engine::real_part_view(&shape, f)?.lu(e)?;
                    let result = finish_lu(&mut lu, mode, qp, e, None)?;
                    if invert && result.is_ok() {
                        for (dst, &x) in f.iter_mut().zip(lu.p.host_data()?) {
                            *dst = x.into();
                        }
                    }
                    Ok(result)
                }
            })
        })
        .map_err(|_| CalcMAllError::InputShape {
            reason: "tenferro BackFlow block factorization failed",
        })??;
    if !pf.is_finite() || (invert && f.iter().any(|z| !z.is_finite())) {
        return Err(CalcMAllError::NonFinitePfaffian { qp });
    }
    Ok(pf)
}

/// A virtual move can change every pairing entry. Factor only the occupied
/// submatrix, without building inverses or mutating the current sample.
pub(crate) fn overlap(
    data: &ExpertModeData,
    ele_idx: &[i64],
    ele_num: &[i64],
    all_complex: bool,
) -> Complex64 {
    occupied_overlap(data, ele_idx, ele_num, all_complex, false)
        .unwrap_or(Complex64::new(f64::NAN, 0.0))
}

/// Require an invertible block in each sector for committed and Lanczos states.
pub(crate) fn occupied_overlap(
    data: &ExpertModeData,
    ele_idx: &[i64],
    ele_num: &[i64],
    all_complex: bool,
    require_inverse: bool,
) -> Result<Complex64, CalcMAllError> {
    let sectors = data.qp_weights.as_ref().unwrap().qp_full_weight.len();
    let mode = if require_inverse {
        Evaluation::Prepare
    } else {
        trial_mode(data)
    };
    occupied_range(data, ele_idx, ele_num, all_complex, mode, 0..sectors, None)
}

/// C BFComputeCanonicalNonFszPath. Only the positive identity uses the
/// determinant directly for proposals. Recovery always uses the skew form.
pub(crate) fn trial_mode(data: &ExpertModeData) -> Evaluation {
    path_selection(data).0
}

pub(crate) fn path_selection(data: &ExpertModeData) -> (Evaluation, &'static str) {
    if data
        .backflow
        .as_ref()
        .is_some_and(|bf| bf.force_canonical_nonfsz)
    {
        return (Evaluation::Skew, "forced_canonical");
    }
    let count = data.modpara.nmp_trans.unsigned_abs();
    if count > 1 {
        return (Evaluation::Skew, "multiple_transformations");
    }
    if count == 0 || data.modpara.nsite <= 0 || data.qp_trans_entries.is_empty() {
        return (Evaluation::Skew, "missing_transformation");
    }
    for i in 0..data.modpara.nsite as usize {
        let (site, sign) = crate::qp::translated_site(data, i, 0, 0, true);
        if site != i {
            return (Evaluation::Skew, "nonidentity_transformation");
        }
        if sign != 1 {
            return (Evaluation::Skew, "nonpositive_transformation_sign");
        }
    }
    (Evaluation::Determinant, "identity_all_positive")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Evaluation {
    Determinant,
    Skew,
    Prepare,
}

/// Unfactored occupied blocks retained for a single proposal. All trial,
/// inverse preparation and recovery stages use the same candidate. A new move
/// rebuilds every block, including pairings between particles that did not move.
#[derive(Default)]
pub(crate) struct ProposalBlocks {
    values: Vec<Complex64>,
    first_qp: usize,
    block_len: usize,
}

impl ProposalBlocks {
    pub(crate) fn rebuild(
        &mut self,
        data: &ExpertModeData,
        idx: &[i64],
        num: &[i64],
        spins: Option<&[i64]>,
        sectors: std::ops::Range<usize>,
    ) {
        self.first_qp = sectors.start;
        let n = if spins.is_some() {
            idx.len()
        } else {
            idx.len() / 2
        };
        self.block_len = n * n;
        self.values
            .resize(sectors.len() * self.block_len, Complex64::ZERO);
        if sectors.is_empty() {
            return;
        }
        let mut pairing = Pairing::new(data, num);
        for (qp, block) in sectors.zip(self.values.chunks_exact_mut(self.block_len)) {
            pairing.project(qp);
            if let Some(spins) = spins {
                pairing.write_general_block(idx, spins, block);
            } else {
                pairing.write_normal_block(idx, n, block);
            }
        }
    }

    fn block(&self, qp: usize) -> &[Complex64] {
        let first = (qp - self.first_qp) * self.block_len;
        &self.values[first..first + self.block_len]
    }
}

/// C CalculatePfM_BF_from_workspace calls complex ZSKPFA('U','P'), even
/// for real parameters. A zero paired pivot means a zero contribution.
/// The lower-first colmat reduction changes a trial decision even with
/// identity padding at n >= 64 (see the #1356 audit).
fn skew_pfaffian(f: &mut [Complex64], pivots: &mut [pfapack::PivotIndex1Based]) -> Complex64 {
    let mut mat = pfapack::SqMat::new(f, pivots.len());
    if pfapack::ltl::zsktf2_partial(&mut mat, pivots).is_err() {
        Complex64::ZERO
    } else {
        pfapack::utu2pfa_complex(&mat, pivots)
    }
}

pub(crate) fn occupied_range(
    data: &ExpertModeData,
    ele_idx: &[i64],
    ele_num: &[i64],
    all_complex: bool,
    mode: Evaluation,
    sectors: std::ops::Range<usize>,
    blocks: Option<&ProposalBlocks>,
) -> Result<Complex64, CalcMAllError> {
    if sectors.is_empty() {
        return Ok(Complex64::ZERO);
    }
    let mut pairing = blocks.is_none().then(|| Pairing::new(data, ele_num));
    let ne = ele_idx.len() / 2;
    let skew = mode == Evaluation::Skew;
    let n = if skew { 2 * ne } else { ne };
    let mut f = vec![Complex64::ZERO; n * n];
    let mut skew_pivots = vec![pfapack::PivotIndex1Based(0); if skew { n } else { 0 }];
    let mut ip = Complex64::ZERO;
    for qp in sectors {
        let weight = data.qp_weights.as_ref().unwrap().qp_full_weight[qp];
        if skew {
            f.fill(Complex64::ZERO);
        }
        // C stores -Slater[down][up] in column Ne+j, row i in the
        // skew representation. ZSKPFA reads only the upper triangle.
        let columns = &mut f[(n - ne) * n..];
        if let Some(blocks) = blocks {
            for (dst, src) in columns
                .chunks_exact_mut(n)
                .zip(blocks.block(qp).chunks_exact(ne))
            {
                dst[..ne].copy_from_slice(src);
            }
        } else if let Some(pairing) = &mut pairing {
            pairing.project(qp);
            pairing.write_normal_block(ele_idx, n, columns);
        }
        let pf = if skew {
            let pf = skew_pfaffian(&mut f, &mut skew_pivots);
            if !pf.is_finite() || (!all_complex && pf.im.abs() > 1e-12 * (1. + pf.re.abs())) {
                return Err(CalcMAllError::NonFinitePfaffian { qp });
            }
            pf
        } else {
            factor(
                &mut f,
                ne,
                all_complex,
                if mode == Evaluation::Prepare {
                    FactorMode::Committed
                } else {
                    FactorMode::Proposal
                },
                qp,
            )?
        };
        if all_complex {
            ip += weight * pf;
        } else {
            ip.re += weight.re * pf.re;
        }
    }
    Ok(ip)
}

/// Committed samples require every sector's inverse, including sectors
/// whose weight in the projected sum vanishes (C BFStableFactor).
pub(crate) fn refresh(
    data: &ExpertModeData,
    ele_idx: &[i64],
    ele_num: &[i64],
    matrix: &mut SlaterMatrixData,
) -> Result<(), CalcMAllError> {
    rebuild(data, ele_num, matrix);
    let n = data.modpara.nsite as usize;
    let ne = ele_idx.len() / 2;
    let complex = matrix.pf_m_real.is_empty();
    let mut f = vec![Complex64::ZERO; ne * ne];
    for qp in 0..matrix.pf_m.len() {
        for (j, &down) in ele_idx[ne..].iter().enumerate() {
            for (i, &up) in ele_idx[..ne].iter().enumerate() {
                f[j * ne + i] = -matrix.slater_elm.get(qp, n + down as usize, up as usize);
            }
        }
        let pf = factor(&mut f, ne, complex, FactorMode::Committed, qp)?;
        matrix.pf_m[qp] = pf;
        let inv = matrix.inv_m.qp_matrix_slice_mut(qp);
        inv.fill(Complex64::ZERO);
        for j in 0..ne {
            for i in 0..ne {
                let z = f[j * ne + i];
                inv[(ne + i) * 2 * ne + j] = z;
                inv[j * 2 * ne + ne + i] = -z;
            }
        }
        if !complex {
            matrix.pf_m_real[qp] = pf.re;
            for (slot, z) in matrix
                .inv_m_real
                .qp_matrix_slice_mut(qp)
                .iter_mut()
                .zip(inv)
            {
                *slot = z.re;
            }
        }
    }
    Ok(())
}

/// Log derivatives in C's interleaved real/imaginary SR slots. Collect all
/// terms using the same parameter before contracting each occupied pair, as
/// in BFCanonicalDirectedDerivativeCoefficients and BackFlowDiffCanonical_fcmp.
#[allow(clippy::too_many_arguments)]
pub fn derivatives(
    data: &ExpertModeData,
    ele_idx: &[i64],
    ele_spn: Option<&[i64]>,
    ele_num: &[i64],
    matrix: &SlaterMatrixData,
    ip: Complex64,
    orbital_out: &mut [Complex64],
    bf_out: &mut [Complex64],
) {
    let mut pairing = Pairing::new(data, ele_num);
    if let Some(spins) = ele_spn {
        pairing.derivatives_fsz(ele_idx, spins, matrix, ip, orbital_out, bf_out);
        return;
    }
    let mut coeff = vec![Complex64::ZERO; data.slater_params.len() + pairing.bf.params.len()];
    let ne = ele_idx.len() / 2;
    let real = !matrix.pf_m_real.is_empty();
    orbital_out.fill(Complex64::ZERO);
    bf_out.fill(Complex64::ZERO);
    for (qp, &weight) in data
        .qp_weights
        .as_ref()
        .unwrap()
        .qp_full_weight
        .iter()
        .enumerate()
    {
        pairing.project(qp);
        let pf = if real {
            matrix.pf_m_real[qp].into()
        } else {
            matrix.pf_m[qp]
        };
        let factor = crate::c_complex::divide(-0.5 * weight * pf, ip);
        for (i, &ri) in ele_idx.iter().enumerate() {
            let spin = i / ne;
            let offset = (1 - spin) * ne;
            for (j, &rj) in ele_idx.iter().enumerate().skip(offset).take(ne) {
                let inv = if real {
                    matrix.inv_m_real.get(qp, j, i).into()
                } else {
                    matrix.inv_m.get(qp, j, i)
                };
                let contraction = factor * inv;
                coeff.fill(Complex64::ZERO);
                let (orbital, bf) = coeff.split_at_mut(data.slater_params.len());
                pairing.terms(ri as usize, rj as usize, spin, None, |orb, p, sign| {
                    let sign = if spin == 0 { sign } else { -sign };
                    orbital[orb] += pairing.coefficient(p) * sign;
                    if let Some(k) = p {
                        bf[k] += sign * data.slater_params[orb];
                    }
                });
                for (out, &z) in orbital_out.iter_mut().step_by(2).zip(orbital.iter()) {
                    *out += contraction * z;
                }
                for (out, &z) in bf_out.iter_mut().step_by(2).zip(bf.iter()) {
                    *out += contraction * z;
                }
            }
        }
    }
    // eta depends on Re(ProjBF[0]) only. All other coefficients are holomorphic.
    for slots in orbital_out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .chain(bf_out.as_chunks_mut::<2>().0.iter_mut().skip(1))
    {
        slots[1] = Complex64::I * slots[0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_expert_parsers::{BackflowBond, QPTransEntry};

    // Four-site APBC ring: doublon, up, down, hole.
    const IDX: &[i64] = &[0, 1, 0, 2];
    const NUM: &[i64] = &[1, 1, 0, 0, 1, 0, 1, 0];

    fn ring() -> ExpertModeData {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.nelec = 2;
        data.modpara.nsp_gauss_leg = 1;
        data.modpara.nmp_trans = -2;
        data.modpara.n_orbital_idx = 16;
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(
            (0..4).map(|i| (4 * i..4 * i + 4).collect()).collect(),
        ));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(4, 1));
        data.slater_params = (0..16)
            .map(|k| Complex64::new(((k * 7 + 1) % 11) as f64, k as f64 / 8.0))
            .collect();
        data.para_qp_trans = vec![Complex64::ONE; 2];
        data.qp_trans_entries = vec![
            QPTransEntry {
                weight: Complex64::ONE,
                site_map: vec![0, 1, 2, 3],
                site_sign: vec![1; 4],
            },
            QPTransEntry {
                weight: Complex64::ONE,
                site_map: vec![1, 2, 3, 0],
                site_sign: vec![1, 1, 1, -1],
            },
        ];
        crate::qp::init_qp_weight(&mut data);
        data.backflow = Some(Backflow {
            force_canonical_nonfsz: false,
            ranges: (0..4usize)
                .map(|i| {
                    [i, (i + 1) % 4, (i + 3) % 4]
                        .map(|site| BackflowBond {
                            site,
                            shell: usize::from(site != i),
                            phase: if site.abs_diff(i) == 3 { -1 } else { 1 },
                        })
                        .to_vec()
                })
                .collect(),
            n_range_idx: 4,
            params: (0..10)
                .map(|p| Complex64::new((1 + p) as f64 / 16.0, p as f64 / 64.0))
                .collect(),
            opt_flags: vec![0; 20],
        });
        data
    }

    #[test]
    fn occupied_lu_tracks_permutation_sign_and_inverse_orientation() {
        // Three-cycle pivot permutation P != P^T and the negative n=3
        // skew-block sign. Complex entries exercise transpose vs adjoint.
        for complex in [false, true] {
            let z = Complex64::new(2., f64::from(complex));
            let mut f = [Complex64::ZERO; 9];
            f[1] = z;
            f[5] = 3.0.into();
            f[6] = 4.0.into();
            let original = f;
            let pf = factor(&mut f, 3, complex, FactorMode::Committed, 0).unwrap();
            assert!((pf + 12. * z).norm() < 64. * f64::EPSILON);
            for j in 0..3 {
                for i in 0..3 {
                    let product: Complex64 =
                        (0..3).map(|k| original[i + 3 * k] * f[k + 3 * j]).sum();
                    assert!((product - f64::from(i == j)).norm() < 16. * f64::EPSILON);
                }
            }
            let mut swap = [Complex64::ZERO, z, Complex64::ONE, Complex64::ZERO];
            let original = swap;
            let pf = factor(&mut swap, 2, complex, FactorMode::Proposal, 0).unwrap();
            assert!((pf - z).norm() < 8. * f64::EPSILON);
            assert_eq!(swap, original);
        }
    }

    #[test]
    fn real_lu_reads_the_real_lane_and_clears_imaginary_parts_on_commit() {
        let original = [2., 1., -1., 2.].map(|x| Complex64::new(x, 7.));
        let mut f = original;
        let pf = factor(&mut f, 2, false, FactorMode::Proposal, 0).unwrap();
        assert!((pf + 5.).norm() < 16. * f64::EPSILON);
        assert_eq!(f, original);

        let pf = factor(&mut f, 2, false, FactorMode::Committed, 0).unwrap();
        assert!((pf + 5.).norm() < 16. * f64::EPSILON);
        // F = [[2,-1],[1,2]], F^-1 = [[2,1],[-1,2]] / 5, in column-major order.
        for (z, x) in f.into_iter().zip([0.4, -0.2, 0.2, 0.4]) {
            assert!((z.re - x).abs() < 8. * f64::EPSILON);
            assert_eq!(z.im, 0.);
            assert!(z.im.is_sign_positive());
        }
    }

    #[test]
    fn occupied_lu_checks_nonfinite_inputs_and_skips_unused_determinants() {
        for complex in [false, true] {
            let mut f = [Complex64::new(2., f64::NAN)];
            assert!(matches!(
                factor(&mut f, 1, complex, FactorMode::Proposal, 3),
                Err(CalcMAllError::NonFinitePfaffian { qp: 3 })
            ));
            // The determinant overflows while every individual pivot, its
            // squared modulus and its reciprocal remain in range.
            let large = Complex64::from(1e120);
            let mut f = [Complex64::ZERO; 9];
            for i in [0, 4, 8] {
                f[i] = large;
            }
            assert!(matches!(
                factor(&mut f, 3, complex, FactorMode::Proposal, 4),
                Err(CalcMAllError::NonFinitePfaffian { qp: 4 })
            ));
            factor(&mut f, 3, complex, FactorMode::GeneralInverse, 4).unwrap();
            for i in [0, 4, 8] {
                assert!((f[i] * large - 1.).norm() < 8. * f64::EPSILON);
            }
        }
    }

    #[test]
    fn translated_seam_and_doublon_hole_factor() {
        let data = ring();
        let mut matrix = SlaterMatrixData::zeros(2, 4, 2, true);
        rebuild(&data, NUM, &mut matrix);
        let p = &data.backflow.as_ref().unwrap().params;
        let f = &data.slater_params;
        // At the doublon, both spins see the hole across the seam, and
        // down can also couple to the up single. The translation moves the
        // hole to site zero, so the two single-seam terms change sign.
        let bare =
            p[0].re * f[0] + p[1] * (f[3] + f[12]) - p[3] * f[1] - p[4] * f[15] + p[6] * f[13];
        let shifted =
            p[0].re * f[5] - p[1] * (f[4] + f[1]) - p[3] * f[6] - p[4] * f[0] - p[6] * f[2];
        for (q, expected) in [bare, shifted].into_iter().enumerate() {
            assert!((matrix.slater_elm.get(q, 0, 4) - expected).norm() < 1e-13);
            assert!((matrix.slater_elm.get(q, 4, 0) + expected).norm() < 1e-13);
        }
    }

    #[test]
    fn canonical_trial_uses_skew_pivots_before_lu_preparation() {
        let mut data = ring();
        let params = &mut data.backflow.as_mut().unwrap().params;
        params.fill(Complex64::ZERO);
        params[0] = Complex64::ONE;
        data.slater_params.fill(Complex64::ZERO);
        for i in [0, 2, 4] {
            data.slater_params[i] = 3.0.into();
        }
        data.slater_params[6] = 3.0_f64.next_up().into();
        assert_eq!(trial_mode(&data), Evaluation::Skew);
        let logs = include_str!("../../../tests/fixtures/backflow_nodes_809/decisions.txt")
            .lines()
            .map(|row| {
                row.split_whitespace()
                    .nth(1)
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
            });
        let mut blocks = ProposalBlocks::default();
        blocks.rebuild(&data, IDX, NUM, None, 0..1);
        for (mode, log) in [Evaluation::Skew, Evaluation::Prepare]
            .into_iter()
            .zip(logs)
        {
            for cache in [None, Some(&blocks)] {
                let pf = occupied_range(&data, IDX, NUM, false, mode, 0..1, cache).unwrap();
                // C's two logs differ by ln(2). Allow four ulps of roundoff in log.
                assert!(
                    pf.re < 0. && (pf.norm().ln() - log).abs() < 3e-14,
                    "{mode:?}: {pf:?}"
                );
            }
            assert!(
                occupied_range(&data, IDX, NUM, false, mode, 1..1, None)
                    .unwrap()
                    .norm()
                    < f64::MIN_POSITIVE
            );
        }
        data.modpara.nmp_trans = -1;
        assert_eq!(trial_mode(&data), Evaluation::Determinant);
        data.backflow.as_mut().unwrap().force_canonical_nonfsz = true;
        assert_eq!(
            path_selection(&data),
            (Evaluation::Skew, "forced_canonical")
        );
        data.backflow.as_mut().unwrap().force_canonical_nonfsz = false;
        data.qp_trans_entries[0].site_sign[1] = -1;
        assert_eq!(trial_mode(&data), Evaluation::Skew);
    }

    #[test]
    fn padded_canonical_trial_preserves_the_c_weak_pivot() {
        // The additional columns of F are uncoupled unit pairs. C's upper
        // elimination strips those first, leaving the #809 two-pair block.
        let expected_log: f64 =
            include_str!("../../../tests/fixtures/backflow_nodes_809/decisions.txt")
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
        for n in [4, 64, 128] {
            let h = n / 2;
            let mut f = vec![Complex64::ZERO; n * n];
            for i in 2..h {
                f[i + (h + i) * n] = Complex64::ONE;
            }
            for j in h..h + 2 {
                f[j * n..j * n + 2].fill(3.0.into());
            }
            f[1 + (h + 1) * n] = 3.0_f64.next_up().into();
            let pf = skew_pfaffian(&mut f, &mut vec![pfapack::PivotIndex1Based(0); n]);
            // Unit pairs change only the sign (-1)^(h*(h-1)/2).
            assert_eq!(pf.re.is_sign_negative(), (h * (h - 1) / 2) % 2 == 1);
            assert!(
                (pf.norm().ln() - expected_log).abs() < 3e-14,
                "n={n}: {pf:?}"
            );
        }
    }

    #[test]
    fn zero_component_allows_proposal_but_cannot_supply_a_committed_inverse() {
        let mut data = ring();
        let params = &mut data.backflow.as_mut().unwrap().params;
        params.fill(Complex64::ZERO);
        params[0] = Complex64::ONE;
        data.slater_params.fill(Complex64::ZERO);
        data.slater_params[0] = 2.0.into();
        data.slater_params[5] = 3.0.into();
        data.slater_params[11] = 4.0.into();
        // F0=diag(2,0), F1=diag(3,4). Pf=-det(F). See C runtest_bf_failure.py.
        for complex in [false, true] {
            let mut matrix = SlaterMatrixData::zeros(2, 4, 2, complex);
            let ip = overlap(&data, IDX, NUM, complex);
            assert!((ip + 12.0).norm() < 1e-13);
            assert!(matches!(
                refresh(&data, IDX, NUM, &mut matrix),
                Err(CalcMAllError::ZeroPivot { qp: 0, info: 2 })
            ));
        }
    }

    #[test]
    fn complex_orbital_and_backflow_log_derivatives_match_centered_differences() {
        let mut data = ring();
        let mut matrix = SlaterMatrixData::zeros(2, 4, 2, true);
        refresh(&data, IDX, NUM, &mut matrix).unwrap();
        let ip = overlap(&data, IDX, NUM, true);
        let mut orb = [Complex64::ZERO; 32];
        let mut bf = [Complex64::ZERO; 20];
        derivatives(&data, IDX, None, NUM, &matrix, ip, &mut orb, &mut bf);
        check_derivatives(&mut data, ip, &orb, &bf, |data| {
            overlap(data, IDX, NUM, true)
        });
    }

    #[test]
    fn fsz_directed_orbital_and_backflow_derivatives_match_centered_differences() {
        // Interleave spin slots so their spin cannot be inferred from i/ne.
        let idx = [0, 0, 2, 1];
        let spins = [1, 0, 1, 0];
        let mut data = ring();
        data.i_flg_orbital_general = 1;
        data.modpara.n_orbital_idx = 28;
        let mut indices = vec![vec![0; 8]; 8];
        let mut signs = vec![vec![0; 8]; 8];
        let mut k = 0;
        for i in 0..8 {
            for j in i + 1..8 {
                indices[i][j] = k;
                indices[j][i] = k;
                signs[i][j] = 1;
                signs[j][i] = -1;
                k += 1;
            }
        }
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(indices));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(signs));
        data.slater_params = (0..28)
            .map(|k| Complex64::new(((k * 7 + 1) % 11) as f64, k as f64 / 8.0))
            .collect();
        let mut matrix = SlaterMatrixData::zeros(2, 4, 2, true);
        rebuild(&data, NUM, &mut matrix);
        crate::pfaffian::calc_m_all_fsz_complex(
            &idx,
            &spins,
            &matrix.slater_elm,
            &mut matrix.inv_m,
            &mut matrix.pf_m,
            0,
            2,
            4,
            2,
            &crate::state::ThreadedPfaPackWorkspace::new(4, 1),
        )
        .unwrap();
        let ip = crate::observables::calculate_ip_complex(&matrix.pf_m, 0, 2, &data);
        let mut orb = [Complex64::ZERO; 56];
        let mut bf = [Complex64::ZERO; 20];
        derivatives(
            &data,
            &idx,
            Some(&spins),
            NUM,
            &matrix,
            ip,
            &mut orb,
            &mut bf,
        );
        check_derivatives(&mut data, ip, &orb, &bf, |data| {
            rebuild(data, NUM, &mut matrix);
            let mut ip = Complex64::ZERO;
            for (qp, &weight) in data
                .qp_weights
                .as_ref()
                .unwrap()
                .qp_full_weight
                .iter()
                .enumerate()
            {
                // Pf of the occupied 4x4 matrix, expanded along row 0.
                let a = |i: usize, j: usize| matrix.slater_elm.get(qp, i, j);
                ip += weight * (a(4, 0) * a(6, 1) - a(4, 6) * a(0, 1) + a(4, 1) * a(0, 6));
            }
            ip
        });
    }

    fn check_derivatives(
        data: &mut ExpertModeData,
        ip: Complex64,
        orb: &[Complex64],
        bf: &[Complex64],
        mut overlap_at: impl FnMut(&ExpertModeData) -> Complex64,
    ) {
        // These two-pair Pfaffians are quadratic in each coordinate, so
        // centered differences have no truncation error. The binary step
        // makes cancellation cost at most ~12 bits at this scale.
        let h = 1.0 / 4096.0;
        for (k, &analytic) in orb.iter().chain(bf).enumerate() {
            let mut eval = |step: f64| {
                let mut all = data
                    .slater_params
                    .iter_mut()
                    .chain(&mut data.backflow.as_mut().unwrap().params);
                let p = all.nth(k / 2).unwrap();
                if k.is_multiple_of(2) {
                    p.re += step;
                } else {
                    p.im += step;
                }
                overlap_at(data)
            };
            let plus = eval(h);
            let minus = eval(-2.0 * h);
            eval(h);
            let numeric = (plus - minus) / (2.0 * h * ip);
            assert!(
                (numeric - analytic).norm() < 1e-10 * (1.0 + analytic.norm()),
                "slot {k}: {analytic} vs {numeric}"
            );
        }
    }
}
