//! Grand-canonical projected Pfaffian and orbital log derivatives.
//! See C v1.5.0 gc_component.c, absolute_pfaffian.c and slater_gc.c.
use crate::state::SlaterMatrixData;
use crate::tenferro_engine::SerialEngine;
use mvmc_expert_parsers::{types::QuantumProjectionWeights, ExpertModeData};
use num_complex::Complex64 as C;
use pfapack::{PivotIndex1Based, SqMat};
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{
    ContractionScalar, DotGeneralConfig, TensorRead, TensorView, TensorViewMut, TensorWrite,
    TypedTensorView, TypedTensorViewMut,
};

/// gc_exact_sum.c compares integer sums of positive and negative binary64
/// significands in units of 2^-1074. The largest term needs 2098 bits, and
/// at most INT_MAX terms can contribute another 31 bits.
pub fn exact_zero(values: &[C]) -> Result<bool, String> {
    let mut zero = true;
    for part in [false, true] {
        let mut sums = [[0u64; 34]; 2];
        for z in values {
            if !z.is_finite() {
                return Err("invalid GC translation weight".into());
            }
            let bits = if part { z.im } else { z.re }.to_bits();
            let exponent = ((bits >> 52) & 2047) as usize;
            let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
            let shift = exponent.saturating_sub(1);
            let mut carry = (significand as u128) << (shift % 64);
            for limb in &mut sums[(bits >> 63) as usize][shift / 64..] {
                carry += u128::from(*limb);
                *limb = carry as u64;
                carry >>= 64;
                if carry == 0 {
                    break;
                }
            }
        }
        zero &= sums[0] == sums[1];
    }
    Ok(zero)
}

/// Spin factors for one GC orbital derivative plane on CPU and CUDA.
/// The coefficient of the directed pair `(a, b)` is at `spin(a) + 2 * spin(b)`.
/// General orbitals already include both spin labels in their indices.
pub fn orbital_spin_factors(
    weights: &QuantumProjectionWeights,
    spin: usize,
    general: bool,
) -> [f64; 4] {
    if general {
        return [1.; 4];
    }
    let cs = weights.spgl_cos_sin[spin].re;
    [
        -cs,
        -weights.spgl_sin_sin[spin].re,
        weights.spgl_cos_cos[spin].re,
        cs,
    ]
}

pub(super) struct Wave<'a> {
    data: &'a ExpertModeData,
    matrix: &'a SlaterMatrixData,
    weights: &'a QuantumProjectionWeights,
    sites: usize,
    empty_zero: bool,
    spin: Option<usize>,
    triplet: bool,
    singlet: bool,
}

impl<'a> Wave<'a> {
    pub(super) fn new(
        data: &'a ExpertModeData,
        matrix: &'a SlaterMatrixData,
    ) -> Result<Self, String> {
        let weights = data
            .qp_weights
            .as_ref()
            .ok_or("missing GC projection weights")?;
        let sites = data.modpara.nsite as usize;
        let translations = data.modpara.nmp_trans.unsigned_abs() as usize;
        if translations == 0
            || sites == 0
            || weights.qp_full_weight.is_empty()
            || matrix.slater_elm.n_site2() != 2 * sites
            || matrix.slater_elm.n_qp_full() != weights.qp_full_weight.len()
            || data.orbital_idx_matrix.is_none()
            || data.orbital_sgn_matrix.is_none()
        {
            return Err("invalid GC pairing dimensions".into());
        }
        let empty_zero = exact_zero(
            data.para_qp_trans
                .get(..translations)
                .ok_or("missing GC translation weights")?,
        )?;
        let spin = (data.i_flg_orbital_general == 0
            && data.modpara.nsp_gauss_leg > 1
            && data.modpara.nsp_stot >= 0)
            .then_some(data.modpara.nsp_stot as usize);
        let (triplet, singlet) = if spin.is_some() {
            super::sampling::spin_symmetry(data)?
        } else {
            (false, false)
        };
        Ok(Self {
            data,
            matrix,
            weights,
            sites,
            empty_zero,
            spin,
            triplet,
            singlet,
        })
    }

    pub(super) fn forbidden(&self, labels: &[usize]) -> bool {
        let n = self.sites;
        if self.empty_zero && (labels.is_empty() || labels.len() == 2 * n) {
            return true;
        }
        if self.data.i_flg_orbital_general == 0
            && labels.iter().filter(|&&x| x < n).count() != labels.len() / 2
        {
            return true;
        }
        if let Some(s) = self.spin {
            if self.triplet && labels.len() / 2 % 2 != s % 2 {
                return true;
            }
            if s > 0 {
                let mut singles = vec![false; n];
                for &x in labels {
                    singles[x % n] ^= true;
                }
                if self.singlet || singles.into_iter().filter(|&x| x).count() < 2 * s {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn slater(&self) -> &crate::state::SlaterElmFlat<C> {
        &self.matrix.slater_elm
    }

    /// Column-major X = -SlaterElm[labels, labels]. C converts Pf(X)
    /// back to Pf(SlaterElm) by (-1)^(N/2). Label order stays unchanged.
    pub(super) fn occupied(&self, qp: usize, labels: &[usize]) -> Vec<C> {
        let mut x = Vec::with_capacity(labels.len() * labels.len());
        let slater = self.slater().qp_slice(qp);
        let stride = self.slater().n_site2();
        for &j in labels {
            let column = &slater[j * stride..(j + 1) * stride];
            for &i in labels {
                x.push(-column[i]);
            }
        }
        x
    }

    pub(super) fn pf(&self, labels: &[usize]) -> C {
        if !labels.len().is_multiple_of(2) {
            return C::ZERO;
        }
        let mut ip = C::ZERO;
        for (qp, &w) in self.weights.qp_full_weight.iter().enumerate() {
            let mut x = self.occupied(qp, labels);
            ip += w * factor(&mut x, labels.len()).0;
        }
        // Mask proven symmetry zeros only after the QP reduction, preserving
        // nonfinite values as CalculateIPGC_fcmp does.
        if ip.is_finite() && self.forbidden(labels) {
            C::ZERO
        } else {
            ip
        }
    }

    pub(super) fn log_abs(&self, labels: &[usize]) -> f64 {
        self.pf(labels).norm().ln()
    }

    /// Column-major Pfaffian cofactors per component. A singular projection component
    /// can have a nonzero derivative even when its Pfaffian vanishes.
    fn cofactors(&self, engine: &mut SerialEngine, qp: usize, labels: &[usize]) -> Vec<C> {
        let n = labels.len();
        let x = self.occupied(qp, labels);
        let mut scratch = x.clone();
        let (pf, regular) = factor(&mut scratch, n);
        if regular {
            if let Some(tensor) = inverse(engine, &x, n, &mut scratch) {
                // Reuse the residual buffer in tenferro's column order. The
                // skew derivative has an exact zero diagonal even when the
                // numerical inverse has tiny diagonal entries.
                engine
                    .exec(|e| {
                        let dst = TypedTensorViewMut::from_col_major(&[n, n], &mut scratch)?;
                        e.scale_read_into(
                            ContractionScalar::C64(pf),
                            TensorRead::from_view(TensorView::C64(tensor.as_view())),
                            TensorWrite::from_view(TensorViewMut::C64(dst)),
                        )
                    })
                    .expect("validated dense CPU cofactor buffers");
                for diagonal in scratch.iter_mut().step_by(n + 1) {
                    *diagonal = C::ZERO;
                }
                return scratch;
            }
        }
        scratch.fill(C::ZERO);
        for i in 0..n {
            for j in i + 1..n {
                let minor: Vec<_> = labels
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &x)| (k != i && k != j).then_some(x))
                    .collect();
                let mut a = self.occupied(qp, &minor);
                let pf = factor(&mut a, n - 2).0;
                let value = if (i + j).is_multiple_of(2) { -pf } else { pf };
                scratch[i + j * n] = value;
                scratch[j + i * n] = -value;
            }
        }
        scratch
    }

    /// Normalized SR entries, interleaved real and imaginary orbital slots.
    pub(super) fn gradient(&self, engine: &mut SerialEngine, labels: &[usize], ip: C) -> Vec<C> {
        let mut out = vec![C::ZERO; 2 * self.data.slater_params.len()];
        if labels.is_empty() {
            return out;
        }
        let mut buffer = vec![C::ZERO; self.data.slater_params.len()];
        let n = self.sites;
        let general = self.data.i_flg_orbital_general != 0;
        let gauss = self.data.modpara.nsp_gauss_leg.max(1) as usize;
        let trans = self.data.modpara.nmp_trans.unsigned_abs() as usize;
        let indices = self.data.orbital_idx_matrix.as_ref().unwrap();
        let signs = self.data.orbital_sgn_matrix.as_ref().unwrap();
        for (qp, &w) in self.weights.qp_full_weight.iter().enumerate() {
            let alpha = orbital_spin_factors(self.weights, qp % gauss, general);
            let map = |x: usize| {
                let (site, sign) = crate::qp::translated_site(
                    self.data,
                    x % n,
                    qp / (gauss * trans),
                    qp / gauss % trans,
                    true,
                );
                (if general { site + x / n * n } else { site }, sign)
            };
            let g = self.cofactors(engine, qp, labels);
            buffer.fill(C::ZERO);
            // Keep the C row-first traversal for repeated orbital indices.
            for (i, &a) in labels.iter().enumerate() {
                let (u, si) = map(a);
                for (j, &b) in labels.iter().enumerate() {
                    let (v, sj) = map(b);
                    let scale = alpha[a / n + 2 * (b / n)];
                    if scale != 0. {
                        buffer[indices[(u, v)] as usize] +=
                            g[i + j * labels.len()] * scale * (si * sj * signs[(u, v)]) as f64;
                    }
                }
            }
            for (slot, &z) in out.as_chunks_mut::<2>().0.iter_mut().zip(&buffer) {
                slot[0] += w * z;
                slot[1] += w * z * C::I;
            }
        }
        let inv = crate::c_complex::divide(C::ONE, ip);
        for z in &mut out {
            *z *= inv;
        }
        out
    }
}

/// Partial ZSKTRF is enough for a Pfaffian. Its smallest scaled pivot
/// determines whether to attempt an inverse for a derivative.
pub(crate) fn factor(x: &mut [C], n: usize) -> (C, bool) {
    if n == 0 {
        return (C::ONE, false);
    }
    let scale = x.iter().fold(f64::MIN_POSITIVE, |s, z| s.max(z.norm()));
    let mut pivots = vec![PivotIndex1Based(0); n];
    let mut a = SqMat::new(x, n);
    if pfapack::ltl::zsktf2_partial(&mut a, &mut pivots).is_err() {
        return (C::ZERO, false);
    }
    let pf = pfapack::utu2pfa_complex(&a, &pivots);
    let pf = if (n / 2).is_multiple_of(2) { pf } else { -pf };
    let min = (0..n)
        .step_by(2)
        .map(|i| a.get(i, i + 1).norm())
        .fold(f64::INFINITY, f64::min);
    (pf, min / scale >= 64. * f64::EPSILON * n as f64)
}

fn inverse(
    engine: &mut SerialEngine,
    x: &[C],
    n: usize,
    product: &mut [C],
) -> Option<tenferro_tensor::TypedTensor<C>> {
    // Borrow the occupied column-major block. A failed or inaccurate solve
    // takes the same explicit Pfaffian-minor path as a singular component.
    let tensor = engine
        .exec(|e| {
            let a = TypedTensorView::from_col_major(&[n, n], x)?;
            let tensor = a.inv(e)?;
            // Reuse the destroyed Pfaffian factors for A * inv(A), with
            // neither operand conjugated. The caller then writes cofactors.
            let out = TypedTensorViewMut::from_col_major(&[n, n], product)?;
            let contract = DotGeneralConfig {
                lhs_contracting_dims: [1].into_iter().collect(),
                rhs_contracting_dims: [0].into_iter().collect(),
                lhs_batch_dims: Default::default(),
                rhs_batch_dims: Default::default(),
            };
            e.dot_general_read_into(
                a.into_tensor_read()?,
                TensorRead::from_view(TensorView::C64(tensor.as_view())),
                &contract,
                TensorWrite::from_view(TensorViewMut::C64(out)),
            )?;
            Ok(tensor)
        })
        .ok()?;
    let inv = tensor.host_data().ok()?;
    if inv.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let max = |m: &[C]| m.iter().fold(0.0_f64, |s, z| s.max(z.norm()));
    let scale = (n as f64 * max(x) * max(inv)).max(1.);
    acceptable_residual(product, n, scale).then_some(tensor)
}

fn acceptable_residual(product: &[C], n: usize, scale: f64) -> bool {
    let mut residual = 0.0_f64;
    for (j, column) in product.chunks_exact(n).enumerate() {
        for (i, &z) in column.iter().enumerate() {
            // f64::max would silently discard a NaN from the contraction.
            if !z.is_finite() {
                return false;
            }
            residual = residual.max((z - f64::from(i == j)).norm());
        }
    }
    residual / scale <= 256. * f64::EPSILON * n as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cofactors_match_c_regular_rank_two_and_weak_projection_components() {
        // GCComponentGradient in mVMC 1.5 writes logical rows, whereas
        // tenferro and our cofactor scratch store contiguous columns.
        let mut rows = include_str!("../../../../tests/fixtures/gc_1324/cofactors.txt").lines();
        let labels = [2, 0, 3, 1];
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nmp_trans = 1;
        data.modpara.nsp_gauss_leg = 1;
        data.para_qp_trans = vec![C::ONE];
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::filled(2, 0));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(2, 1));
        crate::qp::init_qp_weight(&mut data);
        let mut engine = SerialEngine::new();
        let parse = |s: &str| {
            let (re, im) = s.split_once(' ').unwrap();
            C::new(re.parse().unwrap(), im.parse().unwrap())
        };
        for tail in [
            [C::new(3., -1.), C::new(2., 2.), C::new(1., 1.)],
            [C::ZERO; 3],
            [C::ZERO, C::ZERO, C::from(1e-20)],
        ] {
            let mut matrix = SlaterMatrixData::zeros(1, 2, 2, true);
            let mut upper = [C::new(2., 1.), C::new(1., -2.), C::new(-1., 1.)]
                .into_iter()
                .chain(tail);
            for i in 0..4 {
                for j in i + 1..4 {
                    let z = upper.next().unwrap();
                    matrix.slater_elm.set(0, i, j, z);
                    matrix.slater_elm.set(0, j, i, -z);
                }
            }
            let wave = Wave::new(&data, &matrix).unwrap();
            let (state, pf) = rows.next().unwrap().split_once(' ').unwrap();
            let (actual, regular) = factor(&mut wave.occupied(0, &labels), 4);
            assert_eq!(regular, state == "INVERSE");
            let expected = parse(pf);
            // The 4x4 case uses two complex pivots and a small LU solve.
            // A relative bound keeps the weak nonzero entries distinguishable
            // from zero. The singular case has exact zero minors.
            let tol = 64. * f64::EPSILON;
            assert!((actual - expected).norm() <= tol * expected.norm());
            let g = wave.cofactors(&mut engine, 0, &labels);
            for i in 0..4 {
                for j in 0..4 {
                    let expected = parse(rows.next().unwrap());
                    assert!(
                        (g[i + j * 4] - expected).norm() <= tol * expected.norm(),
                        "{state} ({i},{j})"
                    );
                }
            }
        }
        assert!(rows.next().is_none());
    }

    #[test]
    fn inverse_preserves_complex_orientation_and_weak_pivots_use_minors() {
        let z = C::new(1., 2.);
        let mut engine = SerialEngine::new();
        let tensor = inverse(
            &mut engine,
            &[C::ZERO, -z, z, C::ZERO],
            2,
            &mut [C::ZERO; 4],
        )
        .unwrap();
        let inv = tensor.host_data().unwrap();
        // Inverse of one complex skew block, including the sign of each column.
        for (a, b) in inv.iter().zip([C::ZERO, z.inv(), -z.inv(), C::ZERO]) {
            assert!((*a - b).norm() <= 8. * f64::EPSILON);
        }
        let mut x = [C::ZERO; 16];
        x[1] = -z;
        x[4] = z;
        x[11] = -z * f64::EPSILON;
        x[14] = -x[11];
        assert!(!factor(&mut x, 4).1);
    }

    #[test]
    fn inverse_reuses_scratch_for_nonconjugated_complex_product() {
        // A = [0 B; -B^T 0], with B upper triangular and det(B) = 2.
        let mut x = [C::ZERO; 16];
        for (i, j, z) in [
            (0, 2, C::ONE + C::I),
            (0, 3, 2. * C::I),
            (1, 3, C::ONE - C::I),
        ] {
            x[i + 4 * j] = z;
            x[j + 4 * i] = -z;
        }
        let mut scratch = [C::from(f64::NAN); 16];
        let tensor = inverse(&mut SerialEngine::new(), &x, 4, &mut scratch).unwrap();
        // The lower-left block is B^-1. Four-term dots on these small
        // exactly representable inputs need only a few rounding units.
        assert!((tensor.host_data().unwrap()[2 + 4] + C::I).norm() <= 32. * f64::EPSILON);
        for (i, &z) in scratch.iter().enumerate() {
            assert!((z - f64::from(i % 5 == 0)).norm() <= 32. * f64::EPSILON);
        }
    }

    #[test]
    fn residual_rejects_nonfinite_products_and_preserves_scaled_cutoff() {
        let mut product = [C::ONE, C::ZERO, C::ZERO, C::ONE];
        let scale = 4.;
        product[1] = C::from(256. * f64::EPSILON * 2. * scale);
        assert!(acceptable_residual(&product, 2, scale));
        product[1] *= 2.;
        assert!(!acceptable_residual(&product, 2, scale));
        for v in [f64::NAN, f64::INFINITY] {
            product[1] = C::new(0., v);
            assert!(!acceptable_residual(&product, 2, scale));
        }
    }

    #[test]
    fn symmetry_gate_uses_exact_binary_translation_sum() {
        let z = C::new(f64::MAX, -f64::MAX);
        assert!(exact_zero(&[z, z, -z, -z]).unwrap());
        assert!(!exact_zero(&[z, C::new(0., f64::from_bits(1)), -z]).unwrap());
        assert!(!exact_zero(&[C::ONE, C::from(0.5 * f64::EPSILON), -C::ONE]).unwrap());
        assert!(exact_zero(&[C::from(f64::INFINITY)]).is_err());
    }

    #[test]
    fn directed_spin_factors_keep_both_gradient_orientations() {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nmp_trans = 1;
        data.modpara.nsp_gauss_leg = 1;
        data.para_qp_trans = vec![C::ONE];
        data.slater_params = vec![C::ZERO, C::new(1., 1.), C::new(1., 5.), C::ZERO];
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(vec![
            vec![0, 1],
            vec![2, 3],
        ]));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(2, 1));
        crate::qp::init_qp_weight(&mut data);
        let weights = data.qp_weights.as_mut().unwrap();
        weights.spgl_cos_cos[0] = C::from(0.75);
        weights.spgl_sin_sin[0] = C::from(0.25);
        weights.spgl_cos_sin[0] = C::from(3_f64.sqrt() / 4.);
        // For one up/down pair the Pfaffian is z = 3/4 f01 + 1/4 f10.
        // Reversing the labels negates both Pf and its derivative.
        let z = C::new(1., 2.);
        let mut matrix = SlaterMatrixData::zeros(1, 2, 1, true);
        matrix.slater_elm.set(0, 0, 3, z);
        matrix.slater_elm.set(0, 3, 0, -z);
        let wave = Wave::new(&data, &matrix).unwrap();
        for labels in [[0, 3], [3, 0]] {
            let grad = wave.gradient(&mut SerialEngine::new(), &labels, wave.pf(&labels));
            for (j, factor) in [0., 0.75, 0.25, 0.].into_iter().enumerate() {
                // One 2x2 solve, one product and one complex division.
                let d = C::from(factor) / z;
                assert!((grad[2 * j] - d).norm() <= 16. * f64::EPSILON);
                assert!((grad[2 * j + 1] - C::I * d).norm() <= 16. * f64::EPSILON);
            }
        }
    }

    #[test]
    fn singular_translation_contributes_a_nonzero_derivative_in_both_label_orders() {
        let z = C::new(1., 2.);
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 2;
        data.modpara.nmp_trans = 2;
        data.modpara.nsp_gauss_leg = 1;
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(vec![
            vec![0, 1],
            vec![2, 3],
        ]));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(2, 1));
        data.slater_params = vec![C::ZERO, C::ZERO, C::ZERO, z];
        data.para_qp_trans = vec![C::ONE; 2];
        data.qp_trans_entries = [vec![0, 1], vec![1, 0]]
            .into_iter()
            .map(|site_map| mvmc_expert_parsers::types::QPTransEntry {
                weight: C::ONE,
                site_map,
                site_sign: vec![1; 2],
            })
            .collect();
        crate::qp::init_qp_weight(&mut data);
        let mut matrix = SlaterMatrixData::zeros(2, 2, 1, true);
        matrix.slater_elm.set(1, 0, 2, z);
        matrix.slater_elm.set(1, 2, 0, -z);
        let wave = Wave::new(&data, &matrix).unwrap();
        for (x, target) in [([0, 2], z), ([2, 0], -z)] {
            let ip = wave.pf(&x);
            assert!((ip - target).norm() < 1e-14);
            let grad = wave.gradient(&mut SerialEngine::new(), &x, ip);
            for j in 0..4 {
                let d = if j == 0 || j == 3 {
                    C::ONE / z
                } else {
                    C::ZERO
                };
                assert!((grad[2 * j] - d).norm() < 1e-14);
                assert!((grad[2 * j + 1] - C::I * d).norm() < 1e-14);
            }
        }
    }
}
