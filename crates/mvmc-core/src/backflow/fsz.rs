//! General orbitals require the full skew pairing matrix, including same-spin
//! entries. See C v1.5.0 matrix.c calculateMAll_BF_fsz_child_from.
use super::{CalcMAllError, Complex64, ExpertModeData, Pairing, SlaterMatrixData};

pub(crate) fn overlap(data: &ExpertModeData, idx: &[i64], num: &[i64], spins: &[i64]) -> Complex64 {
    evaluate(data, idx, num, spins, false, None).unwrap_or(Complex64::new(f64::NAN, 0.))
}

/// Virtual hops only need the Pfaffian. Committed samples require an inverse
/// in every sector, even if a sector has zero projection weight.
pub(crate) fn evaluate(
    data: &ExpertModeData,
    idx: &[i64],
    num: &[i64],
    spins: &[i64],
    invert: bool,
    output: Option<&mut SlaterMatrixData>,
) -> Result<Complex64, CalcMAllError> {
    let sectors = data.qp_weights.as_ref().unwrap().qp_full_weight.len();
    evaluate_range(data, idx, num, spins, invert, output, 0..sectors)
}

pub(crate) fn evaluate_range(
    data: &ExpertModeData,
    idx: &[i64],
    num: &[i64],
    spins: &[i64],
    invert: bool,
    mut output: Option<&mut SlaterMatrixData>,
    sectors: std::ops::Range<usize>,
) -> Result<Complex64, CalcMAllError> {
    let n = idx.len();
    if n == 0 || n != spins.len() || !n.is_multiple_of(2) {
        return Err(CalcMAllError::InputShape {
            reason: "invalid FSZ BackFlow particle count",
        });
    }
    if sectors.is_empty() {
        return Ok(Complex64::ZERO);
    }
    let dim = i32::try_from(n).expect("validated particle count");
    let mut pairing = Pairing::new(data, num);
    let mut f = vec![Complex64::ZERO; n * n];
    let mut inv = if invert { f.clone() } else { Vec::new() };
    let mut pivot = vec![0; n];
    let mut work = vec![Complex64::ZERO; n];
    let mut ip = Complex64::ZERO;
    let mut pf_pivots = vec![pfapack::PivotIndex1Based(0); n];
    for qp in sectors {
        let weight = data.qp_weights.as_ref().unwrap().qp_full_weight[qp];
        pairing.project(qp);
        f.fill(Complex64::ZERO);
        for j in 0..n {
            for i in 0..j {
                let z = pairing.value_fsz(
                    idx[i] as usize,
                    idx[j] as usize,
                    spins[i] as usize,
                    spins[j] as usize,
                );
                f[j * n + i] = z;
                f[i * n + j] = -z;
            }
        }
        if invert {
            inv.copy_from_slice(&f);
        }
        let pf = super::skew_pfaffian(&mut f, &mut pf_pivots);
        if !pf.is_finite() {
            return Err(CalcMAllError::NonFinitePfaffian { qp });
        }
        ip += weight * pf;
        if !invert {
            continue;
        }
        let mut info = 0;
        // SAFETY: inv stores n*n column-major entries. Both workspace and
        // pivots contain n elements, the minimum positive LAPACK sizes.
        unsafe {
            lapack::zgetrf(dim, dim, &mut inv, dim, &mut pivot, &mut info);
            if info == 0 {
                lapack::zgetri(dim, &mut inv, dim, &pivot, &mut work, dim, &mut info);
            }
        }
        if info != 0 {
            return Err(CalcMAllError::ZeroPivot {
                qp,
                info: info.unsigned_abs() as usize,
            });
        }
        if inv.iter().any(|z| !z.is_finite()) {
            return Err(CalcMAllError::NonFinitePfaffian { qp });
        }
        if let Some(matrix) = output.as_deref_mut() {
            matrix.pf_m[qp] = pf;
            for (slot, z) in matrix.inv_m.qp_matrix_slice_mut(qp).iter_mut().zip(&inv) {
                *slot = -*z;
            }
            if !matrix.pf_m_real.is_empty() {
                matrix.pf_m_real[qp] = pf.re;
                for (slot, z) in matrix
                    .inv_m_real
                    .qp_matrix_slice_mut(qp)
                    .iter_mut()
                    .zip(&inv)
                {
                    *slot = -z.re;
                }
            }
        }
    }
    Ok(ip)
}
