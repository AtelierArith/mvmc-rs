//! mVMC 1.5.0 GC admission and ordered anomalous pair definitions.
use crate::{utils::c_numeric::Scan, ExpertModeData};
use num_complex::Complex64;
use std::{fs, io, path::Path};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn read(data: &mut ExpertModeData, path: &Path, kind: &str) -> io::Result<()> {
    if !data.modpara.grand_canonical {
        return Err(invalid(
            "AnomalousTerm/AnomalousG requires NGrandCanonical=1",
        ));
    }
    let coupling = kind == "AnomalousTerm";
    if !coupling && data.modpara.vmc_calc_mode != 1 {
        return Err(invalid("AnomalousG requires NVMCCalMode=1"));
    }
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let missing = || invalid("incomplete anomalous definition header");
    let mut fields = lines.nth(1).ok_or_else(missing)?.split_ascii_whitespace();
    if fields.next() != Some(format!("N{kind}").as_str()) {
        return Err(invalid("wrong anomalous count keyword"));
    }
    let count = fields
        .next()
        .and_then(|s| s.parse::<i32>().ok())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("invalid anomalous record count"))?;
    if fields.next().is_some() || count > i32::MAX as usize / 5 {
        return Err(invalid("invalid anomalous count header"));
    }
    lines.nth(2).ok_or_else(missing)?;
    if count == 0 {
        return Ok(());
    }
    if coupling && count % 2 != 0 {
        return Err(invalid("AnomalousTerm requires adjacent Hermite pairs"));
    }
    let mut rows = 0;
    for line in lines
        .map(str::trim_start)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        let mut scan = Scan::new(line.as_bytes());
        let mut row = [0; 5];
        for value in &mut row {
            *value = scan
                .integer()
                .ok()
                .flatten()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| invalid("invalid anomalous index"))?;
        }
        let [op, i, s, j, t] = row;
        if op > 1
            || i >= data.modpara.nsite as usize
            || j >= data.modpara.nsite as usize
            || s > 1
            || t > 1
            || (i, s) == (j, t)
        {
            return Err(invalid(
                "invalid anomalous pair type, site, spin or repeated fermion mode",
            ));
        }
        if coupling {
            let mut coefficient = || {
                scan.sscanf_float()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| invalid("expected a finite anomalous coefficient"))
            };
            let value = Complex64::new(coefficient()?, coefficient()?);
            if rows % 2 == 1 {
                let (previous, z) = data.anomalous_terms[rows - 1];
                if previous != [1 - op, j, t, i, s] || (value - z.conj()).norm() > 1e-12 {
                    return Err(invalid("AnomalousTerm Hermite pair is inconsistent"));
                }
            }
            data.anomalous_terms.push((row, value));
        } else {
            data.anomalous_g.push(row);
        }
        if scan.token().is_some() {
            return Err(invalid("extra anomalous fields"));
        }
        rows += 1;
    }
    if rows != count {
        return Err(invalid("anomalous row count does not match header"));
    }
    Ok(())
}

/// In the AP sector each whole Hamiltonian term must conserve Sz. Individual
/// factors may flip spin and measurements may leave the sector.
fn validate_ap(data: &ExpertModeData) -> Result<(), String> {
    let check = |family: &str, value: Complex64, conserved: bool| {
        if !value.is_finite() || (!conserved && value != Complex64::ZERO) {
            Err(format!(
                "GC anti-parallel pairing requires a finite Sz-conserving {family} Hamiltonian"
            ))
        } else {
            Ok(())
        }
    };
    for t in &data.transfer_terms {
        check("Trans", t.value, t.spin1 == t.spin2)?;
    }
    for t in &data.inter_all_terms {
        check("InterAll", t.value, t.spin0 + t.spin2 == t.spin1 + t.spin3)?;
    }
    for (factors, z) in &data.n_body_inter_all {
        let change = factors
            .iter()
            .map(|r| r[1] as i64 - r[3] as i64)
            .sum::<i64>();
        check("NBodyInterAll", *z, change == 0)?;
    }
    for (row, z) in &data.anomalous_terms {
        check("AnomalousTerm", *z, row[2] != row[4])?;
    }
    Ok(())
}

/// Validate grand-canonical restrictions for file and programmatic inputs.
pub fn validate(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    if !p.grand_canonical {
        return Ok(());
    }
    if p.nlocspin != 0 || p.nex_update_path != 0 || data.update_weights.is_some() {
        return Err(
            "NGrandCanonical=1 requires NLocalSpin=0, NExUpdatePath=0 and no UpdateWeight".into(),
        );
    }
    if p.nsrcg != 0
        || data.has_rbm_terms()
        || data.backflow.is_some()
        || data.count_opt_trans_parameters() != 0
    {
        return Err(
            "NGrandCanonical=1 requires dense SR and excludes RBM, BackFlow and OptTrans".into(),
        );
    }
    if ["Gutzwiller", "Jastrow"].iter().any(|key| {
        data.native_complex_headers
            .get(*key)
            .is_some_and(|&flag| flag != 0)
    }) {
        return Err("GC Gutzwiller and Jastrow require ComplexType 0".into());
    }
    if data.orbital_terms.is_empty() || !crate::utils::parameter_init::all_complex_flag(data)? {
        return Err("NGrandCanonical=1 requires complex variational parameters".into());
    }
    let translations = i128::from(p.nmp_trans).abs();
    if translations == 0
        || p.nsp_gauss_leg <= 0
        || i128::from(p.nsp_gauss_leg) > i128::from(i32::MAX) / (2 * translations + 5)
    {
        return Err("invalid GC NSPGaussLeg or NMPTrans workspace".into());
    }
    if data.i_flg_orbital_general == 0 {
        if p.two_sz != 0 {
            return Err("GC anti-parallel pairing requires 2Sz=0".into());
        }
        if p.nsp_gauss_leg > 1 && !(0..=p.nsite / 2).contains(&p.nsp_stot) {
            return Err("GC spin projection requires 0 <= NSPStot <= Nsite/2".into());
        }
        if p.nsp_gauss_leg > 1 && !data.spinjastrow_params.is_empty() {
            return Err("GC spin projection does not support SpinJastrow".into());
        }
        validate_ap(data)?;
    } else if p.two_sz != -1 || p.nsp_gauss_leg > 1 {
        return Err("GC general pairing requires 2Sz=-1 and NSPGaussLeg=1".into());
    }
    if p.lanczos_mode != 0
        && (p.lanczos_mode != 1
            || p.lanczos_step != 1
            || p.lanczos_estimator_mode != 1
            || p.vmc_calc_mode != 1
            || p.reweight != 0
            || data
                .namelist
                .iter()
                .any(|(k, _)| matches!(k.as_str(), "LsTrans" | "LsInterAll"))
            || !data.green_one_terms.is_empty()
            || !data.green_two_terms.is_empty()
            || !data.green_two_ex_terms.is_empty()
            || !data.n_body_g.is_empty()
            || !data.twist.is_empty()
            || !data.anomalous_g.is_empty()
            || !data.pair_hop_terms.is_empty()
            || !data.exchange_terms.is_empty()
            || !data.inter_all_terms.is_empty()
            || !data.n_body_inter_all.is_empty()
            || !data.anomalous_terms.is_empty()
            || data.transfer_terms.iter().any(|t| t.spin1 != t.spin2))
    {
        return Err("NGrandCanonical=1 Lanczos requires first-step stabilized energy only".into());
    }
    if p.lanczos_mode != 0 {
        // C checks exact Hermiticity after adding duplicate transfer entries.
        let mut terms = std::collections::BTreeMap::new();
        for t in &data.transfer_terms {
            *terms
                .entry((t.site1, t.site2, t.spin1.as_code()))
                .or_insert(Complex64::ZERO) += t.value;
        }
        for (&(i, j, spin), &value) in &terms {
            if terms.get(&(j, i, spin)).copied().unwrap_or_default() != value.conj() {
                return Err("NGrandCanonical=1 Lanczos requires a Hermitian Trans input".into());
            }
        }
    }
    Ok(())
}
