//! mVMC 1.5.0 update_weight.c, in Exchange, LocalSpinFlip, PairSpinFlip order.

use crate::utils::c_numeric::{fgets_chunks, Scan};
use crate::utils::file::read_def_file;
use crate::ExpertModeData;
use std::io;
use std::path::Path;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn read(path: &Path) -> io::Result<[f64; 3]> {
    let input = read_def_file(path)?;
    let mut lines = fgets_chunks(input.as_bytes(), 512);
    let missing = || invalid("incomplete five-line UpdateWeight header");
    let mut header = Scan::new(lines.nth(1).ok_or_else(missing)?);
    if header.token() != Some(b"NUpdateWeight") {
        return Err(invalid("expected NUpdateWeight on header line 2"));
    }
    let count = header
        .integer()
        .ok()
        .flatten()
        .filter(|n| (1..=3).contains(n) && !header.word())
        .ok_or_else(|| invalid("NUpdateWeight must be in [1, 3]"))?;
    lines.nth(2).ok_or_else(missing)?;
    let mut weights = [0.0; 3];
    let mut seen = [false; 3];
    let mut rows = 0;
    let mut total = 0.0;
    for line in lines {
        let mut scan = Scan::new(line);
        let Some(name) = scan.token() else { continue };
        if name.starts_with(b"#") {
            continue;
        }
        if rows == count {
            return Err(invalid("more data rows than NUpdateWeight"));
        }
        let idx = match name {
            b"Exchange" => 0,
            b"LocalSpinFlip" => 1,
            b"PairSpinFlip" => 2,
            _ => return Err(invalid("unknown update kernel")),
        };
        if seen[idx] {
            return Err(invalid("duplicate update kernel"));
        }
        let value = scan
            .sscanf_float()
            .filter(|_| !scan.word())
            .ok_or_else(|| invalid("malformed UpdateWeight row"))?;
        if !value.is_finite() || value < 0.0 {
            return Err(invalid("weight must be finite and non-negative"));
        }
        seen[idx] = true;
        weights[idx] = value;
        // Accumulate in file order, even when the kernels were reordered.
        total += value;
        rows += 1;
    }
    if rows != count {
        return Err(invalid("fewer data rows than NUpdateWeight"));
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(invalid("total update weight must be positive and finite"));
    }
    Ok(weights.map(|w| w / total))
}

/// Check an explicit update distribution after determining the orbital mode,
/// local-spin table and electron count. Missing InUpdateWeight keeps C defaults.
pub fn validate_update_weights(data: &ExpertModeData) -> Result<(), String> {
    let Some(weights) = data.update_weights else {
        return Ok(());
    };
    let p = &data.modpara;
    if p.nex_update_path != 2 {
        return Err("InUpdateWeight currently requires NExUpdatePath=2".into());
    }
    // Three divisions and two additions may round a normalized sum.
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        || (weights.iter().sum::<f64>() - 1.0).abs() > 5.0 * f64::EPSILON
    {
        return Err("InUpdateWeight requires normalized nonnegative probabilities".into());
    }
    if weights[1] > 0.0 && (p.two_sz != -1 || data.i_flg_orbital_general == 0) {
        return Err("LocalSpinFlip with NExUpdatePath=2 requires 2Sz=-1 and OrbitalGeneral".into());
    }
    if weights[2] > 0.0 {
        if p.two_sz != -1 || data.i_flg_orbital_general == 0 {
            return Err("PairSpinFlip requires 2Sz=-1 and OrbitalGeneral".into());
        }
        if p.nsite < 2
            || p.nlocspin != p.nsite
            || p.nelec.checked_mul(2) != Some(p.nsite)
            || !matches!(p.ncond, -1 | 0)
        {
            return Err("PairSpinFlip requires Nsite>=2, NLocalSpin=Nsite, and Ncond=0".into());
        }
        if data.locspin_terms.len() as i64 != p.nsite
            || data
                .locspin_terms
                .iter()
                .enumerate()
                .any(|(i, t)| t.site != i as i64 || t.spin_value != 1)
        {
            return Err("PairSpinFlip requires LocSpin=1 at every site".into());
        }
    }
    Ok(())
}
