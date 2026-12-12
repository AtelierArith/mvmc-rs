//! Strict optimized-translation definitions, committed only after validation.
use crate::types::ExpertModeData;
use crate::utils::file::read_def_file;
use num_complex::Complex64;
use std::{io, path::Path};

/// Complete `ParaQPOptTrans`, site mappings and boundary signs.
#[derive(Debug, Clone, PartialEq)]
pub struct OptTransDefinition {
    /// Initial real weights in sector-index order.
    pub parameters: Vec<Complex64>,
    /// Zero-based destination site for each sector and input site.
    pub site_maps: Vec<Vec<i64>>,
    /// Per-site signs; periodic boundary conditions force all signs to +1.
    pub site_signs: Vec<Vec<i64>>,
}

/// ReadOptTransParameters reads only the real weight. Both projection files
/// share C v1.5.0 ReadProjectionMappings, including the periodic three-column form.
pub fn parse_opttrans_content(
    content: &str,
    nsite: i64,
    nmp_trans: i64,
    path: &str,
) -> Result<OptTransDefinition, String> {
    let ap = nmp_trans < 0;
    let section = super::qptrans::read_definition(content, nsite, Some(ap), true)
        .map_err(|e| format!("{path}: OptTrans: {e}"))?;
    if section.entries.is_empty() {
        return Err(format!("{path}: NQPOptTrans must be positive"));
    }
    let mut parameters = Vec::new();
    let mut site_maps = Vec::new();
    let mut site_signs = Vec::new();
    for mut entry in section.entries {
        parameters.push(entry.weight);
        site_maps.push(entry.site_map);
        if !ap {
            entry.site_sign.fill(1);
        }
        site_signs.push(entry.site_sign);
    }
    Ok(OptTransDefinition {
        parameters,
        site_maps,
        site_signs,
    })
}

/// Replace an active definition atomically, retaining the prior state on error.
pub fn parse_opttrans_def(data: &mut ExpertModeData, path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let label = path.display().to_string();
    if data.modpara.nsite <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("OptTrans requires ModPara/Nsite to be parsed before {label}"),
        ));
    }
    let definition = parse_opttrans_content(
        &read_def_file(path)?,
        data.modpara.nsite,
        data.modpara.nmp_trans,
        &label,
    )
    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    data.n_qp_opt_trans = definition.parameters.len() as i64;
    data.opt_trans = definition.parameters.clone();
    data.para_qp_opt_trans = definition.parameters;
    data.qp_opt_trans = definition.site_maps;
    data.qp_opt_trans_sgn = definition.site_signs;
    Ok(())
}
