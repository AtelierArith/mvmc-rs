//! C v1.5.0 backflow.c definition readers and geometry checks.

use crate::index_table::pair_slot;
use crate::utils::parameter_init::all_complex_flag;
use crate::{Backflow, BackflowBond, ExpertModeData};
use std::collections::HashSet;
use std::path::Path;

fn integer(token: Option<&str>) -> Result<i32, String> {
    token
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| "BackFlow expected an integer".into())
}

fn index(token: Option<&str>) -> Result<usize, String> {
    usize::try_from(integer(token)?).map_err(|_| "BackFlow negative index or count".into())
}

// ReadDefFile skips five physical lines, then BFSkipBodyHeader skips another five.
fn header(content: &str) -> Result<(std::str::SplitAsciiWhitespace<'_>, &str), String> {
    let mut lines = content.splitn(11, '\n');
    let mut counts = lines
        .nth(1)
        .ok_or("missing BackFlow header")?
        .split_ascii_whitespace();
    counts.next();
    let body = lines.nth(8).ok_or("incomplete BackFlow body header")?;
    Ok((counts, body))
}

fn width(n_range_idx: usize) -> Result<usize, String> {
    n_range_idx
        .checked_add(1)
        .and_then(|next| next.checked_mul(n_range_idx))
        .map(|n| n / 2)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| "invalid BackFlow NProjBF".into())
}

fn read_ranges(content: &str, sites: usize, ap: bool) -> Result<Backflow, String> {
    let (mut counts, body) = header(content)?;
    let range = index(counts.next())?;
    let nz = index(counts.next())?;
    if range == 0 || range > sites || nz == 0 || (range - 1) % nz != 0 {
        return Err(
            "BFRange requires 1 <= Nrange <= Nsite and positive NzBF dividing Nrange-1".into(),
        );
    }
    let rows = sites.checked_mul(range).ok_or("BFRange size overflow")?;
    if rows > i32::MAX as usize / 16 || body.split_inclusive('\n').count() != rows {
        return Err("BFRange requires exactly Nsite * Nrange rows".into());
    }
    let n_range_idx = 3 * ((range - 1) / nz) + 1;
    width(n_range_idx)?;
    let mut ranges = vec![Vec::new(); sites];
    let mut expected_columns = None;
    for (row, line) in body.split_inclusive('\n').enumerate() {
        let mut fields = line.split_ascii_whitespace();
        let center = index(fields.next())?;
        let site = index(fields.next())?;
        let shell = index(fields.next())?;
        let phase = fields.next();
        let has_phase = phase.is_some();
        if line.len() > 255
            || fields.next().is_some()
            || has_phase != *expected_columns.get_or_insert(has_phase)
            || (ap && !has_phase)
        {
            return Err(format!(
                "BFRange row {} requires consistent 3 or 4 columns (4 for AP)",
                row + 1
            ));
        }
        let phase = if has_phase {
            i64::from(integer(phase)?)
        } else {
            1
        };
        if center >= sites || site >= sites || ranges[center].len() >= range {
            return Err(format!("BFRange row {} outside Nsite or Nrange", row + 1));
        }
        ranges[center].push(BackflowBond { site, shell, phase });
    }
    Ok(Backflow {
        force_canonical_nonfsz: false,
        ranges,
        n_range_idx,
        params: vec![],
        opt_flags: vec![],
    })
}

fn read_bf(content: &str, bf: &mut Backflow, complex: bool) -> Result<(), String> {
    let (mut counts, body) = header(content)?;
    if index(counts.next())? != 1 {
        return Err("BackFlow requires NBackFlowIdx == 1".into());
    }
    let mut fields = body.split_ascii_whitespace().peekable();
    if fields.peek() == Some(&"BFCompact") {
        fields.next();
        if integer(fields.next())? != 1 {
            return Err("unsupported BFCompact version".into());
        }
    } else {
        // C's explicit table enumerates every pair of directed bonds once.
        // A single group has no extra data to retain after this check.
        let bonds = bf.ranges.iter().map(Vec::len).sum::<usize>();
        let entries = bonds.checked_mul(bonds).ok_or("BF row count overflow")?;
        if entries > body.len() / 9 {
            return Err("truncated BF definition".into());
        }
        let mut seen = vec![false; entries];
        let range = bf.ranges[0].len();
        let position = |i: usize, x| {
            bf.ranges
                .get(i)
                .and_then(|row| row.iter().position(|b| b.site == x))
                .map(|r| i * range + r)
                .ok_or("BF row outside BFRange")
        };
        for _ in 0..entries {
            let i = index(fields.next())?;
            let j = index(fields.next())?;
            let a = index(fields.next())?;
            let b = index(fields.next())?;
            if index(fields.next())? != 0 {
                return Err("nonzero BF group".into());
            }
            let slot = pair_slot(bonds, position(i, a)?, position(j, b)?);
            if seen[slot] {
                return Err("duplicated BF entry".into());
            }
            seen[slot] = true;
        }
    }
    let n = width(bf.n_range_idx)?;
    if n > body.len() / 3 {
        return Err("truncated BF OptFlag table".into());
    }
    let mut flags = vec![-1; 2 * n];
    for _ in 0..n {
        let idx = index(fields.next())?;
        let flag = i64::from(integer(fields.next())?);
        if idx >= n || !matches!(flag, 0 | 1) || flags[2 * idx] != -1 {
            return Err("invalid or duplicate BF OptFlag".into());
        }
        flags[2 * idx] = flag;
        flags[2 * idx + 1] = if complex && idx != 0 { flag } else { 0 };
    }
    bf.opt_flags = flags;
    bf.params.resize(n, Default::default());
    bf.init_parameters();
    Ok(())
}

fn bond(bf: &Backflow, center: usize, site: usize) -> Option<&BackflowBond> {
    bf.ranges.get(center)?.iter().find(|b| b.site == site)
}

pub(crate) fn parse(
    data: &ExpertModeData,
    bf_path: &Path,
    range_path: &Path,
) -> Result<Backflow, String> {
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|e| format!("BackFlow {}: {e}", path.display()))
    };
    let sites =
        usize::try_from(data.modpara.nsite).map_err(|_| "BackFlow requires positive Nsite")?;
    let mut bf = read_ranges(&read(range_path)?, sites, data.modpara.nmp_trans < 0)?;
    read_bf(&read(bf_path)?, &mut bf, all_complex_flag(data)?)?;
    Ok(bf)
}

fn validate_fsz(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    if p.nex_update_path != 0 || p.reweight != 0 || !(0..=1).contains(&p.lanczos_mode) {
        return Err(
            "FSZ BackFlow requires NExUpdatePath=0, reweight=0 and NLanczosMode=0 or 1".into(),
        );
    }
    if p.lanczos_mode == 1 && p.vmc_calc_mode != 1 {
        return Err("FSZ BackFlow NLanczosMode=1 requires NVMCCalMode=1".into());
    }
    if p.vmc_calc_mode == 0 && !data.optimization_flags.contains(&1) {
        return Err(
            "FSZ BackFlow optimization requires at least one optimized variational parameter"
                .into(),
        );
    }
    if p.two_sz == -1 {
        return Ok(());
    }
    // C BFValidateFszDefinitionDetails checks each factor independently.
    let invalid = |name| format!("FSZ BackFlow spin-changing {name} terms require 2Sz=-1");
    if data.transfer_terms.iter().any(|t| t.spin1 != t.spin2) {
        return Err(invalid("Trans"));
    }
    if data.green_one_terms.iter().any(|t| t.spin1 != t.spin2) {
        return Err(invalid("OneBodyG"));
    }
    if data
        .green_two_terms
        .iter()
        .any(|t| t.spin1 != t.spin2 || t.spin3 != t.spin4)
    {
        return Err(invalid("TwoBodyG"));
    }
    if data.n_body_g.iter().flatten().any(|f| f[1] != f[3]) {
        return Err(invalid("NBodyG"));
    }
    if data
        .n_body_inter_all
        .iter()
        .flat_map(|(f, _)| f)
        .any(|f| f[1] != f[3])
    {
        return Err(invalid("NBodyInterAll"));
    }
    Ok(())
}

/// Validate BackFlow geometry and active symmetry operations, including after
/// programmatic edits. Unused TransSym rows impose no seam constraints.
pub fn validate_backflow(data: &ExpertModeData) -> Result<(), String> {
    let Some(bf) = &data.backflow else {
        if data
            .namelist
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("BF") || k.eq_ignore_ascii_case("BFRange"))
        {
            return Err("BackFlow requires both BF and BFRange definition files".into());
        }
        return Ok(());
    };
    let p = &data.modpara;
    if data.i_flg_orbital_general != 0 {
        validate_fsz(data)?;
    }
    if p.n_orbital_idx <= 0 || data.orbital_terms.is_empty() {
        return Err("BackFlow requires orbital parameters".into());
    }
    if p.nmp_trans < 0
        && data
            .orbital_terms
            .iter()
            .any(|term| !matches!(term.sign, -1 | 1))
    {
        return Err("BackFlow requires orbital signs of +1 or -1".into());
    }
    if p.nlocspin != 0 || p.nsp_gauss_leg != 1 || !matches!(p.nex_update_path, 0 | 1) {
        return Err(
            "BackFlow requires NLocalSpin=0, NSPGaussLeg=1 and NExUpdatePath=0 or 1".into(),
        );
    }
    let optimized = data.count_opt_trans_parameters() > 0;
    if data.n_qp_opt_trans != 1 || data.count_opt_trans_parameters() > 1 {
        return Err("BackFlow requires NQPOptTrans=1".into());
    }
    if optimized && (data.i_flg_orbital_general == 0 || p.lanczos_mode != 0) {
        return Err("BackFlow OptTrans requires FSZ and NLanczosMode=0".into());
    }
    if data.count_rbm_parameters() > 0
        || data.namelist.iter().any(|(k, _)| {
            super::rbm::SECTION_NAMES
                .iter()
                .any(|name| name.eq_ignore_ascii_case(k))
        })
    {
        return Err("BackFlow does not support RBM".into());
    }
    let active =
        usize::try_from(p.nmp_trans.unsigned_abs()).map_err(|_| "BackFlow NMPTrans overflow")?;
    if active == 0 || active > data.qp_trans_entries.len() {
        return Err("BackFlow requires 1 <= abs(NMPTrans) <= NQPTrans".into());
    }
    let n = width(bf.n_range_idx)?;
    let sites = bf.ranges.len();
    if sites == 0 || p.nsite != sites as i64 || bf.params.len() != n || bf.opt_flags.len() != 2 * n
    {
        return Err("inconsistent BackFlow dimensions".into());
    }
    let range = bf.ranges[0].len();
    let shells = (bf.n_range_idx - 1) / 3;
    if range == 0
        || bf.n_range_idx != 3 * shells + 1
        || (shells == 0 && range != 1)
        || (shells != 0 && (range <= shells || (range - 1) % shells != 0))
    {
        return Err("invalid BackFlow shell count".into());
    }
    let ap = p.nmp_trans < 0;
    for (i, bonds) in bf.ranges.iter().enumerate() {
        let mut seen = HashSet::new();
        for &BackflowBond { site, shell, phase } in bonds {
            if shell > shells || (i == site) != (shell == 0) || !seen.insert(site) {
                return Err(format!(
                    "invalid BFRange shell or duplicate site at {i},{site}"
                ));
            }
            if (phase != 1 && !(ap && i != site && phase == -1))
                || bond(bf, site, i).map(|b| b.phase) != Some(phase)
            {
                return Err(format!(
                    "BFRange must be mutual with symmetric seam phases at {i},{site}"
                ));
            }
        }
        if bonds.len() != range || !seen.contains(&i) {
            return Err(format!("incomplete BFRange at site {i}"));
        }
    }
    // BFValidateSeamTransforms checks the composition MP ∘ Opt. Neither
    // operation needs to preserve the shell and seam on its own.
    let opt = if optimized {
        let ([map], [signs]) = (&data.qp_opt_trans[..], &data.qp_opt_trans_sgn[..]) else {
            return Err("missing BackFlow OptTrans mapping".into());
        };
        let mut seen = HashSet::new();
        if map.len() != sites
            || signs.len() != sites
            || map
                .iter()
                .any(|&i| !(0..p.nsite).contains(&i) || !seen.insert(i))
            || signs.iter().any(|&s| s != 1 && !(ap && s == -1))
        {
            return Err("invalid BackFlow OptTrans mapping".into());
        }
        Some((map, signs))
    } else {
        None
    };
    for qp in &data.qp_trans_entries[..active] {
        if qp.site_map.len() != sites
            || qp.inverse_site_map().is_err()
            || (ap && qp.site_sign.len() != sites)
        {
            return Err("incomplete BackFlow translation".into());
        }
        let transform = |site: usize| {
            let (origin, sign) =
                opt.map_or((site, 1), |(map, signs)| (map[site] as usize, signs[site]));
            (
                qp.site_map[origin] as usize,
                sign * qp.boundary_sign(origin, ap),
            )
        };
        for (i, bonds) in bf.ranges.iter().enumerate() {
            let (ui, si) = transform(i);
            for b in bonds {
                let (uk, sk) = transform(b.site);
                let mapped = bond(bf, ui, uk);
                if !matches!(si, -1 | 1)
                    || !matches!(sk, -1 | 1)
                    || mapped.map(|m| (m.shell, m.phase)) != Some((b.shell, b.phase * si * sk))
                {
                    return Err(format!(
                        "BackFlow seam transform mismatch at {i},{}",
                        b.site
                    ));
                }
            }
        }
    }
    Ok(())
}
