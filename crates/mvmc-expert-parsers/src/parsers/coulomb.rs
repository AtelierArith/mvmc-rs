//! `coulombintra.def` / `coulombinter.def` parsers.
//!
//! Port of `MVMCExpertModeParsers.jl/src/parsers/coulomb_parser.jl`.

use std::io;
use std::path::Path;

use crate::types::{CoulombInterTerm, CoulombIntraTerm};
use crate::utils::c_numeric::{fgets_chunks, Scan};
use crate::utils::file::read_def_file;

/// Read C-declared CoulombIntra records with supplied site bounds.
/// C 1.5.0 requires a coefficient on every row and EOF after the declared count.
pub fn parse_coulomb_intra_definition<P: AsRef<Path>>(
    path: P,
    nsite: i64,
) -> io::Result<Vec<CoulombIntraTerm>> {
    Ok(read_definition(path.as_ref(), nsite, 1)?
        .into_iter()
        .map(|(sites, value)| CoulombIntraTerm {
            site: sites[0],
            value,
        })
        .collect())
}

/// Read C-declared CoulombInter records, preserving row and coordinate order.
/// Native `ReadPairDValue` accepts diagonal pairs; no invented off-diagonal rule applies.
pub fn parse_coulomb_inter_definition<P: AsRef<Path>>(
    path: P,
    nsite: i64,
) -> io::Result<Vec<CoulombInterTerm>> {
    Ok(read_definition(path.as_ref(), nsite, 2)?
        .into_iter()
        .map(|(sites, value)| CoulombInterTerm {
            site1: sites[0],
            site2: sites[1],
            value,
        })
        .collect())
}

fn read_definition(
    path: &Path,
    nsite: i64,
    site_fields: usize,
) -> io::Result<Vec<([i64; 2], f64)>> {
    let content = read_def_file(path)?;
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    let mut records = fgets_chunks(content.as_bytes(), 256);
    let mut header = Scan::new(
        records
            .nth(1)
            .ok_or_else(|| invalid("Coulomb: missing count header"))?,
    );
    header.word();
    let count = header
        .token()
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .and_then(|value| value.parse::<i32>().ok())
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| invalid("Coulomb: missing or invalid declared count"))?;
    let mut rows = Vec::new();
    for line in records.skip(3) {
        if rows.len() == count {
            return Err(invalid("Coulomb: excess records"));
        }
        let mut scan = Scan::new(line);
        let mut sites = [0; 2];
        for site in &mut sites[..site_fields] {
            *site = i64::from(
                scan.integer()
                    .ok()
                    .flatten()
                    .ok_or_else(|| invalid("Coulomb: invalid integer coordinate"))?,
            );
            if !(0..nsite).contains(site) {
                return Err(invalid("Coulomb: site coordinate out of range"));
            }
        }
        let value = scan
            .sscanf_float()
            .ok_or_else(|| invalid("Coulomb: missing or invalid coefficient"))?;
        rows.push((sites, value));
    }
    if rows.len() != count {
        return Err(invalid("Coulomb: row count differs from declaration"));
    }
    Ok(rows)
}
