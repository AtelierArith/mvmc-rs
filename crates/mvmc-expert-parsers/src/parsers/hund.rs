//! `hund.def` parser.
//!
//! Port of `MVMCExpertModeParsers.jl/src/parsers/hund_parser.jl`.

use std::io;
use std::path::Path;

use crate::types::HundTerm;

/// Read C-declared Hund pairs with supplied site bounds.
///
/// C uses the same `ReadPairDValue` routine as CoulombInter. Coordinates,
/// scalar values and row order are retained without sign or symmetry changes.
/// Diagonal pairs are allowed; omitted scalar fields retain initialized/prior
/// values. Nonfinite values are parser results, not runnable-model approval.
pub fn parse_hund_definition<P: AsRef<Path>>(path: P, nsite: i64) -> io::Result<Vec<HundTerm>> {
    Ok(super::coulomb::parse_coulomb_inter_definition(path, nsite)?
        .into_iter()
        .map(|term| HundTerm {
            site1: term.site1,
            site2: term.site2,
            value: term.value,
        })
        .collect())
}
