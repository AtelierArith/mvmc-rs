//! `exchange.def` parser.
//!
//! Port of `MVMCExpertModeParsers.jl/src/parsers/exchange_parser.jl`.

use std::io;
use std::path::Path;

use crate::types::ExchangeTerm;

/// Read C-declared Exchange pairs with supplied site bounds.
///
/// C uses the same `ReadPairDValue` routine as CoulombInter. Coordinates,
/// scalar values and row order are retained without sign or symmetry changes.
/// Diagonal pairs are allowed; omitted scalar fields retain initialized/prior
/// values. Nonfinite values are parser results, not runnable-model approval.
pub fn parse_exchange_definition<P: AsRef<Path>>(
    path: P,
    nsite: i64,
) -> io::Result<Vec<ExchangeTerm>> {
    Ok(super::coulomb::parse_coulomb_inter_definition(path, nsite)?
        .into_iter()
        .map(|term| ExchangeTerm {
            site1: term.site1,
            site2: term.site2,
            value: term.value,
        })
        .collect())
}
