//! C v1.5.0 Expert Transfer definitions.

use crate::types::{Spin, TransferTerm};
use crate::utils::file::read_def_file;
use std::io;
use std::path::Path;

/// Read the declared number of Transfer rows including both coefficient fields.
pub fn parse_trans_definition<P: AsRef<Path>>(
    path: P,
    nsite: i64,
) -> io::Result<Vec<TransferTerm>> {
    super::complex_hamiltonian::parse(
        "Trans",
        &read_def_file(path)?,
        nsite,
        |[site1, spin1, site2, spin2], value| {
            Ok(TransferTerm {
                site1,
                spin1: Spin::from_code(spin1).expect("validated spin"),
                site2,
                spin2: Spin::from_code(spin2).expect("validated spin"),
                value,
            })
        },
    )
}
