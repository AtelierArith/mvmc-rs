//! C v1.5.0 canonical Expert InterAll definitions.

use crate::types::InterAllTerm;
use crate::utils::file::read_def_file;
use std::io;
use std::path::Path;

/// Read a C InterAll definition with the lattice bounds and TwoSz policy.
pub fn parse_interall_def<P: AsRef<Path>>(
    path: P,
    nsite: i64,
    two_sz: i64,
) -> io::Result<Vec<InterAllTerm>> {
    parse_interall_content(&read_def_file(path)?, nsite, two_sz)
}

/// Read all ten fields of each declared row. Fixed TwoSz requires each
/// creation/annihilation pair to conserve spin in the canonical ensemble.
pub fn parse_interall_content(
    content: &str,
    nsite: i64,
    two_sz: i64,
) -> io::Result<Vec<InterAllTerm>> {
    super::complex_hamiltonian::parse(
        "InterAll",
        content,
        nsite,
        |[site0, spin0, site1, spin1, site2, spin2, site3, spin3], value| {
            if two_sz != -1 && (spin0 != spin1 || spin2 != spin3) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "InterAll fixed TwoSz requires spin-conserving pairs",
                ));
            }
            Ok(InterAllTerm {
                site0,
                spin0,
                site1,
                spin1,
                site2,
                spin2,
                site3,
                spin3,
                value,
                is_complex: value.im.abs() > 1e-14,
            })
        },
    )
}
