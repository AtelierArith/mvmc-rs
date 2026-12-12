//! `locspn.def` parser.
//!
//! Follows `GetLocSpinInfo` in mVMC v1.5.0.

use std::io;
use std::path::Path;

use crate::types::LocSpinTerm;
use crate::utils::file::read_def_file;

/// Number of header lines skipped before the `site spin_value` payload.
pub const IGNORE_LINES_IN_DEF: usize = 5;

/// Complete native LocSpin definition.
#[derive(Debug)]
pub struct LocSpinDefinition {
    /// Number of localized spins declared on the second header line.
    pub nlocal_spin: i64,
    /// Complete site-indexed binary flags.
    pub terms: Vec<LocSpinTerm>,
}

// Native %d consumes a signed decimal prefix, leaving the remainder for the
// next conversion.
// Reject C-int overflow safely rather than copy scanf overflow behavior.
fn c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

fn scan_int(input: &str) -> io::Result<Option<(i32, &str)>> {
    let input = input.trim_start_matches(c_space);
    let bytes = input.as_bytes();
    let sign = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let mut end = sign;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == sign {
        return Ok(None);
    }
    let value = input[..end]
        .parse::<i32>()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "LocSpin: C integer overflow"))?;
    Ok(Some((value, &input[end..])))
}

/// Read the native header and NSite physical rows before publishing any data.
pub fn parse_locspin_definition<P: AsRef<Path>>(
    path: P,
    nsite: i64,
) -> io::Result<LocSpinDefinition> {
    let content = read_def_file(path)?;
    let lines: Vec<_> = content.lines().collect();
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    let header = lines
        .get(1)
        .ok_or_else(|| invalid("LocSpin: missing header"))?;
    let header = header.trim_start_matches(c_space);
    let token_end = header.find(c_space).unwrap_or(header.len());
    let nlocal_spin = scan_int(&header[token_end..])?
        .ok_or_else(|| invalid("LocSpin: missing header integer"))?
        .0;
    let nsite = usize::try_from(nsite).map_err(|_| invalid("LocSpin: invalid NSite"))?;
    if nsite == 0 || nlocal_spin < 0 || nlocal_spin as usize > nsite {
        return Err(invalid("LocSpin: invalid dimensions"));
    }
    if lines.len() < IGNORE_LINES_IN_DEF || lines.len() - IGNORE_LINES_IN_DEF != nsite {
        return Err(invalid("LocSpin: physical body count must equal NSite"));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(nsite)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, format!("LocSpin: {error}")))?;
    values.resize(nsite, None);
    let mut count = 0;
    for line in &lines[IGNORE_LINES_IN_DEF..] {
        // Native fgets has a 256-byte buffer. Oversized records are an explicit
        // bounded-reader safety boundary, not a claim about C chunk splitting.
        if line.len() >= 255 {
            return Err(invalid("LocSpin: oversized native record"));
        }
        let (site, remainder) = scan_int(line)?.ok_or_else(|| invalid("LocSpin: missing site"))?;
        let (scalar, _) = scan_int(remainder)?.ok_or_else(|| invalid("LocSpin: missing flag"))?;
        if !matches!(scalar, 0 | 1) {
            return Err(invalid("LocSpin: flag must be 0 or 1"));
        }
        let index = usize::try_from(site).map_err(|_| invalid("LocSpin: site out of range"))?;
        let value = values
            .get_mut(index)
            .ok_or_else(|| invalid("LocSpin: site out of range"))?;
        if value.replace(scalar).is_some() {
            return Err(invalid("LocSpin: duplicate site index"));
        }
        count += scalar;
    }
    if count != nlocal_spin {
        return Err(invalid(
            "NLocalSpin header does not match LocSpin flag count",
        ));
    }
    let terms = values
        .into_iter()
        .enumerate()
        .map(|(site, value)| LocSpinTerm {
            site: site as i64,
            spin_value: i64::from(value.expect("NSite distinct in-range sites")),
        })
        .collect();
    Ok(LocSpinDefinition {
        nlocal_spin: i64::from(nlocal_spin),
        terms,
    })
}
