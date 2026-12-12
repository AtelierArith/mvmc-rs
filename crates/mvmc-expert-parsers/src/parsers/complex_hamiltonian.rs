//! Shared v1.5.0 ReadBuffInt, GetTransferInfo/GetInfoInterAll and
//! CheckDefinitionEnd rules for canonical Expert definitions.

use crate::utils::c_numeric::{fgets_chunks, Scan};
use num_complex::Complex64;
use std::io;

pub(super) fn parse<const N: usize, T>(
    family: &str,
    content: &str,
    nsite: i64,
    term: impl Fn([i64; N], Complex64) -> io::Result<T>,
) -> io::Result<Vec<T>> {
    let invalid =
        |reason: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{family}: {reason}"));
    let mut records = fgets_chunks(content.as_bytes(), 256);
    let mut header = Scan::new(
        records
            .nth(1)
            .ok_or_else(|| invalid("missing count header"))?,
    );
    header.word();
    let count = header
        .token()
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .and_then(|s| s.parse::<i32>().ok())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("expected a nonnegative C integer count"))?;
    if count != 0 && !(1..=i64::from(i32::MAX)).contains(&nsite) {
        return Err(invalid("requires a positive C-range Nsite"));
    }
    // Zero-count files may end early in the header. Any data after line five
    // is checked even for an empty definition.
    let mut terms = Vec::new();
    for record in records.skip(3) {
        if terms.len() == count {
            return Err(invalid("more rows than declared"));
        }
        let malformed = || invalid(&format!("malformed data row {}", terms.len() + 1));
        let mut scan = Scan::new(record);
        let mut fields = [0_i64; N];
        for field in &mut fields {
            *field = i64::from(
                scan.integer()
                    .map_err(|_| malformed())?
                    .ok_or_else(malformed)?,
            );
        }
        for &[site, spin] in fields.as_chunks::<2>().0 {
            if !(0..nsite).contains(&site) {
                return Err(invalid("site coordinate out of range"));
            }
            if !(0..=1).contains(&spin) {
                return Err(invalid("typed spin must be 0 or 1"));
            }
        }
        // C requires both conversions and ignores the rest of the record.
        let real = scan.sscanf_float().ok_or_else(malformed)?;
        let imag = scan.sscanf_float().ok_or_else(malformed)?;
        terms.push(term(fields, Complex64::new(real + 0.0 * imag, imag))?);
    }
    if terms.len() != count {
        return Err(invalid("row count differs from declared count"));
    }
    Ok(terms)
}
