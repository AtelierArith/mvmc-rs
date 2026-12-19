//! C AP/P/General declared widths and complete mapping/flag sections.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use crate::index_table::pair_slot;
use crate::types::OrbitalTerm;
use crate::utils::file::read_def_file;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Orbital mapping geometry selected by the namelist keyword.
pub enum OrbitalKind {
    /// Ordered spatial pairs for opposite spins.
    AntiParallel,
    /// Upper-triangle spatial pairs, expanded into both equal-spin blocks.
    Parallel,
    /// Six-column General mappings, converted to combined spin-site coordinates.
    General,
    /// NMPTrans < 0 requires explicit seam signs and indexed OptFlag rows.
    GeneralAntiperiodic,
}

/// Output of [`parse_orbital_content`].
#[derive(Debug, Clone, Default)]
pub struct OrbitalSection {
    /// Validated raw signed C header, before aggregate normalization.
    pub complex_type: i32,
    /// `(site1, site2, idx, sign)` entries from the OrbitalIdx block.
    pub terms: Vec<OrbitalTerm>,
    /// `NOrbitalIdx` from the header (number of unique parameters).
    pub n_orbital_idx: i64,
    /// `ComplexType` flag.
    pub is_complex: bool,
    /// Per-parameter flags from the trailing OptFlag section.
    pub opt_flags: BTreeMap<i64, i64>,
}

/// Parse a `orbitalidx*.def` file from disk.
pub fn parse_orbital_def<P: AsRef<Path>>(
    path: P,
    nsite: i64,
    kind: OrbitalKind,
) -> io::Result<OrbitalSection> {
    let content = read_def_file(path)?;
    parse_orbital_content(&content, nsite, kind)
}

/// Parse a `orbitalidx*.def` payload from memory.
pub fn parse_orbital_content(
    content: &str,
    nsite: i64,
    kind: OrbitalKind,
) -> io::Result<OrbitalSection> {
    let lines: Vec<&str> = content.lines().collect();
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
    if lines.len() < 5 {
        return Err(invalid("orbital definition requires five header lines"));
    }
    // ReadBuffIntCmpFlg reads physical lines 2/3, ignoring their labels.
    let n_orbital_idx = c_fields(lines[1])
        .nth(1)
        .and_then(|field| field.parse::<i32>().ok())
        .filter(|&width| width > 0)
        .ok_or_else(|| invalid("orbital declaration on line 2 must have a positive width"))?
        as i64;
    let complex_type = c_fields(lines[2])
        .nth(1)
        .and_then(|field| field.parse::<i32>().ok())
        .ok_or_else(|| invalid("Orbital ComplexType must be a C integer"))?;
    let is_complex = complex_type > 0;
    let nsite = usize::try_from(nsite)
        .ok()
        .filter(|&count| count > 0)
        .ok_or_else(|| invalid("orbital definitions require a positive Nsite"))?;
    if kind == OrbitalKind::Parallel && nsite < 2 {
        return Err(invalid(
            "parallel orbital definitions require at least two sites",
        ));
    }
    let n_mapping = match kind {
        OrbitalKind::Parallel => nsite.checked_mul(nsite - 1).map(|count| count / 2),
        OrbitalKind::AntiParallel => nsite.checked_mul(nsite),
        OrbitalKind::General | OrbitalKind::GeneralAntiperiodic => nsite
            .checked_mul(nsite)
            .and_then(|count| count.checked_mul(2))
            .and_then(|count| count.checked_sub(nsite)),
    }
    .ok_or_else(|| invalid("orbital mapping count overflows"))?;
    let body = &lines[5..];
    if body.len() < n_mapping {
        return Err(invalid("incomplete orbital mapping section"));
    }
    let ap = kind == OrbitalKind::GeneralAntiperiodic;
    let general = matches!(
        kind,
        OrbitalKind::General | OrbitalKind::GeneralAntiperiodic
    );
    let mut pairs = std::collections::HashSet::new();
    let mut terms = Vec::new();
    // sscanf retains initialized/preceding optional values: AP/P sign, and
    // General's index/sign following the four required coordinate fields.
    let mut sign = 1;
    let mut general_idx = 0;
    for line in &body[..n_mapping] {
        let fields: Vec<_> = c_fields(line).collect();
        if ap && (fields.len() != 6 || line.len() >= 199) {
            return Err(invalid("anti-periodic OrbitalGeneral requires six integer fields per pair within 198 bytes"));
        }
        let integer = |position: usize| {
            fields
                .get(position)
                .and_then(|field| field.parse::<i32>().ok())
                .map(i64::from)
                .ok_or_else(|| invalid("invalid integer in orbital mapping section"))
        };
        let (mut site1, mut site2, idx) = if general {
            if fields.len() >= 5 {
                general_idx = integer(4)?;
            }
            (integer(0)?, integer(2)?, general_idx)
        } else {
            (integer(0)?, integer(1)?, integer(2)?)
        };
        if site1 < 0 || site2 < 0 || site1 >= nsite as i64 || site2 >= nsite as i64 {
            return Err(invalid("orbital mapping site is outside Nsite"));
        }
        if kind == OrbitalKind::Parallel && site1 >= site2 {
            return Err(invalid("parallel orbital mappings require site1 < site2"));
        }
        if general {
            let spin1 = integer(1)?;
            let spin2 = integer(3)?;
            if !(0..=1).contains(&spin1) || !(0..=1).contains(&spin2) {
                return Err(invalid("General orbital spin must be zero or one"));
            }
            site1 += spin1 * nsite as i64;
            site2 += spin2 * nsite as i64;
            if site1 >= site2 {
                return Err(invalid(
                    "General orbital mappings require site1 + spin1*Nsite < site2 + spin2*Nsite",
                ));
            }
            if fields.len() >= 6 {
                sign = integer(5)?;
            }
            if ap && (!matches!(sign, -1 | 1) || !pairs.insert((site1, site2))) {
                return Err(invalid(
                    "anti-periodic OrbitalGeneral requires distinct pairs with sign +1 or -1",
                ));
            }
        }
        if idx < 0 || idx >= n_orbital_idx {
            return Err(invalid(
                "orbital parameter index is outside the declared width",
            ));
        }
        if !general && fields.len() >= 4 {
            sign = integer(3)?;
        }
        terms.push(OrbitalTerm {
            site1,
            site2,
            idx,
            sign,
            is_complex,
        });
    }
    let opt_flags = if ap {
        // GetInfoOrbitalGeneralAPOpt consumes one physical line per
        // parameter. The printed index controls the destination slot.
        let mut flags = BTreeMap::new();
        let mut rows = body[n_mapping..].iter();
        for _ in 0..n_orbital_idx {
            let line = rows
                .next()
                .ok_or_else(|| invalid("missing OrbitalGeneral OptFlag row"))?;
            let mut fields = c_fields(line);
            let mut integer = || fields.next().and_then(|s| s.parse::<i64>().ok());
            let (Some(index), Some(flag)) = (integer(), integer()) else {
                return Err(invalid("malformed OrbitalGeneral OptFlag row"));
            };
            if line.len() >= 199
                || fields.next().is_some()
                || !(0..n_orbital_idx).contains(&index)
                || !matches!(flag, 0 | 1)
                || flags.insert(index, flag).is_some()
            {
                return Err(invalid("invalid or duplicate OrbitalGeneral OptFlag"));
            }
        }
        if rows.any(|line| c_fields(line).next().is_some()) {
            return Err(invalid("extra rows after OrbitalGeneral OptFlag block"));
        }
        flags
    } else {
        // GetInfoOpt scans whitespace-separated pairs to EOF, independent of line
        // breaks. Printed indices are consumed but flags are assigned by row order.
        let flags_text = body[n_mapping..].join("\n");
        let fields: Vec<_> = c_fields(&flags_text).collect();
        if fields.len() != 2 * n_orbital_idx as usize {
            return Err(invalid(
                "orbital flag section must contain exactly the declared number of pairs",
            ));
        }
        let mut opt_flags = BTreeMap::new();
        for (index, pair) in fields.as_chunks::<2>().0.iter().enumerate() {
            let _printed_index = pair[0]
                .parse::<i32>()
                .map_err(|_| invalid("invalid printed integer in orbital flag section"))?;
            let flag = pair[1]
                .parse::<i32>()
                .map_err(|_| invalid("invalid integer in orbital flag section"))?;
            opt_flags.insert(index as i64, i64::from(flag));
        }
        opt_flags
    };
    Ok(OrbitalSection {
        complex_type,
        terms,
        n_orbital_idx,
        is_complex,
        opt_flags,
    })
}

fn c_fields(text: &str) -> impl Iterator<Item = &str> {
    text.split([' ', '\t', '\n', '\r', '\x0b', '\x0c'])
        .filter(|field| !field.is_empty())
}

/// GCAntiReadHeader and GCAntiReadOrbitals add uniqueness checks and assign
/// flags by printed index. AP+P still uses the ordinary General reader.
pub(crate) fn parse_gc_anti(
    path: &Path,
    nsite: i64,
    antiperiodic: bool,
) -> io::Result<OrbitalSection> {
    let content = read_def_file(path)?;
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
    if !(1..=23170).contains(&nsite) || content.lines().any(|line| line.len() >= 4095) {
        // The square of 2*Nsite must fit in a C int.
        return Err(invalid("GC anti-parallel lattice or input line too large"));
    }
    let mut section = parse_orbital_content(&content, nsite, OrbitalKind::AntiParallel)?;
    let mut lines = content.lines();
    if lines
        .by_ref()
        .skip(1)
        .take(2)
        .any(|line| c_fields(line).count() != 2)
        || !matches!(section.complex_type, 0 | 1)
        || section.n_orbital_idx > i64::from(i32::MAX) / 2
    {
        return Err(invalid("invalid GC anti-parallel orbital header"));
    }
    let mut lines = lines.skip(2);
    let mut seen = vec![false; section.terms.len()];
    for term in &mut section.terms {
        let width = c_fields(lines.next().unwrap()).count();
        if !matches!(width, 3 | 4) || (antiperiodic && (width != 4 || !matches!(term.sign, -1 | 1)))
        {
            return Err(invalid(
                "invalid GC anti-parallel pair columns or boundary sign",
            ));
        }
        if !antiperiodic {
            term.sign = 1;
        }
        let slot = pair_slot(nsite as usize, term.site1 as usize, term.site2 as usize);
        if std::mem::replace(&mut seen[slot], true) {
            return Err(invalid("duplicate GC anti-parallel orbital pair"));
        }
    }
    section.opt_flags.clear();
    for _ in 0..section.n_orbital_idx {
        let mut fields = c_fields(
            lines
                .next()
                .ok_or_else(|| invalid("missing GC orbital flag row"))?,
        );
        let mut integer = || fields.next().and_then(|v| v.parse::<i64>().ok());
        let (Some(index), Some(flag)) = (integer(), integer()) else {
            return Err(invalid("malformed GC orbital flag row"));
        };
        if fields.next().is_some()
            || !(0..section.n_orbital_idx).contains(&index)
            || !matches!(flag, 0 | 1)
            || section.opt_flags.insert(index, flag).is_some()
        {
            return Err(invalid("invalid or duplicate GC orbital flag"));
        }
    }
    Ok(section)
}
