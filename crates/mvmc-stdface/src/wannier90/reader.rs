//! StdFace b6ce424a, Wannier90.c w90_record and w90_matrix.
//! Matrix rows are indexed by the printed pair, independently of file order.

use super::{exit, Out, Res, C64};
use std::collections::HashSet;

type Parsed<T> = Result<T, &'static str>;
pub(super) type Block = crate::vals::Square<C64>;
pub(super) type Matrix = (Vec<[i32; 3]>, Vec<Block>);

pub(super) struct Reader<'a> {
    rest: &'a [u8],
    line: usize,
}

pub(super) fn read<T>(
    o: &mut Out,
    filename: &str,
    data: &[u8],
    parse: impl FnOnce(&mut Reader<'_>) -> Parsed<T>,
) -> Res<T> {
    let mut reader = Reader {
        rest: data,
        line: 0,
    };
    match parse(&mut reader) {
        Ok(value) => Ok(value),
        Err(reason) => {
            o.eprint(&format!(
                "\n  Error: Wannier90 input {filename}, line {}: {reason}.\n",
                reader.line
            ));
            exit(-1)
        }
    }
}

fn integer(token: Option<&str>) -> Parsed<i32> {
    token
        .and_then(|x| x.parse().ok())
        .ok_or("expected an integer in the supported range")
}

fn real(token: Option<&str>) -> Parsed<f64> {
    token
        .and_then(|x| x.parse().ok())
        .ok_or("expected a real value")
}

impl<'a> Reader<'a> {
    fn line(&mut self) -> Parsed<Option<&'a [u8]>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        let end = self
            .rest
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(self.rest.len());
        let row = &self.rest[..end];
        if row.contains(&0) {
            return Err("NUL byte in input");
        }
        self.rest = self.rest.get(end + 1..).unwrap_or_default();
        self.line += 1;
        Ok(Some(row))
    }

    fn record(&mut self) -> Parsed<std::str::SplitAsciiWhitespace<'a>> {
        while let Some(row) = self.line()? {
            let text = std::str::from_utf8(row).map_err(|_| "invalid numeric record")?;
            if !text.trim_ascii().is_empty() {
                return Ok(text.split_ascii_whitespace());
            }
        }
        Err("unexpected end of file")
    }

    fn positive(&mut self) -> Parsed<i32> {
        let mut row = self.record()?;
        let value = integer(row.next())?;
        if row.next().is_some() {
            return Err("extra data in record");
        }
        if value < 1 {
            return Err("dimension must be positive");
        }
        Ok(value)
    }

    fn point(&mut self, reason: &'static str) -> Parsed<[f64; 3]> {
        let mut row = self.record()?;
        let mut xyz = [0.; 3];
        for x in &mut xyz {
            *x = real(row.next())?;
            if !x.is_finite() {
                return Err(reason);
            }
        }
        if row.next().is_some() {
            return Err("extra data in record");
        }
        Ok(xyz)
    }

    pub(super) fn geometry(
        &mut self,
        cells: i32,
        direct: &mut crate::vals::Mat3<f64>,
    ) -> Parsed<Vec<[f64; 3]>> {
        for i in 0..3 {
            for (j, component) in self
                .point("nonfinite lattice vector")?
                .into_iter()
                .enumerate()
            {
                direct[(i, j)] = component;
            }
        }
        let sites = self.positive()?;
        if cells <= 0 || sites.checked_mul(cells).is_none() || sites.checked_mul(sites).is_none() {
            return Err("dimensions are too large");
        }
        // A smaller site count selects a prefix. Remaining centres are unused.
        (0..sites)
            .map(|_| self.point("nonfinite Wannier centre"))
            .collect()
    }

    pub(super) fn matrix(&mut self, sites: usize) -> Parsed<Matrix> {
        self.line()?.ok_or("missing comment header")?;
        let bands = self.positive()? as usize;
        if bands < sites {
            return Err("file has fewer orbitals than geometry");
        }
        let count = self.positive()? as usize;
        let pairs = bands.checked_mul(bands).ok_or("dimensions are too large")?;
        if pairs
            .checked_mul(count)
            .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err("dimensions are too large");
        }
        let mut remaining = count;
        while remaining != 0 {
            for token in self.record()? {
                if remaining == 0 {
                    return Err("extra degeneracy values");
                }
                if integer(Some(token))? <= 0 {
                    return Err("degeneracy must be positive");
                }
                remaining -= 1;
            }
        }
        // Even the shortest complete block uses more than one byte per
        // pair. Avoid allocating from an untrusted count on truncated input.
        if pairs > self.rest.len() {
            return Err("unexpected end of file");
        }
        let mut seen = crate::vals::Square::filled(bands, false);
        let mut translations = Vec::new();
        let mut blocks = Vec::new();
        for _ in 0..count {
            seen.as_mut_slice().fill(false);
            let mut r = [0; 3];
            let mut block = Block::filled(sites, C64::real(0.));
            for entry in 0..pairs {
                let mut row = self.record()?;
                let mut ints = [0; 5];
                for x in &mut ints {
                    *x = integer(row.next())?;
                }
                let re = real(row.next())?;
                let im = real(row.next())?;
                if row.next().is_some() {
                    return Err("extra data in record");
                }
                let [x, y, z, i, j] = ints;
                if [x, y, z].contains(&i32::MIN) {
                    return Err("R component cannot be INT_MIN");
                }
                if entry != 0 && r != [x, y, z] {
                    return Err("inconsistent R within matrix block");
                }
                r = [x, y, z];
                if !(1..=bands as i32).contains(&i) || !(1..=bands as i32).contains(&j) {
                    return Err("orbital index outside 1..num_wann");
                }
                let (i, j) = (i as usize - 1, j as usize - 1);
                if std::mem::replace(&mut seen[(i, j)], true) {
                    return Err("duplicate orbital pair in matrix block");
                }
                if i < sites && j < sites {
                    block[(i, j)] = C64::real_plus(re, C64::I.scale(im));
                }
            }
            translations.push(r);
            blocks.push(block);
        }
        while let Some(row) = self.line()? {
            if !row.trim_ascii().is_empty() {
                return Err("extra matrix records");
            }
        }
        let mut unique = HashSet::new();
        if translations.iter().any(|r| !unique.insert(r)) {
            return Err("duplicate R block");
        }
        Ok((translations, blocks))
    }
}

#[test]
fn shuffled_pairs_fill_complex_columns() {
    let mut reader = Reader {
        rest: b"test\n2\n1\n1\n0 0 0 1 2 12 -2\n0 0 0 1 1 11 0\n0 0 0 2 2 22 0\n0 0 0 2 1 21 3\n",
        line: 0,
    };
    let (_, blocks) = reader.matrix(2).unwrap();
    let expected = [(11., 0.), (21., 3.), (12., -2.), (22., 0.)];
    let values = blocks[0].as_slice();
    assert_eq!(values.len(), expected.len());
    for (value, (re, im)) in values.iter().zip(expected) {
        assert!((value.re - re).abs() <= f64::EPSILON);
        assert!((value.im - im).abs() <= f64::EPSILON);
    }
}

#[test]
fn geometry_preserves_record_order_in_column_major_storage() {
    let mut reader = Reader {
        rest: b"1 2 3\n0 4 5\n0 0 6\n1\n0 0 0\n",
        line: 0,
    };
    let mut direct = crate::vals::Mat3::filled(f64::NAN);
    reader.geometry(1, &mut direct).unwrap();
    // The values are parsed input tokens, with no computed quantities.
    assert_eq!(direct.as_slice(), &[1., 0., 0., 2., 4., 0., 3., 5., 6.]);
}
