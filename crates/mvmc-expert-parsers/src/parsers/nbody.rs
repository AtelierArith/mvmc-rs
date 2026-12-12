//! C v1.5.0 readdef.c variable-order NBodyG and NBodyInterAll records.

use crate::utils::file::{julia_parse_float, read_def_file};
use crate::ExpertModeData;
use num_complex::Complex64;
use std::io;
use std::path::Path;

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn index(token: Option<&str>) -> io::Result<usize> {
    token
        .and_then(|s| s.parse::<i32>().ok())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("expected a nonnegative C integer"))
}

fn coefficient(token: Option<&str>) -> io::Result<f64> {
    // Reject underflow to zero, overflow, NaN and infinity as in the
    // errno/isfinite checks in ParseNBodyInterAllTermLine.
    token
        .and_then(julia_parse_float)
        .filter(|value| value.is_finite())
        .ok_or_else(|| invalid("invalid NBodyInterAll coefficient"))
}

pub(crate) fn read(data: &mut ExpertModeData, path: &Path, family: &str) -> io::Result<()> {
    let content = read_def_file(path)?;
    let mut lines = content.lines();
    let missing = || invalid("incomplete five-line header");
    let mut header = lines.nth(1).ok_or_else(missing)?.split_ascii_whitespace();
    let count = index(header.nth(1))?;
    if header.next().is_some() || count > i32::MAX as usize / 2 {
        return Err(invalid("invalid term count header"));
    }
    lines.nth(2).ok_or_else(missing)?;

    let general = data.i_flg_orbital_general != 0
        || (data.i_flg_orbital_anti_parallel != 0 && data.i_flg_orbital_parallel != 0);
    let sites = usize::try_from(data.modpara.nsite).map_err(|_| invalid("invalid Nsite"))?;
    let mut measurements = Vec::new();
    let mut interactions = Vec::new();
    let mut total = 0;
    for line in lines {
        let mut fields = line.split_ascii_whitespace();
        let Some(first) = fields.next() else { continue };
        if first.starts_with('#') {
            continue;
        }
        let order = index(Some(first))?;
        if order == 0 || order > i32::MAX as usize / 4 - total {
            return Err(invalid("invalid term order or factor count overflow"));
        }
        total += order;
        let mut factors = Vec::new();
        for _ in 0..order {
            let i = index(fields.next())?;
            let s = index(fields.next())?;
            let j = index(fields.next())?;
            let t = index(fields.next())?;
            if i >= sites || j >= sites || s > 1 || t > 1 {
                return Err(invalid("factor site or spin out of bounds"));
            }
            if !general && !data.modpara.grand_canonical && s != t {
                return Err(invalid(
                    "spin-changing factor requires orbital-general mode",
                ));
            }
            factors.push([i, s, j, t]);
        }
        if family == "NBodyInterAll" {
            let re = coefficient(fields.next())?;
            let im = coefficient(fields.next())?;
            interactions.push((factors, Complex64::new(re, im)));
        } else {
            measurements.push(factors);
        }
        if fields.next().is_some() {
            return Err(invalid("extra token after final field"));
        }
        if measurements.len() + interactions.len() > count {
            return Err(invalid("more terms than declared"));
        }
    }
    if measurements.len() + interactions.len() != count {
        return Err(invalid("fewer terms than declared"));
    }
    if family == "NBodyInterAll" {
        data.n_body_inter_all = interactions;
    } else {
        data.n_body_g = measurements;
    }
    Ok(())
}
