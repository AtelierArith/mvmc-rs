//! Pure-Rust port of the mVMC post-processing tool `tool/greenr2k.F90`.
//!
//! The tool reads a NameList file and a geometry file, the one- and two-body
//! correlation functions written by mVMC (`zvo_cisajs_???.dat`,
//! `zvo_cisajscktalt_???.dat`) or HPhi, Fourier transforms them onto a k path
//! and a k grid and writes `output/zvo_corr*.dat`, `kpath.gp` and FermiSurfer
//! `.frmsf` files. The control flow, console messages and the
//! Fortran output formats follow `greenr2k.F90` (see `docs/manual`).
//! The Fourier products and ensemble means use tenferro.
//! Their reduction order may differ from the scalar Fortran loop.
//!
//! All file names are resolved relative to the working directory passed to
//! [`run`], like the Fortran program resolves them relative to its cwd.

// The numerical loops deliberately mirror the explicit index loops of the Fortran
// source (AGENTS.md: keep numerical kernels explicit; follow the C/Fortran operation
// order), so iterator rewrites are not wanted here.
#![allow(clippy::needless_range_loop)]

pub mod fortran_fmt;
pub mod listread;

use num_complex::Complex64 as C;
use std::fmt;
use std::fs;
use std::io::Write;
use std::ops::{Add, Mul, Neg, Sub};
use std::path::Path;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{
    DotGeneralConfig, TensorDot, TensorReduction, TensorViewMut, TensorWrite, TypedTensorView,
    TypedTensorViewMut,
};

use fortran_fmt::{fmt_e, fmt_f, fmt_i, fmt_i_min, ListRecord, RealKind};
use listread::{parse_int, parse_real, Records};

/// The binary exits with status 1 for missing indices and 2 for other errors.
#[derive(Debug)]
pub enum Error {
    Io(String),
    Parse(String),
    /// Fortran `ERROR STOP "Missing indices for the Green function."` after the list of
    /// missing indices was printed to stdout.
    MissingIndices,
    Other(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(s) | Error::Parse(s) | Error::Other(s) => write!(f, "{s}"),
            Error::MissingIndices => write!(f, "Missing indices for the Green function."),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

/// Console output (`WRITE(*,...)`).
struct Console<'a> {
    out: &'a mut dyn Write,
}

impl Console<'_> {
    /// `WRITE(*,*)` with an empty list.
    fn blank(&mut self) -> Result<(), Error> {
        writeln!(self.out)?;
        Ok(())
    }
    fn line(&mut self, text: &str) -> Result<(), Error> {
        writeln!(self.out, "{text}")?;
        Ok(())
    }
    fn list(&mut self, build: impl FnOnce(&mut ListRecord)) -> Result<(), Error> {
        let mut record = ListRecord::new();
        build(&mut record);
        writeln!(self.out, "{}", record.finish())?;
        Ok(())
    }
}

fn lower(key: &str) -> String {
    key.chars()
        .map(|c| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c
            }
        })
        .collect()
}

#[derive(Default)]
struct Params {
    file_one: String,
    file_two: String,
    filehead: String,
    nsite: i64,
    numave: i64,
    interval: i64,
    nwfc: i64,
    calctype: i64,
    filetail: Vec<String>,
}

fn resolve(cwd: &Path, name: &str) -> std::path::PathBuf {
    cwd.join(name)
}

fn read_filename(cwd: &Path, namelist_arg: &str, con: &mut Console) -> Result<Params, Error> {
    let mut p = Params::default();
    let mut modpara = String::new();
    let mut calcmod = String::new();
    let mut outputdir = String::from("output");
    let mut lanczos_max: i64 = 0;
    let mut idx_start: i64 = 0;
    con.blank()?;
    con.list(|r| {
        r.str("#####  Read HPhi/mVMC Input Files  #####");
    })?;
    con.blank()?;
    //
    let mut rec = Records::open(cwd, namelist_arg, "NameList file")?;
    while let Some(key) = rec.peek_key() {
        match lower(&key).as_str() {
            "onebodyg" => p.file_one = rec.read_path()?,
            "twobodyg" => p.file_two = rec.read_path()?,
            "modpara" => modpara = rec.read_path()?,
            "calcmod" => calcmod = rec.read_path()?,
            _ => {
                rec.read(1)?;
            }
        }
    }
    con.list(|r| {
        r.str("  Read from ").str(namelist_arg);
    })?;
    con.list(|r| {
        r.str("    OneBodyG file : ").str(&p.file_one);
    })?;
    con.list(|r| {
        r.str("    TwoBodyG file : ").str(&p.file_two);
    })?;
    con.list(|r| {
        r.str("    ModPara file : ").str(&modpara);
    })?;
    con.list(|r| {
        r.str("    CalcMod file : ").str(&calcmod);
    })?;
    //
    let mut rec = Records::open(cwd, &modpara, "ModPara file")?;
    while let Some(key) = rec.peek_key() {
        let name = rec.name().to_string();
        match lower(&key).as_str() {
            "nsite" => p.nsite = parse_int(&rec.read(2)?[1], &name)?,
            "cdatafilehead" => p.filehead = rec.read_path()?.trim_start_matches(' ').to_owned(),
            "outputdir" => outputdir = rec.read_path()?,
            "numave" => p.numave = parse_int(&rec.read(2)?[1], &name)?,
            "lanczos_max" => lanczos_max = parse_int(&rec.read(2)?[1], &name)?,
            "expecinterval" => p.interval = parse_int(&rec.read(2)?[1], &name)?,
            "exct" => p.nwfc = parse_int(&rec.read(2)?[1], &name)?,
            "ndataidxstart" => idx_start = parse_int(&rec.read(2)?[1], &name)?,
            "ndataqtysmp" => p.numave = parse_int(&rec.read(2)?[1], &name)?,
            _ => {
                rec.read(1)?;
            }
        }
    }
    con.list(|r| {
        r.str("  Read from ").str(&modpara);
    })?;
    con.list(|r| {
        r.str("    FileHead : ").str(&p.filehead);
    })?;
    con.list(|r| {
        r.str("    OutputDir : ").str(&outputdir);
    })?;
    con.list(|r| {
        r.str("    Number of site : ").int(p.nsite);
    })?;
    p.filehead = format!("{outputdir}/{}", p.filehead);
    //
    if calcmod.is_empty() {
        p.calctype = 4;
    } else {
        let mut rec = Records::open(cwd, &calcmod, "CalcMod file")?;
        while let Some(key) = rec.peek_key() {
            let name = rec.name().to_string();
            if lower(&key) == "calctype" {
                p.calctype = parse_int(&rec.read(2)?[1], &name)?;
            } else {
                rec.read(1)?;
            }
        }
        con.list(|r| {
            r.str("  Read from ").str(&calcmod);
        })?;
        con.list(|r| {
            r.str("    CalcType : ").int(p.calctype);
        })?;
    }
    //
    match p.calctype {
        0 => {
            p.nwfc = 1;
            p.filetail = vec![".dat".to_string()];
            con.list(|r| {
                r.str("    Method : Lanczos");
            })?;
        }
        1 => {
            if p.interval == 0 {
                return Err(Error::Other("ExpecInterval is zero for TPQ".to_string()));
            }
            p.nwfc = p.numave * (1 + (lanczos_max - 1) / p.interval);
            for istep in 0..lanczos_max {
                for irun in 0..p.numave {
                    if istep % p.interval == 0 {
                        p.filetail.push(format!("_set{irun}step{istep}.dat"));
                    }
                }
            }
            con.list(|r| {
                r.str("    Method : TPQ");
            })?;
            con.list(|r| {
                r.str("    Number of Run : ").int(p.numave);
            })?;
            con.list(|r| {
                r.str("    Maximum Iteration : ").int(lanczos_max);
            })?;
            con.list(|r| {
                r.str("    Expectation Interval : ").int(p.interval);
            })?;
        }
        2 => {
            let filename = format!("{outputdir}/CHECK_Memory.dat");
            p.nwfc =
                Records::open(cwd, &filename, "CHECK_Memory.dat file")?.fulldiag_dimension()?;
            for iwfc in 0..p.nwfc {
                p.filetail.push(format!("_eigen{iwfc}.dat"));
            }
            con.list(|r| {
                r.str("    Method : Full Diagonalization");
            })?;
        }
        3 => {
            for iwfc in 0..p.nwfc {
                p.filetail.push(format!("_eigen{iwfc}.dat"));
            }
            con.list(|r| {
                r.str("    Method : LOBCG");
            })?;
        }
        _ => {
            p.nwfc = p.numave;
            for iwfc in 1..=p.nwfc {
                p.filetail
                    .push(format!("_{}.dat", fmt_i_min(3, 3, iwfc - 1 + idx_start)));
            }
            con.list(|r| {
                r.str("    Method : mVMC");
            })?;
            con.list(|r| {
                r.str("    Start Index : ").int(idx_start);
            })?;
        }
    }
    con.list(|r| {
        r.str("    Number of States : ").int(p.nwfc);
    })?;
    Ok(p)
}

struct Geometry {
    recipr: [[f64; 3]; 3],
    nr: usize,
    norb: usize,
    rindx: Vec<usize>,
    orb: Vec<usize>,
    nreq: Vec<usize>,
    irv: Vec<Vec<[i64; 3]>>,
    phase: Vec<Vec<f64>>,
    nnode: usize,
    nk_line: usize,
    knode: Vec<[f64; 3]>,
    kname: Vec<String>,
    nkg: [i64; 3],
}

fn reciprocal(engine: &mut CpuEngine, direct: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Error> {
    // B = (Aᵀ)⁻¹. Both matrices store contiguous lattice vectors [vector][component].
    let error = || Error::Other("singular lattice vectors in geometry file".to_string());
    let view = TypedTensorView::from_col_major(&[3, 3], direct.as_flattened())
        .and_then(|a| a.transpose_view([1, 0]))
        .map_err(|e| Error::Other(e.to_string()))?;
    let inverse = view.inv(engine).map_err(|_| error())?;
    let data = inverse
        .host_data()
        .map_err(|e| Error::Other(e.to_string()))?;
    if !data.iter().all(|x| x.is_finite()) {
        return Err(error());
    }
    Ok(std::array::from_fn(|j| {
        std::array::from_fn(|i| data[i + 3 * j])
    }))
}

fn read_geometry(
    engine: &mut CpuEngine,
    cwd: &Path,
    geometry_arg: &str,
    nsite: i64,
    con: &mut Console,
) -> Result<Geometry, Error> {
    con.blank()?;
    con.list(|r| {
        r.str("#####  Read Geometry Input File  #####");
    })?;
    con.blank()?;
    con.list(|r| {
        r.str("  Read from ").str(geometry_arg);
    })?;
    let mut rec = Records::open(cwd, geometry_arg, "Geometry file")?;
    let name = rec.name().to_string();
    let reals = |rec: &mut Records, n: usize| -> Result<Vec<f64>, Error> {
        rec.read(n)?.iter().map(|t| parse_real(t, &name)).collect()
    };
    let ints = |rec: &mut Records, n: usize| -> Result<Vec<i64>, Error> {
        rec.read(n)?.iter().map(|t| parse_int(t, &name)).collect()
    };
    // direct[v][c]: component c of lattice vector v (Fortran direct(1:3, v)).
    let mut direct = [[0.0f64; 3]; 3];
    for column in &mut direct {
        column.copy_from_slice(&reals(&mut rec, 3)?);
    }
    con.list(|r| {
        r.str("    Direct LATTICE VECTOR :");
    })?;
    for column in &direct {
        con.line(&format!(
            "    {}{}{}",
            fmt_f(15, 10, column[0]),
            fmt_f(15, 10, column[1]),
            fmt_f(15, 10, column[2])
        ))?;
    }
    let phase_deg = reals(&mut rec, 3)?;
    con.list(|r| {
        r.str("    Boundary phase[degree] : ");
    })?;
    con.line(&format!(
        "    {}{}{}",
        fmt_f(15, 10, phase_deg[0]),
        fmt_f(15, 10, phase_deg[1]),
        fmt_f(15, 10, phase_deg[2])
    ))?;
    let mut phase0 = [0.0f64; 3];
    for c in 0..3 {
        phase0[c] = phase_deg[c] * std::f64::consts::PI / 180.0;
    }
    // boxm[v][c]: component c of supercell vector v (Fortran box(1:3, v)).
    let mut boxm = [[0i64; 3]; 3];
    for column in &mut boxm {
        column.copy_from_slice(&ints(&mut rec, 3)?);
    }
    con.list(|r| {
        r.str("    Supercell Index :");
    })?;
    for column in &boxm {
        con.line(&format!(
            "{}{}{}",
            fmt_i(8, column[0]),
            fmt_i(8, column[1]),
            fmt_i(8, column[2])
        ))?;
    }
    // R-vector and orbital index.
    let nsite_u =
        usize::try_from(nsite).map_err(|_| Error::Other("negative number of sites".to_string()))?;
    let mut irv1: Vec<[i64; 3]> = Vec::new();
    let mut orb = vec![0usize; nsite_u];
    let mut rindx = vec![0usize; nsite_u];
    for isite in 0..nsite_u {
        let v = ints(&mut rec, 4)?;
        let irv0 = [v[0], v[1], v[2]];
        match irv1.iter().position(|r| *r == irv0) {
            Some(ir) => rindx[isite] = ir,
            None => {
                irv1.push(irv0);
                rindx[isite] = irv1.len() - 1;
            }
        }
        orb[isite] = usize::try_from(v[3] + 1)
            .map_err(|_| Error::Other("negative orbital index in geometry file".to_string()))?;
    }
    let nr = irv1.len();
    let norb = orb.iter().copied().max().unwrap_or(0);
    con.list(|r| {
        r.str("    Number of orbitals :").int(norb as i64);
    })?;
    // k-point.
    let nn = ints(&mut rec, 2)?;
    let (nnode, nk_line) = (nn[0], nn[1]);
    if nnode < 1 || nk_line < 0 {
        return Err(Error::Other(
            "invalid k-node counts in geometry file".to_string(),
        ));
    }
    let (nnode, nk_line) = (nnode as usize, nk_line as usize);
    con.list(|r| {
        r.str("    Number of k-node, and k-points along lines :")
            .int(nnode as i64)
            .int(nk_line as i64);
    })?;
    con.list(|r| {
        r.str("      k-node :");
    })?;
    let mut knode = Vec::new();
    let mut kname = Vec::new();
    for _ in 0..nnode {
        let items = rec.read(4)?;
        let k = [
            parse_real(&items[1], &name)?,
            parse_real(&items[2], &name)?,
            parse_real(&items[3], &name)?,
        ];
        con.line(&format!(
            "      {}{}{}{}",
            items[0].trim(),
            fmt_f(10, 5, k[0]),
            fmt_f(10, 5, k[1]),
            fmt_f(10, 5, k[2])
        ))?;
        kname.push(items[0].clone());
        knode.push(k);
    }
    let g = ints(&mut rec, 3)?;
    let nkg = [g[0], g[1], g[2]];
    con.line(&format!(
        "k-grid for momentum distribution :{}{}{}",
        fmt_i(3, nkg[0]),
        fmt_i(3, nkg[1]),
        fmt_i(3, nkg[2])
    ))?;
    let recipr = reciprocal(engine, &direct)?;
    con.list(|r| {
        r.str("    Reciplocal lattice vector :");
    })?;
    for column in &recipr {
        con.line(&format!(
            "    {}{}{}",
            fmt_f(15, 10, column[0]),
            fmt_f(15, 10, column[1]),
            fmt_f(15, 10, column[2])
        ))?;
    }
    // Move each R-vector to the nearest images (periodic boundary conditions).
    con.list(|r| {
        r.str("    Number of R-vector :").int(nr as i64);
    })?;
    let mut nreq = vec![0usize; nr];
    let mut irv: Vec<Vec<[i64; 3]>> = vec![Vec::new(); nr];
    let mut phase: Vec<Vec<f64>> = vec![Vec::new(); nr];
    for ir in 0..nr {
        let mut lenrv0 = 1.0e10f64;
        for i1 in -2i64..=2 {
            for i2 in -2i64..=2 {
                for i3 in -2i64..=2 {
                    let ii = [i1, i2, i3];
                    let mut irv0 = [0i64; 3];
                    for c in 0..3 {
                        irv0[c] = irv1[ir][c]
                            + (boxm[0][c] * ii[0] + boxm[1][c] * ii[1] + boxm[2][c] * ii[2]);
                    }
                    let mut rrv = [0.0f64; 3];
                    for c in 0..3 {
                        rrv[c] = direct[0][c] * irv0[0] as f64
                            + direct[1][c] * irv0[1] as f64
                            + direct[2][c] * irv0[2] as f64;
                    }
                    let lenrv = (rrv[0] * rrv[0] + rrv[1] * rrv[1] + rrv[2] * rrv[2]).sqrt();
                    if lenrv < lenrv0 - 1.0e-6 {
                        lenrv0 = lenrv;
                        nreq[ir] = 1;
                        irv[ir].clear();
                        phase[ir].clear();
                    } else if (lenrv - lenrv0).abs() < 1.0e-6 {
                        nreq[ir] += 1;
                    } else {
                        continue;
                    }
                    irv[ir].push(irv0);
                    phase[ir].push(
                        i1 as f64 * phase0[0] + i2 as f64 * phase0[1] + i3 as f64 * phase0[2],
                    );
                }
            }
        }
        let mut text = String::new();
        for ireq in 0..nreq[ir] {
            let v = irv[ir][ireq];
            text.push_str(&format!(
                "{}{}{}{}, ",
                fmt_i(5, v[0]),
                fmt_i(5, v[1]),
                fmt_i(5, v[2]),
                fmt_f(7, 2, phase[ir][ireq])
            ));
        }
        con.line(&text)?;
    }
    Ok(Geometry {
        recipr,
        nr,
        norb,
        rindx,
        orb,
        nreq,
        irv,
        phase,
        nnode,
        nk_line,
        knode,
        kname,
        nkg,
    })
}

fn set_kpoints(g: &Geometry, con: &mut Console) -> Result<(Vec<[f64; 3]>, usize), Error> {
    let nkgp = g.nkg[0] * g.nkg[1] * g.nkg[2];
    let nk = (g.nk_line * (g.nnode - 1) + 1) as i64 + nkgp;
    con.list(|r| {
        r.str("     Number of k : ").int(nk);
    })?;
    let mut kvec = Vec::new();
    kvec.push(g.knode[0]);
    for inode in 0..g.nnode - 1 {
        for ik in 1..=g.nk_line {
            let xx = ik as f64 / g.nk_line as f64;
            let mut k = [0.0f64; 3];
            for c in 0..3 {
                k[c] = (1.0 - xx) * g.knode[inode][c] + xx * g.knode[inode + 1][c];
            }
            kvec.push(k);
        }
    }
    let ikk = kvec.len();
    for i1 in 1..=g.nkg[0] {
        for i2 in 1..=g.nkg[1] {
            for i3 in 1..=g.nkg[2] {
                kvec.push([
                    (i1 - 1) as f64 / g.nkg[0] as f64,
                    (i2 - 1) as f64 / g.nkg[1] as f64,
                    (i3 - 1) as f64 / g.nkg[2] as f64,
                ]);
            }
        }
    }
    Ok((kvec, ikk))
}

/// `indx(ir, kind, orbL, orbR)` flattened; kind in 0..8. Values are 1-based
/// positions in the correlation files, 0 meaning "not present".
struct Indx {
    nr: usize,
    norb: usize,
    data: Vec<usize>,
}

impl Indx {
    fn at(&self, ir: usize, kind: usize, l: usize, r: usize) -> usize {
        self.data[ir + self.nr * (kind + 8 * (l + self.norb * r))]
    }
    fn set(&mut self, ir: usize, kind: usize, l: usize, r: usize, v: usize) {
        self.data[ir + self.nr * (kind + 8 * (l + self.norb * r))] = v;
    }
    fn count(&self, kinds: std::ops::Range<usize>) -> usize {
        let mut n = 0;
        for r in 0..self.norb {
            for l in 0..self.norb {
                for k in kinds.clone() {
                    for ir in 0..self.nr {
                        if self.at(ir, k, l, r) != 0 {
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }
}

fn read_corrindx(
    cwd: &Path,
    p: &Params,
    g: &Geometry,
    con: &mut Console,
) -> Result<(Indx, usize, usize), Error> {
    con.blank()?;
    con.list(|r| {
        r.str("#####  Read Correlation Index File  #####");
    })?;
    con.blank()?;
    let nr = g.nr;
    let mut indx = Indx {
        nr,
        norb: g.norb,
        data: vec![0; nr * 8 * g.norb * g.norb],
    };
    let site = |v: i64, what: &str| -> Result<usize, Error> {
        let i = v + 1;
        if i >= 1 && (i as usize) <= g.rindx.len() {
            Ok(i as usize - 1)
        } else {
            Err(Error::Other(format!(
                "site index {v} out of range in {what}"
            )))
        }
    };
    let not_r0 = |s: usize| g.irv[g.rindx[s]][0] != [0, 0, 0];
    //
    let mut rec = Records::open(cwd, &p.file_one, "OneBodyG file")?;
    con.list(|r| {
        r.str("  Read from ").str(&p.file_one);
    })?;
    let name = rec.name().to_string();
    rec.read(1)?;
    let ncor1 = parse_int(&rec.read(2)?[1], &name)?;
    for _ in 0..3 {
        rec.read(1)?;
    }
    con.list(|r| {
        r.str("    Number of Correlation Function (One body) : ")
            .int(ncor1);
    })?;
    for icor in 1..=ncor1 {
        let mut t = [0i64; 4];
        for (i, tok) in rec.read(4)?.iter().enumerate() {
            t[i] = parse_int(tok, &name)?;
        }
        let s1 = site(t[0], &name)?;
        if not_r0(s1) {
            con.line(&format!(
                "       REMARK : The left operator at # {icor} is not at R=0."
            ))?;
            continue;
        }
        let s3 = site(t[2], &name)?;
        if t[1] == 0 && t[3] == 0 {
            indx.set(g.rindx[s3], 0, g.orb[s1] - 1, g.orb[s3] - 1, icor as usize);
        } else if t[1] == 1 && t[3] == 1 {
            indx.set(g.rindx[s3], 1, g.orb[s1] - 1, g.orb[s3] - 1, icor as usize);
        }
    }
    con.list(|r| {
        r.str("    Number of Up-Up Index : ")
            .int(indx.count(0..1) as i64);
    })?;
    con.list(|r| {
        r.str("    Number of Down-Down Index : ")
            .int(indx.count(1..2) as i64);
    })?;
    //
    let mut rec = Records::open(cwd, &p.file_two, "TwoBodyG file")?;
    con.list(|r| {
        r.str("  Read from ").str(&p.file_two);
    })?;
    let name = rec.name().to_string();
    rec.read(1)?;
    let ncor2 = parse_int(&rec.read(2)?[1], &name)?;
    for _ in 0..3 {
        rec.read(1)?;
    }
    con.list(|r| {
        r.str("    Number of Correlation Function (Two body) : ")
            .int(ncor2);
    })?;
    for icor in 1..=ncor2 {
        let mut t = [0i64; 8];
        for (i, tok) in rec.read(8)?.iter().enumerate() {
            t[i] = parse_int(tok, &name)?;
        }
        let ic = icor as usize;
        let s1 = site(t[0], &name)?;
        let s5 = site(t[4], &name)?;
        let remark = |con: &mut Console| -> Result<(), Error> {
            con.line(&format!(
                "       REMARK : The left operator at # {icor} is not at R=0."
            ))
        };
        if t[0] == t[2] && t[4] == t[6] {
            if not_r0(s1) {
                remark(con)?;
                continue;
            }
            let (l, r) = (g.orb[s1] - 1, g.orb[s5] - 1);
            let ir = g.rindx[s5];
            if t[1] == 0 && t[3] == 0 {
                if t[5] == 0 && t[7] == 0 {
                    indx.set(ir, 2, l, r, ic);
                } else if t[5] == 1 && t[7] == 1 {
                    indx.set(ir, 3, l, r, ic);
                }
            } else if t[1] == 1 && t[3] == 1 {
                if t[5] == 0 && t[7] == 0 {
                    indx.set(ir, 4, l, r, ic);
                } else if t[5] == 1 && t[7] == 1 {
                    indx.set(ir, 5, l, r, ic);
                }
            } else if p.calctype != 4 {
                if (t[1] == 0 && t[3] == 1) && (t[5] == 1 && t[7] == 0) {
                    indx.set(ir, 6, l, r, ic);
                } else if (t[1] == 1 && t[3] == 0) && (t[5] == 0 && t[7] == 1) {
                    indx.set(ir, 7, l, r, ic);
                }
            }
        }
        if p.calctype == 4 && (t[0] == t[6] && t[2] == t[4]) {
            if not_r0(s1) {
                remark(con)?;
                continue;
            }
            let (l, r) = (g.orb[s1] - 1, g.orb[s5] - 1);
            let ir = g.rindx[s5];
            if (t[1] == 0 && t[3] == 0) && (t[5] == 1 && t[7] == 1) {
                indx.set(ir, 6, l, r, ic);
            } else if (t[1] == 1 && t[3] == 1) && (t[5] == 0 && t[7] == 0) {
                indx.set(ir, 7, l, r, ic);
            }
        }
    }
    //
    if indx.count(2..8) != nr * 6 * g.norb * g.norb {
        con.list(|r| {
            r.str("ERROR! The following correlation function is missed:");
        })?;
        con.list(|r| {
            r.str("R,   kind,   orb1,   orb2");
        })?;
        let labels = [
            " Up-Up-Up-Up         ",
            " Up-Up-Down-Down     ",
            " Down-Down-Up-Up     ",
            " Down-Down-Down-Down ",
            " Up-Down-Down-Up     ",
            " Down-Up-Up-Down     ",
        ];
        for icor in 2..8 {
            for ir in 0..nr {
                for iorb in 0..g.norb {
                    for jorb in 0..g.norb {
                        if indx.at(ir, icor, iorb, jorb) == 0 {
                            con.line(&format!(
                                "{}{}{}  {}",
                                ir + 1,
                                labels[icor - 2],
                                iorb + 1,
                                jorb + 1
                            ))?;
                        }
                    }
                }
            }
        }
        return Err(Error::MissingIndices);
    }
    for (label, kind) in [
        ("    Number of UpUpUpUp         Index : ", 2),
        ("    Number of UpUpDownDown     Index : ", 3),
        ("    Number of DownDownUpUp     Index : ", 4),
        ("    Number of DownDownDownDown Index : ", 5),
        ("    Number of Plus-Minus       Index : ", 6),
        ("    Number of Minus-Plus       Index : ", 7),
    ] {
        con.list(|r| {
            r.str(label).int(indx.count(kind..kind + 1) as i64);
        })?;
    }
    Ok((indx, ncor1 as usize, ncor2 as usize))
}

struct Cor {
    nr: usize,
    norb: usize,
    data: Vec<C>,
}

impl Cor {
    fn idx(&self, ir: usize, k: usize, jo: usize, io: usize, w: usize) -> usize {
        ir + self.nr * (k + 6 * (jo + self.norb * (io + self.norb * w)))
    }
}

fn read_corrfile(
    cwd: &Path,
    p: &Params,
    g: &Geometry,
    indx: &Indx,
    ncor1: usize,
    ncor2: usize,
) -> Result<Cor, Error> {
    let nr = g.nr;
    let norb = g.norb;
    let nwfc = p.filetail.len();
    let mut cor = Cor {
        nr,
        norb,
        data: vec![C::ZERO; nr * 6 * norb * norb * nwfc],
    };
    let mut cor0 = vec![C::ZERO; ncor1.max(ncor2) + 1];
    let ir0 = (0..nr)
        .find(|&ir| g.irv[ir][0] == [0, 0, 0])
        .ok_or_else(|| Error::Other("no R=0 vector among the sites".to_string()))?;
    for iwfc in 0..nwfc {
        // One-body correlation function.
        let filename = format!("{}_cisajs{}", p.filehead, p.filetail[iwfc]);
        let mut rec = Records::open(cwd, &filename, "one-body correlation file")?;
        let name = rec.name().to_string();
        for icor in 1..=ncor1 {
            let t = rec.read(6)?;
            for tok in &t[..4] {
                parse_int(tok, &name)?;
            }
            cor0[icor] = C::new(parse_real(&t[4], &name)?, parse_real(&t[5], &name)?);
        }
        for iorb in 0..norb {
            for jorb in 0..norb {
                for ir in 0..nr {
                    for k in 0..2 {
                        let i = cor.idx(ir, k, jorb, iorb, iwfc);
                        cor.data[i] = cor0[indx.at(ir, k, jorb, iorb)];
                    }
                }
            }
        }
        // Two-body correlation function.
        let filename = format!("{}_cisajscktalt{}", p.filehead, p.filetail[iwfc]);
        let mut rec = Records::open(cwd, &filename, "two-body correlation file")?;
        let name = rec.name().to_string();
        for icor in 1..=ncor2 {
            let t = rec.read(10)?;
            for tok in &t[..8] {
                parse_int(tok, &name)?;
            }
            cor0[icor] = C::new(parse_real(&t[8], &name)?, parse_real(&t[9], &name)?);
        }
        for iorb in 0..norb {
            for jorb in 0..norb {
                for ir in 0..nr {
                    let c3 = cor0[indx.at(ir, 2, jorb, iorb)]
                        .add(cor0[indx.at(ir, 3, jorb, iorb)])
                        .add(cor0[indx.at(ir, 4, jorb, iorb)])
                        .add(cor0[indx.at(ir, 5, jorb, iorb)]);
                    let sum_i = cor.data[cor.idx(ir0, 0, iorb, iorb, iwfc)]
                        .add(cor.data[cor.idx(ir0, 1, iorb, iorb, iwfc)]);
                    let sum_j = cor.data[cor.idx(ir0, 0, jorb, jorb, iwfc)]
                        .add(cor.data[cor.idx(ir0, 1, jorb, jorb, iwfc)]);
                    let i3 = cor.idx(ir, 2, jorb, iorb, iwfc);
                    cor.data[i3] = c3.sub(sum_i.mul(sum_j));
                    let c4 = cor0[indx.at(ir, 2, jorb, iorb)]
                        .sub(cor0[indx.at(ir, 3, jorb, iorb)])
                        .sub(cor0[indx.at(ir, 4, jorb, iorb)])
                        .add(cor0[indx.at(ir, 5, jorb, iorb)]);
                    let i4 = cor.idx(ir, 3, jorb, iorb, iwfc);
                    cor.data[i4] = c4.scale(0.25);
                    for k in 0..2 {
                        let i = cor.idx(ir, 4 + k, jorb, iorb, iwfc);
                        cor.data[i] = cor0[indx.at(ir, 6 + k, jorb, iorb)];
                    }
                }
            }
        }
        // For mVMC:
        //   Ciu+ Cid Cjd+ Cju = delta_{ij} Ciu+ Ciu - Ciu+ Cju Cjd+ Cid
        //   Cid+ Ciu Cju+ Cjd = delta_{ij} Cid+ Cid - Cid+ Cjd Cju+ Ciu
        if p.calctype == 4 {
            for iorb in 0..norb {
                for jorb in 0..norb {
                    for ir in 0..nr {
                        for k in 4..6 {
                            let i = cor.idx(ir, k, jorb, iorb, iwfc);
                            cor.data[i] = cor.data[i].neg();
                        }
                    }
                }
            }
            for iorb in 0..norb {
                for k in 0..2 {
                    let src = cor.data[cor.idx(ir0, k, iorb, iorb, iwfc)];
                    let i = cor.idx(ir0, 4 + k, iorb, iorb, iwfc);
                    cor.data[i] = cor.data[i].add(src);
                }
            }
        }
        // S.S = Sz Sz + 0.5 * (S+S- + S-S+)
        for iorb in 0..norb {
            for jorb in 0..norb {
                for ir in 0..nr {
                    let c4 = cor.data[cor.idx(ir, 3, jorb, iorb, iwfc)];
                    let c5 = cor.data[cor.idx(ir, 4, jorb, iorb, iwfc)];
                    let c6 = cor.data[cor.idx(ir, 5, jorb, iorb, iwfc)];
                    let i = cor.idx(ir, 5, jorb, iorb, iwfc);
                    cor.data[i] = c4.add(c5.add(c6).scale(0.5));
                }
            }
        }
    }
    Ok(cor)
}

/// Charged phases include the nearest image's twist. Only the path needs the
/// neutral phases, where the twists cancel in local spin and density operators.
fn fourier_phases(g: &Geometry, kvec: &[[f64; 3]], mut neutral: Option<&mut [C]>) -> Vec<C> {
    let nk = kvec.len();
    let nr = g.nr;
    let tpi = 2.0 * std::f64::consts::PI;
    let mut charged = vec![C::ZERO; nk * nr];
    for ir in 0..nr {
        for ik in 0..nk {
            let mut single = C::ZERO;
            let mut pair = C::ZERO;
            for ireq in 0..g.nreq[ir] {
                let r = g.irv[ir][ireq];
                let dot = kvec[ik][0] * r[0] as f64
                    + kvec[ik][1] * r[1] as f64
                    + kvec[ik][2] * r[2] as f64;
                let theta = -tpi * dot;
                let twisted = theta + g.phase[ir][ireq];
                single = single.add(C::new(twisted.cos(), twisted.sin()));
                if neutral.is_some() {
                    pair = pair.add(C::new(theta.cos(), theta.sin()));
                }
            }
            charged[ik + nk * ir] = single.unscale(g.nreq[ir] as f64);
            if let Some(neutral) = &mut neutral {
                neutral[ik + nk * ir] = pair.unscale(g.nreq[ir] as f64);
            }
        }
    }
    charged
}

/// The path keeps every orbital pair. FermiSurfer reads only the two
/// charged channels with equal orbital indices.
fn fourier_cor(
    engine: &mut CpuEngine,
    g: &Geometry,
    kvec: &[[f64; 3]],
    npath: usize,
    nwfc: usize,
    cor: &Cor,
) -> tenferro_tensor::Result<FourierGrid> {
    let (path_k, grid_k) = kvec.split_at(npath);
    let ngrid = grid_k.len();
    let (nr, norb) = (g.nr, g.norb);
    let groups = norb * norb * nwfc;
    let mut path = vec![C::ZERO; npath * 6 * groups];
    let contract = DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [0].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let mut transform =
        |phases: &[C], input: TypedTensorView<'_, C>, out: TypedTensorViewMut<'_, C>| {
            let phase = TypedTensorView::from_col_major(&[out.shape()[0], nr], phases)?;
            engine.dot_general_read_into(
                phase.into_tensor_read()?,
                input.into_tensor_read()?,
                &contract,
                TensorWrite::from_view(TensorViewMut::C64(out)),
            )
        };
    if npath != 0 && groups != 0 {
        let mut neutral = vec![C::ZERO; npath * nr];
        let charged = fourier_phases(g, path_k, Some(&mut neutral));
        for (first, count, phases) in [(0, 2, charged), (2, 4, neutral)] {
            let input = TypedTensorView::from_slice(
                [nr, count, groups],
                [1, nr as isize, (6 * nr) as isize],
                (first * nr) as isize,
                &cor.data,
            )?;
            let out = TypedTensorViewMut::from_slice(
                [npath, count, groups],
                [1, npath as isize, (6 * npath) as isize],
                (first * npath) as isize,
                &mut path,
            )?;
            transform(&phases, input, out)?;
        }
        // Normalize neutral channels after the sum, scaling each lane independently.
        // A complex alpha can mix nonfinite lanes and scale_read_into needs disjoint buffers.
        let scale = 1.0 / nr as f64;
        for group in path.chunks_exact_mut(6 * npath) {
            for value in &mut group[2 * npath..] {
                *value *= scale;
            }
        }
    }
    let mut diagonal = vec![C::ZERO; ngrid * 2 * norb * nwfc];
    if ngrid != 0 && groups != 0 {
        let charged = fourier_phases(g, grid_k, None);
        // In cor(r, channel, j, i, w) a diagonal step advances j and i together.
        let input = TypedTensorView::from_slice(
            [nr, 2, norb, nwfc],
            [
                1,
                nr as isize,
                (6 * nr * (1 + norb)) as isize,
                (6 * nr * norb * norb) as isize,
            ],
            0,
            &cor.data,
        )?;
        let out = TypedTensorViewMut::from_col_major(&[ngrid, 2, norb, nwfc], &mut diagonal)?;
        transform(&charged, input, out)?;
    }
    Ok(FourierGrid {
        path,
        diagonal,
        npath,
        ngrid,
        norb,
    })
}

fn write_file(path: &Path, text: &str) -> Result<(), Error> {
    fs::write(path, text).map_err(|e| Error::Io(format!("cannot write '{}': {e}", path.display())))
}

struct FourierGrid {
    /// Column-major `[path point, 6, j, i, wave function]`.
    path: Vec<C>,
    /// Column-major `[grid point, 2, orbital, wave function]`.
    diagonal: Vec<C>,
    npath: usize,
    ngrid: usize,
    norb: usize,
}

impl FourierGrid {
    fn path_stride(&self) -> usize {
        self.npath * 6 * self.norb * self.norb
    }

    fn momentum_distribution(&self, ik: usize, orbital: usize, w: usize) -> f64 {
        let up = ik + self.ngrid * 2 * (orbital + self.norb * w);
        self.diagonal[up].re + self.diagonal[up + self.ngrid].re
    }

    fn statistics(
        &self,
        engine: &mut CpuEngine,
        samples: std::ops::Range<usize>,
    ) -> Result<(Vec<C>, Vec<C>), Error> {
        let stride = self.path_stride();
        let count = samples.len();
        let step = &self.path[samples.start * stride..samples.end * stride];
        let failure = |e| Error::Other(format!("Ensemble reduction failed: {e}"));
        let path = TypedTensorView::from_col_major(&[stride, count], step).map_err(failure)?;
        let sums = engine
            .reduce_sum_read(path.into_tensor_read().map_err(failure)?, &[1])
            .map_err(failure)?;
        let (_, mut ave) = sums
            .into_vec_col_major::<C>()
            .map_err(|e| Error::Other(format!("Ensemble output failed: {e}")))?;
        let mut err = vec![C::ZERO; ave.len()];
        if count == 1 || stride == 0 {
            return Ok((ave, err));
        }
        for value in &mut ave {
            *value = value.unscale(count as f64);
        }

        // The Fortran standard errors accumulate real and imaginary
        // deviations separately in sample order. A complex square mixes them.
        for sample in step.chunks_exact(stride) {
            for i in 0..stride {
                let d = sample[i] - ave[i];
                err[i] += C::new(d.re * d.re, d.im * d.im);
            }
        }
        let denom = ((count * (count - 1)) as f64).sqrt();
        for e in &mut err {
            *e = C::new(e.re.sqrt(), e.im.sqrt()).unscale(denom);
        }
        Ok((ave, err))
    }
}

fn output_cor(
    engine: &mut CpuEngine,
    cwd: &Path,
    p: &Params,
    g: &Geometry,
    grid: &FourierGrid,
    con: &mut Console,
) -> Result<(), Error> {
    let ikk = grid.npath;
    let norb = grid.norb;
    let nwfc = p.filetail.len();
    let nnode = g.nnode;
    // x-position for plotting the band.
    let mut xk = vec![0.0f64; ikk];
    let mut xk_label = vec![0.0f64; nnode];
    let mut pos = 0usize;
    for inode in 0..nnode - 1 {
        let mut dk = [0.0f64; 3];
        for c in 0..3 {
            dk[c] = g.knode[inode + 1][c] - g.knode[inode][c];
        }
        let mut dk_cart = [0.0f64; 3];
        for i in 0..3 {
            dk_cart[i] = g.recipr[0][i] * dk[0] + g.recipr[1][i] * dk[1] + g.recipr[2][i] * dk[2];
        }
        let klength = (dk_cart[0] * dk_cart[0] + dk_cart[1] * dk_cart[1] + dk_cart[2] * dk_cart[2])
            .sqrt()
            / g.nk_line as f64;
        xk_label[inode] = xk[pos];
        for _ in 0..g.nk_line {
            xk[pos + 1] = xk[pos] + klength;
            pos += 1;
        }
    }
    xk_label[nnode - 1] = xk[pos];
    let flat = |ik: usize, k: usize, jo: usize, io: usize| ik + ikk * (k + 6 * (jo + norb * io));
    con.blank()?;
    con.list(|r| {
        r.str("#####  Output Files  #####");
    })?;
    con.blank()?;
    con.list(|r| {
        r.str("  Correlation in k-space : ")
            .str(&format!("{}_corr", p.filehead))
            .str("*.dat");
    })?;
    if p.calctype == 1 || p.calctype == 4 {
        // TPQ/mVMC: average and standard error over `numave` samples.
        if p.numave <= 0 {
            return Err(Error::Other(
                "number of samples must be positive".to_string(),
            ));
        }
        let numave = p.numave as usize;
        for istep in 1..=nwfc / numave {
            let iwfc1 = numave * (istep - 1);
            let iwfc2 = numave * istep;
            let (ave, err) = grid.statistics(engine, iwfc1..iwfc2)?;
            let filename = if p.calctype == 1 {
                format!(
                    "{}_corr_step{}.dat",
                    p.filehead,
                    p.interval * (istep as i64 - 1)
                )
            } else {
                format!("{}_corr.dat", p.filehead)
            };
            let mut text = String::from(" # k-length[1]\n");
            let mut ii = 1i64;
            for iorb in 1..=norb {
                for jorb in 1..=norb {
                    text.push_str(&format!(
                        "# Orbital{} to Orbital{}\n",
                        fmt_i(3, iorb as i64),
                        fmt_i(3, jorb as i64)
                    ));
                    text.push_str(&format!(
                        "#  UpUp[{},{},{},{}] (Re. Im. Err.) DownDown[{},{},{},{}]\n",
                        fmt_i(4, ii + 1),
                        fmt_i(4, ii + 2),
                        fmt_i(4, ii + 13),
                        fmt_i(4, ii + 14),
                        fmt_i(4, ii + 3),
                        fmt_i(4, ii + 4),
                        fmt_i(4, ii + 15),
                        fmt_i(4, ii + 16)
                    ));
                    text.push_str(&format!(
                        "#  Density[{},{},{},{}] SzSz[{},{},{},{}] S+S-[{},{},{},{}] S.S[{},{},{},{}]\n",
                        fmt_i(4, ii + 5),
                        fmt_i(4, ii + 6),
                        fmt_i(4, ii + 17),
                        fmt_i(4, ii + 18),
                        fmt_i(4, ii + 7),
                        fmt_i(4, ii + 8),
                        fmt_i(4, ii + 19),
                        fmt_i(4, ii + 20),
                        fmt_i(4, ii + 9),
                        fmt_i(4, ii + 10),
                        fmt_i(4, ii + 21),
                        fmt_i(4, ii + 22),
                        fmt_i(4, ii + 11),
                        fmt_i(4, ii + 12),
                        fmt_i(4, ii + 23),
                        fmt_i(4, ii + 24)
                    ));
                    ii += 24;
                }
            }
            for ik in 0..ikk {
                text.push_str(&fmt_e(15, 5, xk[ik]));
                for iorb in 0..norb {
                    for jorb in 0..norb {
                        for k in 0..6 {
                            let v = ave[flat(ik, k, jorb, iorb)];
                            text.push_str(&fmt_e(15, 5, v.re));
                            text.push_str(&fmt_e(15, 5, v.im));
                        }
                        for k in 0..6 {
                            let v = err[flat(ik, k, jorb, iorb)];
                            text.push_str(&fmt_e(15, 5, v.re));
                            text.push_str(&fmt_e(15, 5, v.im));
                        }
                    }
                }
                text.push('\n');
            }
            write_file(&resolve(cwd, &filename), &text)?;
        }
    } else {
        // HPhi.
        for iwfc in 0..nwfc {
            let path = &grid.path[iwfc * grid.path_stride()..];
            let filename = format!("{}_corr{}", p.filehead, p.filetail[iwfc]);
            let mut text = String::from(" # k-length[1]\n");
            let mut ii = 1i64;
            for iorb in 1..=norb {
                for jorb in 1..=norb {
                    text.push_str(&format!(
                        "# Orbital{} to Orbital{}\n",
                        fmt_i(3, iorb as i64),
                        fmt_i(3, jorb as i64)
                    ));
                    text.push_str(&format!(
                        "#  UpUp[{},{}] (Re. Im.) DownDown[{},{}]\n",
                        fmt_i(4, ii + 1),
                        fmt_i(4, ii + 2),
                        fmt_i(4, ii + 3),
                        fmt_i(4, ii + 4)
                    ));
                    text.push_str(&format!(
                        "#  Density[{},{}] SzSz[{},{}] S+S-[{},{}] S.S[{},{}]\n",
                        fmt_i(4, ii + 5),
                        fmt_i(4, ii + 6),
                        fmt_i(4, ii + 7),
                        fmt_i(4, ii + 8),
                        fmt_i(4, ii + 9),
                        fmt_i(4, ii + 10),
                        fmt_i(4, ii + 11),
                        fmt_i(4, ii + 12)
                    ));
                    ii += 12;
                }
            }
            for ik in 0..ikk {
                // WRITE(fo,'(1000e15.5)') xk(ik), cor_k(ik, 1:6, 1:norb, 1:norb, iwfc)
                let mut items: Vec<f64> = vec![xk[ik]];
                for io in 0..norb {
                    for jo in 0..norb {
                        for k in 0..6 {
                            let v = path[flat(ik, k, jo, io)];
                            items.push(v.re);
                            items.push(v.im);
                        }
                    }
                }
                for chunk in items.chunks(1000) {
                    for v in chunk {
                        text.push_str(&fmt_e(15, 5, *v));
                    }
                    text.push('\n');
                }
            }
            write_file(&resolve(cwd, &filename), &text)?;
        }
    }
    // kpath.gp
    let mut gp = String::from("set xtics (");
    for inode in 0..nnode - 1 {
        gp.push_str(&format!(
            "'{}'  {}, ",
            g.kname[inode].trim(),
            fmt_f(10, 5, xk_label[inode])
        ));
    }
    gp.push_str(&format!(
        "'{}' {})\n",
        g.kname[nnode - 1].trim(),
        fmt_f(10, 5, xk_label[nnode - 1])
    ));
    gp.push_str("set ylabel 'Correlation function'\n");
    gp.push_str("set grid xtics lt 1 lc 0\n");
    write_file(&resolve(cwd, "kpath.gp"), &gp)?;
    // FermiSurfer file.
    for iwfc in 0..nwfc {
        let filename = format!("{}_corr{}.frmsf", p.filehead, p.filetail[iwfc]);
        let mut text = String::new();
        let mut rec = ListRecord::new();
        for v in g.nkg {
            rec.int(v);
        }
        text.push_str(&rec.finish());
        text.push('\n');
        let single = |vals: &[f64]| -> String {
            let mut rec = ListRecord::new();
            for v in vals {
                rec.real(RealKind::Single, *v);
            }
            format!("{}\n", rec.finish())
        };
        let mut rec = ListRecord::new();
        rec.int(1);
        text.push_str(&rec.finish());
        text.push('\n');
        let mut rec = ListRecord::new();
        rec.int(norb as i64);
        text.push_str(&rec.finish());
        text.push('\n');
        for column in &g.recipr {
            text.push_str(&single(column));
        }
        for iorb in 0..norb {
            for ik in 0..grid.ngrid {
                let v = grid.momentum_distribution(ik, iorb, iwfc);
                let mut rec = ListRecord::new();
                rec.real(RealKind::Double, v);
                text.push_str(&rec.finish());
                text.push('\n');
            }
        }
        for iorb in 1..=norb {
            for _ in 0..grid.ngrid {
                text.push_str(&single(&[iorb as f64]));
            }
        }
        write_file(&resolve(cwd, &filename), &text)?;
    }
    Ok(())
}

/// Run `greenr2k <namelist> <geometry>` in working directory `cwd`; console output
/// goes to `stdout`.
pub fn run(
    namelist: &str,
    geometry: &str,
    cwd: &Path,
    stdout: &mut dyn Write,
) -> Result<(), Error> {
    let mut con = Console { out: stdout };
    let params = read_filename(cwd, namelist, &mut con)?;
    let mut engine = CpuEngine::serial();
    let geo = read_geometry(&mut engine, cwd, geometry, params.nsite, &mut con)?;
    let (kvec, ikk) = set_kpoints(&geo, &mut con)?;
    let (indx, ncor1, ncor2) = read_corrindx(cwd, &params, &geo, &mut con)?;
    let cor = read_corrfile(cwd, &params, &geo, &indx, ncor1, ncor2)?;
    let grid = fourier_cor(&mut engine, &geo, &kvec, ikk, params.filetail.len(), &cor)
        .map_err(|e| Error::Other(format!("Fourier contraction failed: {e}")))?;
    output_cor(&mut engine, cwd, &params, &geo, &grid, &mut con)?;
    con.blank()?;
    con.list(|r| {
        r.str("#####  Done  #####");
    })?;
    con.blank()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensemble_statistics_separate_steps_grid_and_components() {
        let mut engine = CpuEngine::serial();
        let center = |i: usize| C::new(5. + i as f64, 3. - i as f64);
        let mut path = vec![C::new(f64::NAN, f64::NAN); 6 * 24 * 2];
        // Two steps, three samples each, 24 channels (two orbitals) and
        // two path points. The first step and the grid must never contribute.
        for w in 3..6 {
            for col in 0..24 {
                for ik in 0..2 {
                    path[(w * 24 + col) * 2 + ik] =
                        center(col * 2 + ik) + C::new(3., -7.) * (w as f64 - 4.);
                }
            }
        }
        let grid = FourierGrid {
            path,
            diagonal: vec![C::new(f64::NAN, f64::NAN); 6 * 2 * 2 * 3],
            npath: 2,
            ngrid: 3,
            norb: 2,
        };
        for (samples, expected_err) in [(3..6, C::new(3., 7.) / 3_f64.sqrt()), (4..5, C::ZERO)] {
            let (means, errors) = grid.statistics(&mut engine, samples).unwrap();
            assert_eq!((means.len(), errors.len()), (48, 48));
            for i in 0..48 {
                // Integer sums are exact here. Allow rounding in division,
                // the square roots and the equivalent denominator.
                assert!((means[i] - center(i)).norm() <= 4. * f64::EPSILON * center(i).norm());
                assert!(
                    (errors[i] - expected_err).norm()
                        <= 8. * f64::EPSILON * expected_err.norm().max(1.)
                );
            }
        }
    }

    #[test]
    fn honeycomb_reciprocal_vectors_are_contiguous_columns() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/greenr2k/honeycomb_mvmc/inputs");
        let mut engine = CpuEngine::serial();
        let mut con = Console {
            out: &mut Vec::new(),
        };
        let geometry = read_geometry(&mut engine, &dir, "geometry.dat", 8, &mut con).unwrap();
        // Dual to (1,0,0), (1/2,√3/2,0), (0,0,1). The off-diagonal
        // component distinguishes a stored column from a strided vector.
        let y = 1. / 3_f64.sqrt();
        let expected = [1., -y, 0., 0., 2. * y, 0., 0., 0., 1.];
        for (&got, want) in geometry.recipr.as_flattened().iter().zip(expected) {
            // Allow the input rounding and a well-conditioned 3×3 solve.
            assert!((got - want).abs() <= 8. * f64::EPSILON);
        }
    }

    #[test]
    fn reciprocal_pivots_and_rejects_degenerate_cells() {
        let mut engine = CpuEngine::serial();
        let a = [[0., 2., 0.], [0., 1., 4.], [3., 0., 0.]];
        let b = reciprocal(&mut engine, &a).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let dot = a[i].iter().zip(b[j]).map(|(x, y)| x * y).sum::<f64>();
                assert!((dot - f64::from(i == j)).abs() <= 8. * f64::EPSILON);
            }
        }
        let e = reciprocal(&mut engine, &[a[0], a[1], a[0]]).unwrap_err();
        assert_eq!(e.to_string(), "singular lattice vectors in geometry file");
    }

    fn twisted_two_cell_input() -> (Geometry, Cor) {
        // Two cells and an imaginary boundary phase. At k=0 and 1/2
        // the second cell contributes +/-i (charged) or +/-1 (neutral).
        let geo = Geometry {
            recipr: [[0.; 3]; 3],
            nr: 2,
            norb: 2,
            rindx: vec![],
            orb: vec![],
            nreq: vec![1; 2],
            irv: vec![vec![[0, 0, 0]], vec![[1, 0, 0]]],
            phase: vec![vec![0.], vec![std::f64::consts::FRAC_PI_2]],
            nnode: 0,
            nk_line: 0,
            knode: vec![],
            kname: vec![],
            nkg: [0; 3],
        };
        let cor = Cor {
            nr: 2,
            norb: 2,
            data: (0..2 * 6 * 2 * 2 * 3)
                .map(|i| C::new(i as f64 + 1., 3. - i as f64))
                .collect(),
        };
        (geo, cor)
    }

    #[test]
    fn fourier_channels_preserve_orbitals_and_wave_functions() {
        let (geo, cor) = twisted_two_cell_input();
        let result = fourier_cor(
            &mut CpuEngine::serial(),
            &geo,
            &[[0.; 3], [0.5, 0., 0.]],
            2,
            3,
            &cor,
        )
        .unwrap();
        assert!(result.diagonal.is_empty());
        assert_eq!(result.path.len(), 2 * 6 * 2 * 2 * 3);
        for (col, &[x, y]) in cor.data.as_chunks::<2>().0.iter().enumerate() {
            for (k, sign) in [1., -1.].into_iter().enumerate() {
                let expected = if col % 6 < 2 {
                    x + sign * C::i() * y
                } else {
                    (x + sign * y) / 2.
                };
                // Phase construction and a length-two complex contraction.
                assert!(
                    (result.path[2 * col + k] - expected).norm()
                        <= 8. * f64::EPSILON * (x.norm() + y.norm())
                );
            }
        }
    }

    #[test]
    fn one_cell_preserves_both_wave_functions_and_each_orbital_diagonal() {
        let (mut geo, _) = twisted_two_cell_input();
        geo.nr = 1;
        geo.norb = 3;
        geo.nreq.truncate(1);
        geo.irv.truncate(1);
        geo.phase.truncate(1);
        let cor = Cor {
            nr: 1,
            norb: 3,
            data: (0..6 * 3 * 3 * 2)
                .map(|i| C::new(0.5 + i as f64, 1. - 2. * i as f64))
                .collect(),
        };
        let grid = fourier_cor(&mut CpuEngine::serial(), &geo, &[[0.; 3]; 2], 1, 2, &cor).unwrap();
        // With one cell at the origin the Fourier phase and normalization are one.
        assert_eq!(grid.path.len(), cor.data.len());
        for (&got, &expected) in grid.path.iter().zip(&cor.data) {
            assert!((got - expected).norm() <= 4. * f64::EPSILON * expected.norm());
        }
        assert_eq!(grid.diagonal.len(), 2 * 3 * 2);
        for (j, &got) in grid.diagonal.iter().enumerate() {
            let (spin, orb, wave) = (j % 2, j / 2 % 3, j / 6);
            let expected = cor.data[cor.idx(0, spin, orb, orb, wave)];
            assert!((got - expected).norm() <= 4. * f64::EPSILON * expected.norm());
        }
    }

    #[test]
    fn fermi_grid_keeps_only_twisted_diagonal_spin_channels() {
        let (geo, cor) = twisted_two_cell_input();
        // At grid k = 1/2, 0, 1/4 the twisted second cell contributes
        // -i, +i, +1. Distinct endpoints catch a reversed or shifted grid.
        let kvec = [[0.; 3], [0.5, 0., 0.], [0.; 3], [0.25, 0., 0.]];
        let grid = fourier_cor(&mut CpuEngine::serial(), &geo, &kvec, 1, 3, &cor).unwrap();
        assert_eq!(grid.path.len(), 6 * 2 * 2 * 3);
        assert_eq!(grid.diagonal.len(), 3 * 2 * 2 * 3);
        for w in 0..3 {
            for orb in 0..2 {
                for (k, phase) in [-C::I, C::I, C::ONE].into_iter().enumerate() {
                    let mut sum = 0.;
                    let mut bound = 0.;
                    for spin in 0..2 {
                        let x = cor.data[cor.idx(0, spin, orb, orb, w)];
                        let y = cor.data[cor.idx(1, spin, orb, orb, w)];
                        let expected = x + phase * y;
                        let index = k + 3 * (spin + 2 * (orb + 2 * w));
                        let atol = 8. * f64::EPSILON * (x.norm() + y.norm());
                        assert!((grid.diagonal[index] - expected).norm() <= atol);
                        sum += expected.re;
                        bound += atol;
                    }
                    assert!((grid.momentum_distribution(k, orb, w) - sum).abs() <= 2. * bound);
                }
            }
        }
    }
}
