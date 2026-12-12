//! Port of mVMC 1.5.0 tool/respack2wan90.py (DCore, University of Tokyo,
//! 2017, GPL-3.0-or-later). Input paths are relative to the RESPACK run.
use std::{
    env, fs,
    io::{self, BufWriter, Write},
    process::ExitCode,
    str::FromStr,
};

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn field<T: FromStr>(row: &mut std::str::SplitWhitespace<'_>) -> io::Result<T> {
    row.next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| invalid("missing or malformed field"))
}

fn real(row: &mut std::str::SplitWhitespace<'_>) -> io::Result<f64> {
    let x: f64 = field(row)?;
    if !x.is_finite() {
        return Err(invalid("nonfinite value"));
    }
    Ok(x)
}

fn read(path: &str) -> io::Result<String> {
    fs::read_to_string(path).map_err(|e| io::Error::new(e.kind(), format!("{path}: {e}")))
}

struct Block {
    translation: [i64; 3],
    values: Vec<[f64; 2]>,
}

fn matrix(input: &str, output: &str) -> io::Result<()> {
    println!("  Convert from \"{input}\" to \"{output}\"");
    let text = read(input)?;
    let mut lines = text.lines();
    for header in lines.by_ref().take(3) {
        println!("    {header}");
    }
    let mut blocks = Vec::new();
    let mut n = 0;
    while let Some(line) = lines.find(|line| !line.trim().is_empty()) {
        let mut r = line.split_whitespace();
        let translation = [field(&mut r)?, field(&mut r)?, field(&mut r)?];
        // A blank separator or EOF ends the block, even with no final newline.
        let rows: Vec<_> = lines
            .by_ref()
            .take_while(|s| !s.trim().is_empty())
            .collect();
        if blocks.is_empty() {
            n = rows.len().isqrt();
        }
        if n == 0 || rows.len() != n * n {
            return Err(invalid("incomplete or inconsistent translation block"));
        }
        let mut entries = vec![None; n * n];
        for line in rows {
            let mut row = line.split_whitespace();
            let i: usize = field(&mut row)?;
            let j: usize = field(&mut row)?;
            if !(1..=n).contains(&i) || !(1..=n).contains(&j) {
                return Err(invalid("orbital index out of range"));
            }
            let value = [real(&mut row)?, real(&mut row)?];
            // Wannier90 stores the first orbital as the fast index.
            if entries[(j - 1) * n + i - 1].replace(value).is_some() {
                return Err(invalid("duplicate orbital pair"));
            }
        }
        blocks.push(Block {
            translation,
            values: entries.into_iter().flatten().collect(),
        });
    }
    let nr = blocks.len();
    if nr == 0 {
        return Err(invalid("no translation blocks"));
    }
    println!("        Number of R :  {nr}\n    Number of bands :  {n}");
    let mut out = BufWriter::new(fs::File::create(output)?);
    writeln!(out, "Converted from RESPACK\n{n}\n{nr}")?;
    for k in 1..=nr {
        write!(out, "    1")?;
        if k % 15 == 0 || k == nr {
            writeln!(out)?;
        }
    }
    for block in blocks {
        let [a, b, c] = block.translation;
        for (index, [re, im]) in block.values.into_iter().enumerate() {
            let (i, j) = (index % n + 1, index / n + 1);
            writeln!(out, "{a:5}{b:5}{c:5}{i:5}{j:5}{re:12.6}{im:12.6}")?;
        }
    }
    out.flush()
}

fn vector(line: &str) -> io::Result<[f64; 3]> {
    let mut row = line.split_whitespace();
    Ok([real(&mut row)?, real(&mut row)?, real(&mut row)?])
}

fn cross([a, b, c]: [f64; 3], [x, y, z]: [f64; 3]) -> [f64; 3] {
    [b * z - c * y, c * x - a * z, a * y - b * x]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn geometry(output: &str) -> io::Result<()> {
    println!(
        "  Convert from \"./dir-wfn/dat.lattice\" and \"./dir-wan/dat.wan-center\" to \"{output}\""
    );
    let lattice = read("./dir-wfn/dat.lattice")?;
    let mut rows = lattice.lines();
    let mut next = || vector(rows.next().ok_or_else(|| invalid("incomplete lattice"))?);
    let [a, b, c] = [next()?, next()?, next()?];
    // Columns of the inverse of the row-vector lattice, before converting units.
    let cofactor = [cross(b, c), cross(c, a), cross(a, b)];
    let det = dot(a, cofactor[0]);
    if !det.is_finite() || det == 0. {
        return Err(invalid("singular or invalid lattice"));
    }
    let text = read("./dir-wan/dat.wan-center")?;
    let mut rows = text.lines();
    for header in rows.by_ref().take(2) {
        println!("    {header}");
    }
    let mut centers = Vec::new();
    for row in rows {
        let v = vector(row)?;
        let xyz = cofactor.map(|col| dot(v, col) / det);
        if !xyz.iter().all(|x| x.is_finite()) {
            return Err(invalid("invalid fractional coordinates"));
        }
        centers.push(xyz);
    }
    let mut out = BufWriter::new(fs::File::create(output)?);
    for row in [a, b, c] {
        let [x, y, z] = row.map(|v| v * 0.529177249);
        writeln!(out, "{x:.6} {y:.6} {z:.6}")?;
    }
    writeln!(out, "{}", centers.len())?;
    for [x, y, z] in centers {
        writeln!(out, "{x:.6} {y:.6} {z:.6}")?;
    }
    out.flush()
}

fn run(seed: &str) -> io::Result<()> {
    for (input, suffix) in [
        ("./dir-wan/dat.h_mat_r", "hr"),
        ("./dir-intW/dat.Wmat", "ur"),
        ("./dir-intJ/dat.Jmat", "jr"),
    ] {
        matrix(input, &format!("{seed}_{suffix}.dat"))
            .map_err(|e| io::Error::new(e.kind(), format!("{input}: {e}")))?;
    }
    geometry(&format!("{seed}_geom.dat"))
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let seed = args.next().unwrap_or_else(|| "zvo".into());
    if args.next().is_some() {
        eprintln!("Usage: respack2wan90 [seedname]");
        return ExitCode::from(2);
    }
    match run(&seed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("respack2wan90: {e}");
            ExitCode::FAILURE
        }
    }
}
