//! `zvo_out_NNN.dat` / `zqp_opt.dat` / `zvo_var_NNN.dat` writers.
//!
//! Port target: `MVMCOptimizers.jl/src/data_io.jl`. The byte-for-byte
//! tolerance vs. C `%.18e` is documented in `docs/PORTING_PLAN.md`
//! Risks section -- short version: parse-then-compare for `zvo_out_NNN.dat`
//! (integration tests already do this), exact byte-diff for
//! `zqp_opt.dat` via a small `format_c_double` helper.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use mvmc_expert_parsers::ExpertModeData;
use num_complex::Complex64;

use crate::state::{OptDataPoint, VmcOptimizationState};

/// Store a synchronized parameter snapshot with the just-measured energy.
/// Slater coefficients follow C's declared index order, including unmapped
/// slots. Gaps in the zero-based sample index are empty snapshots.
pub fn store_opt_data(data: &ExpertModeData, state: &mut VmcOptimizationState, sample_idx: usize) {
    let parameters = all_parameters(data);
    if state.opt_data.len() <= sample_idx {
        state.opt_data.resize_with(sample_idx + 1, || OptDataPoint {
            energy: num_complex::Complex64::new(0.0, 0.0),
            energy_squared: num_complex::Complex64::new(0.0, 0.0),
            parameters: Vec::new(),
        });
    }
    state.opt_data[sample_idx] = OptDataPoint {
        energy: state.energy.etot,
        energy_squared: state.energy.etot2,
        parameters,
    };
}

/// Format a `f64` the way C’s `"% .18e"` does (sign-or-space
/// followed by a normalised mantissa with 18 fractional digits).
///
/// Rust’s `format!("{:+.18e}", ...)` already covers the digit count
/// and exponent, so the helper just patches the sign byte (`+` -> ` `)
/// and pads the exponent to at least two digits (C uses two by default
/// for IEEE-754 doubles).
pub fn format_c_double(value: f64) -> String {
    let mut s = String::with_capacity(26);
    push_c_double(&mut s, value);
    s
}

/// Append the bytes of [`format_c_double`] without intermediate allocations.
pub fn push_c_double(out: &mut String, value: f64) {
    let (bytes, len) = c_double_bytes(value);
    out.push_str(std::str::from_utf8(&bytes[..len]).expect("ASCII"));
}

/// C `"%.<precision>e"` as glibc prints it: `nan`/`-nan` (the sign bit), `inf`/`-inf`,
/// and an exponent of at least two digits. Used by the develop diagnostics (#743).
pub fn format_c_e(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return if value.is_sign_negative() {
            "-nan"
        } else {
            "nan"
        }
        .to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    let text = format!("{value:.precision$e}");
    let (mantissa, exponent) = text.split_once('e').expect("Rust exponent notation");
    let (sign, digits) = match exponent.strip_prefix('-') {
        Some(digits) => ('-', digits),
        None => ('+', exponent),
    };
    format!("{mantissa}e{sign}{digits:0>2}")
}

/// Allocation-free `Display` adapter for [`format_c_double`] (use inside `format!`/`write!`).
pub struct CDouble(pub f64);

impl std::fmt::Display for CDouble {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (bytes, len) = c_double_bytes(self.0);
        f.write_str(std::str::from_utf8(&bytes[..len]).expect("ASCII"))
    }
}

/// Format the C Twist record with real, imaginary, magnitude and phase in radians.
pub fn format_twist_row(value: Complex64) -> String {
    let [real, imag, magnitude, phase] =
        [value.re, value.im, value.norm(), value.arg()].map(|part| CDouble(part).to_string());
    format!(
        "{}  {}  {}  {} ",
        real.trim_start(),
        imag.trim_start(),
        magnitude.trim_start(),
        phase.trim_start()
    )
}

/// Render `value` as C's `"% .18e"` (two-digit minimum exponent) into a stack buffer.
fn c_double_bytes(value: f64) -> ([u8; 40], usize) {
    use std::fmt::Write as _;
    // Longest finite rendering: sign + 19 digits + point + "e-308" = 26 bytes.
    struct Stack {
        bytes: [u8; 40],
        len: usize,
    }
    impl std::fmt::Write for Stack {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            let end = self.len + text.len();
            self.bytes
                .get_mut(self.len..end)
                .ok_or(std::fmt::Error)?
                .copy_from_slice(text.as_bytes());
            self.len = end;
            Ok(())
        }
    }
    let mut raw = Stack {
        bytes: [0; 40],
        len: 0,
    };
    write!(raw, "{value:+.18e}").expect("float rendering fits in 40 bytes");
    // A leading '+' becomes a space (same width, C's "% .18e").
    if raw.bytes[0] == b'+' {
        raw.bytes[0] = b' ';
    }
    let text = &raw.bytes[..raw.len];
    let Some(e_pos) = text.iter().position(|&b| b == b'e') else {
        // NaN / inf: unchanged apart from the sign handling above.
        return (raw.bytes, raw.len);
    };
    let mut out = [0_u8; 40];
    out[..e_pos].copy_from_slice(&text[..e_pos]);
    out[e_pos] = b'e';
    let exp = &text[e_pos + 1..];
    let (sign, digits) = match exp.split_first() {
        Some((b'-', rest)) => (b'-', rest),
        Some((b'+', rest)) => (b'+', rest),
        _ => (b'+', exp),
    };
    out[e_pos + 1] = sign;
    let mut len = e_pos + 2;
    // Pad single-digit exponents to two digits so the byte width matches C.
    if digits.len() < 2 {
        out[len] = b'0';
        len += 1;
    }
    out[len..len + digits.len()].copy_from_slice(digits);
    (out, len + digits.len())
}

/// Resolve `filename` against `output_dir`, creating the directory if
/// supplied. Mirrors `_output_path` in upstream Julia.
pub fn output_path(filename: &str, output_dir: Option<&Path>) -> io::Result<PathBuf> {
    if let Some(dir) = output_dir {
        fs::create_dir_all(dir)?;
        Ok(dir.join(filename))
    } else {
        Ok(PathBuf::from(filename))
    }
}

fn output_gc(state: &VmcOptimizationState, dir: Option<&Path>, first: bool) -> io::Result<()> {
    let mut f = open_step_file(&output_path("zvo_gc.dat", dir)?, first)?;
    let [n, n2] = state.gc.number;
    writeln!(
        f,
        "{} {} {}",
        format_c_double(n),
        format_c_double(n2),
        format_c_double(n2 - n * n)
    )
}

/// C InitFile uses a signed, zero-padded starting index on all Opt histories.
pub fn opt_filename(data: &ExpertModeData, kind: &str) -> String {
    let head = data.modpara.c_data_file_head.as_str();
    let head = if head.is_empty() { "zvo" } else { head };
    format!("{head}_{kind}_{:03}.dat", data.modpara.n_data_idx_start)
}

/// Append (or overwrite, when `step == 0`) one `zvo_out_NNN.dat` row.
/// Mirrors `output_data!(data, state, step; output_dir=...)`.
///
/// With `binary` (C `-b`, `FlagBinary`) no `_var` text file is written; the
/// parameters go to `{head}_varbin_{NDataIdxStart:03}.dat` instead
/// (see [`write_varbin_header`] and [`varbin_para_bytes`]).
pub fn output_data(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    step: usize,
    output_dir: Option<&Path>,
    binary: bool,
) -> io::Result<()> {
    let etot = state.energy.etot;
    let etot2 = state.energy.etot2;
    let variance = if etot.norm() > 1.0e-14 {
        crate::julia_complex::divide(etot2 - etot * etot, etot * etot).re
    } else {
        0.0
    };
    let sztot = state.energy.sztot.re;
    let sztot2 = state.energy.sztot2.re;

    let mode_first = step == 0;
    if data.modpara.grand_canonical {
        output_gc(state, output_dir, mode_first)?;
    }

    let out_path = output_path(&opt_filename(data, "out"), output_dir)?;
    let mut out_file = open_step_file(&out_path, mode_first)?;
    writeln!(
        out_file,
        "{} {}  {} {} {} {}",
        format_c_double(etot.re),
        format_c_double(etot.im),
        format_c_double(etot2.re),
        format_c_double(variance),
        // sztot / sztot2 are written without the leading space in the
        // upstream format string ("%.18e" rather than "% .18e").
        format_c_double(sztot).trim_start(),
        format_c_double(sztot2).trim_start(),
    )?;

    if binary {
        // C 1.5.0 InitFile writes the header and outputData appends
        // one Para block per step (vmcmain.c:1668). Step 0 creates the file.
        let path = output_path(&opt_filename(data, "varbin"), output_dir)?;
        let mut file = open_step_file(&path, mode_first)?;
        let parameters = all_parameters(data);
        if mode_first {
            write_varbin_header(&mut file, parameters.len(), data.modpara.nsr_opt_itr_step)?;
        }
        file.write_all(&varbin_para_bytes(&parameters))?;
        return Ok(());
    }

    let var_path = output_path(&opt_filename(data, "var"), output_dir)?;
    let mut var_file = open_step_file(&var_path, mode_first)?;
    write!(
        var_file,
        "{} {} 0.0 {} {} 0.0 ",
        format_c_double(etot.re),
        format_c_double(etot.im),
        format_c_double(etot2.re),
        format_c_double(etot2.im),
    )?;
    // C vmcmain.c:657-659 writes every Para[0..NPara] slot, not mapped
    // coefficient families. DH2/DH4 and inactive/reserved slots are data;
    // OptTrans follows the declared Slater block.
    for value in all_parameters(data) {
        write!(
            var_file,
            "{} {} 0.0 ",
            format_c_double(value.re),
            format_c_double(value.im),
        )?;
    }
    writeln!(var_file)?;

    Ok(())
}

/// Every C `Para[0..NPara]` slot in declared order.
use crate::sync::pack_variational_parameters as all_parameters;

/// C 1.5.0 `-b` header (`initfile.c:79-80`, `:115-116`): native-endian `int NPara`
/// then `int NSROptItrStep` (PhysCal writes 1).
pub fn write_varbin_header(out: &mut impl Write, n_para: usize, n_steps: i64) -> io::Result<()> {
    let n_para = i32::try_from(n_para)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NPara exceeds C int"))?;
    let n_steps = i32::try_from(n_steps)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "step count exceeds C int"))?;
    out.write_all(&n_para.to_ne_bytes())?;
    out.write_all(&n_steps.to_ne_bytes())
}

/// Bytes of one `-b` parameter block: all `NPara` complex parameters as interleaved
/// native-endian `f64` (re, im), `2 * NPara` doubles.
///
/// Matches C 1.5.0 (`vmcmain.c:1668`, `sizeof(*Para)`). C 1.4.0
/// (`vmcmain.c:660`, `sizeof(double)`) wrote only the first `NPara` doubles.
pub fn varbin_para_bytes(parameters: &[Complex64]) -> Vec<u8> {
    parameters
        .iter()
        .flat_map(|value| [value.re, value.im])
        .flat_map(f64::to_ne_bytes)
        .collect()
}

/// C 1.5.0 `PhysCalLanczos_real` and `PhysCalLanczos_fcmp` stop on every solver error.
pub const LANCZOS_ALPHA_FAILURE: &str =
    "Error: singular or non-finite first-step Lanczos solution.";

// C formats signed indices with %03d. Reject overflow before opening any files.
fn physcal_bin(data: &ExpertModeData, sample: usize) -> io::Result<(&str, i64)> {
    let head = if data.modpara.c_data_file_head.is_empty() {
        "zvo"
    } else {
        data.modpara.c_data_file_head.as_str()
    };
    let index = i64::try_from(sample)
        .ok()
        .and_then(|sample| data.modpara.n_data_idx_start.checked_add(sample))
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "PhysCal output index overflow")
        })?;
    Ok((head, index))
}

/// C 1.5 InitFilePhysCal opens these files before the support audit.
/// A strict stop leaves only the parameter header in binary mode.
pub fn output_lanczos_support_stop(
    data: &ExpertModeData,
    sample: usize,
    dir: &Path,
    binary: bool,
) -> io::Result<()> {
    let (head, index) = physcal_bin(data, sample)?;
    fs::create_dir_all(dir)?;
    let empty = |suffix: &str| File::create(dir.join(format!("{head}_{suffix}_{index:03}.dat")));
    empty("out")?;
    if binary {
        write_varbin_header(&mut empty("varbin")?, all_parameters(data).len(), 1)?;
    } else {
        empty("var")?;
    }
    for (requested, suffix) in [
        (!data.green_one_terms.is_empty(), "cisajs"),
        (!data.green_two_ex_terms.is_empty(), "cisajscktaltex"),
        (!data.green_two_terms.is_empty(), "cisajscktalt"),
        (!data.twist.is_empty(), "twist"),
        (!data.n_body_g.is_empty(), "NBodyG"),
        (!data.anomalous_g.is_empty(), "anomalousg"),
        (data.modpara.lanczos_guide_eps > 0., "nzguide"),
    ] {
        if requested {
            empty(suffix)?;
        }
    }
    if data.modpara.lanczos_step == 2 {
        create_lanczos2_files(dir, head, index)?;
    } else {
        output_lanczos_alpha_failure(dir, head, index, data.modpara.lanczos_mode == 2)?;
    }
    Ok(())
}

/// Write `{CDataFileHead}_ls_support_NNN.dat` of PhysCal bin `sample` (develop
/// `FileLSSupport`, initfile.c:203-204, #743). `text` is
/// [`crate::lanczos::support::format_support_diagnostic`].
pub fn output_lanczos_support(
    data: &ExpertModeData,
    sample: usize,
    output_dir: &Path,
    text: &str,
) -> io::Result<()> {
    let (head, index) = physcal_bin(data, sample)?;
    fs::create_dir_all(output_dir)?;
    let mut file = File::create(output_dir.join(format!("{head}_ls_support_{index:03}.dat")))?;
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Write one PhysCal sample using C's indexed, per-sample truncated files.
pub fn output_phys_data(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    sample: usize,
    output_dir: Option<&Path>,
    binary: bool,
) -> io::Result<()> {
    output_phys_data_inner(data, state, sample, output_dir, binary, true)
}

/// Write the ordinary indexed observables when the resident GPU provides its
/// own reduced Lanczos moments, support audit and solution.
pub fn output_phys_observables(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    sample: usize,
    output_dir: &Path,
    binary: bool,
) -> io::Result<()> {
    output_phys_data_inner(data, state, sample, Some(output_dir), binary, false)
}

fn output_phys_data_inner(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    sample: usize,
    output_dir: Option<&Path>,
    binary: bool,
    include_lanczos: bool,
) -> io::Result<()> {
    let Some(phys) = state.phys_quantities.as_ref() else {
        return Ok(());
    };
    let (head, index) = physcal_bin(data, sample)?;
    // C InitFilePhysCal opens out/var with "w" for EVERY indexed sample;
    // outputData writes all declared coefficients, including DH/RBM/OptTrans.
    // Do not route this through the Julia optimizer's shared append files.
    // Create the directory once (not once per file); file names resolve against it.
    if let Some(dir) = output_dir {
        fs::create_dir_all(dir)?;
    }
    if data.modpara.grand_canonical {
        output_gc(state, output_dir, sample == 0)?;
        if !data.anomalous_g.is_empty() {
            let path = output_path(&format!("{head}_anomalousg_{index:03}.dat"), output_dir)?;
            let mut f = open_step_file(&path, true)?;
            for (&[k, i, s, j, t], z) in data.anomalous_g.iter().zip(&state.gc.anomalous) {
                writeln!(
                    f,
                    "{k} {i} {s} {j} {t} {} {}",
                    format_c_double(z.re),
                    format_c_double(z.im)
                )?;
            }
            writeln!(f)?;
        }
    }
    let path_of = |name: &str| -> PathBuf {
        output_dir.map_or_else(|| PathBuf::from(name), |dir| dir.join(name))
    };
    let energy = &state.energy;
    let variance = crate::c_complex::divide(
        energy.etot2 - energy.etot * energy.etot,
        energy.etot * energy.etot,
    )
    .re;
    // C writes through stdio buffers; one buffered writer per file keeps the bytes
    // identical while avoiding a write(2) per formatted fragment.
    let mut out = io::BufWriter::new(File::create(path_of(&format!(
        "{head}_out_{index:03}.dat"
    )))?);
    writeln!(
        out,
        "{} {}  {} {} {} {}",
        CDouble(energy.etot.re),
        CDouble(energy.etot.im),
        CDouble(energy.etot2.re),
        CDouble(variance),
        format_c_double(energy.sztot.re).trim_start(),
        format_c_double(energy.sztot2.re).trim_start()
    )?;
    out.flush()?;
    if binary {
        // C 1.5.0 InitFilePhysCal (initfile.c:115-116) writes (NPara, 1).
        let mut var = io::BufWriter::new(File::create(path_of(&format!(
            "{head}_varbin_{index:03}.dat"
        )))?);
        let parameters = all_parameters(data);
        write_varbin_header(&mut var, parameters.len(), 1)?;
        var.write_all(&varbin_para_bytes(&parameters))?;
        var.flush()?;
    } else {
        let mut var = io::BufWriter::new(File::create(path_of(&format!(
            "{head}_var_{index:03}.dat"
        )))?);
        write!(
            var,
            "{} {} 0.0 {} {} 0.0 ",
            CDouble(energy.etot.re),
            CDouble(energy.etot.im),
            CDouble(energy.etot2.re),
            CDouble(energy.etot2.im)
        )?;
        for value in all_parameters(data) {
            write!(var, "{} {} 0.0 ", CDouble(value.re), CDouble(value.im))?;
        }
        writeln!(var)?;
        var.flush()?;
    }
    let write_rows = |suffix: &str, rows: Vec<String>, terminal_blank: bool| -> io::Result<()> {
        let path = path_of(&format!("{head}_{suffix}_{index:03}.dat"));
        let mut file = io::BufWriter::new(File::create(path)?);
        for row in rows {
            writeln!(file, "{row}")?;
        }
        if terminal_blank {
            writeln!(file)?;
        }
        file.flush()
    };
    let one_rows = data
        .green_one_terms
        .iter()
        .zip(&phys.phys_cis_ajs)
        .map(|(term, value)| {
            format!(
                "{} {} {} {} {}  {} ",
                term.site1,
                crate::observables::spin_code(term.spin1),
                term.site2,
                crate::observables::spin_code(term.spin2),
                CDouble(value.re),
                CDouble(value.im)
            )
        })
        .collect::<Vec<_>>();
    if !one_rows.is_empty() {
        write_rows("cisajs", one_rows, true)?;
    }
    let ex_pairs = data
        .green_two_ex_terms
        .iter()
        .zip(&phys.phys_cis_ajs_ckt_alt)
        .map(|(_term, value)| format!("{}  {} ", CDouble(value.re), CDouble(value.im)))
        .collect::<Vec<_>>();
    // C vmcmain.c:673–677 emits pairs in term order, newline after the loop.
    if !ex_pairs.is_empty() {
        write_rows("cisajscktaltex", vec![ex_pairs.concat()], false)?;
    }
    if !phys.phys_twist.is_empty() {
        write_rows(
            "twist",
            phys.phys_twist
                .iter()
                .copied()
                .map(format_twist_row)
                .collect(),
            false,
        )?;
    }
    if !data.n_body_g.is_empty() {
        let rows = data
            .n_body_g
            .iter()
            .zip(&phys.phys_n_body_g)
            .map(|(factors, z)| {
                use std::fmt::Write;
                let mut row = factors.len().to_string();
                for [i, s, j, t] in factors {
                    write!(row, " {i} {s} {j} {t}").unwrap();
                }
                write!(row, " {}  {}", CDouble(z.re), CDouble(z.im)).unwrap();
                row
            })
            .collect();
        write_rows("NBodyG", rows, true)?;
    }
    let direct_rows = data
        .green_two_terms
        .iter()
        .zip(&phys.phys_cis_ajs_ckt_alt_dc)
        .map(|(term, value)| {
            format!(
                "{} {} {} {} {} {} {} {} {} {}",
                term.site1,
                crate::observables::spin_code(term.spin1),
                term.site2,
                crate::observables::spin_code(term.spin2),
                term.site3,
                crate::observables::spin_code(term.spin3),
                term.site4,
                crate::observables::spin_code(term.spin4),
                CDouble(value.re),
                CDouble(value.im)
            )
        })
        .collect::<Vec<_>>();
    if !direct_rows.is_empty() {
        write_rows("cisajscktalt", direct_rows, true)?;
    }

    if !include_lanczos {
        return Ok(());
    }
    if data.modpara.lanczos_step == 2 && data.modpara.lanczos_mode > 0 {
        // Like C InitFilePhysCal, open both files before
        // PhysCalLanczos2 solves, even when the overlap is singular.
        let (mut out, mut moments) =
            create_lanczos2_files(output_dir.unwrap_or(Path::new(".")), head, index)?;
        let (result, moment) = crate::lanczos::second::output(
            &phys.lanczos2_moment,
            state.energy.etot.re,
            !state.all_complex,
        )
        .map_err(io::Error::other)?;
        out.write_all(result.as_bytes())?;
        moments.write_all(moment.as_bytes())?;
    } else if data.modpara.lanczos_mode > 0 {
        if let Some(guide) = phys.guide {
            fs::write(
                path_of(&format!("{head}_nzguide_{index:03}.dat")),
                guide.diagnostic(data.modpara.lanczos_guide_eps),
            )?;
        }
        let qqqq_path = path_of(&format!("{head}_ls_qqqq_{index:03}.dat"));
        let Ok(crate::lanczos::LanczosEnergy {
            energy,
            variance,
            alpha,
        }) = crate::lanczos::lanczos_energy(&phys.phys_lanczos_qqqq, phys.lanczos_sample_count)
        else {
            // C opens the LS files before solving and preserves ordinary
            // output and the guide diagnostic on failure.
            output_lanczos_alpha_failure(
                output_dir.unwrap_or(Path::new(".")),
                head,
                index,
                data.modpara.lanczos_mode > 1,
            )?;
            return Err(io::Error::other(LANCZOS_ALPHA_FAILURE));
        };
        let mut qqqq_file = io::BufWriter::new(File::create(qqqq_path)?);
        for value in &phys.phys_lanczos_qqqq {
            write!(qqqq_file, "{}  ", CDouble(value.re))?;
        }
        writeln!(qqqq_file)?;
        qqqq_file.flush()?;

        let ls_path = path_of(&format!("{head}_ls_out_{index:03}.dat"));
        let mut ls_file = io::BufWriter::new(File::create(ls_path)?);
        write!(
            ls_file,
            "{}  {}  {}  ",
            CDouble(energy),
            CDouble(variance),
            CDouble(alpha)
        )?;
        ls_file.flush()?;

        if data.modpara.lanczos_mode > 1 {
            let complex = crate::run::get_all_complex_flag(data).map_err(io::Error::other)?;
            let one_values = lanczos_phys_values(
                &phys.phys_lanczos_qqqq,
                &phys.phys_lanczos_qcisajsq,
                data.green_one_terms.len(),
                alpha,
            );
            let direct_values = lanczos_phys_values(
                &phys.phys_lanczos_qqqq,
                &phys.phys_lanczos_qcisajscktaltq_dc,
                data.green_two_terms.len(),
                alpha,
            );
            let factored_values = lanczos_phys_values(
                &phys.phys_lanczos_qqqq,
                &phys.phys_lanczos_qcisajscktaltq,
                data.green_two_ex_indices.len(),
                alpha,
            );
            output_lanczos_greens(
                output_dir.unwrap_or(Path::new(".")),
                head,
                index,
                complex,
                (&data.green_one_terms, &one_values),
                (&data.green_two_terms, &direct_values),
                &factored_values,
            )?;
        }
    }
    Ok(())
}

/// Files opened by C before the alpha check and left empty on early return.
pub fn output_lanczos_alpha_failure(
    dir: &Path,
    head: &str,
    index: i64,
    corrected: bool,
) -> io::Result<()> {
    let empty = |suffix: &str| File::create(dir.join(format!("{head}_ls_{suffix}_{index:03}.dat")));
    empty("qqqq")?;
    empty("out")?;
    if corrected {
        for suffix in ["cisajs", "cisajscktalt", "cisajscktaltex"] {
            empty(suffix)?;
        }
    }
    Ok(())
}

/// Create or truncate C's indexed second-step files before emitting a solution.
pub fn create_lanczos2_files(dir: &Path, head: &str, index: i64) -> io::Result<(File, File)> {
    Ok((
        File::create(dir.join(format!("{head}_ls2_out_{index:03}.dat")))?,
        File::create(dir.join(format!("{head}_ls2_moment_{index:03}.dat")))?,
    ))
}

/// Write first-step NLanczosMode=2 observables in C operator order and layout.
pub fn output_lanczos_greens<T: Copy + Into<Complex64>>(
    dir: &Path,
    head: &str,
    index: i64,
    complex: bool,
    (one, one_values): (&[mvmc_expert_parsers::GreenOneTerm], &[T]),
    (two, two_values): (&[mvmc_expert_parsers::GreenTwoTerm], &[T]),
    factored: &[T],
) -> io::Result<()> {
    use crate::observables::spin_code;
    if one.len() != one_values.len() || two.len() != two_values.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Lanczos Green label/value count mismatch",
        ));
    }
    let open = |suffix: &str| {
        File::create(dir.join(format!("{head}_ls_{suffix}_{index:03}.dat"))).map(io::BufWriter::new)
    };
    let pair = |z: T| {
        let value = z.into();
        let imag = if complex {
            format_c_double(value.im)
        } else {
            "0.0".to_owned()
        };
        format!("{} {imag}", CDouble(value.re))
    };
    let mut file = open("cisajs")?;
    for (term, &value) in one.iter().zip(one_values) {
        writeln!(
            file,
            "{} {} {} {} {} ",
            term.site1,
            spin_code(term.spin1),
            term.site2,
            spin_code(term.spin2),
            pair(value)
        )?;
    }
    writeln!(file)?;
    file.flush()?;

    let mut file = open("cisajscktalt")?;
    for (term, &value) in two.iter().zip(two_values) {
        writeln!(
            file,
            "{} {} {} {} {} {} {} {} {}",
            term.site1,
            spin_code(term.spin1),
            term.site2,
            spin_code(term.spin2),
            term.site3,
            spin_code(term.spin3),
            term.site4,
            spin_code(term.spin4),
            pair(value)
        )?;
    }
    writeln!(file)?;
    file.flush()?;

    // C physcal_lanczos.c terminates the pair loop even at zero terms.
    let mut file = open("cisajscktaltex")?;
    for &value in factored {
        write!(file, "{} ", pair(value))?;
    }
    writeln!(file)?;
    file.flush()
}

/// Apply the first-step Lanczos correction to four operator-major blocks of Q O Q.
pub fn lanczos_phys_values(
    qqqq: &[Complex64],
    qphysq: &[Complex64],
    nphys: usize,
    alpha: f64,
) -> Vec<Complex64> {
    if qqqq.len() < 4 || qphysq.len() != 4 * nphys {
        return vec![Complex64::new(f64::NAN, f64::NAN); nphys];
    }
    let h1 = qqqq[2];
    let h2_1 = qqqq[3];
    let dnorm = (Complex64::new(1.0, 0.0) + 2.0 * alpha * h1 + alpha * alpha * h2_1).re;
    (0..nphys)
        .map(|index| {
            (qphysq[index]
                + alpha * (qphysq[nphys + index] + qphysq[2 * nphys + index])
                + alpha * alpha * qphysq[3 * nphys + index])
                / dnorm
        })
        .collect()
}

/// C avevar.c OutputOptData: chronological means and sample deviations.
/// The caller supplies a complete, explicitly bounded optimization window.
pub fn output_opt_data(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    output_dir: Option<&Path>,
) -> io::Result<()> {
    let window = &state.opt_data;
    let width = data.count_variational_parameters();
    if window.is_empty() || window.iter().any(|point| point.parameters.len() != width) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "incomplete optimization window",
        ));
    }
    let head = if data.modpara.c_para_file_head.is_empty() {
        "zqp".to_string()
    } else {
        data.modpara.c_para_file_head.clone()
    };
    let path = output_path(&format!("{head}_opt.dat"), output_dir)?;
    let mut f = File::create(&path)?;
    let value = |point: &OptDataPoint, index: usize| match index {
        0 => point.energy,
        1 => point.energy_squared,
        _ => point.parameters[index - 2],
    };
    if window.len() == 1 {
        // C v1.5.0 avevar.c keeps the restart width independent of the window.
        for index in 0..width + 2 {
            let z = value(&window[0], index);
            write!(f, "{} ", format_c_double(z.re))?;
            write!(f, "{} ", format_c_double(z.im))?;
            write!(f, "{} ", format_c_double(0.0))?;
        }
        writeln!(f)?;
        return Ok(());
    }
    let moments = (0..width + 2)
        .map(|index| {
            let mut mean = Complex64::new(0.0, 0.0);
            for point in window {
                mean += value(point, index);
            }
            mean /= window.len() as f64;
            let mut variance = 0.0;
            for point in window {
                let delta = value(point, index) - mean;
                variance += (delta * delta.conj()).re;
            }
            (mean, (variance / (window.len() as f64 - 1.0)).sqrt())
        })
        .collect::<Vec<_>>();
    for (mean, deviation) in &moments {
        write!(
            f,
            "{} {} {} ",
            format_c_double(mean.re),
            format_c_double(mean.im),
            format_c_double(*deviation)
        )?;
    }
    writeln!(f)?;
    let layout = data.projection_layout();
    let mut blocks = vec![
        (
            "gutzwiller",
            "NGutzwillerIdx",
            layout.n_gutzwiller,
            layout.n_gutzwiller,
        ),
        ("jastrow", "NJastrowIdx", layout.n_jastrow, layout.n_jastrow),
        (
            "spinjastrow",
            "NSpinJastrowIdx",
            layout.n_spinjastrow,
            layout.n_spinjastrow,
        ),
        (
            "doublonHolon2site",
            "NDoublonHolon2siteIdx",
            layout.n_dh2,
            6 * layout.n_dh2,
        ),
        (
            "doublonHolon4site",
            "NDoublonHolon4siteIdx",
            layout.n_dh4,
            10 * layout.n_dh4,
        ),
    ];
    for (section, width) in data.rbm_section_sizes().into_iter().enumerate() {
        let (suffix, label) = RBM_OUTPUT_BLOCKS[section];
        blocks.push((suffix, label, width, width));
    }
    let bf = data.count_backflow_parameters();
    blocks.push(("bf", "NProjBF", bf, bf));
    let slater = data.slater_params.len();
    if data.i_flg_orbital_general == 0 {
        blocks.push(("orbital", "NOrbitalIdx", slater, slater));
    } else if data.i_flg_orbital_parallel != 0 {
        let anti = usize::try_from(data.n_orbital_anti_parallel)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "negative orbital width"))?;
        let parallel = slater
            .checked_sub(anti)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid orbital width"))?;
        blocks.push(("orbitalAntiParallel", "NOrbitalAntiParallelIdx", anti, anti));
        blocks.push(("orbitalParallel", "NOrbitalParallelIdx", parallel, parallel));
    } else {
        blocks.push(("orbital_general", "NOrbitalIdx", slater, slater));
    }
    blocks.push((
        "trans",
        "NQPOptTrans",
        data.opt_trans.len(),
        data.opt_trans.len(),
    ));
    let mut offset = 2;
    for (suffix, label, declared, count) in blocks {
        output_parameter_block(
            &head,
            suffix,
            label,
            declared,
            moments[offset..offset + count]
                .iter()
                .map(|(mean, _)| *mean),
            output_dir,
        )?;
        offset += count;
    }
    debug_assert_eq!(offset, moments.len());
    Ok(())
}

const RBM_OUTPUT_BLOCKS: [(&str, &str); 9] = [
    ("chargeRBM_physlayer", "NChargeRBM_PhysLayerIdx"),
    ("spinRBM_physlayer", "NSpinRBM_PhysLayerIdx"),
    ("generalRBM_physlayer", "NGeneralRBM_PhysLayerIdx"),
    ("chargeRBM_hiddenlayer", "NChargeRBM_HiddenLayerIdx"),
    ("spinRBM_hiddenlayer", "NSpinRBM_HiddenLayerIdx"),
    ("generalRBM_hiddenlayer", "NGeneralRBM_HiddenLayerIdx"),
    ("chargeRBM_physhidden", "NChargeRBM_PhysHiddenIdx"),
    ("spinRBM_physhidden", "NSpinRBM_PhysHiddenIdx"),
    ("generalRBM_physhidden", "NGeneralRBM_PhysHiddenIdx"),
];

fn output_parameter_block(
    head: &str,
    suffix: &str,
    label: &str,
    declared: usize,
    values: impl ExactSizeIterator<Item = num_complex::Complex64>,
    output_dir: Option<&Path>,
) -> io::Result<()> {
    if values.len() == 0 {
        return Ok(());
    }
    let path = output_path(&format!("{head}_{suffix}_opt.dat"), output_dir)?;
    let mut file = File::create(path)?;
    const PARAMETER_BLOCK_SEPARATOR: &str = "======================";
    writeln!(file, "{PARAMETER_BLOCK_SEPARATOR}")?;
    writeln!(file, "{label}  {declared}")?;
    writeln!(file, "{PARAMETER_BLOCK_SEPARATOR}")?;
    writeln!(file, "{PARAMETER_BLOCK_SEPARATOR}")?;
    writeln!(file, "{PARAMETER_BLOCK_SEPARATOR}")?;
    for (index, value) in values.enumerate() {
        writeln!(
            file,
            "{index} {} {} ",
            format_c_double(value.re),
            format_c_double(value.im)
        )?;
    }
    Ok(())
}

fn open_step_file(path: &Path, overwrite: bool) -> io::Result<File> {
    if overwrite {
        File::create(path)
    } else {
        OpenOptions::new().create(true).append(true).open(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvmc_expert_parsers::{GreenOneTerm, GreenTwoExTerm, GreenTwoTerm, Spin};
    use num_complex::Complex64;

    fn test_output_dir(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..10_000 {
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("mvmc-io-{label}-{}-{index}", std::process::id(),));
            match fs::create_dir(&path) {
                Ok(()) => return path,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create exclusive IO test directory: {error}"),
            }
        }
        panic!("cannot allocate exclusive IO test directory");
    }

    /// The original allocation-heavy implementation, kept as the byte-exact reference.
    fn format_c_double_reference(value: f64) -> String {
        let mut s = format!("{:+.18e}", value);
        if let Some(stripped) = s.strip_prefix('+') {
            s = format!(" {stripped}");
        }
        if let Some(e_pos) = s.find('e') {
            let (mantissa, exp_with_e) = s.split_at(e_pos);
            let exp = &exp_with_e[1..];
            let (sign, digits) = if let Some(rest) = exp.strip_prefix('-') {
                ("-", rest)
            } else if let Some(rest) = exp.strip_prefix('+') {
                ("+", rest)
            } else {
                ("+", exp)
            };
            let digits_padded = if digits.len() < 2 {
                format!("{:0>2}", digits)
            } else {
                digits.to_string()
            };
            s = format!("{mantissa}e{sign}{digits_padded}");
        }
        s
    }

    #[test]
    fn fast_c_double_formatter_is_byte_identical_to_the_reference() {
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.5,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            f64::MIN,
            1e-5,
            9.999999999999999e99,
            1e100,
            -1e-100,
            123456789.12345679,
        ];
        for value in specials {
            assert_eq!(
                format_c_double(value),
                format_c_double_reference(value),
                "{value:e}"
            );
        }
        // xorshift over raw bit patterns (all exponents, subnormals, NaN payloads)
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = f64::from_bits(state);
            assert_eq!(
                format_c_double(value),
                format_c_double_reference(value),
                "{state:#x}"
            );
        }
        for k in -9..=9 {
            for m in [1.0, 1.2345678901234567, 9.87654321, 0.5] {
                let value = m * 10f64.powi(k);
                assert_eq!(format_c_double(value), format_c_double_reference(value));
                assert_eq!(format_c_double(-value), format_c_double_reference(-value));
            }
        }
    }

    #[test]
    fn format_c_double_matches_c_pattern() {
        assert_eq!(format_c_double(1.5), " 1.500000000000000000e+00");
        assert_eq!(format_c_double(-2.0), "-2.000000000000000000e+00");
        assert_eq!(format_c_double(0.0), " 0.000000000000000000e+00");
    }

    #[test]
    fn varbin_block_holds_every_complex_parameter_interleaved() {
        // C 1.5.0 and Rust both write all 2*NPara doubles.
        let parameters = [
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, 4.0),
            Complex64::new(5.0, 6.0),
        ];
        let doubles: Vec<f64> = varbin_para_bytes(&parameters)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| f64::from_ne_bytes(*chunk))
            .collect();
        assert_eq!(doubles, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut header = Vec::new();
        write_varbin_header(&mut header, 3, 4).unwrap();
        assert_eq!(header[..4], 3_i32.to_ne_bytes());
        assert_eq!(header[4..], 4_i32.to_ne_bytes());
        assert!(write_varbin_header(&mut header, 1, i64::from(i32::MAX) + 1).is_err());
    }

    #[test]
    fn phys_data_uses_c_indexed_green_file_names_and_rows() {
        let mut data = ExpertModeData::new();
        data.modpara.c_data_file_head = "zvo".to_string();
        data.modpara.n_data_idx_start = 7;
        data.modpara.lanczos_mode = 1;
        data.green_one_terms.push(GreenOneTerm {
            site1: 0,
            spin1: Spin::Up,
            site2: 1,
            spin2: Spin::Down,
        });
        data.green_two_ex_terms.push(GreenTwoExTerm {
            site1: 0,
            spin1: Spin::Up,
            site2: 1,
            spin2: Spin::Down,
            site3: 2,
            spin3: Spin::Up,
            site4: 3,
            spin4: Spin::Down,
        });
        data.green_two_terms.push(GreenTwoTerm {
            site1: 0,
            spin1: Spin::Up,
            site2: 1,
            spin2: Spin::Down,
            site3: 2,
            spin3: Spin::Up,
            site4: 3,
            spin4: Spin::Down,
        });
        let mut state = VmcOptimizationState::zeros(4, 1, 0, 0, 1, 1, true, false);
        let mut phys = crate::state::PhysicalQuantities::zeros(1, 1, 1);
        phys.phys_cis_ajs[0] = Complex64::new(1.5, -2.0);
        phys.phys_cis_ajs_ckt_alt[0] = Complex64::new(3.0, 4.0);
        phys.phys_cis_ajs_ckt_alt_dc[0] = Complex64::new(-5.0, 6.0);
        phys.phys_lanczos_qqqq[2] = Complex64::new(1.0, 0.0);
        phys.phys_lanczos_qqqq[3] = Complex64::new(2.0, 0.0);
        phys.phys_lanczos_qqqq[10] = Complex64::new(3.0, 0.0);
        phys.phys_lanczos_qqqq[11] = Complex64::new(4.0, 0.0);
        phys.phys_lanczos_qqqq[15] = Complex64::new(5.0, 0.0);
        state.phys_quantities = Some(phys);
        let output_dir = test_output_dir("phys-output");
        output_phys_data(&data, &state, 2, Some(&output_dir), false).unwrap();
        let one = fs::read_to_string(output_dir.join("zvo_cisajs_009.dat")).unwrap();
        // Literal fixed-input expectations follow the C fprintf templates;
        // these byte checks do not assert bitwise computed numerical parity.
        let formatting = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/physcal_181/formatting");
        assert_eq!(
            one.as_bytes(),
            fs::read(formatting.join("one.dat")).unwrap()
        );
        let ex = fs::read_to_string(output_dir.join("zvo_cisajscktaltex_009.dat")).unwrap();
        assert_eq!(
            ex.as_bytes(),
            fs::read(formatting.join("factored.dat")).unwrap()
        );
        let direct = fs::read_to_string(output_dir.join("zvo_cisajscktalt_009.dat")).unwrap();
        assert_eq!(
            direct.as_bytes(),
            fs::read(formatting.join("direct.dat")).unwrap()
        );
        let qqqq = fs::read_to_string(output_dir.join("zvo_ls_qqqq_009.dat")).unwrap();
        assert!(qqqq.split_whitespace().count() == 16);
        let ls = fs::read_to_string(output_dir.join("zvo_ls_out_009.dat")).unwrap();
        assert_eq!(ls.split_whitespace().count(), 3);
        assert!(ls.ends_with("  "));
        assert!(!ls.contains('\n'));
        let _ = fs::remove_dir_all(output_dir);
    }

    #[test]
    fn physcal_indexed_out_var_truncate_each_sample_and_keep_empty_green_contract() {
        let mut data = ExpertModeData::new();
        data.modpara.n_data_idx_start = 7;
        data.modpara.n_orbital_idx = 4;
        // Slots 2/3 have no spatial mappings but belong to C's declared block.
        data.slater_params = vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(4.0, 0.0),
        ];
        let mut state = VmcOptimizationState::zeros(2, 1, 0, 4, 1, 1, true, false);
        state.phys_quantities = Some(crate::state::PhysicalQuantities::zeros(0, 0, 0));
        state.energy.etot = Complex64::new(1.0, 1.0);
        state.energy.etot2 = Complex64::new(2.0, 0.0);
        state.energy.sztot = Complex64::new(0.5, 0.0);
        state.energy.sztot2 = Complex64::new(0.25, 0.0);
        let dir = test_output_dir("physcal-indexed-lifecycle");
        output_phys_data(&data, &state, 0, Some(&dir), false).unwrap();
        let values = |path: PathBuf| {
            fs::read_to_string(path)
                .unwrap()
                .split_whitespace()
                .map(|token| token.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        };
        // (2 - (1+i)^2)/(1+i)^2 = -1-i: no real-only variance shortcut.
        assert_eq!(
            values(dir.join("zvo_out_007.dat")),
            [1.0, 1.0, 2.0, -1.0, 0.5, 0.25]
        );
        assert_eq!(
            fs::read(dir.join("zvo_out_007.dat")).unwrap(),
            fs::read(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../tests/fixtures/physcal_181/formatting/out.dat")
            )
            .unwrap()
        );
        assert_eq!(
            values(dir.join("zvo_var_007.dat")),
            [
                1.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0,
                0.0, 0.0
            ]
        );
        let first = fs::read(dir.join("zvo_out_007.dat")).unwrap();
        state.energy.etot = Complex64::new(2.0, 0.0);
        output_phys_data(&data, &state, 1, Some(&dir), false).unwrap();
        assert_eq!(fs::read(dir.join("zvo_out_007.dat")).unwrap(), first);
        assert_eq!(values(dir.join("zvo_out_008.dat"))[0], 2.0);
        // Every sample truncates its own files, even when replayed out of order.
        output_phys_data(&data, &state, 0, Some(&dir), false).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("zvo_out_007.dat"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        assert_eq!(values(dir.join("zvo_out_007.dat"))[0], 2.0);
        for suffix in ["out", "var", "cisajs", "cisajscktalt", "cisajscktaltex"] {
            assert!(!dir.join(format!("zvo_{suffix}.dat")).exists());
        }
        for suffix in ["cisajs", "cisajscktalt", "cisajscktaltex"] {
            assert!(
                !dir.join(format!("zvo_{suffix}_007.dat")).exists(),
                "C skips zero-count normal {suffix}"
            );
        }
        data.modpara.lanczos_mode = 2;
        // C 1.5.0 zero-mean case with two independent basis vectors.
        let phys = state.phys_quantities.as_mut().unwrap();
        phys.lanczos_sample_count = 16;
        for j in [3, 10, 15] {
            phys.phys_lanczos_qqqq[j] = Complex64::ONE;
        }
        output_phys_data(&data, &state, 0, Some(&dir), false).unwrap();
        for suffix in ["ls_cisajs", "ls_cisajscktalt", "ls_cisajscktaltex"] {
            assert_eq!(
                fs::read(dir.join(format!("zvo_{suffix}_007.dat"))).unwrap(),
                b"\n"
            );
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn physcal_preserves_signed_c_index_and_rejects_overflow_before_writes() {
        let mut data = ExpertModeData::new();
        data.modpara.n_data_idx_start = -1;
        let mut state = VmcOptimizationState::zeros(2, 1, 0, 0, 1, 1, true, false);
        state.phys_quantities = Some(crate::state::PhysicalQuantities::zeros(0, 0, 0));
        let dir = test_output_dir("physcal-signed-index");
        output_phys_data(&data, &state, 0, Some(&dir), false).unwrap();
        assert!(dir.join("zvo_out_-01.dat").is_file());
        assert!(dir.join("zvo_var_-01.dat").is_file());
        assert!(!dir.join("zvo_out_000.dat").exists());
        output_phys_data(&data, &state, 1, Some(&dir), false).unwrap();
        assert!(dir.join("zvo_out_000.dat").is_file());
        let before = fs::read_dir(&dir).unwrap().count();
        data.modpara.n_data_idx_start = i64::MAX;
        assert_eq!(
            output_phys_data(&data, &state, 1, Some(&dir), false)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), before);
        let _ = fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod history_tests {
    use super::*;
    use mvmc_expert_parsers::{GutzwillerTerm, JastrowTerm, OrbitalTerm};
    use num_complex::Complex64;

    #[test]
    fn history_keeps_declared_index_order_unmapped_slots_and_owned_snapshots() {
        let mut data = ExpertModeData::new();
        data.gutzwiller_terms.push(GutzwillerTerm {
            site: 0,
            value: Complex64::new(1.0, 2.0),
            is_complex: true,
        });
        data.jastrow_terms.push(JastrowTerm {
            site1: 0,
            site2: 1,
            value: Complex64::new(3.0, 4.0),
            is_complex: true,
        });
        data.modpara.n_orbital_idx = 3;
        data.slater_params = vec![
            Complex64::new(5.0, 0.0),
            Complex64::new(6.0, 0.0),
            Complex64::new(7.0, 0.0),
        ];
        for idx in [1, 0, 1] {
            data.orbital_terms.push(OrbitalTerm {
                site1: 0,
                site2: 1,
                idx,
                is_complex: true,
                sign: 1,
            });
        }
        let mut state = VmcOptimizationState::zeros(2, 1, 2, 4, 1, 1, true, false);
        state.energy.etot = Complex64::new(-1.0, 0.25);
        store_opt_data(&data, &mut state, 2);
        assert_eq!(state.opt_data.len(), 3);
        assert!(state.opt_data[0].parameters.is_empty());
        assert_eq!(state.opt_data[0].energy, Complex64::new(0.0, 0.0));
        assert_eq!(state.opt_data[2].energy, state.energy.etot);
        let expected = vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, 4.0),
            Complex64::new(5.0, 0.0),
            Complex64::new(6.0, 0.0),
            Complex64::new(7.0, 0.0),
        ];
        assert_eq!(state.opt_data[2].parameters, expected);
        data.slater_params[data.orbital_terms[0].idx as usize] = Complex64::new(9.0, 0.0);
        store_opt_data(&data, &mut state, 3);
        assert_eq!(state.opt_data[2].parameters, expected);
        assert_eq!(state.opt_data[3].parameters[3], Complex64::new(9.0, 0.0));
        store_opt_data(&data, &mut state, 0);
        assert_eq!(state.opt_data.len(), 4);
    }
}
