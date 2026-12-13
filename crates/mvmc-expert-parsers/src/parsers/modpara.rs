//! `modpara.def` parser.
//!
//! Pure-Rust port of C mVMC 1.5.0 `SetDefaultValuesModPara` and
//! `GetInfoFromModPara` (`readdef.c`), including the NBlockSize_RBMRatio
//! adjustment and the SR-CG normalization that `ReadDefFileNInt` applies after
//! the read. Julia's `modpara_parser.jl` is the architectural reference only;
//! its aliases, `name = value` syntax and silent handling of unknown keywords
//! are not C behavior and are not accepted.
//!
//! C contract reproduced here:
//! * Every key starts at the C default (`ModParaParameters::default`), so a
//!   key absent from the file keeps that default.
//! * Lines are read with `fgets` into 256-byte buffers. Lines 1, 3, 4, 5 and 8
//!   are skipped, line 2 is scanned and ignored, line 6 supplies
//!   `CDataFileHead` and line 7 `CParaFileHead` (second word, positional).
//! * Later lines are skipped when they begin with `\n` or `-`; otherwise
//!   both tokens in `sscanf("%255s %255s")` are required. The second is read
//!   with `strtod`. NVMCInterval and NVMCSample require a complete token
//!   representing a positive integer in the C int range.
//! * Keywords match ASCII case-insensitively and in full (`CheckWords`); an
//!   unknown keyword is an error naming it. C 1.5.0 permits explicit `2Sz -1` for general orbitals.
//! * Integer fields use a C `(int)` cast, which truncates
//!   toward zero (`1.0e2` is 100, `2.9` is 2). Out-of-range or NaN casts are
//!   undefined in C; Rust uses the saturating `as i32`.
//! * C replaces `RndSeed < 0` by `time(NULL)` here. Rust keeps the raw negative
//!   value and resolves it once, in `mvmc_core::resolve_rnd_seed`.
//! * The `OutputDir` prefix C puts on both file heads is the Rust output
//!   directory (default `<namelist dir>/output`, overridden by `--out-dir`), so
//!   the heads are stored without it; see
//!   `ModParaParameters::c_data_file_path_head`.
//! * The 1.4.0 SR-CG keywords `NSRCGFallback`, `NSRCGAbortOnFail` (default 1),
//!   `RescaleSmat`, `useDiagScale` and `reweight` are read as `(int)` values.
//!   `NSRCG 2` becomes `NSRCG 1` with DiagScale; `useDiagScale` is kept only
//!   with `NSRCG 1`; `RescaleSmat` without `NSRCG 1` is an error
//!   (readdef.c:927-957).
//! * A negative `DSROptStepDt` sets `sr_flag` (C `SRFlag`, "Diagonalization
//!   Mode") and is negated before use (readdef.c:959-965). Combined with SR-CG
//!   it is an error (readdef.c:967-975).
//! * `NFileFlushInterval` is not a C modpara keyword and is rejected (flush
//!   semantics are tracked separately in #346).
//! * mVMC 1.5.0 defaults `NLanczosStep`, `NLanczosEstimatorMode`, `DLanczosGuideEps`
//!   and `NLanczosSupportMode` to 1, 0, 0 and 0 respectively.

use std::io;
use std::path::Path;

use crate::types::ModParaParameters;
use crate::utils::c_numeric::Scan;
use crate::utils::file::read_def_file;

/// `D_FileNameMax`: size of the C `fgets` line buffers.
const C_LINE_BUFFER: usize = 256;

/// Parse a `modpara.def` file from disk.
pub fn parse_modpara_def<P: AsRef<Path>>(path: P) -> io::Result<ModParaParameters> {
    let content = read_def_file(path)?;
    parse_modpara_content(&content)
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// C `fgets(buf, 256, fp)`: at most 255 bytes, including a terminating newline.
fn fgets_lines(content: &[u8]) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut start = 0;
    while start < content.len() {
        let limit = (start + C_LINE_BUFFER - 1).min(content.len());
        let end = content[start..limit]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(limit, |i| start + i + 1);
        lines.push(&content[start..end]);
        start = end;
    }
    lines
}

/// C `CheckWords`: full-string equality after ASCII lowercasing.
fn check_words(word: &[u8], keyword: &str) -> bool {
    word.eq_ignore_ascii_case(keyword.as_bytes())
}

/// Parse a `modpara.def` payload from memory following C `GetInfoFromModPara`.
pub fn parse_modpara_content(content: &str) -> io::Result<ModParaParameters> {
    let mut p = ModParaParameters::default();
    let incomplete = || invalid("ModPara file is incomplete (fewer than 8 header lines)".into());
    let mut it = fgets_lines(content.as_bytes()).into_iter();
    // Lines 1-5: 1, 3, 4, 5 skipped; 2 scanned for "%s %d" and ignored.
    for _ in 0..5 {
        it.next().ok_or_else(incomplete)?;
    }
    // Line 6: "%s %s" -> CDataFileHead; line 7: CParaFileHead.
    let second_word = |line: &[u8]| -> String {
        let mut scan = Scan::new(line);
        scan.token();
        scan.token()
            .map(|w| String::from_utf8_lossy(w).into_owned())
            .unwrap_or_default()
    };
    p.c_data_file_head = second_word(it.next().ok_or_else(incomplete)?);
    p.c_para_file_head = second_word(it.next().ok_or_else(incomplete)?);
    it.next().ok_or_else(incomplete)?;
    // C 1.4.0 `int` globals set by SetDefaultValuesModPara (readdef.c:2132-2136).
    let (mut nsrcg_fallback, mut nsrcg_abort_on_fail) = (0_i32, 1_i32);
    let (mut rescale_smat, mut use_diag_scale) = (0_i32, 0_i32);

    let mut invalid_gc_integer = None;
    for line in it {
        if line.first() == Some(&b'\n') || line.first() == Some(&b'-') {
            continue;
        }
        let mut scan = Scan::new(line);
        let (Some(k), Some(raw)) = (scan.token(), scan.token()) else {
            return Err(invalid(format!(
                "malformed ModPara line: {}",
                String::from_utf8_lossy(line)
            )));
        };
        if check_words(k, "OutputDir") {
            if scan.token().is_some() {
                return Err(invalid(
                    "OutputDir must be a single path without whitespace".into(),
                ));
            }
            p.output_dir = std::str::from_utf8(raw)
                .map_err(|_| invalid("invalid UTF-8 in OutputDir".into()))?
                .to_owned();
            continue;
        }
        let value = if check_words(k, "NVMCInterval") || check_words(k, "NVMCSample") {
            std::str::from_utf8(raw)
                .ok()
                .and_then(crate::utils::file::c_parse_float)
                .filter(|d| (1.0..=f64::from(i32::MAX)).contains(d) && d.fract() == 0.0)
                .ok_or_else(|| {
                    invalid(format!(
                        "{} must be a positive integer in int range (got {}).",
                        String::from_utf8_lossy(k),
                        String::from_utf8_lossy(raw)
                    ))
                })?
        } else {
            // strtod returns zero when no conversion was possible.
            Scan::new(raw).float().unwrap_or(0.0)
        };
        // `(int) dtmp`: truncation toward zero (saturating, see module docs).
        let int = value as i32;
        let int64 = i64::from(int);
        if ["2Sz", "NSPGaussLeg", "NSPStot"]
            .iter()
            .any(|name| check_words(k, name))
        {
            let exact = std::str::from_utf8(raw)
                .ok()
                .and_then(|s| s.parse::<i32>().ok());
            if exact.is_none() || scan.token().is_some() {
                invalid_gc_integer = Some(String::from_utf8_lossy(k).into_owned());
            }
        }
        if check_words(k, "NGrandCanonical") {
            if !matches!(int, 0 | 1) {
                return Err(invalid("NGrandCanonical must be 0 or 1".into()));
            }
            p.grand_canonical = int == 1;
        } else if check_words(k, "NGCInitNelec") {
            p.gc_init_nelec = int64;
        } else if check_words(k, "NVMCCalMode") {
            p.vmc_calc_mode = int64;
        } else if check_words(k, "NLanczosMode") {
            p.lanczos_mode = int64;
        } else if check_words(k, "NLanczosStep") {
            // C 1.5.0 readdef.c:3744-3751 stores 0 for invalid and fractional values.
            p.lanczos_step = if value == 1.0 || value == 2.0 {
                int64
            } else {
                0
            };
        } else if check_words(k, "NLanczosEstimatorMode") {
            // C 1.5.0 readdef.c:3752-3754.
            p.lanczos_estimator_mode = if value == 0.0 || value == 1.0 {
                int64
            } else {
                -1
            };
        } else if check_words(k, "DLanczosGuideEps") {
            p.lanczos_guide_eps = value;
        } else if check_words(k, "NLanczosSupportMode") {
            // C 1.5.0 readdef.c:3871-3873.
            p.lanczos_support_mode = if value == 0.0 || value == 1.0 {
                int64
            } else {
                -1
            };
        } else if check_words(k, "NDataIdxStart") {
            p.n_data_idx_start = int64;
        } else if check_words(k, "NDataQtySmp") {
            p.n_data_qty_smp = int64;
        } else if check_words(k, "Nsite") {
            p.nsite = int64;
        } else if check_words(k, "Ne") || check_words(k, "Nelectron") {
            p.nelec = int64;
        } else if check_words(k, "Ncond") {
            p.ncond = int64;
        } else if check_words(k, "2Sz") {
            p.two_sz = int64;
        } else if check_words(k, "NSPGaussLeg") {
            p.nsp_gauss_leg = int64;
        } else if check_words(k, "NSPStot") {
            p.nsp_stot = int64;
        } else if check_words(k, "NMPTrans") {
            p.nmp_trans = std::str::from_utf8(raw)
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .filter(|&n| n != i32::MIN && scan.token().is_none())
                .map(i64::from)
                .ok_or_else(|| {
                    invalid("NMPTrans must be a single integer with magnitude <= INT_MAX".into())
                })?;
        } else if check_words(k, "NSROptItrStep") {
            p.nsr_opt_itr_step = int64;
        } else if check_words(k, "NSROptItrSmp") {
            p.nsr_opt_itr_smp = int64;
        } else if check_words(k, "DSROptRedCut") {
            p.dsr_opt_red_cut = value;
        } else if check_words(k, "DSROptStaDel") {
            p.dsr_opt_sta_del = value;
        } else if check_words(k, "DSROptStepDt") {
            p.dsr_opt_step_dt = value;
        } else if check_words(k, "NSROptCGMaxIter") {
            p.nsr_opt_cg_max_iter = int64;
        } else if check_words(k, "DSROptCGTol") {
            p.dsr_opt_cg_tol = value;
        } else if check_words(k, "NVMCWarmUp") {
            p.nvmc_warmup = int64;
        } else if check_words(k, "NVMCInterval") {
            p.nvmc_interval = int64;
        } else if check_words(k, "NVMCSample") {
            p.nvmc_sample = int64;
        } else if check_words(k, "NExUpdatePath") {
            p.nex_update_path = int64;
        } else if check_words(k, "RndSeed") {
            p.rnd_seed = int64;
        } else if check_words(k, "NSplitSize") {
            p.nsplit_size = int64;
        } else if check_words(k, "NStore") {
            p.nstore_o = int64;
        } else if check_words(k, "NSRCG") {
            p.nsrcg = int64;
        } else if check_words(k, "Nneuron") {
            p.nneuron = int64;
        } else if check_words(k, "NneuronCharge") {
            p.nneuron_charge = int64;
        } else if check_words(k, "NneuronSpin") {
            p.nneuron_spin = int64;
        } else if check_words(k, "NneuronGeneral") {
            p.nneuron_general = int64;
        } else if check_words(k, "NBlockSize_RBMRatio") {
            p.nblock_size_rbm_ratio = int64;
        } else if check_words(k, "NSRCGFallback") {
            nsrcg_fallback = int;
        } else if check_words(k, "NSRCGAbortOnFail") {
            nsrcg_abort_on_fail = int;
        } else if check_words(k, "RescaleSmat") {
            rescale_smat = int;
        } else if check_words(k, "useDiagScale") {
            use_diag_scale = int;
        } else if check_words(k, "reweight") {
            p.reweight = int64;
        } else {
            return Err(invalid(format!(
                "keyword \" {} \" is incorrect in modpara.def",
                String::from_utf8_lossy(k).trim_end_matches('\n')
            )));
        }
    }

    // readdef.c:403-408: the RBM block size must be a multiple of 8. C `int`
    // arithmetic: only positive remainders are adjusted; the quotient rounds
    // down but never below one block.
    let block = p.nblock_size_rbm_ratio as i32;
    if block % 8 > 0 {
        p.nblock_size_rbm_ratio = i64::from((block / 8).max(1) * 8);
    }
    // readdef.c:927-957 (ReadDefFileNInt): `NSRCG == 2` selects DiagScale CG
    // and becomes `NSRCG = 1`; the fallback/abort switches become 0/1;
    // `useDiagScale` survives only with `NSRCG == 1`; `RescaleSmat` requires it.
    if p.nsrcg == 2 {
        use_diag_scale = 1;
        p.nsrcg = 1;
    }
    p.nsrcg_fallback = nsrcg_fallback != 0;
    p.nsrcg_abort_on_fail = nsrcg_abort_on_fail != 0;
    if use_diag_scale != 0 {
        if p.nsrcg == 1 {
            p.sr_cg_remarks
                .push("remark: use preconditioned CG (Diag Scale)".to_string());
        } else {
            p.sr_cg_remarks.push(format!(
                "remark: not use preconditioned CG (Diag Scale) because NSRCG={} != 1. \
                 Use direct method instead.",
                p.nsrcg
            ));
        }
    }
    p.use_diag_scale = use_diag_scale != 0 && p.nsrcg == 1;
    p.rescale_smat = rescale_smat != 0;
    if p.rescale_smat {
        if p.nsrcg != 1 {
            return Err(invalid(format!(
                "error: invalid RescaleSmat configuration. \
                 RescaleSmat=1 requires NSRCG==1, but got NSRCG={}.",
                p.nsrcg
            )));
        }
        p.sr_cg_remarks
            .push("remark: rescale S matrix ".to_string());
    }
    // readdef.c:959-965: a negative DSROptStepDt selects "Diagonalization Mode"
    // (SRFlag = 1) and is negated; non-negative values (including -0.0) keep
    // SRFlag = 0.
    if p.dsr_opt_step_dt < 0.0 {
        p.sr_flag = true;
        p.dsr_opt_step_dt *= -1.0;
    } else {
        p.sr_flag = false;
    }
    // readdef.c:967-975: SR-CG has no diagonalization mode (C 1.4.0 aborts).
    if p.sr_flag && p.nsrcg != 0 {
        return Err(invalid(format!(
            "error: SR-CG (NSRCG={}) cannot be combined with diagonalization mode \
             (DSROptStepDt < 0). Use either DSROptStepDt > 0 with SR-CG, \
             or DSROptStepDt < 0 with NSRCG=0.",
            p.nsrcg
        )));
    }
    if p.grand_canonical {
        if let Some(name) = invalid_gc_integer {
            return Err(invalid(format!(
                "GC {name} must be an exact integer in int range."
            )));
        }
        if p.nsite <= 0 || p.nsite > i64::from(i32::MAX) / 2 {
            return Err(invalid(
                "GC Nsite must be positive and 2*Nsite must fit in int".into(),
            ));
        }
        if !(-1..=2 * p.nsite).contains(&p.gc_init_nelec) {
            return Err(invalid(
                "NGCInitNelec must satisfy 0 <= NGCInitNelec <= 2*Nsite or -1".into(),
            ));
        }
        // Dimension the shared electron buffers for the entire Fock space.
        p.nelec = p.nsite;
    }
    // C 1.5.0 GetInfoFromModPara reserves 64 suffix bytes plus NUL.
    // Both heads include a slash even if OutputDir ends in one.
    if p.output_dir.len() + 1 + p.c_data_file_head.len().max(p.c_para_file_head.len()) > 191 {
        return Err(invalid(
            "OutputDir and each file head, including the slash, must fit in 191 bytes".into(),
        ));
    }
    validate_lanczos_keys(&p)?;
    Ok(p)
}

/// mVMC 1.5.0 readdef.c and lanczos2_contract.c checks that depend only on
/// ModPara. The model and Hamiltonian are checked by `mvmc_core::validation`.
pub fn validate_lanczos_keys(p: &ModParaParameters) -> io::Result<()> {
    if p.lanczos_step != 1 && p.lanczos_step != 2 {
        return Err(invalid("NLanczosStep must be 1 or 2".into()));
    }
    if p.lanczos_estimator_mode != 0 && p.lanczos_estimator_mode != 1 {
        return Err(invalid(format!(
            "NLanczosEstimatorMode must be 0 or 1 (got {}).",
            p.lanczos_estimator_mode
        )));
    }
    // C `!(eps >= 0.0) || !isfinite(eps)`: NaN, infinities and negative values.
    if !p.lanczos_guide_eps.is_finite() || p.lanczos_guide_eps < 0.0 {
        return Err(invalid(format!(
            "DLanczosGuideEps must be a finite non-negative number (got {}).",
            p.lanczos_guide_eps
        )));
    }
    if p.lanczos_guide_eps > 0.0
        && (p.vmc_calc_mode != 1
            || p.lanczos_mode != 1
            || p.lanczos_step != 1
            || p.lanczos_estimator_mode != 0)
    {
        return Err(invalid(
            "DLanczosGuideEps > 0 requires NVMCCalMode=1, NLanczosMode=1, NLanczosStep=1 and \
             NLanczosEstimatorMode=0."
                .into(),
        ));
    }
    if p.lanczos_support_mode != 0 && p.lanczos_support_mode != 1 {
        return Err(invalid("NLanczosSupportMode must be 0 or 1.".into()));
    }
    if p.lanczos_step == 2 {
        if p.lanczos_mode != 1 {
            return Err(invalid("NLanczosStep=2 requires NLanczosMode=1".into()));
        }
        if p.vmc_calc_mode != 1 {
            return Err(invalid("NLanczosStep=2 requires NVMCCalMode=1".into()));
        }
        if p.reweight != 0 {
            return Err(invalid("NLanczosStep=2 does not support reweight=1".into()));
        }
        if !matches!(p.nex_update_path, 0 | 2) {
            return Err(invalid(
                "NLanczosStep=2 supports NExUpdatePath=0, or NExUpdatePath=2 for pure-spin mode"
                    .into(),
            ));
        }
    }
    Ok(())
}
