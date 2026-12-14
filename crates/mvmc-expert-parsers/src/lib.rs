//! Expert Mode `.def` parsers + [`ExpertModeData`] container.
//!
//! Port target: `extern/Julia-mVMC/MVMCExpertModeParsers.jl/src/`.
//!
//! Phase 3 status: the parsers, types and orchestration needed to
//! round-trip the four upstream `examples/inputs/*` namelists are
//! implemented, including strict DH2/DH4 definitions and their parameter layout.
//! Nine RBM index sections and initialization follow the canonical layout.
//! BackFlow inputs follow the C v1.5.0 single-group definition.
//!
//! License: GPL-3.0-or-later (inherits from upstream).

#![warn(missing_docs)]

pub mod constants;
pub mod definition;
mod lattice_twist;
pub use lattice_twist::{LatticeDefinition, TwistTerm};
pub mod orbital_flags;
pub mod orbital_mode;
pub mod parsers;
pub mod rbm_flags;
pub mod types;
pub mod utils;

pub use definition::{load_hamiltonian_definition, HamiltonianDefinitionKind};
pub use orbital_flags::{
    refresh_orbital_optimization_flags, OrbitalDefinitionKey, OrbitalOptimizationSource,
    OrbitalRawDeclaration,
};
pub use orbital_mode::{
    judge_orbital_mode, NativeOrbitalModeStatus, OrbitalModeReport, OrbitalModeWarning,
};
pub use parsers::backflow::validate_backflow;
pub use parsers::update_weight::validate_update_weights;
pub use rbm_flags::{refresh_rbm_optimization_flags, RbmDefinitionKey, RbmOptimizationSource};

pub use parsers::grand_canonical::validate as validate_grand_canonical;
pub use types::{
    Backflow, BackflowBond, ChargeRBMHiddenLayerTerm, ChargeRBMPhysHiddenTerm,
    ChargeRBMPhysLayerTerm, CoulombInterTerm, CoulombIntraTerm, DoublonHolon2SiteDefinition,
    DoublonHolon2SiteIndex, DoublonHolon4SiteDefinition, DoublonHolon4SiteIndex, ExchangeTerm,
    ExpertModeData, GeneralRBMHiddenLayerTerm, GeneralRBMPhysHiddenTerm, GeneralRBMPhysLayerTerm,
    GreenOneTerm, GreenTwoExTerm, GreenTwoTerm, GutzwillerTerm, HundTerm, InterAllTerm,
    JastrowTerm, LocSpinTerm, ModParaParameters, OrbitalTerm, PairHopTerm, ProjectionLayout,
    QPTransEntry, QPTransInverseError, QuantumProjectionWeights, RbmParameter, Spin,
    SpinRBMHiddenLayerTerm, SpinRBMPhysHiddenTerm, SpinRBMPhysLayerTerm, TransferTerm,
    ValidationResult,
};

pub use utils::validation::{
    validate_charge_rbm_hidden_layer_terms, validate_charge_rbm_phys_hidden_terms,
    validate_charge_rbm_phys_layer_terms, validate_coulomb_inter_terms,
    validate_coulomb_intra_terms, validate_doublon_holon_2site_indices,
    validate_doublon_holon_4site_indices, validate_expert_mode_data,
    validate_expert_mode_term_diagnostics, validate_general_rbm_hidden_layer_terms,
    validate_general_rbm_phys_hidden_terms, validate_general_rbm_phys_layer_terms,
    validate_gutzwiller_terms, validate_jastrow_terms, validate_local_spin_update_path,
    validate_modpara_params, validate_orbital_terms, validate_rbm_parameters,
    validate_spin_rbm_hidden_layer_terms, validate_spin_rbm_phys_hidden_terms,
    validate_spin_rbm_phys_layer_terms, validate_transfer_terms,
};

pub use utils::opt_flag::{
    ensure_optimization_flags_size, get_slater_opt_flag_index, is_gutzwiller_optimized,
    is_jastrow_optimized, is_slater_optimized, set_dh_opt_flags, set_opt_trans_opt_flags,
    set_orbital_opt_flags, set_projection_opt_flags, set_rbm_opt_flags, write_optimization_status,
};

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use crate::parsers::{
    doublon_holon, green, gutzwiller, interall, jastrow, locspin, modpara, opttrans, orbital,
    qptrans, rbm,
};
use crate::utils::file::{parse_namelist_content, read_def_file};

/// Errors surfaced by [`parse_expert_mode_files`].
#[derive(Debug, thiserror::Error)]
pub enum ParseError {
    /// A referenced definition is invalid or missing.
    #[error("invalid Expert input: {message}")]
    InvalidInput {
        /// Explanation of the invalid input.
        message: String,
    },
    /// Failed to read the top-level `namelist.def`.
    #[error("failed to read namelist.def at {path}: {source}")]
    Io {
        /// Path that failed to open.
        path: String,
        /// Underlying IO error.
        #[source]
        source: io::Error,
    },
}

/// Parse all Expert Mode files referenced by `namelist_path` in C's fixed
/// keyword order, retaining the original namelist as metadata. Missing child
/// files currently populate `input_errors`, except optional parameter overlays.
/// DH2/DH4 and Green-function read/format/bounds failures return an error immediately.
pub fn parse_expert_mode_files<P: AsRef<Path>>(
    namelist_path: P,
) -> Result<ExpertModeData, ParseError> {
    parse_expert_mode_files_with_opt_trans(namelist_path, true)
}

/// Parse Expert Mode files while explicitly selecting C's OptTrans activation.
///
/// C only reads and activates an `OptTrans` definition when `FlagOptTrans` is
/// enabled by the caller. The default parser preserves Julia's definition-file
/// behavior; C-facing runners should pass `false` unless their `-o` mode is on.
/// When enabled, C v1.5.0 optimizes only the real component of each weight.
pub fn parse_expert_mode_files_with_opt_trans<P: AsRef<Path>>(
    namelist_path: P,
    enable_opt_trans: bool,
) -> Result<ExpertModeData, ParseError> {
    let namelist_path = namelist_path.as_ref();
    let base_dir = namelist_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));

    let namelist_content = read_def_file(namelist_path).map_err(|e| ParseError::Io {
        path: namelist_path.display().to_string(),
        source: e,
    })?;
    let file_list = parse_namelist_content(&namelist_content);

    // C GetFileName checks keyword slots before opening any child definition,
    // including inactive OptTrans entries. Preserve raw metadata separately.
    let mut seen = std::collections::HashSet::new();
    let mut canonical_files = Vec::with_capacity(file_list.len());
    for (kind, filename) in &file_list {
        let canonical = canonical_namelist_keyword(kind);
        if let Some(keyword) = canonical {
            if !seen.insert(keyword) {
                return Err(ParseError::InvalidInput {
                    message: format!("duplicate keyword {keyword} in {}", namelist_path.display()),
                });
            }
        }
        canonical_files.push((canonical.unwrap_or(kind).to_owned(), filename.clone()));
    }

    let mut data = ExpertModeData::new();
    data.namelist = file_list;
    let mut orbital_flags = BTreeMap::new();
    let mut rbm_flags = BTreeMap::new();

    let anti_only = (seen.contains("Orbital") || seen.contains("OrbitalAntiParallel"))
        && !seen.contains("OrbitalGeneral")
        && !seen.contains("OrbitalParallel");
    let mut definitions: Vec<_> = canonical_files.iter().collect();
    definitions.sort_by_key(|(kind, _)| definition_order(kind));
    for (file_type, file_name) in definitions {
        if matches!(file_type.as_str(), "BF" | "BFRange") {
            // BF rows reference BFRange and need all complex declarations.
            continue;
        }
        if !enable_opt_trans && matches!(file_type.as_str(), "OptTrans" | "InOptTrans") {
            continue;
        }
        let full_path = base_dir.join(file_name);
        let required = (data.modpara.grand_canonical && file_type.starts_with("Orbital"))
            || (file_type == "OrbitalGeneral" && data.modpara.nmp_trans < 0)
            || matches!(
                file_type.as_str(),
                "DH2"
                    | "SpinJastrow"
                    | "CoulombIntra"
                    | "CoulombInter"
                    | "Hund"
                    | "Exchange"
                    | "PairHop"
                    | "LocSpin"
                    | "Trans"
                    | "LsTrans"
                    | "LsInterAll"
                    | "InterAll"
                    | "InUpdateWeight"
                    | "TransSym"
                    | "OptTrans"
                    | "QPTrans"
                    | "DoublonHolon2Site"
                    | "DH4"
                    | "DoublonHolon4Site"
                    | "OneBodyG"
                    | "TwoBodyG"
                    | "TwoBodyGEx"
                    | "NBodyG"
                    | "Lattice"
                    | "Twist"
                    | "NBodyInterAll"
                    | "AnomalousTerm"
                    | "AnomalousG"
            );
        if !full_path.is_file() {
            if required {
                return Err(ParseError::InvalidInput {
                    message: format!(
                        "Required {file_type} file not found: {}",
                        full_path.display()
                    ),
                });
            }
            // Julia's parameter overlays are optional, including referenced
            // files that are absent. Their reader handles them after seeding.
            if file_type.starts_with("In") {
                continue;
            }
            tracing::warn!("File not found: {}", full_path.display());
            data.input_errors.push(format!(
                "{file_type} file not found: {}",
                full_path.display()
            ));
            continue;
        }
        if let Err(e) = parse_file_by_type(
            &mut data,
            file_type,
            &full_path,
            &mut orbital_flags,
            &mut rbm_flags,
            anti_only,
        ) {
            // C aborts when GetInfoFromModPara fails (readdef.c:379-384).
            if required || file_type == "ModPara" {
                return Err(ParseError::InvalidInput {
                    message: format!(
                        "Error parsing required {file_type} file {}: {e}",
                        full_path.display()
                    ),
                });
            }
            data.input_errors.push(format!(
                "error parsing {file_type} file {}: {e}",
                full_path.display()
            ));
            tracing::warn!(
                "Error parsing {} file {}: {}",
                file_type,
                full_path.display(),
                e
            );
        }
    }

    // DH and Slater flags need the final projection layout.
    set_dh_opt_flags(&mut data);
    let sizes = data.rbm_section_sizes();
    data.rbm_params
        .resize(sizes.iter().sum(), num_complex::Complex64::new(0.0, 0.0));
    let mut offset = data.projection_layout().n_proj;
    for (name, size) in rbm::SECTION_NAMES.iter().zip(sizes) {
        if size > 0 {
            if let Some((flags, complex)) = rbm_flags.get(*name) {
                utils::opt_flag::set_rbm_opt_flags(&mut data, flags, offset, *complex);
            }
        }
        offset += size;
    }
    // Individual AP/P headers are not the final orbital declaration. C sums
    // every native orbital key before deciding the model mode and local flags.
    if let Some(raw) = utils::opt_flag::raw_orbital_complex_header(&data) {
        for term in &mut data.orbital_terms {
            term.is_complex = raw != 0;
        }
        data.native_complex_declarations
            .insert("Orbitals".to_string(), raw != 0);
    }
    if seen.contains("BF") || seen.contains("BFRange") {
        let path = |name| {
            canonical_files
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, file)| base_dir.join(file))
                .ok_or_else(|| ParseError::InvalidInput {
                    message: "BackFlow requires both BF and BFRange definition files".into(),
                })
        };
        let bf = parsers::backflow::parse(&data, &path("BF")?, &path("BFRange")?)
            .map_err(|message| ParseError::InvalidInput { message })?;
        let start = 2 * offset;
        let end = start + bf.opt_flags.len();
        ensure_optimization_flags_size(&mut data, end);
        data.optimization_flags[start..end].copy_from_slice(&bf.opt_flags);
        data.backflow = Some(bf);
    }
    set_orbital_opt_flags(&mut data, &orbital_flags);
    // C v1.5.0 GetInfoOptTrans activates each real component after all
    // orbital parameters, fixing the old undoubled offsets (#676).
    set_opt_trans_opt_flags(&mut data);
    data.slater_params.resize(
        data.modpara.n_orbital_idx.max(0) as usize,
        num_complex::Complex64::new(0.0, 0.0),
    );

    if data.modpara.grand_canonical {
        if !seen.contains("LocSpin") {
            return Err(ParseError::InvalidInput {
                message: "NGrandCanonical requires LocSpin even when NLocalSpin=0".into(),
            });
        }
        // C JudgeOrbitalMode accepts a General table or an AP table
        // optionally extended by a Parallel table.
        let ap = seen.contains("Orbital") || seen.contains("OrbitalAntiParallel");
        let general = seen.contains("OrbitalGeneral");
        if general == ap || (general && seen.contains("OrbitalParallel")) {
            return Err(ParseError::InvalidInput {
                message: "inconsistent grand-canonical orbital definitions".into(),
            });
        }
    }
    // Mirror the post-parse pass from upstream:
    //   - If only `OrbitalAntiParallel` is parsed, the orbital mode stays
    //     at 0; if both AP and P appear, switch to general mode.
    if data.i_flg_orbital_general == 0
        && data.i_flg_orbital_anti_parallel == 1
        && data.i_flg_orbital_parallel == 1
    {
        data.i_flg_orbital_general = 1;
    }

    parsers::grand_canonical::validate(&data)
        .map_err(|message| ParseError::InvalidInput { message })?;

    // C readdef.c:703-707: general orbitals have no spin projection, so C
    // replaces NSPGaussLeg > 1 by 1 with a warning before allocating the
    // quantum-projection weights.
    if data.i_flg_orbital_general == 1 && data.modpara.nsp_gauss_leg > 1 {
        if data.modpara.lanczos_mode > 0 {
            return Err(ParseError::InvalidInput {
                message: "FSZ Lanczos requires NSPGaussLeg <= 1".into(),
            });
        }
        tracing::warn!(
            "NSPGaussLeg ({}) must be 0 or 1 when orbital is general; NSPGaussLeg set as 1",
            data.modpara.nsp_gauss_leg
        );
        data.modpara.nsp_gauss_leg = 1;
    }

    // Julia builds the lookup matrices after judging the orbital mode,
    // before initialization and runtime projection-count normalization.
    if !data.orbital_terms.is_empty() {
        data.ensure_orbital_idx_matrix();
    }

    // C v1.5.0 CalcNCond counts localized spins as particles in a pair orbital.
    let p = &mut data.modpara;
    if !p.grand_canonical && p.ncond != -1 {
        let total = i128::from(p.nlocspin) + i128::from(p.ncond);
        if p.ncond < 0 || total % 2 != 0 {
            return Err(ParseError::InvalidInput {
                message: "NCond must be nonnegative and NLocalSpin + NCond must be even.".into(),
            });
        }
        p.nelec = (total / 2) as i64;
    }

    validate_projected_updates(&data).map_err(|message| ParseError::InvalidInput { message })?;
    validate_update_weights(&data).map_err(|message| ParseError::InvalidInput { message })?;
    data.canonicalize_green_two_ex();
    // BFValidateFszDefinitionDetails includes one-body factors derived from
    // TwoBodyGEx and needs the resolved orbital mode and optimization flags.
    validate_backflow(&data).map_err(|message| ParseError::InvalidInput { message })?;

    Ok(data)
}

/// C 1.5.0 readdef.c rejects incompatible sectors before sampling.
/// `nelec` is a pair count, including in the FSZ representation.
pub fn validate_projected_updates(data: &ExpertModeData) -> Result<(), String> {
    let p = &data.modpara;
    let path = p.nex_update_path;
    if !matches!(path, 4..=6) {
        return Ok(());
    }
    let reason = if p.nlocspin != 0 || data.locspin_terms.iter().any(|term| term.spin_value != 0) {
        "requires NLocalSpin=0"
    } else if data.backflow.is_some() {
        "does not support BackFlow"
    } else if data.has_rbm_terms()
        || data.rbm_section_sizes().iter().any(|&n| n != 0)
        || data.namelist.iter().any(|(key, _)| {
            parsers::rbm::SECTION_NAMES
                .iter()
                .any(|name| name.eq_ignore_ascii_case(key))
        })
    {
        "does not support RBM"
    } else if p.nelec <= 0 {
        "requires Ne > 0"
    } else if path == 4 && 2 * i128::from(p.nelec) >= i128::from(p.nsite) {
        "requires 2*Ne < Nsite"
    } else if path == 5 && 2 * i128::from(p.nelec) > i128::from(p.nsite) {
        "requires 2*Ne <= Nsite"
    } else if path == 6 && data.i_flg_orbital_general != 0 {
        "does not support OrbitalGeneral (FSZ)"
    } else if path == 6 && p.nelec >= p.nsite {
        "requires Ne < Nsite"
    } else {
        return Ok(());
    };
    Err(format!("NExUpdatePath={path} {reason}"))
}

/// Supported C filename-keyword slots in native enum order (readdef.h).
const C_NAMELIST_KEYWORDS: &[&str] = &[
    "ModPara",
    "LocSpin",
    "Trans",
    "CoulombIntra",
    "CoulombInter",
    "Hund",
    "PairHop",
    "Exchange",
    "Gutzwiller",
    "Jastrow",
    "SpinJastrow",
    "DH2",
    "DH4",
    "ChargeRBM_HiddenLayer",
    "ChargeRBM_PhysLayer",
    "ChargeRBM_PhysHidden",
    "SpinRBM_HiddenLayer",
    "SpinRBM_PhysLayer",
    "SpinRBM_PhysHidden",
    "GeneralRBM_HiddenLayer",
    "GeneralRBM_PhysLayer",
    "GeneralRBM_PhysHidden",
    "Orbital",
    "OrbitalAntiParallel",
    "OrbitalParallel",
    "OrbitalGeneral",
    "TransSym",
    "InUpdateWeight",
    "InGutzwiller",
    "InJastrow",
    "InSpinJastrow",
    "InDH2",
    "InDH4",
    "InChargeRBM_HiddenLayer",
    "InChargeRBM_PhysLayer",
    "InChargeRBM_PhysHidden",
    "InSpinRBM_HiddenLayer",
    "InSpinRBM_PhysLayer",
    "InSpinRBM_PhysHidden",
    "InGeneralRBM_HiddenLayer",
    "InGeneralRBM_PhysLayer",
    "InGeneralRBM_PhysHidden",
    "InOrbital",
    "InOrbitalAntiParallel",
    "InOrbitalParallel",
    "InOrbitalGeneral",
    "OneBodyG",
    "TwoBodyG",
    "TwoBodyGEx",
    "NBodyG",
    "Lattice",
    "Twist",
    "InterAll",
    "NBodyInterAll",
    "OptTrans",
    "InOptTrans",
    "LsTrans",
    "LsInterAll",
    "BF",
    "BFRange",
    "AnomalousTerm",
    "AnomalousG",
];

/// ModPara precedes dimensions; AP precedes P regardless of namelist order.
fn definition_order(kind: &str) -> usize {
    let canonical = canonical_namelist_keyword(kind).unwrap_or(kind);
    C_NAMELIST_KEYWORDS
        .iter()
        .position(|&keyword| keyword == canonical)
        .unwrap_or(usize::MAX)
}

// Native CheckWords is ASCII case-insensitive. Legacy aliases are architecture
// extensions, not spellings accepted by the native C filename table.
pub(crate) fn canonical_namelist_keyword(kind: &str) -> Option<&'static str> {
    for (alias, canonical) in [
        ("DoublonHolon2Site", "DH2"),
        ("DoublonHolon4Site", "DH4"),
        ("QPTrans", "TransSym"),
    ] {
        if kind.eq_ignore_ascii_case(alias) {
            return Some(canonical);
        }
    }
    C_NAMELIST_KEYWORDS
        .iter()
        .copied()
        .find(|keyword| kind.eq_ignore_ascii_case(keyword))
}

// C readdef.c GetInfoOneBodyG/GetInfoTwoBodyG/GetInfoTwoBodyGEx check every
// site against Nsite and require the declared number of records. Perform the
// supported-input checks before publishing any parsed Green section. Typed
// spins and malformed-integer rejection are Rust safety rules, not claims
// about C's unchecked sscanf or out-of-bounds indirect lookup behavior.
fn validate_green_definition(
    path: &Path,
    family: &str,
    nsite: i64,
    fields: usize,
) -> io::Result<usize> {
    let content = read_def_file(path)?;
    let lines: Vec<_> = content.lines().collect();
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let count = lines
        .get(1)
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<i32>().ok())
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| invalid(format!("{family}: missing or invalid declared row count")))?;
    if count == 0 && lines.len() <= 5 {
        return Ok(0);
    }
    let mut actual = 0;
    for (index, line) in lines.iter().enumerate().skip(5) {
        let cleaned = utils::file::clean_line(line);
        let tokens = utils::file::split_def_line(cleaned);
        if tokens.len() < fields {
            return Err(invalid(format!(
                "{family} line {}: expected at least {fields} integer fields",
                index + 1
            )));
        }
        for (column, token) in tokens.iter().take(fields).enumerate() {
            let value = token.parse::<i64>().map_err(|_| {
                invalid(format!(
                    "{family} line {}: invalid integer field {}",
                    index + 1,
                    column + 1
                ))
            })?;
            if column % 2 == 0 && (value < 0 || value >= nsite) {
                return Err(invalid(format!(
                    "{family} line {}: site{} ({value}) out of range [0, {})",
                    index + 1,
                    column / 2 + 1,
                    nsite
                )));
            }
            if column % 2 == 1 && !(0..=1).contains(&value) {
                return Err(invalid(format!(
                    "{family} line {}: Rust typed spin must be 0 or 1",
                    index + 1
                )));
            }
        }
        actual += 1;
    }
    if actual != count {
        return Err(invalid(format!(
            "{family}: declared row count {count}, got {actual}"
        )));
    }
    Ok(count)
}

type RbmFlags = BTreeMap<String, (BTreeMap<i64, i64>, bool)>;

fn parse_file_by_type(
    data: &mut ExpertModeData,
    file_type: &str,
    path: &Path,
    orbital_flags: &mut BTreeMap<i64, i64>,
    rbm_flags: &mut RbmFlags,
    anti_only: bool,
) -> io::Result<()> {
    // Capture only the header returned by the same successful family reader.
    // No second path read and no fallback0 for malformed consumed values.
    let mut complex_header = None;
    match file_type {
        "ModPara" => {
            data.modpara = modpara::parse_modpara_def(path)?;
        }
        "LocSpin" => {
            let definition = locspin::parse_locspin_definition(path, data.modpara.nsite)?;
            data.modpara.nlocspin = definition.nlocal_spin;
            data.locspin_terms = definition.terms;
        }
        "Lattice" => {
            data.lattice = Some(lattice_twist::parse_lattice(
                &read_def_file(path)?,
                data.modpara.nsite.max(0) as usize,
            )?);
        }
        "Twist" => {
            data.twist = lattice_twist::parse_twist(
                &read_def_file(path)?,
                data.modpara.nsite.max(0) as usize,
            )?;
            if !data.twist.is_empty() && data.lattice.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Twist requires a Lattice definition",
                ));
            }
        }
        "LsTrans" => {
            data.ls_transfer_terms =
                parsers::trans::parse_trans_definition(path, data.modpara.nsite)?;
        }
        "LsInterAll" => {
            data.ls_inter_all_terms = interall::parse_interall_def(path, data.modpara.nsite, 0)?;
        }
        "Trans" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::Transfer, path)?;
        }
        "InUpdateWeight" => {
            data.update_weights = Some(parsers::update_weight::read(path)?);
        }
        "CoulombIntra" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::CoulombIntra, path)?;
        }
        "CoulombInter" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::CoulombInter, path)?;
        }
        "Hund" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::Hund, path)?;
        }
        "Exchange" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::Exchange, path)?;
        }
        "PairHop" => {
            load_hamiltonian_definition(data, HamiltonianDefinitionKind::PairHop, path)?;
        }
        "InterAll" => {
            // The GC anti-parallel reader validates Sz over the whole
            // interaction, including canceling spin-flip bilinears.
            let pair_constraint = if data.modpara.grand_canonical {
                -1
            } else {
                data.modpara.two_sz
            };
            data.inter_all_terms =
                interall::parse_interall_def(path, data.modpara.nsite, pair_constraint)?;
        }
        "DH2" | "DoublonHolon2Site" => {
            let section = doublon_holon::parse_doublon_holon_2site_def(path, data.modpara.nsite)?;
            let definition = section.data.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Failed to parse DH2 file '{}': {}",
                        path.display(),
                        section.error_message
                    ),
                )
            })?;
            complex_header = Some(("DH2", definition.complex_type));
            data.doublon_holon_2site_indices = definition.indices;
            data.doublon_holon_2site_complex = definition.is_complex;
            data.doublon_holon_2site_params =
                vec![num_complex::Complex64::new(0.0, 0.0); definition.opt_flags.len()];
            data.doublon_holon_2site_opt_flags = definition.opt_flags;
        }
        "DH4" | "DoublonHolon4Site" => {
            let section = doublon_holon::parse_doublon_holon_4site_def(path, data.modpara.nsite)?;
            let definition = section.data.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Failed to parse DH4 file '{}': {}",
                        path.display(),
                        section.error_message
                    ),
                )
            })?;
            complex_header = Some(("DH4", definition.complex_type));
            data.doublon_holon_4site_indices = definition.indices;
            data.doublon_holon_4site_complex = definition.is_complex;
            data.doublon_holon_4site_params =
                vec![num_complex::Complex64::new(0.0, 0.0); definition.opt_flags.len()];
            data.doublon_holon_4site_opt_flags = definition.opt_flags;
        }
        "Gutzwiller" => {
            let content = read_def_file(path)?;
            let section = gutzwiller::parse_gutzwiller_content(&content, data.modpara.nsite)?;
            complex_header = Some(("Gutzwiller", section.complex_type));
            data.gutzwiller_terms = section.terms;
            data.n_gutzwiller_idx = section.n_gutzwiller_idx;
            set_projection_opt_flags(
                data,
                &section.opt_flags,
                &BTreeMap::new(),
                section.is_complex,
                false,
            );
            if !section.site_idx_map.is_empty() {
                let max_site = *section
                    .site_idx_map
                    .keys()
                    .max()
                    .expect("site_idx_map is non-empty");
                let mut idx_vec = vec![0i64; (max_site as usize) + 1];
                for (site, idx) in section.site_idx_map.iter() {
                    idx_vec[*site as usize] = *idx;
                }
                data.gutzwiller_idx = idx_vec;
            }
        }
        "Jastrow" => {
            let content = read_def_file(path)?;
            let section = jastrow::parse_jastrow_content(&content, data.modpara.nsite)?;
            complex_header = Some(("Jastrow", section.complex_type));
            data.jastrow_terms = section.terms;
            data.n_jastrow_idx = section.n_jastrow_idx;
            set_projection_opt_flags(
                data,
                &BTreeMap::new(),
                &section.opt_flags,
                false,
                section.is_complex,
            );
            data.jastrow_idx = section.idx_matrix;
        }
        "SpinJastrow" => {
            // C 1.5.0 uses GetInfoJastrow with a real correlation header.
            let section =
                jastrow::parse_jastrow_content(&read_def_file(path)?, data.modpara.nsite)?;
            if section.complex_type != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SpinJastrow requires ComplexType 0",
                ));
            }
            data.spinjastrow_params =
                vec![num_complex::Complex64::ZERO; section.n_jastrow_idx as usize];
            let nsite = section.idx_matrix.len();
            data.spinjastrow_idx = (0..nsite)
                .flat_map(|col| section.idx_matrix.iter().map(move |row| row[col]))
                .collect();
            let layout = data.projection_layout();
            ensure_optimization_flags_size(data, 2 * layout.n_proj);
            for (index, flag) in section.opt_flags {
                let component = 2 * (layout.spinjastrow_offset + index as usize);
                data.optimization_flags[component] = flag;
                data.optimization_flags[component + 1] = 0;
            }
        }
        "Orbital" | "OrbitalAntiParallel" => {
            let section = if data.modpara.grand_canonical && anti_only {
                if data.i_flg_orbital_anti_parallel != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "GC anti-parallel orbital aliases must not be duplicated",
                    ));
                }
                orbital::parse_gc_anti(path, data.modpara.nsite, data.modpara.nmp_trans < 0)?
            } else {
                orbital::parse_orbital_def(
                    path,
                    data.modpara.nsite,
                    orbital::OrbitalKind::AntiParallel,
                )?
            };
            // Native Orbital and OrbitalAntiParallel are distinct KW indices.
            complex_header = Some((file_type, section.complex_type));
            data.orbital_terms = section.terms.clone();
            data.i_flg_orbital_anti_parallel = 1;
            data.modpara.n_orbital_idx = section.n_orbital_idx;
            data.n_orbital_anti_parallel = data.modpara.n_orbital_idx;
            orbital_flags.extend(section.opt_flags);
        }
        "OrbitalParallel" => {
            let section = orbital::parse_orbital_def(
                path,
                data.modpara.nsite,
                orbital::OrbitalKind::Parallel,
            )?;
            complex_header = Some((file_type, section.complex_type));
            // Interleave with the existing (anti-parallel) orbital list.
            let n_orbital_ap = data.n_orbital_anti_parallel;
            for term in &section.terms {
                let up = OrbitalTerm {
                    idx: n_orbital_ap + 2 * term.idx,
                    ..*term
                };
                let down = OrbitalTerm {
                    idx: n_orbital_ap + 2 * term.idx + 1,
                    ..*term
                };
                data.orbital_terms.push(up);
                data.orbital_terms.push(down);
            }
            data.i_flg_orbital_parallel = 1;
            data.modpara.n_orbital_idx = n_orbital_ap + 2 * section.n_orbital_idx;
            for (idx, flag) in section.opt_flags {
                orbital_flags.insert(n_orbital_ap + 2 * idx, flag);
                orbital_flags.insert(n_orbital_ap + 2 * idx + 1, flag);
            }
        }
        "OrbitalGeneral" => {
            let section = orbital::parse_orbital_def(
                path,
                data.modpara.nsite,
                if data.modpara.nmp_trans < 0 {
                    orbital::OrbitalKind::GeneralAntiperiodic
                } else {
                    orbital::OrbitalKind::General
                },
            )?;
            complex_header = Some((file_type, section.complex_type));
            data.modpara.n_orbital_idx = section.n_orbital_idx;
            data.orbital_terms = section.terms;
            data.i_flg_orbital_general = 1;
            orbital_flags.extend(section.opt_flags);
        }
        kind if rbm::SECTION_NAMES.contains(&kind) => {
            let index = rbm::SECTION_NAMES
                .iter()
                .position(|&name| name == kind)
                .unwrap();
            let hidden = [
                data.modpara.nneuron_charge,
                data.modpara.nneuron_spin,
                data.modpara.nneuron_general,
            ][index % 3];
            let section =
                rbm::parse_rbm_content(&read_def_file(path)?, index, data.modpara.nsite, hidden)?;
            data.rbm_section_widths[index] = section.width;
            let complex = section.complex_type > 0;
            complex_header = Some((kind, section.complex_type));
            let zero = num_complex::Complex64::new(0.0, 0.0);
            match index {
                0 => {
                    data.charge_rbm_phys_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::ChargeRBMPhysLayerTerm {
                            site: v[0],
                            idx: v[1],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                1 => {
                    data.spin_rbm_phys_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::SpinRBMPhysLayerTerm {
                            site: v[0],
                            idx: v[1],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                2 => {
                    data.general_rbm_phys_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::GeneralRBMPhysLayerTerm {
                            site: v[0],
                            spin: v[1],
                            idx: v[2],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                3 => {
                    data.charge_rbm_hidden_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::ChargeRBMHiddenLayerTerm {
                            site: v[0],
                            idx: v[1],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                4 => {
                    data.spin_rbm_hidden_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::SpinRBMHiddenLayerTerm {
                            site: v[0],
                            idx: v[1],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                5 => {
                    data.general_rbm_hidden_layer_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::GeneralRBMHiddenLayerTerm {
                            site: v[0],
                            idx: v[1],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                6 => {
                    data.charge_rbm_phys_hidden_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::ChargeRBMPhysHiddenTerm {
                            site1: v[0],
                            site2: v[1],
                            idx: v[2],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                7 => {
                    data.spin_rbm_phys_hidden_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::SpinRBMPhysHiddenTerm {
                            site1: v[0],
                            site2: v[1],
                            idx: v[2],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                8 => {
                    data.general_rbm_phys_hidden_terms = section
                        .mappings
                        .iter()
                        .map(|v| types::GeneralRBMPhysHiddenTerm {
                            site1: v[0],
                            spin: v[1],
                            site2: v[2],
                            idx: v[3],
                            value: zero,
                            is_complex: complex,
                        })
                        .collect()
                }
                _ => unreachable!(),
            }
            rbm_flags.insert(file_type.to_owned(), (section.opt_flags, complex));
        }
        "AnomalousTerm" | "AnomalousG" => {
            parsers::grand_canonical::read(data, path, file_type)?;
        }
        "NBodyG" | "NBodyInterAll" => {
            parsers::nbody::read(data, path, file_type)?;
        }
        "OneBodyG" => {
            let count = validate_green_definition(path, file_type, data.modpara.nsite, 4)?;
            data.green_one_terms = if count == 0 {
                Vec::new()
            } else {
                green::parse_green_one_def(path)?
            };
        }
        "TwoBodyG" => {
            let count = validate_green_definition(path, file_type, data.modpara.nsite, 8)?;
            data.green_two_terms = if count == 0 {
                Vec::new()
            } else {
                green::parse_green_two_def(path)?
            };
        }
        "TwoBodyGEx" => {
            let count = validate_green_definition(path, file_type, data.modpara.nsite, 8)?;
            data.green_two_ex_terms = if count == 0 {
                Vec::new()
            } else {
                green::parse_green_two_ex_def(path)?
            };
        }
        "TransSym" | "QPTrans" => {
            let section = if data
                .namelist
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("BF"))
            {
                qptrans::parse_backflow_qptrans_def(
                    path,
                    data.modpara.nsite,
                    data.modpara.nmp_trans < 0,
                )?
            } else {
                qptrans::parse_qptrans_def(path, data.modpara.nsite)?
            };
            data.n_qp_trans = section.n_qp_trans;
            data.qp_trans_entries = section.entries;
            data.para_qp_trans = data.qp_trans_entries.iter().map(|e| e.weight).collect();
            if data.n_qp_trans > 0
                && data.modpara.nsite > 0
                && (data.qp_opt_trans.is_empty() || data.qp_opt_trans_sgn.is_empty())
            {
                let count = data.n_qp_opt_trans.max(1) as usize;
                data.qp_opt_trans = vec![(0..data.modpara.nsite).collect(); count];
                data.qp_opt_trans_sgn = vec![vec![1; data.modpara.nsite as usize]; count];
            }
        }
        "OptTrans" => opttrans::parse_opttrans_def(data, path)?,
        _ => {
            // Unknown / not-yet-supported keyword.
            // Silently skip to match the upstream `@warn`-only policy.
            tracing::debug!("unknown namelist keyword: {}", file_type);
        }
    }
    if let Some((key, header)) = complex_header {
        data.native_complex_headers.insert(key.to_string(), header);
        let (group, declaration) = match key {
            "DH2" => (key, data.doublon_holon_2site_complex),
            "DH4" => (key, data.doublon_holon_4site_complex),
            "Gutzwiller" => (key, data.gutzwiller_terms.iter().any(|t| t.is_complex)),
            "Jastrow" => (key, data.jastrow_terms.iter().any(|t| t.is_complex)),
            k if rbm::SECTION_NAMES.contains(&k) => (key, header > 0),
            _ => ("Orbitals", data.orbital_terms.iter().any(|t| t.is_complex)),
        };
        data.native_complex_declarations
            .insert(group.to_string(), declaration);
    }
    Ok(())
}

/// C-parity defaults that occur in more than one upstream Julia file.
///
/// Centralised here so a typo can't desynchronise the parser, the
/// optimizer, and the quadrature module independently.
pub mod c_const {
    /// `1.0 / 2^32`. Used to convert a `u32` SFMT draw to `[0, 1)`.
    pub const RNG_REAL2_INV: f64 = 1.0 / 4_294_967_296.0;

    /// Maximum Slater-parameter amplitude (`D_AmpMax` in `parameter.c`).
    pub const D_AMP_MAX: f64 = 4.0;

    /// Gauss–Legendre Newton–Raphson convergence threshold.
    pub const GAUSSLEG_EPS: f64 = 5.0e-14;
}

#[cfg(test)]
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;

#[cfg(test)]
mod namelist_keyword_tests {
    use super::{canonical_namelist_keyword, C_NAMELIST_KEYWORDS};

    #[test]
    fn native_slots_and_legacy_aliases_have_exact_case_insensitive_identity() {
        assert_eq!(C_NAMELIST_KEYWORDS.len(), 62);
        for keyword in C_NAMELIST_KEYWORDS {
            assert_eq!(canonical_namelist_keyword(keyword), Some(*keyword));
            assert_eq!(
                canonical_namelist_keyword(&keyword.to_ascii_lowercase()),
                Some(*keyword)
            );
            assert_eq!(
                canonical_namelist_keyword(&keyword.to_ascii_uppercase()),
                Some(*keyword)
            );
        }
        for (alias, native) in [
            ("DoublonHolon2Site", "DH2"),
            ("DoublonHolon4Site", "DH4"),
            ("QPTrans", "TransSym"),
        ] {
            assert_eq!(canonical_namelist_keyword(alias), Some(native));
            assert_eq!(
                canonical_namelist_keyword(&alias.to_ascii_lowercase()),
                Some(native)
            );
            assert_eq!(
                canonical_namelist_keyword(&alias.to_ascii_uppercase()),
                Some(native)
            );
        }
        for unknown in ["", "ModParaExtra", "NotACKeyword", "ＭodPara"] {
            assert_eq!(canonical_namelist_keyword(unknown), None);
        }
        assert_ne!(
            canonical_namelist_keyword("Orbital"),
            canonical_namelist_keyword("OrbitalAntiParallel")
        );
    }
}
