//! Archived Julia bodies in the historical helper and C v1.5.0 required input.
#[path = "../../../tests/support/historical_orbital_model.rs"]
mod historical_orbital_model;
#[path = "../../../tests/support/numerical_comparison.rs"]
mod numerical_comparison;
use std::path::{Path, PathBuf};

use historical_orbital_model::historical_interall_model::parse_interall_def;
use historical_orbital_model::historical_kernel_model as parse_expert_mode_files;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/interall")
}

#[test]
fn historical_model_replaces_repeated_sections_and_missing_definitions_fail() {
    let data = parse_expert_mode_files(root().join("namelist.def")).unwrap();
    assert!(data.input_errors.is_empty());
    assert_eq!(
        data.inter_all_terms,
        parse_interall_def(root().join("parser_cases.def")).unwrap()
    );
    let replaced = parse_expert_mode_files(root().join("namelist_replace.def")).unwrap();
    assert!(replaced.input_errors.is_empty());
    assert_eq!(
        replaced.inter_all_terms,
        parse_interall_def(root().join("replace.def")).unwrap()
    );
    let missing = parse_expert_mode_files(root().join("namelist_missing.def")).unwrap_err();
    assert!(missing.contains("InterAll file not found"));
}
