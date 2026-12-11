//! The public loader rejects malformed, missing and duplicate PairHop files.
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/pairhop")
}

struct InputDirectory(PathBuf);
impl InputDirectory {
    fn new() -> Self {
        for attempt in 0.. {
            let directory = std::env::temp_dir().join(format!(
                "issue184-pairhop-component-{}-{attempt}",
                std::process::id()
            ));
            match std::fs::create_dir(&directory) {
                Ok(()) => return Self(directory),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("exclusive PairHop input: {error}"),
            }
        }
        unreachable!()
    }
}
impl Drop for InputDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn loader_reports_duplicate_invalid_and_missing_pairhop_files() {
    for name in ["namelist_replace.def", "namelist_invalid.def"] {
        let error = mvmc_expert_parsers::parse_expert_mode_files(root().join(name)).unwrap_err();
        let mvmc_expert_parsers::ParseError::InvalidInput { message } = error else {
            panic!("duplicate keyword must be InvalidInput: {error:?}");
        };
        assert!(message.contains("duplicate keyword PairHop"), "{message}");
    }
    let directory = (0..)
        .find_map(|attempt| {
            let directory = std::env::temp_dir().join(format!(
                "issue184-pairhop-invalid-{}-{attempt}",
                std::process::id()
            ));
            match std::fs::create_dir(&directory) {
                Ok(()) => Some(directory),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(error) => panic!("exclusive invalid PairHop input: {error}"),
            }
        })
        .unwrap();
    std::fs::write(
        directory.join("namelist.def"),
        format!(
            "ModPara {}\nPairHop {}\nOrbital {}\n",
            root().join("../interall/modpara.def").display(),
            root().join("invalid.def").display(),
            root().join("../interall/orbital.def").display()
        ),
    )
    .unwrap();
    // Actual loader diagnostics, from a valid single-keyword filename list.
    let invalid =
        mvmc_expert_parsers::parse_expert_mode_files(directory.join("namelist.def")).unwrap_err();
    std::fs::remove_dir_all(directory).unwrap();
    let mvmc_expert_parsers::ParseError::InvalidInput { message } = invalid else {
        panic!("invalid PairHop must be InvalidInput: {invalid:?}");
    };
    assert!(
        message.contains("Error parsing required PairHop"),
        "{message}"
    );
    let missing = mvmc_expert_parsers::parse_expert_mode_files(root().join("namelist_missing.def"))
        .unwrap_err();
    let mvmc_expert_parsers::ParseError::InvalidInput { message } = missing else {
        panic!("missing PairHop must be InvalidInput: {missing:?}");
    };
    assert!(
        message.contains("Required PairHop file not found"),
        "{message}"
    );
}

#[test]
fn public_loader_rejects_archived_count_one_seven_row_component_input() {
    let content = std::fs::read_to_string(root().join("parser_cases.def")).unwrap();
    assert_eq!(content.lines().nth(1), Some("NPairHopp 1"));
    assert_eq!(content.lines().skip(5).count(), 7);
    // Minimal valid filename list isolates PairHop rejection from archived
    // orbital definitions. The original helper source is used verbatim.
    let directory = InputDirectory::new();
    let namelist = directory.0.join("namelist.def");
    std::fs::write(
        &namelist,
        format!(
            "ModPara {}\nPairHop {}\n",
            root().join("../interall/modpara.def").display(),
            root().join("parser_cases.def").display()
        ),
    )
    .unwrap();
    let error = mvmc_expert_parsers::parse_expert_mode_files(&namelist).unwrap_err();
    let mvmc_expert_parsers::ParseError::InvalidInput { message } = error else {
        panic!("unsupported archived PairHop file must be InvalidInput: {error:?}");
    };
    assert!(
        message.contains("Error parsing required PairHop"),
        "{message}"
    );
    assert!(message.contains("excess records"), "{message}");
}
