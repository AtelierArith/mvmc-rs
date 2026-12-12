//! The first-Lanczos keys of mVMC develop `98478590` (#743): `NLanczosStep`,
//! `NLanczosEstimatorMode`, `DLanczosGuideEps` and `NLanczosSupportMode`. The parser reads
//! them as develop does (readdef.c:3271-3281, :3319-3320, :3357-3359) and rejects the values
//! develop rejects (readdef.c:1189-1215, :1414-1417, lanczos2_contract.c:97-108).
//! Values develop accepts but Rust does not run are rejected by `mvmc_core::validation`.

use mvmc_expert_parsers::parsers::modpara::parse_modpara_content;
use mvmc_expert_parsers::ModParaParameters;

const HEADER: &str =
    "-\nModel_Parameters 0\n-\nVMC_Cal_Parameters\n-\nCDataFileHead zvo\nCParaFileHead zqp\n-\n";

fn parse(lines: &str) -> std::io::Result<ModParaParameters> {
    parse_modpara_content(&format!("{HEADER}{lines}"))
}

#[test]
fn absent_keys_take_develop_defaults() {
    let p = parse("NVMCCalMode 1\n").unwrap();
    assert_eq!(p.lanczos_step, 1);
    assert_eq!(p.lanczos_estimator_mode, 0);
    assert_eq!(p.lanczos_guide_eps, 0.0);
    assert_eq!(p.lanczos_support_mode, 0);
    let d = ModParaParameters::default();
    assert_eq!(
        (
            d.lanczos_step,
            d.lanczos_estimator_mode,
            d.lanczos_support_mode
        ),
        (1, 0, 0)
    );
    assert_eq!(d.lanczos_guide_eps, 0.0);
}

#[test]
fn accepted_values_are_stored() {
    let p = parse(
        "NVMCCalMode 1\nNLanczosMode 1\nNLanczosStep 2\nNLanczosEstimatorMode 1\n\
         NLanczosSupportMode 1\n",
    )
    .unwrap();
    assert_eq!(p.lanczos_step, 2);
    assert_eq!(p.lanczos_estimator_mode, 1);
    assert_eq!(p.lanczos_support_mode, 1);
    // C CheckWords is case-insensitive.
    let p = parse("nlanczossupportmode 1\nNLANCZOSSTEP 1\n").unwrap();
    assert_eq!((p.lanczos_support_mode, p.lanczos_step), (1, 1));
    let p = parse("NVMCCalMode 1\nNLanczosMode 1\nDLanczosGuideEps 1e-6\n").unwrap();
    assert_eq!(p.lanczos_guide_eps, 1e-6);
}

#[test]
fn second_step_requires_energy_physcal_and_the_two_supported_update_paths() {
    let base = "NVMCCalMode 1\nNLanczosMode 1\nNLanczosStep 2\n";
    for path in [0, 2] {
        let p = parse(&format!("{base}NExUpdatePath {path}\n")).unwrap();
        assert_eq!((p.lanczos_step, p.nex_update_path), (2, path));
    }
    for (change, message) in [
        ("NLanczosMode 0", "requires NLanczosMode=1"),
        ("NLanczosMode 2", "requires NLanczosMode=1"),
        ("NVMCCalMode 0", "requires NVMCCalMode=1"),
        ("NExUpdatePath 1", "supports NExUpdatePath=0"),
        ("NExUpdatePath 3", "supports NExUpdatePath=0"),
        ("reweight 1", "does not support reweight"),
        ("DLanczosGuideEps 1e-6", "NLanczosStep=1"),
    ] {
        let error = parse(&format!("{base}{change}\n")).unwrap_err().to_string();
        assert!(error.contains(message), "{change}: {error}");
    }
}

#[test]
fn values_develop_rejects_are_errors() {
    for (lines, message) in [
        // develop stores any value but 1 and 2 as 0 (fractions are not truncated).
        ("NLanczosStep 1.5\n", "NLanczosStep must be 1 or 2"),
        ("NLanczosStep 3\n", "NLanczosStep must be 1 or 2"),
        ("NLanczosStep 0\n", "NLanczosStep must be 1 or 2"),
        (
            "NLanczosEstimatorMode 2\n",
            "NLanczosEstimatorMode must be 0 or 1 (got -1).",
        ),
        (
            "NLanczosEstimatorMode 0.5\n",
            "NLanczosEstimatorMode must be 0 or 1 (got -1).",
        ),
        (
            "NLanczosSupportMode 2\n",
            "NLanczosSupportMode must be 0 or 1.",
        ),
        (
            "NLanczosSupportMode -1\n",
            "NLanczosSupportMode must be 0 or 1.",
        ),
        (
            "DLanczosGuideEps -1\n",
            "DLanczosGuideEps must be a finite non-negative number",
        ),
        (
            "DLanczosGuideEps nan\n",
            "DLanczosGuideEps must be a finite non-negative number",
        ),
        (
            "DLanczosGuideEps 1e-6\n",
            "DLanczosGuideEps > 0 requires NVMCCalMode=1, NLanczosMode=1",
        ),
    ] {
        let error = parse(lines).unwrap_err().to_string();
        assert!(error.contains(message), "{lines:?}: {error}");
    }
}
