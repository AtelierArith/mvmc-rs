//! C 1.5.0 controls for the independent final chain. Three physical
//! representations trigger Julia-mVMC #140. Use the equivalent compact
//! operator for those expectations and preserve the original term count.
use std::path::PathBuf;
pub struct Case {
    pub name: &'static str,
    pub dir: PathBuf,
    pub restart: PathBuf,
    pub control: PathBuf,
}
pub fn cases() -> impl Iterator<Item = Case> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    [
        ("krylov_1165", &["clean", "hollow", "resolved", "same"][..]),
        (
            "krylov_1166",
            &["split", "spectator", "zero", "directed", "asymmetric"][..],
        ),
        (
            "krylov_1167",
            &[
                "scaled",
                "mixed",
                "near_scaled",
                "near_mixed",
                "compact",
                "balanced",
            ][..],
        ),
    ]
    .into_iter()
    .flat_map(|(fixture, names)| names.iter().map(move |&name| (fixture, name)))
    .map(move |(fixture, name)| {
        let dir = root.join(fixture).join(name);
        let control = match name {
            "scaled" | "mixed" => root.join("krylov_1165/clean"),
            "balanced" => root.join("krylov_1167/compact"),
            _ => dir.clone(),
        };
        let restart = if matches!(name, "balanced" | "compact") {
            dir.join("initial.def")
        } else {
            root.join("lanczos2_809/real/zqp_opt.dat")
        };
        Case {
            name,
            dir,
            control,
            restart,
        }
    })
}
