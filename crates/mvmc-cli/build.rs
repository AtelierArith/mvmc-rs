//! Embed the repository revision when building from a checkout.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
}
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../");
    // git may be absent in a source archive or a mounted worktree.
    for name in ["HEAD", "index", "packed-refs"]
        .into_iter()
        .map(String::from)
        .chain(git(&["symbolic-ref", "-q", "HEAD"]))
    {
        if let Some(path) = git(&["rev-parse", "--git-path", &name]) {
            if std::path::Path::new(&path).exists() {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }
    let Some(hash) = git(&["rev-parse", "--short=8", "HEAD"]) else {
        return;
    };
    let suffix = if git(&[
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules",
        "--",
        "..",
    ])
    .is_some_and(|s| !s.is_empty())
    {
        "-dirty"
    } else {
        ""
    };
    println!("cargo:rustc-env=MVMC_RS_REVISION={hash}{suffix}");
}
