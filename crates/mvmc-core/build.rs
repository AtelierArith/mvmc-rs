fn main() {
    // Recorded in benchmark/validation metadata (`accel_validation::BenchMetadata`).
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let version = std::process::Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "rustc unknown".to_string());
    println!("cargo:rustc-env=MVMC_RS_RUSTC_VERSION={version}");
    // The resolved tenferro version, read from the workspace lock so the metadata cannot go
    // stale when the dependency is bumped.
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let tenferro = locked_version("../../Cargo.lock", "tenferro-tensor")
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MVMC_RS_TENFERRO_VERSION={tenferro}");
    // Link a BLAS/LAPACK provider (LP64) for CG dgemv_ and direct-SR dpotrf_ / dpotrs_.
    // `MVMC_BLAS_PROVIDER` selects it at the binary leaf (openblas by default; accelerate,
    // mkl, netlib; see build_support/blas_provider.rs and the manual's build chapter).
    //
    // Julia uses OpenBLAS with the ILP64 integer ABI. The Rust BLAS/LAPACK wrappers use
    // LP64; argument widths must match their linked backend. ABI width alone does not
    // determine floating-point parity. Backend version, CPU kernels, reduction order, and
    // solver inputs all matter. Fixed-input CG fixtures use explicit numerical bounds and
    // independently materialized backward residuals against Julia 1.13.1 references.
    println!("cargo:rerun-if-changed=../../build_support/blas_provider.rs");
    mvmc_link_blas(false);
}

/// Version of `package` in a Cargo lock file, if exactly one entry names it.
fn locked_version(lock: &str, package: &str) -> Option<String> {
    let text = std::fs::read_to_string(lock).ok()?;
    let name = format!("name = \"{package}\"");
    let mut versions = text.split("[[package]]").filter_map(|entry| {
        let mut lines = entry.lines().map(str::trim);
        lines.find(|line| *line == name)?;
        let version = lines.next()?.strip_prefix("version = \"")?;
        Some(version.trim_end_matches('"').to_string())
    });
    let first = versions.next()?;
    versions.next().is_none().then_some(first)
}

include!("../../build_support/blas_provider.rs");
