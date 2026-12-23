//! Compile the device crate with Rust's NVPTX backend. All host crates
//! (including this build script) keep their ordinary stable toolchain.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../rust-device-toolchain");
    println!("cargo:rerun-if-changed=device/Cargo.toml");
    println!("cargo:rerun-if-changed=device/Cargo.lock");
    println!("cargo:rerun-if-changed=device/src");
    println!("cargo:rerun-if-env-changed=MVMC_GPU_TOOLCHAIN");

    let toolchain = env::var("MVMC_GPU_TOOLCHAIN")
        .unwrap_or_else(|_| include_str!("../rust-device-toolchain").trim().to_owned());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo did not set OUT_DIR"));
    let ptx = out.join("device.ptx");
    // Cargo invokes build scripts with the host compiler and flags in the
    // environment. Neither the host toolchain nor its target settings apply
    // to the device. An independent target directory avoids Cargo lock reuse.
    let status = Command::new("rustup")
        .args(["run", &toolchain, "cargo", "rustc"])
        .args([
            "--manifest-path",
            "device/Cargo.toml",
            "--locked",
            "--release",
            // Build core without the host distribution's DWARF sections.
            // Importing those into PTX triggers debug JIT or assembly errors.
            "-Zbuild-std=core",
        ])
        .arg("--target-dir")
        .arg(out.join("device"))
        .args(["--target", "nvptx64-nvidia-cuda", "--lib", "--"])
        .arg(format!("--emit=asm={}", ptx.display()))
        .env_remove("RUSTC")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTFLAGS")
        .status()
        .expect("rustup is required to compile the mVMC device crate");

    assert!(
        status.success() && ptx.is_file(),
        "Failed to build the Rust device module. Install the device compiler with \
         `rustup toolchain install {toolchain} --profile minimal --component rust-src \
         --target nvptx64-nvidia-cuda`."
    );
    let mut image = fs::read_to_string(ptx).expect("reading Rust device assembly");
    // Keep room for five resident blocks at n = 128 on sm_86.
    set_launch_bounds(&mut image, "interval_paired_factor", 128, Some(5));
    set_launch_bounds(&mut image, "pfinv_f64", 256, Some(2));
    set_launch_bounds(&mut image, "pfinv_f64_wide", 1024, Some(1));
    // Budget the checked minors and paired inverse fallback for the actual
    // 256-thread Opt and PhysCal launches. Keep room for four real FSZ
    // blocks on sm_86 even when the rare paired solve needs local storage.
    set_launch_bounds(&mut image, "opt_cofactors", 256, Some(6));
    set_launch_bounds(&mut image, "opt_fsz_lanczos_candidates", 256, Some(4));
    set_launch_bounds(&mut image, "opt_complex_fsz_lanczos_candidates", 256, None);
    fs::write(out.join("mvmc.ptx"), image).expect("writing the bounded device image");
}

/// Rust's kernel ABI exposes the entry point but no per-entry register
/// budget. Preserve the original launch limits for the NVIDIA JIT. In
/// particular, a 1024-thread block needs at most 64 registers per thread
/// on the RTX 3060. Fail at build time if rustc changes the declaration.
fn set_launch_bounds(image: &mut String, name: &str, threads: u32, blocks: Option<u32>) {
    let declaration = format!(".entry {name}(");
    let start = image
        .find(&declaration)
        .unwrap_or_else(|| panic!("missing device entry {name}"));
    let signature = &image[start..];
    let (params, _) = signature
        .split_once('{')
        .unwrap_or_else(|| panic!("missing body of {name}"));
    assert!(
        params.trim_end().ends_with(')') && !params.contains(';'),
        "unexpected PTX declaration for {name}"
    );
    let mut metadata = format!(".maxntid {threads}, 1, 1\n");
    if let Some(blocks) = blocks {
        metadata.push_str(&format!(".minnctapersm {blocks}\n"));
    }
    image.insert_str(start + params.len(), &metadata);
}
