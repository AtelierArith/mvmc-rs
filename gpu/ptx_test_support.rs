//! The standalone test crates compile only their small Rust probes.
//! A cache-isolation test deliberately discards the driver's JIT output
//! several times. The production tests separately load the complete image.

use std::process::Command;
use std::sync::OnceLock;

pub fn rust_ptx() -> &'static str {
    static IMAGE: OnceLock<String> = OnceLock::new();
    IMAGE.get_or_init(|| {
        let toolchain = std::env::var("MVMC_GPU_TOOLCHAIN")
            .unwrap_or_else(|_| include_str!("rust-device-toolchain").trim().to_owned());
        let output = Command::new("rustup")
            .args(["run", &toolchain, "rustc"])
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--target=nvptx64-nvidia-cuda",
                "--emit=asm=-",
                "-O",
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ptx_probe.rs"),
            ])
            .output()
            .expect("rustup is required to build the Rust PTX test module");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    })
}
