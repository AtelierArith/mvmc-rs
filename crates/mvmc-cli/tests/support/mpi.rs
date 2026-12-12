use std::ffi::OsString;
use std::process::Command;

pub fn cli_command(deadline: &str) -> Command {
    let launcher =
        std::env::var_os("MVMC_MPI_LAUNCHER").unwrap_or_else(|| OsString::from("mpirun"));
    let version = Command::new(&launcher).arg("--version").output().unwrap();
    assert!(version.status.success(), "cannot identify MPI launcher");
    let metadata = format!(
        "{}{}",
        String::from_utf8_lossy(&version.stdout),
        String::from_utf8_lossy(&version.stderr)
    );
    let mut command = Command::new("timeout");
    command.args(["--kill-after=5s", deadline]).arg(launcher);
    if metadata.contains("Open MPI") || metadata.contains("OpenRTE") {
        command.arg("--oversubscribe");
    } else {
        assert!(
            metadata.contains("HYDRA build details"),
            "unsupported MPI launcher metadata: {metadata}"
        );
        // Let each rank report its own exit status after collective CLI errors.
        command.arg("-disable-auto-cleanup");
    }
    command
        .env("OMPI_ALLOW_RUN_AS_ROOT", "1")
        .env("OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1");
    command
}
