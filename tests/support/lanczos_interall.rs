//! Prepare the #576 inputs under the C v1.5.0 Hamiltonian contract.
use std::fs;
use std::path::{Path, PathBuf};

pub fn prepare(fixture: &Path, work: &Path, real: bool, nodal: bool) -> PathBuf {
    let inputs = work.join("inputs");
    fs::create_dir(&inputs).unwrap();
    for entry in fs::read_dir(fixture.join("inputs")).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), inputs.join(entry.file_name())).unwrap();
    }
    if real {
        // The C 1.4.0 real kernel ignored imaginary couplings. C 1.5.0
        // checks them at input. Retain every real part and operator.
        let file = inputs.join("interall.def");
        let mut text = String::new();
        for (i, line) in fs::read_to_string(&file).unwrap().lines().enumerate() {
            if i < 5 {
                text.push_str(line);
            } else {
                let (operator, _) = line.trim_end().rsplit_once(' ').unwrap();
                text.push_str(operator);
                text.push_str(" 0.0");
            }
            text.push('\n');
        }
        fs::write(file, text).unwrap();
    }
    if nodal {
        // Keep the support mismatch visible as a warning so the nodal
        // cases can exercise the Lanczos zero-overlap expansion.
        let modpara = inputs.join("modpara.def");
        let mut text = fs::read_to_string(&modpara).unwrap();
        text.push_str("NLanczosSupportMode 1\n");
        fs::write(modpara, text).unwrap();
    }
    inputs.join("namelist.def")
}
