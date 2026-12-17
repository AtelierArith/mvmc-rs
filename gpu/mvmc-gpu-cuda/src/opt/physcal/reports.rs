//! C-format Lanczos reports shared by resident windows and indexed bins.
use super::{FirstStep, SecondStep};
use mvmc_core::lanczos::support::format_support_diagnostic;
use mvmc_expert_parsers::{GreenOneTerm, GreenTwoTerm};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::Path,
};

impl SecondStep {
    pub fn write_report(&self, output: &Path, head: &str) -> io::Result<()> {
        let path = |suffix: &str| output.join(format!("{head}_{suffix}_{:03}.dat", self.index));
        fs::write(
            path("ls_support"),
            format_support_diagnostic(2, self.mode, &self.support),
        )?;
        fs::write(path("ls2_out"), &self.output_text)?;
        fs::write(path("ls2_moment"), &self.moment_text)?;

        Ok(())
    }
}

impl FirstStep {
    pub fn write_report(
        &self,
        output: &Path,
        head: &str,
        one_terms: &[GreenOneTerm],
        two_terms: &[GreenTwoTerm],
    ) -> io::Result<()> {
        use mvmc_core::lanczos::support::format_c_space_e18;
        let path = |suffix: &str| output.join(format!("{head}_ls_{suffix}_{:03}.dat", self.index));
        fs::write(
            path("support"),
            format_support_diagnostic(1, self.mode, &self.support),
        )?;
        if let Some(line) = &self.guide {
            fs::write(
                output.join(format!("{head}_nzguide_{:03}.dat", self.index)),
                line,
            )?;
        }
        let mut q = BufWriter::new(File::create(path("qqqq"))?);
        for z in self.moments {
            write!(q, "{}  ", format_c_space_e18(z))?;
        }
        writeln!(q)?;
        q.flush()?;
        let e = self.estimate;
        let mut file = File::create(path("out"))?;
        for z in [e.energy, e.variance, e.alpha] {
            write!(file, "{}  ", format_c_space_e18(z))?;
        }
        if let Some(green) = &self.corrected {
            let [one, two, factored] = green.complex_values();
            mvmc_core::io::output_lanczos_greens(
                output,
                head,
                self.index,
                green.complex,
                (one_terms, &one),
                (two_terms, &two),
                &factored,
            )?;
        }

        file.flush()
    }
}
