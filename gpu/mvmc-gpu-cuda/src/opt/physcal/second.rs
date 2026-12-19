//! Second-step Power-Lanczos consumes one compact device reduction per bin.
use mvmc_core::lanczos::{second_step_output, support::*};
use num_complex::Complex64;

// Real basis shift, 4x4 complex centered Gram matrix, then four unshifted
// complex anchors per bin and per block.
const ANCHORS: usize = 1 + 2 * 16;
pub(super) const OUTPUT: usize = ANCHORS + 8 * (1 + SUPPORT_MAX_BLOCKS);

/// Second-step audit and C-formatted generalized eigenproblem solution for one PhysCal bin.
#[derive(Debug)]
pub struct SecondStep {
    pub index: i64,
    pub support: SupportDiagnostic,
    pub mode: SupportMode,
    pub moment_text: String,
    pub output_text: String,
}

pub(super) fn finish(
    index: i64,
    mode: SupportMode,
    count: usize,
    sums: &[f64],
    real: bool,
    report: impl FnOnce(i64, &str, Option<&str>) -> Result<(), String>,
    on_solve_failure: impl FnOnce(),
) -> Result<SecondStep, String> {
    if sums.len() != OUTPUT {
        return Err("invalid GPU Lanczos2 reduction length".into());
    }
    let pairs = |row: &[f64]| {
        std::array::from_fn::<_, 4, _>(|j| Complex64::new(row[2 * j], row[2 * j + 1]))
    };
    let anchors = sums[ANCHORS..].as_chunks::<8>().0;
    let blocks: [_; SUPPORT_MAX_BLOCKS] = std::array::from_fn(|b| pairs(&anchors[b + 1]));
    let support = analyze_unit_support_blocks(
        count,
        pairs(&anchors[0]),
        &blocks[..(count / 8).min(SUPPORT_MAX_BLOCKS)],
    );
    report(index, &format_support_diagnostic(2, mode, &support), None)?;
    if support.status != SupportStatus::Pass {
        let message = support_failure_message(mode, &support);
        if mode == SupportMode::Strict {
            return Err(message);
        }
        eprintln!("{message}");
    }
    let moment = std::array::from_fn(|j| Complex64::new(sums[1 + 2 * j], sums[2 + 2 * j]));
    let (output_text, moment_text) =
        second_step_output(&moment, sums[0], real).inspect_err(|_| on_solve_failure())?;
    Ok(SecondStep {
        index,
        support,
        mode,
        moment_text,
        output_text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanczos2_third_anchor_stops_before_solving() {
        // All local powers [1, 1, 1, 2] make M02=M11 but M03!=M12.
        // The deliberately empty moment matrix must never reach the solver.
        let mut sums = [0.; OUTPUT];
        for (row, n) in sums[ANCHORS..]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip([32., 8., 8., 8., 8.])
        {
            row.copy_from_slice(&[n, 0., n, 0., 2. * n, 0., n, 0.]);
        }
        let mut diagnostic = String::new();
        let error = finish(
            9,
            SupportMode::Strict,
            32,
            &sums,
            true,
            |i, text, guide| {
                assert_eq!(i, 9);
                assert!(guide.is_none());
                diagnostic.push_str(text);
                Ok(())
            },
            || panic!("strict support must stop before the solve"),
        )
        .unwrap_err();
        assert!(
            diagnostic.contains("step=2 mode=strict result=mismatch"),
            "{diagnostic}"
        );
        assert!(error.contains("support mismatch"), "{error}");
    }
}
