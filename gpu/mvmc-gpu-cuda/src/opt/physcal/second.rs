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

// The scalar shift precedes a dense complex matrix, one total and one
// four-entry row per support block. Borrow both parts of the same view.
fn reduction(sums: &[f64]) -> Result<(&[Complex64; 16], &[[Complex64; 4]]), String> {
    if sums.len() != OUTPUT {
        return Err("invalid GPU Lanczos2 reduction length".into());
    }
    let pairs = crate::complex_pairs(&sums[1..]).map_err(crate::cuda_error)?;
    let (moment, anchors) = pairs
        .split_first_chunk::<16>()
        .expect("checked reduction length");
    Ok((moment, anchors.as_chunks::<4>().0))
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
    let (moment, anchors) = reduction(sums)?;
    let (total, blocks) = anchors.split_first().expect("checked anchor count");
    let support = analyze_unit_support_blocks(
        count,
        *total,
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
    let (output_text, moment_text) =
        second_step_output(moment, sums[0], real).inspect_err(|_| on_solve_failure())?;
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
    fn lanczos2_borrows_complex_moments_then_totals_and_blocks_after_shift() {
        let sums = std::array::from_fn::<_, OUTPUT, _>(|i| i as f64);
        let (moment, anchors) = reduction(&sums).unwrap();
        // These values label positions in the packed output, without arithmetic.
        assert_eq!(moment.as_ptr().cast::<f64>(), sums[1..].as_ptr());
        assert_eq!(moment[0], Complex64::new(1., 2.));
        assert_eq!(moment[15], Complex64::new(31., 32.));
        assert_eq!(anchors.as_ptr().cast::<f64>(), sums[ANCHORS..].as_ptr());
        assert_eq!(anchors.len(), 1 + SUPPORT_MAX_BLOCKS);
        assert_eq!(anchors[0][3], Complex64::new(39., 40.));
        assert_eq!(anchors[1][0], Complex64::new(41., 42.));
        assert_eq!(
            anchors[SUPPORT_MAX_BLOCKS][3],
            Complex64::new((OUTPUT - 2) as f64, (OUTPUT - 1) as f64)
        );
        for input in [&sums[..OUTPUT - 1], &[0.; OUTPUT + 1][..]] {
            assert!(reduction(input).is_err());
        }
    }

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
