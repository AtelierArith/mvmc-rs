//! FSZ Lanczos sample checks and bin accounting (mVMC 1.5.0 vmccal_fsz.c).
use crate::{reducer::Reducer, state::FszLanczos};
use num_complex::Complex64;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Complex,
    Real,
    BackflowComplex,
    BackflowReal,
}

impl FszLanczos {
    // Local energy is already finite. The candidate rebuild borrows the saved
    // configuration and tables immutably, so no C-style restore is required.
    pub(super) fn check(
        &mut self,
        sample: usize,
        rank: usize,
        mode: Mode,
        ip: Complex64,
        e: Complex64,
        rebuild: impl FnOnce() -> Complex64,
    ) -> Option<Complex64> {
        self.checked += 1;
        if matches!(mode, Mode::BackflowReal | Mode::BackflowComplex)
            && (!ip.is_finite() || ip == Complex64::ZERO)
        {
            self.fatal = Some(format!("FSZ Lanczos state or contract failure rank:{rank} sample:{sample}: invalid base overlap {ip}"));
            return None;
        }
        let h2 = rebuild();
        if !h2.is_finite() {
            self.rejected += 1;
            if self.rejected <= 3 {
                eprintln!("warning: FSZ Lanczos rejected numerical candidate rebuild or non-finite local vector rank:{rank} sample:{sample}.");
            }
            return None;
        }
        // LSLocalQBF_fsz_real computes [1,H,H,H²] in complex arithmetic.
        // H occurs twice, so its first index is sufficient for diagnostics.
        if mode == Mode::BackflowReal {
            for (index, z) in [(1, e), (3, h2)] {
                let tolerance = 1.0e-10 + 1.0e-9 * z.re.abs();
                if z.im.abs() > tolerance {
                    self.fatal = Some(format!(
                        "BF-FSZ real Lanczos vector has a significant imaginary component rank:{rank} sample:{sample} index:{index} value:({:.17e},{:.17e}) tolerance:{tolerance:.17e}.", z.re,z.im
                    ));
                    return None;
                }
            }
        }
        Some(if matches!(mode, Mode::Complex | Mode::BackflowComplex) {
            h2
        } else {
            Complex64::from(h2.re)
        })
    }

    pub(super) fn finish<R: Reducer + ?Sized>(&mut self, reducer: &R) -> Result<(), String> {
        // One parent-communicator collective even if a local contract failed.
        let mut totals = [self.checked, self.rejected, i64::from(self.fatal.is_some())];
        reducer.allreduce_sum_i64(&mut totals);
        let [checked, rejected, failed] = totals;
        self.checked = checked;
        self.rejected = rejected;
        if failed != 0 {
            return Err(self.fatal.take().unwrap_or_else(|| {
                "FSZ Lanczos state or contract failure on another MPI rank".into()
            }));
        }
        if checked <= 0 {
            return Err("FSZ Lanczos checked zero samples.".into());
        }
        if rejected > checked / 100 {
            return Err(format!("FSZ Lanczos rejected {rejected}/{checked} samples (>1%); biased output will not be written."));
        }
        if rejected > 0 && reducer.is_output_root() {
            eprintln!("warning: FSZ Lanczos rejected {rejected}/{checked} samples due to non-finite local vectors or numerical candidate rebuild failures.");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reducer::SingleProcessReducer;

    #[test]
    fn real_gate_is_inclusive_and_only_backflow_needs_it() {
        let mut stats = FszLanczos::default();
        let e = Complex64::new(-2., 1e-10 + 2e-9);
        let h2 = Complex64::new(0., 1e-10);
        let value = stats
            .check(0, 0, Mode::BackflowReal, Complex64::ONE, e, || h2)
            .unwrap();
        assert!(value.norm() < 1e-15);
        let bad = Complex64::new(0., 1.01e-10);
        let value = stats
            .check(1, 0, Mode::Real, Complex64::ONE, e, || bad)
            .unwrap();
        assert!(value.norm() < 1e-15);
        let value = stats
            .check(2, 0, Mode::Complex, Complex64::ONE, e, || bad)
            .unwrap();
        assert!((value - bad).norm() < 1e-15);
        assert!(stats
            .check(3, 0, Mode::BackflowReal, Complex64::ONE, e, || bad)
            .is_none());
        assert_eq!(stats.rejected, 0);
        assert!(stats
            .finish(&SingleProcessReducer)
            .unwrap_err()
            .contains("index:3"));
    }

    #[test]
    fn invalid_base_fails_before_rebuild() {
        let mut stats = FszLanczos::default();
        assert!(stats
            .check(
                7,
                2,
                Mode::BackflowComplex,
                Complex64::ZERO,
                Complex64::ONE,
                || panic!("invalid overlap")
            )
            .is_none());
        assert!(stats
            .finish(&SingleProcessReducer)
            .unwrap_err()
            .contains("rank:2 sample:7"));
    }

    struct Peer([i64; 3]);
    impl Reducer for Peer {
        fn allreduce_sum_f64(&self, _: &mut [f64]) {
            unreachable!()
        }
        fn allreduce_sum_c64(&self, _: &mut [Complex64]) {
            unreachable!()
        }
        fn allreduce_sum_i64(&self, buf: &mut [i64]) {
            for (dst, v) in buf.iter_mut().zip(self.0) {
                *dst += v;
            }
        }
    }

    #[test]
    fn one_percent_limit_is_global_and_empty_ranks_participate() {
        let mut stats = FszLanczos::default();
        assert!(stats
            .finish(&SingleProcessReducer)
            .unwrap_err()
            .contains("zero samples"));
        assert!(stats
            .clone()
            .finish(&Peer([1, 0, 1]))
            .unwrap_err()
            .contains("another MPI rank"));
        stats.clone().finish(&Peer([1, 0, 0])).unwrap();
        assert!(stats
            .check(0, 0, Mode::Complex, Complex64::ONE, Complex64::ONE, || {
                Complex64::new(0., f64::NAN)
            })
            .is_none());
        assert!(stats
            .clone()
            .finish(&Peer([98, 0, 0]))
            .unwrap_err()
            .contains("1/99"));
        stats.finish(&Peer([99, 0, 0])).unwrap();
        assert_eq!((stats.checked, stats.rejected), (100, 1));
    }
}
