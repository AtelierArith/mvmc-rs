//! Per-chain coefficient matrix blocks in C mVMC 1.5.0.
use super::{hamiltonian::add_real, independent::add_complex, C};

#[derive(Clone, Copy, Default)]
pub(super) struct Sum {
    sum: C,
    correction: C,
}

impl Sum {
    fn add(&mut self, value: C, independent: bool) {
        if independent {
            // power_lanczos_independent_driver.c compares cabs once.
            add_complex(&mut self.sum, &mut self.correction, value);
        } else {
            // krylov_streaming_statistics.c compares each component separately.
            add_real(&mut self.sum.re, &mut self.correction.re, value.re);
            add_real(&mut self.sum.im, &mut self.correction.im, value.im);
        }
    }

    pub(super) fn value(self) -> C {
        self.sum + self.correction
    }
}

pub(super) fn accumulate(block: &mut [Sum], basis: &[C], image: &[C], independent: bool) {
    let n = basis.len();
    for j in 0..n {
        for k in 0..n {
            let idx = j + k * n;
            block[idx].add(basis[j].conj() * basis[k], independent);
            block[idx + n * n].add(basis[j].conj() * image[k], independent);
            block[idx + 2 * n * n].add(image[j].conj() * image[k], independent);
        }
    }
}

#[test]
fn stabilized_products_match_c_block_sums() {
    let rows = include_str!("../../../../../tests/fixtures/krylov_1174/products.tsv");
    for line in rows.lines() {
        let mut fields = line.split_whitespace();
        let (n, independent) = match fields.next().unwrap() {
            "canonical" => (3, false),
            "gc" => (2, false),
            "independent" => (2, true),
            _ => panic!("unknown fixture mode {line}"),
        };
        let mut read = || fields.next().unwrap().parse::<f64>().unwrap();
        let mut complex = || C::new(read(), read());
        let mut block = vec![Sum::default(); 3 * n * n];
        for _ in 0..3 {
            // A unit left factor reproduces the probe product in entry
            // (0,1) of each matrix and its conjugate in (1,0).
            let v = [C::ONE, complex(), C::ZERO];
            accumulate(&mut block, &v[..n], &v[..n], independent);
        }
        let expected = complex();
        // Dyadic inputs cancel exactly except for residuals of size 2^-60.
        // Allow eight roundoff units on that scale, including for zero.
        let tol = 8. * f64::EPSILON * 2f64.powi(-60);
        for matrix in block.chunks_exact(n * n) {
            let got = matrix[n].value();
            assert!((got - expected).norm() <= tol, "{line}: {got:?}");
            assert!(
                (matrix[1].value() - expected.conj()).norm() <= tol,
                "{line}"
            );
        }
    }
}
