//! C 1.5.0 power_lanczos_independent_driver.c, four two-sample blocks.
use mvmc_core::lanczos::StabilizedFit;
use num_complex::Complex64 as C;

#[test]
fn stabilized_independent_jackknife_skips_the_omitted_block_in_c_order() {
    for line in include_str!("../../../tests/fixtures/krylov_1173/fit.tsv").lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        let number = |i: usize| fields[i].parse::<f64>().unwrap();
        let dominant = fields[1].parse::<usize>().unwrap();
        let small = number(2);
        let mut blocks = [C::ZERO; 48];
        let mut energies = [C::ZERO; 4];
        for (i, block) in blocks.as_chunks_mut::<12>().0.iter_mut().enumerate() {
            let t = if i == dominant { 1. } else { small };
            let e = if fields[3] == "1" { -1. - i as f64 } else { 0. };
            for (j, value) in [(0, 1.), (3, t), (4, e), (7, t), (8, e * e), (11, t)] {
                block[j] = C::from(value);
            }
            energies[i] = C::from(2. * e);
        }
        let independent = StabilizedFit::from_independent_blocks(&blocks);
        // The classic/GC total-minus-block policy loses the tiny overlap
        // diagonal. This also catches accidental changes to their policy.
        let classic = StabilizedFit::from_blocks(2, &blocks);
        if small < f64::EPSILON {
            assert_eq!(classic.unwrap_err(), "nonpositive Lanczos overlap diagonal");
        } else {
            classic.unwrap();
        }
        if fields[7] == "failure" {
            assert_eq!(
                independent.unwrap_err(),
                "nonpositive Lanczos overlap diagonal"
            );
            continue;
        }
        let fit = independent.unwrap();
        assert_eq!(fit.rank, fields[4].parse::<usize>().unwrap());
        let stats = fit.statistics(&energies, 8).unwrap();
        // Diagonal test problems with equilibrated overlap I. Allow
        // roundoff from the full and leave-one-out solves, quadratic forms and standard errors.
        let check = |actual: C, index| {
            let expected = number(index);
            let tolerance = 128. * f64::EPSILON * expected.abs().max(1.);
            assert!(
                (actual - expected).norm() <= tolerance,
                "{line}, field {index}, got {actual}"
            );
        };
        // Evaluate the fitted vector's Rayleigh quotient independently
        // of the prescribed final-chain energies.
        let form = |offset: usize| {
            blocks
                .as_chunks::<12>()
                .0
                .iter()
                .map(|b| {
                    fit.coeff[0].norm_sqr() * b[offset].re
                        + fit.coeff[1].norm_sqr() * b[offset + 3].re
                })
                .sum::<f64>()
        };
        check((form(4) / form(0)).into(), 5);
        check(stats.energy, 5);
        check(fit.second, 6);
        check(fit.second_se.into(), 7);
        check(stats.energy_se.into(), 8);
        check(stats.variance, 9);
        check(stats.variance_se.into(), 10);
    }
}
