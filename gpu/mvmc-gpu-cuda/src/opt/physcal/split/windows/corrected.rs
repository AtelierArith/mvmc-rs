//! Four-electron QGQ endpoint sums independent of the GPU operator tiles.
use super::*;
use crate::opt::physcal::lanczos_tests::{complex_dh, power};

pub(super) fn accumulate(
    cpu: &Cpu,
    labels: &[i32],
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
) {
    sum(&cpu.data, labels, weights, out, 1, |row, order| {
        power(cpu, &row, order).into()
    });
}

pub(super) fn accumulate_complex(
    cpu: &crate::opt::complex_tests::Cpu,
    labels: &[i32],
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
) {
    sum(&cpu.data, labels, weights, out, 2, |[a, b, c, d], order| {
        complex_dh::power(&cpu.data, &cpu.state, [a, b, c + 4, d + 4], order)
    });
}

fn sum(
    data: &mvmc_core::ExpertModeData,
    labels: &[i32],
    weights: Option<&[f64; WALKERS]>,
    out: &mut [f64],
    lanes: usize,
    psi: impl Fn([i32; 4], usize) -> Complex64,
) {
    if out.is_empty() {
        return;
    }
    for (w, &row) in labels.as_chunks::<4>().0.iter().enumerate() {
        let weight = weights.map_or(1., |v| v[w]);
        let norm = psi(row, 0);
        // Apply the rightmost hop first. Preserve slot labels and divide
        // both endpoints by the original amplitude, even at a moved node.
        let endpoint = |pairs: &[(i64, i64, u8)]| {
            let mut moved = row;
            for &(to, from, spin) in pairs.iter().rev() {
                let start = 2 * spin as usize;
                let sector = &mut moved[start..start + 2];
                let Some(i) = sector.iter().position(|&site| site == from as i32) else {
                    return [Complex64::ZERO; 2];
                };
                if to != from && sector.contains(&(to as i32)) {
                    return [Complex64::ZERO; 2];
                }
                sector[i] = to as i32;
            }
            [psi(moved, 0) / norm, psi(moved, 1) / norm]
        };
        let q = endpoint(&[]);
        let one: Vec<_> = data
            .green_one_terms
            .iter()
            .map(|t| endpoint(&[(t.site1, t.site2, t.spin1.as_code())]))
            .collect();
        let two: Vec<_> = data
            .green_two_terms
            .iter()
            .map(|t| {
                endpoint(&[
                    (t.site1, t.site2, t.spin1.as_code()),
                    (t.site3, t.site4, t.spin3.as_code()),
                ])
            })
            .collect();
        let mut dst = out.iter_mut();
        // C lslocgrn.c conjugates the left factor of OneBodyG and
        // TwoBodyGEx. Direct TwoBodyG retains its original phase.
        for family in 0..3 {
            for left in 0..2 {
                for (right, &factor) in q.iter().enumerate() {
                    let mut add = |z: Complex64| {
                        *dst.next().unwrap() += weight * z.re;
                        if lanes == 2 {
                            *dst.next().unwrap() += weight * z.im;
                        }
                    };
                    match family {
                        0 => one.iter().for_each(|g| add(g[left].conj() * factor)),
                        1 => two.iter().for_each(|g| add(g[left] * factor)),
                        _ => data
                            .green_two_ex_indices
                            .iter()
                            .for_each(|&(a, b)| add(one[a][left].conj() * one[b][right])),
                    }
                }
            }
        }
        assert!(dst.next().is_none());
    }
}

#[test]
#[ignore = "requires two matching CUDA devices"]
fn two_gpu_lanczos_corrected_signed_endpoints_and_rng() {
    for path in [
        lanczos_input("split-qgq-real"),
        complex_lanczos_input("split-qgq-complex"),
    ] {
        let file = path.with_file_name("modpara.def");
        let text = fs::read_to_string(&file)
            .unwrap()
            .replace("NLanczosMode 1", "NLanczosMode 2");
        assert!(text.contains("NLanczosMode 2"));
        fs::write(file, text).unwrap();
        pl::check_both_tapes(path);
    }
}
