//! Per-model tables for streamed_potential. Group by parameter so that all
//! integer counts are complete before the ordered binary64 dot product.
use mvmc_core::ExpertModeData;

pub(crate) fn pack(data: &ExpertModeData, packed: &mut Vec<f64>) -> Result<(), String> {
    pack_layout(data, packed, None)
}

// Canonical rows use a single list of signed orbital triples instead of
// the three site-based families. The GC packer keeps its existing layout.
pub(super) fn pack_layout(
    data: &ExpertModeData,
    packed: &mut Vec<f64>,
    diagonal: Option<&[(usize, usize, f64)]>,
) -> Result<(), String> {
    let ns = usize::try_from(data.modpara.nsite)
        .ok()
        .filter(|n| (1..=super::MAX_SITES as usize).contains(n))
        .ok_or("invalid streamed site count")?;
    let l = data.projection_layout();
    let start = packed.len();
    let [intra, inter, hund] = match diagonal {
        Some(terms) => [terms.len(), 0, 0],
        None => [
            data.coulomb_intra_terms.len(),
            data.coulomb_inter_terms.len(),
            data.hund_terms.len(),
        ],
    };
    for count in [
        l.n_gutzwiller,
        l.n_jastrow,
        l.n_spinjastrow,
        l.n_dh2,
        l.n_dh4,
        intra,
        inter,
        hund,
    ] {
        packed
            .push(i32::try_from(count).map_err(|_| "streamed potential count exceeds i32")? as f64);
    }
    // The stabilized canonical and GC evaluators use log_proj_val, including for
    // complex orbitals. Only Re(Proj) enters that projection.
    let params = data.projection_parameters();
    let chunks = ns.div_ceil(32);
    let mut gutz = vec![vec![0u32; chunks]; l.n_gutzwiller];
    if !gutz.is_empty() {
        if data.gutzwiller_idx.is_empty() {
            for i in 0..ns {
                gutz[0][i / 32] |= 1 << (i % 32);
            }
        } else {
            for (i, &k) in data.gutzwiller_idx.iter().take(ns).enumerate() {
                if k >= 0 {
                    gutz.get_mut(k as usize).ok_or("invalid Gutzwiller class")?[i / 32] |=
                        1 << (i % 32);
                }
            }
        }
    }
    for (value, mask) in params.iter().zip(gutz) {
        packed.push(value.re);
        packed.extend(mask.into_iter().map(f64::from));
    }
    let mut pairs = vec![Vec::new(); l.n_jastrow + l.n_spinjastrow];
    for i in 0..ns {
        for j in i + 1..ns {
            let charge = data.jastrow_idx.get(i).and_then(|row| row.get(j));
            let spin = data.spinjastrow_idx.get(i + ns * j);
            for (classes, index) in [(0..l.n_jastrow, charge), (l.n_jastrow..pairs.len(), spin)] {
                if let Some(&k) = index.filter(|&&k| k >= 0 && !classes.is_empty()) {
                    pairs[classes]
                        .get_mut(k as usize)
                        .ok_or("invalid Jastrow class")?
                        .push((i, j));
                }
            }
        }
    }
    if data.jastrow_idx.is_empty() && l.n_jastrow != 0 {
        for term in &data.jastrow_terms {
            let (i, j) = (term.site1 as usize, term.site2 as usize);
            if i < ns && j < ns {
                pairs[0].push((i, j));
            }
        }
    }
    for (value, terms) in params[l.jastrow_offset..].iter().zip(pairs) {
        packed.extend([value.re, terms.len() as f64]);
        for (i, j) in terms {
            packed.extend([i as f64, j as f64]);
        }
    }
    // Keep class-major DH parameters and definition-major neighbor rows.
    packed.extend(params[l.dh2_offset..].iter().map(|v| v.re));
    packed.extend(crate::dh::tables(data, ns)?.into_iter().map(f64::from));

    if let Some(terms) = diagonal {
        for &(i, j, value) in terms {
            if i >= 2 * ns || j >= 2 * ns {
                return Err("invalid diagonal orbital".into());
            }
            packed.extend([i as f64, j as f64, value]);
        }
    } else {
        let site = |i: i64| {
            if (0..data.modpara.nsite).contains(&i) {
                Ok(i as f64)
            } else {
                Err("invalid diagonal potential site")
            }
        };
        for t in &data.coulomb_intra_terms {
            packed.extend([site(t.site)?, t.value]);
        }
        for t in &data.coulomb_inter_terms {
            packed.extend([site(t.site1)?, site(t.site2)?, t.value]);
        }
        for t in &data.hund_terms {
            packed.extend([site(t.site1)?, site(t.site2)?, t.value]);
        }
    }
    if !packed[start..].iter().all(|v| v.is_finite()) {
        return Err("nonfinite streamed potential".into());
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA for streamed projections and diagonal energy"]
fn stabilized_streamed_potential_matches_cpu() {
    check_potential(4);
    // Down-spin chunks straddle word boundaries at this offset.
    check_potential(67);
}

#[cfg(test)]
fn check_potential(ns: usize) {
    use mvmc_expert_parsers::types::*;
    use num_complex::Complex64 as C;
    use tenferro_ext::raw_exec::{with_raw_exec, Arg};
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
    const SOURCE: &str = concat!(
        include_str!("../stabilized_potential.cuh"),
        r#"
extern "C" __global__ void probe(const double* p, double* y, int ns, int offset) {
  int key = threadIdx.x;
  unsigned long long bits[3] = {};
  for (int i = 0; i < 2*ns; ++i) {
    if ((key >> (4*(i/ns)+(i%ns)%4)) & 1) bits[i/64] |= 1ULL << (i%64);
  }
  streamed_potential_words(p, ns, bits, y[4*key], y[4*key+1]);
  streamed_potential_words<true>(p+offset, ns, bits, y[4*key+2], y[4*key+3]);
}
"#
    );
    let mut data = ExpertModeData::new();
    data.modpara.nsite = ns as i64;
    data.gutzwiller_idx = (0..ns).map(|i| (i % 2) as i64).collect();
    data.gutzwiller_terms = (0..2)
        .map(|site| GutzwillerTerm {
            site,
            value: C::new(0.13 - site as f64, 0.7),
            is_complex: true,
        })
        .collect();
    data.jastrow_terms = vec![JastrowTerm {
        site1: 0,
        site2: 2,
        value: C::from(-0.31),
        is_complex: false,
    }];
    data.jastrow_idx = vec![vec![0; ns]; ns];
    data.spinjastrow_idx = vec![-1; ns * ns];
    data.spinjastrow_idx[ns] = 0;
    data.spinjastrow_idx[ns * ns - 2] = 1;
    data.spinjastrow_params = vec![C::from(0.7), C::from(-0.16)];
    for step in [1, 2] {
        data.doublon_holon_2site_indices
            .push(DoublonHolon2SiteIndex {
                neighbors: (0..ns as i64)
                    .map(|i| [(i + step) % ns as i64; 2])
                    .collect(),
            });
    }
    data.doublon_holon_4site_indices
        .push(DoublonHolon4SiteIndex {
            neighbors: (0..ns)
                .map(|i| {
                    [
                        [0, 1, 1, 2],
                        [ns as i64 - 1, 2, 1, 0],
                        [1, 1, 1, 1],
                        [3, 0, 0, 2],
                    ][i % 4]
                })
                .collect(),
        });
    data.doublon_holon_2site_params = (1..=12).map(|k| C::from((k * k) as f64 / 83.)).collect();
    data.doublon_holon_4site_params = (1..=10).map(|k| C::from(-(k * k) as f64 / 71.)).collect();
    data.coulomb_intra_terms.push(CoulombIntraTerm {
        site: ns as i64 - 1,
        value: 3.3,
    });
    data.coulomb_inter_terms.push(CoulombInterTerm {
        site1: 0,
        site2: ns as i64 - 3,
        value: 0.14,
    });
    data.hund_terms.push(HundTerm {
        site1: 1,
        site2: ns as i64 - 2,
        value: 0.27,
    });

    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut packed = Vec::new();
    pack(&data, &mut packed).unwrap();
    let offset = packed.len() as i32;
    // Equal and opposite contributions on the same orbital must cancel
    // even when its down-spin bit lies in a different word from bit zero.
    let last = ns as i64 - 1;
    let big = (1u64 << 54) as f64;
    for spin in [Spin::Up, Spin::Down] {
        data.transfer_terms.push(TransferTerm {
            site1: last,
            site2: last,
            spin1: spin,
            spin2: spin,
            value: C::from(big),
        });
    }
    data.hund_terms.push(HundTerm {
        site1: last,
        site2: last,
        value: -big,
    });
    let diagonal = mvmc_core::lanczos::ClassicDiagonal::new(&data);
    pack_layout(&data, &mut packed, Some(diagonal.terms())).unwrap();
    let mut actual = [0f64; 1024];
    with_raw_exec(&mut engine, "stabilized.potential", |exec| {
        let module = crate::load_module(exec, SOURCE, &["probe"])?;
        let input = exec.alloc_f64(packed.len())?;
        let output = exec.alloc_f64(actual.len())?;
        // SAFETY: 256 threads write two disjoint pairs each. Transfers span
        // exactly the two allocations.
        unsafe {
            exec.upload(exec.ptr(&input)?, &packed)?;
            exec.launch(
                module.function("probe")?,
                (1, 1, 1),
                256,
                0,
                &[
                    Arg::P(exec.ptr(&input)?),
                    Arg::P(exec.ptr(&output)?),
                    Arg::I(ns as i32),
                    Arg::I(offset),
                ],
            )?;
            exec.download(&mut actual, exec.ptr(&output)?)
        }
    })
    .unwrap();
    data.hund_terms.pop();
    data.transfer_terms.clear();
    let mut counts = vec![0; data.projection_layout().n_proj];
    for (key, row) in actual.as_chunks::<4>().0.iter().enumerate() {
        let occ: Vec<i64> = (0..2 * ns)
            .map(|i| ((key >> (4 * (i / ns) + (i % ns) % 4)) & 1) as i64)
            .collect();
        mvmc_core::sampling::make_proj_cnt(&mut counts, &occ, &data);
        let proj = mvmc_core::sampling::log_proj_val(&counts, &data);
        let diag = mvmc_core::observables::calculate_hamiltonian_diagonal(&occ, &data).re;
        // Compare both layouts to the unshifted diagonal for every mask.
        for (&a, b) in row.iter().zip([proj, diag, proj, diag]) {
            assert!(
                (a - b).abs() <= 8. * f64::EPSILON * b.abs().max(1.),
                "mask {key}: {a} != {b}"
            );
        }
    }
}
