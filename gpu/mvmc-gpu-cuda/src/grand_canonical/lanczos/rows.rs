//! Compact GC Hamiltonian rows. A fixed transition order works for every
//! source mask, including states outside the support of the pair function.
use mvmc_core::{ExpertModeData, VmcOptimizationState};
#[cfg(test)]
use num_complex::Complex64 as C;

pub(super) fn pack(
    data: &ExpertModeData,
    state: &VmcOptimizationState,
    model: &mut Vec<f64>,
) -> Result<(), String> {
    let ns = usize::try_from(data.modpara.nsite)
        .ok()
        .filter(|n| (1..=crate::stabilized::MAX_SITES as usize).contains(n))
        .ok_or("invalid GC row width")?;
    if state.slater_matrix.slater_elm.n_site2() != 2 * ns {
        return Err("GC Slater dimensions mismatch".into());
    }
    // initial_support also rejects a singlet with a positive spin projection.
    let (_, spin, triplet) = mvmc_core::gc::initial_support(data)?;
    let mode = if data.i_flg_orbital_general != 0 {
        -2.
    } else {
        spin.map_or(-1., |s| s as f64)
    };
    let translations = data.modpara.nmp_trans.unsigned_abs() as usize;
    let empty_zero = mvmc_core::gc::translation_sum_is_zero(
        data.para_qp_trans
            .get(..translations)
            .ok_or("missing GC translation weights")?,
    )?;
    let diagonal = mvmc_core::lanczos::ClassicDiagonal::new(data);
    for t in &data.transfer_terms {
        if !(0..data.modpara.nsite).contains(&t.site1)
            || !(0..data.modpara.nsite).contains(&t.site2)
            || !t.value.is_finite()
        {
            return Err("invalid GC transfer".into());
        }
    }
    let ordered = mvmc_core::gc::StabilizedHop::ordered(data);
    model.extend([
        mode,
        f64::from(triplet),
        f64::from(empty_zero),
        ordered.len() as f64,
    ]);
    for hop in ordered {
        let (to, from) = hop.orbitals;
        // CUDA uses one-based labels with zero reserved for the diagonal.
        let (from, to) = if from == to {
            (0, 0)
        } else {
            (from + 1, to + 1)
        };
        model.extend([from as f64, to as f64, hop.weight.re, hop.weight.im]);
    }
    crate::stabilized::potential::pack(data, model, diagonal.terms())
}

#[test]
#[ignore = "requires CUDA for streamed GC rows"]
fn stabilized_gc_streamed_rows_follow_cpu_visitor() {
    use mvmc_expert_parsers::types::{CoulombIntraTerm, GutzwillerTerm, Spin, TransferTerm};
    use tenferro_ext::raw_exec::{with_raw_exec, Arg};
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    const SOURCE: &str = concat!(
        include_str!("../../pfaffian_panel.cuh"),
        "\n",
        include_str!("../../resident_complex.cuh"),
        "\n",
        include_str!("../../stabilized_potential.cuh"),
        "\n",
        "\nconstexpr int gc_side = 134;\n",
        include_str!("../../stabilized_occupation.cuh"),
        "\n",
        include_str!("../lanczos_rows.cuh"),
        r#"
extern "C" __global__ void probe_gc_rows(const double* p, double* output) {
  unsigned key = threadIdx.x;
  double* row = output + 54*key;
  GcRow g(p, 4, GcMask{{key}});
  row[0] = g.projection;
  row[1] = g.forbidden;
  GcMask y;
  rcx z;
  int count = 0;
  while (g.next(y,z)) {
    if (count == 17) { row[2] = -1.; return; }
    row[3+3*count] = y.word[0];
    row[4+3*count] = z.re;
    row[5+3*count] = z.im;
    ++count;
  }
  row[2] = count;
}
extern "C" __global__ void probe_wide(const double* p, double* output) {
  GcRow g(p, 67, GcMask{{2,33,16}});
  GcMask y;
  rcx z;
  int n = 0;
  while (g.next(y,z)) {
    if (n == 15) { output[0] = -1.; return; }
    double* entry = output + 1 + 8*n++;
    for (int w = 0; w < 3; ++w) {
      entry[2*w] = unsigned(y.word[w]);
      entry[2*w+1] = unsigned(y.word[w] >> 32);
    }
    entry[6] = z.re;
    entry[7] = z.im;
  }
  output[0] = n;
}
"#
    );
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    check_wide_order(&mut engine, SOURCE);
    for general in [true, false] {
        let mut data = ExpertModeData::new();
        data.modpara.nsite = 4;
        data.modpara.gc_init_nelec = 2;
        data.modpara.nmp_trans = 2;
        data.modpara.nsp_gauss_leg = if general { 1 } else { 2 };
        data.modpara.nsp_stot = 1;
        data.i_flg_orbital_general = general.into();
        // Exact translation cancellation on vacuum/full states, and a pure
        // triplet under the antiparallel S=1 projector.
        data.para_qp_trans = vec![C::ONE, -C::ONE];
        data.slater_params = vec![C::ZERO, C::ONE];
        data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(
            (0..4)
                .map(|i| (0..4).map(|j| i64::from(i != j)).collect())
                .collect(),
        ));
        data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::from_rows(
            (0..4)
                .map(|i| (0..4).map(|j| if i > j { -1 } else { 1 }).collect())
                .collect(),
        ));
        data.gutzwiller_terms.push(GutzwillerTerm {
            site: 0,
            value: C::from(0.23),
            is_complex: false,
        });
        data.coulomb_intra_terms.push(CoulombIntraTerm {
            site: 2,
            value: 0.57,
        });
        // Every possible hop, including spin flips, duplicates and diagonal
        // transfers. The second pass cancels some directed pairs entirely.
        for pass in 0..2 {
            for i in 0..8 {
                for j in (0..8).rev() {
                    let spin = |k| if k < 4 { Spin::Up } else { Spin::Down };
                    // Diagonal transfer coefficients must be real.
                    let z = C::new(
                        (i + 1) as f64 / 7.,
                        if i == j { 0. } else { (j - 3) as f64 / 9. },
                    );
                    data.transfer_terms.push(TransferTerm {
                        site1: i % 4,
                        spin1: spin(i),
                        site2: j % 4,
                        spin2: spin(j),
                        value: if pass == 0 {
                            z
                        } else if (i + j) % 3 == 0 {
                            -z
                        } else {
                            z * 0.5
                        },
                    });
                }
            }
        }
        mvmc_core::qp::init_qp_weight(&mut data);
        let planes = data.qp_weights.as_ref().unwrap().qp_full_weight.len();
        let state = VmcOptimizationState::zeros(4, 4, 0, 0, planes, 0, true, general);
        let mut packed = Vec::new();
        pack(&data, &state, &mut packed).unwrap();
        let mut actual = vec![0f64; 256 * 54];
        with_raw_exec(&mut engine, "gc.lanczos.rows", |exec| {
            let module = crate::load_module(exec, SOURCE, &["probe_gc_rows"])?;
            let input = exec.alloc_f64(packed.len())?;
            let output = exec.alloc_f64(actual.len())?;
            // SAFETY: one disjoint 54-double row per thread, including at
            // most 4*4 directed particle-hole hops and the diagonal.
            unsafe {
                exec.upload(exec.ptr(&input)?, &packed)?;
                exec.launch(
                    module.function("probe_gc_rows")?,
                    (1, 1, 1),
                    256,
                    0,
                    &[Arg::P(exec.ptr(&input)?), Arg::P(exec.ptr(&output)?)],
                )?;
                exec.download(&mut actual, exec.ptr(&output)?)
            }
        })
        .unwrap();
        let keys = (0usize..256).filter(|k| k.count_ones() % 2 == 0);
        let states = keys
            .clone()
            .map(|k| (0..8).filter(|i| k & (1 << i) != 0).collect());
        let mut source = keys;
        mvmc_core::gc::visit_stabilized_rows(
            &data,
            &state,
            states,
            |projection, forbidden, row| {
                let key = source.next().unwrap();
                let got = &actual[54 * key..54 * (key + 1)];
                assert!((projection - got[0]).abs() < 8. * f64::EPSILON);
                assert_eq!(got[1] != 0., forbidden, "mask {key}");
                let entries: Vec<_> = row.into_iter().filter(|(_, z)| *z != C::ZERO).collect();
                assert_eq!(got[2] as i32, entries.len() as i32, "mask {key}");
                for ((target, z), entry) in entries.into_iter().zip(got[3..].as_chunks::<3>().0) {
                    assert_eq!(
                        entry[0] as usize,
                        target.iter().fold(0usize, |m, &i| m | (1 << i)),
                        "mask {key}"
                    );
                    // Two duplicate addends per directed label pair and up to
                    // 16 onsite additions, accumulated in the same order.
                    assert!(
                        (C::new(entry[1], entry[2]) - z).norm()
                            <= 8. * f64::EPSILON * z.norm().max(1.),
                        "mask {key}, {target:?}"
                    );
                }
            },
        )
        .unwrap();
    }
}

#[cfg(test)]
fn check_wide_order(engine: &mut tenferro_gpu::cuda::CudaEngine, source: &str) {
    use mvmc_expert_parsers::{Spin, TransferTerm};
    use tenferro_ext::raw_exec::{with_raw_exec, Arg};
    let text = include_str!("../../../../../tests/fixtures/krylov_1140/order.tsv");
    let expected: Vec<_> = text
        .lines()
        .filter(|line| line.starts_with("67\t"))
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .collect();
    assert_eq!(expected.len(), 15);
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 67;
    data.modpara.gc_init_nelec = 4;
    data.modpara.nmp_trans = 1;
    data.modpara.nsp_gauss_leg = 1;
    data.i_flg_orbital_general = 1;
    data.para_qp_trans = vec![C::ONE];
    let spin = |i| if i < 67 { Spin::Up } else { Spin::Down };
    for row in expected.iter().rev() {
        let from = row[1].parse::<i64>().unwrap();
        let to = row[2].parse::<i64>().unwrap();
        data.transfer_terms.push(TransferTerm {
            site1: to % 67,
            spin1: spin(to),
            site2: from % 67,
            spin2: spin(from),
            value: -C::ONE,
        });
    }
    let state = VmcOptimizationState::zeros(67, 4, 0, 0, 1, 0, true, true);
    let mut packed = Vec::new();
    pack(&data, &state, &mut packed).unwrap();
    let mut actual = [0.; 121];
    with_raw_exec(engine, "gc.lanczos.wide_order", |exec| {
        let module = crate::load_module(exec, source, &["probe_wide"])?;
        let input = exec.alloc_f64(packed.len())?;
        let output = exec.alloc_f64(actual.len())?;
        // SAFETY: one thread writes the count and at most 15 eight-double records.
        unsafe {
            exec.upload(exec.ptr(&input)?, &packed)?;
            exec.launch(
                module.function("probe_wide")?,
                (1, 1, 1),
                1,
                0,
                &[Arg::P(exec.ptr(&input)?), Arg::P(exec.ptr(&output)?)],
            )?;
            exec.download(&mut actual, exec.ptr(&output)?)
        }
    })
    .unwrap();
    assert_eq!(actual[0] as usize, expected.len());
    for (entry, row) in actual[1..].as_chunks::<8>().0.iter().zip(expected) {
        for w in 0..3 {
            let word = entry[2 * w] as u64 | ((entry[2 * w + 1] as u64) << 32);
            assert_eq!(word, row[4 + w].parse::<u64>().unwrap(), "{row:?}");
        }
        assert!(
            (C::new(entry[6], entry[7]) - C::from(row[3].parse::<f64>().unwrap())).norm()
                <= f64::EPSILON
        );
    }
}
