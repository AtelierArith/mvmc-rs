use super::*;
use crate::interval::InitialSlater;
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

#[test]
#[ignore = "requires CUDA to inspect both rank slices before a split hop commits"]
fn split_candidates_store_plane_then_walker_within_each_rank() {
    use crate::numerical_comparison::assert_values_close;
    use mvmc_core::parallel::partition_range;

    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let g = IntervalGeometry {
        walkers: 3,
        n: 2,
        ne: 1,
        nsite: 3,
        nqp: 5,
        ngutz: 0,
        nproj: 0,
    };
    // The zero tape proposes moving up-spin 0 to 1. Each down spin labels
    // its walker. A two-electron Pfaffian is the single upper entry.
    // Walker 0 has a zero candidate, walker 1 a zero left shard only.
    let candidate = |w: usize, q: usize| {
        let x = if w == 0 || (w == 1 && q < 2) {
            0.
        } else {
            (10 * w + q) as f64
        };
        [x, -0.5 * x]
    };
    for complex in [false, true] {
        let lanes = 1 + usize::from(complex);
        let len = g.walkers * g.nqp * lanes;
        let mut slater = vec![0.; g.n2() * g.n2() * g.nqp * lanes];
        let mut weights = vec![0.; g.nqp * lanes];
        for q in 0..g.nqp {
            weights[lanes * q] = (q + 1) as f64;
            for w in 0..g.walkers {
                let down = g.nsite + w;
                for (up, z) in [[1., 0.], candidate(w, q)].into_iter().enumerate() {
                    for l in 0..lanes {
                        slater[lanes * (up + g.n2() * (down + g.n2() * q)) + l] = z[l];
                        slater[lanes * (down + g.n2() * (up + g.n2() * q)) + l] = -z[l];
                    }
                }
            }
        }
        let host = IntervalHost {
            ele: &[0, 0, 0, 1, 0, 2],
            inv: &[],
            pf: &[],
            slater: &slater,
            weights: &weights,
            gutz: &[-1; 3],
            jast: &[-1; 9],
            params: &[],
        };
        let sampler = IntervalSampler::prepare_for_rebuild(
            &mut backend,
            g,
            &host,
            1,
            complex,
            true,
            InitialSlater::Host,
        )
        .unwrap();
        let mut live = ResidentInterval::from_sampler(&mut backend, sampler, 754).unwrap();
        live.delayed_updates = false;
        with_raw_exec(&mut backend, "split.packet.layout", |exec| {
            let module = crate::load_module(exec, INTERVAL_KERNELS)?;
            let packet = exec.alloc_f64(len)?;
            // SAFETY: one rebuild flag per walker.
            unsafe { exec.upload(exec.ptr(&live.sampler.rebuild)?, &[1i32; 3])? };
            live.enqueue_rebuild(exec, &module)?;
            live.fill_split_tape(exec, 1, Some(&[0u32; 15]))?;
            // Both producers restore the chain, so one device can fill both
            // contiguous slices before the consumer reads the complete packet.
            let mut expected = vec![];
            for r in 0..2 {
                let owned = partition_range(g.nqp, 2, r);
                live.enqueue_split_hop(exec, 0, owned.clone(), &packet, false, true)?;
                for w in 0..g.walkers {
                    for q in owned.clone() {
                        expected.extend_from_slice(&candidate(w, q)[..lanes]);
                    }
                }
            }
            live.enqueue_split_hop(exec, 0, 2..5, &packet, true, false)?;
            let mut actual = vec![0f64; len];
            let mut labels = [0i32; 6];
            let mut logs = [0f64; 3];
            let mut error = [0i32];
            // SAFETY: exact packet, label, log overlap and status extents.
            unsafe {
                exec.download(&mut actual, exec.ptr(&packet)?)?;
                exec.download(&mut labels, exec.ptr(&live.sampler.ele)?)?;
                exec.download(&mut logs, exec.ptr(&live.sampler.logip)?)?;
                exec.download(&mut error, exec.ptr(&live.error)?)?;
            }
            assert_eq!(error, [0]);
            // The n=2 ratio uses a unit pivot and one nonzero product.
            let eps = 8. * f64::EPSILON;
            assert_values_close(actual, expected, eps, eps, "split Pfaffian packet");
            assert_eq!(labels, [0, 0, 1, 1, 1, 2]);
            // Weighted totals for the original walker and two accepted hops.
            // Allow another rounding step for the complex norm and logarithm.
            let scale = if complex { 1.25f64.sqrt() } else { 1. };
            let expected = [15., 158. * scale, 340. * scale].map(f64::ln);
            assert_values_close(logs, expected, eps, eps, "split overlap");
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn complex_rbm_indices_address_coefficients_instead_of_individual_lanes() {
    // One site and one general neuron with a hidden bias only.
    let mut tables = [-1, -1, -1, -1, 2, 0, -1, -1];
    let validate = |t: &[i32], weights: &[f64]| validate_rbm_tables(1, t, weights, 1, true);
    validate(&tables, &[0.2, -0.3]).unwrap();
    assert!(validate(&tables, &[0.2]).is_err());
    assert!(validate(&tables, &[0.2, f64::INFINITY]).is_err());
    tables[5] = 1;
    assert!(validate(&tables, &[0.2, -0.3]).is_err());
}

#[test]
fn resident_geometry_fits_shared_memory_and_whole_warp_groups() {
    for n in (2..=crate::pfaffian::MAX_N).step_by(2) {
        for nqp in [1, 2, 3, 4, 8, 16, 32] {
            let g = IntervalGeometry {
                walkers: 1,
                n,
                ne: n / 2,
                nsite: n,
                nqp,
                ngutz: 0,
                nproj: 0,
            };
            let launch = g.resident_launch(false, false).unwrap();
            assert!(launch.dynamic <= 48 * 1024, "n={n} nqp={nqp}");
            assert_eq!(launch.threads as usize % (32 * launch.groups), 0);
            assert!(launch.groups <= nqp);
            if let Ok(legacy) = g.legacy_launch() {
                assert!(legacy.dynamic <= 48 * 1024);
                assert_eq!(legacy.threads as usize % (32 * legacy.groups), 0);
                assert!(legacy.groups <= nqp);
            }
        }
    }
}

#[test]
fn complex_update_groups_fit_shared_memory_at_dispatch_boundaries() {
    for (n, nqp) in [
        (62, 16),
        (64, 3),
        (64, 4),
        (128, 5),
        (128, 16),
        (130, 16),
        (128, 500),
        (128, 2600),
    ] {
        let g = IntervalGeometry {
            walkers: 1,
            n,
            ne: n / 2,
            nsite: n,
            nqp,
            ngutz: 0,
            nproj: 0,
        };
        let launch = g.resident_launch(true, false).unwrap();
        assert!(launch.dynamic <= 48 * 1024, "n={n} nqp={nqp}");
        // One vector triplet per active warp at L128; oversized QP metadata
        // falls back to the original single triplet without rejecting input.
        if n == 128 && nqp == 16 {
            assert_eq!(launch.dynamic, 512 + (16 + 12 * 128) * 16 + 32);
        }
        if nqp == 500 {
            assert_eq!(launch.dynamic, 512 + (500 + 3 * 128) * 16 + 32);
        }
    }
}

#[test]
#[ignore = "requires CUDA; queued inverse updates against independently refactored matrices"]
fn delayed_updates_flush_partial_queues_and_rebuild_boundaries() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // Include both ends of the separate small-real factor entry and the
    // neighboring large-real route. The last iteration forces a rebuild.
    for (n, ns) in [(64, 48), (126, 80), (128, 80), (130, 80), (192, 128)] {
        let w = 2;
        let nq = 3; // a partial final QP group
        let g = IntervalGeometry {
            walkers: w,
            n,
            ne: n / 2,
            nsite: ns,
            nqp: nq,
            ngutz: 0,
            nproj: 0,
        };
        let slater = random_planes::<f64>(2 * ns, nq, 517 + n as u64);
        let ele: Vec<_> = (0..w * n).map(|i| (i % (n / 2)) as i32).collect();
        let gather = |cfg: &[i32]| {
            let mut matrices = vec![0.; w * nq * n * n];
            for walker in 0..w {
                for q in 0..nq {
                    for j in 0..n {
                        for i in 0..n {
                            let ri = cfg[walker * n + i] as usize + if i >= n / 2 { ns } else { 0 };
                            let rj = cfg[walker * n + j] as usize + if j >= n / 2 { ns } else { 0 };
                            matrices[(walker * nq + q) * n * n + i + j * n] =
                                slater[q * 4 * ns * ns + ri + 2 * ns * rj];
                        }
                    }
                }
            }
            matrices
        };
        let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, &gather(&ele), n, nq, w).unwrap();
        let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
        let gutz = vec![-1; ns];
        let jast = vec![-1; ns * ns];
        let host = IntervalHost {
            ele: &ele,
            inv: &inv,
            pf: &cpu.pf,
            slater: &slater,
            weights: &[1., 0.5, 0.25],
            gutz: &gutz,
            jast: &jast,
            params: &[],
        };
        let mut resident = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, g, &host, 9, 79)
        }
        .unwrap();
        let mut rng = sfmt19937::Sfmt19937Rng::new(79);
        let mut expected_cfg = ele.clone();
        let mut max_residual = 0f64;
        let mut max_relative = 0f64;
        let mut max_pf_error = 0f64;
        for (iteration, hops) in [0, 1, 2, 3, 4, 5, 9, 5].into_iter().enumerate() {
            let mut tape: Vec<_> = (0..w * hops * 5).map(|_| rng.gen_rand32()).collect();
            // Finite nonzero proposals always accept with log(u)=-Inf. This
            // deterministically covers every partial queue length and same-site
            // corrections while retaining independent random matrices/moves.
            for word in tape.iter_mut().skip(4).step_by(5) {
                *word = 0;
            }
            // Independent scalar replay of the proposal words, including the
            // partially occupied final site group and repeated electron slots.
            for hop in 0..hops {
                for walker in 0..w {
                    let words = &tape[5 * (walker + w * hop)..];
                    let spin = (words[1] >> 31) as usize;
                    let slot = words[0] as usize % (n / 2);
                    let cfg = &mut expected_cfg
                        [walker * n + spin * n / 2..walker * n + (spin + 1) * n / 2];
                    let empty: Vec<_> = (0..ns as i32).filter(|r| !cfg.contains(r)).collect();
                    cfg[slot] = empty[words[2] as usize % empty.len()];
                }
            }
            let borrowed = &mut resident;
            let (cfg, actual_inv, pf, accepted) = {
                let s: &mut CudaEngine = &mut backend;
                {
                    with_raw_exec(s, "delayed.residual", |exec| {
                        let r = &borrowed.sampler;
                        unsafe {
                            exec.upload(exec.ptr(&r.tape)?, &tape)?;
                            if iteration == 7 {
                                exec.upload(exec.ptr(&r.aw)?, &[ns as i32; 2])?;
                            }
                        }
                        borrowed.enqueue_hops(exec, hops)?;
                        let mut cfg = vec![0i32; w * n];
                        let mut inv = vec![0.; w * nq * n * n];
                        let mut pf = vec![0.; w * nq];
                        let mut accepted = vec![0i32; w];
                        let mut error = [0i32];
                        unsafe {
                            exec.download(&mut cfg, exec.ptr(&r.ele)?)?;
                            exec.download(&mut inv, exec.ptr(&r.inv)?)?;
                            exec.download(&mut pf, exec.ptr(&r.pf)?)?;
                            exec.download(&mut accepted, exec.ptr(&borrowed.total_accepts)?)?;
                            exec.download(&mut error, exec.ptr(&borrowed.error)?)?;
                        }
                        assert_eq!(error, [0]);
                        Ok((cfg, inv, pf, accepted))
                    })
                }
            }
            .unwrap();
            assert_eq!(accepted, vec![hops as i32; w]);
            assert_eq!(cfg, expected_cfg);
            let planes = gather(&cfg);
            let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, w).unwrap();
            for q in 0..w * nq {
                let a = &planes[q * n * n..(q + 1) * n * n];
                let expected = &cpu.inv[q * n * n..(q + 1) * n * n];
                let actual = &actual_inv[q * n * n..(q + 1) * n * n];
                let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                let cond = norm(a) * norm(expected);
                // Accumulated rank-two updates use the same dimension/condition
                // bound as the factor gate, scaled by the 29 moves in this chain.
                let bound = 16. * 29. * n as f64 * f64::EPSILON * cond;
                let mut residual = 0f64;
                for j in 0..n {
                    for i in 0..n {
                        let x = (0..n)
                            .map(|k| -a[i + k * n] * actual[k + j * n])
                            .sum::<f64>();
                        residual = residual.max((x - f64::from(i == j)).abs());
                    }
                }
                let relative = actual
                    .iter()
                    .zip(expected)
                    .map(|(x, y)| (x + y).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / norm(expected);
                let pf_error = ((pf[q] - cpu.pf[q]) / cpu.pf[q]).abs();
                max_residual = max_residual.max(residual);
                max_relative = max_relative.max(relative);
                max_pf_error = max_pf_error.max(pf_error);
                assert!(residual<=bound && relative<=bound && pf_error<=bound,
                    "n={n} hop={hops} plane={q} residual={residual:e} inverse={relative:e} pf={pf_error:e} bound={bound:e}");
            }
        }
        eprintln!("delayed n={n} max inverse residual={max_residual:e} relative inverse={max_relative:e} relative pf={max_pf_error:e}");
    }
}

#[test]
#[ignore = "requires CUDA; inspect the paired factorization before a full retry"]
fn paired_rebuild_stops_before_scaling_an_overflowing_pivot() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let n = 128;
    let tiny = f64::MIN_POSITIVE / 256.;
    // The four warps must agree on the stop condition whether or not a
    // permutation is required. The second pivot has a pending panel update.
    let cases = [
        (n - 1, false, 1.),
        (n - 1, true, 2.),
        (n - 1, false, tiny),
        (n - 1, true, tiny),
        (n - 3, false, tiny),
        (n - 3, true, tiny),
        (n - 1, false, 0.),
        (n - 1, false, f64::INFINITY),
    ];
    let g = IntervalGeometry {
        walkers: 1,
        n,
        ne: n / 2,
        nsite: n / 2,
        nqp: cases.len(),
        ngutz: 0,
        nproj: 0,
    };
    let mut slater = vec![0.; n * n * g.nqp];
    for (plane, (k, swap, pivot)) in slater.chunks_exact_mut(n * n).zip(cases) {
        for j in (1..n).step_by(2) {
            let value = if j == k { pivot } else { 1. };
            // Exchange k-1 and k-2 in both axes of a block diagonal matrix.
            let row = j - 1 - usize::from(swap && j == k);
            let col = j + usize::from(swap && j == k - 2);
            plane[row + n * col] = value;
            plane[col + n * row] = -value;
        }
    }
    // Identity configuration. Supply the table directly to the rebuild
    // path so even an invalid pivot reaches the device factorization.
    let host = IntervalHost {
        ele: &(0..n).map(|i| (i % g.ne) as i32).collect::<Vec<_>>(),
        inv: &[],
        pf: &[],
        slater: &slater,
        weights: &vec![1.; g.nqp],
        gutz: &[],
        jast: &[],
        params: &[],
    };
    let sampler = IntervalSampler::prepare_for_rebuild(
        &mut backend,
        g,
        &host,
        0,
        false,
        false,
        InitialSlater::Host,
    )
    .unwrap();
    let live = ResidentInterval::from_sampler(&mut backend, sampler, 1441).unwrap();
    with_raw_exec(&mut backend, "paired.pivot", |exec| {
        let module = crate::load_module(exec, INTERVAL_KERNELS)?;
        let s = &live.sampler;
        // SAFETY: one walker and one rebuild flag.
        unsafe { exec.upload(exec.ptr(&s.rebuild)?, &[1i32])? };
        assert!(live.enqueue_paired_factor(exec, &module, &s.rebuild)?);
        let mut status = vec![0i32; g.nqp];
        let mut pf = vec![0f64; g.nqp];
        let mut scratch = vec![0f64; slater.len()];
        let mut fallback = [0i32];
        // SAFETY: one plane per case and one retry flag per walker.
        unsafe {
            exec.download(&mut status, exec.ptr(&s.pfinv_st)?)?;
            exec.download(&mut pf, exec.ptr(&s.pfinv_pf)?)?;
            exec.download(&mut scratch, exec.ptr(&s.planes)?)?;
            exec.download(&mut fallback, exec.ptr(&live.fallback)?)?;
        }
        assert_eq!(status, [0, 0, -1, -1, -1, -1, 127, 127]);
        assert_eq!(fallback, [1]);
        // The two regular products contain only unit factors and one
        // signed power of two. Failed planes publish the zero sentinel.
        assert!((pf[0] - 1.).abs() <= f64::EPSILON);
        assert!((pf[1] + 2.).abs() <= 2. * f64::EPSILON);
        assert!(pf[2..].iter().all(|&p| p == 0.));
        for (q, &(k, swap, _)) in cases.iter().enumerate().take(6).skip(2) {
            let row = k - 1 - usize::from(swap);
            // The rejected entry must still be the original input label,
            // before either moving the pivot or consuming it as a factor.
            assert_eq!(scratch[q * n * n + row + n * k], tiny, "plane {q}");
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; independent CPU factors and inverse residuals"]
fn paired_rebuild_matches_cpu_and_preserves_failed_or_masked_walkers() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // Non-power-of-two dimensions exercise partial panels; 512 reduces panel
    // capacity to fit the shared-memory budget. Cancellation invokes fallback.
    for (n, cancellation) in [
        (128, false),
        (130, false),
        (256, false),
        (512, false),
        (128, true),
    ] {
        let nq = 2;
        let g = IntervalGeometry {
            walkers: 2,
            n,
            ne: n / 2,
            nsite: n / 2,
            nqp: nq,
            ngutz: 0,
            nproj: 0,
        };
        let mut planes = random_planes::<f64>(n, nq, 771 + n as u64);
        if cancellation {
            let (first, second) = planes.split_at_mut(n * n);
            second.copy_from_slice(first);
        }
        let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, 1).unwrap();
        // For the identity configuration the Slater and factorization planes coincide.
        let ele: Vec<_> = (0..g.walkers * n).map(|i| (i % g.ne) as i32).collect();
        let initial_inv = vec![0.; g.walkers * nq * n * n];
        let initial_pf = vec![1.; g.walkers * nq];
        let weights = [
            1.,
            if cancellation {
                -1. + 2f64.powi(-40)
            } else {
                0.125
            },
        ];
        let gutz = vec![-1; g.nsite];
        let jast = vec![-1; g.nsite * g.nsite];
        let host = IntervalHost {
            ele: &ele,
            inv: &initial_inv,
            pf: &initial_pf,
            slater: &planes,
            weights: &weights,
            gutz: &gutz,
            jast: &jast,
            params: &[],
        };
        let resident = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, g, &host, 0, 79)
        }
        .unwrap();
        { let s: &mut CudaEngine = &mut backend; {
            with_raw_exec(s, "paired.verify", |exec| {
            let module = crate::load_module(exec, INTERVAL_KERNELS)?;
            let r = &resident.sampler;
            unsafe { exec.upload(exec.ptr(&r.rebuild)?, &[1i32, 0])?; }
            resident.enqueue_rebuild(exec, &module)?;
            let mut inv = initial_inv.clone();
            let mut pf = initial_pf.clone();
            let mut fallback = [0i32; 2];
            let mut error = [0i32];
            unsafe {
                exec.download(&mut inv, exec.ptr(&r.inv)?)?;
                exec.download(&mut pf, exec.ptr(&r.pf)?)?;
                exec.download(&mut fallback, exec.ptr(&resident.fallback)?)?;
                exec.download(&mut error, exec.ptr(&resident.error)?)?;
            }
            assert_eq!(error, [0]);
            assert_eq!(fallback, [i32::from(cancellation), 0]);
            assert!(inv[nq*n*n..].iter().all(|x| x.abs() < 1e-300));
            assert!(pf[nq..].iter().all(|x| (x - 1.).abs() < 1e-15));
            for q in 0..nq {
                let a = &planes[q*n*n..(q+1)*n*n];
                let expected = &cpu.inv[q*n*n..(q+1)*n*n];
                let actual = &inv[q*n*n..(q+1)*n*n];
                let norm = |v: &[f64]| v.iter().map(|x| x*x).sum::<f64>().sqrt();
                let cond = norm(a) * norm(expected);
                let bound = 16. * n as f64 * f64::EPSILON * cond;
                let diff = actual.iter().zip(expected).map(|(x,y)| (x+y).powi(2)).sum::<f64>().sqrt() / norm(expected);
                let pf_error = ((pf[q] - cpu.pf[q]) / cpu.pf[q]).abs();
                assert!(diff <= bound && pf_error <= bound, "n={n} q={q} inverse={diff:e} pf={pf_error:e} bound={bound:e}");
                let mut residual = 0f64;
                for j in 0..n { for i in 0..n {
                    let v = (0..n).map(|k| -a[i+k*n]*actual[k+j*n]).sum::<f64>();
                    residual = residual.max((v - f64::from(i==j)).abs());
                }}
                assert!(residual <= bound, "n={n} residual={residual:e} bound={bound:e}");
                eprintln!("paired n={n} q={q} cancellation={cancellation} inverse={diff:e} pf={pf_error:e} residual={residual:e} bound={bound:e}");
            }
            // Both the paired attempt and its conventional retry must fail on
            // a singular matrix, without publishing over the previous tables.
            unsafe { exec.zero_bytes(exec.ptr(&r.slater)?, planes.len()*8)?; }
            resident.enqueue_rebuild(exec, &module)?;
            let mut failed_inv = vec![0.; inv.len()];
            let mut failed_pf = vec![0.; pf.len()];
            unsafe {
                exec.download(&mut failed_inv, exec.ptr(&r.inv)?)?;
                exec.download(&mut failed_pf, exec.ptr(&r.pf)?)?;
                exec.download(&mut error, exec.ptr(&resident.error)?)?;
            }
            assert_eq!(error, [1]);
            assert!(failed_inv.iter().zip(&inv).all(|(a,b)| (a-b).abs() <= 1e-15));
            assert!(failed_pf.iter().zip(&pf).all(|(a,b)| (a-b).abs() <= 1e-15));
            Ok(())
            })
        } }.unwrap();
    }
}

#[test]
#[ignore = "requires CUDA"]
fn failed_rebuild_is_latched_and_cannot_publish_results() {
    let devices = cuda_devices().unwrap();
    let mut backend = CudaEngine::open(devices[0].id()).unwrap();
    let g = IntervalGeometry {
        walkers: 2,
        n: 2,
        ne: 1,
        nsite: 2,
        nqp: 1,
        ngutz: 0,
        nproj: 0,
    };
    let mut slater = vec![0.0f64; 16];
    for i in 0..4 {
        for j in 0..i {
            slater[i + 4 * j] = 1.;
            slater[j + 4 * i] = -1.;
        }
    }
    let inv = [0., -1., 1., 0., 0., -1., 1., 0.];
    let h = IntervalHost {
        ele: &[0, 0, 1, 1],
        inv: &inv,
        pf: &[1., 1.],
        slater: &slater,
        weights: &[1.],
        gutz: &[-1; 2],
        jast: &[-1; 4],
        params: &[],
    };
    let mut resident = {
        let s: &mut CudaEngine = &mut backend;
        ResidentInterval::prepare(s, g, &h, 7, 79)
    }
    .unwrap();
    let borrowed = &mut resident;
    {
        let s: &mut CudaEngine = &mut backend;
        {
            with_raw_exec(s, "resident.failure.inject", |exec| {
                // Replace the Slater table by a singular one at the parameter-refresh
                // boundary, then request a rebuild. Failed factors must not publish zeros.
                let sampler = &borrowed.sampler;
                let module = crate::load_module(exec, INTERVAL_KERNELS)?;
                unsafe {
                    exec.zero_bytes(exec.ptr(&sampler.slater)?, 16 * 8)?;
                    exec.upload(exec.ptr(&sampler.rebuild)?, &[1i32, 1])?;
                }
                borrowed.enqueue_rebuild(exec, &module)?;
                let mut actual_inv = [0.0f64; 8];
                let mut actual_pf = [0.0f64; 2];
                unsafe {
                    exec.download(&mut actual_inv, exec.ptr(&sampler.inv)?)?;
                    exec.download(&mut actual_pf, exec.ptr(&sampler.pf)?)?;
                }
                for (a, b) in actual_inv.iter().zip(inv) {
                    assert!((a - b).abs() < 1e-15);
                }
                for p in actual_pf {
                    assert!((p - 1.).abs() < 1e-15);
                }
                Ok(())
            })
        }
    }
    .unwrap();
    assert!({
        let s: &mut CudaEngine = &mut backend;
        resident.check_status(s)
    }
    .is_err());
    {
        let s: &mut CudaEngine = &mut backend;
        resident.advance(s)
    }
    .unwrap();
    assert!({
        let s: &mut CudaEngine = &mut backend;
        resident.snapshot(s)
    }
    .is_err());
    assert!({
        let s: &mut CudaEngine = &mut backend;
        resident.accepted(s)
    }
    .is_err());
}

#[test]
fn status_codes_match_the_device_protocol() {
    let stages = [
        ResidentFailure::Rebuild,
        ResidentFailure::Energy,
        ResidentFailure::Sr,
        ResidentFailure::Parameters,
        ResidentFailure::Schedule,
        ResidentFailure::Derivatives,
        ResidentFailure::Cg,
        ResidentFailure::CgFailed,
        ResidentFailure::BackflowImaginary,
    ];
    for (i, expected) in stages.into_iter().enumerate() {
        let code = i as i32 + 1;
        assert_eq!(ResidentFailure::from_status(code), Some(expected));
        assert_eq!(expected.code(), Some(code));
    }
    assert_eq!(ResidentFailure::from_status(0), None);
    assert_eq!(
        ResidentFailure::from_status(99),
        Some(ResidentFailure::Unknown(99))
    );
    assert!(ResidentFailure::Sr.to_string().contains("device status 3"));
}

/// Column-major skew planes of the electron sites `cfg` (`[walker][n]`), as
/// gathered by `interval_resident_factor` from a column-major Slater table.
fn gather_planes(cfg: &[i32], slater: &[f64], n: usize, ns: usize, nq: usize) -> Vec<f64> {
    let (w, ne) = (cfg.len() / n, n / 2);
    let mut matrices = vec![0.; w * nq * n * n];
    for walker in 0..w {
        for q in 0..nq {
            for j in 0..n {
                for i in 0..n {
                    let ri = cfg[walker * n + i] as usize + if i >= ne { ns } else { 0 };
                    let rj = cfg[walker * n + j] as usize + if j >= ne { ns } else { 0 };
                    matrices[(walker * nq + q) * n * n + i + j * n] =
                        slater[q * 4 * ns * ns + ri + 2 * ns * rj];
                }
            }
        }
    }
    matrices
}

/// Independent CPU Pfaffians (PFAPACK); a zero pivot is an exact zero.
fn cpu_pfaffians(planes: &[f64], n: usize) -> Vec<f64> {
    use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
    let count = planes.len() / (n * n);
    let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, planes, n, count, 1).unwrap();
    cpu.pf
        .iter()
        .zip(&cpu.status)
        .map(|(&p, s)| if *s == PlaneStatus::Ok { p } else { 0. })
        .collect()
}

/// Max residual of `A * (-inv) - I` and the delayed-update bound for `moves`.
fn inverse_check(a: &[f64], inv: &[f64], reference: &[f64], n: usize, moves: f64) -> (f64, f64) {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let bound = 16. * moves * n as f64 * f64::EPSILON * norm(a) * norm(reference);
    let mut residual = 0f64;
    for j in 0..n {
        for i in 0..n {
            let x = (0..n).map(|k| -a[i + k * n] * inv[k + j * n]).sum::<f64>();
            residual = residual.max((x - f64::from(i == j)).abs());
        }
    }
    (residual, bound)
}

/// Issue #573, Julia `cached_sampling.jl` `:zero_qp`. An accepted hop whose
/// total overlap is finite and nonzero while one candidate QP plane Pfaffian
/// is exactly zero refactors the walker in the hop kernel. The singular plane
/// becomes invalid (Pf 0) and the walker continues with full Pfaffians. A later
/// move off the singular site makes it valid again, back on the inverse path.
/// The all-singular case is an ordinary rejection. Every decision and table is
/// checked against an independent CPU replay with PFAPACK Pfaffians.
#[test]
#[ignore = "requires CUDA; per-plane recovery against independent CPU factors"]
fn accepted_hop_with_singular_candidate_plane_recovers_per_plane() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // n=2: immediate updates; n=128: the four-update queue holds two pending
    // updates when the singular proposal arrives.
    for ((n, ns), all_planes) in [(2, 2), (128, 80)]
        .into_iter()
        .flat_map(|g| [(g, false), (g, true)])
    {
        let (w, nq, ne) = (2, 2, n / 2);
        let weights = [1., 0.5];
        let g = IntervalGeometry {
            walkers: w,
            n,
            ne,
            nsite: ns,
            nqp: nq,
            ngutz: 0,
            nproj: 0,
        };
        let mut slater = random_planes::<f64>(2 * ns, nq, 573 + n as u64);
        // Up-spin site `ne` is empty initially and is the first empty
        // destination. Zeroing its row/column makes every configuration that
        // occupies it exactly singular in the selected planes.
        for q in 0..if all_planes { nq } else { 1 } {
            for r in 0..2 * ns {
                slater[q * 4 * ns * ns + ne + 2 * ns * r] = 0.;
                slater[q * 4 * ns * ns + r + 2 * ns * ne] = 0.;
            }
        }
        let ele: Vec<_> = (0..w * n).map(|i| (i % ne) as i32).collect();
        let cpu = pfaffian_inverse_batched(
            &Backend::CpuPfapack,
            &gather_planes(&ele, &slater, n, ns, nq),
            n,
            nq,
            w,
        )
        .unwrap();
        assert!(cpu.pf.iter().all(|p| p.is_finite() && *p != 0.));
        let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
        let (gutz, jast) = (vec![-1; ns], vec![-1; ns * ns]);
        let host = IntervalHost {
            ele: &ele,
            inv: &inv,
            pf: &cpu.pf,
            slater: &slater,
            weights: &weights,
            gutz: &gutz,
            jast: &jast,
            params: &[],
        };
        let hops = 5;
        let mut resident = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, g, &host, hops, 79)
        }
        .unwrap();
        // Walker 0: two down hops, the up hop of slot s0 to site `ne`, a down
        // hop, then slot s0 moves off `ne`. Walker 1: five down hops. u=0
        // accepts every finite nonzero total.
        let mut rng = sfmt19937::Sfmt19937Rng::new(573);
        let mut tape: Vec<u32> = (0..w * hops * 5).map(|_| rng.gen_rand32()).collect();
        let slot = tape[5 * (2 * w)] % ne as u32;
        for hop in 0..hops {
            for walker in 0..w {
                let t = &mut tape[5 * (walker + w * hop)..5 * (walker + w * hop) + 5];
                t[4] = 0;
                if walker == 0 && (hop == 2 || hop == 4) {
                    t[0] = slot;
                    t[1] &= !(1 << 31);
                    if hop == 2 {
                        t[2] = 0;
                    }
                } else {
                    t[1] |= 1 << 31;
                }
            }
        }
        // Independent CPU replay: proposal words, then exact CPU totals.
        let mut expected = ele.clone();
        let mut expected_accepts = [0; 2];
        let mut checkpoints = vec![];
        for hop in 0..hops {
            for walker in 0..w {
                let words = &tape[5 * (walker + w * hop)..];
                let spin = (words[1] >> 31) as usize;
                let mut candidate = expected[walker * n..(walker + 1) * n].to_vec();
                let c = &mut candidate[spin * ne..(spin + 1) * ne];
                let empty: Vec<_> = (0..ns as i32).filter(|r| !c.contains(r)).collect();
                c[words[0] as usize % ne] = empty[words[2] as usize % empty.len()];
                let pf = cpu_pfaffians(&gather_planes(&candidate, &slater, n, ns, nq), n);
                let total = pf.iter().zip(weights).map(|(p, w)| p * w).sum::<f64>();
                if total.is_finite() && total != 0. {
                    expected[walker * n..(walker + 1) * n].copy_from_slice(&candidate);
                    expected_accepts[walker] += 1;
                }
            }
            checkpoints.push(expected.clone());
        }
        assert!(checkpoints[2][0..ne].contains(&(ne as i32)) || all_planes);
        assert!(!checkpoints[4][0..ne].contains(&(ne as i32)));
        let label = format!("n={n} all_planes={all_planes}");
        // Two calls: three proposals, then the remaining two from a new tape.
        for (call, range) in [(0usize, 0..3usize), (1, 3..5)] {
            let segment = &tape[5 * w * range.start..5 * w * range.end];
            let borrowed = &mut resident;
            let (cfg, actual_inv, pf, valid, logip, error) = {
                let s: &mut CudaEngine = &mut backend;
                with_raw_exec(s, "singular.plane", |exec| {
                    let r = &borrowed.sampler;
                    unsafe {
                        exec.upload(exec.ptr(&r.tape)?, segment)?;
                    }
                    borrowed.enqueue_hops(exec, range.len())?;
                    let mut cfg = vec![0i32; w * n];
                    let mut inv = vec![0f64; w * nq * n * n];
                    let mut pf = vec![0f64; w * nq];
                    let mut valid = vec![0i32; w * nq];
                    let mut logip = vec![0f64; w];
                    let mut error = [0i32];
                    unsafe {
                        exec.download(&mut cfg, exec.ptr(&r.ele)?)?;
                        exec.download(&mut inv, exec.ptr(&r.inv)?)?;
                        exec.download(&mut pf, exec.ptr(&r.pf)?)?;
                        exec.download(&mut valid, exec.ptr(&borrowed.valid)?)?;
                        exec.download(&mut logip, exec.ptr(&r.logip)?)?;
                        exec.download(&mut error, exec.ptr(&borrowed.error)?)?;
                    }
                    Ok((cfg, inv, pf, valid, logip, error[0]))
                })
            }
            .unwrap();
            assert_eq!(error, 0, "{label} call={call}");
            assert_eq!(cfg, checkpoints[range.end - 1], "{label} call={call}");
            let expected_valid: Vec<i32> = if call == 0 && !all_planes {
                vec![0, 1, 1, 1]
            } else {
                vec![1; 4]
            };
            assert_eq!(valid, expected_valid, "{label} call={call}");
            let planes = gather_planes(&cfg, &slater, n, ns, nq);
            let reference =
                pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, w).unwrap();
            let exact = cpu_pfaffians(&planes, n);
            for walker in 0..w {
                let ip = (0..nq)
                    .map(|q| weights[q] * exact[walker * nq + q])
                    .sum::<f64>();
                assert!(
                    (logip[walker] - ip.abs().ln()).abs() <= 1e-10,
                    "{label} call={call} walker={walker} logip"
                );
            }
            for plane in 0..w * nq {
                if valid[plane] == 0 {
                    assert_eq!(pf[plane], 0., "{label} invalid plane publishes Pf=0");
                    continue;
                }
                let span = plane * n * n..(plane + 1) * n * n;
                let (residual, bound) = inverse_check(
                    &planes[span.clone()],
                    &actual_inv[span.clone()],
                    &reference.inv[span],
                    n,
                    5.,
                );
                let pf_error = ((pf[plane] - exact[plane]) / exact[plane]).abs();
                assert!(
                    residual <= bound && pf_error <= bound,
                    "{label} call={call} plane={plane} residual={residual:e} pf={pf_error:e} bound={bound:e}"
                );
            }
        }
        // `accepted` reports the most recent call (proposals 3 and 4); an
        // accepted hop always moves to an empty site.
        let expected_last: Vec<i32> = (0..w)
            .map(|walker| {
                (3..5)
                    .filter(|&hop| {
                        checkpoints[hop][walker * n..(walker + 1) * n]
                            != checkpoints[hop - 1][walker * n..(walker + 1) * n]
                    })
                    .count() as i32
            })
            .collect();
        let accepted = {
            let s: &mut CudaEngine = &mut backend;
            resident.accepted(s)
        }
        .unwrap();
        assert_eq!(accepted, expected_last, "{label}");
        // Every proposal with a nonzero total accepts; only the all-singular
        // destination of walker 0 can be rejected.
        assert_eq!(expected_accepts[1], 5, "{label}");
        if !all_planes {
            assert_eq!(expected_accepts[0], 5, "{label}");
        }
    }
}

/// Julia `cached_sampling.jl` `:invalid` and `:threshold`: a walker whose
/// plane is flagged invalid although nonsingular takes the full-Pfaffian
/// proposal path and refactors on its first accept. Its trajectory matches
/// the inverse path; the flag is restored by that refactor. A preset accepted
/// window also crosses the scheduled rebuild boundary on the first accept.
#[test]
#[ignore = "requires CUDA; full-Pfaffian proposals against the inverse path"]
fn invalid_flag_full_pfaffian_path_matches_inverse_path() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for (n, ns) in [(16, 12), (128, 80)] {
        for threshold in [false, true] {
            let (w, nq, ne, hops) = (3, 2, n / 2, 20);
            let g = IntervalGeometry {
                walkers: w,
                n,
                ne,
                nsite: ns,
                nqp: nq,
                ngutz: 0,
                nproj: 0,
            };
            let slater = random_planes::<f64>(2 * ns, nq, 88 + n as u64);
            let ele: Vec<_> = (0..w * n).map(|i| (i % ne) as i32).collect();
            let cpu = pfaffian_inverse_batched(
                &Backend::CpuPfapack,
                &gather_planes(&ele, &slater, n, ns, nq),
                n,
                nq,
                w,
            )
            .unwrap();
            let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
            let (gutz, jast) = (vec![-1; ns], vec![-1; ns * ns]);
            let host = IntervalHost {
                ele: &ele,
                inv: &inv,
                pf: &cpu.pf,
                slater: &slater,
                weights: &[1., 0.25],
                gutz: &gutz,
                jast: &jast,
                params: &[],
            };
            let mut rng = sfmt19937::Sfmt19937Rng::new(9281 + n as u32);
            let tape: Vec<u32> = (0..w * hops * 5).map(|_| rng.gen_rand32()).collect();
            let mut results = vec![];
            for flagged in [false, true] {
                let mut resident = {
                    let s: &mut CudaEngine = &mut backend;
                    ResidentInterval::prepare(s, g, &host, hops, 79)
                }
                .unwrap();
                let borrowed = &mut resident;
                let result = {
                    let s: &mut CudaEngine = &mut backend;
                    with_raw_exec(s, "invalid.flag", |exec| {
                        let r = &borrowed.sampler;
                        unsafe {
                            exec.upload(exec.ptr(&r.tape)?, &tape)?;
                            if flagged {
                                exec.upload(exec.ptr(&borrowed.valid)?, &[1i32, 0, 1, 1, 0, 1])?;
                            }
                            if threshold {
                                exec.upload(exec.ptr(&r.aw)?, &vec![ns as i32; w])?;
                            }
                        }
                        borrowed.enqueue_hops(exec, hops)?;
                        let mut cfg = vec![0i32; w * n];
                        let mut inv = vec![0f64; w * nq * n * n];
                        let mut pf = vec![0f64; w * nq];
                        let mut valid = vec![0i32; w * nq];
                        let mut logip = vec![0f64; w];
                        let mut accepted = vec![0i32; w];
                        let mut error = [0i32];
                        unsafe {
                            exec.download(&mut cfg, exec.ptr(&r.ele)?)?;
                            exec.download(&mut inv, exec.ptr(&r.inv)?)?;
                            exec.download(&mut pf, exec.ptr(&r.pf)?)?;
                            exec.download(&mut valid, exec.ptr(&borrowed.valid)?)?;
                            exec.download(&mut logip, exec.ptr(&r.logip)?)?;
                            exec.download(&mut accepted, exec.ptr(&borrowed.total_accepts)?)?;
                            exec.download(&mut error, exec.ptr(&borrowed.error)?)?;
                        }
                        assert_eq!(error, [0]);
                        Ok((cfg, inv, pf, valid, logip, accepted))
                    })
                }
                .unwrap();
                results.push(result);
            }
            let (reference, flagged) = (&results[0], &results[1]);
            let label = format!("n={n} threshold={threshold}");
            assert!(flagged.5[0] > 0 && flagged.5[1] > 0, "{label}: no accept");
            assert_eq!(flagged.0, reference.0, "{label} configurations");
            assert_eq!(flagged.5, reference.5, "{label} accepts");
            assert_eq!(
                flagged.3,
                vec![1; w * nq],
                "{label} refactor restores validity"
            );
            // Pfaffian ratios and the refactor round differently from rank-two
            // updates; both are checked against independent CPU factors.
            let planes = gather_planes(&reference.0, &slater, n, ns, nq);
            let exact = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, w).unwrap();
            for result in [reference, flagged] {
                for plane in 0..w * nq {
                    let span = plane * n * n..(plane + 1) * n * n;
                    let (residual, bound) = inverse_check(
                        &planes[span.clone()],
                        &result.1[span.clone()],
                        &exact.inv[span],
                        n,
                        hops as f64,
                    );
                    let pf_error = ((result.2[plane] - exact.pf[plane]) / exact.pf[plane]).abs();
                    assert!(
                        residual <= bound && pf_error <= bound,
                        "{label} plane={plane} residual={residual:e} pf={pf_error:e} bound={bound:e}"
                    );
                }
                for walker in 0..w {
                    let ip = exact.pf[walker * nq] + 0.25 * exact.pf[walker * nq + 1];
                    assert!(
                        (result.4[walker] - ip.abs().ln()).abs() <= 1e-9,
                        "{label} logip"
                    );
                }
            }
        }
    }
}

/// Issue #739: an exchange ratio and an accepted exchange update come from the
/// stored inverse in rank-two form (C `CalculateNewPfMTwo2_real` /
/// `UpdateMAllTwo_real`). On one supplied exchange tape the fast path must take
/// the same moves as the full-Pfaffian recovery reference, and both must agree
/// with an independent CPU factorization.
#[test]
#[ignore = "requires CUDA; exchange rank-two path against the full-Pfaffian path"]
fn exchange_rank_two_path_matches_full_pfaffian_path() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    for n in [16usize, 128] {
        // One electron per site (Ne = n/2 of each spin, Nsite = n): every
        // opposite-spin pair is a valid exchange.
        let ns = n;
        let ne = n / 2;
        let (w, nq) = (2usize, 2usize);
        let hops = if n >= 128 { 20 } else { 2 * ns + 3 };
        let g = IntervalGeometry {
            walkers: w,
            n,
            ne,
            nsite: ns,
            nqp: nq,
            ngutz: 0,
            nproj: 0,
        };
        let slater = random_planes::<f64>(2 * ns, nq, 7391 + n as u64);
        let ele: Vec<i32> = (0..w * n)
            .map(|i| {
                let slot = i % n;
                let spin = slot / ne;
                (2 * (slot % ne) + spin) as i32
            })
            .collect();
        let cpu = pfaffian_inverse_batched(
            &Backend::CpuPfapack,
            &gather_planes(&ele, &slater, n, ns, nq),
            n,
            nq,
            w,
        )
        .unwrap();
        let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
        let (gutz, jast) = (vec![-1; ns], vec![-1; ns * ns]);
        let host = IntervalHost {
            ele: &ele,
            inv: &inv,
            pf: &cpu.pf,
            slater: &slater,
            weights: &[1., 0.25],
            gutz: &gutz,
            jast: &jast,
            params: &[],
        };
        // Word 3 stays below the exchange threshold and word 4 is zero, so every
        // proposed exchange is valid and accepted.
        let mut rng = sfmt19937::Sfmt19937Rng::new(7391 + n as u32);
        let mut tape = vec![0u32; w * hops * 5];
        for step in 0..hops {
            for walker in 0..w {
                let t = &mut tape[5 * (walker + w * step)..5 * (walker + w * step) + 5];
                t[0] = rng.gen_rand32() % ne as u32;
                t[1] = (rng.gen_rand32() & 1) << 31;
                t[2] = rng.gen_rand32() % ne as u32;
                t[3] = 0;
                t[4] = 0;
            }
        }
        let mut results = vec![];
        for full_path in [false, true] {
            let mut resident = {
                let s: &mut CudaEngine = &mut backend;
                ResidentInterval::prepare(s, g, &host, hops, 79)
            }
            .unwrap();
            resident
                .set_moves(&mut backend, &vec![0i32; ns], 1.0)
                .unwrap();
            if full_path {
                let borrowed = &resident;
                with_raw_exec(&mut backend, "exchange.full", |exec| {
                    // SAFETY: the validity table has walkers*nqp words.
                    unsafe { exec.upload(exec.ptr(&borrowed.valid)?, &vec![0i32; w * nq]) }
                })
                .unwrap();
            }
            resident.advance_with_tape(&mut backend, &tape).unwrap();
            let result = resident.snapshot(&mut backend).unwrap();
            let accepted = resident.accepted(&mut backend).unwrap();
            let inv = {
                let borrowed = &resident;
                with_raw_exec(&mut backend, "exchange.inv", |exec| {
                    let mut inv = vec![0f64; w * nq * n * n];
                    // SAFETY: the inverse holds walkers*nqp*n*n doubles.
                    unsafe { exec.download(&mut inv, exec.ptr(&borrowed.sampler.inv)?)? };
                    Ok(inv)
                })
                .unwrap()
            };
            results.push((result, accepted, inv));
        }
        let label = format!("n={n}");
        let (fast, fallback) = (&results[0], &results[1]);
        assert_eq!(fast.0.ele, fallback.0.ele, "{label} configurations");
        assert_eq!(fast.1, fallback.1, "{label} accepts");
        assert_eq!(
            fast.1,
            vec![hops as i32; w],
            "{label} every exchange accepts"
        );
        let planes = gather_planes(&fast.0.ele, &slater, n, ns, nq);
        let exact = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, w).unwrap();
        for (name, run) in [("rank-two", fast), ("full", fallback)] {
            for plane in 0..w * nq {
                let span = plane * n * n..(plane + 1) * n * n;
                let (residual, bound) = inverse_check(
                    &planes[span.clone()],
                    &run.2[span.clone()],
                    &exact.inv[span],
                    n,
                    hops as f64,
                );
                let pf_error = ((run.0.pf[plane] - exact.pf[plane]) / exact.pf[plane]).abs();
                assert!(
                    residual <= bound && pf_error <= bound,
                    "{label} {name} plane={plane} residual={residual:e} pf={pf_error:e} \
                     bound={bound:e}"
                );
            }
        }
    }
}

/// Issue #739 throughput probe: one L=16 Hubbard sweep (`Nsite` proposals per
/// walker) with and without exchanges on the resident kernel. Ignored because
/// it reports timings; run with `--ignored --nocapture`.
#[test]
#[ignore = "requires CUDA; exchange sweep throughput probe"]
fn exchange_sweep_throughput_l16() {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    use std::time::Instant;
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let ns = 256usize;
    let ne = 128usize;
    let n = 2 * ne;
    let nq = 1usize;
    let hops = ns;
    let slater = random_planes::<f64>(2 * ns, nq, 739);
    let ele: Vec<i32> = (0..n)
        .map(|i| {
            let spin = i / ne;
            (2 * (i % ne) + spin) as i32
        })
        .collect();
    let cpu = pfaffian_inverse_batched(
        &Backend::CpuPfapack,
        &gather_planes(&ele, &slater, n, ns, nq),
        n,
        nq,
        1,
    )
    .unwrap();
    let inv_one: Vec<f64> = cpu.inv.iter().map(|x| -x).collect();
    let (gutz, jast) = (vec![-1; ns], vec![-1; ns * ns]);
    for (label, exchange) in [("hops", 0.0f64), ("exchange", 0.5)] {
        for walkers in [64usize, 320, 1280] {
            let g = IntervalGeometry {
                walkers,
                n,
                ne,
                nsite: ns,
                nqp: nq,
                ngutz: 0,
                nproj: 0,
            };
            let ele_all: Vec<i32> = (0..walkers).flat_map(|_| ele.iter().copied()).collect();
            let inv_all: Vec<f64> = (0..walkers).flat_map(|_| inv_one.iter().copied()).collect();
            let pf_all: Vec<f64> = (0..walkers).flat_map(|_| cpu.pf.iter().copied()).collect();
            let host = IntervalHost {
                ele: &ele_all,
                inv: &inv_all,
                pf: &pf_all,
                slater: &slater,
                weights: &[1.0],
                gutz: &gutz,
                jast: &jast,
                params: &[],
            };
            let mut rng = sfmt19937::Sfmt19937Rng::new(739);
            let mut tape = vec![0u32; walkers * hops * 5];
            for step in 0..hops {
                for w in 0..walkers {
                    let t = &mut tape[5 * (w + walkers * step)..5 * (w + walkers * step) + 5];
                    let src = rng.gen_rand32();
                    t[0] = src % ne as u32;
                    t[1] = (src >> 31) << 31;
                    t[2] = (src >> 8) % ne as u32;
                    // Half the proposals are hops for the 0.5 run; word 3 is
                    // ignored when exchange_fraction is zero.
                    t[3] = if (src >> 16) & 1 == 0 { 0 } else { u32::MAX };
                    t[4] = 0;
                }
            }
            // Time two fresh states. The first launch can include driver JIT.
            let mut out = (0.0f64, 0i64);
            for run in 0..2 {
                let mut resident = {
                    let s: &mut CudaEngine = &mut backend;
                    ResidentInterval::prepare(s, g, &host, hops, 79)
                }
                .unwrap();
                resident
                    .set_moves(&mut backend, &vec![0i32; ns], exchange)
                    .unwrap();
                let t = Instant::now();
                resident.advance_with_tape(&mut backend, &tape).unwrap();
                let secs = t.elapsed().as_secs_f64();
                if run == 1 {
                    let accepted = {
                        let s: &mut CudaEngine = &mut backend;
                        resident.accepted(s)
                    }
                    .unwrap();
                    out = (secs, accepted.iter().map(|&x| x as i64).sum());
                }
            }
            let (secs, accepted) = out;
            println!(
                "mode={label:13} walkers={walkers:5} sweep={:.4} s  \
                 walker-sweeps/s={:.1} accepted/walker={:.1}",
                secs / walkers as f64,
                walkers as f64 / secs,
                accepted as f64 / walkers as f64
            );
        }
    }
}

/// Julia `paired_sampling_inverse.jl` "independently known Pfaffians and
/// inverses", for the in-kernel dense refactor: A = Q D Q^T with orthogonal Q
/// (Householder products, det Q = (-1)^reflections) and known Pf(A) =
/// det(Q) prod(d), including identity pairs, condition 1e6 and an exactly
/// singular plane with poisoned buffers.
#[test]
#[ignore = "requires CUDA; dense fallback factors against known Pfaffians"]
fn dense_refactor_matches_known_pfaffians_and_inverses() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut rng = sfmt19937::Sfmt19937Rng::new(548);
    let mut uniform = || rng.gen_rand32() as f64 / 4294967296.0 - 0.5;
    for n in [2usize, 6, 32, 64, 128, 130] {
        let count = 4;
        let mut table = vec![0f64; count * n * n];
        let mut expected_pf = vec![0f64; count];
        // Independent inverses: (Q D Q^T)^-1 = Q D' Q^T with d' = -1/d.
        let mut oracles = vec![vec![0f64; n * n]; 3];
        for b in 0..count {
            // Q = H_1 ... H_r, column-major dense; b=0 is the identity.
            let reflections = if b == 0 { 0 } else { 3 };
            let mut q = vec![0f64; n * n];
            for i in 0..n {
                q[i + n * i] = 1.;
            }
            for _ in 0..reflections {
                let v: Vec<f64> = (0..n).map(|_| uniform()).collect();
                let vv = v.iter().map(|x| x * x).sum::<f64>();
                // Q <- Q (I - 2 v v^T / v^T v)
                for i in 0..n {
                    let dot = (0..n).map(|k| q[i + n * k] * v[k]).sum::<f64>();
                    for j in 0..n {
                        q[i + n * j] -= 2. * dot * v[j] / vv;
                    }
                }
            }
            let ds: Vec<f64> = (0..n / 2)
                .map(|k| {
                    if b == 2 && n > 2 {
                        10f64.powf(-3. + 6. * k as f64 / (n / 2 - 1) as f64)
                    } else {
                        1.
                    }
                })
                .collect();
            // A = Q D Q^T, then exact skew symmetrization.
            let mut a = vec![0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    let mut x = 0.;
                    for k in 0..n / 2 {
                        x += ds[k]
                            * (q[i + n * (2 * k)] * q[j + n * (2 * k + 1)]
                                - q[i + n * (2 * k + 1)] * q[j + n * (2 * k)]);
                    }
                    a[i + n * j] = x;
                }
            }
            if b < 3 {
                for i in 0..n {
                    for j in 0..n {
                        oracles[b][i + n * j] = (0..n / 2)
                            .map(|k| {
                                -(q[i + n * (2 * k)] * q[j + n * (2 * k + 1)]
                                    - q[i + n * (2 * k + 1)] * q[j + n * (2 * k)])
                                    / ds[k]
                            })
                            .sum::<f64>();
                    }
                }
            }
            for i in 0..n {
                for j in 0..n {
                    table[b * n * n + i + n * j] = if b == 3 {
                        0.
                    } else {
                        0.5 * (a[i + n * j] - a[j + n * i])
                    };
                }
            }
            expected_pf[b] = if b == 3 {
                0.
            } else {
                (if reflections % 2 == 1 { -1. } else { 1. }) * ds.iter().product::<f64>()
            };
        }
        let (inv, pf, valid) = {
            let s: &mut CudaEngine = &mut backend;
            with_raw_exec(s, "dense.probe", |exec| {
                let module = crate::load_module(exec, &["resident_dense_probe"])?;
                let t = exec.alloc_bytes(table.len() * 8)?;
                let inv = exec.alloc_bytes(table.len() * 8)?;
                let pf = exec.alloc_bytes(count * 8)?;
                let valid = exec.alloc_bytes(count * 4)?;
                let fac = exec.alloc_bytes(n * n * 8)?;
                let work = exec.alloc_bytes(n * n * 8)?;
                let mut out = (
                    vec![0f64; table.len()],
                    vec![0f64; count],
                    vec![0i32; count],
                );
                unsafe {
                    exec.upload(exec.ptr(&t)?, &table)?;
                    exec.upload(exec.ptr(&inv)?, &vec![f64::NAN; table.len()])?;
                    exec.upload(exec.ptr(&fac)?, &vec![f64::NAN; n * n])?;
                    exec.upload(exec.ptr(&work)?, &vec![f64::NAN; n * n])?;
                    exec.launch(
                        module.function("resident_dense_probe")?,
                        (1, 1, 1),
                        128,
                        (((n + 1) & !1) * 4 + 2 * n * 8) as u32,
                        &[
                            Arg::P(exec.ptr(&t)?),
                            Arg::P(exec.ptr(&inv)?),
                            Arg::P(exec.ptr(&pf)?),
                            Arg::P(exec.ptr(&valid)?),
                            Arg::P(exec.ptr(&fac)?),
                            Arg::P(exec.ptr(&work)?),
                            Arg::I(n as i32),
                            Arg::I(count as i32),
                        ],
                    )?;
                    exec.download(&mut out.0, exec.ptr(&inv)?)?;
                    exec.download(&mut out.1, exec.ptr(&pf)?)?;
                    exec.download(&mut out.2, exec.ptr(&valid)?)?;
                }
                Ok(out)
            })
        }
        .unwrap();
        assert_eq!(valid, vec![1, 1, 1, 0], "n={n}");
        assert_eq!(pf[3], 0., "n={n}: singular plane");
        let infnorm = |m: &dyn Fn(usize, usize) -> f64| {
            (0..n)
                .map(|r| (0..n).map(|c| m(r, c).abs()).sum::<f64>())
                .fold(0f64, f64::max)
        };
        for b in 0..3 {
            // Column-major A(r,c) = table[r+c*n] (identity sites, skew table);
            // X = -inv is the published A^-1.
            let a = |r: usize, c: usize| table[b * n * n + r + n * c];
            let x = |r: usize, c: usize| -inv[b * n * n + r + c * n];
            let oracle = |r: usize, c: usize| oracles[b][r + n * c];
            let residual =
                infnorm(&|r, c| (0..n).map(|k| a(r, k) * x(k, c)).sum::<f64>() - f64::from(r == c))
                    / (infnorm(&a) * infnorm(&x));
            let condition = infnorm(&a) * infnorm(&x);
            let bound = 64. * n as f64 * f64::EPSILON;
            assert!(
                residual <= bound,
                "n={n} b={b} residual={residual:e} bound={bound:e}"
            );
            let forward = infnorm(&|r, c| x(r, c) - oracle(r, c)) / infnorm(&oracle);
            assert!(
                forward <= bound * condition,
                "n={n} b={b} forward={forward:e} bound={:e}",
                bound * condition
            );
            assert_eq!(
                infnorm(&|r, c| x(r, c) + x(c, r)),
                0.,
                "n={n} b={b}: exactly skew inverse"
            );
            let pf_error = ((pf[b] - expected_pf[b]) / expected_pf[b]).abs();
            assert!(
                pf_error <= bound * condition,
                "n={n} b={b} pf={} expected={} error={pf_error:e} bound={:e}",
                pf[b],
                expected_pf[b],
                bound * condition
            );
        }
        assert!(
            inv[3 * n * n..].iter().all(|x| x.is_nan()),
            "n={n}: singular plane unpublished"
        );
    }
}

/// A walker left with unfinished hops after the enqueued rounds (a broken
/// schedule invariant) is a typed schedule failure, never a short interval.
#[test]
#[ignore = "requires CUDA"]
fn unfinished_schedule_latches_typed_status() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let status = {
        let s: &mut CudaEngine = &mut backend;
        with_raw_exec(s, "schedule.status", |exec| {
            let module = crate::load_module(exec, INTERVAL_KERNELS)?;
            let hop_off = exec.alloc_bytes(3 * 4)?;
            let error = exec.alloc_bytes(4)?;
            let mut out = [0i32; 2];
            unsafe {
                exec.zero_bytes(exec.ptr(&error)?, 4)?;
                for (slot, last) in [(0, 5i32), (1, 4)] {
                    exec.upload(exec.ptr(&hop_off)?, &[5i32, 5, last])?;
                    exec.launch(
                        module.function("interval_resident_complete")?,
                        (1, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(exec.ptr(&hop_off)?),
                            Arg::I(5),
                            Arg::P(exec.ptr(&error)?),
                            Arg::I(3),
                        ],
                    )?;
                    let mut word = [0i32];
                    exec.download(&mut word, exec.ptr(&error)?)?;
                    out[slot] = word[0];
                }
            }
            Ok(out)
        })
    }
    .unwrap();
    assert_eq!(
        status.map(ResidentFailure::from_status),
        [None, Some(ResidentFailure::Schedule)]
    );
}

/// Julia `batched_inverse.jl`: a rebuild with one exactly singular QP plane
/// publishes the walker with a per-plane mask, Pf = 0 for the singular plane
/// and the nonsingular plane's inverse. Slater planes are orthogonal skew
/// matrices (condition ~1, Householder Q), with holes; n=128 takes the paired
/// factor and its conventional fallback.
#[test]
#[ignore = "requires CUDA; mixed singular rebuild against independent CPU factors"]
fn mixed_singular_rebuild_publishes_valid_planes() {
    use mvmc_gpu::{pfaffian_inverse_batched, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut rng = sfmt19937::Sfmt19937Rng::new(81);
    for (n, holes) in [(64, 0), (64, 3), (128, 0), (128, 3)] {
        let (w, nq, ne) = (3, 2, n / 2);
        let ns = ne + holes;
        let full = 2 * ns;
        let mut q = vec![0f64; full * full];
        for i in 0..full {
            q[i + full * i] = 1.;
        }
        for _ in 0..4 {
            let v: Vec<f64> = (0..full)
                .map(|_| rng.gen_rand32() as f64 / 4294967296.0 - 0.5)
                .collect();
            let vv = v.iter().map(|x| x * x).sum::<f64>();
            for i in 0..full {
                let dot = (0..full).map(|k| q[i + full * k] * v[k]).sum::<f64>();
                for j in 0..full {
                    q[i + full * j] -= 2. * dot * v[j] / vv;
                }
            }
        }
        // A = Q J Q^T, J the paired symplectic unit; exactly skew afterwards.
        let mut a = vec![0f64; full * full];
        for i in 0..full {
            for j in 0..full {
                a[i + full * j] = (0..full / 2)
                    .map(|k| {
                        q[i + full * (2 * k)] * q[j + full * (2 * k + 1)]
                            - q[i + full * (2 * k + 1)] * q[j + full * (2 * k)]
                    })
                    .sum::<f64>();
            }
        }
        let mut slater = vec![0f64; nq * full * full];
        for i in 0..full {
            for j in 0..full {
                slater[i + full * j] = 0.5 * (a[i + full * j] - a[j + full * i]);
            }
        }
        // Random distinct sites per spin and walker (partial Fisher-Yates).
        let mut ele = vec![0i32; w * n];
        for walker in 0..w {
            for spin in 0..2 {
                let mut sites: Vec<i32> = (0..ns as i32).collect();
                for k in 0..ne {
                    let j = k + rng.gen_rand32() as usize % (ns - k);
                    sites.swap(k, j);
                }
                ele[walker * n + spin * ne..walker * n + (spin + 1) * ne]
                    .copy_from_slice(&sites[..ne]);
            }
        }
        let g = IntervalGeometry {
            walkers: w,
            n,
            ne,
            nsite: ns,
            nqp: nq,
            ngutz: 0,
            nproj: 0,
        };
        let (gutz, jast) = (vec![-1; ns], vec![-1; ns * ns]);
        let initial_inv = vec![0.; w * nq * n * n];
        let initial_pf = vec![1.; w * nq];
        let host = IntervalHost {
            ele: &ele,
            inv: &initial_inv,
            pf: &initial_pf,
            slater: &slater,
            weights: &[1., 1.],
            gutz: &gutz,
            jast: &jast,
            params: &[],
        };
        let resident = {
            let s: &mut CudaEngine = &mut backend;
            ResidentInterval::prepare(s, g, &host, 0, 79)
        }
        .unwrap();
        let (inv, pf, valid, logip, error) = {
            let s: &mut CudaEngine = &mut backend;
            with_raw_exec(s, "mixed.rebuild", |exec| {
                let module = crate::load_module(exec, INTERVAL_KERNELS)?;
                let r = &resident.sampler;
                unsafe {
                    exec.upload(exec.ptr(&r.rebuild)?, &vec![1i32; w])?;
                }
                resident.enqueue_rebuild(exec, &module)?;
                let mut out = (
                    vec![0f64; w * nq * n * n],
                    vec![0f64; w * nq],
                    vec![0i32; w * nq],
                    vec![0f64; w],
                    [0i32],
                );
                unsafe {
                    exec.download(&mut out.0, exec.ptr(&r.inv)?)?;
                    exec.download(&mut out.1, exec.ptr(&r.pf)?)?;
                    exec.download(&mut out.2, exec.ptr(&resident.valid)?)?;
                    exec.download(&mut out.3, exec.ptr(&r.logip)?)?;
                    exec.download(&mut out.4, exec.ptr(&resident.error)?)?;
                }
                Ok(out)
            })
        }
        .unwrap();
        let label = format!("n={n} holes={holes}");
        assert_eq!(error, [0], "{label}");
        assert_eq!(valid, [1, 0].repeat(w), "{label}");
        let planes = gather_planes(&ele, &slater, n, ns, nq);
        let cpu = pfaffian_inverse_batched(&Backend::CpuPfapack, &planes, n, nq, w).unwrap();
        let infnorm = |m: &dyn Fn(usize, usize) -> f64| {
            (0..n)
                .map(|r| (0..n).map(|c| m(r, c).abs()).sum::<f64>())
                .fold(0f64, f64::max)
        };
        let bound = 64. * n as f64 * f64::EPSILON;
        for walker in 0..w {
            assert_eq!(pf[walker * nq + 1], 0., "{label}: singular plane Pf");
            let plane = walker * nq;
            let x = |r: usize, c: usize| planes[plane * n * n + r + c * n];
            let y = |r: usize, c: usize| -inv[plane * n * n + r + c * n];
            let oracle = |r: usize, c: usize| cpu.inv[plane * n * n + r + c * n];
            let backward =
                infnorm(&|r, c| (0..n).map(|k| x(r, k) * y(k, c)).sum::<f64>() - f64::from(r == c))
                    / (infnorm(&x) * infnorm(&y));
            let condition = infnorm(&x) * infnorm(&oracle);
            let forward = infnorm(&|r, c| y(r, c) - oracle(r, c)) / infnorm(&oracle);
            let pf_error = ((pf[plane] - cpu.pf[plane]) / cpu.pf[plane]).abs();
            assert!(
                backward <= bound && forward <= bound * condition && pf_error <= bound * condition,
                "{label} walker={walker} backward={backward:e} forward={forward:e} pf={pf_error:e} cond={condition:e}"
            );
            assert!((logip[walker] - cpu.pf[plane].abs().ln()).abs() <= bound * condition);
        }
    }
}

#[test]
fn resident_tape_budget_is_independent_of_long_warmup() {
    for (walkers, sweeps, sites) in [
        (4800, 5100, 64),
        (48000, 1100, 64),
        (48000, 1100, 16),
        (32768, 3300, 4),
    ] {
        let hops = sweeps * sites;
        assert!(walkers * hops * 5 > i32::MAX as usize);
        let cap = tape_hops(walkers, hops, 5).unwrap();
        assert_eq!(cap, tape_hops(walkers, hops * 2, 5).unwrap());
        assert!(cap * walkers * 20 <= 64 * 1024 * 1024);
        assert!((cap + 1) * walkers * 20 > 64 * 1024 * 1024);
    }
    assert_eq!(tape_hops(3, 0, 5).unwrap(), 0);
    assert_eq!(tape_hops(3, 23, 5).unwrap(), 23);
    assert_eq!(tape_hops(4_000_000, 2, 5).unwrap(), 1);
    assert!(tape_hops(usize::MAX, 1, 5).is_err());
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_repair_growth_and_zero_recovery() {
    use mvmc_gpu::{pfaffian_inverse_batched, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // One up electron hops from 0 to 1. Perturb the cached Pfaffians only:
    // the inverse still gives the exact ratio, but a direct factor sees
    // the actual endpoint. The second component must survive a q=0 refresh.
    let mut windows = Vec::new();
    for (name, old, end, drift, reference, floor, mask) in [
        ("none", 1., 2., 1., 1., 1., 0),
        ("reference", 1., 2., 1.5, 0.0001, 1., 1),
        ("step", 0.0001, 1., 1., 1., 1., 6),
        ("minimum", 1., 2., 1., 1., 0.0001, 4),
        ("rollback", 1., -1., 1., 0., 1., 1),
        ("recovered", 1., -2., 0.5, 0., 1., 1),
        ("exchange rollback", 1., -1., 1., 0., 1., 1),
        ("exchange recovered", 1., -2., 0.5, 0., 1., 1),
        ("failed", 1., 0., 1., 0., 1., 0),
    ] {
        let g = IntervalGeometry {
            walkers: 1,
            n: 2,
            ne: 1,
            nsite: 2,
            nqp: 2,
            ngutz: 0,
            nproj: 0,
        };
        let exchange = name.starts_with("exchange");
        let rollback = name.ends_with("rollback");
        let recovered = name.ends_with("recovered");
        // The zero packet exchanges up at 0 and down at 1. At the
        // proposal, q0 refresh makes the total zero. Factoring both
        // planes then either recovers a finite sum or undoes both moves.
        let initial = [0, i32::from(exchange)];
        let mut slater = vec![0.; 32];
        for (q, a, b) in [(0, old, 1.), (1, 1., end)] {
            for (i, x) in [(0, a), (1, b)] {
                let j = 2 + if exchange { 1 - i } else { 0 };
                slater[q * 16 + i + 4 * j] = x;
                slater[q * 16 + j + 4 * i] = -x;
            }
        }
        let factor = |cfg: &[i32]| {
            pfaffian_inverse_batched(
                &Backend::CpuPfapack,
                &gather_planes(cfg, &slater, 2, 2, 2),
                2,
                2,
                1,
            )
            .unwrap()
        };
        let cpu = factor(&initial);
        let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
        let host = IntervalHost {
            ele: &initial,
            inv: &inv,
            pf: &[2. * cpu.pf[0], drift * cpu.pf[1]],
            slater: &slater,
            weights: &[1., 1.],
            gutz: &[-1; 2],
            jast: &[-1; 4],
            params: &[],
        };
        let mut r = ResidentInterval::prepare(&mut backend, g, &host, 1, 79).unwrap();
        if exchange {
            r.set_moves(&mut backend, &[0, 0], 1.).unwrap();
        }
        r.delayed_updates = false;
        r.repair = mvmc_core::sampling::repair::RepairSettings {
            enabled: true,
            logging: true,
        };
        r.history = Some(
            with_raw_exec(&mut backend, "repair.setup", |exec| {
                let mut data = [0f64; 16];
                data[8..12].copy_from_slice(&[reference, 1., floor, 1.]);
                let buf = exec.alloc_bytes(128)?;
                // SAFETY: one i32 window counter and the 16-word history.
                unsafe {
                    exec.upload(exec.ptr(&r.sampler.aw)?, &[1i32])?;
                    exec.upload(exec.ptr(&buf)?, &data)?;
                }
                Ok(buf)
            })
            .unwrap(),
        );
        r.advance_with_tape(&mut backend, &[0; 5]).unwrap();
        if name == "failed" {
            assert!(r.snapshot(&mut backend).is_err());
            continue;
        }
        let result = r.snapshot(&mut backend).unwrap();
        // C vmcmake_real.c resets the window on either direct rebuild.
        // A selective refresh alone still counts as one accepted move.
        windows.push((
            name,
            result.aw[0],
            if recovered || rollback { 0 } else { 2 },
        ));
        let accepted = i32::from(!rollback);
        assert_eq!(
            result.ele,
            if rollback { initial } else { [1, 0] },
            "{name}"
        );
        assert_eq!(r.accepted(&mut backend).unwrap(), [accepted], "{name}");
        let mut stats = [0u64; 8];
        let mut inverse = [0f64; 8];
        let mut history = [0f64; 8];
        let mut occ = [0i32; 4];
        // SAFETY: one walker, two planes. History follows eight u64 counters,
        // then four per-plane arrays (reference, minimum, old, mask).
        with_raw_exec(&mut backend, "repair.check", |exec| unsafe {
            let ptr = exec.ptr(r.history.as_ref().unwrap())?;
            exec.download(&mut stats, ptr)?;
            exec.download(&mut history, ptr + 64)?;
            exec.download(&mut occ, exec.ptr(&r.sampler.occ)?)?;
            exec.download(&mut inverse, exec.ptr(&r.sampler.inv)?)
        })
        .unwrap();
        assert_eq!(
            stats,
            [
                u64::from(mask != 0),
                u64::from(mask != 0),
                mask & 1,
                (mask >> 1) & 1,
                (mask >> 2) & 1,
                0,
                u64::from(recovered),
                u64::from(rollback)
            ],
            "{name}"
        );
        assert_eq!(occ.to_vec(), g.occupancy(&result.ele, 1).unwrap(), "{name}");
        assert_eq!(
            history[6..].iter().map(|x| *x as u64).collect::<Vec<_>>(),
            [mask, 0],
            "{name}"
        );
        if name == "reference" {
            let mut twin = ResidentInterval::prepare(&mut backend, g, &host, 1, 79).unwrap();
            twin.delayed_updates = false;
            twin.advance_with_tape(&mut backend, &[0; 5]).unwrap();
            let fast = twin.snapshot(&mut backend).unwrap();
            assert_eq!(fast.ele, result.ele);
            let mut fast_inv = [0f64; 8];
            // SAFETY: two 2x2 inverse planes.
            with_raw_exec(&mut backend, "repair.twin", |exec| unsafe {
                exec.download(&mut fast_inv, exec.ptr(&twin.sampler.inv)?)
            })
            .unwrap();
            // Cached (2,1.5) becomes (2,3) then (1,3). The reference
            // retains the pre-repair kappa, minimum resets for q0 only.
            // At most one division per ratio, with dyadic inputs.
            for (actual, want) in history[..4].iter().zip([2. / 3., 1., 1. / 3., 0.75]) {
                assert!((actual - want).abs() < 8. * f64::EPSILON);
            }
            assert!((fast.pf[1] - result.pf[1]).abs() < 8. * f64::EPSILON);
            for (a, b) in fast_inv[4..].iter().zip(&inverse[4..]) {
                assert!((a - b).abs() < 8. * f64::EPSILON);
            }
        }
        let expected = factor(&result.ele);
        // Two-by-two inverses involve one division and a rank update.
        for (a, b) in inverse.iter().zip(expected.inv) {
            assert!(
                (a + b).abs() < 2e-11 * b.abs().max(1.),
                "{name} {a} vs {}",
                -b
            );
        }
        let p = if mask == 0 { 2. } else { 1. };
        let retained = if recovered { 1. } else { drift };
        for (a, b) in result
            .pf
            .iter()
            .zip([p * expected.pf[0], retained * expected.pf[1]])
        {
            assert!((a - b).abs() < 1e-13, "{name} {a} vs {b}");
        }
        let logip = (result.pf[0] + result.pf[1]).abs().ln();
        assert!((result.logip[0] - logip).abs() < 1e-13, "{name}");
    }
    assert!(
        windows.iter().all(|(_, actual, want)| actual == want),
        "case, actual, expected: {windows:?}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn lanczos_repair_refreshes_multiwarp_exchange() {
    check_multiwarp_exchange(false);
    check_multiwarp_exchange(true);
}

fn check_multiwarp_exchange(kondo: bool) {
    use mvmc_gpu::{pfaffian_inverse_batched, testkit::random_planes, Backend};
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let (n, ne, ns) = (66, 33, 66);
    let g = IntervalGeometry {
        walkers: 1,
        n,
        ne,
        nsite: ns,
        nqp: 2,
        ngutz: 0,
        nproj: 0,
    };
    let launch = g.resident_launch(false, false).unwrap();
    assert!(launch.threads as usize / launch.groups > 32);
    let slater = random_planes::<f64>(2 * ns, 2, 747);
    let mut cfg: Vec<_> = (0..n as i32).collect();
    let factor = |a: &[f64]| pfaffian_inverse_batched(&Backend::CpuPfapack, a, n, 2, 1).unwrap();
    let cpu = factor(&gather_planes(&cfg, &slater, n, ns, 2));
    let inv: Vec<_> = cpu.inv.iter().map(|x| -x).collect();
    let host = IntervalHost {
        ele: &cfg,
        inv: &inv,
        pf: &cpu.pf,
        slater: &slater,
        weights: &[1., 0.5],
        gutz: &vec![-1; ns],
        jast: &vec![-1; ns * ns],
        params: &[],
    };
    let mut r = ResidentInterval::prepare(&mut backend, g, &host, 1, 79).unwrap();
    // The zero packet exchanges slots 0 and ne. Make the first site local
    // in the mixed case and require the same selective repair and counters.
    let mut local = vec![0; ns];
    if kondo {
        local[0] = 1;
        local[1] = 1;
    }
    r.set_moves(&mut backend, &local, if kondo { 0.5 } else { 1. })
        .unwrap();
    r.delayed_updates = false;
    r.repair = mvmc_core::sampling::repair::RepairSettings {
        enabled: true,
        logging: true,
    };
    r.history = Some(
        with_raw_exec(&mut backend, "repair.multiwarp.setup", |exec| {
            let mut data = [0f64; 16];
            data[8..12].copy_from_slice(&[0., 1., 1., 1.]);
            let buf = exec.alloc_bytes(128)?;
            unsafe {
                exec.upload(exec.ptr(&buf)?, &data)?;
            }
            Ok(buf)
        })
        .unwrap(),
    );
    r.advance_with_tape(&mut backend, &[0; 5]).unwrap();
    let snap = r.snapshot(&mut backend).unwrap();
    cfg.swap(0, ne);
    assert_eq!(snap.ele, cfg);
    let planes = gather_planes(&cfg, &slater, n, ns, 2);
    let expected = factor(&planes);
    let mut inverse = vec![0f64; 2 * n * n];
    let mut stats = [0u64; 8];
    with_raw_exec(&mut backend, "repair.multiwarp.check", |exec| unsafe {
        exec.download(&mut stats, exec.ptr(r.history.as_ref().unwrap())?)?;
        exec.download(&mut inverse, exec.ptr(&r.sampler.inv)?)
    })
    .unwrap();
    assert_eq!(stats, [1, 1, 1, 0, 0, 0, 0, 0]);
    for q in 0..2 {
        let range = q * n * n..(q + 1) * n * n;
        let (error, bound) = inverse_check(
            &planes[range.clone()],
            &inverse[range.clone()],
            &expected.inv[range],
            n,
            1.,
        );
        assert!(error <= bound, "q={q} {error} > {bound}");
        // Compare the rank-two and direct paths with independent CPU
        // elimination, scaling by the same inverse conditioning estimate.
        assert!((snap.pf[q] - expected.pf[q]).abs() <= bound * expected.pf[q].abs());
    }
}
