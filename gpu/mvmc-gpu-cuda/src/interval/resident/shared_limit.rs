//! Shared-memory boundaries of the actual legacy and resident dispatches (#1457).
use super::*;
use crate::interval::{HopLaunch, InitialSlater, InitialTables};
use crate::numerical_comparison::assert_values_close;
use tenferro_ext::raw_exec::{raw_exec_counters, FunctionAttributes, RawExecCounters};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

fn geometry(n: usize, nqp: usize) -> IntervalGeometry {
    IntervalGeometry {
        walkers: 1,
        n,
        ne: n / 2,
        nsite: n / 2 + 1,
        nqp,
        ngutz: 0,
        nproj: 0,
    }
}

// Replay the original sm_86 observations in #1457 without requiring CUDA.
// These values only model the old build. GPU probes below read the loaded PTX.
fn attributes(fixed: u32) -> FunctionAttributes {
    FunctionAttributes {
        shared_size_bytes: fixed,
        max_dynamic_shared_size_bytes: 48 * 1024,
        max_threads_per_block: 1024,
        num_regs: 0,
        local_size_bytes: 0,
    }
}

fn replay(g: IntervalGeometry, source: InitialTables) -> Result<HopLaunch, String> {
    g.checked_layout(1, source)?
        .hop
        .for_device(g, |name| {
            Ok(attributes(match name {
                "k_interval_hop" => 16,
                "interval_resident_split_hop" => 448,
                "interval_complex_split_hop" | "interval_complex_split_hop_warp" => 496,
                _ => 480,
            }))
        })
        .map_err(|e| e.to_string())
}

#[test]
fn real_groups_shrink_only_when_the_total_exceeds_48_kib() {
    // With n=2, one more plane costs exactly eight bytes.
    for (n, q, groups, bytes) in [
        (2, 6039, 4, 48664),
        (2, 6040, 4, 48672),
        (2, 6041, 2, 48536),
        (2, 6058, 2, 48672),
        (2, 6059, 1, 48608),
        (2, 6064, 1, 48648),
        (2, 6067, 1, 48672),
        (366, 4, 4, 48432),
        (368, 4, 2, 25128),
        (370, 4, 2, 25264),
    ] {
        for split in [false, true] {
            let launch = replay(
                geometry(n, q),
                InitialTables::Rebuild {
                    slater: InitialSlater::Host,
                    complex: false,
                    split,
                },
            )
            .unwrap();
            assert_eq!(
                (launch.threads, launch.groups, launch.dynamic),
                (128, groups, bytes)
            );
        }
    }
    for (q, groups, bytes) in [
        (6040, 8, 48960),
        (6062, 8, 49136),
        (6063, 4, 48856),
        (6064, 4, 48864),
        (6117, 1, 49136),
    ] {
        let g = geometry(2, q);
        let launch = replay(g, InitialTables::Supplied).unwrap();
        assert_eq!(
            (launch.threads, launch.groups, launch.dynamic),
            (256, groups, bytes)
        );
        assert!(g.qp_groups() >= groups && g.shared_bytes() >= bytes);
    }
    // With eight ratio vectors even one legacy group cannot fit this
    // shape. The four-warp resident launch can.
    let g = geometry(1024, 8);
    assert!(g.legacy_launch().is_err());
    g.checked_layout(1, InitialTables::Resident).unwrap();
}

#[test]
fn complex_group_thresholds_and_split_static_bytes_are_distinct() {
    for split in [false, true] {
        for (q, groups, bytes) in [(1262, 4, 32768), (1263, 1, 23568)] {
            let launch = replay(
                geometry(64, q),
                InitialTables::Rebuild {
                    slater: InitialSlater::Host,
                    complex: true,
                    split,
                },
            )
            .unwrap();
            assert_eq!((launch.groups, launch.dynamic), (groups, bytes));
        }
        let last = if split { 3026 } else { 3027 };
        let fixed = if split { 496 } else { 480 };
        let source = InitialTables::Rebuild {
            slater: InitialSlater::Host,
            complex: true,
            split,
        };
        let launch = replay(geometry(4, last), source).unwrap();
        assert_eq!(launch.dynamic + fixed, 49152);
        replay(geometry(4, last - 1), source).unwrap();
        assert!(replay(geometry(4, last + 1), source).is_err());
    }
}

#[test]
fn one_group_overflow_rejects_the_launch_before_table_preparation() {
    for (n, q, source, bytes) in [
        (
            2,
            6118,
            InitialTables::Supplied,
            "49144 dynamic + 16 static",
        ),
        (
            2,
            6068,
            InitialTables::Resident,
            "48680 dynamic + 480 static",
        ),
        (
            936,
            1,
            InitialTables::Rebuild {
                slater: InitialSlater::Host,
                complex: true,
                split: false,
            },
            "48720 dynamic + 480 static",
        ),
        (
            2,
            3033,
            InitialTables::Rebuild {
                slater: InitialSlater::Host,
                complex: true,
                split: true,
            },
            "48664 dynamic + 496 static",
        ),
    ] {
        let err = replay(geometry(n, q), source).unwrap_err();
        assert!(err.contains(bytes) && err.contains("49152"), "{err}");
    }
    // A QP table larger than the entire budget must report the limiting
    // resource before attempting to materialize any walker buffers.
    let err = geometry(2, 6145)
        .checked_layout(1, InitialTables::Resident)
        .err()
        .unwrap();
    assert!(
        err.contains("nqp=6145") && err.contains("one QP group"),
        "{err}"
    );
    for g in [
        geometry(usize::MAX, 1),
        geometry(2, usize::MAX),
        geometry(4, 1 << 30),
    ] {
        assert!(g.shared_bytes() > 49152);
        assert!(g.resident_launch(false, false).is_err());
        assert!(g.resident_launch(true, true).is_err());
    }
}

#[test]
fn selection_checks_every_launched_entry_and_both_device_limits() {
    let g = geometry(370, 4);
    let real = g.resident_launch(false, true).unwrap();
    // With no static scratch this case fits four groups. The split entry
    // can have a smaller dynamic cap independently of its static usage.
    let mut calls = Vec::new();
    let launch = real
        .for_device(g, |name| {
            calls.push(name);
            let mut attr = attributes(0);
            if name == "interval_resident_split_hop" {
                attr.max_dynamic_shared_size_bytes = 25264;
            }
            Ok(attr)
        })
        .unwrap();
    assert_eq!(
        calls,
        ["interval_resident_hop", "interval_resident_split_hop"]
    );
    assert_eq!((launch.groups, launch.dynamic), (2, 25264));

    let err = real
        .for_device(g, |_| {
            Ok(FunctionAttributes {
                max_threads_per_block: 64,
                ..attributes(0)
            })
        })
        .unwrap_err()
        .to_string();
    assert!(err.contains("128 threads") && err.contains("64"), "{err}");

    // Moving from warp to single-group complex updates changes both
    // functions. Neither previous limit applies to the new specialization.
    let g = geometry(64, 4);
    let complex = g.resident_launch(true, true).unwrap();
    let mut calls = Vec::new();
    let launch = complex
        .for_device(g, |name| {
            calls.push(name);
            let mut attr = attributes(0);
            if name == "interval_complex_split_hop_warp" {
                attr.max_threads_per_block = 64;
            }
            Ok(attr)
        })
        .unwrap();
    assert_eq!(
        calls,
        [
            "interval_complex_hop_warp",
            "interval_complex_split_hop_warp",
            "interval_complex_hop",
            "interval_complex_split_hop"
        ]
    );
    assert_eq!((launch.threads, launch.groups), (128, 1));
    let err = complex
        .for_device(g, |name| {
            let mut attr = attributes(0);
            if name != "interval_complex_hop_warp" {
                attr.max_dynamic_shared_size_bytes = 1;
            }
            Ok(attr)
        })
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("interval_complex_hop") && err.contains("budget is 1 dynamic"),
        "{err}"
    );

    // An unpartitioned single-plane run only launches the ordinary entry.
    let g = geometry(4, 1);
    g.resident_launch(true, true)
        .unwrap()
        .for_device(g, |name| {
            assert_eq!(name, "interval_complex_hop");
            Ok(attributes(0))
        })
        .unwrap();
}

const SEED: u64 = 17;
const PACKET: [u32; 5] = [0; 5];

fn supplied_hop(engine: &mut CudaEngine, live: &mut ResidentInterval, split: bool) {
    let g = live.sampler.geom;
    let before = raw_exec_counters();
    if split {
        // Exercise both producer slices and one consumer on a single device,
        // as in split_candidates_store_plane_then_walker_within_each_rank.
        live.delayed_updates = false;
        with_raw_exec(engine, "interval.boundary.split", |exec| {
            let packet = exec.alloc_f64(g.nqp * (1 + usize::from(live.sampler.complex)))?;
            // A zero-length warmup still dispatches the ordinary entry.
            live.enqueue_random(exec, 0)?;
            live.fill_split_tape(exec, 1, Some(&PACKET))?;
            let cut = g.nqp / 2;
            for owned in [0..cut, cut..g.nqp] {
                live.enqueue_split_hop(exec, 0, owned, &packet, false, true)?;
            }
            live.enqueue_split_hop(exec, 0, 0..cut, &packet, true, false)
        })
        .unwrap();
    } else {
        live.advance_with_tape(engine, &PACKET).unwrap();
    }
    assert_eq!(
        raw_exec_counters() - before,
        RawExecCounters {
            upload_calls: 1,
            upload_bytes: 20,
            synchronizations: 1,
            scopes: 1,
            ..Default::default()
        }
    );
    assert_eq!(live.accepted(engine).unwrap(), [1]);
    // A supplied packet must leave the generator at its initial offset.
    with_raw_exec(engine, "interval.boundary.rng", |exec| {
        let mut fresh = DeviceRng::new(exec, SEED)?;
        let mut reference = exec.alloc_bytes(20)?;
        fresh.fill_u32(exec, &mut reference, 5)?;
        live.fill_random_tape(exec, 5)?;
        let (mut want, mut next) = ([0u32; 5], [0u32; 5]);
        // SAFETY: both buffers hold one complete five-word packet.
        unsafe {
            exec.download(&mut want, exec.ptr(&reference)?)?;
            exec.download(&mut next, exec.ptr(live.tape().0)?)?;
        }
        assert_eq!(next, want);
        Ok(())
    })
    .unwrap();
}

fn check_hop(
    engine: &mut CudaEngine,
    g: IntervalGeometry,
    source: InitialTables,
    expected_groups: usize,
) {
    let IntervalGeometry {
        n, ne, nqp, nsite, ..
    } = g;
    let complex = source.complex();
    let split = matches!(source, InitialTables::Rebuild { split: true, .. });
    let lanes = 1 + usize::from(complex);
    let ns = g.n2();
    let mut ele: Vec<_> = (0..ne as i32).cycle().take(n).collect();
    // A = [[0,I],[-I,0]], invM = -A^-1 = A. The sole vacant up site
    // replaces row and column 0 with a multiple z=2 (complex: 2i).
    let mut inv = vec![0.; lanes * n * n];
    let mut slater = vec![0.; lanes * ns * ns];
    for j in 0..ne {
        inv[lanes * (j + n * (j + ne))] = 1.;
        inv[lanes * (j + ne + n * j)] = -1.;
        slater[lanes * (j + ns * (j + nsite))] = 1.;
        slater[lanes * (j + nsite + ns * j)] = -1.;
    }
    let phase = lanes - 1;
    slater[lanes * (ne + ns * nsite) + phase] = 2.;
    slater[lanes * (nsite + ns * ne) + phase] = -2.;
    let sign = if (ne * (ne - 1) / 2).is_multiple_of(2) {
        1.
    } else {
        -1.
    };
    let host = IntervalHost {
        ele: &ele,
        inv: &inv.repeat(nqp),
        pf: &[sign, 0.][..lanes].repeat(nqp),
        slater: &slater.repeat(nqp),
        weights: &[1., 0.][..lanes].repeat(nqp),
        gutz: &vec![-1; nsite],
        jast: &vec![-1; nsite * nsite],
        params: &[],
    };
    if expected_groups == 0 {
        let before = raw_exec_counters();
        let err = IntervalSampler::prepare_buffers(engine, g, &host, 1, 0., source)
            .err()
            .unwrap();
        assert!(
            err.contains("shared-memory limit") && err.contains("one QP group"),
            "{err}"
        );
        let traffic = raw_exec_counters() - before;
        assert_eq!((traffic.upload_calls, traffic.download_calls), (0, 0));
        assert_eq!(traffic.synchronizations, traffic.scopes);
        assert!(traffic.scopes <= 1);
        return;
    }
    let sampler = if matches!(source, InitialTables::Supplied) {
        let s = IntervalSampler::prepare(engine, g, &host, 1, 0.).unwrap();
        let before = raw_exec_counters();
        s.upload_tape(engine, &PACKET).unwrap();
        s.reset_offsets(engine).unwrap();
        assert_eq!(s.run(engine).unwrap(), [(1, 0, 1)]);
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                upload_calls: 1,
                upload_bytes: 20,
                download_calls: 3,
                download_bytes: 12,
                synchronizations: 6,
                scopes: 3
            }
        );
        s
    } else {
        let mut live = if matches!(source, InitialTables::Resident) {
            ResidentInterval::prepare(engine, g, &host, 1, SEED).unwrap()
        } else {
            let s = IntervalSampler::prepare_for_rebuild(
                engine,
                g,
                &host,
                1,
                complex,
                split,
                InitialSlater::Host,
            )
            .unwrap();
            s.upload_tables(engine, host.inv, host.pf, &[0], &[(nqp as f64).ln()])
                .unwrap();
            ResidentInterval::from_sampler(engine, s, SEED).unwrap()
        };
        supplied_hop(engine, &mut live, split);
        live.sampler
    };
    assert_eq!(sampler.hop.groups, expected_groups, "n={n} nqp={nqp}");
    let out = sampler.download_all(engine).unwrap();
    ele[0] = ne as i32;
    assert_eq!(out.ele, ele);
    assert_eq!(out.aw, [1]);
    // Binary powers are exact here. Allow a few rounding steps in the
    // norm and logarithm. Only the consumer's owned planes are updated.
    let eps = 8. * f64::EPSILON;
    assert_values_close(out.logip, [(2. * nqp as f64).ln()], eps, eps, "log overlap");
    let owned = if split { nqp / 2 } else { nqp };
    let mut pf = [0.; 2];
    pf[phase] = 2. * sign;
    assert_values_close(
        out.pf.into_iter().take(owned * lanes),
        pf[..lanes].repeat(owned),
        eps,
        eps,
        "Pf",
    );
    // Only A[0,ne] and its antisymmetric counterpart change in invM,
    // by the reciprocal factor 1/z.
    let mut actual = vec![0.; inv.len() * owned];
    with_raw_exec(engine, "interval.boundary.inverse", |exec| {
        // SAFETY: the owned prefix has exactly n*n*lanes elements per plane.
        unsafe { exec.download(&mut actual, exec.ptr(&sampler.inv)?) }
    })
    .unwrap();
    let reciprocal = if complex { -0.5 } else { 0.5 };
    for (index, value) in [(n * ne, reciprocal), (ne, -reciprocal)] {
        inv[index * lanes] = 0.;
        inv[index * lanes + phase] = value;
    }
    assert_values_close(actual, inv.repeat(owned), eps, eps, "invM");
}

// Query the effective capacities independently of the dispatch calculation.
// The default allocation, not the higher opt-in device limit, is in force.
fn capacity(engine: &mut CudaEngine, names: &[&str]) -> usize {
    with_raw_exec(engine, "interval.boundary.attributes", |exec| {
        let module = crate::load_module(exec, INTERVAL_KERNELS)?;
        let mut bytes = 49152;
        for name in names {
            let attrs = module.function(name)?.attributes()?;
            eprintln!("{name} {attrs:?}");
            bytes = bytes
                .min(49152 - attrs.shared_size_bytes)
                .min(attrs.max_dynamic_shared_size_bytes);
        }
        Ok(bytes as usize)
    })
    .unwrap()
}

fn real_boundaries(engine: &mut CudaEngine, source: InitialTables) {
    let (warps, available): (usize, usize) = match source {
        InitialTables::Supplied => (8, capacity(engine, &["k_interval_hop"])),
        InitialTables::Resident => (4, capacity(engine, &["interval_resident_hop"])),
        InitialTables::Rebuild { .. } => (
            4,
            capacity(
                engine,
                &["interval_resident_hop", "interval_resident_split_hop"],
            ),
        ),
    };
    // With n=2 and many planes, the fixed part contains two site indices,
    // twelve move words, one log and one scalar per update group. Ratio
    // vectors cover all warps, even when the update uses fewer groups.
    let last_q = |groups: usize| {
        let vectors = warps.max(4 * groups);
        (available - 8 - 48) / 8 - 1 - groups - 2 * vectors
    };
    let mut cases = vec![6040, 6041, 6064];
    for groups in [1, 2, 4, 8] {
        if groups <= warps {
            let q = last_q(groups);
            eprintln!("real warps={warps} groups={groups} last_nqp={q}");
            cases.extend([q - 1, q, q + 1]);
        }
    }
    cases.sort_unstable();
    cases.dedup();
    for q in cases {
        let expected = [8, 4, 2, 1]
            .into_iter()
            .find(|&groups| groups <= warps && q <= last_q(groups))
            .unwrap_or(0);
        check_hop(engine, geometry(2, q), source, expected);
    }
    if !matches!(source, InitialTables::Supplied) {
        // Original larger-matrix reproducer. For four groups and four
        // planes the dynamic request is 132*n + 120 bytes.
        for n in [366, 368, 370] {
            let expected = if 132 * n + 120 <= available { 4 } else { 2 };
            check_hop(engine, geometry(n, 4), source, expected);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn legacy_and_resident_hops_publish_the_analytic_state() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    real_boundaries(&mut engine, InitialTables::Resident);
    real_boundaries(&mut engine, InitialTables::Supplied);
}

#[test]
#[ignore = "requires CUDA"]
fn split_and_complex_hops_publish_the_analytic_state() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    real_boundaries(
        &mut engine,
        InitialTables::Rebuild {
            slater: InitialSlater::Host,
            complex: false,
            split: true,
        },
    );
    for split in [false, true] {
        let source = InitialTables::Rebuild {
            slater: InitialSlater::Host,
            complex: true,
            split,
        };
        let mut names = vec!["interval_complex_hop"];
        if split {
            names.push("interval_complex_split_hop");
        }
        // n=4 costs 16 site bytes, eight move words and twelve complex
        // scratch entries. Each additional candidate costs sixteen bytes.
        let last = (capacity(&mut engine, &names) - 16 - 32) / 16 - 12;
        eprintln!("complex split={split} last_nqp={last}");
        for q in [last - 1, last, last + 1] {
            check_hop(&mut engine, geometry(4, q), source, usize::from(q <= last));
        }
        check_hop(&mut engine, geometry(64, 4), source, 4);
    }
}
