//! Two-device public direct Opt and C restart window parity (#1244, #1246, #1250, #1252).
use super::*;
use crate::opt::{
    complex_tests::download, dh_tests::Cpu, localspin_tests::assert_local_spins,
    rbm_tests::assert_theta_close, scope_tests::edited_from, tests::close,
};
use mvmc_core::{ExpertInput, OptDataPoint};
use num_complex::Complex64;
use std::{fs, path::PathBuf};

const WALKERS: usize = 33;
const STEPS: usize = 20;
const WINDOW: usize = 3;

pub(super) fn config() -> OptConfig {
    OptConfig {
        nsteps: STEPS,
        walkers: Some(WALKERS),
        warmup: Some(8),
        interval: Some(4),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    }
}

pub(super) fn input(tag: &str, update: usize, ranks: usize) -> PathBuf {
    let path = edited_from(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/guide_809/namelist.def"),
        tag,
        &[
            ("modpara.def", "NVMCCalMode     1", "NVMCCalMode 0"),
            ("modpara.def", "NLanczosMode    1", "NLanczosMode 0"),
            ("modpara.def", "DLanczosGuideEps 0.125", ""),
            (
                "modpara.def",
                "NExUpdatePath  0",
                &format!("NExUpdatePath {update}"),
            ),
            (
                "modpara.def",
                "NSplitSize     1",
                &format!("NSplitSize {ranks}"),
            ),
            (
                "modpara.def",
                "NSROptItrStep  1",
                &format!("NSROptItrStep {STEPS}"),
            ),
            (
                "modpara.def",
                "NSROptItrSmp   1",
                &format!("NSROptItrSmp {WINDOW}"),
            ),
            (
                "modpara.def",
                "NVMCSample      256",
                &format!("NVMCSample {WALKERS}"),
            ),
            ("modpara.def", "NMPTrans 4", "NMPTrans 3"),
            ("qptransidx.def", "NQPTrans          4", "NQPTrans 3"),
        ],
    );
    // Both splits are uneven: 1+2 translation planes and 16+17 samples.
    let file = path.with_file_name("qptransidx.def");
    let text = fs::read_to_string(&file).unwrap();
    let three: Vec<_> = text
        .lines()
        .filter(|s| s.split_whitespace().next() != Some("3"))
        .collect();
    fs::write(file, three.join("\n") + "\n").unwrap();
    path
}

pub(super) fn reweight_input(tag: &str, update: usize, ranks: usize) -> PathBuf {
    let path = input(tag, update, ranks);
    apply_orbitals(&path);
    let controls = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&controls).unwrap();
    fs::write(controls, format!("{}\nreweight 1\n", text.trim_end())).unwrap();
    crate::opt::physcal::add_twist(&path);
    path
}

pub(super) fn opttrans_input(tag: &str, update: usize, ranks: usize) -> PathBuf {
    let path = input(tag, update, ranks);
    // Three optimized sectors times three fixed translations. The 4+5
    // split falls inside the negative-weight sector on both ranks.
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/guide_809/projected/opttrans.def"),
        path.with_file_name("opttrans.def"),
    )
    .unwrap();
    let names = fs::read_to_string(&path).unwrap();
    fs::write(
        &path,
        format!("{}\nOptTrans opttrans.def\n", names.trim_end()),
    )
    .unwrap();
    path
}

pub(super) fn dh_input(tag: &str, update: usize, ranks: usize, dh2: bool, dh4: bool) -> PathBuf {
    assert!(dh2 || dh4);
    let path = if dh2 && dh4 {
        opttrans_input(tag, update, ranks)
    } else {
        input(tag, update, ranks)
    };
    // Activate the sole Gutzwiller coefficient. C's DH gauges require
    // every Gutzwiller flag and all flags of the corresponding DH block.
    let gutz = path.with_file_name("gutzwilleridx.def");
    let body = fs::read_to_string(&gutz).unwrap();
    let (records, flag) = body.trim_end().rsplit_once('\n').unwrap();
    assert_eq!(flag.split_whitespace().collect::<Vec<_>>(), ["0", "0"]);
    fs::write(gutz, format!("{records}\n0 1\n")).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let mut names = fs::read_to_string(&path).unwrap().trim_end().to_owned();
    for (active, size) in [(dh2, 2), (dh4, 4)] {
        if !active {
            continue;
        }
        let table = format!("dh{size}.def");
        let initial = format!("indh{size}.def");
        fs::copy(
            fixtures.join("guide_809/projected").join(&table),
            path.with_file_name(&table),
        )
        .unwrap();
        fs::copy(
            fixtures
                .join("physcal_181/hubbard_chain_dh_overlays/inputs")
                .join(&initial),
            path.with_file_name(&initial),
        )
        .unwrap();
        names.push_str(&format!("\nDH{size} {table}\nInDH{size} {initial}"));
    }
    fs::write(&path, names + "\n").unwrap();
    path
}

pub(super) fn rbm_input(tag: &str, update: usize, ranks: usize, hidden: bool) -> PathBuf {
    let path = input(tag, update, ranks);
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/rbm_818/charge-normal");
    let mut names = fs::read_to_string(&path).unwrap().trim_end().to_owned();
    let file = path.with_file_name("modpara.def");
    // The initializer uses the declared count as a divisor. Without
    // hidden mappings this family is neutral and CUDA stores no fields.
    let controls = fs::read_to_string(&file).unwrap();
    fs::write(file, format!("{}\nNneuronCharge 1\n", controls.trim_end())).unwrap();
    for (section, suffix, initial) in [
        ("PhysLayer", "phys", &[0.125, -0.125][..]),
        ("HiddenLayer", "hidden", &[0.1875][..]),
        ("PhysHidden", "coupling", &[0.15625, -0.125][..]),
    ] {
        if !hidden && suffix != "phys" {
            continue;
        }
        let file = format!("charge_rbm_{suffix}.def");
        let original = fs::read_to_string(fixture.join(&file)).unwrap();
        // Restrict the ten-site alternating map to four sites, preserving
        // the two tied parameter flags after the site records.
        let rows: Vec<_> = original
            .lines()
            .enumerate()
            .filter_map(|(i, line)| (suffix == "hidden" || !(9..15).contains(&i)).then_some(line))
            .collect();
        fs::write(path.with_file_name(&file), rows.join("\n") + "\n").unwrap();
        let key = format!("ChargeRBM_{section}");
        let mut overlay = format!("===\n{key} {}\n===\n===\n===\n", initial.len());
        for (i, x) in initial.iter().enumerate() {
            overlay.push_str(&format!("{i} {x} 0\n"));
        }
        fs::write(path.with_file_name(format!("in_{file}")), overlay).unwrap();
        names.push_str(&format!("\n{key} {file}\nIn{key} in_{file}"));
    }
    fs::write(&path, names + "\n").unwrap();
    path
}

pub(super) fn local_input(tag: &str, update: usize, ranks: usize, explicit: bool) -> PathBuf {
    let case = match update {
        1 if !explicit => "kondo",
        2 => "spin",
        _ => panic!("invalid local-spin test case"),
    };
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../tests/fixtures/guide_809/local/{case}/corrected"
    ));
    let path = edited_from(
        &base.join("namelist.def"),
        tag,
        &[
            ("modpara.def", "NVMCCalMode     1", "NVMCCalMode 0"),
            ("modpara.def", "NLanczosMode 2", "NLanczosMode 0"),
            (
                "modpara.def",
                "NSplitSize     1",
                &format!("NSplitSize {ranks}"),
            ),
            (
                "modpara.def",
                "NSROptItrStep  1",
                &format!("NSROptItrStep {STEPS}"),
            ),
            (
                "modpara.def",
                "NSROptItrSmp   1",
                &format!("NSROptItrSmp {WINDOW}"),
            ),
            (
                "modpara.def",
                "NVMCSample      256",
                &format!("NVMCSample {WALKERS}"),
            ),
        ],
    );
    apply_orbitals(&path);
    if explicit {
        let mut names = fs::read_to_string(&path).unwrap();
        names.push_str("InUpdateWeight weights.def\n");
        fs::write(
            path.with_file_name("weights.def"),
            "===\nNUpdateWeight 1\n===\n===\n===\nExchange 7\n",
        )
        .unwrap();
        fs::write(&path, names).unwrap();
    }
    path
}

// Use the nonsingular C fixture orbitals. Skip six diagnostic fields
// and the fixed Gutzwiller triple.
fn apply_orbitals(path: &Path) {
    let raw = fs::read_to_string(path.with_file_name("zqp_opt.dat")).unwrap();
    let fields: Vec<_> = raw.split_whitespace().collect();
    assert_eq!(fields.len(), 9 + 16 * 3);
    let mut orbital = String::from("===\nNOrbitalIdx 16\n===\n===\n===\n");
    for (idx, row) in fields[9..].as_chunks::<3>().0.iter().enumerate() {
        orbital.push_str(&format!("{idx} {} {}\n", row[0], row[1]));
    }
    fs::write(path.with_file_name("inorbital.def"), orbital).unwrap();
    let mut names = fs::read_to_string(path).unwrap();
    names.push_str("\nInOrbital inorbital.def\n");
    fs::write(path, names).unwrap();
}

pub(super) fn projected_input(tag: &str, update: usize, ranks: usize) -> PathBuf {
    let path = input(tag, update, ranks);
    apply_orbitals(&path);
    if update == 6 {
        // Single-particle hopping vanishes in the pair sector. Include
        // the four-site C pair Hamiltonian to exercise nontrivial SR.
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/projected_update_809/pair/pairhopp.def"),
            path.with_file_name("pairhopp.def"),
        )
        .unwrap();
        let mut names = fs::read_to_string(&path).unwrap();
        names.push_str("PairHop pairhopp.def\n");
        fs::write(&path, names).unwrap();
    }
    path
}

pub(super) fn assert_projected(model: &Model, labels: &[i32]) {
    assert_eq!(model.ne, 1);
    for [up, down] in labels.as_chunks::<2>().0 {
        assert_eq!(up == down, model.projected_path == 6, "{up} {down}");
    }
}

#[test]
fn two_gpu_opt_projected_initial_planes_are_nonsingular() {
    for update in 4..=6 {
        let path = projected_input("split-projected-planes", update, 1);
        let model = Model::prepare(&path, &config()).unwrap();
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert_eq!(model.projected_path, update as i32);
        assert_eq!((model.ns, model.ne, model.nq), (4, 1, 3));
        let mut cpu = Cpu::new(&model, &model.parameters);
        for up in 0..4 {
            for down in 0..4 {
                let idx = [up, down];
                assert!(cpu.factor(&idx).abs() > 1e-6, "{idx:?}");
                assert!(cpu.state.slater_matrix.pf_m_real[..3]
                    .iter()
                    .all(|pf| pf.abs() > 1e-6));
            }
        }
    }
}

#[test]
fn two_gpu_opt_local_spin_initial_planes_are_nonsingular() {
    for (update, explicit) in [(1, false), (2, false), (2, true)] {
        let path = local_input("split-local-planes", update, 1, explicit);
        let model = Model::prepare(&path, &config()).unwrap();
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let all = i32::from(update == 2);
        assert_eq!(model.localspins, [1, 1, all, all]);
        assert_eq!(model.weighted_moves, i32::from(explicit));
        assert_eq!((model.ne, model.nq), (2, 4));
        let mut cpu = Cpu::new(&model, &model.parameters);
        // All 36 pairs of spin sectors, a superset of the valid local
        // fillings. The C fixture has no node or singular translation here.
        let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for (a, b) in pairs {
            for (c, d) in pairs {
                let idx = [a, b, c, d];
                assert!(cpu.factor(&idx).abs() > 1e-6, "{idx:?}");
                assert!(cpu.kappa(&idx).is_finite(), "{idx:?}");
            }
        }
    }
}

#[test]
fn two_gpu_opt_rejects_rbm_exchange_and_normal_spin_flips_before_device_selection() {
    let rbm = rbm_input("split-invalid-rbm", 2, 2, true);
    let flip = local_input("split-invalid-flip", 2, 2, true);
    fs::write(
        flip.with_file_name("weights.def"),
        "===\nNUpdateWeight 2\n===\n===\n===\nExchange 7\nLocalSpinFlip 1\n",
    )
    .unwrap();
    for (path, expected) in [
        (rbm, "real-valued RBM does not support NExUpdatePath=2"),
        (
            flip,
            "LocalSpinFlip with NExUpdatePath=2 requires 2Sz=-1 and OrbitalGeneral",
        ),
    ] {
        let cfg = OptConfig {
            device: usize::MAX,
            ..config()
        };
        let error = run_gpu_para_opt_from_namelist(&path, cfg).unwrap_err();
        assert!(error.contains(expected), "{error}");
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
fn two_gpu_opt_rejects_cg_and_invalid_sample_counts_before_device_selection() {
    let path = input("split-opt-preflight", 0, 2);
    let mut cfg = OptConfig {
        device: usize::MAX,
        ..config()
    };
    for windows in [0, i32::MAX as usize / WALKERS + 1, usize::MAX] {
        cfg.samples_per_walker = windows;
        let expected = cfg.sample_count(WALKERS).unwrap_err();
        let error = run_gpu_para_opt_from_namelist(&path, cfg.clone()).unwrap_err();
        assert!(error.contains(&expected), "{error}");
    }
    // The sample count itself fits i32, but its 17 derivative columns do not.
    cfg.samples_per_walker = i32::MAX as usize / WALKERS;
    let error = run_gpu_para_opt_from_namelist(&path, cfg.clone()).unwrap_err();
    assert!(error.contains("samples × SR dimension"), "{error}");
    cfg.samples_per_walker = 1;
    let file = path.with_file_name("modpara.def");
    let text = fs::read_to_string(&file).unwrap();
    fs::write(file, text.replace("NSRCG          0", "NSRCG 1")).unwrap();
    let error = run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&path).unwrap(), cfg)
        .unwrap_err();
    assert!(
        error.contains("NSplitSize > 1 cannot be combined with NSRCG != 0"),
        "{error}"
    );
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

// Re-evaluate the same GPU labels with C-order CPU factors and local
// energies. A single tenferro Gram of [1, O, E] includes OO, HO and |E|².
// Restart each CPU step at the incoming single-device parameters so any
// error is localized to that update, independently of later proposals.
fn cpu_step(
    model: &Model,
    parameters: &[f64],
    labels: &[i32],
    device: Option<(Vec<f64>, Vec<f64>)>,
    theta: &[f64],
    hops: usize,
    sample_weights: Option<&[f64]>,
) -> OptDataPoint {
    let mut cpu = Cpu::new(model, parameters);
    let tail = model.np - model.nopt;
    if let Some((weights, _)) = &device {
        // Cpu::new unpacks this step's parameters and regenerates
        // QPFullWeight. Each entry takes one real multiply on both paths.
        let expected: Vec<_> = cpu
            .data
            .qp_weights
            .as_ref()
            .unwrap()
            .qp_full_weight
            .iter()
            .map(|z| z.re)
            .collect();
        close(
            "detached sector weights",
            weights,
            &expected,
            0.,
            f64::EPSILON,
        );
    }
    let n = model.np + 1;
    let width = n + 1;
    let electrons = 2 * model.ne;
    let samples = labels.len() / electrons;
    let local = model.localspins.contains(&1);
    if local {
        assert_local_spins(model, labels);
    }
    if model.projected_path != 0 {
        assert_projected(model, labels);
    }
    let mut columns = Vec::with_capacity(width * samples);
    for (sample, walker) in labels.chunks_exact(electrons).enumerate() {
        let h = model.nneuron;
        let cached = &theta[sample * h..(sample + 1) * h];
        let e = cpu.evaluate_with(walker, (h > 0).then_some(cached));
        if h > 0 {
            // Upper bound the number of accepted updates since the last
            // SR refresh by all proposed moves through this window.
            assert_theta_close(
                "measurement cache",
                model,
                &parameters[model.nproj..model.nproj + model.nrbm],
                cached,
                &e.theta,
                &[hops],
            );
        }
        if let Some((_, derivatives)) = &device {
            let row = &derivatives[sample * model.np..(sample + 1) * model.np];
            if local || model.projected_path != 0 {
                // Up to four fresh planes and a signed overlap division.
                close("constrained derivatives", row, &e.derivatives, 1e-12, 1e-12);
            }
            if model.nrbm > 0 {
                let rbm = model.nproj..model.nproj + model.nrbm;
                // Four physical terms and at most one tanh per coefficient.
                close(
                    "RBM derivatives",
                    &row[rbm.clone()],
                    &e.derivatives[rbm],
                    1e-13,
                    1e-13,
                );
            }
            // Projection derivatives are integer occupancies, including
            // the DH bins selected by the C-order neighbor tables.
            close(
                "projection derivatives",
                &row[..model.nproj],
                &e.derivatives[..model.nproj],
                1e-14,
                0.,
            );
        }
        if let Some((_, derivatives)) = device.as_ref().filter(|_| model.nopt != 0) {
            let row = &derivatives[sample * model.np..(sample + 1) * model.np];
            // Two-electron, freshly factored planes. CPU opt_trans_diff
            // uses a complex division by the same signed overlap.
            close(
                "OptTrans log derivatives",
                &row[tail..],
                &e.derivatives[tail..],
                1e-12,
                1e-12,
            );
            let terms = parameters[tail..]
                .iter()
                .zip(&e.derivatives[tail..])
                .map(|(x, d)| x * d);
            // Euler's identity for the overlap, linear in OptTrans. Scale
            // the absolute floor by cancellation between signed sectors.
            let scale = terms.clone().map(f64::abs).sum::<f64>();
            close(
                "OptTrans Euler identity",
                &[terms.sum()],
                &[1.],
                1e-13 * scale,
                1e-13,
            );
        }
        let root = sample_weights.map_or(1., |weights| weights[sample].sqrt());
        columns.push(root);
        columns.extend(e.derivatives.into_iter().map(|d| root * d));
        columns.push(root * e.energy);
    }
    assert_eq!(columns.len(), width * samples);
    let mut gram = vec![0.; width * width];
    mvmc_core::sr::tenferro::TenferroSr::new()
        .gram_real(&columns, width, samples, &mut gram)
        .unwrap();
    let total = sample_weights.map_or(samples as f64, |w| w.iter().sum());
    cpu_update(&mut cpu, model.np, gram, total)
}

// Raw augmented Gram of sqrt(w) [1, O, E] from the CPU tenferro path.
pub(super) fn cpu_update(cpu: &mut Cpu, np: usize, mut gram: Vec<f64>, total: f64) -> OptDataPoint {
    let n = np + 1;
    let width = n + 1;
    assert!(total > 0.);
    for value in &mut gram {
        *value /= total;
    }
    let sr = &mut cpu.state.sr_opt;
    for (dst, src) in sr.sr_opt_oo_real[..n * n]
        .chunks_exact_mut(n)
        .zip(gram.chunks_exact(width))
    {
        dst.copy_from_slice(&src[..n]);
    }
    sr.sr_opt_ho_real[..n].copy_from_slice(&gram[n * width..n * width + n]);
    assert_eq!(
        mvmc_core::sr::stochastic_opt_real(&mut cpu.data, &mut cpu.state),
        0
    );
    // Opt enables correlation shifts. The independent DH2/DH4 flag checks
    // still apply when there is no Jastrow and model.shift is false.
    mvmc_core::sync::sync_modified_parameter_local(&mut cpu.data, true);
    OptDataPoint {
        energy: Complex64::new(gram[n], 0.),
        energy_squared: Complex64::new(gram[n * width + n], 0.),
        parameters: mvmc_core::pack_parameters(&cpu.data).unwrap(),
    }
}

pub(super) fn detached(engine: &mut CudaEngine, live: &State) -> State {
    let cfg = OptConfig {
        walkers: Some(live.resident.sampler.geom.walkers),
        nsteps: 1,
        interval: Some(0),
        warmup: Some(0),
        ..Default::default()
    };
    let mut model = live.model.clone();
    model.restart_steps = 0;
    State::prepare(engine, model, &cfg).unwrap()
}

// Rebuild all planes from a copy of the full unsplit configuration.
// The sampling inverse, rebuild window and random stream must survive
// unchanged into the next measurement interval.
pub(super) fn observe_window(
    exec: &RawExec<'_, '_>,
    live: &mut State,
    detached: &State,
    start: usize,
) -> tenferro_tensor::Result<()> {
    if live.buffers.reweight.is_some() {
        // Single-device reweighting already factors in detached scratch.
        // Use the native window offsets, preserving the sampled log overlap.
        let module = crate::resident_module(exec, SOURCE, KERNELS)?;
        live.sample_start = start;
        let result = live.observe(exec, &module);
        live.sample_start = 0;
        return result;
    }
    let source = &live.resident.sampler;
    let target = &detached.resident.sampler;
    assert_eq!(source.geom.walkers, detached.samples);
    assert!(start
        .checked_add(detached.samples)
        .is_some_and(|end| end <= live.samples));
    let copy = |dst: &DeviceBuffer, src: &DeviceBuffer, offset: usize| {
        assert!(offset
            .checked_add(src.byte_len())
            .is_some_and(|end| end <= dst.byte_len()));
        // SAFETY: live and detached have separate allocations on this
        // engine and the complete source fits at the checked byte offset.
        unsafe {
            exec.copy_device(
                exec.ptr(dst)? + offset as u64,
                exec.ptr(src)?,
                src.byte_len(),
            )
        }
    };
    copy(&detached.resident.error, &live.resident.error, 0)?;
    copy(&target.ele, &source.ele, 0)?;
    if live.resident.backflow.is_some() {
        copy(&target.occ, &source.occ, 0)?;
    }
    copy(&target.params, &source.params, 0)?;
    copy(&target.weights, &source.weights, 0)?;
    if let Some(r) = &live.resident.rbm {
        let observer = detached.resident.rbm.as_ref().unwrap();
        copy(&observer.weights, &r.weights, 0)?;
        if r.nneuron > 0 {
            copy(&observer.theta, &r.theta, 0)?;
        }
    }
    copy(&detached.buffers.parameters, &live.buffers.parameters, 0)?;
    let module = crate::resident_module(exec, SOURCE, KERNELS)?;
    detached.slater(exec, &module)?;
    detached.rebuild_all(exec, &module)?;
    detached.observe(exec, &module)?;
    copy(&live.resident.error, &detached.resident.error, 0)?;
    // Complex O and E use separate stacked real and imaginary planes.
    for (dst, src, width) in [
        (
            &live.buffers.derivatives,
            &detached.buffers.derivatives,
            live.model.sr_dimension(),
        ),
        (
            &live.buffers.local_energy,
            &detached.buffers.local_energy,
            1,
        ),
    ] {
        let stride = width * size_of::<f64>();
        let lanes = live.model.lanes();
        assert_eq!(src.byte_len(), lanes * detached.samples * stride);
        assert_eq!(dst.byte_len(), lanes * live.samples * stride);
        for lane in 0..lanes {
            // SAFETY: the window fits in each destination plane, and each
            // source plane contains exactly detached.samples initialized rows.
            unsafe {
                exec.copy_device(
                    exec.ptr(dst)? + ((lane * live.samples + start) * stride) as u64,
                    exec.ptr(src)? + (lane * detached.samples * stride) as u64,
                    detached.samples * stride,
                )?;
            }
        }
    }
    Ok(())
}

fn check_dh_gauge(model: &Model, parameters: &[f64]) {
    let mut start = model.ng + model.nj;
    for (sites, width) in [(model.n2, 6), (model.n4, 10)] {
        if sites == 0 {
            continue;
        }
        assert_eq!(sites, 1);
        let bins = &parameters[start..start + width];
        // C centers the holon and doublon groups separately. Each group
        // has at most five terms and is at unit scale on this fixture.
        for offset in 0..2 {
            let sum = bins[offset..].iter().step_by(2).sum::<f64>();
            assert!(sum.abs() < 1e-13, "DH gauge sum {sum} in {bins:?}");
        }
        start += width;
    }
    assert_eq!(start, model.nproj);
}

fn single(path: &Path, cfg: &OptConfig) -> (OptResult, Vec<f64>, f64) {
    let model = Model::prepare(path, cfg).unwrap();
    let local = model.localspins.contains(&1);
    let electrons = 2 * model.ne;
    assert_eq!(
        (model.ne, model.nq),
        if local {
            (2, 4)
        } else {
            (1, 3 * model.nopt.max(1))
        }
    );
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let mut state = State::prepare(&mut engine, model, cfg).unwrap();
    state.resident.delayed_updates = false;
    state.initialize(&mut engine).unwrap();
    let scratch = detached(&mut engine, &state);
    let samples = WALKERS * cfg.samples_per_walker;
    assert_eq!(state.samples, samples);
    let mut parameters = state.model.parameters.clone();
    let mut points = Vec::new();
    for step in 0..STEPS {
        let (labels, device, theta, weights) =
            with_raw_exec(&mut engine, "split.opt.reference.observe", |exec| {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                if step == 0 {
                    state.resident.enqueue_random(exec, state.warmup)?;
                }
                let mut labels = Vec::with_capacity(electrons * samples);
                let mut theta = Vec::with_capacity(samples * state.model.nneuron);
                for start in (0..samples).step_by(WALKERS) {
                    state.resident.enqueue_random(exec, state.interval)?;
                    observe_window(exec, &mut state, &scratch, start)?;
                    if let Some(r) = &state.resident.rbm {
                        if r.nneuron > 0 {
                            theta.extend(download::<f64>(exec, &r.theta, WALKERS * r.nneuron)?);
                        }
                    }
                    labels.extend(download::<i32>(
                        exec,
                        &state.resident.sampler.ele,
                        WALKERS * electrons,
                    )?);
                }
                let device = if local
                    || state.model.projected_path != 0
                    || state.model.nopt + state.model.n2 + state.model.n4 + state.model.nrbm > 0
                {
                    Some((
                        download::<f64>(exec, &scratch.resident.sampler.weights, state.model.nq)?,
                        download::<f64>(
                            exec,
                            &state.buffers.derivatives,
                            samples * state.model.np,
                        )?,
                    ))
                } else {
                    None
                };
                state.capture_energy(exec, &module, step)?;
                state.direct_means(exec, &module)?;
                let weights = state
                    .buffers
                    .reweight
                    .as_ref()
                    .map(|r| download::<f64>(exec, &r.weights, samples))
                    .transpose()?;
                Ok((labels, device, theta, weights))
            })
            .unwrap();
        let hops =
            state.interval * cfg.samples_per_walker + if step == 0 { state.warmup } else { 0 };
        let point = cpu_step(
            &state.model,
            &parameters,
            &labels,
            device,
            &theta,
            hops,
            weights.as_deref(),
        );
        state.tensor_products(&mut engine).unwrap();
        parameters = with_raw_exec(&mut engine, "split.opt.reference.update", |exec| {
            let module = crate::resident_module(exec, SOURCE, KERNELS)?;
            state.finish_direct(exec, &module, step)?;
            download::<f64>(exec, &state.buffers.parameters, state.model.np)
        })
        .unwrap();
        let expected: Vec<_> = point.parameters.iter().map(|z| z.re).collect();
        // The centered Gram is rank deficient before the 1%
        // diagonal stabilization. Allow amplification of reduction roundoff
        // by the shifted solve and gauge, without carrying it to later steps.
        close(
            "CPU post-gauge parameters",
            &parameters,
            &expected,
            5e-11,
            5e-11,
        );
        check_dh_gauge(&state.model, &parameters);
        points.push(point);
    }
    let result = state.result(&mut engine).unwrap();
    let energies: Vec<_> = points.iter().map(|p| p.energy.re).collect();
    close(
        "CPU pre-update energy",
        &result.energies,
        &energies,
        1e-12,
        1e-12,
    );

    let final_squared = points.last().unwrap().energy_squared.re;
    let mut output = mvmc_core::VmcOptimizationState::zeros(0, 0, 0, 0, 0, 0, false, false);
    output.opt_data = points.split_off(STEPS - WINDOW);
    let dir = path.with_file_name("cpu-restart");
    fs::create_dir(&dir).unwrap();
    mvmc_core::io::output_opt_data(&state.model.data, &output, Some(&dir)).unwrap();
    let triples = fs::read_to_string(dir.join("zqp_opt.dat"))
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    (result, triples, final_squared)
}

fn same(actual: &OptResult, expected: &OptResult) {
    assert_eq!(actual.seed, expected.seed);
    assert_eq!(
        (actual.walkers, actual.samples_per_step),
        (WALKERS, expected.samples_per_step)
    );
    assert!(
        actual.cg_iterations.is_empty()
            && actual.cg_fallback.is_empty()
            && actual.cg_no_active.is_empty()
    );
    // Same-device fixed-seed repeatability bound from resident_opt_repeats_twenty_steps.
    close(
        "twenty energies",
        &actual.energies,
        &expected.energies,
        1e-12,
        1e-12,
    );
    close(
        "final parameters",
        &actual.parameters,
        &expected.parameters,
        1e-12,
        1e-12,
    );
    close(
        "imaginary parameters",
        &actual.parameters_imag,
        &expected.parameters_imag,
        1e-12,
        1e-12,
    );
}

#[test]
#[ignore = "requires two matching CUDA devices for direct Opt and restart parity"]
fn two_gpu_opt_and_restart_repeat_twenty_steps() {
    for (update, windows) in [(0, 1), (1, 1), (0, 3), (1, 3)] {
        check_runs(update, windows, Projection::Base);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for signed OptTrans and restart parity"]
fn two_gpu_opttrans_and_restart_repeat_twenty_steps() {
    for update in [0, 1] {
        check_runs(update, 3, Projection::OptTrans);
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for DH direct SR and restart parity"]
fn two_gpu_dh_and_restart_repeat_twenty_steps() {
    for update in [0, 1] {
        for projection in [Projection::Dh2, Projection::Dh4, Projection::DhBothOptTrans] {
            check_runs(update, 3, projection);
        }
    }
}

#[test]
#[ignore = "requires two matching CUDA devices for real RBM and restart parity"]
fn two_gpu_rbm_and_restart_repeat_twenty_steps() {
    for update in [0, 1] {
        check_runs(update, 3, Projection::Rbm);
    }
    check_runs(1, 3, Projection::PhysicalOnly);
}

#[test]
#[ignore = "requires two matching CUDA devices for local-spin direct SR and restart parity"]
fn two_gpu_local_spins_and_restart_repeat_twenty_steps() {
    check_runs(1, 3, Projection::Local);
    check_runs(2, 3, Projection::Local);
    check_runs(2, 3, Projection::ExchangeOnly);
}

#[test]
#[ignore = "requires two matching CUDA devices for projected direct SR and restart parity"]
fn two_gpu_projected_and_restart_repeat_twenty_steps() {
    for update in 4..=6 {
        check_runs(update, 3, Projection::Projected);
    }
}

#[test]
#[ignore = "requires two CUDA devices for reweighted direct SR and restart parity"]
fn two_gpu_reweighted_and_restart_repeat_twenty_steps() {
    check_runs(1, 3, Projection::Reweighted);
}

#[derive(Clone, Copy, Debug)]
enum Projection {
    Reweighted,
    Projected,
    Local,
    ExchangeOnly,
    Rbm,
    PhysicalOnly,
    Base,
    OptTrans,
    Dh2,
    Dh4,
    DhBothOptTrans,
}

fn check_runs(update: usize, windows: usize, projection: Projection) {
    let cfg = OptConfig {
        samples_per_walker: windows,
        ..config()
    };
    let dh2 = matches!(projection, Projection::Dh2 | Projection::DhBothOptTrans);
    let dh4 = matches!(projection, Projection::Dh4 | Projection::DhBothOptTrans);
    let opttrans = matches!(
        projection,
        Projection::OptTrans | Projection::DhBothOptTrans
    );
    let fixture = |ranks| {
        let tag = format!("opt-{ranks}-{update}-{windows}-{projection:?}");
        if matches!(projection, Projection::Reweighted) {
            reweight_input(&tag, update, ranks)
        } else if matches!(projection, Projection::Projected) {
            projected_input(&tag, update, ranks)
        } else if matches!(projection, Projection::Local | Projection::ExchangeOnly) {
            local_input(
                &tag,
                update,
                ranks,
                matches!(projection, Projection::ExchangeOnly),
            )
        } else if matches!(projection, Projection::Rbm | Projection::PhysicalOnly) {
            rbm_input(&tag, update, ranks, matches!(projection, Projection::Rbm))
        } else if dh2 || dh4 {
            dh_input(&tag, update, ranks, dh2, dh4)
        } else if opttrans {
            opttrans_input(&tag, update, ranks)
        } else {
            input(&tag, update, ranks)
        }
    };
    let one = fixture(1);
    let two = fixture(2);
    let (reference, cpu, final_squared) = single(&one, &cfg);
    let model = Model::prepare(&one, &cfg).unwrap();
    if matches!(projection, Projection::Projected) {
        assert!(
            reference.parameters[model.nproj..]
                .iter()
                .zip(&model.parameters[model.nproj..])
                .any(|(a, b)| (a - b).abs() > 1e-8),
            "path {update} left all orbitals unchanged"
        );
    }
    if matches!(projection, Projection::Rbm | Projection::PhysicalOnly) {
        let hidden = matches!(projection, Projection::Rbm);
        assert_eq!(
            (model.nrbm, model.nneuron),
            if hidden { (5, 1) } else { (2, 0) }
        );
        let rbm = model.nproj..model.nproj + model.nrbm;
        assert!(
            reference.parameters[rbm.clone()]
                .iter()
                .zip(&model.parameters[rbm])
                .any(|(a, b)| (a - b).abs() > 1e-8),
            "RBM parameters did not move"
        );
    }
    assert_eq!((model.shift_dh2, model.shift_dh4), (dh2, dh4));
    assert_eq!(
        model.nproj,
        1 + 6 * usize::from(dh2) + 10 * usize::from(dh4)
    );
    if opttrans {
        assert_eq!(
            (model.np, model.nopt, model.fix.len(), model.nq),
            (model.nproj + 19, 3, 3, 9)
        );
        let tail = model.np - model.nopt;
        assert_eq!(&model.flags[tail..], &[1, 1, 1]);
        close(
            "initial signed OptTrans",
            &model.parameters[tail..],
            &[1. / 3., -1., 2. / 3.],
            0.,
            2. * f64::EPSILON,
        );
        assert!(
            reference.parameters[tail..]
                .iter()
                .zip(&model.parameters[tail..])
                .any(|(after, before)| (after - before).abs() > 1e-8),
            "OptTrans did not move during SR"
        );
    }
    assert_eq!(reference.samples_per_step, WALKERS * windows);
    let ordinary = run_gpu_para_opt_from_namelist(&two, cfg.clone()).unwrap();
    assert!(ordinary.restart.is_none());
    same(&ordinary, &reference);
    check_dh_gauge(&model, &ordinary.parameters);
    let mut start = 1;
    for width in [6 * model.n2, 10 * model.n4].into_iter().filter(|&n| n > 0) {
        let range = start..start + width;
        assert!(
            ordinary.parameters[range.clone()]
                .iter()
                .zip(&model.parameters[range])
                .any(|(after, before)| (after - before).abs() > 1e-8),
            "DH block at {start} did not move during SR"
        );
        start += width;
    }
    let restart = || {
        run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&two).unwrap(), cfg.clone())
            .unwrap()
    };
    let first = restart();
    let repeat = restart();
    same(&first, &ordinary);
    same(&repeat, &first);
    let snapshot = |result: OptResult| {
        let r = result.restart.unwrap();
        assert_eq!(r.steps, WINDOW);
        close(
            "CPU final energy diagnostics",
            &[r.final_energy_imag, r.final_energy_squared],
            &[0., final_squared],
            1e-12,
            1e-12,
        );
        r.triples.into_flattened()
    };
    let record = snapshot(first);
    close("CPU C-order restart", &record, &cpu, 5e-11, 5e-11);
    close("repeat restart", &snapshot(repeat), &record, 1e-12, 1e-12);
    for path in [one, two] {
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}

#[test]
fn two_gpu_opt_twist_requires_lattice_before_device_selection() {
    let path = input("opt-twist-invalid", 1, 2);
    crate::opt::physcal::add_twist(&path);
    let cfg = OptConfig {
        device: usize::MAX,
        ..config()
    };
    let model = Model::prepare_for_execution(
        ExpertInput::parse_namelist(&path).unwrap(),
        &cfg,
        false,
        None,
        true,
    )
    .unwrap();
    assert_eq!(model.data.twist.len(), 2);
    assert_eq!(partition::validate(&model, &cfg).unwrap(), WALKERS);
    let (_, phases) = crate::twist::tables(&model.data, model.ns).unwrap();
    for (turns, sign) in phases.chunks_exact(2 * model.ns).zip([1., -1.]) {
        assert!(turns
            .iter()
            .any(|&x| sign * (std::f64::consts::TAU * x).sin() > 1e-3));
    }
    let names = fs::read_to_string(&path).unwrap();
    let missing = names
        .lines()
        .filter(|line| line.split_whitespace().next() != Some("Lattice"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&path, missing).unwrap();
    let error = run_gpu_para_opt_from_namelist(&path, cfg).unwrap_err();
    assert!(
        error.contains("Twist requires a Lattice definition"),
        "{error}"
    );
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

// Inspect the first global direct SR solve before later stochastic decisions
// can hide a change in the sampler or in the gathered columns.
fn twist_step(path: &Path, cfg: &OptConfig) -> (Vec<i32>, Vec<u32>, Vec<f64>) {
    let model = Model::prepare_for_execution(
        ExpertInput::parse_namelist(path).unwrap(),
        cfg,
        false,
        None,
        true,
    )
    .unwrap();
    let devices = partition::devices(cfg).unwrap();
    let [root, peer] = Links::pair();
    std::thread::scope(|scope| {
        let replica = model.clone();
        let other = scope.spawn(move || {
            let mut engine = CudaEngine::open(devices[1]).unwrap();
            let mut worker = Worker::new(&mut engine, replica, cfg, 1, WALKERS).unwrap();
            worker.step(&mut engine, peer, 0).unwrap();
        });
        let mut engine = CudaEngine::open(devices[0]).unwrap();
        let mut worker = Worker::new(&mut engine, model, cfg, 0, WALKERS).unwrap();
        worker.step(&mut engine, root, 0).unwrap();
        other.join().unwrap();
        let live = &mut worker.live;
        let labels = live.resident.snapshot(&mut engine).unwrap().ele;
        with_raw_exec(&mut engine, "split.opt.twist", |exec| {
            let mut buf = exec.alloc_bytes(256)?;
            live.resident.rng.fill_u32(exec, &mut buf, 64)?;
            let next = download::<u32>(exec, &buf, 64)?;
            let b = &live.buffers;
            let n = live.model.np;
            let mut sr = Vec::new();
            for (buffer, len) in [
                (&b.gram, n * n),
                (&b.ho, n),
                (&b.mean, n + 1),
                (&b.parameters, n),
            ] {
                sr.extend(download::<f64>(exec, buffer, len)?);
            }
            Ok((labels, next, sr))
        })
        .unwrap()
    })
}

#[test]
#[ignore = "requires two CUDA devices for Twist and direct SR"]
fn two_gpu_opt_twist_preserves_direct_sr_and_restart() {
    let path = input("opt-twist", 1, 2);
    let cfg = OptConfig {
        samples_per_walker: 3,
        ..config()
    };
    let restart = || {
        run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(&path).unwrap(), cfg.clone())
            .unwrap()
    };
    let plain_step = twist_step(&path, &cfg);
    let plain = restart();
    crate::opt::physcal::add_twist(&path);
    let measured_step = twist_step(&path, &cfg);
    assert_eq!(measured_step.0, plain_step.0);
    assert_eq!(measured_step.1, plain_step.1);
    // Twist is a PhysCal observable. Direct Opt keeps identical reduction
    // order and the usual fixed-seed repeatability bound.
    close("Twist SR", &measured_step.2, &plain_step.2, 1e-12, 1e-12);
    let measured = restart();
    same(&measured, &plain);
    same(&run_gpu_para_opt_from_namelist(&path, cfg).unwrap(), &plain);
    let a = measured.restart.unwrap();
    let b = plain.restart.unwrap();
    assert_eq!((a.steps, b.steps), (WINDOW, WINDOW));
    close(
        "Twist restart",
        a.triples.as_flattened(),
        b.triples.as_flattened(),
        1e-12,
        1e-12,
    );
    close(
        "Twist final diagnostics",
        &[a.final_energy_imag, a.final_energy_squared],
        &[b.final_energy_imag, b.final_energy_squared],
        1e-12,
        1e-12,
    );
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires two CUDA devices for the four-electron projected pair trajectory"]
fn two_gpu_pair_refactor_trajectory() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/projected_update_809/pair");
    let path = edited_from(
        &base.join("namelist_opt.def"),
        "split-pair-trajectory",
        &[
            ("modpara_opt.def", "NMPTrans       1", "NMPTrans 2"),
            ("modpara_opt.def", "NSROptItrStep  2", "NSROptItrStep 20"),
            ("modpara_opt.def", "NSROptItrSmp   1", "NSROptItrSmp 3"),
        ],
    )
    .with_file_name("namelist_opt.def");
    fs::write(path.with_file_name("qptransidx.def"),"====\nNQPTrans 2\n====\ntranslations\n====\n0 0.5\n1 0.5\n0 0 0\n0 1 1\n0 2 2\n0 3 3\n1 0 0\n1 1 1\n1 2 2\n1 3 3\n").unwrap();
    let cfg = OptConfig {
        samples_per_walker: 3,
        initial_def: InitialDef::Auto,
        ..config()
    };
    let model = Model::prepare(&path, &cfg).unwrap();
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    // Compare the two measurement schedules on one GPU before testing
    // the partition. The ordinary run observes its incremental inverse.
    // The split run must refactor every plane on a detached copy.
    // Keep the two large sampler states off the test thread stack.
    let mut states = Vec::with_capacity(2);
    for _ in 0..2 {
        let mut s = State::prepare(&mut engine, model.clone(), &cfg).unwrap();
        s.resident.delayed_updates = false;
        s.initialize(&mut engine).unwrap();
        states.push(s);
    }
    let scratch = detached(&mut engine, &states[1]);
    for step in 0..STEPS {
        let mut obs = Vec::new();
        for (idx, s) in states.iter_mut().enumerate() {
            obs.push(
                with_raw_exec(&mut engine, "test.pair.observe", |exec| {
                    let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                    if step == 0 {
                        s.resident.enqueue_random(exec, s.warmup)?;
                    }
                    let mut labels = vec![];
                    let mut packets = vec![];
                    for start in (0..s.samples).step_by(WALKERS) {
                        s.resident.enqueue_random(exec, s.interval)?;
                        labels.extend(download::<i32>(exec, &s.resident.sampler.ele, 4 * WALKERS)?);
                        let (buffer, width) = s.resident.tape();
                        packets.extend(download::<u32>(
                            exec,
                            buffer,
                            width * WALKERS * s.interval,
                        )?);
                        if idx == 0 {
                            s.sample_start = start;
                            s.observe(exec, &module)?;
                            s.sample_start = 0;
                        } else {
                            observe_window(exec, s, &scratch, start)?;
                        }
                    }
                    s.capture_energy(exec, &module, step)?;
                    s.direct_means(exec, &module)?;
                    Ok((
                        (labels, packets),
                        download::<f64>(exec, &s.buffers.local_energy, s.samples)?,
                        download::<f64>(exec, &s.buffers.derivatives, s.samples * s.model.np)?,
                    ))
                })
                .unwrap(),
            );
            s.tensor_products(&mut engine).unwrap();
            with_raw_exec(&mut engine, "test.pair.update", |exec| {
                let module = crate::resident_module(exec, SOURCE, KERNELS)?;
                s.finish_direct(exec, &module, step)
            })
            .unwrap();
        }
        assert_eq!(obs[0].0, obs[1].0, "labels and packets at step {step}");
        if step == 0 {
            // Before SR feeds different rounding back into the parameters,
            // use the existing four-electron observation bounds.
            close("pair energy", &obs[0].1, &obs[1].1, 1e-12, 1e-12);
            close("pair derivatives", &obs[0].2, &obs[1].2, 1e-12, 1e-12);
        }
    }
    let expected = states[1].result(&mut engine).unwrap();
    let file = path.with_file_name("modpara_opt.def");
    fs::write(
        &file,
        fs::read_to_string(&file)
            .unwrap()
            .replace("NSplitSize     1", "NSplitSize 2"),
    )
    .unwrap();
    assert!(fs::read_to_string(&file).unwrap().contains("NSplitSize 2"));
    let split = run_gpu_para_opt_from_namelist(&path, cfg).unwrap();
    fs::remove_dir_all(path.parent().unwrap()).unwrap();
    same(&split, &expected);
}

mod complex;
mod one_plane;
pub(super) use complex::complex_input;
pub(super) use one_plane::one_plane_input;

mod backflow;
mod fsz;
pub(super) use backflow::backflow_input;

fn check_restart(
    path: &Path,
    cfg: &OptConfig,
    expected: &OptResult,
    triples: &[f64],
    diagnostics: &[f64; 2],
) {
    let file = path.with_file_name("modpara.def");
    let raw = fs::read_to_string(&file).unwrap();
    assert!(raw.contains("NSplitSize 1"));
    fs::write(file, raw.replace("NSplitSize 1", "NSplitSize 2")).unwrap();
    let mut previous: Option<Vec<f64>> = None;
    for _ in 0..2 {
        let actual =
            run_gpu_para_opt_with_restart(ExpertInput::parse_namelist(path).unwrap(), cfg.clone())
                .unwrap();
        same(&actual, expected);
        let r = actual.restart.unwrap();
        assert_eq!(r.steps, WINDOW);
        // Same 99-sample reduction and three-step CPU record comparison
        // as the complex normal-orbital restart test.
        close(
            "energy moments",
            &[r.final_energy_imag, r.final_energy_squared],
            diagnostics,
            1e-12,
            1e-12,
        );
        let record = r.triples.into_flattened();
        close("CPU restart", &record, triples, 1e-12, 1e-12);
        if let Some(ref first) = previous {
            close("repeat restart", &record, first, 1e-12, 1e-12);
        }
        previous = Some(record);
    }
}
