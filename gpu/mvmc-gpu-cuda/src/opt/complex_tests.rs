//! Complex normal orbitals against the Rust CPU C-order complex path (#678, #572).
//!
//! Julia GPU rejects complex parameters (`ext/cuda_state.jl:39`), so the
//! references are mvmc-core's C-order complex kernels evaluated on the
//! configurations the GPU sampled: `calc_m_all_complex` (C CalculateMAll_fcmp),
//! `calculate_ip_complex`, the complex `calculate_local_energy` (C calham.c),
//! `slater_elm_diff` (C SlaterElmDiff_fcmp) and `sync_modified_parameter_local`
//! (C SyncModifiedParameter). The supplied-tape trajectory is replayed on the
//! host with the GPU tape contract, C `UpdateProjCnt`/`LogProjRatio` and full
//! CPU complex Pfaffians (`log|ip|`). Integers (configurations, acceptance
//! counts, counters) are exact; FP64 bounds are stated at each assertion.
use super::dh_tests::{arrays, tape};
use super::tests::close;
use super::*;
use mvmc_core::observables::{calculate_ip_complex, calculate_local_energy, slater_elm_diff};
use mvmc_core::sampling::projection::{log_proj_ratio, make_proj_cnt, update_proj_cnt};
use mvmc_core::sampling::rbm::{
    log_rbm_ratio, make_rbm_cnt, set_rbm_diff, update_rbm_cnt_hopping, RbmConfig,
};
use mvmc_core::{ThreadedPfaPackWorkspace, VmcOptimizationState};
use num_complex::Complex64;
use tenferro_ext::raw_exec::raw_exec_counters;

pub(crate) fn input(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/complex")
        .join(name)
        .join("namelist.def")
}

/// Add the L16 distance-one and distance-two DH2 maps and the four-neighbor
/// DH4 map to a temporary input. C uses only the real parts for projection
/// ratios and gauge shifts. Keep distinct imaginary parts to catch accidental
/// use of the interleaved table or a shift of both components.
pub(crate) fn add_complex_dh(path: &Path) {
    use std::fs;
    let source = super::dh_tests::input("hubbard_dh_L16");
    let mut namelist = fs::read_to_string(path).unwrap();
    namelist.push_str("\nDH2 dh2.def\nDH4 dh4.def\nInDH2 indh2.def\nInDH4 indh4.def\n");
    fs::write(path, namelist).unwrap();
    for file in ["dh2.def", "dh4.def"] {
        let map = fs::read_to_string(source.with_file_name(file)).unwrap();
        let map = map.replace("ComplexType          0", "ComplexType          1");
        fs::write(path.with_file_name(file), map).unwrap();
        let params = format!("in{file}");
        let values = fs::read_to_string(source.with_file_name(&params)).unwrap();
        let mut output = String::new();
        for (i, line) in values.lines().enumerate() {
            if i < 5 {
                output.push_str(line);
            } else {
                let (real, _) = line.rsplit_once(' ').unwrap();
                output.push_str(&format!("{real} {}", (i - 4) as f64 / 64.0));
            }
            output.push('\n');
        }
        fs::write(path.with_file_name(params), output).unwrap();
    }
}

pub(crate) fn dh_input(tag: &str) -> std::path::PathBuf {
    let path = super::scope_tests::edited_from(&input("hubbard_complex_L16"), tag, &[]);
    add_complex_dh(&path);
    path
}

/// Combine the three L16 permutations with complex fixed QP weights and
/// nonuniform antiperiodic signs. InOptTrans supplies the imaginary parts
/// that C does not read from the OptTrans definition itself.
pub(crate) fn opttrans_input(tag: &str) -> std::path::PathBuf {
    let source = super::opttrans_tests::input("hubbard_opttrans_L16");
    let table = std::fs::read_to_string(source.with_file_name("opttrans.def")).unwrap();
    let table = table.replace("    2     15     14      1", "    2     15     14     -1");
    super::scope_tests::edited_from(
        &input("hubbard_complex_L16"),
        tag,
        &[
            ("modpara.def", "NMPTrans       2", "NMPTrans       -2"),
            (
                "qptransidx.def",
                "    1     14      9      1",
                "    1     14      9     -1",
            ),
            (
                "namelist.def",
                "",
                "\nOptTrans opttrans.def\nInOptTrans inopttrans.def\n",
            ),
            ("opttrans.def", "", &table),
            (
                "inopttrans.def",
                "",
                "===\nNQPOptTrans 3\n===\n===\n===\n0 0.75 0.125\n1 0.5 -0.25\n2 -0.375 0.875\n",
            ),
        ],
    )
}

/// All nine parameter sections of the L16 RBM fixture with distinct, signed
/// imaginary components and a partial last log-ratio block.
pub(crate) fn rbm_input(tag: &str) -> std::path::PathBuf {
    use std::fs;
    let src = super::rbm_tests::input("hubbard_rbm_L16");
    let mut entries = String::from("\n");
    for line in fs::read_to_string(&src)
        .unwrap()
        .lines()
        .filter(|s| s.contains("RBM"))
    {
        entries.push_str(line);
        entries.push('\n');
    }
    let path = super::scope_tests::edited_from(
        &input("hubbard_complex_L16"),
        tag,
        &[
            ("namelist.def", "", &entries),
            (
                "modpara.def",
                "",
                "\nNneuronCharge 4\nNneuronSpin 4\nNneuronGeneral 2\nNBlockSize_RBMRatio 8\n",
            ),
        ],
    );
    for (i, file) in entries
        .lines()
        .filter_map(|s| s.split_whitespace().nth(1))
        .enumerate()
    {
        let text = fs::read_to_string(src.with_file_name(file)).unwrap();
        let mut out = String::new();
        for (j, line) in text.lines().enumerate() {
            if file.starts_with("in_") && j >= 5 {
                let (real, _) = line.rsplit_once(' ').unwrap();
                let imag =
                    ((3 * i + j) % 11 + 1) as f64 / if (i + j) % 2 == 0 { 128. } else { -128. };
                out.push_str(&format!("{real} {imag}"));
            } else {
                out.push_str(&line.replace("ComplexType          0", "ComplexType          1"));
            }
            out.push('\n');
        }
        fs::write(path.with_file_name(file), out).unwrap();
    }
    path
}

#[test]
fn resident_scope_accepts_all_complex_rbm_sections() {
    let path = rbm_input("complex-rbm-model");
    for m in [
        Model::prepare(&path, &stage_config(1)).unwrap(),
        Model::prepare_physcal(&path, &stage_config(1), None).unwrap(),
    ] {
        assert!(m.complex);
        assert_eq!((m.nrbm, m.nneuron), (76, 10));
        assert_eq!(m.data.modpara.nblock_size_rbm_ratio, 8);
        assert!(m.data.rbm_section_sizes().iter().all(|&n| n > 0));
        let z = complex(&m.parameters[2 * m.nproj..][..2 * m.nrbm]);
        assert!(z.iter().all(|p| p.re != 0. && p.im != 0.));
        assert_eq!(z, m.data.rbm_parameters());
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

/// Interleaved device values as complex numbers.
pub(crate) fn complex(values: &[f64]) -> Vec<Complex64> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|z| Complex64::new(z[0], z[1]))
        .collect()
}

/// CPU C-order complex evaluation of one walker configuration.
pub(crate) struct Evaluation {
    pub counts: Vec<i64>,
    pub ip: Complex64,
    /// `sum_q |QPFullWeight_q Pf_q|`, the scale of the overlap sum.
    pub ip_scale: f64,
    /// Largest Frobenius condition number `|A|_F |A^-1|_F` over QP planes.
    pub kappa: f64,
    pub energy: Complex64,
    /// C SROptO slots `2(1+p)` (d/dRe p_p) and `2(1+p)+1` (d/dIm p_p).
    pub derivatives: Vec<Complex64>,
}

/// The Rust CPU C-order complex model with the given parameters.
pub(crate) struct Cpu {
    pub data: mvmc_core::ExpertModeData,
    pub state: VmcOptimizationState,
    pool: ThreadedPfaPackWorkspace,
    ns: usize,
    ne: usize,
    nq: usize,
    nproj: usize,
    np: usize,
}

impl Cpu {
    pub fn new(model: &Model, parameters: &[f64]) -> Self {
        let mut data = model.data.clone();
        mvmc_core::unpack_parameters(&mut data, &complex(parameters)).unwrap();
        Self::from_data(model, data)
    }

    /// As [`Self::new`], with the imaginary parts of the QP weights dropped
    /// (what Julia GPU does with a complex `ParaQPTrans`, `cuda_state.jl:70`).
    pub fn real_weights(model: &Model, parameters: &[f64]) -> Self {
        let mut data = model.data.clone();
        mvmc_core::unpack_parameters(&mut data, &complex(parameters)).unwrap();
        let weights = data.qp_weights.as_mut().unwrap();
        for w in &mut weights.qp_full_weight {
            w.im = 0.0;
        }
        Self::from_data(model, data)
    }

    fn from_data(model: &Model, mut data: mvmc_core::ExpertModeData) -> Self {
        let (ns, ne, nq, nproj, np) = (model.ns, model.ne, model.nq, model.nproj, model.np);
        let mut state = VmcOptimizationState::zeros(ns, ne, nproj, np, nq, 1, true, false);
        if data.backflow.is_none() {
            state.validate_declared_mode(&data).unwrap();
        }
        mvmc_core::slater_update::update_slater_elm(&mut data, &mut state);
        Self {
            data,
            state,
            pool: ThreadedPfaPackWorkspace::new(2 * ne, 1),
            ns,
            ne,
            nq,
            nproj,
            np,
        }
    }

    pub fn counts(&self, num: &[i64]) -> Vec<i64> {
        let mut counts = vec![0i64; self.nproj];
        make_proj_cnt(&mut counts, num, &self.data);
        counts
    }

    /// C CalculateMAll_fcmp + CalculateIP_fcmp; the tables remain in `state`.
    pub fn factor(&mut self, idx: &[i64]) -> Complex64 {
        let m = &mut self.state.slater_matrix;
        if self.data.backflow.is_some() {
            let cfg: Vec<_> = idx.iter().map(|&r| r as i32).collect();
            let (_, _, num) = arrays(&cfg, self.ns, self.ne);
            mvmc_core::rebuild_backflow(&self.data, &num, m);
        }
        mvmc_core::calc_m_all_complex(
            idx,
            &m.slater_elm,
            &mut m.inv_m,
            &mut m.pf_m,
            0,
            self.nq,
            self.ns,
            self.ne,
            &self.pool,
        )
        .unwrap();
        calculate_ip_complex(&m.pf_m, 0, self.nq, &self.data)
    }

    fn kappa(&self, idx: &[i64]) -> f64 {
        let m = &self.state.slater_matrix;
        let n = idx.len();
        let site = |i: usize| idx[i] as usize + if i >= self.ne { self.ns } else { 0 };
        (0..self.nq)
            .map(|q| {
                let mut a = 0.;
                let mut b = 0.;
                for i in 0..n {
                    for j in 0..n {
                        a += m.slater_elm.get(q, site(i), site(j)).norm_sqr();
                        b += m.inv_m.get(q, i, j).norm_sqr();
                    }
                }
                (a * b).sqrt()
            })
            .fold(0f64, f64::max)
    }

    pub fn evaluate(&mut self, cfg: &[i32]) -> Evaluation {
        let (idx, ele_cfg, num) = arrays(cfg, self.ns, self.ne);
        let counts = self.counts(&num);
        let ip = self.factor(&idx);
        let kappa = self.kappa(&idx);
        let weights = &self.data.qp_weights.as_ref().unwrap().qp_full_weight;
        let ip_scale = (0..self.nq)
            .map(|q| (weights[q] * self.state.slater_matrix.pf_m[q]).norm())
            .sum();
        let energy = calculate_local_energy(
            ip,
            &self.data,
            &mut self.state,
            &idx,
            &ele_cfg,
            &num,
            &counts,
        );
        let mut o = vec![Complex64::new(0., 0.); 2 * (1 + self.np)];
        mvmc_core::observables::set_projection_diff(&mut o, &counts, self.nproj);
        if self.data.backflow.is_some() {
            let (pre, orbitals) = o.split_at_mut(2 * (1 + self.data.slater_offset()));
            mvmc_core::backflow_derivatives(
                &self.data,
                &idx,
                None,
                &num,
                &self.state.slater_matrix,
                ip,
                orbitals,
                &mut pre[2 * (1 + self.nproj)..],
            );
        } else {
            let start = 2 * (1 + self.nproj);
            let end = 2 * (1 + self.data.slater_offset());
            if end > start {
                let rbm = RbmConfig::from(&self.data);
                set_rbm_diff(&mut o[start..end], &make_rbm_cnt(&num, &rbm), &num, &rbm);
            }
            slater_elm_diff(&mut o[end..], ip, &idx, &self.data, &self.state);
        }
        if !self.data.opt_trans.is_empty() {
            let start = 2 * (1 + self.np - self.data.opt_trans.len());
            mvmc_core::observables::opt_trans_diff(
                &mut o[start..],
                ip,
                &self.data,
                &self.state.slater_matrix.pf_m,
            );
        }
        Evaluation {
            counts,
            ip,
            ip_scale,
            kappa,
            energy,
            derivatives: o[2..].to_vec(),
        }
    }
}

/// Host replay of the resident complex tape contract (`interval_complex_hop`):
/// proposal words, exchange threshold and the log-space decision on
/// `2 (LogProjRatio + Re LogRBMRatio + log|ip_new| - log|ip_old|)` with the 1e-100 floor.
pub(crate) struct Replay {
    pub cfg: Vec<i32>,
    pub accepted: Vec<i32>,
    /// Accepted single-particle hops and exchanges, summed over walkers.
    accepted_by_move: [usize; 2],
    /// Smallest |log u - log ratio| over all decisions.
    pub margin: f64,
    /// Decisions that dropping imaginary RBM components would change.
    rbm_flips: usize,
    /// Decisions that dropping the imaginary QP weight parts would change.
    pub flips: usize,
}

pub(crate) fn replay(
    cpu: &mut Cpu,
    plain: &mut Cpu,
    model: &Model,
    initial: &[i32],
    tape: &[u32],
    walkers: usize,
    steps: usize,
) -> Replay {
    let (ns, ne) = (model.ns, model.ne);
    let n = 2 * ne;
    let mut cfg = initial.to_vec();
    let mut accepted = vec![0i32; walkers];
    let mut accepted_by_move = [0; 2];
    let mut margin = f64::INFINITY;
    let mut flips = 0;
    let mut rbm_flips = 0;
    let mut real = model.data.clone();
    if model.nrbm > 0 {
        let mut params = real.rbm_parameters();
        for z in &mut params {
            z.im = 0.;
        }
        real.set_rbm_parameters(params);
    }
    let rbm = RbmConfig::from(&model.data);
    let real_rbm = RbmConfig::from(&real);
    let scale = 4294967296.0;
    let log_abs = |z: Complex64| (z.norm() + 1e-100).ln();
    for w in 0..walkers {
        let e = &mut cfg[w * n..(w + 1) * n];
        let (_, _, mut num) = arrays(e, ns, ne);
        let mut counts = cpu.counts(&num);
        let mut fields = make_rbm_cnt(&num, &rbm);
        let idx = |e: &[i32]| e.iter().map(|&r| r as i64).collect::<Vec<_>>();
        let mut log_old = log_abs(cpu.factor(&idx(e)));
        let mut plain_old = log_abs(plain.factor(&idx(e)));
        for step in 0..steps {
            let t = &tape[5 * (w + walkers * step)..][..5];
            let mi = (t[0] % ne as u32) as usize;
            let spin = (t[1] >> 31) as usize;
            let ri = e[mi + spin * ne] as usize;
            let exchange = (t[3] as f64) / scale < model.exchange;
            let (rj, partner, valid) = if exchange {
                let partner = (t[2] % ne as u32) as usize + (1 - spin) * ne;
                let rj = e[partner] as usize;
                let valid = ri != rj && num[rj + spin * ns] == 0 && num[ri + (1 - spin) * ns] == 0;
                (rj, partner, valid)
            } else {
                // The packet is spent even for a fixed source. Rank word 2
                // among the mobile sites empty for this spin only.
                if model.localspins[ri] != 0 {
                    continue;
                }
                let empty: Vec<usize> = (0..ns)
                    .filter(|&r| model.localspins[r] == 0 && num[r + spin * ns] == 0)
                    .collect();
                let rj = if empty.is_empty() {
                    0
                } else {
                    empty[(t[2] % empty.len() as u32) as usize]
                };
                (rj, usize::MAX, !empty.is_empty())
            };
            if !valid {
                continue;
            }
            let previous = (e.to_vec(), num.clone());
            e[mi + spin * ne] = rj as i32;
            num[ri + spin * ns] = 0;
            num[rj + spin * ns] = 1;
            let mut proposed = vec![0i64; counts.len()];
            if exchange {
                e[partner] = ri as i32;
                num[rj + (1 - spin) * ns] = 0;
                num[ri + (1 - spin) * ns] = 1;
                make_proj_cnt(&mut proposed, &num, &cpu.data);
            } else {
                update_proj_cnt(
                    ri as i64,
                    rj as i64,
                    spin as u8,
                    &mut proposed,
                    &counts,
                    &num,
                    &cpu.data,
                );
            }
            let proj = if exchange && model.nj == model.ncharge {
                0.0
            } else {
                log_proj_ratio(&proposed, &counts, &cpu.data)
            };
            let ip_new = cpu.factor(&idx(e));
            let log_new = log_abs(ip_new);
            let plain_new = log_abs(plain.factor(&idx(e)));
            let mut next = fields.clone();
            let (delta, real_delta) = if model.nrbm > 0 {
                update_rbm_cnt_hopping(&mut next, &fields, ri as i64, rj as i64, spin as u8, &rbm);
                if exchange {
                    let mid = next.clone();
                    update_rbm_cnt_hopping(
                        &mut next,
                        &mid,
                        rj as i64,
                        ri as i64,
                        (1 - spin) as u8,
                        &rbm,
                    );
                }
                let old = make_rbm_cnt(&previous.1, &real_rbm);
                let new = make_rbm_cnt(&num, &real_rbm);
                (
                    log_rbm_ratio(&next, &fields, &rbm).re,
                    log_rbm_ratio(&new, &old, &real_rbm).re,
                )
            } else {
                (0., 0.)
            };
            let ratio = 2.0 * (proj + delta + log_new - log_old);
            let without = 2.0 * (proj + delta + plain_new - plain_old);
            let real_ratio = 2.0 * (proj + real_delta + log_new - log_old);
            let u = (t[4] as f64 / scale).ln();
            if u.is_finite() {
                margin = margin.min((u - ratio).abs());
            }
            let ok = ip_new.re.is_finite() && ip_new.im.is_finite() && ip_new.norm() != 0.0;
            flips += usize::from(ok && (u < ratio) != (u < without));
            rbm_flips += usize::from(ok && (u < ratio) != (u < real_ratio));
            if ok && u < ratio {
                fields = next;
                accepted[w] += 1;
                accepted_by_move[usize::from(exchange)] += 1;
                log_old = log_new;
                plain_old = plain_new;
                counts = proposed;
            } else {
                e.copy_from_slice(&previous.0);
                num = previous.1;
            }
        }
    }
    Replay {
        cfg,
        accepted,
        accepted_by_move,
        margin,
        rbm_flips,
        flips,
    }
}

pub(crate) fn download<T: Copy + Default>(
    exec: &RawExec<'_, '_>,
    buffer: &DeviceBuffer,
    len: usize,
) -> tenferro_tensor::Result<Vec<T>> {
    let mut out = vec![T::default(); len];
    // SAFETY: every caller passes a length within the buffer's allocation.
    unsafe {
        exec.download(&mut out, exec.ptr(buffer)?)?;
    }
    Ok(out)
}

struct Measured {
    counts: Vec<i32>,
    /// SR energy vector `[Re e; -Im e]`.
    energy: Vec<f64>,
    /// Stacked SR rows `[Re O; Im O]`, `2w x 2np`.
    derivatives: Vec<f64>,
    overlaps: Vec<Complex64>,
    terms: Vec<Complex64>,
    aw: Vec<i32>,
}

fn measure(backend: &mut CudaEngine, state: &State) -> Measured {
    with_raw_exec(backend, "complex.measure", |exec| {
        let module = crate::load_module(exec, SOURCE, KERNELS)?;
        state.observe(exec, &module)?;
        let w = state.resident.sampler.geom.walkers;
        let m = &state.model;
        Ok(Measured {
            counts: download(exec, &state.buffers.counts, w * m.nproj)?,
            energy: download(exec, &state.buffers.local_energy, 2 * w)?,
            derivatives: download(exec, &state.buffers.derivatives, 4 * w * m.np)?,
            overlaps: complex(&download::<f64>(exec, &state.buffers.overlaps, 2 * w)?),
            terms: complex(&download::<f64>(
                exec,
                &state.buffers.values,
                w * m.energies.len(),
            )?),
            aw: download(exec, &state.resident.sampler.aw, w)?,
        })
    })
    .map_err(|e| e.to_string())
    .unwrap()
}

/// Per-walker #656 interval budget `16 (aw+1) n eps kappa_F`: the relative
/// error of a Pfaffian ratio from an inverse after `aw` rank-two updates of
/// a plane with Frobenius condition `kappa_F` (docs/NUMERICAL_COMPARISONS.md).
pub(crate) fn budget(aw: i32, n: usize, kappa: f64) -> f64 {
    16.0 * (aw + 1) as f64 * n as f64 * f64::EPSILON * kappa
}

/// A CPU C-order complex evaluation of one walker configuration: the normal
/// complex path ([`Cpu`]) or complex FSZ (`fsz_complex_tests`).
pub(crate) trait ComplexReference {
    fn evaluate(&mut self, cfg: &[i32]) -> Evaluation;
}

impl ComplexReference for Cpu {
    fn evaluate(&mut self, cfg: &[i32]) -> Evaluation {
        Cpu::evaluate(self, cfg)
    }
}

/// Compare one stage with the CPU C-order complex evaluation of the same walkers.
pub(crate) fn assert_stage(
    name: &str,
    stage: &str,
    cpu: &mut impl ComplexReference,
    state: &State,
    backend: &mut CudaEngine,
) {
    let cfg = with_raw_exec(backend, "complex.cfg", |exec| {
        let g = state.resident.sampler.geom;
        download::<i32>(exec, &state.resident.sampler.ele, g.walkers * g.n)
    })
    .map_err(|e| e.to_string())
    .unwrap();
    let g = measure(backend, state);
    let m = &state.model;
    let n = 2 * m.ne;
    let walkers = cfg.len() / n;
    let width = 2 * m.np;
    let terms = m.energies.len() / 2;
    let coefficients = complex(&m.energies);
    let (mut energy_error, mut derivative_error, mut overlap_error) = (0f64, 0f64, 0f64);
    let (mut energy_abs, mut imag_energy, mut kappa_max) = (0f64, 0f64, 0f64);
    for w in 0..walkers {
        let walker = &cfg[w * n..(w + 1) * n];
        let e = cpu.evaluate(walker);
        let gpu: Vec<i64> = g.counts[w * m.nproj..(w + 1) * m.nproj]
            .iter()
            .map(|&c| c as i64)
            .collect();
        assert_eq!(gpu, e.counts, "{name} {stage} walker {w}: counters");
        let re = &g.derivatives[w * width..(w + 1) * width];
        let im = &g.derivatives[(walkers + w) * width..(walkers + w + 1) * width];
        // Projection: C writes the counter into the real slot and 0 into the
        // imaginary one (vmccal.c); exact.
        for p in 0..m.nproj {
            assert_eq!(
                [re[2 * p], im[2 * p], re[2 * p + 1], im[2 * p + 1]],
                [e.counts[p] as f64, 0.0, 0.0, 0.0],
                "{name} {stage} walker {w}: projection derivative {p}"
            );
        }
        let budget = budget(g.aw[w], n, e.kappa);
        kappa_max = kappa_max.max(e.kappa);
        // Overlap: each plane Pfaffian carries the budget, relative to the
        // magnitude sum of the weighted terms.
        let d = (g.overlaps[w] - e.ip).norm();
        let bound = 1e-13 + budget * e.ip_scale;
        assert!(
            d <= bound,
            "{name} {stage} walker {w}: overlap {} vs {}",
            g.overlaps[w],
            e.ip
        );
        overlap_error = overlap_error.max(d / (budget * e.ip_scale / 16.0));
        // Energy: every operator ratio carries the budget (#656), relative
        // to sum_t |c_t v_t| of the GPU terms.
        let v = &g.terms[w * terms..(w + 1) * terms];
        let scale: f64 = (0..terms).map(|t| (coefficients[t] * v[t]).norm()).sum();
        let energy = Complex64::new(g.energy[w], -g.energy[walkers + w]);
        let d = (energy - e.energy).norm();
        let bound = 1e-13 + budget * scale;
        assert!(
            d <= bound,
            "{name} {stage} walker {w}: energy {energy} vs {} (kappa {:e})",
            e.energy,
            e.kappa
        );
        energy_abs = energy_abs.max(d);
        energy_error = energy_error.max(d / (budget * scale / 16.0));
        imag_energy = imag_energy.max(e.energy.im.abs());
        // Slater derivatives: the stacked rows hold O (column 2p) and i O
        // (column 2p+1) exactly; both against C's slot pair within the
        // budget relative to the largest Slater derivative of the walker.
        let largest = e.derivatives[2 * m.nproj..]
            .iter()
            .fold(0f64, |a, x| a.max(x.norm()));
        for p in m.nproj..m.np {
            let o = Complex64::new(re[2 * p], im[2 * p]);
            assert_eq!(
                [re[2 * p + 1], im[2 * p + 1]],
                if m.real_backflow() || (m.data.backflow.is_some() && p == m.nproj) {
                    [0.0, 0.0]
                } else {
                    [-o.im, o.re]
                },
                "{name} {stage} walker {w}: column 2p+1 = i O"
            );
            for (slot, gpu) in [
                (2 * p, o),
                (2 * p + 1, Complex64::new(re[2 * p + 1], im[2 * p + 1])),
            ] {
                let expected = if m.real_backflow() && slot % 2 == 1 {
                    Complex64::default()
                } else {
                    e.derivatives[slot]
                };
                let d = (gpu - expected).norm();
                assert!(
                    d <= 1e-13 + budget * largest,
                    "{name} {stage} walker {w} Slater slot {slot}: {gpu} vs {}",
                    expected
                );
                derivative_error = derivative_error.max(d / (budget * largest / 16.0));
            }
        }
    }
    assert!(
        m.data.backflow.is_some() || imag_energy > 1e-6,
        "{name} {stage}: complex inputs must give complex local energies ({imag_energy:e})"
    );
    println!(
        "{name} {stage}: max kappa_F={kappa_max:.3e}; max |Im e|={imag_energy:.3e}; max abs diff \
         energy={energy_abs:e}; normalized by (aw+1) n eps kappa_F scale: overlap={overlap_error:.3} \
         energy={energy_error:.3} Slater derivative={derivative_error:.3} (bound 16)"
    );
}

/// C's complex SR system (stcopt.c, stcopt_dposv.c) rebuilt on the host from
/// the device's stacked rows through C's SROptO layout: slots
/// `O_{2k} + i O_{2k}'` with `S_ij = Re<conj(O_i) O_j> - Re<O_i> Re<O_j>` and
/// `g_i = -2 dt (Re<e O_i> - Re<e> Re<O_i>)` in complex arithmetic, the
/// resident diagonal cut and flags (`opt_system`), and the normalized
/// backward error of the device solution.
pub(crate) fn complex_sr_backward_error(
    model: &Model,
    derivatives: &[f64],
    energy: &[f64],
    update: &[f64],
) -> f64 {
    weighted_complex_sr_backward_error(model, derivatives, energy, update, None)
}

pub(crate) fn weighted_complex_sr_backward_error(
    model: &Model,
    derivatives: &[f64],
    energy: &[f64],
    update: &[f64],
    weights: Option<&[f64]>,
) -> f64 {
    let np = 2 * model.np;
    let w = energy.len() / 2;
    let o: Vec<Vec<Complex64>> = (0..w)
        .map(|b| {
            (0..np)
                .map(|i| Complex64::new(derivatives[b * np + i], derivatives[(w + b) * np + i]))
                .collect()
        })
        .collect();
    let e: Vec<Complex64> = (0..w)
        .map(|b| Complex64::new(energy[b], -energy[w + b]))
        .collect();
    let wf = weights.map_or(w as f64, |weights| weights.iter().sum());
    let weight = |i| weights.map_or(1.0, |weights| weights[i]);
    let mean: Vec<Complex64> = (0..np)
        .map(|i| {
            o.iter()
                .enumerate()
                .map(|(w, x)| weight(w) * x[i])
                .sum::<Complex64>()
                / wf
        })
        .collect();
    let s = |i: usize, j: usize| {
        o.iter()
            .enumerate()
            .map(|(w, x)| weight(w) * x[i].conj() * x[j])
            .sum::<Complex64>()
            .re
            / wf
            - mean[i].re * mean[j].re
    };
    let variance: Vec<f64> = (0..np).map(|i| s(i, i)).collect();
    let mp = &model.data.modpara;
    let cutoff = variance.iter().map(|v| v.abs()).fold(0f64, f64::max) * mp.dsr_opt_red_cut;
    let active: Vec<bool> = (0..np)
        .map(|i| model.flags[i] != 0 && variance[i] > cutoff)
        .collect();
    let mean_e = e
        .iter()
        .enumerate()
        .map(|(w, x)| weight(w) * x)
        .sum::<Complex64>()
        / wf;
    let (mut residual, mut norm_a, mut norm_b) = (0f64, 0f64, 0f64);
    for row in 0..np {
        let rhs = if active[row] {
            let he = o
                .iter()
                .zip(&e)
                .enumerate()
                .map(|(w, (x, y))| weight(w) * y * x[row])
                .sum::<Complex64>()
                / wf;
            -2. * mp.dsr_opt_step_dt * (he.re - mean_e.re * mean[row].re)
        } else {
            0.
        };
        let (mut value, mut row_norm) = (0., 0.);
        for col in 0..np {
            let a = if active[row] && active[col] {
                s(row, col)
                    * if row == col {
                        1. + mp.dsr_opt_sta_del
                    } else {
                        1.
                    }
            } else if row == col {
                1.
            } else {
                0.
            };
            value += a * update[col];
            row_norm += a.abs();
        }
        residual = residual.max((value - rhs).abs());
        norm_a = norm_a.max(row_norm);
        norm_b = norm_b.max(rhs.abs());
    }
    residual / (norm_a * update.iter().map(|v| v.abs()).fold(0f64, f64::max) + norm_b)
}

fn stage_config(steps: usize) -> OptConfig {
    OptConfig {
        nsteps: 1,
        walkers: Some(8),
        warmup: Some(0),
        interval: Some(steps),
        seed: Some(79),
        initial_def: InitialDef::None,
        ..Default::default()
    }
}

fn assert_opt_stages(name: &str, steps_per_site: usize) {
    assert_opt_stages_input(name, &input(name), steps_per_site);
}

/// Compare both lanes with fresh CPU fields. Additions and integer scales
/// act on each component independently, so the real field bound applies.
fn assert_rbm_fields(
    backend: &mut CudaEngine,
    state: &State,
    cpu: &Cpu,
    cfg: &[i32],
    updates: &[usize],
) {
    use super::rbm_tests::{assert_theta_close, device_theta, nphys};
    let m = &state.model;
    if m.nneuron == 0 {
        return;
    }
    let weights = cpu.data.rbm_parameters();
    let gpu = complex(&device_theta(backend, state));
    let mut fresh = Vec::new();
    for walker in cfg.chunks_exact(2 * m.ne) {
        let (_, _, num) = arrays(walker, m.ns, m.ne);
        let cnt = make_rbm_cnt(&num, &RbmConfig::from(&cpu.data));
        fresh.extend_from_slice(&cnt[nphys(m)..]);
    }
    assert!(fresh.iter().any(|z| z.im.abs() > 1e-4));
    for lane in ["re", "im"] {
        let component = |v: &[Complex64]| {
            v.iter()
                .map(|z| if lane == "re" { z.re } else { z.im })
                .collect::<Vec<_>>()
        };
        assert_theta_close(
            lane,
            m,
            &component(&weights),
            &component(&gpu),
            &component(&fresh),
            updates,
        );
    }
}

fn assert_opt_stages_input(name: &str, path: &Path, steps_per_site: usize) {
    let probe = Model::prepare(path, &stage_config(1)).unwrap();
    let steps = steps_per_site * probe.ns;
    let config = stage_config(steps);
    let model = Model::prepare(path, &config).unwrap();
    assert!(model.complex);
    let local = model.localspins.contains(&1);
    if !local {
        assert!(model.weights.iter().skip(1).step_by(2).any(|&x| x != 0.0));
    }
    let walkers = 8;
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let backend: &mut CudaEngine = &mut backend;
    let mut cpu = Cpu::new(&model, &model.parameters);
    let mut plain = Cpu::real_weights(&model, &model.parameters);
    let mut state = State::prepare(backend, model, &config).unwrap();
    state.initialize(backend).unwrap();
    let initial = state.resident.snapshot(backend).unwrap().ele;
    assert_stage(name, "initial", &mut cpu, &state, backend);
    assert_rbm_fields(backend, &state, &cpu, &initial, &vec![0; walkers]);
    let tape = tape(walkers, steps);
    state.resident.advance_with_tape(backend, &tape).unwrap();
    let last = state.resident.snapshot(backend).unwrap();
    let accepted = state.resident.accepted(backend).unwrap();
    let host = replay(
        &mut cpu,
        &mut plain,
        &state.model,
        &initial,
        &tape,
        walkers,
        steps,
    );
    assert_eq!(last.ele, host.cfg, "{name}: supplied-tape configurations");
    assert_eq!(accepted, host.accepted, "{name}: acceptance counts");
    assert!(accepted.iter().any(|&a| a > 0));
    if local {
        let [hops, exchanges] = host.accepted_by_move;
        assert!(exchanges > 0);
        assert_eq!(hops > 0, state.model.localspins.contains(&0));
        super::localspin_tests::assert_local_spins(&state.model, &initial);
        super::localspin_tests::assert_local_spins(&state.model, &last.ele);
    } else {
        assert!(
            host.flips > 0,
            "{name}: the complex QP weights changed no decision"
        );
    }
    println!(
        "{name}: {steps} proposals x {walkers} walkers, accepted {accepted:?}, {} decisions \
         changed by Im QPFullWeight, smallest decision margin {:e}",
        host.flips, host.margin
    );
    assert_stage(name, "final", &mut cpu, &state, backend);
    assert_rbm_fields(
        backend,
        &state,
        &cpu,
        &last.ele,
        &super::rbm_tests::accepted_moves(&accepted),
    );
    // One SR update plus the gauge, against C's complex system and the
    // C-order complex sync; then the rebuilt state against a CPU model with
    // the new parameters.
    let (before, update, after, energy, derivatives) =
        with_raw_exec(backend, "complex.update", |exec| {
            let module = crate::load_module(exec, SOURCE, KERNELS)?;
            let m = &state.model;
            let w = state.resident.sampler.geom.walkers;
            state.observe(exec, &module)?;
            let before = download::<f64>(exec, &state.buffers.parameters, 2 * m.np)?;
            let energy = download::<f64>(exec, &state.buffers.local_energy, 2 * w)?;
            let derivatives = download::<f64>(exec, &state.buffers.derivatives, 4 * w * m.np)?;
            state.update(exec, &module, 0)?;
            Ok((
                before,
                download(exec, &state.buffers.rhs, 2 * m.np)?,
                download(exec, &state.buffers.parameters, 2 * m.np)?,
                energy,
                derivatives,
            ))
        })
        .unwrap();
    state.resident.check_status(backend).unwrap();
    let m = &state.model;
    let relative = complex_sr_backward_error(m, &derivatives, &energy, &update);
    assert!(relative < 1e-11, "{name}: SR backward error {relative:e}");
    // A correct final recount alone cannot prove that the sampler used each
    // DH ratio. Replay with one block removed at a time on the very same tape.
    let start2 = m.ng + m.nj;
    let start4 = start2 + 6 * m.n2;
    for (label, block) in [("DH2", start2..start4), ("DH4", start4..m.nproj)] {
        if block.is_empty() {
            continue;
        }
        assert!(
            block.clone().any(|p| update[2 * p] != 0.),
            "no {label} update"
        );
        assert!(block.clone().all(|p| update[2 * p + 1] == 0.));
        let mut params = m.parameters.clone();
        params[2 * block.start..2 * block.end].fill(0.);
        let mut disabled = Cpu::new(m, &params);
        let other = replay(
            &mut disabled,
            &mut plain,
            m,
            &initial,
            &tape,
            walkers,
            steps,
        );
        assert_ne!(other.cfg, host.cfg, "{label} did not affect the trajectory");
    }
    if m.nrbm > 0 {
        assert!(host.accepted_by_move.iter().all(|&n| n > 0));
        assert!(
            host.rbm_flips > 0,
            "imaginary RBM coefficients never affected acceptance"
        );
        println!(
            "{name}: {} decisions changed by imaginary RBM terms",
            host.rbm_flips
        );
        let mut start = m.nproj;
        for size in m.data.rbm_section_sizes() {
            if start >= m.nproj + super::rbm_tests::nphys(m) {
                assert!(
                    (start..start + size).any(|p| update[2 * p + 1] != 0.),
                    "no imaginary RBM update at {start}"
                );
            }
            start += size;
        }
    }
    let opt_start = m.np - m.nopt;
    if m.nopt > 0 {
        // C sets only the real OptTrans flags. Both derivative columns
        // above must nevertheless be present, including the frozen one.
        assert!((opt_start..m.np).any(|p| update[2 * p] != 0.0));
        assert!((opt_start..m.np).all(|p| update[2 * p + 1] == 0.0));
    }
    assert!(
        (m.data.slater_offset()..opt_start).any(|p| update[2 * p + 1] != 0.0),
        "{name}: SR moved no imaginary Slater component"
    );
    let pre: Vec<Complex64> = complex(&before)
        .iter()
        .zip(complex(&update))
        .map(|(p, u)| p + u)
        .collect();
    let mut data = m.data.clone();
    mvmc_core::unpack_parameters(&mut data, &pre).unwrap();
    mvmc_core::sync::sync_modified_parameter_local(&mut data, true);
    let expected: Vec<f64> = mvmc_core::pack_parameters(&data)
        .unwrap()
        .iter()
        .flat_map(|p| [p.re, p.im])
        .collect();
    // Same IEEE operations as the C-order sync, except CUDA's hypot for C's
    // cabs (at most one ulp), which moves the Slater ratio by <= 2 eps.
    let (ratio, diff) = super::dh_tests::worst(&after, &expected, 1e-15, 4.0 * f64::EPSILON);
    assert!(ratio <= 1.0, "{name}: gauge ratio {ratio:e}");
    println!("{name}: SR backward error={relative:e}; gauge max abs diff={diff:e}");
    let mut updated = Cpu::new(&state.model, &after);
    if m.nopt > 0 {
        let weights = with_raw_exec(backend, "complex.opttrans", |exec| {
            download::<f64>(exec, &state.resident.sampler.weights, 2 * m.nq)
        })
        .unwrap();
        let expected = &updated.data.qp_weights.as_ref().unwrap().qp_full_weight;
        assert_eq!(expected.len(), m.nq);
        for (q, (&got, &want)) in complex(&weights).iter().zip(expected).enumerate() {
            // A single complex product of the refreshed coefficients and
            // fixed weights, with two products and one sum per component.
            assert!(
                (got - want).norm() <= 4. * f64::EPSILON * want.norm(),
                "{name}: plane {q} after SR: {got} vs {want}"
            );
        }
    }
    assert_stage(name, "after SR", &mut updated, &state, backend);
    assert_rbm_fields(backend, &state, &updated, &last.ele, &vec![0; walkers]);
}

#[test]
#[ignore = "requires CUDA; complex L16 doped chain with exchanges against the CPU C-order path"]
fn resident_opt_complex_l16_matches_cpu_c_order() {
    assert_opt_stages("hubbard_complex_L16", 8);
}

#[test]
#[ignore = "requires CUDA for complex RBM sampling, observables, SR and field refresh"]
fn resident_opt_complex_rbm_matches_cpu_c_order() {
    let path = rbm_input("complex-rbm-opt");
    assert_opt_stages_input("complex-rbm-L16", &path, 8);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex signed OptTrans derivatives and weight refresh"]
fn resident_opt_complex_opttrans_matches_cpu_c_order() {
    let path = opttrans_input("complex-opttrans-opt");
    let model = Model::prepare(&path, &stage_config(1)).unwrap();
    assert_eq!((model.nopt, model.nq), (3, 48));
    assert!(model.data.opt_trans.iter().all(|z| z.im != 0.));
    assert!(model.data.qp_opt_trans_sgn[2].contains(&-1));
    assert!(model.data.qp_trans_entries[1].site_sign.contains(&-1));
    assert!(complex(&model.fix).iter().any(|z| z.im != 0.));
    assert_opt_stages_input("complex-opttrans-L16", &path, 8);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex DH2 and DH4 against the CPU C-order path"]
fn resident_opt_complex_dh_matches_cpu_c_order() {
    let path = dh_input("complex-dh-opt");
    let m = Model::prepare(&path, &stage_config(1)).unwrap();
    assert_eq!((m.n2, m.n4), (2, 1));
    assert!(m.shift_dh2 && m.shift_dh4);
    assert!((m.ng + m.nj..m.nproj).all(|p| m.parameters[2 * p + 1] != 0.));
    assert_opt_stages_input("complex-dh-L16", &path, 8);
    check_invalid_planes("complex-dh-L16", &path);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA for complex local spins, mixed moves and direct SR"]
fn resident_opt_complex_local_spins_match_cpu_c_order() {
    for name in ["KondoChain_cmp", "HeisenbergChain_cmp"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/stdface")
            .join(name)
            .join("expected/namelist.def");
        assert_opt_stages_input(name, &path, 8);
    }
}

#[test]
#[ignore = "requires CUDA; complex L128 chain against the CPU C-order path"]
fn resident_opt_complex_l128_matches_cpu_c_order() {
    assert_opt_stages("hubbard_complex_L128", 1);
}

#[test]
#[ignore = "requires CUDA; partial QP warp groups against supplied-tape CPU replay"]
fn resident_opt_complex_partial_warp_groups_match_cpu() {
    let name = "hubbard_complex_L128";
    let source = input(name);
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("mvmc733-{}-{unique}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    for entry in std::fs::read_dir(source.parent().unwrap()).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
    }
    let modpara = dir.join("modpara.def");
    let text = std::fs::read_to_string(&modpara).unwrap();
    let text = text
        .lines()
        .map(|line| {
            if line.split_whitespace().next() == Some("NSPGaussLeg") {
                "NSPGaussLeg 5"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(modpara, text).unwrap();
    let path = dir.join("namelist.def");
    let model = Model::prepare(&path, &stage_config(1)).unwrap();
    assert_eq!(model.nq, 10); // Two QPs remain in the final four-warp batch.
    assert_opt_stages_input("L128 partial warp groups", &path, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

/// #573 per-plane recovery on the complex path. Marking one plane of every
/// walker invalid routes the energies through `opt_energy_fallback_c` (full
/// complex Pfaffians of every moved configuration) and the derivatives
/// through `opt_cofactors_c` (exact complex minors); both must still match
/// the CPU C-order evaluation. Sampling then scores every proposal with full
/// Pfaffians and refactors on accept (`rc_refactor_walker`), and the
/// supplied-tape trajectory must still equal the host replay exactly.
#[test]
#[ignore = "requires CUDA; complex invalid-plane fallbacks against the CPU C-order path"]
fn resident_opt_complex_invalid_plane_fallbacks_match_cpu() {
    let name = "hubbard_complex_L16";
    check_invalid_planes(name, &input(name));
}

fn check_invalid_planes(name: &str, path: &Path) {
    let probe = Model::prepare(path, &stage_config(1)).unwrap();
    let steps = 4 * probe.ns;
    let config = stage_config(steps);
    let model = Model::prepare(path, &config).unwrap();
    let walkers = 8;
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let backend: &mut CudaEngine = &mut backend;
    let mut cpu = Cpu::new(&model, &model.parameters);
    let mut plain = Cpu::real_weights(&model, &model.parameters);
    let mut state = State::prepare(backend, model, &config).unwrap();
    state.initialize(backend).unwrap();
    let nq = state.model.nq;
    let mut valid = vec![1i32; walkers * nq];
    for w in 0..walkers {
        valid[w * nq + (3 * w) % nq] = 0;
    }
    with_raw_exec(backend, "complex.invalidate", |exec| unsafe {
        exec.upload(exec.ptr(&state.resident.valid)?, &valid)
    })
    .unwrap();
    let initial = state.resident.snapshot(backend).unwrap().ele;
    assert_stage(name, "invalid planes", &mut cpu, &state, backend);
    let tape = tape(walkers, steps);
    state.resident.advance_with_tape(backend, &tape).unwrap();
    let last = state.resident.snapshot(backend).unwrap();
    let accepted = state.resident.accepted(backend).unwrap();
    let host = replay(
        &mut cpu,
        &mut plain,
        &state.model,
        &initial,
        &tape,
        walkers,
        steps,
    );
    assert_eq!(last.ele, host.cfg, "{name}: full-Pfaffian configurations");
    assert_eq!(accepted, host.accepted, "{name}: full-Pfaffian acceptance");
    assert!(accepted.iter().all(|&a| a > 0), "every walker refactored");
    let restored = with_raw_exec(backend, "complex.valid", |exec| {
        download::<i32>(exec, &state.resident.valid, walkers * nq)
    })
    .unwrap();
    assert!(
        restored.iter().all(|&v| v == 1),
        "the refactor restores validity"
    );
    assert_stage(name, "after refactor", &mut cpu, &state, backend);
}

/// Complete 20-step Opt runs repeat exactly within one implementation, after
/// an intervening differently seeded run, with zero explicit transfers and one
/// stream synchronization for the whole warmup/optimization series.
#[test]
#[ignore = "requires CUDA; 20-step complex repeatability, transfers and timing"]
fn resident_opt_complex_repeats_twenty_steps() {
    let dh = dh_input("complex-dh-repeat");
    let opt = opttrans_input("complex-opttrans-repeat");
    let rbm = rbm_input("complex-rbm-repeat");
    let hubbard = ["hubbard_complex_L16", "hubbard_complex_L128"];
    for (name, path) in [
        ("complex-rbm-L16", rbm.clone()),
        ("complex-opttrans-L16", opt.clone()),
        ("complex-dh-L16", dh.clone()),
    ]
    .into_iter()
    .chain(hubbard.map(|name| (name, input(name))))
    {
        let walkers = 64;
        let config = OptConfig {
            nsteps: 20,
            walkers: Some(walkers),
            warmup: Some(128),
            interval: Some(128),
            seed: Some(79),
            initial_def: InitialDef::None,
            ..Default::default()
        };
        let start = std::time::Instant::now();
        let first = run_gpu_para_opt_from_namelist(&path, config.clone()).unwrap();
        let first_seconds = start.elapsed().as_secs_f64();
        run_gpu_para_opt_from_namelist(
            &path,
            OptConfig {
                nsteps: 1,
                walkers: Some(8),
                warmup: Some(0),
                interval: Some(16),
                seed: Some(23),
                ..config.clone()
            },
        )
        .unwrap();
        let start = std::time::Instant::now();
        let second = run_gpu_para_opt_from_namelist(&path, config.clone()).unwrap();
        let second_seconds = start.elapsed().as_secs_f64();
        // Same implementation, inputs and seed: bitwise repeatability is the
        // contract, so the bounds are only formatting slack.
        close("energies", &first.energies, &second.energies, 1e-12, 1e-12);
        close(
            "parameters",
            &first.parameters,
            &second.parameters,
            1e-12,
            1e-12,
        );
        close(
            "imaginary parameters",
            &first.parameters_imag,
            &second.parameters_imag,
            1e-12,
            1e-12,
        );
        assert!(first.parameters_imag.iter().any(|&x| x != 0.0));
        let (traffic, run_seconds) = with_runtime(0, |backend| {
            let model = Model::prepare(&path, &config)?;
            let mut state = State::prepare(backend, model, &config)?;
            state.initialize(backend)?;
            let before = raw_exec_counters();
            let start = std::time::Instant::now();
            state.run(backend)?;
            let seconds = start.elapsed().as_secs_f64();
            let traffic = raw_exec_counters() - before;
            let result = state.result(backend)?;
            close(
                "resident run",
                &result.energies,
                &first.energies,
                1e-12,
                1e-12,
            );
            Ok((traffic, seconds))
        })
        .unwrap();
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (0, 0, 1),
            "{name}: sampling/optimization must stay resident"
        );
        println!(
            "{name}: walkers={walkers} e2e first={first_seconds:.3}s warm={second_seconds:.3}s \
             run={run_seconds:.3}s traffic={traffic:?} energies[0,19]=({:.6},{:.6})",
            first.energies[0], first.energies[19]
        );
    }
    std::fs::remove_dir_all(dh.parent().unwrap()).unwrap();
    std::fs::remove_dir_all(opt.parent().unwrap()).unwrap();
    std::fs::remove_dir_all(rbm.parent().unwrap()).unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn spinjastrow_matches_cpu_with_supplied_tape() {
    let name = "hubbard_complex_L16";
    crate::opt::scope_tests::with_spinjastrow(&input(name), |path| {
        assert_opt_stages_input(name, path, 8);
    });
}
