//! Device-resident interval sampler runner (issue #547).
//!
//! Drives the raw CUDA `k_interval_hop` kernel through the vendored
//! [`tenferro_ext::raw_exec`] helper: one `with_raw_exec` scope compiles (once) and launches
//! the kernel on tenferro's captured stream against resident [`DeviceBuffer`]s, so a whole
//! interval round runs on the device with a single host synchronization.
//!
//! One CUDA block per walker. Each walker advances from its own `hop_off[w]` until it reaches
//! `total_hops` or its accepted-move window passes `nsite`; the host then batches every walker
//! that requested a rebuild into one device `interval_assemble` + `pfinv_f64` + `interval_commit`
//! launch ([`IntervalSampler::rebuild`]) and relaunches. The recomputation stays on the device,
//! which is what makes walker batching pay: a single block is latency-bound.
//!
//! The kernel's proposal/acceptance contract is in `interval_kernels.cu`. This legacy
//! host-driven entry represents only the real, non-FSZ, ordinary-hopping mode without
//! local spins; local spins and exchanges exist on the resident entry
//! ([`ResidentInterval`]).

use tenferro_ext::raw_exec::{with_raw_exec, Arg, DeviceBuffer};
use tenferro_tensor::Engine;

#[cfg(test)]
mod prepare_tests;
pub(crate) mod resident;
pub use resident::{ResidentFailure, ResidentInterval};

/// The NVRTC module: the batched Pfaffian (`pfinv_f64`), the interval kernel and the rebuild
/// helpers, compiled once per process/thread.
pub const INTERVAL_MODULE: &str = concat!(
    include_str!("resident_guide.cuh"),
    "\n",
    include_str!("resident_status.cuh"),
    "\n",
    include_str!("fmad_probe.cuh"),
    "\n",
    include_str!("pfaffian_panel.cuh"),
    "\n",
    include_str!("resident_dense.cuh"),
    "\n",
    include_str!("resident_dh.cuh"),
    "\n",
    include_str!("resident_rbm.cuh"),
    "\n",
    include_str!("resident_complex.cuh"),
    "\n",
    include_str!("resident_rbm_complex.cuh"),
    "\n",
    include_str!("resident_backflow.cuh"),
    "\n",
    include_str!("pfaffian_inverse_panel.cuh"),
    "\n",
    include_str!("pfaffian_batched.cu"),
    "\n",
    include_str!("interval_delayed.cu"),
    "\n",
    include_str!("resident_repair.cuh"),
    "\n",
    include_str!("split_planes.cuh"),
    "\n",
    include_str!("interval_kernels.cu"),
    "\n",
    include_str!("interval_rebuild.cu"),
    "\n",
    include_str!("interval_resident.cu"),
    "\n",
    include_str!("interval_paired.cu"),
    "\n",
    include_str!("interval_complex.cu"),
);

/// Kernels loaded from [`INTERVAL_MODULE`].
pub const INTERVAL_KERNELS: &[&str] = &[
    "k_interval_hop",
    "interval_assemble",
    "interval_commit",
    "pfinv_f64",
    "interval_resident_hop",
    "interval_resident_split_hop",
    "interval_resident_factor",
    "interval_resident_commit",
    "interval_paired_factor",
    "interval_paired_fallback",
    "interval_resident_complete",
    "interval_complex_hop",
    "interval_complex_hop_warp",
    "interval_complex_split_hop",
    "interval_complex_split_hop_warp",
    "interval_complex_factor",
    "interval_complex_commit",
    "fmad_probe",
];

/// Geometry shared by every interval call of one series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntervalGeometry {
    /// Independent walkers (CUDA blocks).
    pub walkers: usize,
    /// Pfaffian matrix side (`2 * ne`).
    pub n: usize,
    /// Electrons per spin.
    pub ne: usize,
    /// Lattice sites.
    pub nsite: usize,
    /// QP planes.
    pub nqp: usize,
    /// Gutzwiller parameter count (leading projection block).
    pub ngutz: usize,
    /// Total projection parameter count.
    pub nproj: usize,
}

impl IntervalGeometry {
    /// `2 * nsite`.
    pub fn n2(&self) -> usize {
        2 * self.nsite
    }

    /// Dynamic shared-memory bytes of one interval block.
    pub fn shared_bytes(&self) -> u32 {
        let rs = ((self.n + 1) & !1) * 4;
        // Ratio scratch is reused by the update after the acceptance barrier.
        // Exchanges use four vectors plus one scalar per QP group (#739).
        let scratch = (self.block() as usize / 32)
            .min(self.nqp)
            .max(4 * self.qp_groups())
            * self.n;
        let doubles = (self.nqp + 1 + scratch + self.qp_groups()) * 8;
        (rs + doubles + 12 * 4) as u32
    }

    /// Independent QP updates per block, each using a whole number of warps.
    /// Tile the scratch to stay within CUDA's default 48 KiB shared-memory limit.
    pub fn qp_groups(&self) -> usize {
        let fixed = ((self.n + 1) & !1) * 4 + (self.nqp + 1) * 8 + 8 * 4;
        let mut groups = 1;
        while groups * 2 <= self.nqp
            && groups * 2 <= self.block() as usize / 32
            && fixed + 4 * groups * 2 * self.n * 8 <= 48 * 1024
        {
            groups *= 2;
        }
        groups
    }

    /// Threads per block, covering rows and allowing a warp per QP, `[32, 256]`.
    pub fn block(&self) -> u32 {
        self.n
            .max(self.nqp.saturating_mul(32))
            .clamp(32, 256)
            .next_power_of_two() as u32
    }
}

/// Host state uploaded by [`IntervalSampler::prepare`].
pub struct IntervalHost<'a> {
    /// Column-major configuration `[n, walkers]` (site index per electron slot).
    pub ele: &'a [i32],
    /// Column-major mVMC inverse `[n, n, nqp, walkers]` (`invM = -X^-1`).
    pub inv: &'a [f64],
    /// Pfaffians `[nqp, walkers]`.
    pub pf: &'a [f64],
    /// Column-major Slater table `[n2, n2, nqp]` (row, column, QP).
    pub slater: &'a [f64],
    /// QP weights `[nqp]`.
    pub weights: &'a [f64],
    /// Gutzwiller parameter index per site `[nsite]` (`-1` = none).
    pub gutz: &'a [i32],
    /// Jastrow parameter index at `a + nsite*b` for `a <= b` (`-1` = none).
    pub jast: &'a [i32],
    /// Projection parameter values `[nproj]`.
    pub params: &'a [f64],
}

/// Host-visible results with one contiguous column per walker. The inverse remains resident.
pub struct IntervalResults {
    /// Electron sites `[n, walkers]`.
    pub ele: Vec<i32>,
    /// Pfaffians `[nqp, walkers]` (interleaved re, im pairs for complex tables).
    pub pf: Vec<f64>,
    /// Accepted moves since each walker's last rebuild.
    pub aw: Vec<i32>,
    /// Cached logarithm of the absolute overlap, per walker.
    pub logip: Vec<f64>,
}

/// Resident device state of one interval series.
pub struct IntervalSampler {
    pub(crate) geom: IntervalGeometry,
    /// Complex normal-orbital tables (#678): `inv`, `pf`, `slater`, `weights`
    /// and the factorization scratch hold interleaved (re, im) FP64 pairs.
    pub(crate) complex: bool,
    pub(crate) total_hops: usize,
    pub(crate) exchange_fraction: f64,
    pub(crate) ele: DeviceBuffer,
    pub(crate) occ: DeviceBuffer,
    pub(crate) inv: DeviceBuffer,
    pub(crate) pf: DeviceBuffer,
    pub(crate) aw: DeviceBuffer,
    pub(crate) logip: DeviceBuffer,
    pub(crate) slater: DeviceBuffer,
    pub(crate) weights: DeviceBuffer,
    pub(crate) gutz: DeviceBuffer,
    pub(crate) jast: DeviceBuffer,
    pub(crate) params: DeviceBuffer,
    pub(crate) tape: DeviceBuffer,
    pub(crate) hop_off: DeviceBuffer,
    pub(crate) hops_done: DeviceBuffer,
    pub(crate) rebuild: DeviceBuffer,
    pub(crate) accepts: DeviceBuffer,
    // Rebuild scratch (sized for all walkers).
    pub(crate) rec_walker: DeviceBuffer,
    pub(crate) planes: DeviceBuffer,
    pub(crate) pfinv_w: DeviceBuffer,
    pub(crate) pfinv_out: DeviceBuffer,
    pub(crate) pfinv_pf: DeviceBuffer,
    pub(crate) pfinv_st: DeviceBuffer,
}

fn f64_log_ip(pf: &[f64], weights: &[f64]) -> f64 {
    let mut ip = 0.0f64;
    for (w, p) in weights.iter().zip(pf) {
        ip += w * p;
    }
    (ip.abs() + 1e-100).ln()
}

fn rebuild_indices(walkers: &[usize], capacity: usize) -> Result<Vec<i32>, String> {
    if walkers.len() > capacity {
        return Err("interval rebuild exceeds walker capacity".into());
    }
    let mut indices = Vec::with_capacity(walkers.len());
    for &w in walkers {
        if w >= capacity || w > i32::MAX as usize {
            return Err(format!("interval rebuild walker {w} is out of range"));
        }
        indices.push(w as i32);
    }
    // One commit block writes each walker. The usual increasing list needs
    // no extra allocation. Keep other valid lists in the caller's order.
    if !indices.is_sorted_by(|a, b| a < b) {
        let mut seen = std::collections::HashSet::with_capacity(indices.len());
        if indices.iter().any(|&w| !seen.insert(w)) {
            return Err("duplicate walker in interval rebuild".into());
        }
    }
    Ok(indices)
}

fn occupancy(ele: &[i32], geom: &IntervalGeometry) -> Vec<i32> {
    let mut occ = vec![0i32; geom.walkers * 2 * geom.nsite];
    for w in 0..geom.walkers {
        for spin in 0..2usize {
            for j in 0..geom.ne {
                let site = ele[w * geom.n + j + spin * geom.ne] as usize;
                occ[w * 2 * geom.nsite + site + spin * geom.nsite] = 1;
            }
        }
    }
    occ
}

/// Occupancy (`ele_num`, `[site] up then [site] down`) of one walker's configuration.
fn walker_occupancy(ele: &[i32], geom: &IntervalGeometry) -> Vec<i32> {
    let mut occ = vec![0i32; 2 * geom.nsite];
    for spin in 0..2usize {
        for j in 0..geom.ne {
            let site = ele[j + spin * geom.ne] as usize;
            occ[site + spin * geom.nsite] = 1;
        }
    }
    occ
}

impl IntervalSampler {
    /// Allocate the resident buffers and upload `host`. `total_hops` is the tape length in hops
    /// per walker (uploaded with [`Self::upload_tape`]); `exchange_fraction` is the Julia GPU
    /// exchange threshold (0 for the hopping-only `NExUpdatePath == 0` inputs; a nonzero value is
    /// rejected here because this legacy host-driven entry does not drive the resident exchange
    /// path).
    pub fn prepare<B: Engine + ?Sized>(
        backend: &mut B,
        geom: IntervalGeometry,
        host: &IntervalHost<'_>,
        total_hops: usize,
        exchange_fraction: f64,
    ) -> Result<Self, String> {
        Self::prepare_buffers(
            backend,
            geom,
            host,
            total_hops,
            exchange_fraction,
            true,
            false,
        )
    }

    /// Allocate an initial configuration whose tables will be factored on the device.
    /// `complex` selects interleaved complex tables (`host.slater` and
    /// `host.weights` then hold (re, im) pairs).
    pub(crate) fn prepare_for_rebuild<B: Engine + ?Sized>(
        backend: &mut B,
        geom: IntervalGeometry,
        host: &IntervalHost<'_>,
        total_hops: usize,
        complex: bool,
    ) -> Result<Self, String> {
        Self::prepare_buffers(backend, geom, host, total_hops, 0.0, false, complex)
    }

    fn prepare_buffers<B: Engine + ?Sized>(
        backend: &mut B,
        geom: IntervalGeometry,
        host: &IntervalHost<'_>,
        total_hops: usize,
        exchange_fraction: f64,
        upload_tables: bool,
        complex: bool,
    ) -> Result<Self, String> {
        if exchange_fraction != 0.0 {
            return Err(
                "interval sampler supports only exchange_fraction == 0 (NExUpdatePath == 0)"
                    .to_string(),
            );
        }
        if complex && upload_tables {
            return Err("complex interval tables are factored on the device".into());
        }
        let (w, n, nsite, nqp) = (geom.walkers, geom.n, geom.nsite, geom.nqp);
        // FP64 values per table scalar.
        let lanes = 1 + usize::from(complex);
        let n2 = geom.n2();
        let nplanes = w * nqp;
        let occ_host = occupancy(host.ele, &geom);
        with_raw_exec(backend, "mvmc.interval.prepare", |exec| {
            // Both RawExec allocation helpers use tenferro 0.15 alloc_output,
            // which zero-fills on this stream even when reusing device memory.
            // Counters and any tables awaiting a rebuild start at zero.
            let ele = exec.alloc_bytes(w * n * 4)?;
            let occ = exec.alloc_bytes(w * 2 * nsite * 4)?;
            let inv = exec.alloc_f64(w * nqp * n * n * lanes)?;
            let pf = exec.alloc_f64(w * nqp * lanes)?;
            let aw = exec.alloc_bytes(w * 4)?;
            let logip = exec.alloc_f64(w)?;
            // BackFlow builds occupied blocks from the live parameters and
            // never reads a configuration-independent Slater table.
            let slater = exec.alloc_f64(if !upload_tables && host.slater.is_empty() {
                1
            } else {
                nqp * n2 * n2 * lanes
            })?;
            let weights = exec.alloc_f64(nqp * lanes)?;
            let gutz = exec.alloc_bytes(nsite.max(1) * 4)?;
            let jast = exec.alloc_bytes((nsite * nsite).max(1) * 4)?;
            let params = exec.alloc_f64(geom.nproj.max(1))?;
            let tape = exec.alloc_bytes((w * total_hops * 5 * 4).max(1))?;
            let hop_off = exec.alloc_bytes(w.max(1) * 4)?;
            let hops_done = exec.alloc_bytes(w.max(1) * 4)?;
            let rebuild = exec.alloc_bytes(w.max(1) * 4)?;
            let accepts = exec.alloc_bytes(w.max(1) * 4)?;
            let rec_walker = exec.alloc_bytes(w.max(1) * 4)?;
            let planes_nn = nplanes.max(1) * n * n;
            let plane_buf = exec.alloc_f64(planes_nn * lanes)?;
            let pfinv_w = exec.alloc_f64(planes_nn * lanes)?;
            let pfinv_out = exec.alloc_f64(planes_nn * lanes)?;
            let pfinv_pf = exec.alloc_f64(nplanes.max(1) * lanes)?;
            let pfinv_st = exec.alloc_bytes(nplanes.max(1) * 4)?;
            unsafe {
                exec.upload(exec.ptr(&ele)?, host.ele)?;
                exec.upload(exec.ptr(&occ)?, &occ_host)?;
                if upload_tables {
                    let logip_host: Vec<_> = (0..w)
                        .map(|k| f64_log_ip(&host.pf[k * nqp..(k + 1) * nqp], host.weights))
                        .collect();
                    exec.upload(exec.ptr(&inv)?, host.inv)?;
                    exec.upload(exec.ptr(&pf)?, host.pf)?;
                    exec.upload(exec.ptr(&logip)?, &logip_host)?;
                }
                exec.upload(exec.ptr(&slater)?, host.slater)?;
                exec.upload(exec.ptr(&weights)?, host.weights)?;
                exec.upload(exec.ptr(&gutz)?, host.gutz)?;
                exec.upload(exec.ptr(&jast)?, host.jast)?;
                exec.upload(exec.ptr(&params)?, host.params)?;
            }
            Ok(Self {
                geom,
                complex,
                total_hops,
                exchange_fraction,
                ele,
                occ,
                inv,
                pf,
                aw,
                logip,
                slater,
                weights,
                gutz,
                jast,
                params,
                tape,
                hop_off,
                hops_done,
                rebuild,
                accepts,
                rec_walker,
                planes: plane_buf,
                pfinv_w,
                pfinv_out,
                pfinv_pf,
                pfinv_st,
            })
        })
        .map_err(|e| e.to_string())
    }

    /// Geometry of this sampler.
    pub fn geometry(&self) -> IntervalGeometry {
        self.geom
    }

    /// Upload a `u32` tape of `walkers * total_hops * 5` words in the Julia GPU layout
    /// `[word][walker][step]` (word-fastest, then walker, then step; linear index
    /// `5*(walker + walkers*step) + word`). The same tape can be handed to Julia's
    /// `gpu_sample!(s; tape=...)` for a shared-tape parity check.
    pub fn upload_tape<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        tape: &[u32],
    ) -> Result<(), String> {
        with_raw_exec(backend, "mvmc.interval.tape", |exec| unsafe {
            exec.upload(exec.ptr(&self.tape)?, tape)
        })
        .map_err(|e| e.to_string())
    }

    /// Reset every walker to `hop_off = 0` (call before a fresh sweep over the same tape).
    pub fn reset_offsets<B: Engine + ?Sized>(&self, backend: &mut B) -> Result<(), String> {
        with_raw_exec(backend, "mvmc.interval.reset", |exec| unsafe {
            // This buffer survives sweeps, so it still needs an explicit reset.
            exec.zero_bytes(exec.ptr(&self.hop_off)?, self.geom.walkers * 4)
        })
        .map_err(|e| e.to_string())
    }

    /// Re-upload the inverse/Pfaffian state (a host-rebuild fallback or a benchmark reset):
    /// the tables, the accepted-move window (`aw`) and the cached `log|inner product|`.
    pub fn upload_tables<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        inv: &[f64],
        pf: &[f64],
        aw: &[i32],
        logip: &[f64],
    ) -> Result<(), String> {
        with_raw_exec(backend, "mvmc.interval.tables", |exec| {
            unsafe {
                exec.upload(exec.ptr(&self.inv)?, inv)?;
                exec.upload(exec.ptr(&self.pf)?, pf)?;
                exec.upload(exec.ptr(&self.aw)?, aw)?;
                exec.upload(exec.ptr(&self.logip)?, logip)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    /// Advance every walker until it reaches `total_hops` or requests a rebuild. Returns the
    /// per-walker `(hops_done, rebuild)`.
    pub fn run<B: Engine + ?Sized>(&self, backend: &mut B) -> Result<Vec<(i32, i32, i32)>, String> {
        let g = self.geom;
        with_raw_exec(backend, "mvmc.interval.run", |exec| {
            let module = crate::load_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
            let f = module.function("k_interval_hop")?;
            let i = |v: usize| Arg::I(v as i32);
            let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
            let args = [
                p(&self.ele)?,
                p(&self.occ)?,
                p(&self.inv)?,
                p(&self.pf)?,
                p(&self.aw)?,
                p(&self.logip)?,
                p(&self.slater)?,
                p(&self.weights)?,
                p(&self.gutz)?,
                p(&self.jast)?,
                p(&self.params)?,
                p(&self.tape)?,
                i(self.total_hops),
                p(&self.hop_off)?,
                i(g.n),
                i(g.ne),
                i(g.nsite),
                i(g.nqp),
                i(g.qp_groups()),
                i(g.ngutz),
                i(g.nproj),
                Arg::D(self.exchange_fraction),
                p(&self.hops_done)?,
                p(&self.rebuild)?,
                p(&self.accepts)?,
            ];
            // SAFETY: argument order/dtypes match `k_interval_hop`; buffers stay resident and
            // outlive the scope, which synchronizes before returning.
            unsafe {
                exec.launch(
                    f,
                    (g.walkers as u32, 1, 1),
                    g.block(),
                    g.shared_bytes(),
                    &args,
                )?;
            }
            let mut hd = vec![0i32; g.walkers];
            let mut rb = vec![0i32; g.walkers];
            let mut ac = vec![0i32; g.walkers];
            // SAFETY: the buffers hold `walkers` i32 each.
            unsafe {
                exec.download(&mut hd, exec.ptr(&self.hops_done)?)?;
                exec.download(&mut rb, exec.ptr(&self.rebuild)?)?;
                exec.download(&mut ac, exec.ptr(&self.accepts)?)?;
            }
            Ok(hd
                .into_iter()
                .zip(rb)
                .zip(ac)
                .map(|((d, r), a)| (d, r, a))
                .collect())
        })
        .map_err(|e| e.to_string())
    }

    /// Rebuild the inverse/Pfaffian of the listed walkers on the device (assemble + batched
    /// Pfaffian + commit) and reset their accepted-move windows.
    /// Walker indices must be distinct and in range, in any order.
    pub fn rebuild<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        walkers: &[usize],
    ) -> Result<(), String> {
        if self.try_rebuild(backend, walkers)? {
            Ok(())
        } else {
            Err("interval rebuild has a singular or nonfinite Pfaffian plane".into())
        }
    }

    /// Factor into scratch, committing only when every requested plane succeeded.
    /// Initialization may retain the C setup on a numeric failure; runtime CUDA errors
    /// remain errors, and an unsuccessful factor never overwrites resident tables.
    pub(crate) fn try_rebuild<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        walkers: &[usize],
    ) -> Result<bool, String> {
        if walkers.is_empty() {
            return Ok(true);
        }
        let g = self.geom;
        let rec = rebuild_indices(walkers, g.walkers)?;
        let items = rec.len();
        let planes = items
            .checked_mul(g.nqp)
            .filter(|&n| (1..=i32::MAX as usize).contains(&n))
            .ok_or("invalid interval rebuild plane count")?;
        let (nt, shared) = crate::pfaffian::launch_geometry(g.n, 8, 1);
        with_raw_exec(backend, "mvmc.interval.rebuild", |exec| {
            let module = crate::load_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
            let i = |v: usize| Arg::I(v as i32);
            let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
            // SAFETY: `rec_walker` holds `items` i32.
            unsafe { exec.upload(exec.ptr(&self.rec_walker)?, &rec)? };
            let assemble = module.function("interval_assemble")?;
            // SAFETY: all planes reference resident `ele`/`slater`, `planes` scratch is sized
            // for `items*nqp` planes, and the scope synchronizes before returning.
            unsafe {
                exec.launch(
                    assemble,
                    (planes as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&self.rec_walker)?,
                        p(&self.ele)?,
                        p(&self.slater)?,
                        p(&self.planes)?,
                        i(g.n),
                        i(g.ne),
                        i(g.nsite),
                        i(g.nqp),
                    ],
                )?;
            }
            let pfinv = module.function("pfinv_f64")?;
            // SAFETY: `pfinv_f64` reads/writes `items*nqp` planes; geometry from
            // `launch_geometry`.
            unsafe {
                exec.launch(
                    pfinv,
                    (planes as u32, 1, 1),
                    nt,
                    shared,
                    &[
                        p(&self.planes)?,
                        p(&self.pfinv_w)?,
                        p(&self.pfinv_out)?,
                        p(&self.pfinv_pf)?,
                        p(&self.pfinv_st)?,
                        i(g.n),
                    ],
                )?;
            }
            let mut statuses = vec![0i32; planes];
            // Session::download_tensor would read the full walker capacity.
            // SAFETY: pfinv_st holds all walkers. download waits for this
            // batch's status prefix before we decide whether to commit.
            unsafe {
                exec.download(&mut statuses, exec.ptr(&self.pfinv_st)?)?;
            }
            if statuses.iter().any(|&info| info != 0) {
                if std::env::var_os("MVMC_INTERVAL_TIMING").is_some() {
                    eprintln!(
                        "[interval] rebuild failed: {} / {} planes, first {:?}",
                        statuses.iter().filter(|&&info| info != 0).count(),
                        planes,
                        statuses
                            .iter()
                            .enumerate()
                            .filter(|(_, info)| **info != 0)
                            .take(8)
                            .collect::<Vec<_>>()
                    );
                }
                return Ok(false);
            }
            let commit = module.function("interval_commit")?;
            // SAFETY: `interval_commit` writes the resident tables of `items` walkers.
            unsafe {
                exec.launch(
                    commit,
                    (items as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(&self.rec_walker)?,
                        p(&self.pfinv_out)?,
                        p(&self.pfinv_pf)?,
                        p(&self.weights)?,
                        p(&self.inv)?,
                        p(&self.pf)?,
                        p(&self.logip)?,
                        p(&self.aw)?,
                        i(g.n),
                        i(g.nqp),
                    ],
                )?;
            }
            Ok(true)
        })
        .map_err(|e| e.to_string())
    }

    /// Download walker `w`'s configuration.
    pub fn download_ele<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        w: usize,
    ) -> Result<Vec<i32>, String> {
        let g = self.geom;
        let mut out = vec![0i32; g.n];
        with_raw_exec(backend, "mvmc.interval.ele", |exec| {
            let ptr = exec.ptr(&self.ele)?;
            // SAFETY: `ele` holds `walkers * n` i32.
            unsafe { exec.download(&mut out, ptr + (w * g.n * 4) as u64)? };
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Download walker `w`'s Pfaffians.
    pub fn download_pf<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        w: usize,
    ) -> Result<Vec<f64>, String> {
        let g = self.geom;
        let mut out = vec![0f64; g.nqp];
        with_raw_exec(backend, "mvmc.interval.pf", |exec| {
            let ptr = exec.ptr(&self.pf)?;
            // SAFETY: `pf` holds `walkers * nqp` f64.
            unsafe { exec.download(&mut out, ptr + (w * g.nqp * 8) as u64)? };
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Upload walker `w`'s resident sampling state into its own slot: configuration, the
    /// occupancy derived from it, inverse, Pfaffians, accepted-move window and cached
    /// `log|IP|`. Used by a group coordinator to stage each walker before a batched interval
    /// run; `inv` is the walker's `nqp*n*n` inverse and `pf` its `nqp` Pfaffians.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_walker<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        w: usize,
        ele: &[i32],
        inv: &[f64],
        pf: &[f64],
        aw: i32,
        logip: f64,
    ) -> Result<(), String> {
        let g = self.geom;
        let occ = walker_occupancy(ele, &g);
        with_raw_exec(backend, "mvmc.interval.upload_walker", |exec| {
            // SAFETY: every pointer is offset into a buffer sized for `walkers` slots and the
            // slice lengths match one slot; the scope synchronizes before returning.
            unsafe {
                exec.upload(exec.ptr(&self.ele)? + (w * g.n * 4) as u64, ele)?;
                exec.upload(exec.ptr(&self.occ)? + (w * 2 * g.nsite * 4) as u64, &occ)?;
                exec.upload(
                    exec.ptr(&self.inv)? + (w * g.nqp * g.n * g.n * 8) as u64,
                    inv,
                )?;
                exec.upload(exec.ptr(&self.pf)? + (w * g.nqp * 8) as u64, pf)?;
                exec.upload(exec.ptr(&self.aw)? + (w * 4) as u64, &[aw])?;
                exec.upload(exec.ptr(&self.logip)? + (w * 8) as u64, &[logip])?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    /// Download the complete group's results with four blocking transfers.
    pub fn download_all<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
    ) -> Result<IntervalResults, String> {
        let g = self.geom;
        let mut out = IntervalResults {
            ele: vec![0; g.walkers * g.n],
            pf: vec![0.0; g.walkers * g.nqp * (1 + usize::from(self.complex))],
            aw: vec![0; g.walkers],
            logip: vec![0.0; g.walkers],
        };
        with_raw_exec(backend, "mvmc.interval.download_all", |exec| {
            // SAFETY: each destination has exactly the resident buffer's element count.
            unsafe {
                exec.download(&mut out.ele, exec.ptr(&self.ele)?)?;
                exec.download(&mut out.pf, exec.ptr(&self.pf)?)?;
                exec.download(&mut out.aw, exec.ptr(&self.aw)?)?;
                exec.download(&mut out.logip, exec.ptr(&self.logip)?)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        Ok(out)
    }

    /// Download walker `w`'s resident sampling state after an interval run: configuration,
    /// Pfaffians, accepted-move window and cached `log|IP|`.
    pub fn download_walker<B: Engine + ?Sized>(
        &self,
        backend: &mut B,
        w: usize,
    ) -> Result<(Vec<i32>, Vec<f64>, i32, f64), String> {
        let g = self.geom;
        let mut ele = vec![0i32; g.n];
        let mut pf = vec![0f64; g.nqp];
        let mut aw = vec![0i32; 1];
        let mut logip = vec![0f64; 1];
        with_raw_exec(backend, "mvmc.interval.download_walker", |exec| {
            // SAFETY: offsets index one walker slot of each resident buffer.
            unsafe {
                exec.download(&mut ele, exec.ptr(&self.ele)? + (w * g.n * 4) as u64)?;
                exec.download(&mut pf, exec.ptr(&self.pf)? + (w * g.nqp * 8) as u64)?;
                exec.download(&mut aw, exec.ptr(&self.aw)? + (w * 4) as u64)?;
                exec.download(&mut logip, exec.ptr(&self.logip)? + (w * 8) as u64)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
        Ok((ele, pf, aw[0], logip[0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_ext::raw_exec::{raw_exec_counters, RawExecCounters};
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    #[test]
    #[ignore = "requires CUDA"]
    fn assemble_reads_column_major_slater_without_skew_shortcuts() {
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        // Inspect assembly before factorization. Distinct, deliberately non-skew
        // entries distinguish indexing mistakes from the physical minus sign.
        let mut table = std::array::from_fn::<_, 32, _>(|i| i as f64);
        table[5] = 0.;
        table[21] = -0.;
        let mut actual = [0f64; 8];
        with_raw_exec(&mut backend, "interval.assemble.layout", |exec| {
            let module = crate::load_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
            let walker = exec.alloc_bytes(4)?;
            let ele = exec.alloc_bytes(8)?;
            let planes = exec.alloc_f64(8)?;
            let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
            // SAFETY: one walker, two electrons on spin-sites 1 and 2,
            // two 4x4 Slater planes, and two 2x2 result planes.
            unsafe {
                let slater = exec.upload_f64(&table)?;
                exec.upload(exec.ptr(&walker)?, &[0i32])?;
                exec.upload(exec.ptr(&ele)?, &[1i32, 0])?;
                exec.launch(
                    module.function("interval_assemble")?,
                    (2, 1, 1),
                    32,
                    0,
                    &[
                        p(&walker)?,
                        p(&ele)?,
                        p(&slater)?,
                        p(&planes)?,
                        Arg::I(2),
                        Arg::I(1),
                        Arg::I(2),
                        Arg::I(2),
                    ],
                )?;
                exec.download(&mut actual, exec.ptr(&planes)?)?;
            }
            Ok(())
        })
        .unwrap();
        // Exact integer sentinels and unary negation only.
        assert_eq!(actual, [-0., -9., -6., -10., 0., -25., -22., -26.]);
        assert!(actual[0].is_sign_negative() && actual[4].is_sign_positive());
    }

    #[test]
    fn rebuild_indices_preserve_order_and_require_distinct_in_range_walkers() {
        assert_eq!(rebuild_indices(&[0, 1, 2], 3).unwrap(), [0, 1, 2]);
        assert_eq!(rebuild_indices(&[2, 0], 3).unwrap(), [2, 0]);
        assert!(rebuild_indices(&[2, 0, 2], 3).is_err());
        assert!(rebuild_indices(&[0, 0], 2).is_err());
        assert!(rebuild_indices(&[0, 1], 1).is_err());
        assert!(rebuild_indices(&[3], 3).is_err());
        assert!(rebuild_indices(&[i32::MAX as usize + 1], usize::MAX).is_err());
    }

    fn rebuild_fixture(backend: &mut CudaEngine) -> IntervalSampler {
        let geom = IntervalGeometry {
            walkers: 2,
            n: 2,
            ne: 1,
            nsite: 2,
            nqp: 2,
            ngutz: 0,
            nproj: 0,
        };
        // Walker 1 selects spin-sites (0, 2) with pivots 2 and 4.
        // Walker 0 selects (1, 3) with a singular second plane.
        let mut slater = [0.; 32];
        for (plane, pivot) in slater.as_chunks_mut::<16>().0.iter_mut().zip([2., 4.]) {
            plane[8] = pivot;
            plane[2] = -pivot;
        }
        slater[13] = 6.;
        slater[7] = -6.;
        let host = IntervalHost {
            ele: &[1, 1, 0, 0],
            inv: &[11.; 16],
            pf: &[3., 5., 7., 9.],
            slater: &slater,
            weights: &[1., 1.],
            gutz: &[-1; 2],
            jast: &[-1; 4],
            params: &[0.0],
        };
        let sampler = IntervalSampler::prepare(backend, geom, &host, 1, 0.).unwrap();
        with_raw_exec(backend, "test.set_windows", |exec| {
            // SAFETY: the two walkers each have one i32 window.
            unsafe { exec.upload(exec.ptr(&sampler.aw)?, &[7i32, 9]) }
        })
        .unwrap();
        sampler
    }

    fn read_inverse(backend: &mut CudaEngine, sampler: &IntervalSampler) -> [f64; 16] {
        let mut inverse = [0.; 16];
        with_raw_exec(backend, "test.inverse", |exec| {
            // SAFETY: two walkers with two 2x2 planes each.
            unsafe { exec.download(&mut inverse, exec.ptr(&sampler.inv)?) }
        })
        .unwrap();
        inverse
    }

    fn rebuild_traffic(walkers: u64) -> RawExecCounters {
        RawExecCounters {
            upload_calls: 1,
            upload_bytes: walkers * 4,
            download_calls: 1,
            download_bytes: walkers * 2 * 4,
            synchronizations: 2, // status download and final raw scope wait
            scopes: 1,
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn partial_rebuild_waits_for_status_and_commits_only_requested_walkers() {
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let sampler = rebuild_fixture(&mut backend);
        let before = sampler.download_all(&mut backend).unwrap();
        let start = raw_exec_counters();
        sampler.rebuild(&mut backend, &[]).unwrap();
        assert!(sampler.rebuild(&mut backend, &[1, 1]).is_err());
        assert!(sampler.rebuild(&mut backend, &[2]).is_err());
        assert!(sampler.rebuild(&mut backend, &[0, 1, 0]).is_err());
        assert_eq!(raw_exec_counters(), start);

        sampler.rebuild(&mut backend, &[1]).unwrap();
        assert_eq!(raw_exec_counters() - start, rebuild_traffic(1));
        let after = sampler.download_all(&mut backend).unwrap();
        let inverse = read_inverse(&mut backend, &sampler);
        assert_eq!(after.ele, before.ele);
        assert_eq!(after.aw, [7, 0]);
        // Walker 0 retains the input sentinels verbatim.
        assert_eq!(after.pf[..2], before.pf[..2]);
        assert_eq!(after.logip[0], before.logip[0]);
        assert_eq!(inverse[..8], [11.; 8]);
        // Each 2x2 plane with upper pivot p has Pf = p and resident
        // inverse -A^-1. Powers of two make these divisions exact.
        for (q, p) in [2_f64, 4.].into_iter().enumerate() {
            assert!((after.pf[2 + q] - p).abs() <= f64::EPSILON);
            let offset = 8 + 4 * q;
            for (i, expected) in [0., -1. / p, 1. / p, 0.].into_iter().enumerate() {
                assert!((inverse[offset + i] - expected).abs() <= f64::EPSILON);
            }
        }
        // The weighted sum is exactly six. Allow CUDA and host log rounding.
        assert!((after.logip[1] - 6_f64.ln()).abs() <= 4. * f64::EPSILON);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn failed_rebuild_preserves_all_resident_tables() {
        let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
        let sampler = rebuild_fixture(&mut backend);
        let before = sampler.download_all(&mut backend).unwrap();
        let start = raw_exec_counters();
        // Only the last of four requested planes fails.
        let error = sampler.rebuild(&mut backend, &[1, 0]).unwrap_err();
        assert_eq!(raw_exec_counters() - start, rebuild_traffic(2));
        assert!(error.contains("singular or nonfinite"), "{error}");
        let after = sampler.download_all(&mut backend).unwrap();
        assert_eq!(after.ele, before.ele);
        assert_eq!(after.pf, before.pf); // exact unchanged-buffer identity
        assert_eq!(after.aw, before.aw);
        assert_eq!(after.logip, before.logip);
        assert_eq!(read_inverse(&mut backend, &sampler), [11.; 16]);
    }
}
