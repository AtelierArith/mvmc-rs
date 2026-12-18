//! Single-owner walker ensemble: device RNG and rebuild control, no host walker teams.

use super::{
    IntervalGeometry, IntervalHost, IntervalResults, IntervalSampler, INTERVAL_KERNELS,
    INTERVAL_MODULE,
};
use tenferro_ext::raw_exec::{with_raw_exec, Arg, DeviceBuffer, DeviceRng, RawExec, RawModule};
use tenferro_tensor::Engine;

mod split;

#[cfg(test)]
mod tests;

/// Stage that latched the sticky resident device status word (#573), or the
/// host-side initialization retry limit. The first failing stage wins; every
/// later resident kernel observes the word and publishes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentFailure {
    /// Configuration initialization did not find finite nonzero planes/overlaps.
    Initialization,
    /// A walker rebuild produced a singular/nonfinite QP plane or overlap.
    Rebuild,
    /// Nonfinite local energy or PhysCal observable.
    Energy,
    /// The SR Cholesky solve failed.
    Sr,
    /// The SR parameter update was nonfinite.
    Parameters,
    /// A walker did not finish its scheduled hops within the enqueued rounds.
    Schedule,
    /// A log-derivative was nonfinite.
    Derivatives,
    /// The SR-CG increment was nonfinite (C `StochasticOptCG` info=1).
    Cg,
    /// The SR-CG solve did not converge or broke down with `NSRCGAbortOnFail`
    /// (C 1.4.0 `MPI_Abort`).
    CgFailed,
    /// A real BackFlow FSZ Lanczos vector exceeded the C imaginary tolerance.
    BackflowImaginary,
    /// A status word outside `resident_status.cuh`.
    Unknown(i32),
}

impl ResidentFailure {
    /// Decode the device word; `None` means success. Values match `resident_status.cuh`.
    pub fn from_status(code: i32) -> Option<Self> {
        Some(match code {
            0 => return None,
            1 => Self::Rebuild,
            2 => Self::Energy,
            3 => Self::Sr,
            4 => Self::Parameters,
            5 => Self::Schedule,
            6 => Self::Derivatives,
            7 => Self::Cg,
            8 => Self::CgFailed,
            9 => Self::BackflowImaginary,
            other => Self::Unknown(other),
        })
    }

    /// Device status word, or `None` for the host-side initialization stage.
    pub fn code(self) -> Option<i32> {
        match self {
            Self::Initialization => None,
            Self::Rebuild => Some(1),
            Self::Energy => Some(2),
            Self::Sr => Some(3),
            Self::Parameters => Some(4),
            Self::Schedule => Some(5),
            Self::Derivatives => Some(6),
            Self::Cg => Some(7),
            Self::CgFailed => Some(8),
            Self::BackflowImaginary => Some(9),
            Self::Unknown(code) => Some(code),
        }
    }
}

impl std::fmt::Display for ResidentFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stage = match self {
            Self::Initialization => {
                "initialization: no finite nonzero QP planes after 100 attempts"
            }
            Self::Rebuild => "rebuild: singular/nonfinite QP plane or zero overlap",
            Self::Energy => "energy: nonfinite local energy or observable",
            Self::Sr => "SR: Cholesky solve failed",
            Self::Parameters => "parameters: nonfinite update",
            Self::Schedule => "schedule: unfinished hops after the enqueued rounds",
            Self::Derivatives => "derivatives: nonfinite log-derivative",
            Self::Cg => "SR-CG: nonfinite parameter increment",
            Self::CgFailed => {
                "SR-CG: did not converge or became numerically unstable (NSRCGAbortOnFail)"
            }
            Self::BackflowImaginary => {
                "BF-FSZ real Lanczos vector has a significant imaginary component"
            }
            Self::Unknown(_) => "unknown stage",
        };
        match self.code() {
            Some(code) => write!(f, "device status {code} ({stage})"),
            None => write!(f, "{stage}"),
        }
    }
}

impl std::error::Error for ResidentFailure {}

/// Resident sampling state owned by one Opt run, independent of other runs on the
/// same device. A call to `advance` generates the Julia GPU tape and completes all
/// hops, including rebuilds, with zero explicit H2D/D2H copies. It ends with the
/// raw scope's stream barrier; it does not download configurations or inverses.
///
/// Numerical rebuild failures are latched on device. Call `check_status` before
/// consuming results on the host (or use `snapshot`, which checks automatically).
/// Use [`crate::opt`] for the complete resident observable/SR pipeline.
pub struct ResidentInterval {
    pub(crate) sampler: IntervalSampler,
    pub(crate) backflow: Option<(DeviceBuffer, std::sync::Arc<DeviceBuffer>)>,
    pub(crate) rng: DeviceRng,
    pub(crate) error: DeviceBuffer,
    total_accepts: DeviceBuffer,
    fallback: DeviceBuffer,
    delayed: DeviceBuffer,
    /// Per-(walker, QP) validity, i32 0/1 (#573). Invalid planes carry no
    /// usable inverse; their walker uses full-Pfaffian fallbacks.
    pub(crate) valid: DeviceBuffer,
    pub(crate) history: Option<DeviceBuffer>,
    pub(crate) guide_scale: f64,
    pub(crate) repair: mvmc_core::sampling::repair::RepairSettings,
    pub(crate) delayed_updates: bool,
    /// Local-spin mask `[nsite]` (Julia `localspins`); `None` when there are none.
    pub(crate) localspins: Option<DeviceBuffer>,
    /// Julia GPU exchange probability (tape word 3).
    pub(crate) exchange_fraction: f64,
    projected_tape: Option<ProjectedTape>,
    /// Doublon-holon neighbor tables (DH2 `[n2][nsite][2]`, then DH4
    /// `[n4][nsite][4]`); `None` without DH factors (#665).
    pub(crate) dh: Option<DeviceBuffer>,
    /// DH2 and DH4 table counts.
    pub(crate) dh_tables: (usize, usize),
    /// RBM tables, coefficients and per-walker hidden fields (#667).
    pub(crate) rbm: Option<ResidentRbm>,
    /// General-orbital (FSZ) walkers whose slots hold `rs` (#714).
    pub(crate) fsz: bool,
    /// FSZ with `2Sz = -1`: hops may change the spin.
    pub(crate) spin_free: bool,
    /// FSZ local-spin-flip probability (C getUpdateType LOCALSPINFLIP),
    /// decided by tape word 3 after the exchange threshold.
    pub(crate) flip_fraction: f64,
    pub(crate) weighted_moves: i32,
}

/// Device RBM state of one ensemble (`resident_rbm.cuh`). The tables and the
/// neuron count are immutable; `weights` mirrors the RBM block of the
/// parameter vector (refreshed by the Opt gauge), and `theta[w][h]` is each
/// walker's hidden field (C `rbmCnt[NRBM_PhysLayerIdx + h]`), rebuilt from the
/// configuration by C MakeRBMCnt and advanced by C UpdateRBMCnt on accepts.
/// Complex samplers store both weights and fields as interleaved (re, im) pairs.
pub(crate) struct ResidentRbm {
    pub tables: DeviceBuffer,
    pub weights: DeviceBuffer,
    pub theta: DeviceBuffer,
    pub nneuron: usize,
}

struct ProjectedTape {
    buffer: DeviceBuffer,
    words_per_move: usize,
    path: i32,
}

/// Bound resident tape storage to 64 MiB, or one complete ensemble hop.
/// The legacy host-driven IntervalSampler still accepts a full uploaded tape.
pub(crate) fn tape_hops(walkers: usize, hops: usize, width: usize) -> Result<usize, String> {
    let bytes = walkers
        .checked_mul(width)
        .and_then(|w| w.checked_mul(4))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            format!(
                "tape bytes per hop (walkers {walkers} × width {width} × 4) must be in 1..={}",
                usize::MAX
            )
        })?;
    Ok(hops.min((64 * 1024 * 1024 / bytes).max(1)))
}

pub(crate) fn projected_width(
    g: IntervalGeometry,
    path: i32,
    fsz: bool,
    spin_free: bool,
) -> Result<usize, String> {
    // Slot, optional selector/source spin, destination attempts and
    // Metropolis. Free FSZ draws a new spin for every destination.
    let header = 1 + usize::from(path == 5) + usize::from(!fsz && path != 6);
    g.nsite
        .checked_mul(g.nsite)
        .and_then(|n| n.checked_add(2))
        .and_then(|n| n.checked_mul(1 + usize::from(spin_free)))
        .and_then(|n| n.checked_add(header + 1))
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| "projected GPU tape width overflow".to_string())
}

/// Validate the `resident_rbm.cuh` table layout before any device allocation
/// (#701). Segments, as `opt::model::rbm_tables` builds them:
/// `[0, 4*nsite)` physical-layer coefficient indices (charge, spin, general),
/// `[4*nsite, 4*nsite+h)` family tags (0 charge, 1 spin, 2 general),
/// `[4*nsite+h, 4*nsite+2h)` hidden-layer coefficient indices and
/// `[4*nsite+2h, ..)` the `[h][2*nsite]` coupling indices. Coefficient indices
/// lie in `[-1, weights.len() / lanes)`, where -1 marks an absent section; a family
/// tag is never -1 and is independent of the coefficient count.
pub(crate) fn validate_rbm_tables(
    nsite: usize,
    tables: &[i32],
    weights: &[f64],
    nneuron: usize,
    complex: bool,
) -> Result<(), String> {
    let expected = nneuron
        .checked_mul(2 * nsite + 2)
        .and_then(|n| n.checked_add(4 * nsite));
    if expected != Some(tables.len()) {
        return Err(format!(
            "invalid resident RBM tables: length {} for nsite {nsite} and {nneuron} neurons",
            tables.len()
        ));
    }
    if weights.is_empty() || weights.iter().any(|x| !x.is_finite()) {
        return Err("invalid resident RBM tables: coefficients must be nonempty and finite".into());
    }
    let families = 4 * nsite..4 * nsite + nneuron;
    if let Some(k) = families.clone().find(|&k| !(0..=2).contains(&tables[k])) {
        return Err(format!(
            "invalid resident RBM tables: family tag {} of neuron {}",
            tables[k],
            k - 4 * nsite
        ));
    }
    let lanes = 1 + usize::from(complex);
    if !weights.len().is_multiple_of(lanes) {
        return Err("invalid resident RBM tables: incomplete complex coefficient".into());
    }
    let n = (weights.len() / lanes) as i64;
    if let Some(k) = (0..tables.len())
        .filter(|k| !families.contains(k))
        .find(|&k| !(-1..n).contains(&i64::from(tables[k])))
    {
        return Err(format!(
            "invalid resident RBM tables: coefficient index {} at entry {k} for {n} coefficients",
            tables[k]
        ));
    }
    Ok(())
}

impl ResidentInterval {
    /// Upload initial state once, seed one ensemble-owned cuRAND generator once.
    pub fn prepare<B: Engine + ?Sized>(
        backend: &mut B,
        geom: IntervalGeometry,
        host: &IntervalHost<'_>,
        hops: usize,
        seed: u64,
    ) -> Result<Self, String> {
        validate(geom, host, hops)?;
        let capacity = tape_hops(geom.walkers, hops, 5)?;
        let mut sampler = IntervalSampler::prepare(backend, geom, host, capacity, 0.0)?;
        sampler.total_hops = hops;
        Self::from_sampler(backend, sampler, seed)
    }

    pub(crate) fn from_sampler<B: Engine + ?Sized>(
        backend: &mut B,
        sampler: IntervalSampler,
        seed: u64,
    ) -> Result<Self, String> {
        let geom = sampler.geom;
        let complex = sampler.complex;
        with_raw_exec(backend, "mvmc.resident.prepare", |exec| {
            let rng = DeviceRng::new(exec, seed)?;
            let error = exec.alloc_bytes(4)?;
            let total_accepts = exec.alloc_bytes(geom.walkers * 4)?;
            // Setup tables are validated (or later initialized) as all valid.
            let valid = exec.alloc_bytes(geom.walkers * geom.nqp * 4)?;
            // SAFETY: newly allocated buffers have exactly these sizes.
            unsafe {
                exec.upload(exec.ptr(&valid)?, &vec![1i32; geom.walkers * geom.nqp])?;
            }
            Ok(Self {
                sampler,
                rng,
                error,
                total_accepts,
                fallback: exec.alloc_bytes(geom.walkers * 4)?,
                // n>=128 uses four queued (u,v) pairs plus two dots per pair
                // and one ratio. This is smaller than the validated inverse.
                // The complex sampler (#678) uses immediate updates only.
                delayed: exec.alloc_f64(if geom.n >= 128 && !complex {
                    geom.walkers * geom.nqp * (8 * geom.n + 9)
                } else {
                    1
                })?,
                history: None,
                guide_scale: 0.,
                repair: mvmc_core::sampling::repair::RepairSettings::OFF,
                delayed_updates: !complex,
                valid,
                localspins: None,
                exchange_fraction: 0.0,
                projected_tape: None,
                dh: None,
                dh_tables: (0, 0),
                rbm: None,
                backflow: None,
                fsz: false,
                spin_free: false,
                flip_fraction: 0.0,
                weighted_moves: 0,
            })
        })
        .map_err(|e| e.to_string())
    }

    /// Reserve a full C 1.5.0 projected draw packet for each walker and hop.
    pub(crate) fn set_projected_hops<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        path: i32,
    ) -> Result<(), String> {
        let g = self.sampler.geom;
        let words_per_move = projected_width(g, path, self.fsz, self.spin_free)?;
        let capacity = tape_hops(g.walkers, self.sampler.total_hops, words_per_move)?;
        let bytes = (g.walkers * words_per_move * 4 * capacity).max(1);
        let buffer = with_raw_exec(backend, "mvmc.resident.projected_tape", |exec| {
            exec.alloc_bytes(bytes)
        })
        .map_err(|e| e.to_string())?;
        self.projected_tape = Some(ProjectedTape {
            buffer,
            words_per_move,
            path,
        });
        Ok(())
    }

    /// Select the Julia GPU proposal mix: local-spin sites (`1` entries of
    /// `localspins`, one per site) and the exchange probability. Uploads the
    /// mask once at setup, only when a local spin exists.
    pub(crate) fn set_moves<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        localspins: &[i32],
        exchange_fraction: f64,
    ) -> Result<(), String> {
        if localspins.len() != self.sampler.geom.nsite
            || localspins.iter().any(|&x| x != 0 && x != 1)
            || !(0.0..=1.0).contains(&exchange_fraction)
        {
            return Err("invalid resident proposal configuration".into());
        }
        self.exchange_fraction = exchange_fraction;
        self.localspins = if localspins.contains(&1) {
            Some(
                with_raw_exec(backend, "mvmc.resident.localspins", |exec| {
                    let b = exec.alloc_bytes(localspins.len() * 4)?;
                    // SAFETY: allocated with exactly the mask size.
                    unsafe { exec.upload(exec.ptr(&b)?, localspins)? };
                    Ok(b)
                })
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        Ok(())
    }

    /// Select the FSZ walker contract (#714): slots hold `rs = site +
    /// spin*nsite` and the proposals follow `interval_kernels.cu`'s FSZ words.
    /// `spin_free` is C's `2Sz = -1`; `flip_fraction` the local-spin-flip
    /// probability. No device state is involved.
    pub(crate) fn set_fsz(
        &mut self,
        fsz: bool,
        spin_free: bool,
        flip_fraction: f64,
    ) -> Result<(), String> {
        if !(0.0..=1.0).contains(&flip_fraction)
            || (!fsz && flip_fraction != 0.0)
            || self.exchange_fraction + flip_fraction > 1.0
        {
            return Err("invalid resident FSZ proposal configuration".into());
        }
        self.fsz = fsz;
        self.spin_free = fsz && spin_free;
        self.flip_fraction = flip_fraction;
        Ok(())
    }

    /// First slot whose Slater row carries the down-spin offset: `Ne` for
    /// normal walkers, `2Ne` for FSZ walkers.
    pub(crate) fn split(&self) -> usize {
        let g = self.sampler.geom;
        if self.fsz {
            g.n
        } else {
            g.ne
        }
    }

    /// Upload the doublon-holon neighbor tables once at setup (C `projection.c`
    /// counters). The last `6*n2 + 10*n4` projection parameters are the DH
    /// block. Without tables the sampler keeps its Gutzwiller/Jastrow path.
    pub(crate) fn set_doublon_holon<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        tables: &[i32],
        n2: usize,
        n4: usize,
    ) -> Result<(), String> {
        let g = self.sampler.geom;
        if Some(tables.len()) != (2 * n2 + 4 * n4).checked_mul(g.nsite)
            || 6 * n2 + 10 * n4 > g.nproj - g.ngutz
            || tables.iter().any(|&r| r < 0 || r as usize >= g.nsite)
        {
            return Err("invalid resident doublon-holon tables".into());
        }
        self.dh_tables = (n2, n4);
        self.dh = if tables.is_empty() {
            None
        } else {
            Some(
                with_raw_exec(backend, "mvmc.resident.dh", |exec| {
                    let b = exec.alloc_bytes(tables.len() * 4)?;
                    // SAFETY: allocated with exactly the table size.
                    unsafe { exec.upload(exec.ptr(&b)?, tables)? };
                    Ok(b)
                })
                .map_err(|e| e.to_string())?,
            )
        };
        Ok(())
    }

    /// Upload the RBM index tables and coefficients once at setup and allocate
    /// the per-walker hidden fields. Without RBM terms nothing is allocated and
    /// the sampler keeps its projection-only path.
    pub(crate) fn set_rbm<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        tables: &[i32],
        weights: &[f64],
        nneuron: usize,
    ) -> Result<(), String> {
        let g = self.sampler.geom;
        if tables.is_empty() {
            self.rbm = None;
            return Ok(());
        }
        validate_rbm_tables(g.nsite, tables, weights, nneuron, self.sampler.complex)?;
        let fields = g
            .walkers
            .checked_mul(nneuron.max(1))
            .and_then(|n| n.checked_mul(1 + usize::from(self.sampler.complex)))
            .ok_or("invalid resident RBM tables: hidden-field size overflows")?;
        self.rbm = Some(
            with_raw_exec(backend, "mvmc.resident.rbm", |exec| {
                let t = exec.alloc_bytes(tables.len() * 4)?;
                let theta = exec.alloc_f64(fields)?;
                // SAFETY: the table buffer has the exact host length. Both
                // borrowed inputs outlive this synchronizing setup scope.
                let w = unsafe {
                    exec.upload(exec.ptr(&t)?, tables)?;
                    exec.upload_f64(weights)?
                };
                Ok(ResidentRbm {
                    tables: t,
                    weights: w,
                    theta,
                    nneuron,
                })
            })
            .map_err(|e| e.to_string())?,
        );
        Ok(())
    }

    /// RBM kernel arguments: tables, coefficients, hidden fields (null
    /// without RBM) and the neuron count.
    pub(crate) fn rbm_args(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<[Arg; 4]> {
        Ok(match &self.rbm {
            Some(r) => [
                Arg::P(exec.ptr(&r.tables)?),
                Arg::P(exec.ptr(&r.weights)?),
                Arg::P(exec.ptr(&r.theta)?),
                Arg::I(r.nneuron as i32),
            ],
            None => [Arg::P(0), Arg::P(0), Arg::P(0), Arg::I(0)],
        })
    }

    /// Device address of the DH tables, or null when there are none.
    pub(crate) fn dh_ptr(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<Arg> {
        Ok(Arg::P(match &self.dh {
            Some(b) => exec.ptr(b)?,
            None => 0,
        }))
    }

    /// Device address of the local-spin mask, or null when there are none.
    pub(crate) fn localspin_ptr(&self, exec: &RawExec<'_, '_>) -> tenferro_tensor::Result<Arg> {
        Ok(Arg::P(match &self.localspins {
            Some(b) => exec.ptr(b)?,
            None => 0,
        }))
    }

    /// Generate a fresh tape on the device and advance the entire ensemble. No
    /// transfer of random words, rebuild decisions or intermediate configurations.
    pub fn advance<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<(), String> {
        with_raw_exec(backend, "mvmc.resident.advance", |exec| {
            self.enqueue_random(exec, self.sampler.total_hops)
        })
        .map_err(|e| e.to_string())
    }

    /// Explicit supplied-tape seam for independent reference checks. Does not
    /// advance this object's RNG. Use `advance` to avoid the upload.
    pub fn advance_with_tape<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
        tape: &[u32],
    ) -> Result<(), String> {
        let (tape_buffer, width) = self.tape();
        let hops = self.sampler.total_hops;
        let words_per_hop = self.sampler.geom.walkers * width;
        let words = words_per_hop
            .checked_mul(hops)
            .ok_or("supplied tape size overflow")?;
        if tape.len() != words {
            return Err(format!("expected {words} tape words, got {}", tape.len()));
        }
        with_raw_exec(backend, "mvmc.resident.shared_tape", |exec| {
            if hops == 0 {
                return self.enqueue_hops(exec, 0);
            }
            let capacity = tape_buffer.byte_len() / 4 / words_per_hop;
            for (chunk, words) in tape.chunks(words_per_hop * capacity).enumerate() {
                // SAFETY: each chunk fits within the allocated tape.
                unsafe { exec.upload(exec.ptr(tape_buffer)?, words)? };
                self.enqueue_hops_chunk(exec, words.len() / words_per_hop, chunk == 0)?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
    }

    pub(crate) fn tape(&self) -> (&DeviceBuffer, usize) {
        self.projected_tape
            .as_ref()
            .map_or((&self.sampler.tape, 5), |t| (&t.buffer, t.words_per_move))
    }

    /// A hop contains one complete proposal packet for every walker.
    /// tape_hops validated the byte stride at allocation time.
    pub(crate) fn tape_geometry(&self) -> (usize, usize) {
        let (buffer, width) = self.tape();
        let stride = self.sampler.geom.walkers * width;
        (stride, buffer.byte_len() / size_of::<u32>() / stride)
    }

    fn fill_random_tape(
        &mut self,
        exec: &RawExec<'_, '_>,
        words: usize,
    ) -> tenferro_tensor::Result<()> {
        let tape = self
            .projected_tape
            .as_mut()
            .map_or(&mut self.sampler.tape, |p| &mut p.buffer);
        self.rng.fill_u32(exec, tape, words)
    }

    pub(crate) fn enqueue_random(
        &mut self,
        exec: &RawExec<'_, '_>,
        hops: usize,
    ) -> tenferro_tensor::Result<()> {
        assert!(hops <= self.sampler.total_hops);
        if hops == 0 {
            return self.enqueue_hops(exec, 0);
        }
        // Fill complete hops in the original word/walker/hop order. One
        // tenferro stream orders cuRAND, sampling, rebuilds and the next fill.
        let (words_per_hop, capacity) = self.tape_geometry();
        for first in (0..hops).step_by(capacity) {
            let chunk = capacity.min(hops - first);
            self.fill_random_tape(exec, chunk * words_per_hop)?;
            self.enqueue_hops_chunk(exec, chunk, first == 0)?;
        }
        Ok(())
    }

    fn enqueue_hops(&self, exec: &RawExec<'_, '_>, hops: usize) -> tenferro_tensor::Result<()> {
        self.enqueue_hops_chunk(exec, hops, true)
    }

    pub(crate) fn enqueue_hops_chunk(
        &self,
        exec: &RawExec<'_, '_>,
        hops: usize,
        reset_accepts: bool,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let module = crate::resident_module(exec, INTERVAL_MODULE, INTERVAL_KERNELS)?;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        // Starting window <= nsite. The first rebuild may be after one hop;
        // every later one needs >= nsite+1 hops. One final launch finishes any
        // remainder. Masked kernels are no-ops once each walker has completed.
        let rounds = 1 + hops.div_ceil(g.nsite + 1);
        if s.complex {
            return self.enqueue_complex_hops(exec, &module, hops, rounds, reset_accepts, None);
        }
        let (threads, groups, shared) = launch_geometry(g);
        // SAFETY: dimensions validated at construction, buffers remain resident
        // through all launches; one stream orders every producer and consumer.
        unsafe {
            exec.zero_bytes(exec.ptr(&s.hop_off)?, g.walkers * 4)?;
            if reset_accepts {
                exec.zero_bytes(exec.ptr(&self.total_accepts)?, g.walkers * 4)?;
            }
            for _ in 0..rounds {
                exec.launch(
                    module.function("interval_resident_hop")?,
                    (g.walkers as u32, 1, 1),
                    threads,
                    shared,
                    &[
                        p(&s.ele)?,
                        p(&s.occ)?,
                        p(&s.inv)?,
                        p(&s.pf)?,
                        p(&s.aw)?,
                        p(&s.logip)?,
                        p(&s.slater)?,
                        p(&s.weights)?,
                        p(&s.gutz)?,
                        p(&s.jast)?,
                        p(&s.params)?,
                        p(self.tape().0)?,
                        i(hops),
                        p(&s.hop_off)?,
                        i(g.n),
                        i(g.ne),
                        i(g.nsite),
                        i(g.nqp),
                        i(groups),
                        i(g.ngutz),
                        i(g.nproj),
                        p(&s.hops_done)?,
                        p(&s.rebuild)?,
                        p(&s.accepts)?,
                        p(&self.total_accepts)?,
                        p(&self.error)?,
                        p(&self.delayed)?,
                        p(&s.pfinv_out)?,
                        Arg::I(i32::from(self.delayed_updates)),
                        p(&self.valid)?,
                        p(&s.planes)?,
                        p(&s.pfinv_w)?,
                        self.localspin_ptr(exec)?,
                        Arg::D(self.exchange_fraction),
                        self.dh_ptr(exec)?,
                        i(self.dh_tables.0),
                        i(self.dh_tables.1),
                    ]
                    .into_iter()
                    .chain(self.rbm_args(exec)?)
                    .chain([
                        Arg::I(i32::from(self.fsz)),
                        Arg::I(i32::from(self.spin_free)),
                        Arg::D(self.flip_fraction),
                        self.projected_tape
                            .as_ref()
                            .map_or(Arg::I(0), |t| i(t.words_per_move)),
                        Arg::I(self.projected_tape.as_ref().map_or(0, |t| t.path)),
                        Arg::I(self.weighted_moves),
                        self.history.as_ref().map_or(Ok(Arg::P(0)), p)?,
                        Arg::I(self.repair.enabled.into()),
                        Arg::I(self.repair.logging.into()),
                        Arg::D(self.guide_scale),
                    ])
                    .collect::<Vec<_>>(),
                )?;
                self.enqueue_rebuild(exec, &module)?;
            }
            exec.launch(
                module.function("interval_resident_complete")?,
                (g.walkers.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[p(&s.hop_off)?, i(hops), p(&self.error)?, i(g.walkers)],
            )?;
        }
        Ok(())
    }

    /// Immutable BackFlow metadata and the live optimizer parameter buffer.
    pub(crate) fn backflow_args(
        &self,
        exec: &RawExec<'_, '_>,
    ) -> tenferro_tensor::Result<[Arg; 2]> {
        self.backflow
            .as_ref()
            .map_or(Ok([Arg::P(0); 2]), |(tables, params)| {
                Ok([Arg::P(exec.ptr(tables)?), Arg::P(exec.ptr(params)?)])
            })
    }

    fn enqueue_complex_hops(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        hops: usize,
        rounds: usize,
        reset_accepts: bool,
        part: Option<split::ComplexHop<'_>>,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        let [bf_data, bf_params] = self.backflow_args(exec)?;
        let [rbm, rbmw, theta, nneuron] = self.rbm_args(exec)?;
        let backflow = self.backflow.is_some();
        let kernel = match (part.is_some(), complex_warp_updates(g)) {
            (true, true) => "interval_complex_split_hop_warp",
            (true, false) => "interval_complex_split_hop",
            (false, true) => "interval_complex_hop_warp",
            (false, false) => "interval_complex_hop",
        };
        let (tape, candidates, begin, end, consume) = match &part {
            Some(hop) => (
                Arg::P(hop.tape),
                p(hop.exchange)?,
                i(hop.owned.start),
                i(hop.owned.end),
                Arg::I(hop.consume.into()),
            ),
            None => (p(self.tape().0)?, Arg::P(0), i(0), i(g.nqp), i(0)),
        };
        // SAFETY: as enqueue_hops; the complex tables were allocated with two
        // FP64 lanes, and complex_shared_bytes was checked at setup. Split
        // launches use one validated packet and its own offset into the tape.
        unsafe {
            if part.is_none() {
                exec.zero_bytes(exec.ptr(&s.hop_off)?, g.walkers * 4)?;
            }
            if reset_accepts {
                exec.zero_bytes(exec.ptr(&self.total_accepts)?, g.walkers * 4)?;
            }
            for _ in 0..if backflow { 1 } else { rounds } {
                let args = [
                    p(&s.ele)?,
                    p(&s.occ)?,
                    p(&s.inv)?,
                    p(&s.pf)?,
                    p(&s.aw)?,
                    p(&s.logip)?,
                    p(&s.slater)?,
                    p(&s.weights)?,
                    p(&s.gutz)?,
                    p(&s.jast)?,
                    p(&s.params)?,
                    tape,
                    i(hops),
                    p(&s.hop_off)?,
                    i(g.n),
                    i(g.ne),
                    i(g.nsite),
                    i(g.nqp),
                    i(g.ngutz),
                    i(g.nproj),
                    p(&s.hops_done)?,
                    p(&s.rebuild)?,
                    p(&s.accepts)?,
                    p(&self.total_accepts)?,
                    p(&self.error)?,
                    p(&self.valid)?,
                    p(&s.planes)?,
                    p(&s.pfinv_w)?,
                    self.localspin_ptr(exec)?,
                    Arg::I(self.weighted_moves),
                    Arg::D(self.exchange_fraction),
                    self.dh_ptr(exec)?,
                    i(self.dh_tables.0),
                    i(self.dh_tables.1),
                    Arg::I(i32::from(self.fsz)),
                    Arg::I(i32::from(self.spin_free)),
                    Arg::D(self.flip_fraction),
                    bf_data,
                    bf_params,
                    i(self.tape().1),
                    Arg::I(self.projected_tape.as_ref().map_or(0, |t| t.path)),
                    rbm,
                    rbmw,
                    theta,
                    nneuron,
                    candidates,
                    begin,
                    end,
                    consume,
                ];
                let args = if part.is_some() {
                    &args[..]
                } else {
                    &args[..args.len() - 4]
                };
                exec.launch(
                    module.function(kernel)?,
                    (g.walkers as u32, 1, 1),
                    COMPLEX_THREADS,
                    complex_shared_bytes(g),
                    args,
                )?;
                if !backflow && part.as_ref().is_none_or(|hop| hop.consume) {
                    self.enqueue_rebuild(exec, module)?;
                }
            }
            if part.is_some() {
                return Ok(());
            }
            exec.launch(
                module.function("interval_resident_complete")?,
                (g.walkers.div_ceil(128) as u32, 1, 1),
                128,
                0,
                &[p(&s.hop_off)?, i(hops), p(&self.error)?, i(g.walkers)],
            )?;
        }
        Ok(())
    }

    /// Complex rebuild of every flagged walker: paired panels (n>=64) or the
    /// C-order reference on the device, followed by the validity commit.
    pub(crate) fn enqueue_complex_factor(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        rebuild: &DeviceBuffer,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        let (nt, shared) = crate::pfaffian::launch_geometry(g.n, 8, 2);
        let [bf_data, bf_params] = self.backflow_args(exec)?;
        // SAFETY: all buffers are sized for walkers*nqp complex planes.
        unsafe {
            exec.launch(
                module.function("interval_complex_factor")?,
                ((g.walkers * g.nqp) as u32, 1, 1),
                nt,
                shared,
                &[
                    p(rebuild)?,
                    p(&self.error)?,
                    p(&s.ele)?,
                    p(&s.slater)?,
                    p(&s.planes)?,
                    p(&s.pfinv_w)?,
                    p(&s.pfinv_out)?,
                    p(&s.pfinv_pf)?,
                    p(&s.pfinv_st)?,
                    i(g.n),
                    i(self.split()),
                    i(g.nsite),
                    i(g.nqp),
                    bf_data,
                    bf_params,
                    p(&s.occ)?,
                ],
            )?;
        }
        Ok(())
    }

    fn enqueue_complex_rebuild(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        self.enqueue_complex_factor(exec, module, &s.rebuild)?;
        // SAFETY: the factor stage wrote matching complex planes for the requested walkers.
        unsafe {
            exec.launch(
                module.function("interval_complex_commit")?,
                (g.walkers as u32, 1, 1),
                128,
                0,
                &[
                    p(&s.rebuild)?,
                    p(&self.error)?,
                    p(&s.pfinv_st)?,
                    p(&s.pfinv_out)?,
                    p(&s.pfinv_pf)?,
                    p(&s.weights)?,
                    p(&s.inv)?,
                    p(&s.pf)?,
                    p(&s.logip)?,
                    p(&s.aw)?,
                    p(&self.valid)?,
                    i(g.n),
                    i(g.nqp),
                    Arg::I(i32::from(self.backflow.is_some())),
                ],
            )?;
        }
        Ok(())
    }

    pub(crate) fn enqueue_rebuild(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        if self.sampler.complex {
            return self.enqueue_complex_rebuild(exec, module);
        }
        self.enqueue_real_factor(exec, module, &self.sampler.rebuild)?;
        self.commit_real(exec, module)
    }

    /// Factor the requested walkers in scratch without modifying the chain.
    pub(crate) fn enqueue_real_factor(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
        rebuild: &DeviceBuffer,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        let (nt, shared) = crate::pfaffian::launch_geometry(g.n, 8, 1);
        // SAFETY: all buffers and dimensions are owned/validated by this ensemble.
        unsafe {
            // The panel, diagonal and permutations share at most 48 KiB. Smaller
            // geometries retain the established generic path.
            let capacity = ((48 * 1024 - 12 * g.n) / (32 * g.n)).min(4);
            let paired = g.n >= 128 && capacity > 0;
            if paired {
                exec.launch(
                    module.function("interval_paired_factor")?,
                    ((g.walkers * g.nqp) as u32, 1, 1),
                    128,
                    (32 * g.n * capacity + 12 * g.n) as u32,
                    &[
                        p(rebuild)?,
                        p(&self.error)?,
                        p(&s.ele)?,
                        p(&s.slater)?,
                        p(&s.planes)?,
                        p(&s.pfinv_w)?,
                        p(&s.pfinv_out)?,
                        p(&s.pfinv_pf)?,
                        p(&s.pfinv_st)?,
                        i(g.n),
                        i(self.split()),
                        i(g.nsite),
                        i(g.nqp),
                        i(capacity),
                    ],
                )?;
                exec.launch(
                    module.function("interval_paired_fallback")?,
                    (g.walkers.div_ceil(128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        p(rebuild)?,
                        p(&s.pfinv_st)?,
                        p(&s.pfinv_pf)?,
                        p(&s.weights)?,
                        p(&self.fallback)?,
                        i(g.walkers),
                        i(g.nqp),
                    ],
                )?;
            }
            exec.launch(
                module.function("interval_resident_factor")?,
                ((g.walkers * g.nqp) as u32, 1, 1),
                nt,
                shared,
                &[
                    p(if paired { &self.fallback } else { rebuild })?,
                    p(&self.error)?,
                    p(&s.ele)?,
                    p(&s.slater)?,
                    p(&s.planes)?,
                    p(&s.pfinv_w)?,
                    p(&s.pfinv_out)?,
                    p(&s.pfinv_pf)?,
                    p(&s.pfinv_st)?,
                    i(g.n),
                    i(self.split()),
                    i(g.nsite),
                    i(g.nqp),
                    Arg::I(0),
                ],
            )?;
        }
        Ok(())
    }

    fn commit_real(
        &self,
        exec: &RawExec<'_, '_>,
        module: &RawModule,
    ) -> tenferro_tensor::Result<()> {
        let s = &self.sampler;
        let g = s.geom;
        let p = |b: &DeviceBuffer| exec.ptr(b).map(Arg::P);
        let i = |n: usize| Arg::I(n as i32);
        // SAFETY: enqueue_real_factor filled the flagged planes on this stream.
        unsafe {
            exec.launch(
                module.function("interval_resident_commit")?,
                (g.walkers as u32, 1, 1),
                128,
                0,
                &[
                    p(&s.rebuild)?,
                    p(&self.error)?,
                    p(&s.pfinv_st)?,
                    p(&s.pfinv_out)?,
                    p(&s.pfinv_pf)?,
                    p(&s.weights)?,
                    p(&s.inv)?,
                    p(&s.pf)?,
                    p(&s.logip)?,
                    p(&s.aw)?,
                    p(&self.valid)?,
                    i(g.n),
                    i(g.nqp),
                    self.history.as_ref().map_or(Ok(Arg::P(0)), p)?,
                    Arg::I(self.repair.enabled.into()),
                    Arg::D(self.guide_scale),
                ],
            )?;
        }
        Ok(())
    }

    /// One four-byte read at an explicit observation boundary. Error is sticky;
    /// a failed ensemble cannot silently resume and publish partial results.
    pub fn status<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> Result<Option<ResidentFailure>, String> {
        let mut error = [0i32];
        with_raw_exec(backend, "mvmc.resident.status", |exec| {
            // SAFETY: one i32 status word.
            unsafe { exec.download(&mut error, exec.ptr(&self.error)?) }
        })
        .map_err(|e| e.to_string())?;
        Ok(ResidentFailure::from_status(error[0]))
    }

    /// [`Self::status`] as a hard error for result boundaries.
    pub fn check_status<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<(), String> {
        match self.status(backend)? {
            Some(failure) => Err(format!("resident interval failed: {failure}")),
            None => Ok(()),
        }
    }

    /// Explicit diagnostic/result boundary; ordinary sampling keeps these resident.
    pub fn snapshot<B: Engine + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> Result<IntervalResults, String> {
        self.check_status(backend)?;
        self.sampler.download_all(backend)
    }

    /// Download acceptance counts of the most recent call, for parity/diagnostics.
    pub fn accepted<B: Engine + ?Sized>(&mut self, backend: &mut B) -> Result<Vec<i32>, String> {
        self.check_status(backend)?;
        let mut out = vec![0i32; self.sampler.geom.walkers];
        with_raw_exec(backend, "mvmc.resident.accepted", |exec| {
            // SAFETY: one i32 per walker.
            unsafe { exec.download(&mut out, exec.ptr(&self.total_accepts)?) }
        })
        .map_err(|e| e.to_string())?;
        Ok(out)
    }
}

/// Threads per block of the complex sampler (four warps).
pub(crate) const COMPLEX_THREADS: u32 = 128;

fn complex_update_shared_bytes(g: IntervalGeometry, groups: usize) -> usize {
    ((g.n + 1) & !1) * 4 + (g.nqp + 3 * groups * g.n) * 16 + 8 * 4
}

fn complex_warp_updates(g: IntervalGeometry) -> bool {
    // On sm_86 the baseline kernel is register-limited to three blocks/SM.
    // A 32 KiB dynamic budget fits those blocks in its 100 KiB shared store,
    // leaves room for static scratch, and preserves the old large-QP route.
    (64..=128).contains(&g.n)
        && g.nqp >= COMPLEX_THREADS as usize / 32
        && complex_update_shared_bytes(g, COMPLEX_THREADS as usize / 32) <= 32 * 1024
}

/// Dynamic shared bytes of `interval_complex_hop`: aligned n ints, nqp complex
/// candidate Pfaffians, 3n complex vectors per update group and 8 ints.
pub(crate) fn complex_shared_bytes(g: IntervalGeometry) -> u32 {
    let groups = if complex_warp_updates(g) {
        COMPLEX_THREADS as usize / 32
    } else {
        1
    };
    complex_update_shared_bytes(g, groups) as u32
}

// Four warps balance QP cooperation with the number of resident walker blocks.
// The ratio scratch is reused by updates; the four queued sites follow mvw[8].
fn launch_geometry(g: IntervalGeometry) -> (u32, usize, u32) {
    let threads = g.block().min(128);
    let mut groups = g.qp_groups().min(threads as usize / 32);
    loop {
        let scratch = (threads as usize / 32).min(g.nqp).max(4 * groups) * g.n;
        let shared = ((g.n + 1) & !1) * 4 + (g.nqp + 1 + scratch + groups) * 8 + 12 * 4;
        if shared <= 48 * 1024 || groups == 1 {
            return (threads, groups, shared as u32);
        }
        groups /= 2;
    }
}

fn validate(g: IntervalGeometry, h: &IntervalHost<'_>, hops: usize) -> Result<(), String> {
    let fail = || "invalid resident interval dimensions or initial state".to_string();
    if g.walkers == 0
        || g.ne == 0
        || g.nqp == 0
        || g.nqp > 48 * 1024 / 8
        || g.ne > g.nsite
        || Some(g.n) != g.ne.checked_mul(2)
        || g.ngutz > g.nproj
        || g.n > crate::pfaffian::MAX_N
        || g.nsite > (i32::MAX as usize / 2)
        || [g.walkers, g.n, g.nsite, g.nqp, g.nproj, hops]
            .iter()
            .any(|&v| v > i32::MAX as usize)
    {
        return Err(fail());
    }
    let product = |dims: &[usize]| {
        dims.iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(fail)
    };
    let wn = product(&[g.walkers, g.n])?;
    let wq = product(&[g.walkers, g.nqp])?;
    let inverse = product(&[wq, g.n, g.n])?;
    let slater = product(&[g.nqp, 2, g.nsite, 2, g.nsite])?;
    if g.shared_bytes() > 48 * 1024 || launch_geometry(g).2 > 48 * 1024 {
        return Err("resident interval exceeds the CUDA shared-memory limit".into());
    }
    for len in [inverse, slater] {
        product(&[len, 8])?;
    }
    if wq > i32::MAX as usize
        || h.ele.len() != wn
        || h.inv.len() != inverse
        || h.pf.len() != wq
        || h.slater.len() != slater
        || h.weights.len() != g.nqp
        || h.gutz.len() != g.nsite
        || h.jast.len() != product(&[g.nsite, g.nsite])?
        || h.params.len() < g.nproj
        || h.params.len() > g.nproj.max(1)
        || h.gutz.iter().any(|&v| v < -1 || v >= g.ngutz as i32)
        || h.jast
            .iter()
            .enumerate()
            .any(|(i, &v)| !(i == 0 && v == -2) && (v < -1 || v >= (g.nproj - g.ngutz) as i32))
    {
        return Err(fail());
    }
    for spin in h.ele.chunks_exact(g.ne) {
        let mut seen = vec![false; g.nsite];
        for &site in spin {
            if site < 0 || site as usize >= g.nsite || seen[site as usize] {
                return Err(fail());
            }
            seen[site as usize] = true;
        }
    }
    if h.inv
        .iter()
        .chain(h.slater)
        .chain(h.params)
        .chain(h.weights)
        .any(|v| !v.is_finite())
        || h.pf.iter().any(|v| !v.is_finite() || *v == 0.0)
        || h.pf.chunks_exact(g.nqp).any(|pf| {
            let ip = pf.iter().zip(h.weights).fold(0.0, |ip, (p, w)| ip + p * w);
            !ip.is_finite() || ip == 0.0
        })
    {
        return Err(
            "resident interval requires finite initial tables and nonzero amplitudes".into(),
        );
    }
    Ok(())
}
