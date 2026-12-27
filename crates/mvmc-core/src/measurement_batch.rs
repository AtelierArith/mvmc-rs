//! Sample-batched measurement staging (issue #422, design: `docs/design/gpu-readiness.md` 5.5).
//!
//! The measurement loop of `VMCMainCal` (C `vmccal.c`) visits the `NVMCSample` saved
//! configurations of a chain. Each visit first builds the Pfaffian/inverse tables
//! (`CalculateMAll`) and then consumes them (IP, local energy, Slater derivative, O store).
//! The table construction of one sample does not depend on any other sample, so the loop is
//! restructured into batches of `B` samples:
//!
//! 1. **stage A (batched)**: `CalculateMAll` for the `B` samples, each result kept in its own
//!    batch slot ([`TableSet`]);
//! 2. **stage B (in sample order)**: for each sample of the batch, the slot's tables are
//!    swapped into the state's working tables (a pointer swap, no copy) and the unchanged
//!    per-sample consumers run.
//!
//! Stage B keeps the C accumulation order (energy, `HO`, `OO`, Green sums are all
//! sample-ordered sums), and no RNG is involved. The slot exchange preserves every
//! stored bit, including the pad of each inverse plane.
//! `B = 1` is exactly the former serial order.
//!
//! # Buffers
//!
//! The slots keep the working layout `[n*n + 1, NQP]` per sample, so the consumers read them in
//! place. The workspace is owned by the optimization state; slots grow to the largest batch
//! seen and are reused across SR steps. A batch costs one extra table set per slot, about one
//! quarter of the Slater table (`(2 Nsite)^2 * NQP`) at half filling.
//! `MVMC_RS_MEASURE_BATCH=<B>` overrides the batch size (an explicit value is not capped).
//!
//! # Stage A (issues #422, #785)
//!
//! Real, non-FSZ stage A assembles the skew-symmetric planes of the whole batch
//! (`[n, n, NQP * B]`, the exact formula of `assemble_inv_m_real`, `X[msj, msi] = -S[rsi, rsj]`)
//! and makes one call to [`pfaffian_inverse_in_place`]. The stored table is mVMC's
//! `invM = -X^-1`, and `pf` is stored unchanged. A failed plane (zero pivot, non-finite
//! Pfaffian, all-zero plane, out-of-range site) fails the whole sample, as a failing
//! `calc_m_all_real` does. Both paths use the same real rebuild dispatch.
//! Complex and FSZ samples call the `calc_m_all_*` kernels per sample.
//!
//! # Coverage
//!
//! All measurement modes use the batched pipeline: real, complex, FSZ real/complex, with
//! Doublon-Holon, RBM, OptTrans, PhysCal Green functions and Lanczos. Stage B is per-sample
//! (local energy, Green functions and the Slater derivative consume mutable shared state) and
//! runs in [`TenferroMeasurement`](crate::TenferroMeasurement).

use num_complex::Complex64;
use tenferro_tensor::TensorScalar;

use crate::batched_pfaffian::{pfaffian_inverse_in_place, PlaneOutcome};
use crate::state::{InvMColMajor, SlaterElmFlat};

/// Largest default number of samples per batch (issue #519).
const MAX_DEFAULT_BATCH: usize = 16;

static OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Process-wide batch-size override (`None` restores the environment/default).
///
/// Intended for tests that sweep batch sizes inside one process; zero is treated as `None`.
pub fn set_measurement_batch_size_override(size: Option<usize>) {
    OVERRIDE.store(size.unwrap_or(0), std::sync::atomic::Ordering::SeqCst);
}

fn explicit_batch_size() -> Option<usize> {
    match OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        0 => std::env::var("MVMC_RS_MEASURE_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0),
        v => Some(v),
    }
}

/// Batch size for a chain with `n_samples` saved configurations: enough independent planes to
/// occupy the workers, and at least two samples to amortize dispatch. Explicit environment and
/// test overrides have priority. The output does not depend on it.
pub(crate) fn resolve_batch_size(n_samples: usize, n_qp: usize) -> usize {
    let workers = crate::threading::inner_thread_config().threads;
    let default = workers.div_ceil(n_qp.max(1)).clamp(2, MAX_DEFAULT_BATCH);
    explicit_batch_size()
        .unwrap_or(default)
        .min(n_samples.max(1))
}

use crate::pfaffian::{CalcMAllError, MIN_ABS2};

/// Stage A of the real, non-FSZ measurement.
///
/// `active` lists the batch slots that need tables (their `ele_idx` rows are filled). One
/// batched call evaluates all `active.len() * n_qp` planes (plane `a * n_qp + qp`). On return
/// every active slot is [`SlotStatus::Ready`] with its tables in the working layout
/// (`invM = -X^-1`, `pf`), or [`SlotStatus::Failed`] when any of its planes failed, like a
/// failing `calc_m_all_real`.
pub fn stage_a_pfaffian(
    slater: &SlaterElmFlat<f64>,
    batch: &mut MeasurementBatchWorkspace,
    active: &[usize],
    n_site: usize,
    n_elec: usize,
    n_qp: usize,
) {
    let n = 2 * n_elec;
    let nn = n * n;
    if active.is_empty() {
        return;
    }
    if n == 0 || n_qp == 0 {
        for &slot in active {
            batch.status[slot] = SlotStatus::Failed(CalcMAllError::InputShape {
                reason: "empty measurement",
            });
        }
        return;
    }
    let mut x = std::mem::take(&mut batch.stage_x);
    let assembled = assemble_planes(slater, &batch.ele_idx, active, n_site, n_elec, n_qp, &mut x);
    let out = pfaffian_inverse_in_place(&mut x, n, assembled.len());
    for (a, &slot) in active.iter().enumerate() {
        let failure = (0..n_qp).find_map(|qp| {
            let plane = a * n_qp + qp;
            assembled[plane].or_else(|| match out.outcome[plane] {
                PlaneOutcome::Ok => None,
                PlaneOutcome::ZeroPivot { row } => Some(CalcMAllError::ZeroPivot { qp, info: row }),
                PlaneOutcome::NonFinite => Some(CalcMAllError::NonFinitePfaffian { qp }),
            })
        });
        if let Some(error) = failure {
            batch.status[slot] = SlotStatus::Failed(error);
            continue;
        }
        let set = &mut batch.real[slot];
        let stride = set.inv.qp_stride();
        set.inv.overwrite_matrices(|inverse_storage| {
            crate::threading::for_each_chunk_pair_mut(
                inverse_storage,
                stride,
                &mut set.pf,
                1,
                crate::threading::scaled_cost_ns(n, nn),
                |qp, inverse, pf| {
                    let p = a * n_qp + qp;
                    // mVMC invM = -X^-1; leave each plane's pad slot untouched.
                    for (dst, &v) in inverse[..nn].iter_mut().zip(&x[p * nn..(p + 1) * nn]) {
                        *dst = -v;
                    }
                    pf[0] = out.pf[p];
                },
            )
        });
        batch.status[slot] = SlotStatus::Ready;
    }
    batch.stage_x = x;
}

/// Assemble the planes `X[msj, msi] = -S[rsi, rsj]` of the `active` slots into `x`
/// (`[n, n, NQP * B]`) and report which are usable. A plane with an out-of-range site is
/// zeroed.
fn assemble_planes(
    slater: &SlaterElmFlat<f64>,
    ele_idx: &[i64],
    active: &[usize],
    n_site: usize,
    n_elec: usize,
    n_qp: usize,
    x: &mut Vec<f64>,
) -> Vec<Option<CalcMAllError>> {
    let n = 2 * n_elec;
    let n2 = 2 * n_site;
    let nn = n * n;
    let planes = active.len() * n_qp;
    // Grow only: `clear` + `resize` re-zeroed the whole `nn * planes` buffer on every batch even
    // though every valid plane is overwritten below. Reuse the retained capacity, zero only the
    // planes of invalid samples (which the factorization still reads).
    let x_len = nn * planes;
    if x.len() < x_len {
        x.resize(x_len, 0.0);
    } else {
        x.truncate(x_len);
    }
    // Each sample/QP plane is independent. Reuse the production real-plane
    // assembler, including its all-zero threshold, on disjoint output windows.
    // Invalid electron sites must zero the whole plane before the factorization reads
    // it, matching the former sample-first serial loop (#586).
    let mut assembled = vec![None; planes];
    crate::threading::for_each_chunk_pair_mut(
        x,
        nn,
        &mut assembled,
        1,
        crate::threading::scaled_cost_ns(n, 4 * nn),
        |plane_index, plane, valid| {
            let sample = plane_index / n_qp;
            let qp = plane_index % n_qp;
            let slot = active[sample];
            let ele = &ele_idx[slot * n..(slot + 1) * n];
            valid[0] = match crate::pfaffian::assemble_inv_m_real_plane(
                qp, ele, slater, plane, n_site, n_elec, n, n2,
            ) {
                Ok(fused_max) => {
                    let maximum =
                        fused_max.unwrap_or_else(|| crate::pfaffian::max_abs2_real(plane));
                    let too_small = maximum < MIN_ABS2;
                    too_small.then_some(CalcMAllError::AllZero { qp })
                }
                Err(error) => {
                    plane.fill(0.0);
                    Some(error)
                }
            };
        },
    );
    assembled
}

/// One batch slot: the inverse table and Pfaffians of one saved configuration, in the CPU
/// working layout (`[n*n + 1, NQP]` and `[NQP]`), swappable with the state's tables.
#[derive(Debug)]
pub struct TableSet<T> {
    /// Inverse planes (column-major, with the per-QP pad slot).
    pub inv: InvMColMajor<T>,
    /// One Pfaffian per QP plane.
    pub pf: Vec<T>,
}

impl<T: TensorScalar + Default + Copy> TableSet<T> {
    fn new(n_qp: usize, n_size: usize) -> Self {
        Self {
            inv: InvMColMajor::zeros(n_qp, n_size / 2),
            pf: vec![T::default(); n_qp],
        }
    }

    /// Exchange this slot's tables with the state's working tables.
    pub fn swap_with(&mut self, inv: &mut InvMColMajor<T>, pf: &mut Vec<T>) {
        std::mem::swap(&mut self.inv, inv);
        std::mem::swap(&mut self.pf, pf);
    }
}

/// Grow the slots to `capacity` tables of the given shape (shape changes rebuild them).
fn ensure_slots<T: TensorScalar + Default + Copy>(
    slots: &mut Vec<TableSet<T>>,
    n_qp: usize,
    n_size: usize,
    capacity: usize,
) {
    if slots
        .first()
        .is_some_and(|s| s.inv.n_qp_full() != n_qp || s.inv.n_size() != n_size)
    {
        slots.clear();
    }
    while slots.len() < capacity {
        slots.push(TableSet::new(n_qp, n_size));
    }
}

/// Outcome of stage A for one batch slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotStatus {
    /// Saved configuration is empty/invalid, no table was built.
    Skipped,
    /// `CalculateMAll` failed (C `info != 0`): the sample is not measured.
    Failed(CalcMAllError),
    /// Tables are stored in the batch.
    Ready,
}

/// Reusable batched measurement buffers, owned by the optimization state.
#[derive(Debug, Default)]
pub struct MeasurementBatchWorkspace {
    /// Real-mode slots (also used for real FSZ).
    pub real: Vec<TableSet<f64>>,
    /// Complex-mode slots.
    pub complex: Vec<TableSet<Complex64>>,
    /// Electron sites `[n, B]`.
    pub ele_idx: Vec<i64>,
    /// Stage-A outcome per slot.
    pub status: Vec<SlotStatus>,
    /// Reusable `[n, n, NQP * B]` plane buffer of stage A.
    pub stage_x: Vec<f64>,
}

impl MeasurementBatchWorkspace {
    /// Size the buffers needed by the selected mode for `capacity` samples.
    pub fn configure(&mut self, n: usize, n_qp: usize, capacity: usize, all_complex: bool) {
        if all_complex {
            ensure_slots(&mut self.complex, n_qp, n, capacity);
        } else {
            ensure_slots(&mut self.real, n_qp, n, capacity);
        }
        if self.ele_idx.len() < n * capacity {
            self.ele_idx.resize(n * capacity, 0);
        }
        self.status.clear();
        self.status.resize(capacity, SlotStatus::Skipped);
    }

    /// Electron sites of batch slot `slot`.
    pub fn ele_idx(&self, slot: usize, n: usize) -> &[i64] {
        &self.ele_idx[slot * n..(slot + 1) * n]
    }

    /// Total bytes retained by the workspace buffers.
    pub fn retained_bytes(&self) -> usize {
        let slot_bytes = |len: usize, pf: usize, elem: usize| (len + pf) * elem;
        let real: usize = self
            .real
            .iter()
            .map(|s| slot_bytes(s.inv.len(), s.pf.len(), std::mem::size_of::<f64>()))
            .sum();
        let complex: usize = self
            .complex
            .iter()
            .map(|s| slot_bytes(s.inv.len(), s.pf.len(), std::mem::size_of::<Complex64>()))
            .sum();
        real + complex
            + self.ele_idx.len() * std::mem::size_of::<i64>()
            + self.stage_x.len() * std::mem::size_of::<f64>()
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    #[test]
    fn workspace_grows_to_largest_shape_and_reuses_buffers() {
        let mut ws = MeasurementBatchWorkspace::default();
        ws.configure(8, 4, 4, false);
        let big = ws.retained_bytes();
        assert!(big > 0);
        // A smaller request keeps the already-grown slots (n = 8 is not a valid 2*Ne shape
        // change here: the same shape is requested again).
        ws.configure(8, 4, 2, false);
        assert_eq!(ws.retained_bytes(), big);
        ws.configure(8, 4, 4, false);
        assert_eq!(ws.retained_bytes(), big);
    }

    #[test]
    fn batch_size_is_clamped_to_sample_count() {
        assert_eq!(resolve_batch_size(0, 8), 1);
        assert!(resolve_batch_size(2, 8) <= 2);
    }

    use crate::state::ThreadedPfaPackWorkspace;

    fn skew_slater(n_qp: usize, n_site: usize) -> SlaterElmFlat<f64> {
        let n2 = 2 * n_site;
        let mut slater = SlaterElmFlat::<f64>::zeros(n_qp, n_site);
        let mut state = 12345u64;
        for qp in 0..n_qp {
            let plane = slater.qp_slice_mut(qp);
            for i in 0..n2 {
                for j in 0..i {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                    plane[i + n2 * j] = v;
                    plane[j + n2 * i] = -v;
                }
            }
        }
        slater
    }

    fn setup(n_elec: usize, n_qp: usize, configs: &[Vec<i64>]) -> MeasurementBatchWorkspace {
        let mut batch = MeasurementBatchWorkspace::default();
        batch.configure(2 * n_elec, n_qp, configs.len(), false);
        for (slot, ele) in configs.iter().enumerate() {
            batch.ele_idx[slot * 2 * n_elec..(slot + 1) * 2 * n_elec].copy_from_slice(ele);
            batch.status[slot] = SlotStatus::Ready;
        }
        batch
    }

    #[test]
    fn stage_a_rebuilds_only_active_matrices_and_preserves_each_qp_pad() {
        // Slot, QP and electron counts are distinct. A reused, partially filled
        // batch must leave the inactive slot and *every* pad untouched.
        let mut batch = setup(2, 3, &[vec![0, 2, 1, 3], vec![3, 1, 0, 2]]);
        let slater = skew_slater(3, 4);
        // Use distinct quiet NaN payloads as opaque padding markers.
        let pads = [[0, 1, 2], [3, 4, 5]].map(|slot| slot.map(|i| 0x7ff8_0000_0000_0100 + i));
        for (set, pad) in batch.real.iter_mut().zip(pads) {
            for (qp, bits) in pad.into_iter().enumerate() {
                set.inv.set_pad_slot(qp, f64::from_bits(bits));
            }
        }
        batch.real[0].inv.set(2, 1, 3, -0.0);
        batch.real[0].pf[2] = -0.0;
        batch.status.fill(SlotStatus::Skipped);
        stage_a_pfaffian(&slater, &mut batch, &[1], 4, 2, 3);
        assert_eq!(batch.status, [SlotStatus::Skipped, SlotStatus::Ready]);
        assert_eq!(
            batch.real[0].inv.get(2, 1, 3).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(batch.real[0].pf[2].to_bits(), (-0.0_f64).to_bits());
        for (set, pad) in batch.real.iter().zip(pads) {
            for (qp, bits) in pad.into_iter().enumerate() {
                // Inspect the raw column boundary independently of the setter.
                assert_eq!(set.inv.as_slice()[16 + 17 * qp].to_bits(), bits);
            }
        }
    }

    #[test]
    fn stage_a_matches_calc_m_all_real_and_applies_the_invm_sign() {
        let (n_site, n_elec, n_qp) = (4usize, 2usize, 3usize);
        let slater = skew_slater(n_qp, n_site);
        let configs = vec![vec![0, 2, 1, 3], vec![3, 1, 0, 2]];
        let mut batch = setup(n_elec, n_qp, &configs);
        stage_a_pfaffian(&slater, &mut batch, &[0, 1], n_site, n_elec, n_qp);
        let pool = ThreadedPfaPackWorkspace::new(2 * n_elec, 1);
        for (slot, ele) in configs.iter().enumerate() {
            assert_eq!(batch.status[slot], SlotStatus::Ready);
            let mut inv = InvMColMajor::<f64>::zeros(n_qp, n_elec);
            let mut pf = vec![0.0; n_qp];
            crate::pfaffian::calc_m_all_real(
                ele, &slater, &mut inv, &mut pf, 0, n_qp, n_site, n_elec, &pool,
            )
            .unwrap();
            for qp in 0..n_qp {
                assert_eq!(batch.real[slot].pf[qp], pf[qp]);
                assert_eq!(
                    batch.real[slot].inv.qp_matrix_slice(qp),
                    inv.qp_matrix_slice(qp),
                    "slot {slot} qp {qp}"
                );
            }
        }
    }

    /// A singular plane (row and column 3 of QP 1 are zero, read only by sample 1) fails its
    /// sample, as `calc_m_all_real` does, and no other.
    #[test]
    fn stage_a_failure_of_one_plane_fails_only_its_sample() {
        let (n_site, n_elec, n_qp) = (4usize, 2usize, 2usize);
        let mut slater = skew_slater(n_qp, n_site);
        let n2 = 2 * n_site;
        let plane = slater.qp_slice_mut(1);
        for k in 0..n2 {
            plane[3 * n2 + k] = 0.0;
            plane[k * n2 + 3] = 0.0;
        }
        let configs = vec![vec![0, 2, 1, 3], vec![3, 1, 0, 2], vec![0, 1, 0, 1]];
        let mut batch = setup(n_elec, n_qp, &configs);
        stage_a_pfaffian(&slater, &mut batch, &[0, 1, 2], n_site, n_elec, n_qp);
        assert_eq!(batch.status[0], SlotStatus::Ready);
        assert_eq!(batch.status[2], SlotStatus::Ready);
        let pool = ThreadedPfaPackWorkspace::new(2 * n_elec, 1);
        let mut inv = InvMColMajor::<f64>::zeros(n_qp, n_elec);
        let mut pf = vec![0.0; n_qp];
        let error = crate::pfaffian::calc_m_all_real(
            &configs[1],
            &slater,
            &mut inv,
            &mut pf,
            0,
            n_qp,
            n_site,
            n_elec,
            &pool,
        )
        .unwrap_err();
        assert_eq!(batch.status[1], SlotStatus::Failed(error));
    }

    #[test]
    fn first_failed_qp_supplies_the_repair_info() {
        use crate::sampling::repair::{DriftRecord, RepairSettings, SamplerRepair};
        let mut slater = skew_slater(3, 4);
        let plane = slater.qp_slice_mut(1);
        plane.fill(0.);
        plane[8] = 2.;
        plane[1] = -2.;
        // A later all-zero QP must not override the pivot failure.
        slater.qp_slice_mut(2).fill(0.);
        let mut batch = setup(2, 3, &[vec![0, 1, 0, 1]]);
        stage_a_pfaffian(&slater, &mut batch, &[0], 4, 2, 3);
        let SlotStatus::Failed(error) = batch.status[0] else {
            panic!("expected singular plane")
        };
        assert_eq!(error, CalcMAllError::ZeroPivot { qp: 1, info: 3 });
        let mut repair = SamplerRepair::new(
            RepairSettings {
                enabled: true,
                logging: true,
            },
            3,
        )
        .unwrap();
        repair.measure_factor_failure(0, crate::run::calc_m_all_c_info(&error));
        assert!(matches!(repair.pending_records(), [DriftRecord::Event(event)] if event.info == 3));
    }

    /// Planes are assembled sample by sample, QP by QP, in `active` order, and a plane with an
    /// invalid site is zeroed.
    #[test]
    fn planes_follow_the_active_order_and_invalid_sites_zero_their_plane() {
        let mut slater = SlaterElmFlat::<f64>::zeros(3, 4);
        for qp in 0..3 {
            for row in 0..8 {
                for col in row + 1..8 {
                    let value = (100 * (qp + 1) + 10 * row + col + 1) as f64;
                    slater.set(qp, row, col, value);
                    slater.set(qp, col, row, -value);
                }
            }
        }
        let ele_idx = [
            0, 2, 1, 3, // slot 0 -> source indices 0,2,5,7
            0, 1, 2, 3, // inactive slot 1
            -1, 1, 0, 2, // invalid slot 2
            3, 1, 0, 2, // slot 3 -> source indices 3,1,4,6
        ];
        // Deliberately non-contiguous and reversed active slots.
        let mut x = vec![f64::NAN; 7];
        let usable = assemble_planes(&slater, &ele_idx, &[3, 2, 0], 4, 2, 3, &mut x);
        assert_eq!(
            usable.iter().map(Option::is_none).collect::<Vec<_>>(),
            [true, true, true, false, false, false, true, true, true]
        );
        // Independently enumerated column-major source submatrices. Each subsequent QP adds
        // 100 in magnitude.
        let first: [f64; 16] = [
            0.0, 114.0, -135.0, -137.0, -114.0, 0.0, -115.0, -117.0, 135.0, 115.0, 0.0, -147.0,
            137.0, 117.0, 147.0, 0.0,
        ];
        let last: [f64; 16] = [
            0.0, -103.0, -106.0, -108.0, 103.0, 0.0, -126.0, -128.0, 106.0, 126.0, 0.0, -158.0,
            108.0, 128.0, 158.0, 0.0,
        ];
        let mut expected: Vec<f64> = Vec::new();
        for base in [first, [0.0; 16], last] {
            for qp in 0..3 {
                expected.extend(base.map(|v| {
                    v + if v == 0.0 {
                        0.0
                    } else {
                        v.signum() * 100.0 * qp as f64
                    }
                }));
            }
        }
        assert_eq!(x, expected);
    }
}
