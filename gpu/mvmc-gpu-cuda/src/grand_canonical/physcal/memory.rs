//! Simultaneously live buffers during ordinary GC measurement (#1194).
use super::{invalid, ExpertModeData, Plan, Result};
use crate::grand_canonical::sr::Dense;
use tenferro_tensor::Error;

/// With a fixed sample count, only startup and warmup scale with walkers.
/// Replay reserves the entire run, XORWOW refills the slab each iteration.
pub(super) struct Tape {
    startup: usize,
    sample: usize,
}

impl Tape {
    pub(super) fn new(
        plan: &Plan,
        per_move: usize,
        startup: usize,
        repeats: usize,
    ) -> Result<Self> {
        let overflow = || invalid("GC random tape too large");
        let sweep = plan.steps.checked_mul(per_move).ok_or_else(overflow)?;
        let startup = sweep
            .checked_mul(plan.warm.max(1))
            .and_then(|n| n.checked_add(startup))
            .and_then(|n| n.checked_mul(repeats))
            .ok_or_else(overflow)?;
        let sample = sweep.checked_mul(repeats).ok_or_else(overflow)?;
        Ok(Self { startup, sample })
    }

    fn words(&self, saved: usize, walkers: usize) -> Result<usize> {
        self.sample
            .checked_mul(saved)
            .and_then(|n| n.checked_add(self.startup))
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(|| invalid("GC random tape too large"))?
            .checked_mul(walkers)
            .filter(|&n| n <= isize::MAX as usize / 4)
            .ok_or_else(|| invalid("GC random tape allocation overflow"))
    }
}

struct Budget {
    fixed: u128,
    walker: u128,
}

impl Budget {
    // The largest divisor below the byte limit also minimizes tape length
    // per walker. If that column overflows, no smaller divisor can work.
    fn largest(&self, free: usize, samples: usize, tape: &Tape) -> usize {
        let limit = ((free as u128).saturating_sub(self.fixed) / self.walker) as usize;
        let mut best = 0;
        for d in 1..=limit.min(samples.isqrt()) {
            if samples.is_multiple_of(d) {
                if samples / d <= limit {
                    best = samples / d;
                    break;
                }
                best = d;
            }
        }
        if best > 0 && tape.words(samples / best, best).is_ok() {
            best
        } else {
            0
        }
    }
}

impl Plan {
    pub(super) fn measurement_shape(&self, data: &ExpertModeData) -> (usize, usize) {
        let fields = 7 + 2 * (self.nop - self.nh) + usize::from(data.modpara.reweight == 1);
        let local = if data.green_two_ex_indices.is_empty() {
            0
        } else {
            data.green_one_terms.len()
        };
        (fields, local)
    }

    pub(super) fn preflight(
        &self,
        data: &ExpertModeData,
        tape: Tape,
        sectors: usize,
        free: usize,
    ) -> Result<usize> {
        let words = tape.words(self.saved, self.walkers)?;
        let samples = self.saved * self.walkers;
        let p = &data.modpara;
        let width = 2 * self.sites as u128;
        let planes = p.nmp_trans.unsigned_abs() as u128 * p.nsp_gauss_leg as u128;
        let proj = data.projection_layout().n_proj as u128;
        let (fields, local) = self.measurement_shape(data);
        // Ordered lists and occupations for both configurations. Moves,
        // probabilities, decisions, four proposal words, cursor and fresh flag.
        let mut walker = 8 * (1 + 2 * width) + 12 + 16 + 4 + 16 + 4 + 4;
        // Endpoint complex scratch, projection differences and five outputs.
        walker += 16 * width * (width + 2) + 4 * proj + 40;
        if p.nsplit_size == 2 && planes > 1 {
            walker += 32 * planes;
        }
        walker += 8 * (fields + 2 * local) as u128 + 4 * tape.startup as u128;

        // Spin sectors, fresh counter, operators, sample tape, Slater planes,
        // quadrature weights, parameters, reduced measurements and error flag.
        let mut fixed = 4 * (sectors + 1 + self.ops.len()) as u128
            + 16 * self.coefficients.len() as u128
            + 4 * tape.sample as u128 * samples as u128
            + 16 * planes * (width * width + 1)
            + 8 * proj
            + 8 * (fields + 1) as u128
            + 4;
        if p.vmc_calc_mode == 0 {
            let dim = Dense::dimension(data)? as u128;
            walker += Dense::cofactor_bytes(width as usize) as u128;
            // Derivative map, scale, derivative and energy rows, Gram, HO, means.
            fixed += 12 * planes * width * width
                + 8 * (2 * samples as u128 * (dim + 1) + dim * dim + 2 * dim + 1);
            if p.reweight == 1 {
                fixed += 8 * (samples as u128 + 1);
            }
            if p.nsplit_size == 2 && samples > 1 {
                let peer = mvmc_core::parallel::partition_range(samples, 2, 1);
                fixed +=
                    8 * (1 + peer.len() as u128 * (2 * (dim + 1) + u128::from(p.reweight == 1)));
            }
        }
        const OP: &str = "GC memory preflight";
        let required = fixed + self.walkers as u128 * walker;
        if required > free as u128 {
            let max = Budget { fixed, walker }.largest(free, samples, &tape);
            return Err(Error::backend_failure(OP, format!(
                "CUDA out of memory: {} walkers, {} sites, QP planes={planes}, {samples} samples require at least {required} bytes, {free} bytes free. Largest walker count dividing NVMCSample within this budget: {max} (additional workspaces excluded)",
                self.walkers, self.sites
            )));
        }
        Ok(words)
    }
}

#[test]
fn gc_memory_preflight_checks_each_device_above_four_gib() {
    let mut data = ExpertModeData::new();
    let p = &mut data.modpara;
    p.grand_canonical = true;
    p.vmc_calc_mode = 1;
    p.nsite = 4096;
    p.nvmc_sample = 12;
    p.nvmc_interval = 1;
    p.nvmc_warmup = 0;
    p.nsplit_size = 2;
    p.nmp_trans = 1;
    p.nsp_gauss_leg = 3;
    p.nex_update_path = 0;
    data.para_qp_trans = vec![num_complex::Complex64::ONE];
    let plan = Plan::sampling(&data, super::GcSampling::Xorwow { walkers: 4 }).unwrap();
    let check = |free| plan.preflight(&data, Tape::new(&plan, 4, 8, 1).unwrap(), 2, free);

    // Three 8192² complex planes plus fixed tables, four chains with one
    // scratch plane each. The budget check allocates no device memory.
    let required = 3_222_012_036 + 4 * 1_074_200_864;
    assert_eq!(check(required).unwrap(), 4 * (8 + 4 * 4096 * 4));
    let error = check(required - 1).unwrap_err();
    assert!(matches!(
        error,
        Error::BackendFailure {
            op: "GC memory preflight",
            ..
        }
    ));
    let message = error.to_string();
    let free = required - 1;
    assert!(
        message.contains(&format!("{required} bytes, {free} bytes free")),
        "{message}"
    );
    assert!(message.contains("within this budget: 3 ("), "{message}");
    assert!(check(0)
        .unwrap_err()
        .to_string()
        .contains("within this budget: 0 ("));
}

#[test]
fn gc_budget_checks_divisors_and_tape_limits() {
    let budget = Budget {
        fixed: 200,
        walker: 10,
    };
    let tape = Tape {
        startup: 3,
        sample: 5,
    };
    assert_eq!(tape.words(4, 3).unwrap(), 69);
    for samples in 1usize..=100 {
        for limit in 0..=samples {
            let expected = (1..=limit)
                .rev()
                .find(|n| samples.is_multiple_of(*n))
                .unwrap_or(0);
            assert_eq!(
                budget.largest(200 + 10 * limit + 9, samples, &tape),
                expected
            );
        }
    }
    assert_eq!(budget.largest(199, 12, &tape), 0);
    let long = Tape {
        startup: i32::MAX as usize - 10,
        sample: 5,
    };
    assert_eq!(budget.largest(260, 12, &long), 6);
    assert_eq!(budget.largest(259, 12, &long), 0);
}
