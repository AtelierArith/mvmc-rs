//! C 1.5.0 power_lanczos_stabilized.c:1227–1236,1254–1347.
//! Keep the scalar peak and scaled sum for each Krylov power until all
//! chains share a common scale. Repeated log-add can lose small samples.
use super::Reducer;

pub(super) struct Pilot {
    peaks: Vec<f64>,
    sums: Vec<f64>,
}

impl Pilot {
    pub fn new(powers: usize) -> Self {
        Self {
            peaks: vec![f64::NEG_INFINITY; powers],
            sums: vec![0.; powers],
        }
    }
    pub fn add(&mut self, k: usize, log_squared: f64) -> Result<(), String> {
        if !log_squared.is_finite() {
            return Err("nonfinite Lanczos pilot contribution".into());
        }
        let peak = &mut self.peaks[k];
        let sum = &mut self.sums[k];
        if log_squared > *peak {
            *sum = if *peak == f64::NEG_INFINITY {
                1.
            } else {
                *sum * (*peak - log_squared).exp() + 1.
            };
            *peak = log_squared;
        } else {
            *sum += (log_squared - *peak).exp();
        }
        Ok(())
    }

    pub fn scales(
        mut self,
        samples: usize,
        chains: usize,
        leader: bool,
        r: &(impl Reducer + ?Sized),
    ) -> Result<Vec<f64>, String> {
        // Followers sample the same chain, but contribute neither a peak
        // nor a scaled sum to the world reductions.
        if !leader {
            self.peaks.fill(f64::NEG_INFINITY);
        }
        let mut global = self.peaks.clone();
        r.allreduce_max_f64(&mut global)?;
        for ((sum, local), &peak) in self.sums.iter_mut().zip(self.peaks).zip(&global) {
            *sum = if local == f64::NEG_INFINITY {
                0.
            } else {
                *sum * (local - peak).exp()
            };
        }
        r.allreduce_sum_f64(&mut self.sums);
        let count = samples as f64 * chains as f64;
        for (peak, sum) in global.iter_mut().zip(self.sums) {
            if *peak == f64::NEG_INFINITY {
                *peak = 0.;
            } else {
                let log_mean = *peak + sum.ln() - count.ln();
                if !log_mean.is_finite() || sum <= 0. {
                    return Err("nonfinite Lanczos pilot scale".into());
                }
                *peak = -0.5 * log_mean;
            }
        }
        Ok(global)
    }
}

#[test]
fn stabilized_pilot_matches_c_across_chains_and_excludes_followers() {
    use crate::thread_reducer::{ThreadComm, ThreadReducer};
    for line in include_str!("../../../../../tests/fixtures/krylov_1183/pilot.tsv").lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().unwrap();
        let samples: usize = fields.next().unwrap().parse().unwrap();
        let chains: usize = fields.next().unwrap().parse().unwrap();
        let expected: f64 = fields.next().unwrap().parse().unwrap();
        let logs: Vec<f64> = fields.map(|w| w.parse().unwrap()).collect();
        assert_eq!(logs.len(), samples * chains);
        // Every chain has one leader. Give the first chain a follower
        // with an oversized partial to expose either missing neutralization.
        let comm = ThreadComm::new(chains + 1);
        std::thread::scope(|scope| {
            for rank in 0..=chains {
                let reducer = ThreadReducer::new(comm.clone(), rank, 0);
                let logs = &logs;
                scope.spawn(move || {
                    let mut pilot = Pilot::new(3);
                    let leader = rank != 1;
                    if leader {
                        let chain = rank.saturating_sub(1);
                        for &log in &logs[chain * samples..(chain + 1) * samples] {
                            if log != f64::NEG_INFINITY {
                                pilot.add(0, log).unwrap();
                            }
                            pilot.add(2, 0.).unwrap();
                        }
                    } else {
                        for k in 0..3 {
                            pilot.add(k, 4096.).unwrap();
                        }
                    }
                    let scales = pilot.scales(samples, chains, leader, &reducer).unwrap();
                    // Final ln and multiply by 1/2 incur a few ulps. A
                    // repeated log-add loses 2.27e-13 in the tiny case.
                    let ulps = if matches!(name, "tiny" | "multi_tiny" | "weak_chains") {
                        2.
                    } else {
                        8.
                    };
                    assert!(
                        (scales[0] - expected).abs()
                            <= ulps * f64::EPSILON * expected.abs().max(1.),
                        "{name}, rank {rank}: {scales:?}"
                    );
                    assert!(scales[1].abs() < f64::EPSILON);
                    assert!(scales[2].abs() < f64::EPSILON);
                });
            }
        });
    }
}

#[test]
fn stabilized_pilot_rejects_nonfinite_log_squares() {
    let mut pilot = Pilot::new(1);
    for log in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(pilot.add(0, log).is_err());
    }
}
