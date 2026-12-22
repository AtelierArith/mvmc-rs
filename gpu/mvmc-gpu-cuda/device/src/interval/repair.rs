//! First-step real Lanczos repair. Each block owns one walker's history.
//! The first eight words hold bin-wide counts updated by block leaders.

use super::*;

pub(super) struct RepairHistory {
    reference: *mut f64,
    minimum: *mut f64,
    pub(super) old: *mut f64,
    pub(super) mask: *mut f64,
    counts: *mut u64,
    nq: i32,
}

impl RepairHistory {
    pub(super) fn new(storage: *mut f64, walker: i32, nq: i32, logging: bool) -> Self {
        let counts = if logging {
            storage.cast()
        } else {
            core::ptr::null_mut()
        };
        let reference = storage.at(8 + walker as usize * 4 * nq as usize);
        let minimum = reference.at(nq);
        let old = minimum.at(nq);
        let mask = old.at(nq);
        Self {
            reference,
            minimum,
            old,
            mask,
            counts,
            nq,
        }
    }

    pub(super) unsafe fn count(&self, index: i32) {
        if !self.counts.is_null() {
            atomic_add(self.counts.at(index), 1);
        }
    }

    unsafe fn maximum(&self, p: *const f64) -> f64 {
        let mut m = 0.0;
        for q in 0..self.nq {
            m = fmax(m, (*p.at(q)).abs());
        }
        m
    }

    fn kappa(p: f64, m: f64) -> f64 {
        if m > 0.0 && m.is_finite() && p.is_finite() {
            p.abs() / m
        } else {
            0.0
        }
    }

    pub(super) unsafe fn reset(&self, pf: *const f64) {
        let m = self.maximum(pf);
        for q in 0..self.nq {
            let k = Self::kappa(*pf.at(q), m);
            *self.reference.at(q) = k;
            *self.minimum.at(q) = k;
        }
    }

    pub(super) unsafe fn select(&self, pf: *const f64, proposal: *const f64) -> bool {
        let a = self.maximum(self.old);
        let b = self.maximum(proposal);
        let c = self.maximum(pf);
        let mut any = false;
        let finite =
            (0..self.nq).all(|q| (*self.old.at(q)).is_finite() && (*proposal.at(q)).is_finite());
        for q in 0..self.nq {
            let x = Self::kappa(*self.old.at(q), a);
            let y = Self::kappa(*proposal.at(q), b);
            let z = Self::kappa(*pf.at(q), c);
            if finite {
                *self.minimum.at(q) = fmin(*self.minimum.at(q), x);
            }
            let reference = *self.reference.at(q);
            let grown = reference <= 0.0 || z > 1000.0 * reference;
            let step = finite && y > 1000.0 * x;
            let low = finite && y > 1000.0 * *self.minimum.at(q);
            let bits = i32::from(grown) + 2 * i32::from(step) + 4 * i32::from(low);
            *self.mask.at(q) = f64::from(bits);
            if bits != 0 {
                // C retains the value from before refactorization.
                *self.reference.at(q) = z;
                any = true;
                self.count(1);
                if grown {
                    self.count(2);
                }
                if step {
                    self.count(3);
                }
                if low {
                    self.count(4);
                }
            }
        }
        if any {
            self.count(0);
        }
        any
    }

    pub(super) unsafe fn finish(&self, pf: *const f64) {
        let m = self.maximum(pf);
        for q in 0..self.nq {
            let k = Self::kappa(*pf.at(q), m);
            if *self.mask.at(q) != 0.0 || k < *self.minimum.at(q) {
                *self.minimum.at(q) = k;
            }
        }
    }
}

pub(super) unsafe fn log_ip(pf: *const f64, weights: *const f64, nq: i32) -> f64 {
    log(sampling_magnitude(pf, weights, nq, 0.0))
}
