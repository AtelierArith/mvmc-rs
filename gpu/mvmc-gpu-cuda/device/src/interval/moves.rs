//! Device-to-device candidate exchange and ordered RBM updates.

use super::*;

/// Both ranks replay the same packet. Only owned candidate Pfaffians
/// cross devices. The consumer sums in the original plane order.
#[derive(Clone, Copy)]
pub(super) struct Partition<T> {
    pub(super) candidates: *mut T,
    pub(super) begin: i32,
    pub(super) end: i32,
    pub(super) consume: bool,
}

impl<T: Copy> Partition<T> {
    pub(super) fn full(nqp: i32) -> Self {
        Self {
            candidates: core::ptr::null_mut(),
            begin: 0,
            end: nqp,
            consume: false,
        }
    }

    pub(super) unsafe fn send(&self, value: impl Fn(i32) -> T) {
        for q in block_range(self.begin, self.end) {
            *self
                .candidates
                .at(split_owned_slot(q, self.begin, self.end)) = value(q);
        }
    }

    pub(super) unsafe fn receive(&self, pfnew: *mut T, nqp: i32) {
        let cut = if self.begin == 0 {
            self.end
        } else {
            self.begin
        };
        for q in block_items(nqp) {
            *pfnew.at(q) = *self.candidates.at(split_plane_slot(q, cut, nqp));
        }
        sync();
    }
}

/// The two hops follow C vmcmake.c. The second electron moves back for an
/// exchange and forward for a doublon move.
pub(super) struct RbmMove<T> {
    pub(super) rbm: *const i32,
    pub(super) weights: *const T,
    pub(super) theta: *mut T,
    pub(super) ns: i32,
    pub(super) nh: i32,
    pub(super) from: [i32; 2],
    pub(super) to: [i32; 2],
    pub(super) spin: [i32; 2],
    pub(super) hops: i32,
}

impl<T: Field> RbmMove<T> {
    /// Only the real part enters acceptance. Sum one partial per warp
    /// after the final reader of the doublon–holon scratch has finished.
    #[inline(always)]
    pub(super) unsafe fn delta(&self, scratch: *mut f64) -> f64 {
        if self.rbm.is_null() {
            return 0.0;
        }
        sync();
        let mut part = resident_rbm_hidden_delta(
            self.rbm,
            self.weights,
            self.theta,
            self.ns,
            self.nh,
            self.from.as_ptr(),
            self.to.as_ptr(),
            self.spin.as_ptr(),
            self.hops,
            tid(),
            block_dim(),
        )
        .real();
        for d in [16, 8, 4, 2, 1] {
            part += shfl_down(part, d);
        }
        if tid() % 32 == 0 {
            *scratch.at(tid() / 32) = part;
        }
        sync();
        let mut delta = 0.0;
        if tid() == 0 {
            delta = resident_rbm_phys_delta(
                self.rbm,
                self.weights,
                self.ns,
                self.from.as_ptr(),
                self.to.as_ptr(),
                self.spin.as_ptr(),
                self.hops,
            )
            .real();
            for i in 0..block_dim() / 32 {
                delta += *scratch.at(i);
            }
        }
        delta
    }

    /// Each lane updates exactly the neurons it read for the candidate.
    #[inline(always)]
    pub(super) unsafe fn accept(&self) {
        if self.rbm.is_null() {
            return;
        }
        for h in block_items(self.nh) {
            let mut x = *self.theta.at(h);
            for k in 0..self.hops as usize {
                x = resident_rbm_hop(
                    self.rbm,
                    self.weights,
                    self.ns,
                    self.nh,
                    h,
                    x,
                    self.from[k],
                    self.to[k],
                    self.spin[k],
                );
            }
            *self.theta.at(h) = x;
        }
    }
}
