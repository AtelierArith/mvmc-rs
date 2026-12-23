//! The geometry-only preflight checks dynamic scratch against the default
//! 48 KiB limit. Sampler preparation then includes the compiled kernels'
//! static allocations and any stricter device limits on the owning session.
use super::IntervalGeometry;
use tenferro_ext::raw_exec::FunctionAttributes;
use tenferro_tensor::{Error, Result as TensorResult};

const LIMIT: u32 = 48 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Legacy,
    Resident,
    Complex,
}

/// A split sampler can still launch the ordinary entry for zero-hop windows.
/// Keep a single configuration valid for both entries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HopLaunch {
    pub(super) threads: u32,
    pub(super) groups: usize,
    pub(super) dynamic: u32,
    pub(super) split: bool,
    kind: Kind,
}

impl HopLaunch {
    pub(super) fn kernel(self, split: bool) -> &'static str {
        match (self.kind, split, self.groups > 1) {
            (Kind::Legacy, _, _) => "k_interval_hop",
            (Kind::Resident, false, _) => "interval_resident_hop",
            (Kind::Resident, true, _) => "interval_resident_split_hop",
            (Kind::Complex, false, false) => "interval_complex_hop",
            (Kind::Complex, false, true) => "interval_complex_hop_warp",
            (Kind::Complex, true, false) => "interval_complex_split_hop",
            (Kind::Complex, true, true) => "interval_complex_split_hop_warp",
        }
    }

    fn preflight(self, g: IntervalGeometry) -> Result<Self, String> {
        if self.dynamic == u32::MAX {
            return Err(format!(
                "interval n={}, nqp={} exceeds the CUDA shared-memory argument range \
                 even with one QP group. Reduce the electron or QP count",
                g.n, g.nqp,
            ));
        }
        if self.dynamic > LIMIT {
            return Err(format!(
                "interval n={}, nqp={} exceeds the CUDA shared-memory limit ({LIMIT} bytes). \
                 It requires {} dynamic bytes with one QP group. Reduce the electron or QP count",
                g.n, g.nqp, self.dynamic,
            ));
        }
        Ok(self)
    }

    /// Select using the actual PTX entries before allocating walker buffers.
    /// The driver may impose a smaller dynamic limit even if the total fits.
    pub(super) fn for_device(
        mut self,
        g: IntervalGeometry,
        mut attributes: impl FnMut(&'static str) -> TensorResult<FunctionAttributes>,
    ) -> TensorResult<Self> {
        'variant: loop {
            for split in [false, true] {
                if split && !self.split {
                    break;
                }
                let name = self.kernel(split);
                let caps = attributes(name)?;
                let fixed = caps.shared_size_bytes;
                let available = LIMIT
                    .saturating_sub(fixed)
                    .min(caps.max_dynamic_shared_size_bytes);
                if self.threads <= caps.max_threads_per_block && self.dynamic <= available {
                    continue;
                }
                // The complex warp and single-group kernels are different
                // entries. Recheck both names after changing specialization.
                if self.kind == Kind::Complex && self.groups > 1 {
                    self = g.complex_launch(self.split, 1);
                    continue 'variant;
                }
                if self.threads > caps.max_threads_per_block {
                    return Err(Error::unsupported(
                        name,
                        format!(
                            "interval n={}, nqp={} needs {} threads per block, kernel limit is {}",
                            g.n, g.nqp, self.threads, caps.max_threads_per_block,
                        ),
                    ));
                }
                if self.kind != Kind::Complex {
                    // All real group counts use the same entry. Reducing
                    // scratch also preserves the previous entry's fit.
                    self.fit_real(g, available);
                }
                if self.dynamic > available {
                    return Err(Error::unsupported(
                        name,
                        format!(
                            "interval n={}, nqp={} exceeds the CUDA shared-memory limit. \
                             It needs {} dynamic + {fixed} static bytes with one QP group. \
                             The budget is {available} dynamic and {LIMIT} total bytes. \
                             Reduce the electron or QP count",
                            g.n, g.nqp, self.dynamic,
                        ),
                    ));
                }
            }
            return Ok(self);
        }
    }

    fn fit_real(&mut self, g: IntervalGeometry, available: u32) {
        let warps = self.threads as usize / 32;
        loop {
            // Ratio scratch is reused after acceptance. Exchanges require
            // four vectors and one scalar per group, followed by the eight
            // control words and four queued sites in device/src/interval/real.rs.
            let vectors = warps.min(g.nqp).max(4 * self.groups);
            self.dynamic = g.shared_scratch(vectors, 1 + self.groups, 8, 12);
            if self.dynamic <= available || self.groups == 1 {
                return;
            }
            self.groups /= 2;
        }
    }
}

impl IntervalGeometry {
    pub(super) fn legacy_launch(self) -> Result<HopLaunch, String> {
        self.real_launch(Kind::Legacy, false).preflight(self)
    }

    pub(crate) fn resident_launch(self, complex: bool, split: bool) -> Result<HopLaunch, String> {
        let split = split && self.nqp > 1;
        let launch = if complex {
            // Keep the 32 KiB dynamic budget of the four-warp update.
            let warp = self.complex_launch(split, 4);
            if (64..=128).contains(&self.n) && self.nqp >= 4 && warp.dynamic <= 32 * 1024 {
                warp
            } else {
                self.complex_launch(split, 1)
            }
        } else {
            self.real_launch(Kind::Resident, split)
        };
        launch.preflight(self)
    }

    /// Geometry-only estimate of dynamic scratch for the legacy interval.
    /// Preparation may reduce QP groups to accommodate static storage.
    /// Returns `u32::MAX` if the requested size exceeds the launch ABI.
    pub fn shared_bytes(&self) -> u32 {
        self.real_launch(Kind::Legacy, false).dynamic
    }

    /// Maximum legacy QP group count before device-specific limits.
    pub fn qp_groups(&self) -> usize {
        self.real_launch(Kind::Legacy, false).groups
    }

    fn real_launch(self, kind: Kind, split: bool) -> HopLaunch {
        let threads = if kind == Kind::Legacy {
            self.block()
        } else {
            self.block().min(128)
        };
        let mut groups = threads as usize / 32;
        while groups > 1 && groups > self.nqp {
            groups /= 2;
        }
        let mut launch = HopLaunch {
            threads,
            groups,
            dynamic: 0,
            split,
            kind,
        };
        launch.fit_real(self, LIMIT);
        launch
    }

    fn complex_launch(self, split: bool, groups: usize) -> HopLaunch {
        HopLaunch {
            threads: 128,
            groups,
            dynamic: self.shared_scratch(3 * groups, 0, 16, 8),
            split,
            kind: Kind::Complex,
        }
    }

    // Aligned site indices, candidate Pfaffians and scratch, then move words.
    // Public geometry queries may precede dimension validation. An unrepresentable
    // request must never truncate to a small launch.
    fn shared_scratch(self, vectors: usize, scalars: usize, width: usize, words: usize) -> u32 {
        let bytes = || {
            let sites = (self.n.checked_add(1)? & !1).checked_mul(4)?;
            let items = self
                .n
                .checked_mul(vectors)?
                .checked_add(self.nqp)?
                .checked_add(scalars)?;
            let size = sites
                .checked_add(items.checked_mul(width)?)?
                .checked_add(words * 4)?;
            u32::try_from(size).ok()
        };
        bytes().unwrap_or(u32::MAX)
    }
}
