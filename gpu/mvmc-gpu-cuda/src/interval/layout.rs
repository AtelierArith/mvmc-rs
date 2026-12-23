//! Checked extents for the raw CUDA interval ABI. All lengths count scalar
//! lanes, including the real and imaginary parts of complex tables.
use super::{resident, HopLaunch, InitialSlater, IntervalGeometry, IntervalHost};
use std::alloc::Layout;
use tenferro_tensor::col_major_strides;

#[derive(Clone, Copy)]
pub(super) enum InitialTables {
    Supplied,
    Resident,
    Rebuild {
        complex: bool,
        split: bool,
        slater: InitialSlater,
    },
}

impl InitialTables {
    pub(super) fn supplied(self) -> bool {
        !matches!(self, Self::Rebuild { .. })
    }

    pub(super) fn complex(self) -> bool {
        matches!(self, Self::Rebuild { complex: true, .. })
    }

    pub(super) fn slater(self) -> InitialSlater {
        match self {
            Self::Rebuild { slater, .. } => slater,
            Self::Supplied | Self::Resident => InitialSlater::Host,
        }
    }
}

pub(super) struct IntervalLayout {
    pub hop: HopLaunch,
    pub slots: WalkerLayout,
    pub planes: usize,
    pub slater: usize,
    pub weights: usize,
    pub jast: usize,
    pub tape_words: usize,
}

/// The last axis is the walker, or a singleton for shared tables. Compute its
/// stride once with tenferro, checking the compact shape and full byte extent.
fn stride<T>(shape: &[usize]) -> Result<usize, String> {
    let strides =
        col_major_strides(shape).map_err(|e| format!("invalid interval shape {shape:?}: {e}"))?;
    let last = shape.len() - 1;
    let stride = strides[last] as usize;
    // col_major_strides also checks the product through the final axis.
    Layout::array::<T>(stride * shape[last])
        .map_err(|_| format!("interval shape {shape:?} exceeds addressable storage"))?;
    Ok(stride)
}

pub(super) struct WalkerLayout {
    walkers: usize,
    pub ele: usize,
    pub occ: usize,
    pub inv: usize,
    pub pf: usize,
}

pub(super) struct WalkerOffsets {
    pub ele: u64,
    pub occ: u64,
    pub inv: u64,
    pub pf: u64,
    pub aw: u64,
    pub logip: u64,
}

impl WalkerLayout {
    pub(super) fn offsets(&self, w: usize) -> Result<WalkerOffsets, String> {
        if w >= self.walkers {
            return Err(format!(
                "interval walker {w} is out of range for {} walkers",
                self.walkers
            ));
        }
        // The full arrays, including their byte sizes, were checked at setup.
        let i32_offset = (w * size_of::<i32>()) as u64;
        let f64_offset = (w * size_of::<f64>()) as u64;
        Ok(WalkerOffsets {
            ele: i32_offset * self.ele as u64,
            occ: i32_offset * self.occ as u64,
            inv: f64_offset * self.inv as u64,
            pf: f64_offset * self.pf as u64,
            aw: i32_offset,
            logip: f64_offset,
        })
    }

    pub(super) fn check_tables(
        &self,
        walkers: usize,
        inv: &[f64],
        pf: &[f64],
    ) -> Result<(), String> {
        exact("inverse", inv.len(), walkers * self.inv)?;
        exact("Pfaffian", pf.len(), walkers * self.pf)
    }
}

fn exact(name: &str, actual: usize, expected: usize) -> Result<(), String> {
    if actual != expected {
        return Err(format!(
            "interval {name} length {actual}, expected {expected}"
        ));
    }
    Ok(())
}

pub(super) fn check_prefix<T>(name: &str, values: &[T], bytes: usize) -> Result<(), String> {
    if std::mem::size_of_val(values) > bytes {
        return Err(format!(
            "interval {name} length {} exceeds capacity {}",
            values.len(),
            bytes / size_of::<T>()
        ));
    }
    Ok(())
}

impl IntervalGeometry {
    pub(super) fn checked_layout(
        self,
        hops: usize,
        source: InitialTables,
    ) -> Result<IntervalLayout, String> {
        let g = self;
        let max = i32::MAX as usize;
        if g.walkers == 0
            || g.ne == 0
            || g.nqp == 0
            || g.ne > g.nsite
            || Some(g.n) != g.ne.checked_mul(2)
            || g.ngutz > g.nproj
            || g.n > crate::pfaffian::MAX_N
            || [g.walkers, g.nproj, hops].iter().any(|&v| v > max)
        {
            return Err("invalid interval dimensions".into());
        }
        // The kernels form Jastrow indices and block indices in signed int.
        let jast = stride::<i32>(&[g.nsite, g.nsite, 1])?;
        if jast > max {
            return Err("interval Jastrow table exceeds CUDA index range".into());
        }
        Layout::array::<f64>(g.nproj.max(1))
            .map_err(|_| "interval projection table exceeds addressable storage")?;
        let planes = g
            .walkers
            .checked_mul(g.nqp)
            .filter(|&n| n <= max)
            .ok_or("interval plane count exceeds CUDA grid range")?;
        let hop = match source {
            InitialTables::Supplied => g.legacy_launch()?,
            InitialTables::Resident => g.resident_launch(false, false)?,
            InitialTables::Rebuild { complex, split, .. } => g.resident_launch(complex, split)?,
        };

        let lanes = 1 + usize::from(source.complex());
        let weights = g.nqp * lanes;
        let slots = WalkerLayout {
            walkers: g.walkers,
            ele: stride::<i32>(&[g.n, g.walkers])?,
            occ: stride::<i32>(&[g.n2(), g.walkers])?,
            inv: stride::<f64>(&[lanes, g.n, g.n, g.nqp, g.walkers])?,
            pf: stride::<f64>(&[lanes, g.nqp, g.walkers])?,
        };
        // BackFlow builds occupied blocks from live parameters, without a
        // configuration-independent Slater table.
        let slater = if source.slater() == InitialSlater::Backflow {
            0
        } else {
            stride::<f64>(&[lanes, g.n2(), g.n2(), g.nqp, 1])?
        };
        let capacity = if matches!(source, InitialTables::Resident) {
            resident::tape_hops(g.walkers, hops, 5)?
        } else {
            hops
        };
        let tape_words = stride::<u32>(&[5, g.walkers, capacity, 1])?;
        Ok(IntervalLayout {
            hop,
            slots,
            planes,
            slater,
            weights,
            jast,
            tape_words,
        })
    }

    /// One spin block at a time, so opposite spins may share a site.
    pub(super) fn occupancy(self, ele: &[i32], walkers: usize) -> Result<Vec<i32>, String> {
        exact("electron configuration", ele.len(), walkers * self.n)?;
        let mut occ = vec![0; walkers * self.n2()];
        for (spin, sites) in ele
            .chunks_exact(self.ne)
            .zip(occ.chunks_exact_mut(self.nsite))
        {
            for &site in spin {
                let Some(entry) = sites.get_mut(site as usize) else {
                    return Err(format!("interval electron site {site} is out of range"));
                };
                if *entry != 0 {
                    return Err(format!(
                        "duplicate interval electron site {site} for one spin"
                    ));
                }
                *entry = 1;
            }
        }
        Ok(occ)
    }
}

impl IntervalLayout {
    pub(super) fn validate_host(
        &self,
        g: IntervalGeometry,
        h: &IntervalHost<'_>,
        source: InitialTables,
    ) -> Result<Vec<i32>, String> {
        if source.supplied() {
            self.slots.check_tables(g.walkers, h.inv, h.pf)?;
        }
        let host_slater = if source.slater() == InitialSlater::Host {
            self.slater
        } else {
            0
        };
        exact("Slater", h.slater.len(), host_slater)?;
        exact("weights", h.weights.len(), self.weights)?;
        // The resident API requires both maps. Other paths may omit unused
        // maps, in which case the corresponding device arrays remain zeroed.
        let resident = matches!(source, InitialTables::Resident);
        if resident || g.ngutz != 0 || !h.gutz.is_empty() {
            exact("Gutzwiller", h.gutz.len(), g.nsite)?;
        }
        if resident || g.nproj != g.ngutz || !h.jast.is_empty() {
            exact("Jastrow", h.jast.len(), self.jast)?;
        }
        // With no projection parameters the host may supply one placeholder.
        if !(g.nproj..=g.nproj.max(1)).contains(&h.params.len())
            || h.gutz.iter().any(|&v| v < -1 || v >= g.ngutz as i32)
            || h.jast
                .iter()
                .enumerate()
                .any(|(i, &v)| !(i == 0 && v == -2) && (v < -1 || v >= (g.nproj - g.ngutz) as i32))
        {
            return Err("invalid interval projection parameters or indices".into());
        }
        if resident {
            resident::validate_initial_state(g, h)?;
        }
        g.occupancy(h.ele, g.walkers)
    }
}
