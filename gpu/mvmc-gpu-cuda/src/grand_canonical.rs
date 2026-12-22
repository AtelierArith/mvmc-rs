//! Resident moves, endpoint evaluation, PhysCal and a dense SR step for general and anti-parallel GC.

mod lanczos;
pub use lanczos::{GcLanczos, GcLanczosReport};
mod physcal;
pub use physcal::{run_gc_physcal, run_gc_physcal_input, GcSampling};
mod sr;
pub use sr::{run_gc_opt, run_gc_sr_step, GcSrStep};

mod endpoints;
pub use endpoints::GeneralGcEndpoints;

use tenferro_ext::raw_exec::{Arg, DeviceBuffer, DeviceRng, Function, RawExec};
use tenferro_tensor::{Error, Result};

/// Output directory and parameter record format for ordinary grand-canonical runs.
#[derive(Clone, Copy)]
pub struct GcOutput<'a> {
    pub directory: &'a std::path::Path,
    /// Emit native C varbin records instead of text parameter histories.
    pub binary: bool,
}

const KERNELS: &[&str] = &["gc_general_propose", "gc_general_commit"];
const THREADS: u32 = 128;

/// One committed and one proposed variable-particle configuration per walker.
pub struct GeneralGcWalkers {
    orbitals: i32,
    walkers: i32,
    current: DeviceBuffer,
    candidate: DeviceBuffer,
    moves: DeviceBuffer,
    probabilities: DeviceBuffer,
    decisions: DeviceBuffer,
    tape: DeviceBuffer,
}

fn invalid(message: &str) -> Error {
    Error::unsupported("general-orbital grand-canonical walkers", message)
}

/// GC kernels read adjacent real and imaginary lanes of each coefficient.
fn upload_complex(
    exec: &RawExec<'_, '_>,
    values: &[num_complex::Complex64],
) -> Result<DeviceBuffer> {
    let lanes = crate::interleaved(values).map_err(|message| invalid(&message))?;
    exec.upload_f64(lanes)
}

impl GeneralGcWalkers {
    /// Upload initial even-sector configurations. Each row lists the occupied
    /// spin-orbitals in Pfaffian order, with spin-up before spin-down in the
    /// spin-orbital numbering.
    pub fn new(exec: &RawExec<'_, '_>, sites: usize, rows: &[&[i32]]) -> Result<Self> {
        let orbitals = sites
            .checked_mul(2)
            .and_then(|count| i32::try_from(count).ok())
            .filter(|&count| count > 0)
            .ok_or_else(|| invalid("invalid number of sites"))?;
        let walkers = i32::try_from(rows.len())
            .ok()
            .filter(|&count| count > 0)
            .ok_or_else(|| invalid("invalid number of walkers"))?;
        let width = orbitals as usize;
        let stride = 1 + 2 * width;
        let cells = stride
            .checked_mul(rows.len())
            .filter(|&cells| cells <= isize::MAX as usize / size_of::<i32>())
            .ok_or_else(|| invalid("walker configuration storage exceeds address capacity"))?;
        let mut configurations = vec![0; cells];
        for (&occupied, data) in rows.iter().zip(configurations.chunks_exact_mut(stride)) {
            if occupied.len() > width || !occupied.len().is_multiple_of(2) {
                return Err(invalid(
                    "each walker requires an even sector within capacity",
                ));
            }
            data[0] = occupied.len() as i32;
            let (ordered, occupation) = data[1..].split_at_mut(width);
            ordered.fill(-1);
            for (&orbital, entry) in occupied.iter().zip(ordered) {
                let flag = occupation
                    .get_mut(orbital as usize)
                    .ok_or_else(|| invalid("occupied spin-orbital out of range"))?;
                if *flag != 0 {
                    return Err(invalid("duplicate occupied spin-orbital"));
                }
                *flag = 1;
                *entry = orbital;
            }
        }
        let current = exec.alloc_bytes(cells * size_of::<i32>())?;
        // SAFETY: initialization storage is exactly the size of the owned device table.
        unsafe { exec.upload(exec.ptr(&current)?, &configurations)? };
        Ok(Self {
            orbitals,
            walkers,
            current,
            candidate: exec.alloc_bytes(cells * size_of::<i32>())?,
            moves: exec.alloc_bytes(rows.len() * 3 * size_of::<i32>())?,
            probabilities: exec.alloc_f64(rows.len() * 2)?,
            decisions: exec.alloc_bytes(rows.len() * size_of::<i32>())?,
            tape: exec.alloc_bytes(rows.len() * 4 * size_of::<u32>())?,
        })
    }

    /// Device i32 rows contain the particle count, ordered spin-orbitals padded
    /// with -1, and a spin-orbital occupancy table of zero or one.
    pub fn current(&self) -> &DeviceBuffer {
        &self.current
    }

    /// The most recent commit's per-walker i32 decisions. A value of -1
    /// indicates invalid endpoint data, 0 rejection, and 1 acceptance.
    pub fn decisions(&self) -> &DeviceBuffer {
        &self.decisions
    }

    /// Enqueue one on-device XORWOW draw of four words per walker.
    pub fn propose_random(
        &mut self,
        exec: &RawExec<'_, '_>,
        rng: &mut DeviceRng,
    ) -> Result<GeneralGcProposal<'_>> {
        rng.fill_u32(exec, &mut self.tape, self.walkers as usize * 4)?;
        self.enqueue_proposal(exec, &self.tape)?;
        Ok(GeneralGcProposal(self))
    }

    /// Enqueue supplied u32 tuples in walker order: class, two selections, draw.
    pub fn propose_with_tape(
        &mut self,
        exec: &RawExec<'_, '_>,
        tape: &DeviceBuffer,
    ) -> Result<GeneralGcProposal<'_>> {
        if tape.byte_len() != self.tape.byte_len() {
            return Err(invalid(
                "proposal tape must contain four u32 words per walker",
            ));
        }
        self.enqueue_proposal(exec, tape)?;
        Ok(GeneralGcProposal(self))
    }

    fn enqueue_proposal(&self, exec: &RawExec<'_, '_>, tape: &DeviceBuffer) -> Result<()> {
        let module = crate::load_module(exec, KERNELS)?;
        let p = |buffer| exec.ptr(buffer).map(Arg::P);
        // SAFETY: owned buffers match the checked dimensions and exact tape size.
        unsafe {
            exec.launch(
                module.function(KERNELS[0])?,
                ((self.walkers as u32).div_ceil(THREADS), 1, 1),
                THREADS,
                0,
                &[
                    p(&self.current)?,
                    p(&self.candidate)?,
                    p(&self.moves)?,
                    p(&self.probabilities)?,
                    p(tape)?,
                    Arg::I(self.orbitals),
                    Arg::I(self.walkers),
                ],
            )
        }
    }
}

/// A proposed configuration whose endpoint can be evaluated and committed on
/// the same resident stream.
pub struct GeneralGcProposal<'a>(&'a mut GeneralGcWalkers);

impl GeneralGcProposal<'_> {
    /// Proposed configuration, with the same layout as the committed table.
    pub fn candidate(&self) -> &DeviceBuffer {
        &self.0.candidate
    }

    /// Per-walker i32 triples of move class (0 hop, 1 add, 2 remove) and
    /// two C indices. Hops use occupied position and target spin-orbital;
    /// additions use spin-orbitals; removals use two occupied positions.
    pub fn moves(&self) -> &DeviceBuffer {
        &self.0.moves
    }

    /// Per-walker f64 pairs of Hastings ratio and uniform acceptance draw.
    pub fn probabilities(&self) -> &DeviceBuffer {
        &self.0.probabilities
    }

    /// Evaluate acceptance and replace committed configurations on device.
    /// The f64 endpoint rows contain old log magnitude and phase, new log
    /// magnitude and phase, and the log projection ratio.
    pub fn commit(self, exec: &RawExec<'_, '_>, endpoints: &DeviceBuffer) -> Result<()> {
        let module = crate::load_module(exec, KERNELS)?;
        self.commit_with(exec, endpoints, module.function(KERNELS[1])?)
    }

    fn commit_with(
        self,
        exec: &RawExec<'_, '_>,
        endpoints: &DeviceBuffer,
        commit: Function<'_, '_>,
    ) -> Result<()> {
        let state = self.0;
        if endpoints.byte_len() != state.walkers as usize * 5 * size_of::<f64>() {
            return Err(invalid(
                "acceptance requires five f64 endpoint values per walker",
            ));
        }
        let p = |buffer| exec.ptr(buffer).map(Arg::P);
        // SAFETY: each thread addresses one validated walker and endpoint row.
        unsafe {
            exec.launch(
                commit,
                ((state.walkers as u32).div_ceil(THREADS), 1, 1),
                THREADS,
                0,
                &[
                    p(&state.current)?,
                    p(&state.candidate)?,
                    p(&state.probabilities)?,
                    p(endpoints)?,
                    p(&state.decisions)?,
                    Arg::I(state.orbitals),
                    Arg::I(state.walkers),
                ],
            )
        }
    }
}

#[cfg(test)]
mod tests;
