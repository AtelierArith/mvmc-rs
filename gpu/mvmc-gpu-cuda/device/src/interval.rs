//! One block per walker for sampling. Factorization and projection split
//! work stay on the device between scheduled batch boundaries.

use super::*;

mod complex;
mod delayed;
mod moves;
mod paired;
mod projection;
mod proposal;
mod real;
mod rebuild;
mod repair;
mod update;
use moves::{Partition, RbmMove};
use projection::Projection;
use proposal::{Proposal, Proposer, Tape};
use repair::RepairHistory;

#[inline(always)]
unsafe fn slater<T: Copy>(table: *const T, q: i32, row: i32, col: i32, width: i32) -> T {
    let width = width as usize;
    *table.at(row as usize + width * (col as usize + q as usize * width))
}

/// The host enforces these bounds in IntervalGeometry::checked_layout.
/// They imply that site and slot divisors are positive and fit in i32
/// even after a spin offset or an extra draw for the other electron.
#[inline(always)]
fn sampling_shape(n: i32, ne: i32, ns: i32) -> bool {
    (2..=1024).contains(&n) && ne == n / 2 && (ne..=46340).contains(&ns)
}

#[inline(always)]
unsafe fn spin_site(e: *const i32, slot: i32, ne: i32, ns: i32) -> i32 {
    *e.at(slot) + if slot >= ne { ns } else { 0 }
}
