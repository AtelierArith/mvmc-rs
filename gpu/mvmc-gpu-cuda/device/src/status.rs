//! Sticky device status shared with the host. The first failing stage wins.

pub(crate) const RESIDENT_REBUILD: i32 = 1;
pub(crate) const RESIDENT_ENERGY: i32 = 2;
pub(crate) const RESIDENT_SR: i32 = 3;
pub(crate) const RESIDENT_PARAMETERS: i32 = 4;
pub(crate) const RESIDENT_SCHEDULE: i32 = 5;
pub(crate) const RESIDENT_DERIVATIVES: i32 = 6;
pub(crate) const RESIDENT_CG: i32 = 7;
pub(crate) const RESIDENT_CG_FAILED: i32 = 8;
pub(crate) const RESIDENT_BF_IMAG: i32 = 9;
