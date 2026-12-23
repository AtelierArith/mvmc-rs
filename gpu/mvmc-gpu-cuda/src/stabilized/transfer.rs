//! Transfers shared by canonical and grand-canonical stabilized Lanczos.
use num_complex::Complex64;
use tenferro_ext::raw_exec::{DeviceBuffer, RawExec};
use tenferro_tensor::{Error, Result};

/// Both the root fit and the coefficients received by a peer must match
/// the dimension that the final kernel will read.
pub(crate) fn coefficient_lanes(
    coefficients: &[Complex64],
    dimension: usize,
) -> std::result::Result<&[f64], String> {
    if !(2..=3).contains(&dimension) || coefficients.len() != dimension {
        return Err("stabilized fit coefficient dimension mismatch".into());
    }
    crate::interleaved(coefficients)
}

// The reduction overwrites the first chain in place. Diagnostics likewise
// request only the first set of powers, excluding any endpoint scratch.
fn full_extent(bytes: usize, lanes: usize) -> Result<bool> {
    if lanes == 0 || !bytes.is_multiple_of(size_of::<f64>()) || lanes > bytes / size_of::<f64>() {
        return Err(Error::invalid_argument(
            "stabilized download",
            "lanes",
            "invalid FP64 prefix length",
        ));
    }
    Ok(lanes == bytes / size_of::<f64>())
}

pub(crate) enum MomentBlocks {
    /// Only the root fits the reduced matrices.
    Peer,
    /// Borrow complex pairs from the owned tenferro download for the fit.
    Single(Vec<f64>),
    /// Keep the multi-chain prefix in the final complex diagnostic buffer.
    Reduced(Vec<Complex64>),
}

impl MomentBlocks {
    /// # Safety
    /// The device allocation must contain initialized FP64 moment lanes.
    /// The partial-copy path cannot check the type of a raw byte buffer.
    pub(crate) unsafe fn read(
        exec: &RawExec<'_, '_>,
        blocks: &DeviceBuffer,
        lanes: usize,
        peer: bool,
    ) -> Result<Self> {
        if peer {
            return Ok(Self::Peer);
        }
        if !lanes.is_multiple_of(2) {
            return Err(Error::invalid_argument(
                "stabilized download",
                "lanes",
                "incomplete complex moment",
            ));
        }
        if full_extent(blocks.byte_len(), lanes)? {
            return exec.download_f64(blocks, lanes).map(Self::Single);
        }
        let mut values = vec![Complex64::ZERO; lanes / 2];
        // SAFETY: the checked prefix contains one initialized pair per value.
        unsafe { exec.download(&mut values, exec.ptr(blocks)?)? };
        Ok(Self::Reduced(values))
    }

    pub(crate) fn values(&self) -> Result<&[Complex64]> {
        match self {
            Self::Single(lanes) => crate::complex_pairs(lanes),
            Self::Reduced(values) => Ok(values),
            Self::Peer => Err(Error::unsupported(
                "stabilized fit",
                "peer has no host moments",
            )),
        }
    }

    pub(crate) fn into_diagnostics(self) -> Result<Vec<Complex64>> {
        match self {
            Self::Reduced(values) => Ok(values),
            _ => Ok(self.values()?.to_vec()),
        }
    }
}

/// # Safety
/// The requested prefix must contain initialized FP64 power records.
pub(super) unsafe fn read_powers(
    exec: &RawExec<'_, '_>,
    powers: &DeviceBuffer,
    lanes: usize,
) -> Result<Vec<f64>> {
    if full_extent(powers.byte_len(), lanes)? {
        return exec.download_f64(powers, lanes);
    }
    let mut values = vec![0.; lanes];
    // SAFETY: the checked prefix excludes the scratch and all other chains.
    unsafe { exec.download(&mut values, exec.ptr(powers)?)? };
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_lanes_preserve_complex_order_and_reject_wrong_dimensions() {
        let values = [
            Complex64::new(1., -2.),
            Complex64::new(3., 4.),
            Complex64::I,
        ];
        let expected = [1., -2., 3., 4., 0., 1.];
        for d in [2, 3] {
            let lanes = coefficient_lanes(&values[..d], d).unwrap();
            assert_eq!(lanes, &expected[..2 * d]);
            assert_eq!(lanes.as_ptr(), values.as_ptr().cast::<f64>());
            assert!(coefficient_lanes(&values[..d], 5 - d).is_err());
        }
        assert!(coefficient_lanes(&values[..1], 1).is_err());
    }

    #[test]
    fn reduced_moments_keep_their_storage_and_full_moments_borrow_the_lanes() {
        let expected = [Complex64::new(1., -2.), Complex64::new(-3., 4.)];
        let lanes = vec![1., -2., -3., 4.];
        let ptr = lanes.as_ptr().cast::<Complex64>();
        let full = MomentBlocks::Single(lanes);
        assert_eq!(full.values().unwrap().as_ptr(), ptr);
        assert_eq!(full.values().unwrap(), expected);
        assert_eq!(full.into_diagnostics().unwrap(), expected);

        let prefix = MomentBlocks::Reduced(expected.to_vec());
        let ptr = prefix.values().unwrap().as_ptr();
        let diag = prefix.into_diagnostics().unwrap();
        assert_eq!(diag.as_ptr(), ptr);
        assert_eq!(diag, expected);
        assert!(MomentBlocks::Peer.values().is_err());
        assert!(MomentBlocks::Single(vec![1.]).values().is_err());
    }

    #[test]
    fn full_extent_distinguishes_chain_rows_and_endpoint_scratch() {
        // Four blocks of three 2x2 or 3x3 complex matrices. The reduction
        // changes the data in the first row but leaves the allocation intact.
        for lanes in [96, 216] {
            assert!(full_extent(8 * lanes, lanes).unwrap());
            assert!(!full_extent(8 * lanes * 3, lanes).unwrap());
        }
        // Four powers per key, four FP64 words per power.
        let powers = 16 * 128;
        assert!(full_extent(8 * powers, powers).unwrap());
        assert!(!full_extent(8 * (powers + 512), powers).unwrap());
        assert!(full_extent(8 * powers, powers + 1).is_err());
        assert!(full_extent(8 * powers + 1, powers).is_err());
        assert!(full_extent(0, 0).is_err());
        assert!(full_extent(8, usize::MAX).is_err());
    }
}
