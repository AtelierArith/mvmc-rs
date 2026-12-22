//! Typed element offsets for the flat buffers used by kernel arguments.
//!
//! A caller can form a pointer to the next tile before checking whether
//! that tile is active. Unlike `add`, `wrapping_offset` allows this address
//! calculation. Dereferencing it still requires a live, in-bounds element.

pub(crate) trait DeviceIndex {
    fn offset(self) -> isize;
}

macro_rules! device_index {
    ($($ty:ty),+) => {
        $(impl DeviceIndex for $ty {
            #[inline(always)]
            fn offset(self) -> isize {
                self as isize
            }
        })+
    };
}

device_index!(i32, u32, i64, u64, isize, usize);

pub(crate) trait DevicePtr {
    fn at(self, index: impl DeviceIndex) -> Self;
}

impl<T> DevicePtr for *const T {
    #[inline(always)]
    fn at(self, index: impl DeviceIndex) -> Self {
        self.wrapping_offset(index.offset())
    }
}

impl<T> DevicePtr for *mut T {
    #[inline(always)]
    fn at(self, index: impl DeviceIndex) -> Self {
        self.wrapping_offset(index.offset())
    }
}
