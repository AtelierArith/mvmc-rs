//! Host inputs for existing device ranges inside an active tenferro raw scope.

use super::{count, driver, driver_error, driver_sys as sys, DevPtr, RawExec};
use std::cell::{OnceCell, RefCell};
use std::ffi::c_void;
use std::mem::{self, MaybeUninit};
use std::sync::{Arc, Mutex};
use tenferro_tensor::{Error, Result};

const OP: &str = "tenferro-ext::raw_exec::upload";
type Bytes = Vec<MaybeUninit<u8>>;

// Cache one batch of medium-sized transfers per engine. Bound capacity,
// not the most recent logical length, to retain at most 16 MiB of payload.
const MAX_BUFFERS: usize = 16;
const CACHEABLE: std::ops::RangeInclusive<usize> = 1024..=1024 * 1024;

/// Stored in tenferro's vendor resource store across raw scopes. Only a
/// successful stream wait returns buffers here. No pending DMA, CUDA handle
/// or thread-local state is retained, even if the engine changes threads.
#[derive(Default)]
struct Completed(Mutex<Vec<Bytes>>);

/// Like tenferro's Session::upload_bytes, own the source through stream
/// completion. The destination here is part of an existing resident tensor.
#[derive(Default)]
pub(super) struct HostUploads {
    pending: RefCell<Vec<Bytes>>,
    pool: OnceCell<Arc<Completed>>,
}

impl HostUploads {
    fn submit<T: Copy>(
        &self,
        data: &[T],
        copy: impl FnOnce(&[MaybeUninit<u8>]) -> Result<()>,
    ) -> Result<()> {
        let bytes = mem::size_of_val(data);
        let mut owned = self
            .pool
            .get()
            .filter(|_| CACHEABLE.contains(&bytes))
            .and_then(|pool| pool.0.lock().ok()?.pop())
            .unwrap_or_default();
        owned.clear();
        owned
            .try_reserve_exact(bytes)
            .map_err(|e| Error::out_of_memory(OP, Some(bytes), e))?;
        // SAFETY: preserve the byte representation, including possible padding.
        // This exclusive allocation is disjoint and has space for all source bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast(), owned.as_mut_ptr(), bytes);
            owned.set_len(bytes);
        }
        // Register ownership before dispatch, including on an early error.
        let mut pending = self.pending.borrow_mut();
        pending.push(owned);
        copy(pending.last().unwrap())?;
        count(|c| {
            c.upload_calls += 1;
            c.upload_bytes += bytes as u64;
        });
        Ok(())
    }

    pub(super) fn completed(&self) {
        let mut pending = self.pending.borrow_mut();
        if pending.is_empty() {
            return;
        }
        if let Some(pool) = self.pool.get() {
            if let Ok(mut ready) = pool.0.lock() {
                let slots = MAX_BUFFERS - ready.len();
                ready.extend(
                    pending
                        .drain(..)
                        .filter(|buf| CACHEABLE.contains(&buf.capacity()))
                        .take(slots),
                );
            }
        }
        pending.clear();
    }
}

impl RawExec<'_, '_> {
    /// Enqueue a write to `dst` in stream order. The caller can immediately
    /// overwrite or drop the host buffer, including on a submission error.
    ///
    /// # Safety
    ///
    /// The source bytes must be ready for immediate access, with no pending
    /// device writes. The device range must be writable for the full byte
    /// length of `data` and remain valid through the enqueued write.
    /// Do not start concurrent graph capture on this session's stream.
    pub unsafe fn upload<T: Copy>(&self, dst: DevPtr, data: &[T]) -> Result<()> {
        if mem::size_of_val(data) == 0 {
            return Ok(());
        }
        let stream = self.upload_stream()?;
        // SAFETY: the caller supplies the range and the stream is not capturing.
        unsafe { self.submit_upload(dst, data, stream) }
    }

    /// # Safety
    ///
    /// The range and source must meet `upload`'s requirements. Pass the
    /// stream returned by `upload_stream` without starting capture in between.
    pub(super) unsafe fn submit_upload<T: Copy>(
        &self,
        dst: DevPtr,
        data: &[T],
        stream: sys::CUstream,
    ) -> Result<()> {
        if CACHEABLE.contains(&mem::size_of_val(data)) && self.uploads.pool.get().is_none() {
            // Borrow the tenferro cache only for acquisition. Vendor calls in
            // the same scope may need other resources before the next wait.
            let pool = Arc::clone(
                &*self
                    .raw
                    .borrow()
                    .resource(|| Ok(Arc::<Completed>::default()))?,
            );
            let _ = self.uploads.pool.set(pool);
        }
        self.uploads.submit(data, |owned| {
            // SAFETY: the caller supplies the destination. The source stays at
            // a stable address until the stream passes this copy.
            unsafe { driver::memcpy_htod_async(dst, owned, stream) }
                .map_err(|error| driver_error(OP, error, None))
        })
    }

    pub(super) fn upload_stream(&self) -> Result<sys::CUstream> {
        let stream = self.stream as sys::CUstream;
        // SAFETY: the tenferro raw session owns this stream throughout the call.
        let status = unsafe { driver::stream::is_capturing(stream) }
            .map_err(|error| driver_error("cuStreamIsCapturing", error, None))?;
        // A captured copy or release could be replayed after the source is freed.
        if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Err(Error::unsupported(
                OP,
                "raw uploads cannot be captured in a CUDA graph",
            ));
        }
        Ok(stream)
    }

    /// A non-waiting scope transfers all its copies to one stream-ordered
    /// release. This also protects outstanding copies during unwinding.
    pub(super) fn defer_uploads(&mut self) -> Result<()> {
        let pending = mem::take(self.uploads.pending.get_mut());
        if pending.is_empty() {
            return Ok(());
        }
        // On a driver failure with no proof of completion, keep the sources
        // allocated. Freeing them here could race an already submitted DMA.
        let data = Box::into_raw(Box::new(pending));
        let stream = self.upload_stream()?;
        // SAFETY: this single-use callback runs after every preceding copy on
        // this stream and takes sole ownership of the host allocations.
        unsafe { driver::stream::launch_host_function(stream, release, data.cast()) }
            .map_err(|error| driver_error("cuLaunchHostFunc", error, None))
    }
}

impl Drop for RawExec<'_, '_> {
    fn drop(&mut self) {
        // Normally empty after synchronization or a successful handoff.
        let _ = self.defer_uploads();
    }
}

unsafe extern "C" fn release(data: *mut c_void) {
    // SAFETY: defer_uploads transfers exactly one Box to this callback. Drop
    // only ordinary host memory here. CUDA calls are forbidden in a host function.
    unsafe { drop(Box::from_raw(data.cast::<Vec<Bytes>>())) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_exec::{raw_exec_counters, RawExecCounters};
    use std::error::Error as _;
    use tenferro_tensor::ErrorKind;

    fn scope(pool: &Arc<Completed>) -> HostUploads {
        HostUploads {
            pool: OnceCell::from(Arc::clone(pool)),
            ..HostUploads::default()
        }
    }

    #[test]
    fn completed_storage_can_move_between_scopes_and_threads_without_exposing_padding() {
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Padded {
            tag: u8,
            word: u32,
        }

        let pool = Arc::<Completed>::default();
        let ptr = {
            let uploads = scope(&pool);
            uploads.submit(&[3u8; 4096], |_| Ok(())).unwrap();
            let ptr = uploads.pending.borrow()[0].as_ptr() as usize;
            assert!(pool.0.lock().unwrap().is_empty());
            uploads.completed();
            ptr
        };
        std::thread::spawn(move || {
            let uploads = scope(&pool);
            let data = [Padded { tag: 7, word: 13 }; 256];
            uploads
                .submit(&data, |source| {
                    assert_eq!(source.as_ptr() as usize, ptr);
                    assert_eq!(source.len(), mem::size_of_val(&data));
                    // SAFETY: each element is an intact representation of Padded.
                    // Only its two initialized fields are inspected.
                    let value = unsafe { source.as_ptr().cast::<Padded>().read_unaligned() };
                    assert_eq!((value.tag, value.word), (7, 13));
                    Ok(())
                })
                .unwrap();
            assert!(pool.0.lock().unwrap().is_empty());
            uploads.completed();
            assert_eq!(pool.0.lock().unwrap().len(), 1);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn cache_bounds_count_and_capacity_and_never_grows_with_the_queue() {
        let pool = Arc::<Completed>::default();
        let uploads = scope(&pool);
        for len in [1, *CACHEABLE.end() + 1] {
            uploads.submit(&vec![1u8; len], |_| Ok(())).unwrap();
        }
        uploads.completed();
        assert!(pool.0.lock().unwrap().is_empty());
        for _ in 0..MAX_BUFFERS + 3 {
            uploads.submit(&[1u8; 1024], |_| Ok(())).unwrap();
        }
        assert_eq!(uploads.pending.borrow().len(), MAX_BUFFERS + 3);
        uploads.completed();
        assert_eq!(pool.0.lock().unwrap().len(), MAX_BUFFERS);
        uploads.submit(&[2u8; 4096], |_| Ok(())).unwrap();
        assert_eq!(uploads.pending.borrow()[0].len(), 4096);
        uploads.completed();
        let ready = pool.0.lock().unwrap();
        assert_eq!(ready.len(), MAX_BUFFERS);
        assert!(ready.iter().all(|b| CACHEABLE.contains(&b.capacity())));
    }

    #[test]
    fn nonwaiting_handoff_keeps_pending_and_failed_copies_out_of_the_cache() {
        let pool = Arc::<Completed>::default();
        let mut uploads = scope(&pool);
        let data = [5u8; 2048];
        uploads.submit(&data, |_| Ok(())).unwrap();
        uploads.completed();
        let before = raw_exec_counters();
        uploads
            .submit(&data, |_| Err(Error::unsupported(OP, "dispatch")))
            .unwrap_err();
        uploads.submit(&data, |_| Ok(())).unwrap();
        let pending = mem::take(uploads.pending.get_mut());
        assert_ne!(pending[0].as_ptr(), pending[1].as_ptr());
        drop(uploads);
        assert!(pool.0.lock().unwrap().is_empty());
        std::thread::spawn(move || {
            // SAFETY: simulate the one callback after both dispatches retire.
            unsafe { release(Box::into_raw(Box::new(pending)).cast()) };
        })
        .join()
        .unwrap();
        assert!(pool.0.lock().unwrap().is_empty());
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                upload_calls: 1,
                upload_bytes: 2048,
                ..Default::default()
            }
        );
    }

    #[test]
    fn repeated_uploads_hold_independent_sources_until_completion() {
        let uploads = HostUploads::default();
        let mut words = [12u32, 34];
        for first in 1..=17 {
            words[0] = first;
            uploads.submit(&words, |_| Ok(())).unwrap();
        }
        words.fill(0);
        assert_eq!(uploads.pending.borrow().len(), 17);
        for (index, held) in uploads.pending.borrow().iter().enumerate() {
            // SAFETY: each source is an initialized, padding-free pair of u32.
            let actual = unsafe { held.as_ptr().cast::<[u32; 2]>().read_unaligned() };
            assert_eq!(actual, [index as u32 + 1, 34]);
        }
        uploads.completed();
        assert!(uploads.pending.borrow().is_empty());
    }

    #[test]
    fn failed_uploads_retain_sources_but_only_success_is_counted() {
        let uploads = HostUploads::default();
        let before = raw_exec_counters();
        for (status, kind) in [
            (
                sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY,
                ErrorKind::OutOfMemory,
            ),
            (
                sys::CUresult::CUDA_ERROR_INVALID_VALUE,
                ErrorKind::RuntimeState,
            ),
        ] {
            let error = uploads
                .submit(&[0u8; 16], |_| {
                    Err(driver_error(OP, driver::DriverError(status), None))
                })
                .unwrap_err();
            assert_eq!(error.kind(), kind);
            assert_eq!(error.requested_bytes(), None);
            assert_eq!(
                error
                    .source()
                    .unwrap()
                    .downcast_ref::<driver::DriverError>(),
                Some(&driver::DriverError(status))
            );
        }
        uploads.submit(&[0u8; 17], |_| Ok(())).unwrap();
        assert_eq!(uploads.pending.borrow().len(), 3);
        assert_eq!(
            raw_exec_counters() - before,
            RawExecCounters {
                upload_calls: 1,
                upload_bytes: 17,
                ..Default::default()
            }
        );
    }
}
