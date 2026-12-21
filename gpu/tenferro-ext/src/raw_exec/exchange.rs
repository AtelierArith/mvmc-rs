//! Two-rank exchange on the current tenferro streams.
//!
//! tenferro-gpu 0.15 CudaRuntime::copy_to locks both runtimes and allocates
//! a new tensor. Both locks are already held by our long-lived raw scopes.
//! Session::copy_bytes only accepts local pointers. Use portable pinned DMA
//! for disjoint packet ranges, including on devices without direct peer access.
//! The CPU exchanges submission notifications only, never packet contents.

use super::{backend, count, driver, driver_error, driver_sys as sys, DeviceBuffer, RawExec};
use std::ffi::c_void;
use std::ops::Range;
use std::ptr::null_mut;
use std::sync::{mpsc, Arc};
use tenferro_gpu::cuda::CudaDeviceUuid;
use tenferro_tensor::Result;

fn error(message: impl Into<String>) -> tenferro_tensor::Error {
    backend("tenferro-ext::raw_exec::DeviceExchange", message)
}

fn cuda(e: driver::DriverError) -> tenferro_tensor::Error {
    driver_error("tenferro-ext::raw_exec::DeviceExchange", e, None)
}

fn allocation_error(e: driver::DriverError, bytes: usize) -> tenferro_tensor::Error {
    driver_error(
        "tenferro-ext::raw_exec::DeviceExchange::malloc_host",
        e,
        Some(bytes),
    )
}

/// One worker's traffic. Each exchange uses one download and one upload,
/// both also counted by raw_exec_counters. Device waits do not block the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExchangeMetrics {
    pub exchanges: u64,
    pub download_bytes: u64,
    pub upload_bytes: u64,
    pub event_waits: u64,
}

/// Move one endpoint into each worker before entering its raw scope.
/// Dropping an endpoint disconnects its peer, including during setup.
pub struct DeviceExchange {
    tx: mpsc::Sender<Message>,
    rx: mpsc::Receiver<Message>,
}

enum Message {
    Bind(Arc<Slot>),
    Ready,
    Consumed,
    Finished,
}

impl DeviceExchange {
    pub fn pair() -> [Self; 2] {
        let (a, b) = mpsc::channel();
        let (c, d) = mpsc::channel();
        [Self { tx: a, rx: d }, Self { tx: c, rx: b }]
    }

    // Unbounded sends cannot block on a failed receiver. Each enqueue phase
    // receives exactly one notification, so at most two messages are pending.
    fn meet(&self, message: Message) -> Result<Message> {
        self.tx
            .send(message)
            .map_err(|_| error("peer disconnected before submission"))?;
        self.rx
            .recv()
            .map_err(|_| error("peer disconnected during submission"))
    }

    /// Bind concurrently on two distinct devices. Each worker sends its
    /// nonempty byte range and receives the other's into the same offsets
    /// of its own packet. Both workers must issue exchanges in the same order.
    pub fn bind<'a, 'r, 's>(
        self,
        exec: &'a RawExec<'r, 's>,
        send: Range<usize>,
        receive: Range<usize>,
    ) -> Result<ExchangeLink<'a, 'r, 's>> {
        if send.is_empty()
            || receive.is_empty()
            || (send.start < receive.end && receive.start < send.end)
        {
            return Err(error("expected disjoint nonempty packet byte ranges"));
        }
        let local = Arc::new(Slot::new(exec, send, receive)?);
        let Message::Bind(peer) = self.meet(Message::Bind(local.clone()))? else {
            return Err(error("peer did not bind"));
        };
        if local.uuid == peer.uuid {
            return Err(error("exchange requires distinct CUDA devices"));
        }
        if local.send != peer.receive || peer.send != local.receive {
            return Err(error("inconsistent packet ranges across ranks"));
        }
        Ok(ExchangeLink {
            exec,
            endpoint: Some(self),
            local,
            peer,
            metrics: ExchangeMetrics::default(),
            pending: false,
        })
    }
}

// Both links retain both slots until their respective streams have drained.
// Retain the primary context independently: the final Arc may be dropped by
// the peer after the creating thread has already returned or unwound.
struct Slot {
    uuid: CudaDeviceUuid,
    device: sys::CUdevice,
    context: sys::CUcontext,
    pinned: *mut c_void,
    ready: sys::CUevent,
    consumed: sys::CUevent,
    send: Range<usize>,
    receive: Range<usize>,
}

// SAFETY: only CUDA accesses the portable pinned allocation. Its owner
// writes and its peer reads in event order. Only the owner records its
// events. The peer submits waits after receiving record notifications.
// Destruction activates the retained context on the final dropping thread.
unsafe impl Send for Slot {}
// SAFETY: above protocol also covers simultaneous access through shared Arcs.
unsafe impl Sync for Slot {}

impl Slot {
    fn new(exec: &RawExec<'_, '_>, send: Range<usize>, receive: Range<usize>) -> Result<Self> {
        let mut device = 0;
        // SAFETY: the raw session made its CUDA context current on this thread.
        let context = unsafe {
            sys::cuCtxGetDevice(&mut device).result().map_err(cuda)?;
            driver::primary_ctx::retain(device).map_err(cuda)?
        };
        let mut slot = Self {
            uuid: exec.runtime.device_info().uuid(),
            device,
            context,
            pinned: null_mut(),
            ready: null_mut(),
            consumed: null_mut(),
            send,
            receive,
        };
        if context != exec.context {
            return Err(error("exchange requires the device primary context"));
        }
        // SAFETY: no reference to the uninitialized bytes is constructed.
        // The first use is a device write covering the entire allocation.
        slot.pinned =
            unsafe { driver::malloc_host(slot.send.len(), sys::CU_MEMHOSTALLOC_PORTABLE) }
                .map_err(|e| allocation_error(e, slot.send.len()))?;
        let flags = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING;
        slot.ready = driver::event::create(flags).map_err(cuda)?;
        slot.consumed = driver::event::create(flags).map_err(cuda)?;
        Ok(slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: both links have finished using these handles. Null fields
        // denote partial construction. Balance the retain even on rollback.
        unsafe {
            if sys::cuCtxPushCurrent_v2(self.context).result().is_ok() {
                for event in [self.ready, self.consumed] {
                    if !event.is_null() {
                        let _ = driver::event::destroy(event);
                    }
                }
                if !self.pinned.is_null() {
                    let _ = driver::free_host(self.pinned);
                }
                let mut previous = null_mut();
                let _ = sys::cuCtxPopCurrent_v2(&mut previous);
            }
            let _ = driver::primary_ctx::release(self.device);
        }
    }
}

/// One side of a bound stream-ordered exchange.
///
/// Dropping the link disconnects the peer. Complete the exchange explicitly
/// to observe errors from either rank before releasing or reusing its slots.
#[must_use = "call finish or finish_into_endpoint to observe exchange completion"]
pub struct ExchangeLink<'a, 'r, 's> {
    exec: &'a RawExec<'r, 's>,
    endpoint: Option<DeviceExchange>,
    local: Arc<Slot>,
    peer: Arc<Slot>,
    metrics: ExchangeMetrics,
    pending: bool,
}

impl ExchangeLink<'_, '_, '_> {
    pub fn metrics(&self) -> ExchangeMetrics {
        self.metrics
    }

    /// Enqueue both DMA legs. A subsequent kernel on this stream can
    /// immediately consume the packet. Failure disconnects the peer.
    pub fn exchange(&mut self, packet: &DeviceBuffer) -> Result<()> {
        // On any error or unwind, drop the channel *before* waiting for
        // outstanding work. No stream ever waits on an unrecorded event.
        let endpoint = self
            .endpoint
            .take()
            .ok_or_else(|| error("exchange closed"))?;
        let local = &self.local;
        let peer = &self.peer;
        if packet.byte_len() < local.send.end.max(local.receive.end) {
            return Err(error("device packet shorter than exchange ranges"));
        }
        let base = self.exec.ptr(packet)?;
        let stream = self.exec.stream_handle() as sys::CUstream;
        let flags = sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT;
        let down = local.send.len();
        let up = local.receive.len();
        self.pending = true;
        // SAFETY: ptr checks the tenferro allocation domain and tensor
        // retirement follows this stream. The ranges above cover each DMA.
        // Raw driver copies create no Rust references to asynchronous data.
        // Bind checked that peer.send and local.receive have the same size.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(local.pinned, base + local.send.start as u64, down, stream)
                .result()
                .map_err(cuda)?;
            count(|c| {
                c.download_calls += 1;
                c.download_bytes += down as u64;
            });
            driver::event::record(local.ready, stream).map_err(cuda)?;
            if !matches!(endpoint.meet(Message::Ready)?, Message::Ready) {
                return Err(error("peer did not submit a matching exchange"));
            }
            driver::stream::wait_event(stream, peer.ready, flags).map_err(cuda)?;
            sys::cuMemcpyHtoDAsync_v2(base + local.receive.start as u64, peer.pinned, up, stream)
                .result()
                .map_err(cuda)?;
            count(|c| {
                c.upload_calls += 1;
                c.upload_bytes += up as u64;
            });
            // Wait for the peer to finish reading before overwriting the
            // slot. Each phase also guarantees that both previous waits
            // have been submitted before their event can be re-recorded.
            driver::event::record(local.consumed, stream).map_err(cuda)?;
            if !matches!(endpoint.meet(Message::Consumed)?, Message::Consumed) {
                return Err(error("peer did not consume the packet"));
            }
            driver::stream::wait_event(stream, peer.consumed, flags).map_err(cuda)?;
        }
        self.endpoint = Some(endpoint);
        self.metrics.exchanges += 1;
        self.metrics.download_bytes += down as u64;
        self.metrics.upload_bytes += up as u64;
        self.metrics.event_waits += 2;
        Ok(())
    }

    /// Drain once at the end of a series and propagate local or peer failure.
    pub fn finish(self) -> Result<()> {
        self.finish_into_endpoint().map(drop)
    }

    /// Drain both streams and recover the endpoint for a different packet
    /// layout. Both workers must rebind after the same number of exchanges.
    pub fn finish_into_endpoint(mut self) -> Result<DeviceExchange> {
        let endpoint = self
            .endpoint
            .take()
            .ok_or_else(|| error("exchange closed"))?;
        if self.pending {
            self.exec.synchronize()?;
            self.pending = false;
        }
        if !matches!(endpoint.meet(Message::Finished)?, Message::Finished) {
            return Err(error("ranks submitted different numbers of exchanges"));
        }
        Ok(endpoint)
    }
}

impl Drop for ExchangeLink<'_, '_, '_> {
    fn drop(&mut self) {
        self.endpoint.take();
        if self.pending && self.exec.synchronize().is_err() {
            // If even terminal stream retirement failed, DMA completion is
            // unknown. Quarantine these two slots instead of freeing live
            // host memory or destroying events that may still be in use.
            std::mem::forget(self.local.clone());
            std::mem::forget(self.peer.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_allocations_keep_the_driver_error_and_requested_size() {
        use std::error::Error as _;
        use sys::CUresult::{CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_OUT_OF_MEMORY};
        use tenferro_tensor::ErrorKind;

        for (code, kind, bytes) in [
            (CUDA_ERROR_OUT_OF_MEMORY, ErrorKind::OutOfMemory, Some(4096)),
            (CUDA_ERROR_INVALID_VALUE, ErrorKind::RuntimeState, None),
        ] {
            let error = allocation_error(driver::DriverError(code), 4096);
            assert_eq!(error.kind(), kind);
            assert_eq!(error.requested_bytes(), bytes);
            let cause = error
                .source()
                .unwrap()
                .downcast_ref::<driver::DriverError>()
                .unwrap();
            assert_eq!(cause.0, code);
        }
        let error = cuda(driver::DriverError(CUDA_ERROR_OUT_OF_MEMORY));
        assert_eq!(error.kind(), ErrorKind::OutOfMemory);
        assert_eq!(error.requested_bytes(), None);
    }

    #[test]
    fn exchange_disconnect_unblocks_worker_during_submission() {
        let [local, peer] = DeviceExchange::pair();
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || local.meet(Message::Ready).is_err());
            // The peer observes the submitted event but fails before replying.
            assert!(matches!(peer.rx.recv(), Ok(Message::Ready)));
            drop(peer);
            assert!(worker.join().unwrap());
        });
    }

    #[test]
    fn exchange_disconnect_before_submission_is_an_error() {
        let [local, peer] = DeviceExchange::pair();
        drop(peer);
        assert!(local.meet(Message::Finished).is_err());
    }
}
