//! Temporary stage clocks injected by instrument.py into disposable checkouts.
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

thread_local! { static PATH: Cell<usize> = const { Cell::new(2) }; }
static CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) struct Path(usize);

impl Drop for Path {
    fn drop(&mut self) {
        PATH.set(self.0);
    }
}

pub(crate) fn sampling() -> Path {
    Path(PATH.replace(0))
}

pub(crate) fn virtual_move() -> Path {
    Path(PATH.replace(1))
}

pub(crate) struct Clock(Option<(usize, Instant)>);

impl Drop for Clock {
    fn drop(&mut self) {
        if let Some((slot, start)) = self.0 {
            NS[slot].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
            CALLS[slot].fetch_add(1, Relaxed);
        }
    }
}

fn stage(slot: usize) -> Clock {
    let path = PATH.get();
    Clock((path < 2).then(|| (4 * path + slot, Instant::now())))
}

pub(crate) fn assembly() -> Clock {
    stage(0)
}

pub(crate) fn factorization() -> Clock {
    stage(1)
}

pub(crate) fn inverse() -> Clock {
    stage(2)
}

pub(crate) fn collective() -> Clock {
    stage(3)
}

pub(crate) fn report() {
    let mut line = format!("backflow-stages pid={}", std::process::id());
    let stages = ["assembly", "factorization", "inverse", "collective"];
    for (p, path) in ["sampling", "virtual"].into_iter().enumerate() {
        for (s, stage) in stages.into_iter().enumerate() {
            let slot = 4 * p + s;
            let n = CALLS[slot].swap(0, Relaxed);
            let ms = NS[slot].swap(0, Relaxed) as f64 / 1.0e6;
            use std::fmt::Write;
            write!(&mut line, " {path}.{stage}={ms:.3}ms/{n}").unwrap();
        }
    }
    eprintln!("{line}");
}
