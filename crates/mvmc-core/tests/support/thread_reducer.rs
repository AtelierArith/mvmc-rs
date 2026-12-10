//! An in-process [`Reducer`] over `W` threads (issue #435): the test stand-in for the ungrouped
//! MPI communicator (`NSplitSize = 1`), so the default test suite checks the reductions of a
//! multi-rank run without an MPI launcher.
//!
//! Reduction order: [`ThreadReducer`] sums the contributions in rank order, as a left fold
//! `((v0 + v1) + v2) + ...`, identical on every walker. `MPI_Allreduce` leaves the order to the
//! MPI library, so the Rust sums can differ from C by last-bit roundoff for `W > 2`
//! (`W = 1` and `W = 2` are exact: one sum of two terms). Tolerances against the C fixtures
//! follow `tests/fixtures/mpi_matrix_179/README.md`.
#![allow(dead_code)]

use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};

use mvmc_core::Reducer;
use num_complex::Complex64;

#[derive(Debug)]
struct CommState {
    /// Number of participants that arrived at the current barrier generation.
    arrived: usize,
    generation: u64,
}

/// Each walker stages independently; readers may copy the reduced result concurrently.
/// The communicator's second barrier protects both buffers between generations.
#[derive(Debug)]
struct CollectiveBuffers<T> {
    contributions: Vec<Mutex<Vec<T>>>,
    result: RwLock<Vec<T>>,
}

impl<T> CollectiveBuffers<T> {
    fn new(size: usize) -> Self {
        Self {
            contributions: (0..size).map(|_| Mutex::new(Vec::new())).collect(),
            result: RwLock::new(Vec::new()),
        }
    }
}

/// Shared state of `W` walker threads standing in for one MPI communicator.
#[derive(Debug)]
pub struct ThreadComm {
    size: usize,
    state: Mutex<CommState>,
    cv: Condvar,
    f64s: CollectiveBuffers<f64>,
    c64s: CollectiveBuffers<Complex64>,
    i64s: CollectiveBuffers<i64>,
}

impl ThreadComm {
    /// A communicator of `size` walkers.
    pub fn new(size: usize) -> Arc<Self> {
        Arc::new(Self {
            size,
            state: Mutex::new(CommState {
                arrived: 0,
                generation: 0,
            }),
            cv: Condvar::new(),
            f64s: CollectiveBuffers::new(size),
            c64s: CollectiveBuffers::new(size),
            i64s: CollectiveBuffers::new(size),
        })
    }

    /// Block until all `size` walkers called `barrier` (reusable).
    fn barrier(&self) {
        let mut st = self.state.lock().expect("thread comm lock");
        let generation = st.generation;
        st.arrived += 1;
        if st.arrived == self.size {
            st.arrived = 0;
            st.generation += 1;
            self.cv.notify_all();
        } else {
            while st.generation == generation {
                st = self.cv.wait(st).expect("thread comm wait");
            }
        }
    }

    /// Reduce once, on the last arrival, then copy only the result to each rank.
    /// The second barrier keeps the result immutable until every rank has read it.
    /// Only the reduction holds the communicator mutex; large input/output copies use
    /// per-rank locks and concurrent read locks. Arithmetic remains in rank order.
    fn collective<T: Clone>(
        &self,
        rank: usize,
        data: &mut [T],
        buffers: &CollectiveBuffers<T>,
        reduce: impl FnOnce(&mut Vec<T>, &[MutexGuard<'_, Vec<T>>]),
    ) {
        {
            let mut slot = buffers.contributions[rank]
                .lock()
                .expect("contribution lock");
            slot.clear();
            slot.extend_from_slice(data);
        }
        let mut st = self.state.lock().expect("thread comm lock");
        let generation = st.generation;
        st.arrived += 1;
        if st.arrived == self.size {
            let contributions: Vec<_> = buffers
                .contributions
                .iter()
                .map(|slot| slot.lock().expect("contribution lock"))
                .collect();
            let mut result = buffers.result.write().expect("collective result lock");
            result.clone_from(&contributions[0]);
            reduce(&mut result, &contributions);
            st.arrived = 0;
            st.generation += 1;
            self.cv.notify_all();
        } else {
            while st.generation == generation {
                st = self.cv.wait(st).expect("thread comm wait");
            }
        }
        drop(st);
        {
            let result = buffers.result.read().expect("collective result lock");
            data.clone_from_slice(&result);
        }
        self.barrier();
    }

    /// Concatenate the ranks' rows in rank order on rank 0; `None` on the others. Only
    /// rank 0 holds the result. Each rank's staged copy is released as rank 0 reads it.
    fn gather<T: Clone>(
        &self,
        rank: usize,
        data: &[T],
        buffers: &CollectiveBuffers<T>,
    ) -> Option<Vec<T>> {
        {
            let mut slot = buffers.contributions[rank]
                .lock()
                .expect("contribution lock");
            slot.clear();
            slot.extend_from_slice(data);
        }
        self.barrier();
        let gathered = (rank == 0).then(|| {
            let mut gathered = Vec::with_capacity(data.len() * self.size);
            for slot in &buffers.contributions {
                gathered.extend(std::mem::take(
                    &mut *slot.lock().expect("contribution lock"),
                ));
            }
            gathered
        });
        // No rank may stage the next collective before rank 0 has read its slot.
        self.barrier();
        gathered
    }
}

/// [`Reducer`] over `W` walker threads: the in-process equivalent of an ungrouped
/// `MpiContext` (`NSplitSize = 1`, every rank its own chain).
#[derive(Debug, Clone)]
pub struct ThreadReducer {
    comm: Arc<ThreadComm>,
    rank: usize,
    group_base: usize,
}

impl ThreadReducer {
    /// Handle of walker `rank` (0-based) in `comm`; walker `rank` is seeded with the offset
    /// `group_base + rank`.
    pub fn new(comm: Arc<ThreadComm>, rank: usize, group_base: usize) -> Self {
        assert!(rank < comm.size);
        Self {
            comm,
            rank,
            group_base,
        }
    }
}

impl Reducer for ThreadReducer {
    fn allreduce_sum_f64(&self, buf: &mut [f64]) {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.f64s, |sum, all| {
                    for rank in &all[1..] {
                        for (acc, value) in sum.iter_mut().zip(rank.iter()) {
                            *acc += *value;
                        }
                    }
                });
        }
    }

    fn allreduce_sum_c64(&self, buf: &mut [Complex64]) {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.c64s, |sum, all| {
                    for rank in &all[1..] {
                        for (acc, value) in sum.iter_mut().zip(rank.iter()) {
                            acc.re += value.re;
                            acc.im += value.im;
                        }
                    }
                });
        }
    }

    fn allreduce_sum_i64(&self, buf: &mut [i64]) {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.i64s, |sum, all| {
                    for rank in &all[1..] {
                        for (acc, value) in sum.iter_mut().zip(rank.iter()) {
                            *acc += *value;
                        }
                    }
                });
        }
    }

    fn world_rank(&self) -> usize {
        // The walker stands in for C rank `group_base + rank` (its seed offset).
        self.group_base + self.rank
    }

    fn gather_f64_to_root(&self, local: &[f64]) -> Result<Option<Vec<f64>>, String> {
        Ok(self.comm.gather(self.rank, local, &self.comm.f64s))
    }

    fn broadcast_f64(&self, root: usize, buf: &mut [f64]) -> Result<(), String> {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.f64s, |result, all| {
                    if root != 0 {
                        result.clone_from(&all[root]);
                    }
                });
        }
        Ok(())
    }

    fn broadcast_c64(&self, root: usize, buf: &mut [Complex64]) {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.c64s, |result, all| {
                    if root != 0 {
                        result.clone_from(&all[root]);
                    }
                });
        }
    }

    fn broadcast_i64(&self, root: usize, buf: &mut [i64]) -> Result<(), String> {
        if self.comm.size > 1 {
            self.comm
                .collective(self.rank, buf, &self.comm.i64s, |result, all| {
                    if root != 0 {
                        result.clone_from(&all[root]);
                    }
                });
        }
        Ok(())
    }

    fn barrier(&self) {
        if self.comm.size > 1 {
            self.comm.barrier();
        }
    }

    fn sampling_max_info(&self, info: i32) -> Result<i32, String> {
        if self.comm.size == 1 {
            return Ok(info);
        }
        let mut result = [i64::from(info)];
        self.comm
            .collective(self.rank, &mut result, &self.comm.i64s, |result, all| {
                result[0] = all.iter().map(|v| v[0]).max().expect("nonempty");
            });
        Ok(result[0] as i32)
    }

    fn world_size(&self) -> usize {
        self.comm.size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn seed_offset(&self) -> usize {
        self.group_base + self.rank
    }
}
