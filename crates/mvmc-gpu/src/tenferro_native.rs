//! Tensor-native batched Pfaffian and inverse on tenferro `CpuEngine`.
//!
//! This CPU reference uses a host view of complex pivot candidates. The resident
//! CUDA implementation has its own device kernels. The plane axis `P = NQP * B`
//! trails in tenferro tensors (`[n, n, P]` matrices, `[n, P]` vectors, `[P]` scalars).
//! Each operation runs on the whole batch. Elementwise operations broadcast
//! trailing axes as read views. Keep a middle singleton for a column `[n, 1, P]`
//! and let a row `[n, P]` align with the last two axes of `[n, n, P]`.
//!
//! Algorithm (mirrors `pfapack::dsktf2` + `utu2pfa` + `utu2inv`):
//!
//! 1. LTL^T with partial pivoting. For `k0 = n-1 .. 1` the pivot row is the first argmax of
//!    `|A[0..=kk, k0]|` (`kk = k0 - 1`, complex score `|Re| + |Im|`),
//!    found with `reduce_max` + `compare` + `select` +
//!    `reduce_min` (there is no argmax op: tensor4all/tenferro-rs#1976). The row/column swap
//!    is a full congruence `A <- P A P^T` with batch-varying `kp`, expressed with one-hot
//!    masks, `select` and `reduce_sum` (there is no in-place row/column swap with
//!    batch-varying indices: tensor4all/tenferro-rs#2008). The skew rank-2 update follows
//!    the Fortran DSKR2 and ZSKR2 order `(c + x t1) - y t2`. Numerical checks
//!    allow for rounding, including differences in complex division.
//! 2. Pfaffian: sequential product of `A[i, i+1]` times the pivot sign.
//! 3. Inverse: solve the whole batch of unit upper-triangular systems with tenferro,
//!    then apply the skew-tridiagonal solve by row recurrences over `[1, n, P]` slices and
//!    apply the final pivot permutations with plane-indexed gathers for large planes
//!    or one-hot products for small planes.
//!    The operation order differs from pfapack, so the inverse agrees only to rounding.
//!
//! Zero-pivot planes keep their state frozen (masked `select`) like pfapack's `continue`.

use std::marker::PhantomData;

use num_complex::Complex64;
use pfapack::julia_complex::{binary_step, needs_range_check, range_quotient, unit_divisor};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Diag, LinalgOps, TriangularSolveOptions, Uplo};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    AsView, CompareDir, ContractionScalar, DType, DotGeneralConfig, Engine, GatherConfig,
    PadConfig, SliceConfig, Tensor, TensorRead, TensorWrite, TypedTensorView,
};

use crate::{BatchOutput, Error, PfScalar, PlaneStatus};

type R<X> = tenferro_tensor::Result<X>;

// Preserve the divisor for signed-unit products near overflow (#1514)
// and the operands of a tiny quotient in a large-pivot row (#1515).
// Ordinary batches allocate nothing here.
#[derive(Default)]
struct RowDivisions<T> {
    max_edge: f64,
    large_products: bool,
    units: Vec<(usize, Complex64)>,
    tiny: Vec<(usize, T, T)>,
}

struct Ops<'a, T: PfScalar> {
    sess: &'a mut dyn Engine,
    /// Number of tenferro session operations issued (reported with `MVMC_GPU_NATIVE_OPCOUNT=1`).
    ops: usize,
    n: usize,
    p: usize,
    _marker: PhantomData<T>,
}

impl<'a, T: PfScalar> Ops<'a, T> {
    fn s(&mut self) -> &mut dyn Engine {
        self.ops += 1;
        &mut *self.sess
    }

    // ----- constants and shape plumbing -------------------------------------------------

    // Only singleton axes change. Owned CpuEngine results can reuse their storage.
    fn rs(&mut self, mut t: Tensor, shape: &[usize]) -> R<Tensor> {
        if t.try_reshape_in_place(shape) {
            Ok(t)
        } else {
            t.reshape(shape, self.s())
        }
    }

    fn sl(&mut self, t: &Tensor, starts: &[usize], limits: &[usize]) -> R<Tensor> {
        let config = SliceConfig {
            starts: starts.to_vec(),
            limits: limits.to_vec(),
            strides: vec![1; starts.len()],
        };
        t.slice(config, self.s())
    }

    fn pad(&mut self, t: &Tensor, low: &[i64], high: &[i64]) -> R<Tensor> {
        let config = PadConfig {
            edge_padding_low: low.to_vec(),
            edge_padding_high: high.to_vec(),
            interior_padding: vec![0; low.len()],
        };
        t.pad(config, self.s())
    }

    /// Write the same slice coordinates across all planes. Only the start vector
    /// is host metadata; the whole update is one concrete tenferro operation.
    fn update<const D: usize>(
        &mut self,
        a: &Tensor,
        values: &Tensor,
        starts: [i64; D],
    ) -> R<Tensor> {
        let starts = Tensor::from_vec_col_major(vec![D], starts.to_vec())?;
        a.dynamic_update_slice(values, &starts, self.s())
    }

    /// Index along the first axis, shared by all planes.
    fn iota(len: usize) -> R<Tensor> {
        Tensor::from_vec_col_major([len, 1], (0..len).map(|i| i as f64).collect())
    }

    // ----- small helpers over the session -----------------------------------------------

    fn add(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        a.add(b, self.s())
    }
    fn sub(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        a.sub(b, self.s())
    }
    fn mul(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        a.mul(b, self.s())
    }
    fn div(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        a.div(b, self.s())
    }
    fn neg(&mut self, a: &Tensor) -> R<Tensor> {
        a.neg(self.s())
    }
    fn select(&mut self, pred: &Tensor, a: &Tensor, b: &Tensor) -> R<Tensor> {
        pred.where_select(a, b, self.s())
    }
    fn cmp(&mut self, a: &Tensor, b: &Tensor, dir: CompareDir) -> R<Tensor> {
        a.compare(b, dir, self.s())
    }

    /// Batched matrix product `lhs[:, :, p] * rhs[:, :, p]` (contract `lhs` dim 1 with `rhs`
    /// dim 0, batch on the trailing axis).
    fn bmm(&mut self, lhs: &Tensor, rhs: &Tensor) -> R<Tensor> {
        let config = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [2].as_slice().into(),
            rhs_batch_dims: [2].as_slice().into(),
        };
        lhs.dot_general(rhs, config, self.s())
    }

    /// `lhs[:, :, p]^T * rhs[:, :, p]`.
    fn bmm_tn(&mut self, lhs: &Tensor, rhs: &Tensor) -> R<Tensor> {
        let config = DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [2].as_slice().into(),
            rhs_batch_dims: [2].as_slice().into(),
        };
        lhs.dot_general(rhs, config, self.s())
    }

    /// `|re| + |im|` (BLAS `izamax` magnitude; `|x|` for reals) as an `f64` tensor.
    fn magnitude(&mut self, t: &Tensor) -> R<Tensor> {
        if !T::IS_COMPLEX {
            return t.abs(self.s());
        }
        // Reduce only the two real lanes of each entry. Applying abs to a
        // complex input would rank pivots by their Euclidean modulus.
        let lanes = t.as_real_view()?;
        // Reuse lane zero of the compact [component, row, plane] column
        // for the exceptional-value correction, without a per-column cast.
        let real = TypedTensorView::from_slice(
            t.shape(),
            &lanes.strides()[1..],
            0,
            lanes.as_slice::<f64>()?,
        )?;
        let mut sums = self
            .s()
            .reduce_abs_sum_read(TensorRead::from_view(lanes), &[0])?;
        // The previous imaginary-lane extraction took Re(i z), including
        // the product 0 * Re(z). Retain its NaN for infinite real parts
        // so that the first zero-pivot diagnostic stays unchanged.
        self.s().axpby_read_into_accum(
            ContractionScalar::F64(0.),
            real.into_tensor_read()?,
            ContractionScalar::F64(1.),
            TensorWrite::from_tensor(&mut sums),
        )?;
        Ok(sums)
    }

    /// Componentwise finiteness, preserving the shape of the input.
    fn is_finite(&mut self, t: &Tensor) -> R<Tensor> {
        // Match the batched Rust device solver. Each finite component
        // subtracts to zero, while NaN and either infinity yield NaN.
        // A complex modulus can overflow even when both components fit.
        let diff = self.sub(t, t)?;
        let zero = Tensor::zeros(T::dtype(), [])?;
        self.cmp(&diff, &zero, CompareDir::Eq)
    }

    // ----- stage 1: LTL^T ----------------------------------------------------------------

    /// Reconstruct each skew plane from the authoritative strict upper triangle.
    /// Borrow its ordinary transpose, keeping the trailing plane axis in place.
    fn skew_from_upper(&mut self, a: &Tensor) -> R<Tensor> {
        let upper = a
            .triu(1, self.s())?
            .into_typed::<T>()
            .map_err(|err| err.into_parts().1)?;
        let lower = upper.as_view().transpose_view([1, 0, 2])?;
        self.s()
            .sub_read(upper.as_read(), lower.into_tensor_read()?)
    }

    // Keep the tenferro broadcast products. Which term vanishes can
    // differ even between two entries in the same column. Share the
    // per-entry exactness proof with the scalar path (#1478, #1521).
    fn repair_isolated_terms(
        k: usize,
        x: &Tensor,
        y: &Tensor,
        pivot: &Tensor,
        scaled_y: Option<&Tensor>,
        [block, add, sub]: [&mut Tensor; 3],
        pending: &mut Vec<(usize, pfapack::ltl::PairedEntry)>,
    ) -> R<()> {
        let x = x.as_slice::<Complex64>()?;
        let y = y.as_slice::<Complex64>()?;
        let scaled_y = scaled_y.map(|v| v.as_slice::<Complex64>()).transpose()?;
        for (q, &p) in pivot.as_slice::<Complex64>()?.iter().enumerate() {
            let col = q * k..(q + 1) * k;
            let Some(ratios) = pfapack::ltl::IsolatedRank2::new(&x[col.clone()], &y[col], p) else {
                continue;
            };
            // Shape [k, k, P], with the row index contiguous. The lower
            // triangle is reconstructed after the sum and subtraction.
            let plane = q * k * k..(q + 1) * k * k;
            let c = &mut block.as_slice_mut::<Complex64>()?[plane.clone()];
            if let Some(entry) = ratios.paired_entry(|i, j| c[i + j * k]) {
                pending.push((q, entry));
            }
            let a = &mut add.as_slice_mut::<Complex64>()?[plane.clone()];
            let b = &mut sub.as_slice_mut::<Complex64>()?[plane];
            for j in 1..k {
                if scaled_y.is_some_and(|v| !v[q * k + j].is_finite()) && !ratios.tiny_pivot() {
                    continue;
                }
                for i in 0..j {
                    let t = i + j * k;
                    (c[t], a[t], b[t]) = ratios.terms(i, j, c[t], a[t], b[t]);
                }
            }
        }
        Ok(())
    }

    /// Returns `(A_factored, pivots (n x [P] f64, 0-based), info [P] f64 (1-based row, 0 = ok))`.
    fn ltl(&mut self, mut a: Tensor) -> R<(Tensor, Vec<Tensor>, Tensor)> {
        let (n, p) = (self.n, self.p);
        // A whole-row/column swap can move unchecked lower entries into
        // the active upper triangle. The sole 2x2 pivot never swaps.
        if n > 2 {
            a = self.skew_from_upper(&a)?;
        }
        let zero = Tensor::zeros(T::dtype(), [])?;
        let one = Tensor::ones(T::dtype(), [])?;
        let zero_f = Tensor::zeros(DType::F64, [])?;
        let big = Tensor::full(DType::F64, [], 1.0e30)?;
        let iota_rows = self.rs(Self::iota(n)?, &[n, 1, 1])?;
        let mut info = Tensor::zeros(DType::F64, [p])?;
        let mut pivs: Vec<Option<Tensor>> = (0..n).map(|_| None).collect();
        pivs[n - 1] = Some(Tensor::full(DType::F64, [p], (n - 1) as f64)?);
        let mut pending = Vec::new();
        let mut coupled = Vec::new();
        if n == 6 {
            for (q, plane) in a.as_slice::<T>()?.as_chunks::<36>().0.iter().enumerate() {
                if let Some(proof) =
                    pfapack::ltl::CoupledMinors::from_upper(|i, j| plane[i + 6 * j])
                {
                    coupled.push((q, proof));
                }
            }
        }

        for k0 in (1..n).rev() {
            let kk = k0 - 1;
            // Pivot search: first argmax of |A[0..=kk, k0]| (tenferro-rs#1976: no argmax op).
            let col = self.sl(&a, &[0, k0, 0], &[kk + 1, k0 + 1, p])?;
            let col = self.rs(col, &[kk + 1, p])?;
            let mag = self.magnitude(&col)?;
            let colmax = mag.reduce_max(Some(&[0]), self.s())?;
            let eq = self.cmp(&mag, &colmax, CompareDir::Eq)?;
            let iota_k = Self::iota(kk + 1)?;
            let cand = self.select(&eq, &iota_k, &big)?;
            let kp = cand.reduce_min(Some(&[0]), self.s())?;
            let cap = Tensor::full(DType::F64, [], kk as f64)?;
            let kp = kp.minimum(&cap, self.s())?; // NaN columns would leave `big` behind
            let is_zero = self.cmp(&colmax, &zero_f, CompareDir::Eq)?;
            let kp = self.select(&is_zero, &cap, &kp)?; // no swap on a zero column
            let info_is_unset = self.cmp(&info, &zero_f, CompareDir::Eq)?;
            let row_f = Tensor::full(DType::F64, [], (kk + 1) as f64)?;
            let first = self.select(&is_zero, &row_f, &zero_f)?;
            info = self.select(&info_is_unset, &first, &info)?;

            // Row then column swap kk <-> kp with batch-varying kp (tenferro-rs#2008).
            let oh_rows = self.cmp(&iota_rows, &kp, CompareDir::Eq)?; // [n, 1, P]
            let sel = self.select(&oh_rows, &a, &zero)?;
            let row_kp = sel.reduce_sum(Some(&[0]), self.s())?; // [n(j), P]
            let row_kk = self.sl(&a, &[kk, 0, 0], &[kk + 1, n, p])?;
            let row_kp3 = self.rs(row_kp, &[1, n, p])?;
            let inner = self.select(&oh_rows, &row_kk, &a)?;
            let a1 = self.update(&inner, &row_kp3, [kk as i64, 0, 0])?;

            let oh_cols = self.rs(oh_rows, &[n, p])?;
            let sel = self.select(&oh_cols, &a1, &zero)?;
            let col_kp = sel.reduce_sum(Some(&[1]), self.s())?; // [n(i), P]
            let col_kk = self.sl(&a1, &[0, kk, 0], &[n, kk + 1, p])?;
            let col_kp3 = self.rs(col_kp, &[n, 1, p])?;
            let inner = self.select(&oh_cols, &col_kk, &a1)?;
            let a2 = self.update(&inner, &col_kp3, [0, kk as i64, 0])?;

            let a4 = if kk >= 1 {
                let tau = self.sl(&a2, &[kk, k0, 0], &[kk + 1, k0 + 1, p])?;
                let tau = self.rs(tau, &[p])?;
                let alpha = self.div(&one, &tau)?;
                let x = self.sl(&a2, &[0, k0, 0], &[kk, k0 + 1, p])?;
                let mut y = self.sl(&a2, &[0, kk, 0], &[kk, kk + 1, p])?;
                let t1 = self.mul(&alpha, &y)?;
                let mut t2 = self.mul(&alpha, &x)?;
                let overflow = t1.as_slice::<T>()?.iter().any(|v| !v.finite());
                if overflow && alpha.as_slice::<T>()?.iter().any(|v| !v.finite()) {
                    // An overflowing reciprocal affects every column. X/tau
                    // is bounded by pivoting. Freeze zero pivots below.
                    let finite = self.is_finite(&alpha)?;
                    let divisor = self.select(&is_zero, &one, &tau)?;
                    let ratio = self.div(&x, &divisor)?;
                    t2 = self.select(&finite, &t2, &ratio)?;
                }
                let t1j = self.rs(t1, &[kk, p])?;
                let t2j = self.rs(t2, &[kk, p])?;
                let mut blk = self.sl(&a2, &[0, 0, 0], &[kk, kk, p])?;
                let mut xt = self.mul(&x, &t1j)?;
                let mut yt = self.mul(&y, &t2j)?;
                let xs = self.rs(t2j, &[kk, 1, p])?;
                if overflow {
                    // Keep X_i * (alpha * Y_j) in every finite column.
                    // Moving alpha to X_i for the entire plane can erase a
                    // pivot even when only the unused Y_0 overflows (#1444).
                    let finite = self.is_finite(&t1j)?;
                    y = self.rs(y, &[kk, p])?;
                    let bounded = self.mul(&xs, &y)?;
                    xt = self.select(&finite, &xt, &bounded)?;
                }
                // Check the *finite* bounded products against the original
                // X,Y,tau. A rounded X/tau alone cannot prove cancellation.
                if T::IS_COMPLEX && kk > 1 {
                    Self::repair_isolated_terms(
                        kk,
                        &x,
                        &y,
                        &tau,
                        overflow.then_some(&t1j),
                        [&mut blk, &mut xt, &mut yt],
                        &mut pending,
                    )?;
                }
                let acc = self.add(&blk, &xt)?;
                let mut u = self.sub(&acc, &yt)?;
                if kk.is_multiple_of(2) && !pending.is_empty() {
                    let data = u.as_slice_mut::<Complex64>()?;
                    let rows = kp.as_slice::<f64>()?;
                    for (q, entry) in pending.drain(..) {
                        entry.restore(rows[q] as usize, &mut data[q * kk * kk..], kk);
                    }
                }
                if kk >= 2 && !coupled.is_empty() {
                    let data = u.as_slice_mut::<T>()?;
                    let rows = kp.as_slice::<f64>()?;
                    let pivots = tau.as_slice::<T>()?;
                    for (q, proof) in &mut coupled {
                        proof.restore(
                            kk,
                            rows[*q] as usize,
                            pivots[*q],
                            &mut data[*q * kk * kk..],
                            kk,
                        );
                    }
                }

                let unew = self.skew_from_upper(&u)?;
                let a3 = self.update(&a2, &unew, [0, 0, 0])?;
                self.update(&a3, &xs, [0, k0 as i64, 0])?
            } else {
                a2
            };
            // Zero-pivot planes are frozen (pfapack `continue`s before swapping/updating).
            a = self.select(&is_zero, &a, &a4)?;
            pivs[kk] = Some(kp);
        }
        let pivs = pivs
            .into_iter()
            .map(|x| x.expect("all pivots set"))
            .collect();
        Ok((a, pivs, info))
    }

    // ----- stage 2: Pfaffian ---------------------------------------------------------------

    // Both stages use the same superdiagonal A[i, i+1, :]. Extract it from
    // the shifted factor before the triangular solve assumes a unit diagonal.
    fn superdiagonal(&mut self, shifted: &Tensor) -> R<Vec<Tensor>> {
        let p = self.p;
        let entries = self.s().extract_diagonal_read(shifted.as_read(), 0, 1)?;
        (0..self.n - 1)
            .map(|i| {
                let row = self.sl(&entries, &[i, 0], &[i + 1, p])?;
                self.rs(row, &[p])
            })
            .collect()
    }

    fn pfaffian(&mut self, entries: &[Tensor], pivs: &[Tensor]) -> R<Tensor> {
        let p = self.p;
        let mut pf = Tensor::ones(T::dtype(), [p])?;
        let mut scales = pfapack::range::PivotProducts::default();
        for (i, e) in entries.iter().enumerate().step_by(2) {
            let mut next = self.mul(&pf, e)?;
            scales.correct_row(
                pf.as_slice::<T>()?,
                e.as_slice::<T>()?,
                next.as_slice_mut::<T>()?,
                i + 1 == entries.len(),
            );
            pf = next;
        }
        let mut sign = Tensor::ones(T::dtype(), [p])?;
        for (k, piv) in pivs.iter().enumerate() {
            let kf = Tensor::full(DType::F64, [], k as f64)?;
            let same = self.cmp(piv, &kf, CompareDir::Eq)?;
            let flipped = self.neg(&sign)?;
            sign = self.select(&same, &sign, &flipped)?;
        }
        self.mul(&sign, &pf)
    }

    // ----- stage 3: inverse ----------------------------------------------------------------

    // Keep the tenferro row division. Its scaled Smith numerator or
    // denominator can still lose the last finite quotient (#1458).
    fn divide_row(
        &mut self,
        rhs: &Tensor,
        pivot: &Tensor,
        divisions: &mut RowDivisions<T>,
    ) -> R<Tensor> {
        divisions.units.clear();
        divisions.tiny.clear();
        let mut result = self.div(rhs, pivot)?;
        if T::IS_COMPLEX {
            for (q, &z) in pivot.as_slice::<Complex64>()?.iter().enumerate() {
                if needs_range_check(z, divisions.max_edge) {
                    // [1, n, P] column-major rows are contiguous within a plane.
                    let span = q * self.n..(q + 1) * self.n;
                    let src = &rhs.as_slice::<Complex64>()?[span.clone()];
                    let dst = &mut result.as_slice_mut::<Complex64>()?[span];
                    for (j, (&a, b)) in src.iter().zip(dst).enumerate() {
                        if let Some(value) = range_quotient(a, z) {
                            *b = value;
                        }
                        // Even a well-scaled 1/z can round before the next
                        // multiplication by a much larger edge (#1514).
                        if let Some(w) = unit_divisor(a, z).filter(|_| b.is_finite()) {
                            divisions.units.push((q * self.n + j, w));
                        }
                    }
                }
            }
        }
        // Only inspect the tensor row of a plane with a very large
        // divisor. A zero quotient can hide a nonzero numerator.
        for (q, &d) in pivot.as_slice::<T>()?.iter().enumerate() {
            let [x, y] = d.scale_components();
            if x.abs().max(y.abs()) > f64::MIN_POSITIVE.sqrt().recip() {
                let span = q * self.n..(q + 1) * self.n;
                let src = &rhs.as_slice::<T>()?[span.clone()];
                let dst = &result.as_slice::<T>()?[span];
                for (j, (&a, &b)) in src.iter().zip(dst).enumerate() {
                    if a != T::ZERO
                        && b.scale_components()
                            .into_iter()
                            .all(|v| v.abs() < f64::MIN_POSITIVE)
                    {
                        divisions.tiny.push((q * self.n + j, a, d));
                    }
                }
            }
        }
        Ok(result)
    }

    /// One row of the skew-tridiagonal solve, across all columns and planes.
    fn solve_row<const FORWARD: bool>(
        &mut self,
        b: &Tensor,
        previous: &Tensor,
        edge: &Tensor,
        pivot: &Tensor,
        divisions: &mut RowDivisions<T>,
    ) -> R<Tensor> {
        let mut product = self.mul(previous, edge)?;
        let mut scaled = Vec::new();
        if !divisions.units.is_empty() {
            let edges = edge.as_slice::<Complex64>()?;
            let pivots = pivot.as_slice::<Complex64>()?;
            let rhs = b.as_slice::<Complex64>()?;
            let values = product.as_slice_mut::<Complex64>()?;
            for &(i, divisor) in &divisions.units {
                let q = i / self.n;
                if rhs[i] == Complex64::ZERO {
                    if let Some(value) = binary_step(divisor, edges[q], pivots[q]) {
                        scaled.push((i, if FORWARD { -value } else { value }));
                    }
                }
                if let Some(value) = range_quotient(edges[q], divisor) {
                    values[i] = value;
                }
            }
        }
        let combine = if FORWARD { Self::sub } else { Self::add };
        let numerator = combine(self, b, &product)?;
        let finite = numerator.as_slice::<T>()?.iter().all(|v| v.finite());
        // divide_row reuses the signed-unit list. Protect the preceding
        // row's exact quotient against a rounded retry.
        let check_products = T::IS_COMPLEX && (!finite || divisions.large_products);
        let protected = if check_products {
            std::mem::take(&mut divisions.units)
        } else {
            Vec::new()
        };
        let tiny = std::mem::take(&mut divisions.tiny);
        let result = self.divide_row(&numerator, pivot, divisions)?;
        let mut result = if finite {
            result
        } else {
            // A product can overflow before division by a large pivot (#1444).
            // Factor out the divisor only for those entries. A genuinely
            // unrepresentable inverse still fails at the batch boundary.
            let mut keep = self.is_finite(&numerator)?;
            if T::IS_COMPLEX {
                // Dividing first by a signed unit cannot recover range.
                // Avoid replaying the rounded reciprocal here (#1514).
                let rhs = b.as_slice::<T>()?;
                let pivots = pivot.as_slice::<T>()?;
                for (i, value) in keep.as_slice_mut::<bool>()?.iter_mut().enumerate() {
                    if !*value && rhs[i] == T::ZERO && pivots[i / self.n].is_axis_unit() {
                        *value = true;
                    }
                }
            }
            let rhs = self.div(b, pivot)?;
            let ratio = self.div(edge, pivot)?;
            let correction = self.mul(previous, &ratio)?;
            let recovered = combine(self, &rhs, &correction)?;
            self.select(&keep, &result, &recovered)?
        };
        // Both tensor orders can lose a component of a complex sum.
        // Check only failed entries and those in the largest exponent.
        if check_products {
            let prev = previous.as_slice::<T>()?;
            let edges = edge.as_slice::<T>()?;
            let pivots = pivot.as_slice::<T>()?;
            let rhs = b.as_slice::<T>()?;
            let num = numerator.as_slice::<T>()?;
            for (i, out) in result.as_slice_mut::<T>()?.iter_mut().enumerate() {
                if (!num[i].finite() || !out.finite() || out.has_top_exponent())
                    && rhs[i] == T::ZERO
                    && protected.binary_search_by_key(&i, |&(j, _)| j).is_err()
                {
                    let q = i / self.n;
                    let e = if FORWARD { -edges[q] } else { edges[q] };
                    if let Some(v) =
                        pfapack::range::recover_tridiagonal_product(prev[i], e, pivots[q])
                    {
                        *out = v;
                    }
                }
            }
        }
        // Reapply the directly evaluated quotient after the ordinary
        // tenferro division and any overflow recovery (#1444, #1514).
        if !scaled.is_empty() {
            let values = result.as_slice_mut::<Complex64>()?;
            for (i, value) in scaled {
                values[i] = value;
            }
        }
        // Reuse the tensor division and its storage. Unlike overflow, a
        // rounded-away product can leave a completely finite row (#1467).
        let divisors = pivot.as_slice::<T>()?;
        if tiny.is_empty() && !divisors.iter().any(|d| d.can_amplify()) {
            return Ok(result);
        }
        let edges = edge.as_slice::<T>()?;
        let rhs = b.as_slice::<T>()?;
        let prev = previous.as_slice::<T>()?;
        let num = numerator.as_slice::<T>()?;
        for (q, out) in result
            .as_slice_mut::<T>()?
            .chunks_exact_mut(self.n)
            .enumerate()
        {
            let span = q * self.n..(q + 1) * self.n;
            pfapack::range::repair_tridiagonal_row(
                &rhs[span.clone()],
                &prev[span.clone()],
                if FORWARD { -edges[q] } else { edges[q] },
                divisors[q],
                &num[span],
                out,
            );
        }
        if !tiny.is_empty() {
            let values = result.as_slice_mut::<T>()?;
            for (i, a, d) in tiny {
                let q = i / self.n;
                let e = if FORWARD { -edges[q] } else { edges[q] };
                if let Some(next) = T::RECOVER_QUOTIENT(rhs[i], (prev[i], a, d), e, divisors[q]) {
                    values[i] = next;
                }
            }
        }
        Ok(result)
    }

    fn inverse(&mut self, s: &Tensor, entries: &[Tensor], pivs: &[Tensor]) -> R<Tensor> {
        let (n, p) = (self.n, self.p);
        let m = n - 1;
        // The diagonal of this shifted slice stores the skew-tridiagonal entries,
        // not the implicit ones in the unit upper factor. Keep the stable solve
        // from #466 across all planes in a single tenferro call.
        let ones = Tensor::ones(T::dtype(), [m, p])?;
        let eye = self.s().embed_diagonal_read(ones.as_read(), 0, 1)?;
        let upper = TriangularSolveOptions::default()
            .uplo(Uplo::Upper)
            .diag(Diag::Unit);
        let x = s.triangular_solve_with(&eye, &upper, self.s())?;
        // M = [X 0; 0 1] with the last column e_{n-1}.
        let mpad = self.pad(&x, &[0, 0, 0], &[1, 1, 0])?;
        let one = Tensor::ones(T::dtype(), [1, 1, p])?;
        let mm = self.update(&mpad, &one, [m as i64, m as i64, 0])?;

        // vt[i] = -A[i, i+1].
        let vt = entries.iter().map(|e| self.neg(e)).collect::<R<Vec<_>>>()?;
        // Solve C = T^-1 M. Keep rows shaped [1, n, P] for concatenation
        // and broadcast the [P] superdiagonal entries over all columns.
        let row = |ops: &mut Self, i: usize| ops.sl(&mm, &[i, 0, 0], &[i + 1, n, p]);
        let mut rows: Vec<Option<Tensor>> = (0..n).map(|_| None).collect();
        let b0 = row(self, 0)?;
        let mut divisions = RowDivisions::default();
        if T::IS_COMPLEX {
            // The reverse sweep can apply an axis pivot before the
            // complex one. Bound both edge and edge/pivot in one pass.
            let mut min_axis = 1_f64;
            for (i, edge) in entries.iter().enumerate() {
                for z in edge.as_slice::<Complex64>()? {
                    let peak = z.re.abs().max(z.im.abs());
                    if i % 2 == 1 {
                        divisions.max_edge = divisions.max_edge.max(peak);
                    } else if peak != 0. && (z.re == 0. || z.im == 0.) {
                        min_axis = min_axis.min(peak);
                    }
                }
            }
            divisions.large_products = n >= 6 && divisions.max_edge >= 2_f64.powi(511);
            divisions.max_edge /= min_axis;
        }
        // Forward denominators are the unnegated superdiagonal entries.
        rows[1] = Some(self.divide_row(&b0, &entries[0], &mut divisions)?);
        for i in (2..n).step_by(2) {
            let bi = row(self, i)?;
            let previous = rows[i - 1].as_ref().expect("odd row computed");
            rows[i + 1] = Some(self.solve_row::<true>(
                &bi,
                previous,
                &vt[i - 1],
                &entries[i],
                &mut divisions,
            )?);
        }
        let bl = row(self, n - 1)?;
        rows[n - 2] = Some(self.divide_row(&bl, &vt[n - 2], &mut divisions)?);
        let mut i = n as isize - 3;
        while i >= 1 {
            let iu = i as usize;
            let bi = row(self, iu)?;
            let previous = rows[iu + 1].as_ref().expect("even row computed");
            rows[iu - 1] = Some(self.solve_row::<false>(
                &bi,
                previous,
                &vt[iu],
                &vt[iu - 1],
                &mut divisions,
            )?);
            i -= 2;
        }
        let refs: Vec<&Tensor> = rows
            .iter()
            .map(|r| r.as_ref().expect("all rows computed"))
            .collect();
        let c = Tensor::concatenate(&refs, 0, self.s())?; // [n, n, P]

        // W = M^T C, then the symmetric pivot permutation Out = Q^T W Q.
        let w = self.bmm_tn(&mm, &c)?;
        let iota_n = Self::iota(n)?;
        // Each plane needs its own mutable permutation.
        let mut idx = iota_n.broadcast_in_dim(&[n, p], &[0, 1], self.s())?;
        let zero = Tensor::zeros(DType::F64, [])?;
        for (j, piv) in pivs.iter().enumerate() {
            // swap idx[j] <-> idx[piv[j]]
            let oh = self.cmp(&iota_n, piv, CompareDir::Eq)?;
            let sel = self.select(&oh, &idx, &zero)?;
            let idx_t = sel.reduce_sum(Some(&[0]), self.s())?; // [P]
            let idx_j = self.sl(&idx, &[j, 0], &[j + 1, p])?;
            let idx_t_row = self.rs(idx_t, &[1, p])?;
            let inner = self.select(&oh, &idx_j, &idx)?;
            idx = self.update(&inner, &idx_t_row, [j as i64, 0])?;
        }
        self.permute_inverse(w, idx)
    }

    fn permute_inverse(&mut self, w: Tensor, idx: Tensor) -> R<Tensor> {
        let n = self.n;
        // The general gather kernel has a high cost per element. Two dense
        // tenferro products win for small planes. See gpu-readiness.md §11.5.
        let gather_from = if T::IS_COMPLEX { 256 } else { 512 };
        if n >= gather_from {
            return self.gather_permutation(&w, &idx);
        }
        // Q[i, c, P] = (i == idx[c, P]).
        let i3 = self.rs(Self::iota(n)?, &[n, 1, 1])?;
        let hit = self.cmp(&i3, &idx, CompareDir::Eq)?;
        let one = Tensor::ones(T::dtype(), [])?;
        let zero = Tensor::zeros(T::dtype(), [])?;
        let q = self.select(&hit, &one, &zero)?;
        let wq = self.bmm(&w, &q)?;
        self.bmm_tn(&q, &wq)
    }

    fn gather_permutation(&mut self, w: &Tensor, idx: &Tensor) -> R<Tensor> {
        let (n, p) = (self.n, self.p);
        // Qᵀ W Q at (i, j, k) is W[idx[i,k], idx[j,k], k]. Include the
        // plane in every index pair because GatherConfig has no batch axis.
        // [2,n,p] stores the same (source, plane) pairs for both gathers.
        let source = idx.cast(DType::I64, self.s())?;
        let source = self.rs(source, &[1, n, p])?;
        let planes = Tensor::from_vec_col_major([p], (0..p as i64).collect())?;
        let plane = planes.broadcast_in_dim(&[1, n, p], &[2], self.s())?;
        let pairs = Tensor::concatenate(&[&source, &plane], 0, self.s())?;
        let gather = |axis: usize| {
            let mut slice_sizes = vec![1, 1, 1];
            slice_sizes[1 - axis] = n;
            GatherConfig {
                offset_dims: vec![1 - axis],
                collapsed_slice_dims: vec![axis, 2],
                start_index_map: vec![axis, 2],
                index_vector_dim: 0,
                slice_sizes,
            }
        };
        let wq = w.gather(&pairs, gather(1), self.s())?;
        wq.gather(&pairs, gather(0), self.s())
    }
}

fn backend_err(err: impl std::fmt::Display) -> Error {
    Error::Backend(err.to_string())
}

fn solve<T: PfScalar>(
    s: &mut dyn Engine,
    n: usize,
    p: usize,
    planes: Tensor,
) -> R<(Tensor, Tensor, Tensor)> {
    let mut ops = Ops::<T> {
        sess: s,
        ops: 0,
        n,
        p,
        _marker: PhantomData,
    };
    let (a, pivs, info) = ops.ltl(planes)?;
    let shifted = ops.sl(&a, &[0, 1, 0], &[n - 1, n, p])?;
    let entries = ops.superdiagonal(&shifted)?;
    let pf_raw = ops.pfaffian(&entries, &pivs)?;
    let inv_raw = ops.inverse(&shifted, &entries, &pivs)?;

    // Status and masking: zero pivot -> info, else non-finite pf -> -1, else 0.
    let zero_f = Tensor::zeros(DType::F64, [])?;
    let failed_pivot = ops.cmp(&info, &zero_f, CompareDir::Gt)?;
    let finite = ops.is_finite(&pf_raw)?;
    let minus_one = Tensor::full(DType::F64, [], -1.0)?;
    let nonfinite_code = ops.select(&finite, &zero_f, &minus_one)?;
    let status = ops.select(&failed_pivot, &info, &nonfinite_code)?;
    let ok = ops.cmp(&status, &zero_f, CompareDir::Eq)?;
    let zero_t = Tensor::zeros(T::dtype(), [])?;
    // pf = 0 on a zero pivot, the computed (non-finite) value otherwise.
    let pf = ops.select(&failed_pivot, &zero_t, &pf_raw)?;
    let inv = ops.select(&ok, &inv_raw, &zero_t)?;
    if std::env::var_os("MVMC_GPU_NATIVE_OPCOUNT").is_some() {
        eprintln!("tenferro-native: n={n} planes={p} session ops={}", ops.ops);
    }
    Ok((pf, inv, status))
}

pub(crate) fn run<T: PfScalar>(
    planes: Vec<T>,
    n: usize,
    count: usize,
) -> crate::Result<BatchOutput<T>> {
    let input = Tensor::from_vec_col_major([n, n, count], planes).map_err(backend_err)?;
    let mut backend = CpuEngine::serial();
    let (pf, inv, status) = solve::<T>(&mut backend, n, count, input).map_err(backend_err)?;
    let (_, pf) = pf.into_vec_col_major::<T>().map_err(backend_err)?;
    let (_, inv) = inv.into_vec_col_major::<T>().map_err(backend_err)?;
    let status = status
        .as_slice::<f64>()
        .map_err(backend_err)?
        .iter()
        .map(|&c| PlaneStatus::from_code(c as i32))
        .collect();
    Ok((pf, inv, status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn complex_pivots_use_izamax_and_keep_the_first_tie_in_each_plane() {
        let (n, p) = (4, 3);
        let mut engine = CpuEngine::serial();
        let mut ops = Ops::<Complex64> {
            sess: &mut engine,
            ops: 0,
            n,
            p,
            _marker: PhantomData,
        };
        let mut planes = vec![Complex64::ZERO; n * n * p];
        // |−3| + |4| beats 6 and ties 7. The Euclidean modulus is only 5.
        for (plane, upper) in planes.chunks_exact_mut(n * n).zip([
            [(-3., 4.), (6., 0.), (0., 0.)],
            [(0., 1.), (-3., 4.), (0., -7.)],
            [(0., -0.), (-0., 0.), (0., 0.)],
        ]) {
            for (i, (re, im)) in upper.into_iter().enumerate() {
                plane[i + n * 3] = Complex64::new(re, im);
                plane[3 + n * i] = -plane[i + n * 3];
            }
        }
        let (_, pivots, info) = ops
            .ltl(Tensor::from_vec_col_major(vec![n, n, p], planes).unwrap())
            .unwrap();
        // Pivot indices are integer metadata. A zero column skips the swap.
        assert_eq!(pivots[2].as_slice::<f64>().unwrap(), [0., 1., 2.]);
        assert_eq!(info.as_slice::<f64>().unwrap()[2], 3.);
    }

    #[test]
    fn complex_pivot_magnitudes_preserve_nonfinite_lane_semantics() {
        let mut engine = CpuEngine::serial();
        let mut ops = Ops::<Complex64> {
            sess: &mut engine,
            ops: 0,
            n: 4,
            p: 2,
            _marker: PhantomData,
        };
        let col = Tensor::from_vec_col_major(
            vec![3, 2],
            vec![
                Complex64::new(f64::NAN, 3.),
                Complex64::new(2., f64::NAN),
                Complex64::new(f64::INFINITY, 1.),
                Complex64::new(f64::NEG_INFINITY, 0.),
                Complex64::new(-2., f64::NEG_INFINITY),
                Complex64::new(f64::MAX, -f64::MAX),
            ],
        )
        .unwrap();
        let mag = ops.magnitude(&col).unwrap();
        assert_eq!(mag.shape(), col.shape());
        let mag = mag.as_slice::<f64>().unwrap();
        assert!(mag[..4].iter().all(|x| x.is_nan()));
        assert!(mag[4..]
            .iter()
            .all(|x| x.is_infinite() && x.is_sign_positive()));
    }

    #[test]
    fn ltl_updates_strict_upper_and_skips_a_late_zero_pivot_per_plane() {
        fn check<T: crate::testkit::TestScalar>() {
            let (n, p) = (4, 3);
            let mut engine = CpuEngine::serial();
            let mut ops = Ops::<T> {
                sess: &mut engine,
                ops: 0,
                n,
                p,
                _marker: PhantomData,
            };
            // No permutations. The first pivot is 4 in every plane, the
            // second is zero only in the middle plane. Inspect the factors
            // directly, before the public API zeros a singular inverse.
            let mut planes = vec![T::zero(); n * n * p];
            let tau = T::from_pair(4.0, 0.0);
            let y = T::from_pair(1.0, 0.5);
            for (k, a) in planes.chunks_exact_mut(n * n).enumerate() {
                a[4] = T::one();
                a[12] = T::from_pair(k as f64, 1.0);
                a[14] = tau;
                if k != 1 {
                    a[9] = y;
                }
                for (i, j) in [(0, 1), (0, 3), (2, 3), (1, 2)] {
                    a[j + n * i] = -a[i + n * j];
                }
            }
            let input = Tensor::from_vec_col_major([n, n, p], planes.clone()).unwrap();
            let (a, _, info) = ops.ltl(input).unwrap();
            let rows = info.as_slice::<f64>().unwrap();
            assert_eq!(
                rows.iter().map(|&r| r as i32).collect::<Vec<_>>(),
                [0, 2, 0]
            );
            for a in planes.chunks_exact_mut(n * n) {
                // A01 <- A01 + A03 A12 / A23; no conjugation.
                a[4] = a[4] + a[12] * a[9] / tau;
                a[1] = -a[4];
                a[12] = a[12] / tau;
            }
            // Small dyadic inputs, one complex product and addition, and
            // scaling by a power of two. Allow roundoff in both components.
            for (&actual, expected) in a.as_slice::<T>().unwrap().iter().zip(planes) {
                assert!((actual - expected).modulus() <= 8.0 * f64::EPSILON);
            }
        }
        check::<f64>();
        check::<Complex64>();
    }

    #[test]
    fn large_inverse_permutations_gather_within_each_plane() {
        fn check<T: PfScalar>(n: usize) {
            let p = 2;
            let mut engine = CpuEngine::serial();
            let mut ops = Ops::<T> {
                sess: &mut engine,
                ops: 0,
                n,
                p,
                _marker: PhantomData,
            };
            let order = |i: usize, k: usize| (i + 3 + k) % n;
            let indices = (0..n * p).map(|i| order(i % n, i / n) as f64).collect();
            let idx = Tensor::from_vec_col_major([n, p], indices).unwrap();
            let entry = |i: usize| T::from_parts(i as f64, -(i as f64));
            let w =
                Tensor::from_vec_col_major([n, n, p], (0..n * n * p).map(entry).collect()).unwrap();
            let result = ops.permute_inverse(w, idx).unwrap();
            for (offset, &value) in result.as_slice::<T>().unwrap().iter().enumerate() {
                let k = offset / (n * n);
                let i = order(offset % n, k);
                let j = order((offset / n) % n, k);
                // Gather copies these integer labels without arithmetic.
                assert_eq!(value, entry(i + n * (j + n * k)));
            }
        }
        check::<f64>(512);
        check::<Complex64>(256);
    }

    #[test]
    fn finiteness_checks_each_pfaffian_component() {
        fn check<T: PfScalar>(values: &[T], expected: &[bool]) {
            let mut engine = CpuEngine::serial();
            let mut ops = Ops::<T> {
                sess: &mut engine,
                ops: 0,
                n: 6,
                p: values.len(),
                _marker: PhantomData,
            };
            let pf = Tensor::from_vec_col_major([values.len()], values.to_vec()).unwrap();
            let finite = ops.is_finite(&pf).unwrap();
            assert_eq!(finite.as_slice::<bool>().unwrap(), expected);
        }
        check(
            &[
                f64::MAX,
                -f64::MAX,
                -0.,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ],
            &[true, true, true, false, false, false],
        );
        check(
            &[
                Complex64::new(f64::MAX, -f64::MAX),
                Complex64::new(f64::NAN, 1.),
                Complex64::new(1., f64::NAN),
                Complex64::new(f64::INFINITY, 1.),
                Complex64::new(1., f64::NEG_INFINITY),
                Complex64::new(-0., 0.),
            ],
            &[true, false, false, false, false, true],
        );
    }
}
