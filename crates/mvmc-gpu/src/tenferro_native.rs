//! Tensor-native batched Pfaffian and inverse on tenferro `CpuEngine`.
//!
//! This CPU reference uses a host view of complex pivot candidates. The resident
//! CUDA implementation has its own device kernels. The plane axis `P = NQP * B`
//! trails in tenferro tensors (`[n, n, P]` matrices, `[n, P]` vectors, `[P]` scalars).
//! Each operation runs on the whole batch.
//!
//! Algorithm (mirrors `pfapack::dsktf2` + `utu2pfa` + `utu2inv`):
//!
//! 1. LTL^T with partial pivoting. For `k0 = n-1 .. 1` the pivot row is the first argmax of
//!    `|A[0..=kk, k0]|` (`kk = k0 - 1`, complex score `|Re| + |Im|`),
//!    found with `reduce_max` + `compare` + `select` +
//!    `reduce_min` (there is no argmax op: tensor4all/tenferro-rs#1976). The row/column swap
//!    is a full congruence `A <- P A P^T` with batch-varying `kp`, expressed with one-hot
//!    masks, `select` and `reduce_sum` (there is no in-place row/column swap with
//!    batch-varying indices: tensor4all/tenferro-rs#2008). The skew rank-2 update uses the same
//!    elementwise operation order as pfapack (`(c + x t1) - y t2`). Numerical checks
//!    allow for rounding, including differences in complex division.
//! 2. Pfaffian: sequential product of `A[i, i+1]` times the pivot sign.
//! 3. Inverse: solve the whole batch of unit upper-triangular systems with tenferro,
//!    then apply the skew-tridiagonal solve by row recurrences over `[n, P]` slices and
//!    apply the final pivot permutations with plane-indexed gathers for large planes
//!    or one-hot products for small planes.
//!    The operation order differs from pfapack, so the inverse agrees only to rounding.
//!
//! Zero-pivot planes keep their state frozen (masked `select`) like pfapack's `continue`.

use std::marker::PhantomData;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::{Diag, LinalgOps, TriangularSolveOptions, Uplo};
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    AsView, CompareDir, ContractionScalar, DType, DotGeneralConfig, Engine, GatherConfig,
    PadConfig, SliceConfig, Tensor, TensorRead, TensorWrite, TypedTensorView,
};

use crate::{BatchOutput, Error, PfScalar, PlaneStatus};

type R<X> = tenferro_tensor::Result<X>;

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

    fn scalar(&mut self, v: f64) -> R<Tensor> {
        Tensor::from_vec_col_major([], vec![T::from_parts(v, 0.0)])
    }

    /// `T`-typed tensor filled with `v`.
    fn full(&mut self, shape: &[usize], v: f64) -> R<Tensor> {
        let c = self.scalar(v)?;
        c.broadcast_in_dim(shape, &[], self.s())
    }

    /// `f64` tensor filled with `v`.
    fn fullf(&mut self, shape: &[usize], v: f64) -> R<Tensor> {
        let c = Tensor::from_vec_col_major([], vec![v])?;
        c.broadcast_in_dim(shape, &[], self.s())
    }

    fn bc(&mut self, t: &Tensor, shape: &[usize], dims: &[usize]) -> R<Tensor> {
        t.broadcast_in_dim(shape, dims, self.s())
    }

    fn rs(&mut self, t: &Tensor, shape: &[usize]) -> R<Tensor> {
        t.reshape(shape, self.s())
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

    /// `f64` index vector `0..len` broadcast along a trailing plane axis: `[len, P]`.
    fn iota_p(&mut self, len: usize) -> R<Tensor> {
        let v = Tensor::from_vec_col_major([len], (0..len).map(|i| i as f64).collect())?;
        let p = self.p;
        v.broadcast_in_dim(&[len, p], &[0], self.s())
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

    /// Finite-value predicate of a `[P]` `T` tensor, as bool `[P]`.
    fn is_finite(&mut self, t: &Tensor) -> R<Tensor> {
        // Match Tr::finite in pfaffian_batched.cu. Each finite component
        // subtracts to zero, while NaN and either infinity yield NaN.
        // A complex modulus can overflow even when both components fit.
        let diff = self.sub(t, t)?;
        let zero = self.full(&[self.p], 0.)?;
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

    /// Returns `(A_factored, pivots (n x [P] f64, 0-based), info [P] f64 (1-based row, 0 = ok))`.
    fn ltl(&mut self, mut a: Tensor) -> R<(Tensor, Vec<Tensor>, Tensor)> {
        let (n, p) = (self.n, self.p);
        // A whole-row/column swap can move unchecked lower entries into
        // the active upper triangle. The sole 2x2 pivot never swaps.
        if n > 2 {
            a = self.skew_from_upper(&a)?;
        }
        let zeros3 = self.full(&[n, n, p], 0.0)?;
        let iota_n = self.iota_p(n)?;
        let mut info = self.fullf(&[p], 0.0)?;
        let mut pivs: Vec<Option<Tensor>> = (0..n).map(|_| None).collect();
        pivs[n - 1] = Some(self.fullf(&[p], (n - 1) as f64)?);

        for k0 in (1..n).rev() {
            let kk = k0 - 1;
            // Pivot search: first argmax of |A[0..=kk, k0]| (tenferro-rs#1976: no argmax op).
            let col = self.sl(&a, &[0, k0, 0], &[kk + 1, k0 + 1, p])?;
            let col = self.rs(&col, &[kk + 1, p])?;
            let mag = self.magnitude(&col)?;
            let colmax = mag.reduce_max(Some(&[0]), self.s())?;
            let colmax_b = self.bc(&colmax, &[kk + 1, p], &[1])?;
            let eq = self.cmp(&mag, &colmax_b, CompareDir::Eq)?;
            let iota_k = self.iota_p(kk + 1)?;
            let big = self.fullf(&[kk + 1, p], 1.0e30)?;
            let cand = self.select(&eq, &iota_k, &big)?;
            let kp = cand.reduce_min(Some(&[0]), self.s())?;
            let cap = self.fullf(&[p], kk as f64)?;
            let kp = kp.minimum(&cap, self.s())?; // NaN columns would leave `big` behind
            let zero_f = self.fullf(&[p], 0.0)?;
            let is_zero = self.cmp(&colmax, &zero_f, CompareDir::Eq)?;
            let kp = self.select(&is_zero, &cap, &kp)?; // no swap on a zero column
            let info_is_unset = self.cmp(&info, &zero_f, CompareDir::Eq)?;
            let row_f = self.fullf(&[p], (kk + 1) as f64)?;
            let first = self.select(&is_zero, &row_f, &zero_f)?;
            info = self.select(&info_is_unset, &first, &info)?;

            // Row then column swap kk <-> kp with batch-varying kp (tenferro-rs#2008).
            let kp_b = self.bc(&kp, &[n, p], &[1])?;
            let oh = self.cmp(&iota_n, &kp_b, CompareDir::Eq)?; // [n, P] bool
            let oh_rows = self.bc(&oh, &[n, n, p], &[0, 2])?;
            let sel = self.select(&oh_rows, &a, &zeros3)?;
            let row_kp = sel.reduce_sum(Some(&[0]), self.s())?; // [n(j), P]
            let row_kk = self.sl(&a, &[kk, 0, 0], &[kk + 1, n, p])?;
            let row_kk = self.rs(&row_kk, &[n, p])?;
            let row_kp3 = self.rs(&row_kp, &[1, n, p])?;
            let row_kk3 = self.bc(&row_kk, &[n, n, p], &[1, 2])?;
            let inner = self.select(&oh_rows, &row_kk3, &a)?;
            let a1 = self.update(&inner, &row_kp3, [kk as i64, 0, 0])?;

            let oh_cols = self.bc(&oh, &[n, n, p], &[1, 2])?;
            let sel = self.select(&oh_cols, &a1, &zeros3)?;
            let col_kp = sel.reduce_sum(Some(&[1]), self.s())?; // [n(i), P]
            let col_kk = self.sl(&a1, &[0, kk, 0], &[n, kk + 1, p])?;
            let col_kk = self.rs(&col_kk, &[n, p])?;
            let col_kp3 = self.rs(&col_kp, &[n, 1, p])?;
            let col_kk3 = self.bc(&col_kk, &[n, n, p], &[0, 2])?;
            let inner = self.select(&oh_cols, &col_kk3, &a1)?;
            let a2 = self.update(&inner, &col_kp3, [0, kk as i64, 0])?;

            let a4 = if kk >= 1 {
                let tau = self.sl(&a2, &[kk, k0, 0], &[kk + 1, k0 + 1, p])?;
                let tau = self.rs(&tau, &[p])?;
                let one = self.full(&[p], 1.0)?;
                let alpha = self.div(&one, &tau)?;
                let alpha_k = self.bc(&alpha, &[kk, p], &[1])?;
                let x = self.sl(&a2, &[0, k0, 0], &[kk, k0 + 1, p])?;
                let x = self.rs(&x, &[kk, p])?;
                let y = self.sl(&a2, &[0, kk, 0], &[kk, kk + 1, p])?;
                let y = self.rs(&y, &[kk, p])?;
                let t1 = self.mul(&alpha_k, &y)?;
                let t2 = self.mul(&alpha_k, &x)?;
                let blk = self.sl(&a2, &[0, 0, 0], &[kk, kk, p])?;
                let xi = self.bc(&x, &[kk, kk, p], &[0, 2])?;
                let yi = self.bc(&y, &[kk, kk, p], &[0, 2])?;
                let t1j = self.bc(&t1, &[kk, kk, p], &[1, 2])?;
                let t2j = self.bc(&t2, &[kk, kk, p], &[1, 2])?;
                let xt = self.mul(&xi, &t1j)?;
                let yt = self.mul(&yi, &t2j)?;
                let acc = self.add(&blk, &xt)?;
                let u = self.sub(&acc, &yt)?;

                let unew = self.skew_from_upper(&u)?;
                let a3 = self.update(&a2, &unew, [0, 0, 0])?;
                // Multipliers: column k0, rows 0..kk scaled by alpha.
                let xs = self.mul(&x, &alpha_k)?;
                let xs3 = self.rs(&xs, &[kk, 1, p])?;
                self.update(&a3, &xs3, [0, k0 as i64, 0])?
            } else {
                a2
            };
            // Zero-pivot planes are frozen (pfapack `continue`s before swapping/updating).
            let frozen = self.bc(&is_zero, &[n, n, p], &[2])?;
            a = self.select(&frozen, &a, &a4)?;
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
                self.rs(&row, &[p])
            })
            .collect()
    }

    fn pfaffian(&mut self, entries: &[Tensor], pivs: &[Tensor]) -> R<Tensor> {
        let p = self.p;
        let mut pf = self.full(&[p], 1.0)?;
        for e in entries.iter().step_by(2) {
            pf = self.mul(&pf, e)?;
        }
        let mut sign = self.full(&[p], 1.0)?;
        for (k, piv) in pivs.iter().enumerate() {
            let kf = self.fullf(&[p], k as f64)?;
            let same = self.cmp(piv, &kf, CompareDir::Eq)?;
            let flipped = self.neg(&sign)?;
            sign = self.select(&same, &sign, &flipped)?;
        }
        self.mul(&sign, &pf)
    }

    // ----- stage 3: inverse ----------------------------------------------------------------

    fn inverse(&mut self, s: &Tensor, entries: &[Tensor], pivs: &[Tensor]) -> R<Tensor> {
        let (n, p) = (self.n, self.p);
        let m = n - 1;
        // The diagonal of this shifted slice stores the skew-tridiagonal entries,
        // not the implicit ones in the unit upper factor. Keep the stable solve
        // from #466 across all planes in a single tenferro call.
        let ones = self.full(&[m, p], 1.0)?;
        let eye = self.s().embed_diagonal_read(ones.as_read(), 0, 1)?;
        let upper = TriangularSolveOptions::default()
            .uplo(Uplo::Upper)
            .diag(Diag::Unit);
        let x = s.triangular_solve_with(&eye, &upper, self.s())?;
        // M = [X 0; 0 1] with the last column e_{n-1}.
        let mpad = self.pad(&x, &[0, 0, 0], &[1, 1, 0])?;
        let one = self.full(&[1, 1, p], 1.0)?;
        let mm = self.update(&mpad, &one, [m as i64, m as i64, 0])?;

        // vt[i] = -A[i, i+1].
        let vt = entries.iter().map(|e| self.neg(e)).collect::<R<Vec<_>>>()?;
        // Skew-tridiagonal solve C = T^-1 M, rows as [n(cols), P] vectors.
        let row = |ops: &mut Self, t: &Tensor, i: usize| -> R<Tensor> {
            let r = ops.sl(t, &[i, 0, 0], &[i + 1, n, p])?;
            ops.rs(&r, &[n, p])
        };
        let bvec = |ops: &mut Self, v: &Tensor| ops.bc(v, &[n, p], &[1]);
        let mut rows: Vec<Option<Tensor>> = (0..n).map(|_| None).collect();
        let b0 = row(self, &mm, 0)?;
        // Forward denominators are the unnegated superdiagonal entries.
        let d0 = bvec(self, &entries[0])?;
        rows[1] = Some(self.div(&b0, &d0)?);
        for i in (2..n).step_by(2) {
            let bi = row(self, &mm, i)?;
            let v = bvec(self, &vt[i - 1])?;
            let pv = self.mul(rows[i - 1].as_ref().expect("odd row computed"), &v)?;
            let num = self.sub(&bi, &pv)?;
            let d = bvec(self, &entries[i])?;
            rows[i + 1] = Some(self.div(&num, &d)?);
        }
        let bl = row(self, &mm, n - 1)?;
        let dl = bvec(self, &vt[n - 2])?;
        rows[n - 2] = Some(self.div(&bl, &dl)?);
        let mut i = n as isize - 3;
        while i >= 1 {
            let iu = i as usize;
            let bi = row(self, &mm, iu)?;
            let v = bvec(self, &vt[iu])?;
            let pv = self.mul(rows[iu + 1].as_ref().expect("even row computed"), &v)?;
            let num = self.add(&bi, &pv)?;
            let d = bvec(self, &vt[iu - 1])?;
            rows[iu - 1] = Some(self.div(&num, &d)?);
            i -= 2;
        }
        let rows3: Vec<Tensor> = rows
            .into_iter()
            .map(|r| {
                let r = r.expect("all rows computed");
                self.rs(&r, &[1, n, p])
            })
            .collect::<R<_>>()?;
        let refs: Vec<&Tensor> = rows3.iter().collect();
        let c = Tensor::concatenate(&refs, 0, self.s())?; // [n, n, P]

        // W = M^T C, then the symmetric pivot permutation Out = Q^T W Q.
        let w = self.bmm_tn(&mm, &c)?;
        let iota_n = self.iota_p(n)?;
        let mut idx = self.iota_p(n)?;
        let zeros_np = self.fullf(&[n, p], 0.0)?;
        for (j, piv) in pivs.iter().enumerate() {
            // swap idx[j] <-> idx[piv[j]]
            let piv_b = self.bc(piv, &[n, p], &[1])?;
            let oh = self.cmp(&iota_n, &piv_b, CompareDir::Eq)?;
            let sel = self.select(&oh, &idx, &zeros_np)?;
            let idx_t = sel.reduce_sum(Some(&[0]), self.s())?; // [P]
            let idx_j = self.sl(&idx, &[j, 0], &[j + 1, p])?;
            let idx_j = self.rs(&idx_j, &[p])?;
            let idx_t_row = self.rs(&idx_t, &[1, p])?;
            let idx_j_b = self.bc(&idx_j, &[n, p], &[1])?;
            let inner = self.select(&oh, &idx_j_b, &idx)?;
            idx = self.update(&inner, &idx_t_row, [j as i64, 0])?;
        }
        self.permute_inverse(w, idx)
    }

    fn permute_inverse(&mut self, w: Tensor, idx: Tensor) -> R<Tensor> {
        let (n, p) = (self.n, self.p);
        // The general gather kernel has a high cost per element. Two dense
        // tenferro products win for small planes. See gpu-readiness.md §11.5.
        let gather_from = if T::IS_COMPLEX { 256 } else { 512 };
        if n >= gather_from {
            return self.gather_permutation(&w, &idx);
        }
        // Q[i, c, P] = (i == idx[c, P]).
        let i3 = {
            let v = Tensor::from_vec_col_major([n], (0..n).map(|i| i as f64).collect())?;
            v.broadcast_in_dim(&[n, n, p], &[0], self.s())?
        };
        let idx3 = self.bc(&idx, &[n, n, p], &[1, 2])?;
        let hit = self.cmp(&i3, &idx3, CompareDir::Eq)?;
        let one_n = self.full(&[n, n, p], 1.0)?;
        let zero_n = self.full(&[n, n, p], 0.0)?;
        let q = self.select(&hit, &one_n, &zero_n)?;
        let wq = self.bmm(&w, &q)?;
        self.bmm_tn(&q, &wq)
    }

    fn gather_permutation(&mut self, w: &Tensor, idx: &Tensor) -> R<Tensor> {
        let (n, p) = (self.n, self.p);
        // Qᵀ W Q at (i, j, k) is W[idx[i,k], idx[j,k], k]. Include the
        // plane in every index pair because GatherConfig has no batch axis.
        // [2,n,p] stores the same (source, plane) pairs for both gathers.
        let source = idx.cast(DType::I64, self.s())?;
        let source = self.rs(&source, &[1, n, p])?;
        let planes = Tensor::from_vec_col_major([p], (0..p as i64).collect())?;
        let plane = self.bc(&planes, &[1, n, p], &[2])?;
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
    let zero_f = ops.fullf(&[p], 0.0)?;
    let failed_pivot = ops.cmp(&info, &zero_f, CompareDir::Gt)?;
    let finite = ops.is_finite(&pf_raw)?;
    let minus_one = ops.fullf(&[p], -1.0)?;
    let nonfinite_code = ops.select(&finite, &zero_f, &minus_one)?;
    let status = ops.select(&failed_pivot, &info, &nonfinite_code)?;
    let ok = ops.cmp(&status, &zero_f, CompareDir::Eq)?;
    let zero_t = ops.full(&[p], 0.0)?;
    // pf = 0 on a zero pivot, the computed (non-finite) value otherwise.
    let pf = ops.select(&failed_pivot, &zero_t, &pf_raw)?;
    let ok3 = ops.bc(&ok, &[n, n, p], &[2])?;
    let zeros3 = ops.full(&[n, n, p], 0.0)?;
    let inv = ops.select(&ok3, &inv_raw, &zeros3)?;
    if std::env::var_os("MVMC_GPU_NATIVE_OPCOUNT").is_some() {
        eprintln!("tenferro-native: n={n} planes={p} session ops={}", ops.ops);
    }
    Ok((pf, inv, status))
}

pub(crate) fn run<T: PfScalar>(
    planes: &[T],
    n: usize,
    count: usize,
) -> crate::Result<BatchOutput<T>> {
    let input = Tensor::from_vec_col_major([n, n, count], planes.to_vec()).map_err(backend_err)?;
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
