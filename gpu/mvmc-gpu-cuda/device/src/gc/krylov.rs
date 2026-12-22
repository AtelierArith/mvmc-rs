//! Grand-canonical power-Lanczos amplitudes. Compact sectors use a
//! lookup table. Larger sectors only visit the required Hamiltonian rows.

use super::*;

/// Distinguish exact structural zeros from unresolved cancellations.
/// Carry the ordered-sum 32-epsilon error disk in the same log scale.
struct Sum {
    center: KrylovSum,
    error: f64,
}

impl Default for Sum {
    fn default() -> Self {
        Self {
            center: KrylovSum::default(),
            error: f64::NEG_INFINITY,
        }
    }
}

impl Sum {
    #[inline(never)]
    fn add(&mut self, child: Bare, error: f64, h: Complex, scale: f64) {
        if rc_zero(h) {
            return;
        }
        self.center.add(child, h, scale, false);
        let log_h = scale + log(rc_abs(h));
        self.error = radius_sum(
            self.error,
            radius_sum(log_h + error, log(KRYLOV_ROUND) + log_h + child.log_abs),
        );
    }

    fn unresolved(&self, x: Bare) -> bool {
        self.error > f64::NEG_INFINITY && x.log_abs <= self.error
    }

    #[inline(never)]
    fn value(&self, projection: f64) -> (Bare, f64) {
        let mut x = self.center.value();
        let mut error = self.error;
        if self.unresolved(x) {
            error = radius_sum(error, x.log_abs);
            x = Bare::new(rc(0., 0.), f64::NEG_INFINITY);
        }
        x.log_abs += projection;
        (x, error + projection)
    }
}

/// The reversed gather restores the (-1)^(n/2) sign of Pf(-S) and
/// pivots from the last column. Only thread zero accumulates the QP sum.
#[inline(never)]
unsafe fn base_value<const W: usize>(
    model: *const f64,
    nq: i32,
    ns: i32,
    key: &Bits<W>,
    forbidden: bool,
    projection: f64,
    scratch: PlaneScratch,
) -> (Bare, f64) {
    let mut total = Sum::default();
    if !forbidden {
        scratch.visit(model.at(ns + 4), nq, ns, key, |pf, scale, _, weight| {
            let log_abs = if rc_zero(pf) {
                f64::NEG_INFINITY
            } else {
                scale
            };
            total.add(Bare::new(pf, log_abs), f64::NEG_INFINITY, weight, 0.);
        });
    }
    if tid() == 0 {
        total.value(projection)
    } else {
        (Bare::default(), 0.)
    }
}

fn metadata(model: *const f64, nq: i32, ns: i32) -> *const f64 {
    model.at((ns + 4) as usize + 2 * (4 * ns * ns + 1) as usize * nq as usize)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_pl_base(
    model: *const f64,
    nq: i32,
    ns: i32,
    table: *mut Bare,
    errors: *mut f64,
) {
    let key = bid();
    let states = 1 << (2 * ns);
    let p = metadata(model, nq, ns);
    let bits = Bits {
        words: [key as u64],
    };
    let (x, error) = base_value(
        model,
        nq,
        ns,
        &bits,
        *p.at(states + key) != 0.,
        *p.at(key),
        PlaneScratch::compact_gc(),
    );
    if tid() == 0 {
        *table.at(3 * key) = x;
        *errors.at(3 * key) = error;
    }
}

/// One ordered sparse multiply per launch. Rows only read completed
/// entries from the previous power, even across thread blocks.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_pl_powers(
    model: *const f64,
    nq: i32,
    ns: i32,
    table: *mut Bare,
    errors: *mut f64,
    step: i32,
) {
    let key = thread_index();
    let states = 1usize << (2 * ns);
    if key >= states {
        return;
    }
    let rows = metadata(model, nq, ns).at(2 * states);
    let mut total = Sum::default();
    for t in *rows.at(key) as usize..*rows.at(key + 1) as usize {
        let term = rows.at(states + 1 + 3 * t);
        let k = 3 * *term as i32 + step - 1;
        total.add(
            *table.at(k),
            *errors.at(k),
            rc(*term.at(1), *term.at(2)),
            0.,
        );
    }
    let k = 3 * key + step as usize;
    (*table.at(k), *errors.at(k)) = total.value(0.);
}

/// Three consecutive powers and their cancellation disks.
#[derive(Clone, Copy, Default)]
pub(super) struct Column {
    pub x: [Bare; 3],
    pub error: [f64; 3],
}

impl Column {
    #[inline(never)]
    unsafe fn fit(&mut self, coeff: *const Complex, scales: *const f64) {
        let mut psi = Sum::default();
        let mut h = Sum::default();
        for j in 0..2 {
            psi.add(self.x[j], self.error[j], *coeff.at(j), *scales.at(j));
            h.add(
                self.x[j + 1],
                self.error[j + 1],
                *coeff.at(j),
                *scales.at(j),
            );
        }
        let a = psi.center.value();
        let b = h.center.value();
        self.error[0] = (psi.unresolved(a) || (!rc_zero(a.phase) && h.unresolved(b))) as i32 as f64;
        let energy = if rc_zero(a.phase) || rc_zero(b.phase) {
            rc(0., 0.)
        } else {
            rc_scale(b.phase / a.phase, exp(b.log_abs - a.log_abs))
        };
        self.x[0] = Bare::new(energy, a.log_abs);
    }
}

/// After the fit no other key needs this row. Store the local energy,
/// log density and ambiguity flag for reuse after a suspended final chain.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gc_pl_fit(
    table: *mut Bare,
    errors: *mut f64,
    states: i32,
    coeff: *const Complex,
    scales: *const f64,
) {
    let key = thread_index();
    if key >= states as usize {
        return;
    }
    let mut column = Column {
        x: *table.at(3 * key).cast(),
        error: *errors.at(3 * key).cast(),
    };
    column.fit(coeff, scales);
    *table.at(3 * key) = column.x[0];
    *errors.at(3 * key) = column.error[0];
}

pub(super) struct Evaluator {
    pub model: *const f64,
    pub ns: i32,
    pub nq: i32,
    pub scratch: PlaneScratch,
    pub table: *const Bare,
    pub errors: *const f64,
    pub coeff: *const Complex,
    pub scales: *const f64,
}

impl Evaluator {
    unsafe fn base<const W: usize>(&self, row: &Row<'_, W>) -> (Bare, f64) {
        base_value(
            self.model,
            self.nq,
            self.ns,
            row.source,
            row.forbidden,
            row.projection,
            self.scratch,
        )
    }

    // Keep coincident diagonal contributions in their sorted row
    // position. A self-edge can reuse the base of its parent.
    #[inline(never)]
    unsafe fn evaluate<const W: usize>(&self, key: &Bits<W>) -> Column {
        let p = metadata(self.model, self.nq, self.ns);
        let mut root = Row::new(p, self.ns, key);
        let base = self.base(&root);
        let mut first = Sum::default();
        let mut second = Sum::default();
        let mut y = Bits::default();
        let mut z = Bits::default();
        while let Some(h) = root.next(&mut y) {
            let mut row = Row::new(p, self.ns, &y);
            let child = if y == *key { base } else { self.base(&row) };
            let mut inner = Sum::default();
            while let Some(w) = row.next(&mut z) {
                let leaf = if z == y {
                    child
                } else if z == *key {
                    base
                } else {
                    self.base(&Row::new(p, self.ns, &z))
                };
                if tid() == 0 {
                    inner.add(leaf.0, leaf.1, w, 0.);
                }
            }
            if tid() == 0 {
                let (value, error) = inner.value(0.);
                first.add(child.0, child.1, h, 0.);
                second.add(value, error, h, 0.);
            }
        }
        let mut column = Column::default();
        if tid() == 0 {
            (column.x[0], column.error[0]) = base;
            (column.x[1], column.error[1]) = first.value(0.);
            (column.x[2], column.error[2]) = second.value(0.);
        }
        column
    }

    /// The compact path runs on lane zero. Streamed chains broadcast
    /// the values so all lanes enter the next collective with the same key.
    #[inline(never)]
    pub(super) unsafe fn read<const W: usize>(&self, key: &Bits<W>) -> Column {
        if self.nq == 0 {
            let mut column = Column::default();
            let i = 3 * key.words[0] as usize;
            if self.coeff.is_null() {
                column.x = *self.table.at(i).cast();
            } else {
                column.x[0] = *self.table.at(i);
                column.error[0] = *self.errors.at(i);
            }
            return column;
        }
        let shared = shared!(gc_read_column, Column);
        let mut column = self.evaluate(key);
        if tid() == 0 {
            if !self.coeff.is_null() {
                column.fit(self.coeff, self.scales);
            }
            *shared = column;
        }
        sync();
        column = *shared;
        sync();
        column
    }
}
