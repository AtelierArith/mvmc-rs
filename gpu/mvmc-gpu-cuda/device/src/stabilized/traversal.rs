//! Depth-first streamed evaluation. One frame per power retains row
//! order even when multiple paths reach the same endpoint.

use super::*;

pub(super) unsafe fn broadcast(value: f64) -> f64 {
    if block_dim() == 32 {
        return shfl(value, 0);
    }
    let shared = shared!(stream_value, f64);
    if tid() == 0 {
        *shared = value;
    }
    sync();
    let result = *shared;
    sync(); // All warps must finish reading before the next broadcast.
    result
}

impl Column {
    pub(super) unsafe fn density(
        &self,
        d: i32,
        independent: bool,
        scales: *const f64,
        coeff: *const Complex,
    ) -> f64 {
        let x = self.x.as_ptr();
        let value = if tid() != 0 {
            0.
        } else if coeff.is_null() {
            guide(x, if independent { 1 } else { d }, scales, independent)
        } else {
            let p = combine(x, coeff, scales, d);
            let h = combine(x.at(if independent { 2 } else { 1 }), coeff, scales, d);
            p.density(h, independent)
        };
        broadcast(value)
    }
}

// H and H′ have the same Pauli exclusions and signs. A failed
// application leaves the temporary target unusable.
pub(super) unsafe fn term<const W: usize>(t: *const f64, bits: &mut Bits<W>) -> Option<Complex> {
    let mut parity = 0;
    if !bits.move_particle((*t).abs() as i32 - 1, *t.at(1) as i32 - 1, &mut parity) {
        return None;
    }
    if *t.at(2) != 0. && !bits.move_particle(*t.at(2) as i32 - 1, *t.at(3) as i32 - 1, &mut parity)
    {
        return None;
    }
    let w = rc(*t.at(4), *t.at(5));
    Some(if parity & 1 != 0 { -w } else { w })
}

#[derive(Clone, Copy, Default)]
struct Frame<const W: usize> {
    bits: Bits<W>,
    next: i32,
    weight: Complex,
    sum: [CanonicalSum; 3],
    base: Bounded,
    diagonal: f64,
}

impl<const W: usize> Frame<W> {
    unsafe fn accumulate(&mut self, column: &Column, degree: i32, weight: Complex) {
        for k in 0..=degree {
            (*self.sum.as_mut_ptr().at(k)).add(*column.x.as_ptr().at(k), weight, 0.);
        }
    }
}

pub(super) struct Model {
    pub(super) planes: *const f64,
    pub(super) ns: i32,
    pub(super) nq: i32,
    pub(super) d: i32,
    pub(super) h: *const f64,
    pub(super) basis: *const f64,
    pub(super) potential: *const f64,
    pub(super) scratch: PlaneScratch,
    pub(super) cache: Cache,
    pub(super) term_count: *mut f64,
}

impl Model {
    // Within a destination, C merges signed H′ weights before
    // multiplying by the amplitude. Spectator occupations determine
    // which terms apply. The two components use separate corrections.
    unsafe fn basis_group<const W: usize>(
        &self,
        source: &Bits<W>,
        next: &mut i32,
        end: i32,
        dest: &mut Bits<W>,
    ) -> Option<Complex> {
        let mut sum = BlockSum::default();
        loop {
            let t = self.basis.at(1 + *next);
            *next += 6;
            let mut bits = *source;
            if let Some(w) = term(t, &mut bits) {
                *dest = bits;
                sum.add(w, false);
            }
            if *next >= end || *self.basis.at(1 + *next) >= 0. {
                break;
            }
        }
        let weight = sum.value();
        if !rc_finite(weight) {
            // Keep failure visible through the chain reduction.
            if tid() == 0 {
                *self.term_count = f64::NAN;
            }
            return None;
        }
        (!rc_zero(weight)).then_some(weight)
    }

    #[inline(never)]
    pub(super) unsafe fn evaluate<const W: usize, const INDEPENDENT: bool>(
        &self,
        root: &Bits<W>,
    ) -> Column {
        // Independent proposals use only Psi and H′Psi. The diagonal
        // potential is separate from those basis strings.
        let degree = if INDEPENDENT { 1 } else { self.d };
        let length = *self.basis as i32 * 6;
        let diagonal_last = !INDEPENDENT && length > 0 && *self.basis.at(1 + length - 6) == 0.;
        let end = length - if diagonal_last { 6 } else { 0 };
        let mut path = [Frame::<W>::default(); 4];
        let frames = path.as_mut_ptr();
        (*frames).bits = *root;
        let mut depth = 0;
        loop {
            // The host supports at most three powers. Parent and child
            // frames are distinct, fully initialized thread-local values.
            let row = &mut *frames.at(depth);
            let left = degree - depth;
            if row.next == 0 {
                let mut saved = Column::default();
                let hit = tid() == 0 && self.cache.get(&row.bits, left, &mut saved);
                // All lanes must agree before any Pfaffian barrier.
                if broadcast(i32::from(hit) as f64) != 0. {
                    if depth == 0 {
                        return saved;
                    }
                    if tid() == 0 {
                        (*frames.at(depth - 1)).accumulate(&saved, left, row.weight);
                    }
                    depth -= 1;
                    continue;
                }
                if depth != 0 && row.bits == (*frames.at(depth - 1)).bits {
                    let parent = &*frames.at(depth - 1);
                    row.base = parent.base;
                    row.diagonal = parent.diagonal;
                } else {
                    row.base =
                        self.scratch
                            .canonical_base(self.planes, self.nq, self.ns, &row.bits);
                    if tid() == 0 {
                        let (projection, diagonal) = potential(self.potential, self.ns, &row.bits);
                        row.diagonal = diagonal;
                        row.base.project(projection);
                    }
                }
            }
            if depth < degree && row.next < end {
                let t = self.basis.at(1 + row.next);
                let mut bits = row.bits;
                let weight = if INDEPENDENT {
                    let Some(w) = self.basis_group(&row.bits, &mut row.next, end, &mut bits) else {
                        continue;
                    };
                    w
                } else {
                    row.next += 6;
                    if *t == 0. {
                        // Follow this self edge before the larger destinations.
                        if depth + 1 == degree {
                            if tid() == 0 {
                                row.sum[0].add(row.base, rc(row.diagonal, 0.), 0.);
                            }
                            continue;
                        }
                        let w = broadcast(row.diagonal);
                        if w == 0. {
                            continue;
                        }
                        rc(w, 0.)
                    } else {
                        let Some(w) = term(t, &mut bits) else {
                            continue;
                        };
                        w
                    }
                };
                depth += 1;
                *frames.at(depth) = Frame {
                    bits,
                    weight,
                    ..Frame::default()
                };
                continue;
            }
            let mut column = Column::default();
            column.x[0] = row.base;
            if tid() == 0 {
                // When the diagonal is last all smaller powers are
                // available locally, including purely diagonal inputs.
                for k in 0..left {
                    let sum = &mut *row.sum.as_mut_ptr().at(k);
                    if diagonal_last {
                        sum.add(*column.x.as_ptr().at(k), rc(row.diagonal, 0.), 0.);
                    }
                    *column.x.as_mut_ptr().at(k + 1) = sum.value();
                }
                self.cache.put(&row.bits, left, column, 0);
                if depth > 0 {
                    (*frames.at(depth - 1)).accumulate(&column, left, row.weight);
                }
            }
            if depth == 0 {
                return column;
            }
            depth -= 1;
        }
    }

    // Apply H at coefficient measurements and every independent final
    // evaluation, including rejected proposals. Count strings before
    // merging duplicates. A fresh cache separates the final launch and
    // its exact-zero rule from the coefficient launch.
    #[inline(never)]
    pub(super) unsafe fn image<const W: usize>(
        &self,
        root: &Bits<W>,
        column: &mut Column,
        final_phase: bool,
    ) -> i32 {
        let cached = if tid() == 0 {
            self.cache.image(root, column)
        } else {
            -1
        };
        if broadcast(i32::from(cached >= 0) as f64) != 0. {
            return cached; // Only lane zero consumes the count.
        }
        let mut sums = [CanonicalSum::<true>::default(); 2];
        let mut check = ExactRow::new();
        let mut count = 0;
        for j in 0..*self.h as i32 {
            let mut bits = *root;
            let Some(weight) = term(self.h.at(1 + 6 * j), &mut bits) else {
                continue;
            };
            let child = self.evaluate::<W, true>(&bits);
            if tid() == 0 {
                for (k, sum) in sums.iter_mut().enumerate() {
                    sum.add(child.x[k], weight, 0.);
                }
                if final_phase {
                    check.add(bits, weight);
                }
                count += 2;
            }
        }
        if tid() == 0 {
            for (k, sum) in sums.iter().enumerate() {
                column.x[k + 2] = if final_phase && check.zero() {
                    Bounded::NODE
                } else {
                    sum.value()
                };
            }
            self.cache.put(root, 3, *column, count);
        }
        count
    }
}
