//! Stream the sparse operators after the Slater planes and QP weights.
//! The host constructs this order in grand_canonical/lanczos/rows.rs.

use super::*;

pub(super) struct Row<'a, const W: usize> {
    pub projection: f64,
    pub forbidden: bool,
    pub source: &'a Bits<W>,
    diagonal: f64,
    cursor: *const f64,
    remaining: i32,
}

impl<'a, const W: usize> Row<'a, W> {
    #[inline(never)]
    pub(super) unsafe fn new(metadata: *const f64, ns: i32, source: &'a Bits<W>) -> Self {
        let spin = *metadata as i32;
        let count = source.count();
        let mut singles = 0;
        if spin > 0 {
            for i in 0..ns {
                singles += (source.occupied(i) != source.occupied(i + ns)) as i32;
            }
        }
        // Mask the base amplitude only. H psi can be nonzero at a node.
        let forbidden = count & 1 != 0
            || (*metadata.at(2) != 0. && (count == 0 || count == 2 * ns))
            || (spin != -2 && 2 * source.below(ns) != count)
            || (spin >= 0 && *metadata.at(1) != 0. && (((count / 2) ^ spin) & 1) != 0)
            || (spin > 0 && singles < 2 * spin);
        let remaining = *metadata.at(3) as i32;
        let cursor = metadata.at(4);
        let (projection, diagonal) = potential(cursor.at(4 * remaining as usize), ns, source);
        Self {
            projection,
            forbidden,
            source,
            diagonal,
            cursor,
            remaining,
        }
    }

    pub(super) unsafe fn next(&mut self, target: &mut Bits<W>) -> Option<Complex> {
        while self.remaining > 0 {
            let term = self.cursor;
            self.cursor = term.at(4);
            self.remaining -= 1;
            *target = *self.source;
            if *term == 0. {
                if self.diagonal != 0. {
                    return Some(rc(self.diagonal, 0.));
                }
            } else {
                let mut parity = 0;
                if !target.move_particle(*term as i32 - 1, *term.at(1) as i32 - 1, &mut parity) {
                    continue;
                }
                let weight = rc(*term.at(2), *term.at(3));
                return Some(if parity & 1 != 0 { -weight } else { weight });
            }
        }
        None
    }
}
