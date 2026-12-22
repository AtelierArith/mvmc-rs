//! Packed projection and diagonal terms from stabilized/potential.rs.
//! No per-Fock-state table is required.

use super::*;

#[inline(always)]
unsafe fn bit(mask: *const u32, i: i32) -> i32 {
    ((*mask.at(i >> 5) >> (i & 31)) & 1) as i32
}

#[inline(never)]
pub(crate) unsafe fn potential<const W: usize>(
    mut p: *const f64,
    ns: i32,
    key: &Bits<W>,
) -> (f64, f64) {
    let chunks = (ns + 31) / 32;
    let mut up = [0u32; W];
    let mut down = [0u32; W];
    let mut doubles = [0u32; W];
    let mut holes = [0u32; W];
    for w in 0..chunks {
        let i = 32 * w;
        let width = min(ns - i, 32);
        let a = key.chunk(i, width);
        let b = key.chunk(ns + i, width);
        *up.as_mut_ptr().at(w) = a;
        *down.as_mut_ptr().at(w) = b;
        *doubles.as_mut_ptr().at(w) = a & b;
        *holes.as_mut_ptr().at(w) = !(a | b) & (u32::MAX >> (32 - width));
    }
    let ng = *p as i32;
    let nj = *p.at(1) as i32;
    let nspin = *p.at(2) as i32;
    let n2 = *p.at(3) as i32;
    let n4 = *p.at(4) as i32;
    let terms = *p.at(5) as i32;
    p = p.at(6);
    let mut projection = 0.;
    for _ in 0..ng {
        let mut count = 0;
        for w in 0..chunks {
            count += (*doubles.as_ptr().at(w) & *p.at(1 + w) as u32).count_ones();
        }
        projection += *p * count as f64;
        p = p.at(1 + chunks);
    }
    // n_up+n_down-1 = doublon-hole. The spin term uses n_up-n_down.
    for (n, positive, negative) in [
        (nj, doubles.as_ptr(), holes.as_ptr()),
        (nspin, up.as_ptr(), down.as_ptr()),
    ] {
        for _ in 0..n {
            let value = *p;
            let pairs = *p.at(1) as i32;
            let mut count = 0;
            p = p.at(2);
            for _ in 0..pairs {
                let i = *p as i32;
                let j = *p.at(1) as i32;
                count +=
                    (bit(positive, i) - bit(negative, i)) * (bit(positive, j) - bit(negative, j));
                p = p.at(2);
            }
            projection += value * count as f64;
        }
    }
    let mut neighbors = p.at(6 * n2 as usize + 10 * n4 as usize);
    for (width, defs) in [(2, n2), (4, n4)] {
        // class = center_is_double + 2*opposite_neighbors. Preserve
        // parameter order, repeated neighbors and self references.
        for class in 0..2 * (width + 1) {
            let (centers, opposite) = if class & 1 != 0 {
                (doubles.as_ptr(), holes.as_ptr())
            } else {
                (holes.as_ptr(), doubles.as_ptr())
            };
            for d in 0..defs {
                let mut count = 0;
                for w in 0..chunks {
                    let mut rest = *centers.at(w);
                    while rest != 0 {
                        let i = 32 * w + rest.trailing_zeros() as i32;
                        let row =
                            neighbors.at((d as usize * ns as usize + i as usize) * width as usize);
                        let mut found = 0;
                        for j in 0..width {
                            found += bit(opposite, *row.at(j) as i32);
                        }
                        count += i32::from(found == class / 2);
                        rest &= rest - 1;
                    }
                }
                projection += *p * count as f64;
                p = p.at(1);
            }
        }
        neighbors = neighbors.at(defs as usize * ns as usize * width as usize);
    }
    // The C bounded Krylov path merges same-key transitions before
    // scaling. Signed triples arrive in canonical term order.
    let mut diagonal = 0.;
    let mut compensation = 0.;
    for t in 0..terms {
        let row = neighbors.at(3 * t as usize);
        if key.occupied(*row as i32) && key.occupied(*row.at(1) as i32) {
            let value = *row.at(2);
            let updated = diagonal + value;
            compensation += residual(diagonal, value, updated);
            diagonal = updated;
        }
    }
    (projection, diagonal + compensation)
}
