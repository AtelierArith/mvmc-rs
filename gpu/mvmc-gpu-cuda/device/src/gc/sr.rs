//! Signed cofactors and the derivative matrix consumed by resident SR.

use super::*;

/// The matrix contains the occupied S in column-major order followed by
/// two vectors. Work holds L, inv(S), then the signed minors -Pf(S) inv(S).
/// Another n complex slots hold n/2 pivots and n permutation indices.
pub(super) unsafe fn inverse_cofactors(
    matrix: *mut Complex,
    work: *mut Complex,
    n: i32,
    slater: *const Complex,
    labels: *const i32,
    q: i32,
    orbitals: i32,
) -> bool {
    let nn = n * n;
    let peak = rc_block_argmax(matrix, 0, nn);
    if peak < 0 {
        return false;
    }
    let scale = rc_abs1(*matrix.at(peak));
    sync();
    let diagonal = work.at(nn);
    let permutation = diagonal.at(n / 2).cast::<i32>();
    let status = shared!(gc_factor_status, i32);
    let pf = resident_panel_pfaffian::<Complex, true>(
        matrix,
        n,
        matrix.at(nn),
        matrix.at(nn + n),
        work,
        diagonal,
        permutation,
        status,
    );
    if *status != 0 || !rc_finite(pf) || rc_zero(pf) {
        return false;
    }

    // As in gc/wave.rs, recover by explicit minors for small scaled
    // pivots or a failed backward-error check. Use the pivot 1-norm.
    let mut bad = false;
    for i in block_range(0, n / 2) {
        bad |= rc_abs1(*diagonal.at(i)) / scale < 64. * f64::EPSILON * n as f64;
    }
    if sync_or(bad) {
        return false;
    }
    if !resident_panel_inverse::<Complex>(matrix, work, diagonal, permutation, n) {
        return false;
    }
    let largest = rc_block_argmax(work, 0, nn);
    if largest < 0 {
        return false;
    }
    let norm = n as f64 * scale * rc_abs1(*work.at(largest));
    if !norm.is_finite() {
        return false;
    }
    rc_gather(matrix, labels, n, -1, -1, slater, q, orbitals);
    for (_, i, j) in plane_cells(n) {
        let mut z = rc(0., 0.);
        for k in 0..n {
            z = z + *matrix.at(i + k * n) * *work.at(k + j * n);
        }
        z.re -= (i == j) as i32 as f64;
        bad |= !rc_finite(z) || rc_abs1(z) / fmax(1., norm) > 256. * f64::EPSILON * n as f64;
    }
    if sync_or(bad) {
        return false;
    }
    for t in block_range(0, nn) {
        let z = -(pf * *work.at(t));
        *work.at(t) = z;
        bad |= !rc_finite(z);
    }
    !sync_or(bad)
}

/// Delete a pair of labels and apply the alternating Fock sign. The
/// cofactor of an occupied 2x2 plane uses the empty Pfaffian.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn signed_minor(
    matrix: *mut Complex,
    vectors: *mut Complex,
    n: i32,
    slater: *const Complex,
    labels: *const i32,
    q: i32,
    orbitals: i32,
    i: i32,
    j: i32,
) -> Complex {
    let m = rc_gather(matrix, labels, n, i, j, slater, q, orbitals);
    let minor = if m == 0 {
        rc(1., 0.)
    } else {
        rc_block_pfaffian(matrix, m, vectors, vectors.at(m))
    };
    if (i + j) & 1 != 0 {
        minor
    } else {
        -minor
    }
}

/// One configuration in the same sorted Fock order as gc_measure. Rows
/// [Re O, Im O] have interleaved real and imaginary parameter slots.
#[expect(clippy::too_many_arguments)]
pub(super) unsafe fn derivatives(
    labels: *const i32,
    occ: *const i32,
    n: i32,
    wave: &Wave,
    projection: &Projection,
    ip: Complex,
    index: *const i32,
    scale: *const f64,
    output: *mut f64,
    dim: i32,
    samples: i32,
    sample: usize,
    error: *mut i32,
    work: *mut Complex,
) {
    let lead = tid() == 0;
    let re = output.at(sample * dim as usize);
    let im = re.at(samples as usize * dim as usize);
    for k in block_range(0, dim) {
        *re.at(k) = 0.;
        *im.at(k) = 0.;
    }
    sync();
    if lead {
        for t in 0..projection.nterms {
            let term = projection.term(t);
            *re.at(2 * term[0]) += projection.count(occ, term) as f64;
        }
        for k in 0..projection.dh_size() {
            let p = projection.dh_index(occ, k);
            if p >= 0 {
                *re.at(2 * p) += 1.;
            }
        }
    }
    let orbitals = wave.symmetry.orbitals;
    let width = orbitals as usize;
    let vectors = wave.matrix.at(width * width);
    // Small planes use direct minors. Singular planes can have nonzero
    // cofactors even when the projected amplitude is regular.
    for q in 0..wave.planes {
        let paired = if n >= 8 {
            rc_gather(wave.matrix, labels, n, -1, -1, wave.slater, q, orbitals);
            inverse_cofactors(wave.matrix, work, n, wave.slater, labels, q, orbitals)
        } else {
            false
        };
        // Preserve pair and side order for shared parameter indices.
        if !paired || lead {
            for i in 0..n {
                for j in i + 1..n {
                    let value = if paired {
                        *work.at(i + j * n)
                    } else {
                        signed_minor(
                            wave.matrix,
                            vectors,
                            n,
                            wave.slater,
                            labels,
                            q,
                            orbitals,
                            i,
                            j,
                        )
                    };
                    if lead {
                        let cofactor = *wave.weights.at(q) * value;
                        for side in 0..2 {
                            let (a, b) = if side == 0 { (i, j) } else { (j, i) };
                            let t = *labels.at(a) as usize
                                + width * (*labels.at(b) as usize + width * q as usize);
                            let k = *index.at(t);
                            let z = rc_scale(
                                cofactor,
                                if side == 0 {
                                    *scale.at(t)
                                } else {
                                    -*scale.at(t)
                                },
                            );
                            *re.at(k) += z.re;
                            *im.at(k) += z.im;
                        }
                    }
                    if !paired {
                        sync();
                    }
                }
            }
        }
        sync();
    }
    // Projection derivatives are already normalized and real. Their
    // imaginary parameter slots have zero derivative in the C GC path.
    if lead {
        let inverse = rc(1., 0.) / ip;
        let mut k = 2 * projection.nproj;
        while k < dim {
            let z = rc(*re.at(k), *im.at(k)) * inverse;
            if !rc_finite(z) {
                atomic_or(error, 8);
            }
            *re.at(k) = z.re;
            *im.at(k + 1) = z.re;
            *im.at(k) = z.im;
            *re.at(k + 1) = -z.im;
            k += 2;
        }
    }
}
