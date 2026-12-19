//! Phase 4.3.4a — one-electron Pfaffian update ratios.
//!
//! Port targets from `MVMCOptimizers.jl/src/vmc_sampling.jl`:
//! `calculate_new_pf_m2!`, `calculate_new_pf_m2_fsz!`,
//! `calculate_new_pf_m2_real!`, `calculate_new_pf_m2_fsz_real!`,
//! `calculate_new_pf_m_two2!`, `calculate_new_pf_m_two_fsz!`, and
//! the corresponding real variants.
//!
//! These helpers operate on the flat `inv_m` storage of
//! [`crate::state::InvMColMajor`] with an explicit `inv_stride`: the active
//! path passes the padded planes (`inv_stride = n_size * n_size + 1`). Inside a
//! plane they index with C's names, `inv[msi * n_size + msj]`, over the same
//! bytes as C's `InvM` (`invM_i = invM + msi*Nsize`, column-major per the C
//! comment in `matrix.c`). Read column-major, that slot is element
//! `(msj, msi)`, which skew symmetry makes `-(msi, msj)`; no copy or layout
//! conversion is involved.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use num_complex::Complex64;

use crate::state::SlaterElmFlat;

/// Complex normal-mode `calculate_new_pf_m2!`.
///
/// `n_elec` is per spin (`Ne`); `n_size = 2*n_elec`.
/// `qp_start..qp_end` is 0-based and half-open.
pub fn calculate_new_pf_m2_complex_flat(
    ma: usize,
    spin: u8,
    pf_m_new: &mut [Complex64],
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &[Complex64],
    inv_stride: usize,
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 8 * n_size),
        || (),
        |_, qp| {
            let inv_base = qp * inv_stride + msa * n_size;
            let mut ratio = Complex64::new(0.0, 0.0);
            for msj in 0..n_size {
                let rsj = if msj < n_elec {
                    ele_idx[msj] as usize
                } else {
                    ele_idx[msj] as usize + n_site
                };
                let inv_val = inv_m_flat[inv_base + msj];
                let slt_val = slater_elm.get(qp, rsa, rsj);
                ratio += inv_val * slt_val;
            }
            -ratio * pf_m[qp]
        },
    );
}

// Fill the shared QP offsets in electron order, folding in any virtual
// hop. The callers initialize only 32 stack slots on small problems.
#[inline(always)]
fn proposal_rows<'a, 'b>(
    stack: &'a mut [i64],
    slater: &'b SlaterElmFlat<f64>,
    n_elec: usize,
    n_site: usize,
    ele_idx: &[i64],
    moved: Option<(usize, i64)>,
    row: usize,
) -> (
    bool,
    std::borrow::Cow<'a, [i64]>,
    impl Fn(usize) -> &'b [f64],
) {
    let skew = slater.skew_for_proposals();
    let width = slater.n_site2();
    let data = slater.as_slice();
    let (base, len) = if skew {
        (row * width, width)
    } else {
        (0, width * width)
    };
    let stride = width * width;
    let plane_of = move |q| {
        let start = q * stride + base;
        &data[start..start + len]
    };
    let n = 2 * n_elec;
    let fill = |buf: &mut [i64]| {
        // Keep the input label type for the bulk copy. Only the down-spin
        // half needs shifting, and the virtual move replaces just one site.
        buf.copy_from_slice(&ele_idx[..n]);
        if let Some((i, site)) = moved.filter(|&(i, _)| i < n) {
            buf[i] = site;
        }
        for x in &mut buf[n_elec..] {
            *x += n_site as i64;
        }
        if !skew {
            for x in buf {
                *x = row as i64 + width as i64 * *x;
            }
        }
    };
    let offsets = if n <= stack.len() {
        fill(&mut stack[..n]);
        std::borrow::Cow::Borrowed(&stack[..n])
    } else {
        let mut v = vec![0; n];
        fill(&mut v);
        std::borrow::Cow::Owned(v)
    };
    (skew, offsets, plane_of)
}

// The occupied labels are irregular, so a tenferro gather would materialize
// all selected entries. Fold them directly from the tensor's host storage
// in C electron order, with an explicit minus sign for a skew column.
#[inline(always)]
fn proposal_dot<const N: usize>(
    skew: bool,
    offsets: &[i64],
    invs: [&[f64]; N],
    planes: [&[f64]; N],
) -> [f64; N] {
    let mut ratio = [0.; N];
    if skew {
        for (j, &offset) in offsets.iter().enumerate() {
            for k in 0..N {
                ratio[k] -= invs[k][j] * planes[k][offset as usize];
            }
        }
    } else {
        for (j, &offset) in offsets.iter().enumerate() {
            for k in 0..N {
                ratio[k] += invs[k][j] * planes[k][offset as usize];
            }
        }
    }
    ratio
}

/// Real normal-mode `calculate_new_pf_m2_real!`.
///
/// The `n_size`-term sum of each QP is a serial floating-point chain (its order is part
/// of the C/Julia contract), so four QPs are advanced together to overlap the chains'
/// add latency; every chain still adds the same products in the same order.
pub fn calculate_new_pf_m2_real_flat(
    ma: usize,
    spin: u8,
    pf_m_new: &mut [f64],
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &[f64],
    inv_stride: usize,
    pf_m: &[f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    const BLOCK: usize = 4;
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    // Column of the Slater row for every electron slot (same for all QPs).
    let stack: &mut [i64] = if n_size <= 32 {
        &mut [0; 32]
    } else {
        &mut [0; 128]
    };
    let (skew, offsets, plane_of) =
        proposal_rows(stack, slater_elm, n_elec, n_site, ele_idx, None, rsa);
    let inv_of = |qp: usize| {
        let start = qp * inv_stride + msa * n_size;
        &inv_m_flat[start..start + n_size]
    };
    crate::threading::qp_fill_blocks(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 4 * n_size),
        BLOCK,
        |first, out| {
            if out.len() == BLOCK {
                let planes = [
                    plane_of(first),
                    plane_of(first + 1),
                    plane_of(first + 2),
                    plane_of(first + 3),
                ];
                let invs = [
                    inv_of(first),
                    inv_of(first + 1),
                    inv_of(first + 2),
                    inv_of(first + 3),
                ];
                let ratio = proposal_dot(skew, &offsets, invs, planes);
                for k in 0..BLOCK {
                    out[k] = -ratio[k] * pf_m[first + k];
                }
            } else {
                for (k, slot) in out.iter_mut().enumerate() {
                    let qp = first + k;
                    let (plane, inv) = (plane_of(qp), inv_of(qp));
                    let [ratio] = proposal_dot(skew, &offsets, [inv], [plane]);
                    *slot = -ratio * pf_m[qp];
                }
            }
        },
    );
}

/// Fused serial `calculate_new_pf_m2_real!` + `calculate_ip_real!` for one moved electron
/// (the CalHamiltonian1 transfer terms): returns `sum_qp w_qp * new_pf_qp`, adding the
/// terms in QP order exactly as the separate kernels do, without the `new_pf` buffer.
///
/// `moved = (msj, site)` is the electron slot whose site becomes `site` (the unmoved
/// `ele_idx` is not copied); `ma`/`spin` select the same slot as in
/// [`calculate_new_pf_m2_real_flat`]. QPs beyond `qp_weights` contribute nothing, as in
/// `calculate_ip_real`.
pub fn calculate_new_pf_m2_ip_real_flat(
    ma: usize,
    spin: u8,
    moved: (usize, i64),
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &[f64],
    inv_stride: usize,
    pf_m: &[f64],
    qp_weights: &[Complex64],
    n_site: usize,
    n_elec: usize,
) -> f64 {
    const BLOCK: usize = 4;
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let site_of = |msj: usize| {
        if msj == moved.0 {
            moved.1
        } else {
            ele_idx[msj]
        }
    };
    let rsa = site_of(msa) as usize + (spin as usize) * n_site;
    let stack: &mut [i64] = if n_size <= 32 {
        &mut [0; 32]
    } else {
        &mut [0; 128]
    };
    let (skew, offsets, plane_of) =
        proposal_rows(stack, slater_elm, n_elec, n_site, ele_idx, Some(moved), rsa);
    let inv_of = |qp: usize| {
        let start = qp * inv_stride + msa * n_size;
        &inv_m_flat[start..start + n_size]
    };
    let n_qp = pf_m.len().min(qp_weights.len());
    let mut ip = 0.0;
    let mut first = 0;
    while first + BLOCK <= n_qp {
        let planes = [
            plane_of(first),
            plane_of(first + 1),
            plane_of(first + 2),
            plane_of(first + 3),
        ];
        let invs = [
            inv_of(first),
            inv_of(first + 1),
            inv_of(first + 2),
            inv_of(first + 3),
        ];
        let ratio = proposal_dot(skew, &offsets, invs, planes);
        let weights = &qp_weights[first..first + BLOCK];
        for k in 0..BLOCK {
            ip += weights[k].re * (-ratio[k] * pf_m[first + k]);
        }
        first += BLOCK;
    }
    for qp in first..n_qp {
        let [ratio] = proposal_dot(skew, &offsets, [inv_of(qp)], [plane_of(qp)]);
        ip += qp_weights[qp].re * (-ratio * pf_m[qp]);
    }
    ip
}

/// Complex FSZ `calculate_new_pf_m2_fsz!`.
pub fn calculate_new_pf_m2_fsz_complex_flat(
    ma: usize,
    spin: u8,
    pf_m_new: &mut [Complex64],
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &[Complex64],
    inv_stride: usize,
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 8 * n_size),
        || (),
        |_, qp| {
            let inv_base = qp * inv_stride + msa * n_size;
            let mut ratio = Complex64::new(0.0, 0.0);
            for msj in 0..n_size {
                let rsj = ele_idx[msj] as usize + (ele_spn[msj] as usize) * n_site;
                ratio += inv_m_flat[inv_base + msj] * slater_elm.get(qp, rsa, rsj);
            }
            -ratio * pf_m[qp]
        },
    );
}

/// Real FSZ `calculate_new_pf_m2_fsz_real!`.
pub fn calculate_new_pf_m2_fsz_real_flat(
    ma: usize,
    spin: u8,
    pf_m_new: &mut [f64],
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &[f64],
    inv_stride: usize,
    pf_m: &[f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 4 * n_size),
        || (),
        |_, qp| {
            let inv_base = qp * inv_stride + msa * n_size;
            let mut ratio = 0.0;
            for msj in 0..n_size {
                let rsj = ele_idx[msj] as usize + (ele_spn[msj] as usize) * n_site;
                ratio += inv_m_flat[inv_base + msj] * slater_elm.get(qp, rsa, rsj);
            }
            -ratio * pf_m[qp]
        },
    );
}

/// Complex normal-mode `calculate_new_pf_m_two2!`.
pub fn calculate_new_pf_m_two2_complex_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    pf_m_new: &mut [Complex64],
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &[Complex64],
    inv_stride: usize,
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let msb = mb + (spin_other as usize) * n_elec;
    if msa == msb {
        calculate_new_pf_m2_complex_flat(
            mb, spin_other, pf_m_new, ele_idx, slater_elm, inv_m_flat, inv_stride, pf_m, qp_start,
            qp_end, n_site, n_elec,
        );
        return;
    }

    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 16 * n_size),
        || {
            (
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
            )
        },
        |(vec_a, vec_b), qp| {
            let inv_base = qp * inv_stride;
            fill_vecs_normal_complex(
                qp, rsa, rsb, ele_idx, slater_elm, vec_a, vec_b, n_site, n_elec,
            );
            let ratio = two_ratio_complex(msa, msb, inv_m_flat, inv_base, n_size, vec_a, vec_b);
            ratio * pf_m[qp]
        },
    );
}

/// Real normal-mode two-electron Pfaffian update.
/// `SCALAR` selects C's nested sum; otherwise preserve Julia's vector reduction.
pub fn calculate_new_pf_m_two2_real_flat<const SCALAR: bool>(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    pf_m_new: &mut [f64],
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &[f64],
    inv_stride: usize,
    pf_m: &[f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let msb = mb + (spin_other as usize) * n_elec;
    if msa == msb {
        calculate_new_pf_m2_real_flat(
            mb, spin_other, pf_m_new, ele_idx, slater_elm, inv_m_flat, inv_stride, pf_m, qp_start,
            qp_end, n_site, n_elec,
        );
        return;
    }

    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 8 * n_size),
        || (vec![0.0; n_size], vec![0.0; n_size]),
        |(vec_a, vec_b), qp| {
            let inv_base = qp * inv_stride;
            fill_vecs_normal_real(
                qp, rsa, rsb, msa, ele_idx, slater_elm, vec_a, vec_b, n_site, n_elec,
            );
            let ratio =
                two_ratio_real::<SCALAR>(msa, msb, inv_m_flat, inv_base, n_size, vec_a, vec_b);
            ratio * pf_m[qp]
        },
    );
}

/// Complex FSZ `calculate_new_pf_m_two_fsz!`.
pub fn calculate_new_pf_m_two_fsz_complex_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    pf_m_new: &mut [Complex64],
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &[Complex64],
    inv_stride: usize,
    pf_m: &[Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let msb = mb;
    if msa == msb {
        calculate_new_pf_m2_fsz_complex_flat(
            mb, spin_other, pf_m_new, ele_idx, ele_spn, slater_elm, inv_m_flat, inv_stride, pf_m,
            qp_start, qp_end, n_site, n_elec,
        );
        return;
    }

    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 16 * n_size),
        || {
            (
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
            )
        },
        |(vec_a, vec_b), qp| {
            let inv_base = qp * inv_stride;
            fill_vecs_fsz_complex(
                qp, rsa, rsb, ele_idx, ele_spn, slater_elm, vec_a, vec_b, n_site,
            );
            let ratio = two_ratio_complex(msa, msb, inv_m_flat, inv_base, n_size, vec_a, vec_b);
            ratio * pf_m[qp]
        },
    );
}

/// Real FSZ `calculate_new_pf_m_two2_fsz_real!`.
pub fn calculate_new_pf_m_two_fsz_real_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    pf_m_new: &mut [f64],
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &[f64],
    inv_stride: usize,
    pf_m: &[f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let msb = mb;
    if msa == msb {
        calculate_new_pf_m2_fsz_real_flat(
            mb, spin_other, pf_m_new, ele_idx, ele_spn, slater_elm, inv_m_flat, inv_stride, pf_m,
            qp_start, qp_end, n_site, n_elec,
        );
        return;
    }

    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let end = qp_end.min(pf_m.len());
    crate::threading::qp_fill(
        pf_m_new,
        qp_start,
        end,
        crate::threading::scaled_cost_ns(n_size, 8 * n_size),
        || (vec![0.0; n_size], vec![0.0; n_size]),
        |(vec_a, vec_b), qp| {
            let inv_base = qp * inv_stride;
            fill_vecs_fsz_real(
                qp, rsa, rsb, ele_idx, ele_spn, slater_elm, vec_a, vec_b, n_site,
            );
            let ratio =
                two_ratio_real::<true>(msa, msb, inv_m_flat, inv_base, n_size, vec_a, vec_b);
            ratio * pf_m[qp]
        },
    );
}

/// Complex normal-mode `update_m_all!`.
pub fn update_m_all_complex_flat(
    ma: usize,
    spin: u8,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &mut [Complex64],
    inv_stride: usize,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 2 * (n_size * n_size + 16 * n_size)),
        || {
            (
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
            )
        },
        |(slt_vec, vec1, vec2), qp, pf, window| {
            fill_slt_vec_normal_complex(qp, rsa, ele_idx, slater_elm, slt_vec, n_site, n_elec);
            let base = 0;
            update_one_complex(base, msa, window, slt_vec, vec1, vec2, n_size, pf);
        },
    );
}

/// Real normal-mode `update_m_all_real!`.
pub fn update_m_all_real_flat(
    ma: usize,
    spin: u8,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &mut [f64],
    inv_stride: usize,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let stack: &mut [i64] = if n_size <= 32 {
        &mut [0; 32]
    } else {
        &mut [0; 128]
    };
    let (skew, offsets, plane_of) =
        proposal_rows(stack, slater_elm, n_elec, n_site, ele_idx, None, rsa);
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, n_size * n_size + 16 * n_size),
        // These work vectors are private to a static QP block. Small matrices
        // do not need three heap allocations on every accepted move; retain
        // the same scalar update with a heap fallback for larger matrices.
        || {
            (
                [0.0; 384],
                if n_size > 128 {
                    vec![0.0; 3 * n_size]
                } else {
                    Vec::new()
                },
            )
        },
        |(stack, heap), qp, pf, window| {
            let storage = if n_size <= 128 {
                &mut stack[..3 * n_size]
            } else {
                heap.as_mut_slice()
            };
            let (slt_vec, rest) = storage.split_at_mut(n_size);
            let (vec1, vec2) = rest.split_at_mut(n_size);
            let plane = plane_of(qp);
            // As in the proposal, the row only enters sums starting at +0.
            // For a verified skew plane the opposite column yields the same
            // contributions, including the result of adding either zero sign.
            let entries = slt_vec.iter_mut().zip(offsets.iter());
            if skew {
                for (slot, &offset) in entries {
                    *slot = -plane[offset as usize];
                }
            } else {
                for (slot, &offset) in entries {
                    *slot = plane[offset as usize];
                }
            }
            let base = 0;
            update_one_real(base, msa, window, slt_vec, vec1, vec2, n_size, pf);
        },
    );
}

/// Complex FSZ `update_m_all_fsz!`.
pub fn update_m_all_fsz_complex_flat(
    ma: usize,
    spin: u8,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &mut [Complex64],
    inv_stride: usize,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 2 * (n_size * n_size + 16 * n_size)),
        || {
            (
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
                vec![Complex64::new(0.0, 0.0); n_size],
            )
        },
        |(slt_vec, vec1, vec2), qp, pf, window| {
            fill_slt_vec_fsz_complex(qp, rsa, ele_idx, ele_spn, slater_elm, slt_vec, n_site);
            let base = 0;
            update_one_complex(base, msa, window, slt_vec, vec1, vec2, n_size, pf);
        },
    );
}

/// Real FSZ `update_m_all_fsz_real!`.
pub fn update_m_all_fsz_real_flat(
    ma: usize,
    spin: u8,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &mut [f64],
    inv_stride: usize,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, n_size * n_size + 16 * n_size),
        || (vec![0.0; n_size], vec![0.0; n_size], vec![0.0; n_size]),
        |(slt_vec, vec1, vec2), qp, pf, window| {
            fill_slt_vec_fsz_real(qp, rsa, ele_idx, ele_spn, slater_elm, slt_vec, n_site);
            let base = 0;
            update_one_real(base, msa, window, slt_vec, vec1, vec2, n_size, pf);
        },
    );
}

/// Complex normal-mode `update_m_all_two!`.
///
/// `rsbOld = rbOld + t*Nsite`, as in mVMC 1.4.0 `pfupdate_two_fcmp.c:230` (upstream #100;
/// 1.3.0 used `raOld`). The old `(a,b)` element only enters through `vec_s[msb]`, and the
/// updated Pfaffian and inverse do not depend on it beyond roundoff; see
/// `tests/two_electron_rsbold.rs` for the equivalence check (#365).
pub fn update_m_all_two_complex_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    ra_old: usize,
    rb_old: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &mut [Complex64],
    inv_stride: usize,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let msb = mb + (spin_other as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let rsa_old = ra_old + (spin as usize) * n_site;
    let rsb_old = rb_old + (spin_other as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 4 * (n_size * n_size + 16 * n_size)),
        || TwoUpdateWorkComplex::new(n_size),
        |work, qp, pf, window| {
            let base = 0;
            let m_old_ab = slater_elm.get(qp, rsa_old, rsb_old);
            fill_vecs_normal_complex(
                qp,
                rsa,
                rsb,
                ele_idx,
                slater_elm,
                &mut work.vec_s,
                &mut work.vec_t,
                n_site,
                n_elec,
            );
            work.vec_s[msb] = m_old_ab;
            update_two_complex(base, msa, msb, window, n_size, work, pf);
        },
    );
}

/// Real normal-mode `update_m_all_two_real!`.
///
/// `rsbOld = rbOld + t*Nsite`, as in mVMC 1.4.0 `pfupdate_two_real.c:230` (upstream #100;
/// 1.3.0 used `raOld`, which agrees to roundoff, #682).
pub fn update_m_all_two_real_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    ra_old: usize,
    rb_old: usize,
    ele_idx: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &mut [f64],
    inv_stride: usize,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma + (spin as usize) * n_elec;
    let msb = mb + (spin_other as usize) * n_elec;
    let rsa = ele_idx[msa] as usize + (spin as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (spin_other as usize) * n_site;
    let rsa_old = ra_old + (spin as usize) * n_site;
    let rsb_old = rb_old + (spin_other as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 2 * (n_size * n_size + 16 * n_size)),
        || TwoUpdateWorkReal::new(n_size),
        |work, qp, pf, window| {
            let base = 0;
            let m_old_ab = slater_elm.get(qp, rsa_old, rsb_old);
            fill_vecs_normal_real(
                qp,
                rsa,
                rsb,
                msa,
                ele_idx,
                slater_elm,
                &mut work.vec_s,
                &mut work.vec_t,
                n_site,
                n_elec,
            );
            work.vec_s[msb] = m_old_ab;
            update_two_real(base, msa, msb, window, n_size, work, pf);
        },
    );
}

/// Real FSZ `update_m_all_two_fsz_real!`.
///
/// `rsbOld = rbOld + t*Nsite`, as in mVMC 1.4.0 `pfupdate_two_fsz_real.c:221` (upstream
/// #100; 1.3.0 used `raOld`, which agrees to roundoff, #682).
pub fn update_m_all_two_fsz_real_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    ra_old: usize,
    rb_old: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<f64>,
    inv_m_flat: &mut [f64],
    inv_stride: usize,
    pf_m: &mut [f64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let msb = mb;
    let rsa = ele_idx[msa] as usize + (ele_spn[msa] as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (ele_spn[msb] as usize) * n_site;
    let rsa_old = ra_old + (spin as usize) * n_site;
    let rsb_old = rb_old + (spin_other as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 2 * (n_size * n_size + 16 * n_size)),
        || TwoUpdateWorkReal::new(n_size),
        |work, qp, pf, window| {
            let base = 0;
            let m_old_ab = slater_elm.get(qp, rsa_old, rsb_old);
            fill_vecs_fsz_real(
                qp,
                rsa,
                rsb,
                ele_idx,
                ele_spn,
                slater_elm,
                &mut work.vec_s,
                &mut work.vec_t,
                n_site,
            );
            work.vec_s[msb] = m_old_ab;
            update_two_real(base, msa, msb, window, n_size, work, pf);
        },
    );
}

/// Complex FSZ `UpdateMAllTwo_fsz` (`pfupdate_two_fsz.c:197-360`).
///
/// The ma-th electron (spin `s`) has hopped from `ra_old` to `ele_idx[ma]`
/// and then the mb-th electron (spin `t`) from `rb_old` to `ele_idx[mb]`.
/// Each QP plane gets C's rank-two Pfaffian/inverse update
/// (`updateMAllTwo_child_fsz`) in the same operation order; FSZ uses the
/// electron index directly as the row (`msa = ma`, `msb = mb`) and the
/// electron's own spin for the column orbital.
///
/// `rsbOld` follows mVMC 1.4.0 (upstream #100): `rbOld + t*Nsite`, the C
/// reference (docs/PROJECT_DECISIONS.md) and the choice of
/// [`update_m_all_two_complex_flat`]. mVMC 1.3.0 used `raOld + t*Nsite`.
/// The old `(a,b)` element only enters through `vec_s[msb]` and cancels
/// algebraically, so both choices agree to roundoff
/// (`tests/two_electron_rsbold.rs`, `tests/two_electron_fsz_complex.rs`).
/// Julia replaces this update with a full recalculation
/// (`update_m_all_two_fsz!`), which is not C parity (#679).
pub fn update_m_all_two_fsz_complex_flat(
    ma: usize,
    spin: u8,
    mb: usize,
    spin_other: u8,
    ra_old: usize,
    rb_old: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater_elm: &SlaterElmFlat<Complex64>,
    inv_m_flat: &mut [Complex64],
    inv_stride: usize,
    pf_m: &mut [Complex64],
    qp_start: usize,
    qp_end: usize,
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    let msa = ma;
    let msb = mb;
    let rsa = ele_idx[msa] as usize + (ele_spn[msa] as usize) * n_site;
    let rsb = ele_idx[msb] as usize + (ele_spn[msb] as usize) * n_site;
    let rsa_old = ra_old + (spin as usize) * n_site;
    let rsb_old = rb_old + (spin_other as usize) * n_site;
    crate::threading::qp_update(
        pf_m,
        inv_m_flat,
        inv_stride,
        n_size * n_size,
        qp_start,
        qp_end,
        crate::threading::scaled_cost_ns(n_size, 4 * (n_size * n_size + 16 * n_size)),
        || TwoUpdateWorkComplex::new(n_size),
        |work, qp, pf, window| {
            let base = 0;
            let m_old_ab = slater_elm.get(qp, rsa_old, rsb_old);
            fill_vecs_fsz_complex(
                qp,
                rsa,
                rsb,
                ele_idx,
                ele_spn,
                slater_elm,
                &mut work.vec_s,
                &mut work.vec_t,
                n_site,
            );
            work.vec_s[msb] = m_old_ab;
            update_two_complex(base, msa, msb, window, n_size, work, pf);
        },
    );
}

fn fill_vecs_normal_complex(
    qp: usize,
    rsa: usize,
    rsb: usize,
    ele_idx: &[i64],
    slater: &SlaterElmFlat<Complex64>,
    vec_a: &mut [Complex64],
    vec_b: &mut [Complex64],
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    for msi in 0..n_size {
        let rsi = if msi < n_elec {
            ele_idx[msi] as usize
        } else {
            ele_idx[msi] as usize + n_site
        };
        vec_a[msi] = slater.get(qp, rsa, rsi);
        vec_b[msi] = slater.get(qp, rsb, rsi);
    }
}

fn fill_vecs_normal_real(
    qp: usize,
    rsa: usize,
    rsb: usize,
    msa: usize,
    ele_idx: &[i64],
    slater: &SlaterElmFlat<f64>,
    vec_a: &mut [f64],
    vec_b: &mut [f64],
    n_site: usize,
    n_elec: usize,
) {
    // Gather directly from the tenferro host plane in C electron order.
    // Both vectors feed sums starting at +0, which absorb either zero
    // sign. The one uncontracted entry below must retain its direct sign.
    let plane = slater.qp_slice(qp);
    let width = slater.n_site2();
    let sites = &ele_idx[..2 * n_elec];
    let orbital = |i: usize, site: i64| site as usize + if i < n_elec { 0 } else { n_site };
    if slater.skew_for_proposals() {
        let a = &plane[rsa * width..][..width];
        let b = &plane[rsb * width..][..width];
        for (i, &site) in sites.iter().enumerate() {
            let index = orbital(i, site);
            vec_a[i] = -a[index];
            vec_b[i] = -b[index];
        }
        vec_b[msa] = plane[rsb + width * rsa];
    } else {
        for (i, &site) in sites.iter().enumerate() {
            let offset = width * orbital(i, site);
            vec_a[i] = plane[rsa + offset];
            vec_b[i] = plane[rsb + offset];
        }
    }
}

fn fill_vecs_fsz_complex(
    qp: usize,
    rsa: usize,
    rsb: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater: &SlaterElmFlat<Complex64>,
    vec_a: &mut [Complex64],
    vec_b: &mut [Complex64],
    n_site: usize,
) {
    for msi in 0..vec_a.len() {
        let rsi = ele_idx[msi] as usize + (ele_spn[msi] as usize) * n_site;
        vec_a[msi] = slater.get(qp, rsa, rsi);
        vec_b[msi] = slater.get(qp, rsb, rsi);
    }
}

fn fill_vecs_fsz_real(
    qp: usize,
    rsa: usize,
    rsb: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater: &SlaterElmFlat<f64>,
    vec_a: &mut [f64],
    vec_b: &mut [f64],
    n_site: usize,
) {
    for msi in 0..vec_a.len() {
        let rsi = ele_idx[msi] as usize + (ele_spn[msi] as usize) * n_site;
        vec_a[msi] = slater.get(qp, rsa, rsi);
        vec_b[msi] = slater.get(qp, rsb, rsi);
    }
}

fn fill_slt_vec_normal_complex(
    qp: usize,
    rsa: usize,
    ele_idx: &[i64],
    slater: &SlaterElmFlat<Complex64>,
    slt_vec: &mut [Complex64],
    n_site: usize,
    n_elec: usize,
) {
    let n_size = 2 * n_elec;
    for msj in 0..n_size {
        let rsj = if msj < n_elec {
            ele_idx[msj] as usize
        } else {
            ele_idx[msj] as usize + n_site
        };
        slt_vec[msj] = slater.get(qp, rsa, rsj);
    }
}

fn fill_slt_vec_fsz_complex(
    qp: usize,
    rsa: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater: &SlaterElmFlat<Complex64>,
    slt_vec: &mut [Complex64],
    n_site: usize,
) {
    for msj in 0..slt_vec.len() {
        let rsj = ele_idx[msj] as usize + (ele_spn[msj] as usize) * n_site;
        slt_vec[msj] = slater.get(qp, rsa, rsj);
    }
}

fn fill_slt_vec_fsz_real(
    qp: usize,
    rsa: usize,
    ele_idx: &[i64],
    ele_spn: &[i64],
    slater: &SlaterElmFlat<f64>,
    slt_vec: &mut [f64],
    n_site: usize,
) {
    for msj in 0..slt_vec.len() {
        let rsj = ele_idx[msj] as usize + (ele_spn[msj] as usize) * n_site;
        slt_vec[msj] = slater.get(qp, rsa, rsj);
    }
}

fn update_one_complex(
    base: usize,
    msa: usize,
    inv: &mut [Complex64],
    slt_vec: &[Complex64],
    vec1: &mut [Complex64],
    vec2: &mut [Complex64],
    n_size: usize,
    pf: &mut Complex64,
) {
    for i in 0..n_size {
        vec1[i] = Complex64::new(0.0, 0.0);
    }
    for msj in 0..n_size {
        let slt = slt_vec[msj];
        for msi in 0..n_size {
            vec1[msi] += -inv[base + msj * n_size + msi] * slt;
        }
    }
    let tmp = vec1[msa];
    *pf *= -tmp;
    let inv_vec1_a = crate::julia_complex::divide(-Complex64::new(1.0, 0.0), tmp);
    for msi in 0..n_size {
        vec2[msi] = inv[base + msa * n_size + msi] * inv_vec1_a;
    }
    for msi in 0..n_size {
        let vec1_i = vec1[msi];
        let vec2_i = vec2[msi];
        for msj in 0..n_size {
            inv[base + msi * n_size + msj] += vec1_i * vec2[msj] - vec1[msj] * vec2_i;
        }
        inv[base + msi * n_size + msa] -= vec2_i;
    }
    for msj in 0..n_size {
        inv[base + msa * n_size + msj] += vec2[msj];
    }
}

fn update_one_real(
    base: usize,
    msa: usize,
    inv: &mut [f64],
    slt_vec: &[f64],
    vec1: &mut [f64],
    vec2: &mut [f64],
    n_size: usize,
    pf: &mut f64,
) {
    #[cfg(target_arch = "x86_64")]
    if n_size >= 16 && std::is_x86_feature_detected!("avx2") {
        // Runtime detection guards the target feature. The validated slices
        // bound every vector load/store; distinct elements are independent.
        unsafe {
            update_one_real_avx2(
                msa,
                &mut inv[base..base + n_size * n_size],
                &slt_vec[..n_size],
                &mut vec1[..n_size],
                &mut vec2[..n_size],
                n_size,
                pf,
            );
        }
        return;
    }
    update_one_real_scalar(base, msa, inv, slt_vec, vec1, vec2, n_size, pf);
}

fn update_one_real_scalar(
    base: usize,
    msa: usize,
    inv: &mut [f64],
    slt_vec: &[f64],
    vec1: &mut [f64],
    vec2: &mut [f64],
    n_size: usize,
    pf: &mut f64,
) {
    // Slice-based loops (same operations and order as the indexed C loops) let the
    // compiler drop bounds checks and vectorize the independent elements.
    let inv = &mut inv[base..base + n_size * n_size];
    let (vec1, vec2) = (&mut vec1[..n_size], &mut vec2[..n_size]);
    vec1.fill(0.0);
    for (column, &slt) in inv.chunks_exact(n_size).zip(slt_vec) {
        for (v, &x) in vec1.iter_mut().zip(column) {
            *v += -x * slt;
        }
    }
    let tmp = vec1[msa];
    *pf *= -tmp;
    let inv_vec1_a = -1.0 / tmp;
    for (v2, &x) in vec2.iter_mut().zip(&inv[msa * n_size..(msa + 1) * n_size]) {
        *v2 = x * inv_vec1_a;
    }
    for (msi, column) in inv.chunks_exact_mut(n_size).enumerate() {
        let vec1_i = vec1[msi];
        let vec2_i = vec2[msi];
        for ((x, &vec1_j), &vec2_j) in column.iter_mut().zip(vec1.iter()).zip(vec2.iter()) {
            *x += vec1_i * vec2_j - vec1_j * vec2_i;
        }
        column[msa] -= vec2_i;
    }
    for (x, &v2) in inv[msa * n_size..(msa + 1) * n_size]
        .iter_mut()
        .zip(vec2.iter())
    {
        *x += v2;
    }
}

/// Contract V groups of four independent rows. The sum for each row starts
/// at +0 and visits the columns in C order, without fused multiply-add.
///
/// # Safety
/// AVX2 must be available. The caller provides an n by n column-major
/// matrix with n = slt.len() and at least 4 * V rows starting at `first`
/// in both the matrix and the output.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn contract_real_rows<const V: usize>(
    inv: &[f64],
    slt: &[f64],
    out: &mut [f64],
    first: usize,
) {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_pd(-0.0);
    let mut sums = [_mm256_setzero_pd(); V];
    let mut column = inv.as_ptr().add(first);
    for &value in slt {
        let s = _mm256_set1_pd(value);
        for (k, sum) in sums.iter_mut().enumerate() {
            let x = _mm256_loadu_pd(column.add(4 * k));
            *sum = _mm256_add_pd(*sum, _mm256_mul_pd(_mm256_xor_pd(x, sign), s));
        }
        // Only the final unused advance can leave the allocation.
        column = column.wrapping_add(slt.len());
    }
    let dst = out.as_mut_ptr().add(first);
    for (k, sum) in sums.into_iter().enumerate() {
        _mm256_storeu_pd(dst.add(4 * k), sum);
    }
}

/// The two stages keep the scalar operation order within every element.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_one_real_avx2(
    msa: usize,
    inv: &mut [f64],
    slt_vec: &[f64],
    vec1: &mut [f64],
    vec2: &mut [f64],
    n: usize,
    pf: &mut f64,
) {
    use std::arch::x86_64::*;
    assert!(n > 0 && n.checked_mul(n) == Some(inv.len()));
    assert!(slt_vec.len() == n && vec1.len() == n && vec2.len() == n);
    // Process 32 rows per traversal to reuse the Slater broadcasts and
    // make longer contiguous reads. Each smaller block fits within n.
    let mut i = 0;
    while i + 32 <= n {
        contract_real_rows::<8>(inv, slt_vec, vec1, i);
        i += 32;
    }
    if i + 16 <= n {
        contract_real_rows::<4>(inv, slt_vec, vec1, i);
        i += 16;
    }
    while i + 4 <= n {
        contract_real_rows::<1>(inv, slt_vec, vec1, i);
        i += 4;
    }
    for k in i..n {
        let mut acc = 0.0;
        for (column, &slt) in inv.chunks_exact(n).zip(&slt_vec[..n]) {
            acc += -column[k] * slt;
        }
        vec1[k] = acc;
    }
    let tmp = vec1[msa];
    *pf *= -tmp;
    let inv_vec1_a = -1.0 / tmp;
    for (v2, &x) in vec2.iter_mut().zip(&inv[msa * n..(msa + 1) * n]) {
        *v2 = x * inv_vec1_a;
    }
    // A four-column group shares each pair of vector loads. All delta
    // terms use the completed vec1 and vec2. Each inverse entry is updated
    // independently, then its row correction precedes the column correction.
    let full = n / 4 * 4;
    let mut groups = inv.chunks_exact_mut(4 * n);
    for (group, columns) in groups.by_ref().enumerate() {
        let first = group * 4;
        let left: [_; 4] = std::array::from_fn(|k| _mm256_set1_pd(vec1[first + k]));
        let right: [_; 4] = std::array::from_fn(|k| _mm256_set1_pd(vec2[first + k]));
        for chunk in 0..n / 4 {
            let j = chunk * 4;
            let v1 = _mm256_loadu_pd(vec1.as_ptr().add(j));
            let v2 = _mm256_loadu_pd(vec2.as_ptr().add(j));
            for k in 0..4 {
                // j+4 <= n and this slice holds exactly four columns.
                let p = columns.as_mut_ptr().add(k * n + j);
                let x = _mm256_loadu_pd(p);
                let delta = _mm256_sub_pd(_mm256_mul_pd(left[k], v2), _mm256_mul_pd(v1, right[k]));
                _mm256_storeu_pd(p, _mm256_add_pd(x, delta));
            }
        }
        for k in 0..4 {
            let col = first + k;
            for r in 0..n % 4 {
                let j = full + r;
                columns[k * n + j] += vec1[col] * vec2[j] - vec1[j] * vec2[col];
            }
            columns[k * n + msa] -= vec2[col];
        }
    }
    for (col, column) in (full..n).zip(groups.into_remainder().chunks_exact_mut(n)) {
        for (j, x) in column.iter_mut().enumerate() {
            *x += vec1[col] * vec2[j] - vec1[j] * vec2[col];
        }
        column[msa] -= vec2[col];
    }
    for (x, &v2) in inv[msa * n..(msa + 1) * n].iter_mut().zip(vec2.iter()) {
        *x += v2;
    }
}

struct TwoUpdateWorkComplex {
    vec_p: Vec<Complex64>,
    vec_q: Vec<Complex64>,
    vec_s: Vec<Complex64>,
    vec_t: Vec<Complex64>,
}

impl TwoUpdateWorkComplex {
    fn new(n_size: usize) -> Self {
        Self {
            vec_p: vec![Complex64::new(0.0, 0.0); n_size],
            vec_q: vec![Complex64::new(0.0, 0.0); n_size],
            vec_s: vec![Complex64::new(0.0, 0.0); n_size],
            vec_t: vec![Complex64::new(0.0, 0.0); n_size],
        }
    }
}

struct TwoUpdateWorkReal {
    vec_p: Vec<f64>,
    vec_q: Vec<f64>,
    vec_s: Vec<f64>,
    vec_t: Vec<f64>,
}

impl TwoUpdateWorkReal {
    fn new(n_size: usize) -> Self {
        Self {
            vec_p: vec![0.0; n_size],
            vec_q: vec![0.0; n_size],
            vec_s: vec![0.0; n_size],
            vec_t: vec![0.0; n_size],
        }
    }
}

fn update_two_complex(
    base: usize,
    msa: usize,
    msb: usize,
    inv: &mut [Complex64],
    n_size: usize,
    work: &mut TwoUpdateWorkComplex,
    pf: &mut Complex64,
) {
    for i in 0..n_size {
        work.vec_p[i] = Complex64::new(0.0, 0.0);
        work.vec_q[i] = Complex64::new(0.0, 0.0);
    }
    for i in 0..n_size {
        for j in 0..n_size {
            let inv_ij = inv[base + i * n_size + j];
            work.vec_p[i] += inv_ij * work.vec_s[j];
            work.vec_q[i] += inv_ij * work.vec_t[j];
        }
    }

    let mut bma = Complex64::new(0.0, 0.0);
    for i in 0..n_size {
        bma += work.vec_t[i] * work.vec_p[i];
    }
    let inv_ab = inv[base + msa * n_size + msb];
    let ratio = inv_ab * work.vec_t[msa] + inv_ab * bma + work.vec_p[msa] * work.vec_q[msb]
        - work.vec_p[msb] * work.vec_q[msa];
    *pf *= ratio;

    let a = -work.vec_p[msa];
    let b = work.vec_p[msb];
    let c = work.vec_q[msa];
    let d = -work.vec_q[msb];
    let e = -bma - work.vec_t[msa];
    let f = inv_ab;
    let det = a * d - b * c - e * f;
    let inv_det = Complex64::new(1.0, 0.0) / det;

    for i in 0..n_size {
        work.vec_s[i] = inv_det * inv[base + msa * n_size + i];
        work.vec_t[i] = inv_det * inv[base + msb * n_size + i];
    }

    for i in 0..n_size {
        let p_i = work.vec_p[i];
        let q_i = work.vec_q[i];
        let s_i = work.vec_s[i];
        let t_i = work.vec_t[i];
        for j in 0..n_size {
            let p_j = work.vec_p[j];
            let q_j = work.vec_q[j];
            let s_j = work.vec_s[j];
            let t_j = work.vec_t[j];
            inv[base + i * n_size + j] += a * (q_i * t_j - q_j * t_i)
                + b * (q_i * s_j - q_j * s_i)
                + c * (p_i * t_j - p_j * t_i)
                + d * (p_i * s_j - p_j * s_i)
                + e * det * (s_i * t_j - s_j * t_i)
                + f * inv_det * (p_i * q_j - q_i * p_j);
        }
        inv[base + i * n_size + msa] += -c * t_i - d * s_i - f * inv_det * q_i;
        inv[base + i * n_size + msb] += -a * t_i - b * s_i + f * inv_det * p_i;
    }
    for j in 0..n_size {
        let p_j = work.vec_p[j];
        let q_j = work.vec_q[j];
        let s_j = work.vec_s[j];
        let t_j = work.vec_t[j];
        inv[base + msa * n_size + j] += c * t_j + d * s_j + f * inv_det * q_j;
        inv[base + msb * n_size + j] += a * t_j + b * s_j - f * inv_det * p_j;
    }
    inv[base + msa * n_size + msb] += f * inv_det;
    inv[base + msb * n_size + msa] -= f * inv_det;
}

fn update_two_real(
    base: usize,
    msa: usize,
    msb: usize,
    inv: &mut [f64],
    n_size: usize,
    work: &mut TwoUpdateWorkReal,
    pf: &mut f64,
) {
    // Independent C-order products share the inverse load. Keep both
    // accumulators local until the end of the original j traversal.
    let p = &mut work.vec_p[..n_size];
    let q = &mut work.vec_q[..n_size];
    let s = &mut work.vec_s[..n_size];
    let t = &mut work.vec_t[..n_size];
    for i in 0..n_size {
        let mut pi = 0.;
        let mut qi = 0.;
        let column = &inv[base + i * n_size..][..n_size];
        for j in 0..n_size {
            pi += column[j] * s[j];
            qi += column[j] * t[j];
        }
        p[i] = pi;
        q[i] = qi;
    }

    let mut bma = 0.0;
    for i in 0..n_size {
        bma += t[i] * p[i];
    }
    let inv_ab = inv[base + msa * n_size + msb];
    let ratio = inv_ab * t[msa] + inv_ab * bma + p[msa] * q[msb] - p[msb] * q[msa];
    *pf *= ratio;

    let a = -p[msa];
    let b = p[msb];
    let c = q[msa];
    let d = -q[msb];
    let e = -bma - t[msa];
    let f = inv_ab;
    let det = a * d - b * c - e * f;
    let inv_det = 1.0 / det;

    for i in 0..n_size {
        s[i] = inv_det * inv[base + msa * n_size + i];
        t[i] = inv_det * inv[base + msb * n_size + i];
    }

    for i in 0..n_size {
        let p_i = p[i];
        let q_i = q[i];
        let s_i = s[i];
        let t_i = t[i];
        let column = &mut inv[base + i * n_size..][..n_size];
        for j in 0..n_size {
            let p_j = p[j];
            let q_j = q[j];
            let s_j = s[j];
            let t_j = t[j];
            column[j] += a * (q_i * t_j - q_j * t_i)
                + b * (q_i * s_j - q_j * s_i)
                + c * (p_i * t_j - p_j * t_i)
                + d * (p_i * s_j - p_j * s_i)
                + e * det * (s_i * t_j - s_j * t_i)
                + f * inv_det * (p_i * q_j - q_i * p_j);
        }
        inv[base + i * n_size + msa] += -c * t_i - d * s_i - f * inv_det * q_i;
        inv[base + i * n_size + msb] += -a * t_i - b * s_i + f * inv_det * p_i;
    }
    for j in 0..n_size {
        let p_j = p[j];
        let q_j = q[j];
        let s_j = s[j];
        let t_j = t[j];
        inv[base + msa * n_size + j] += c * t_j + d * s_j + f * inv_det * q_j;
        inv[base + msb * n_size + j] += a * t_j + b * s_j - f * inv_det * p_j;
    }
    inv[base + msa * n_size + msb] += f * inv_det;
    inv[base + msb * n_size + msa] -= f * inv_det;
}

fn two_ratio_complex(
    msa: usize,
    msb: usize,
    inv: &[Complex64],
    inv_base: usize,
    n_size: usize,
    vec_a: &[Complex64],
    vec_b: &[Complex64],
) -> Complex64 {
    let vec_ba = vec_b[msa];
    let mut p_a = Complex64::new(0.0, 0.0);
    let mut p_b = Complex64::new(0.0, 0.0);
    let mut q_a = Complex64::new(0.0, 0.0);
    let mut q_b = Complex64::new(0.0, 0.0);
    for msi in 0..n_size {
        let inv_a = inv[inv_base + msa * n_size + msi];
        let inv_b = inv[inv_base + msb * n_size + msi];
        p_a += inv_a * vec_a[msi];
        p_b += inv_b * vec_a[msi];
        q_a += inv_a * vec_b[msi];
        q_b += inv_b * vec_b[msi];
    }
    let inv_ab = inv[inv_base + msa * n_size + msb];
    let mut bma = Complex64::new(0.0, 0.0);
    for msi in 0..n_size {
        let mut tmp = Complex64::new(0.0, 0.0);
        for msj in 0..n_size {
            tmp += inv[inv_base + msi * n_size + msj] * vec_a[msj];
        }
        bma += vec_b[msi] * tmp;
    }
    inv_ab * vec_ba + inv_ab * bma + p_a * q_b - p_b * q_a
}

fn two_ratio_real<const FSZ: bool>(
    msa: usize,
    msb: usize,
    inv: &[f64],
    inv_base: usize,
    n_size: usize,
    vec_a: &[f64],
    vec_b: &[f64],
) -> f64 {
    let vec_ba = vec_b[msa];
    let mut p_a = 0.0;
    let mut p_b = 0.0;
    let mut q_a = 0.0;
    let mut q_b = 0.0;
    for msi in 0..n_size {
        let inv_a = inv[inv_base + msa * n_size + msi];
        let inv_b = inv[inv_base + msb * n_size + msi];
        p_a += inv_a * vec_a[msi];
        p_b += inv_b * vec_a[msi];
        q_a += inv_a * vec_b[msi];
        q_b += inv_b * vec_b[msi];
    }
    let inv_ab = inv[inv_base + msa * n_size + msb];
    let bma = if FSZ {
        two_hop_bilinear_fsz_real(inv, inv_base, n_size, vec_a, vec_b)
    } else {
        two_hop_bilinear_real(inv, inv_base, n_size, vec_a, vec_b)
    };
    inv_ab * vec_ba + inv_ab * bma + p_a * q_b - p_b * q_a
}

/// Two-hop bilinear form `b^T M a` in the operation order of the authoritative C kernel
/// `calculateNewPfMTwo_child_real` (`extern/mVMC-1.4.0/src/mVMC/pfupdate_two_real.c:169-180`):
///
/// ```text
/// for i: tmp = 0; for j: tmp += inv[j + n*i] * a[j];   bMa += b[i] * tmp;
/// ```
///
/// For each stored column i, accumulate separately rounded products in increasing j.
/// This matches the default x86-64 C build. An FMA-enabled C build such as
/// `-march=native` can differ (see `c_toolbox/two_hop_bilinear_449/README.md`).
///
/// Four independent column sums run side by side. Fold them into `bMa` in increasing i
/// to preserve the association of the nested loop.
///
/// Julia's `@turbo` version used four inner lanes and six outer accumulators with FMA
/// (issue #449; the archived Julia values remain a historical comparison with a reordering
/// bound only).
fn two_hop_bilinear_c_order(inv: &[f64], base: usize, n: usize, a: &[f64], b: &[f64]) -> f64 {
    let mut b_ma = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        let c0 = &inv[base + i * n..base + i * n + n];
        let c1 = &inv[base + (i + 1) * n..base + (i + 1) * n + n];
        let c2 = &inv[base + (i + 2) * n..base + (i + 2) * n + n];
        let c3 = &inv[base + (i + 3) * n..base + (i + 3) * n + n];
        let (mut t0, mut t1, mut t2, mut t3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (j, &aj) in a[..n].iter().enumerate() {
            t0 += c0[j] * aj;
            t1 += c1[j] * aj;
            t2 += c2[j] * aj;
            t3 += c3[j] * aj;
        }
        b_ma += b[i] * t0;
        b_ma += b[i + 1] * t1;
        b_ma += b[i + 2] * t2;
        b_ma += b[i + 3] * t3;
        i += 4;
    }
    while i < n {
        let column = &inv[base + i * n..base + i * n + n];
        let mut tmp = 0.0;
        for (j, &aj) in a[..n].iter().enumerate() {
            tmp += column[j] * aj;
        }
        b_ma += b[i] * tmp;
        i += 1;
    }
    b_ma
}

fn two_hop_bilinear_real(inv: &[f64], base: usize, n: usize, a: &[f64], b: &[f64]) -> f64 {
    two_hop_bilinear_c_order(inv, base, n, a, b)
}

fn two_hop_bilinear_fsz_real(inv: &[f64], base: usize, n: usize, a: &[f64], b: &[f64]) -> f64 {
    two_hop_bilinear_c_order(inv, base, n, a, b)
}

#[cfg(test)]
mod tests {
    #[test]
    fn virtual_move_offsets_cover_spin_and_storage_boundaries() {
        for n in [32, 34, 128, 130] {
            let labels: Vec<_> = (0..n as i64).rev().collect();
            let mut table = SlaterElmFlat::<f64>::zeros(1, n);
            for skew in [true, false] {
                if !skew {
                    table.set(0, 0, 1, 1.);
                }
                for slot in [0, n / 2 - 1, n / 2, n - 1] {
                    let mut stack = [0; 128];
                    let (fast, offsets, _) =
                        proposal_rows(&mut stack, &table, n / 2, n, &labels, Some((slot, 3)), 5);
                    assert_eq!(fast, skew);
                    for (j, &offset) in offsets.iter().enumerate() {
                        let site = if j == slot { 3 } else { labels[j] as usize };
                        let col = site + (j / (n / 2)) * n;
                        assert_eq!(offset as usize, if skew { col } else { 5 + 2 * n * col });
                    }
                }
            }
        }
    }

    #[test]
    fn skew_proposals_follow_logical_rows_after_mutation() {
        let mut slater = SlaterElmFlat::<f64>::zeros(5, 5);
        for qp in 0..5 {
            for i in 0..10 {
                for j in 0..10 {
                    slater.set(qp, i, j, (i as f64 - j as f64) / (10 + qp) as f64);
                }
            }
        }
        let inv: Vec<_> = (0..85).map(|i| (i % 9) as f64 / 10.).collect();
        let check = |table: &SlaterElmFlat<f64>| {
            let mut out = [0.; 5];
            calculate_new_pf_m2_real_flat(
                1,
                1,
                &mut out,
                &[4, 0, 3, 2],
                table,
                &inv,
                17,
                &[1.; 5],
                0,
                5,
                5,
                2,
            );
            let fused = calculate_new_pf_m2_ip_real_flat(
                1,
                1,
                (3, 2),
                &[4, 0, 3, 1],
                table,
                &inv,
                17,
                &[1.; 5],
                &[Complex64::new(1., 0.); 5],
                5,
                2,
            );
            let mut total = 0.;
            // Four bounded products per QP and five additions for the overlap.
            let near =
                |x: f64, y: f64| assert!((x - y).abs() <= 32. * f64::EPSILON * (1. + y.abs()));
            for (q, &got) in out.iter().enumerate() {
                let mut ratio = 0.;
                for (j, col) in [4, 0, 8, 7].into_iter().enumerate() {
                    ratio += inv[17 * q + 12 + j] * table.get(q, 7, col);
                }
                near(got, -ratio);
                total -= ratio;
            }
            near(fused, total);
        };
        assert!(slater.skew_for_proposals());
        check(&slater);
        let mut copy = slater.clone();
        copy.set(4, 7, 4, 0.75);
        assert!(!copy.skew_for_proposals());
        check(&copy);
        assert!(slater.skew_for_proposals());
        slater.qp_slice_mut(0)[0] = 1.;
        assert!(!slater.skew_for_proposals());
        slater.as_mut_slice()[0] = -0.;
        assert!(slater.skew_for_proposals());
        slater.set(0, 1, 0, f64::INFINITY);
        slater.set(0, 0, 1, f64::NEG_INFINITY);
        assert!(!slater.skew_for_proposals());
    }

    /// Straight indexed transcription of the pre-#207 kernels (the C loop order); the
    /// slice-based and QP-blocked versions must reproduce them bit for bit.
    fn reference_update_one_real(
        msa: usize,
        inv: &mut [f64],
        slt_vec: &[f64],
        n_size: usize,
        pf: &mut f64,
    ) {
        let mut vec1 = vec![0.0; n_size];
        let mut vec2 = vec![0.0; n_size];
        for msj in 0..n_size {
            let slt = slt_vec[msj];
            for msi in 0..n_size {
                vec1[msi] += -inv[msj * n_size + msi] * slt;
            }
        }
        let tmp = vec1[msa];
        *pf *= -tmp;
        let inv_vec1_a = -1.0 / tmp;
        for msi in 0..n_size {
            vec2[msi] = inv[msa * n_size + msi] * inv_vec1_a;
        }
        for msi in 0..n_size {
            let vec1_i = vec1[msi];
            let vec2_i = vec2[msi];
            for msj in 0..n_size {
                inv[msi * n_size + msj] += vec1_i * vec2[msj] - vec1[msj] * vec2_i;
            }
            inv[msi * n_size + msa] -= vec2_i;
        }
        for msj in 0..n_size {
            inv[msa * n_size + msj] += vec2[msj];
        }
    }

    fn pseudo_random(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    #[test]
    fn slice_based_rank_one_update_matches_indexed_reference() {
        let mut seed = 7;
        for n_size in [2, 6, 16] {
            for msa in [0, n_size / 2, n_size - 1] {
                let base: Vec<f64> = (0..n_size * n_size)
                    .map(|_| pseudo_random(&mut seed))
                    .collect();
                let slt: Vec<f64> = (0..n_size).map(|_| pseudo_random(&mut seed)).collect();
                let (mut expected, mut pf_expected) = (base.clone(), 1.25);
                reference_update_one_real(msa, &mut expected, &slt, n_size, &mut pf_expected);
                let (mut actual, mut pf_actual) = (base.clone(), 1.25);
                let (mut vec1, mut vec2) = (vec![0.0; n_size], vec![0.0; n_size]);
                update_one_real(
                    0,
                    msa,
                    &mut actual,
                    &slt,
                    &mut vec1,
                    &mut vec2,
                    n_size,
                    &mut pf_actual,
                );
                // Both paths retain the same inner reduction order. Allow only
                // local arithmetic roundoff across scalar/SIMD and platforms.
                for (a, b) in actual
                    .iter()
                    .zip(&expected)
                    .chain(std::iter::once((&pf_actual, &pf_expected)))
                {
                    crate::numerical_comparison::assert_close(
                        *a,
                        *b,
                        64.0 * f64::EPSILON,
                        64.0 * f64::EPSILON,
                        "rank-one indexed reference",
                    );
                }
            }
        }
    }

    /// The register-blocked first pass (16-, 4- and 1-element tails) keeps the
    /// per-element C summation order, so it must reproduce the indexed loop exactly,
    /// including signed zeros. No tolerance: these are the same IEEE operations.
    #[test]
    fn register_blocked_rank_one_update_matches_indexed_reference_bitwise() {
        let mut seed = 11;
        for n_size in [16, 18, 20, 22, 36, 64, 128] {
            for msa in [0, n_size / 3, n_size - 1] {
                let mut base: Vec<f64> = (0..n_size * n_size)
                    .map(|_| pseudo_random(&mut seed))
                    .collect();
                // Exact zeros and negative zeros exercise the sign handling.
                base[1] = 0.0;
                base[n_size + 2] = -0.0;
                let mut slt: Vec<f64> = (0..n_size).map(|_| pseudo_random(&mut seed)).collect();
                slt[n_size - 1] = 0.0;
                let (mut expected, mut pf_expected) = (base.clone(), -0.75);
                reference_update_one_real(msa, &mut expected, &slt, n_size, &mut pf_expected);
                let (mut actual, mut pf_actual) = (base.clone(), -0.75);
                let (mut vec1, mut vec2) = (vec![f64::NAN; n_size], vec![f64::NAN; n_size]);
                update_one_real(
                    0,
                    msa,
                    &mut actual,
                    &slt,
                    &mut vec1,
                    &mut vec2,
                    n_size,
                    &mut pf_actual,
                );
                assert_eq!(
                    pf_actual.to_bits(),
                    pf_expected.to_bits(),
                    "n={n_size} msa={msa}"
                );
                for (k, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "n={n_size} msa={msa} entry {k}");
                }
            }
        }
    }

    #[test]
    fn fused_new_pf_m2_ip_matches_separate_kernels_bitwise() {
        let (n_site, n_elec) = (5, 2);
        let n_size = 2 * n_elec;
        let mut seed = 23;
        for n_qp in [1usize, 3, 4, 5, 8, 11] {
            let mut slater = SlaterElmFlat::<f64>::zeros(n_qp, n_site);
            for value in slater.as_mut_slice() {
                *value = pseudo_random(&mut seed);
            }
            let inv_stride = n_size * n_size + 1;
            let inv: Vec<f64> = (0..n_qp * inv_stride)
                .map(|_| pseudo_random(&mut seed))
                .collect();
            let pf: Vec<f64> = (0..n_qp).map(|_| pseudo_random(&mut seed)).collect();
            // One weight fewer than QPs once, to cover the `calculate_ip_real` guard.
            for n_weights in [n_qp, n_qp.saturating_sub(1)] {
                let weights: Vec<Complex64> = (0..n_weights)
                    .map(|_| Complex64::new(pseudo_random(&mut seed), 0.0))
                    .collect();
                let ele_idx = [4_i64, 0, 3, 1];
                for (ma, spin, new_site) in [(0usize, 0u8, 2_i64), (1, 1, 4), (0, 1, 0)] {
                    let msj = ma + spin as usize * n_elec;
                    let mut moved_idx = ele_idx;
                    moved_idx[msj] = new_site;
                    let mut new_pf = vec![0.0; n_qp];
                    calculate_new_pf_m2_real_flat(
                        ma,
                        spin,
                        &mut new_pf,
                        &moved_idx,
                        &slater,
                        &inv,
                        inv_stride,
                        &pf,
                        0,
                        n_qp,
                        n_site,
                        n_elec,
                    );
                    let mut expected = 0.0;
                    for (qp, value) in new_pf.iter().enumerate() {
                        if qp < weights.len() {
                            expected += weights[qp].re * value;
                        }
                    }
                    let actual = calculate_new_pf_m2_ip_real_flat(
                        ma,
                        spin,
                        (msj, new_site),
                        &ele_idx,
                        &slater,
                        &inv,
                        inv_stride,
                        &pf,
                        &weights,
                        n_site,
                        n_elec,
                    );
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "n_qp {n_qp}, weights {n_weights}"
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_new_pf_m2_matches_per_qp_reference_for_every_qp_count() {
        let (n_site, n_elec) = (4, 2);
        let n_size = 2 * n_elec;
        let n_site2 = 2 * n_site;
        let mut seed = 11;
        for n_qp in [1usize, 3, 4, 5, 8, 9] {
            let mut slater = SlaterElmFlat::<f64>::zeros(n_qp, n_site);
            for value in slater.as_mut_slice() {
                *value = pseudo_random(&mut seed);
            }
            let inv_stride = n_size * n_size + 1;
            let inv: Vec<f64> = (0..n_qp * inv_stride)
                .map(|_| pseudo_random(&mut seed))
                .collect();
            let pf: Vec<f64> = (0..n_qp).map(|_| pseudo_random(&mut seed)).collect();
            let ele_idx = [2_i64, 0, 3, 1];
            for (ma, spin) in [(0usize, 0u8), (1, 1)] {
                let mut actual = vec![0.0; n_qp];
                calculate_new_pf_m2_real_flat(
                    ma,
                    spin,
                    &mut actual,
                    &ele_idx,
                    &slater,
                    &inv,
                    inv_stride,
                    &pf,
                    0,
                    n_qp,
                    n_site,
                    n_elec,
                );
                let msa = ma + spin as usize * n_elec;
                let rsa = ele_idx[msa] as usize + spin as usize * n_site;
                for qp in 0..n_qp {
                    let mut ratio = 0.0;
                    for msj in 0..n_size {
                        let rsj = ele_idx[msj] as usize + if msj < n_elec { 0 } else { n_site };
                        ratio +=
                            inv[qp * inv_stride + msa * n_size + msj] * slater.get(qp, rsa, rsj);
                    }
                    assert_eq!(
                        actual[qp].to_bits(),
                        (-ratio * pf[qp]).to_bits(),
                        "qp {qp}/{n_qp}"
                    );
                }
                assert!(n_site2 > rsa);
            }
        }
    }

    use super::*;

    #[test]
    fn exchange_gather_preserves_asymmetry_and_uncontracted_zero_sign() {
        let mut slater = SlaterElmFlat::<f64>::zeros(2, 3);
        slater.set(1, 2, 3, -0.);
        slater.set(1, 2, 5, 7.);
        slater.set(1, 5, 2, -7.);
        slater.set(1, 3, 2, -0.);
        slater.set(1, 2, 1, -0.);
        slater.set(1, 1, 2, -0.);
        slater.set(1, 3, 3, -0.);
        let mut a = [0.; 4];
        let mut b = [0.; 4];
        for skew in [true, false] {
            if !skew {
                // The opposite column now has different values from
                // the requested row on both sides of the exchange.
                slater.set(1, 2, 5, 11.);
                slater.set(1, 3, 2, 9.);
            }
            assert_eq!(slater.skew_for_proposals(), skew);
            fill_vecs_normal_real(1, 2, 3, 0, &[2, 1, 0, 2], &slater, &mut a, &mut b, 3, 2);
            for (row, values) in [(2, a), (3, b)] {
                for (col, value) in [2, 1, 3, 5].into_iter().zip(values) {
                    let expected = slater.get(1, row, col);
                    if !skew || (row == 3 && col == 2) {
                        assert_eq!(value.is_sign_negative(), expected.is_sign_negative());
                    }
                    assert!((value - expected).abs() <= f64::EPSILON);
                }
            }
        }
    }

    /// The kernel equals the values of the authoritative C loops (compiled without FMA from
    /// `pfupdate_two_real.c:169-180`, `c_toolbox/two_hop_bilinear_449`) bit for bit.
    #[test]
    fn two_hop_bilinear_is_bit_identical_to_the_c_reduction() {
        let fixture = include_str!("../../../../tests/fixtures/pfaffian_cg/two_hop_bilinear.txt");
        let expected =
            include_str!("../../../../tests/fixtures/pfaffian_cg/two_hop_bilinear_c.txt");
        let mut lines = fixture
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let mut cases = 0;
        for row in expected.lines().filter(|l| !l.starts_with('#')) {
            let mut fields = row.split_whitespace();
            let n: usize = fields.next().unwrap().parse().unwrap();
            let bits = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
            assert_eq!(lines.next().unwrap().parse::<usize>().unwrap(), n);
            let values: Vec<f64> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| f64::from_bits(u64::from_str_radix(v, 16).unwrap()))
                .collect();
            let (m, a, b) = (
                &values[1..1 + n * n],
                &values[1 + n * n..1 + n * n + n],
                &values[1 + n * n + n..],
            );
            assert_eq!(
                two_hop_bilinear_real(m, 0, n, a, b).to_bits(),
                bits,
                "size {n}, case {cases}"
            );
            assert_eq!(two_hop_bilinear_fsz_real(m, 0, n, a, b).to_bits(), bits);
            cases += 1;
        }
        assert!(lines.next().is_none());
        assert!(cases >= 100, "{cases}");
    }

    /// The four-column interleaving is the plain nested loop, for every size and a base offset.
    #[test]
    fn two_hop_bilinear_interleaving_matches_the_plain_nested_loop_bitwise() {
        let mut seed = 99;
        for n in 1..=21 {
            let base = 3;
            let m: Vec<f64> = (0..base + n * n)
                .map(|_| pseudo_random(&mut seed))
                .collect();
            let a: Vec<f64> = (0..n).map(|_| pseudo_random(&mut seed)).collect();
            let b: Vec<f64> = (0..n).map(|_| pseudo_random(&mut seed)).collect();
            let mut plain = 0.0;
            for i in 0..n {
                let mut tmp = 0.0;
                for j in 0..n {
                    tmp += m[base + i * n + j] * a[j];
                }
                plain += b[i] * tmp;
            }
            assert_eq!(
                two_hop_bilinear_real(&m, base, n, &a, &b).to_bits(),
                plain.to_bits(),
                "n = {n}"
            );
        }
    }

    #[test]
    fn real_normal_smoke() {
        let n_site = 2;
        let n_elec = 1;
        let n_qp = 1;
        let n_size = 2;
        let ele_idx = vec![0, 1];
        let mut slater = SlaterElmFlat::<f64>::zeros(n_qp, n_site);
        slater.set(0, 0, 0, 1.0);
        slater.set(0, 0, 3, 2.0);
        let inv = vec![3.0, 5.0, 7.0, 11.0];
        let pf = vec![13.0];
        let mut out = vec![0.0];
        calculate_new_pf_m2_real_flat(
            0,
            0,
            &mut out,
            &ele_idx,
            &slater,
            &inv,
            n_size * n_size,
            &pf,
            0,
            1,
            n_site,
            n_elec,
        );
        // msa=0, rsa=0, rsj=(0,3): ratio=3*1 + 5*2 = 13; out=-13*13
        assert_eq!(out[0], -169.0);
    }

    #[test]
    fn real_update_inline_and_heap_workspaces_match_scalar_reference() {
        let mut seed = 19;
        for n in [4, 64, 128, 130] {
            let mut slater = SlaterElmFlat::<f64>::zeros(2, n);
            for value in slater.as_mut_slice() {
                *value = pseudo_random(&mut seed);
            }
            check_accepted_hop(&slater, n, 0, &mut seed);
        }
    }

    #[test]
    fn accepted_hop_uses_logical_rows_for_both_spins_after_skew_changes() {
        let mut seed = 29;
        for n in [14, 16, 18, 32, 34, 128, 130, 256] {
            let mut slater = SlaterElmFlat::<f64>::zeros(2, n);
            for qp in 0..2 {
                for j in 0..2 * n {
                    for i in 0..j {
                        let x = pseudo_random(&mut seed);
                        slater.set(qp, i, j, x);
                        slater.set(qp, j, i, -x);
                    }
                }
            }
            for spin in [0, 1] {
                check_accepted_hop(&slater, n, spin, &mut seed);
                // Break skew symmetry in the row read by the accepted hop.
                let row = n - 1 + spin as usize * n;
                let value = slater.get(1, row, 0);
                slater.set(1, row, 0, value + 1.0);
                check_accepted_hop(&slater, n, spin, &mut seed);
                slater.set(1, row, 0, value);
            }
        }
    }

    fn check_accepted_hop(slater: &SlaterElmFlat<f64>, n_size: usize, spin: u8, seed: &mut u64) {
        let n_elec = n_size / 2;
        let n_site = n_size;
        let n_qp = slater.n_qp_full();
        let stride = n_size * n_size + 1;
        let mut ele_idx: Vec<i64> = (0..n_size).map(|i| (i % n_elec) as i64).collect();
        let ma = n_elec - 1;
        let msa = ma + spin as usize * n_elec;
        ele_idx[msa] = (n_site - 1) as i64;
        let mut actual: Vec<f64> = (0..n_qp * stride).map(|_| pseudo_random(seed)).collect();
        let mut expected = actual.clone();
        let mut pf_actual = vec![1.25; n_qp];
        let mut pf_expected = pf_actual.clone();
        for qp in 0..n_qp {
            let row = ele_idx[msa] as usize + spin as usize * n_site;
            let slt: Vec<f64> = (0..n_size)
                .map(|j| {
                    let col = ele_idx[j] as usize + if j < n_elec { 0 } else { n_site };
                    slater.get(qp, row, col)
                })
                .collect();
            reference_update_one_real(
                msa,
                &mut expected[qp * stride..qp * stride + n_size * n_size],
                &slt,
                n_size,
                &mut pf_expected[qp],
            );
        }
        update_m_all_real_flat(
            ma,
            spin,
            &ele_idx,
            slater,
            &mut actual,
            stride,
            &mut pf_actual,
            0,
            n_qp,
            n_site,
            n_elec,
        );
        // The index-based reference follows the C order. Keep the existing roundoff bound.
        for (a, b) in actual
            .iter()
            .zip(&expected)
            .chain(pf_actual.iter().zip(&pf_expected))
        {
            crate::numerical_comparison::assert_close(
                *a,
                *b,
                64.0 * f64::EPSILON,
                64.0 * f64::EPSILON,
                "private update workspace",
            );
        }
    }
}
