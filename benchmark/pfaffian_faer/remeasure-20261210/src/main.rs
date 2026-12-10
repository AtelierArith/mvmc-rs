//! Full Pfaffian + inverse rebuild on this host, three ways:
//! (A) PfaPack C-order dsktf2/zsktf2 + utu2pfa + utu2inv (BLAS on),
//! (B) colmat 0.34 (tenferro's faer) `pfaffian` + an independent partial-pivot LU inverse,
//! (C) the AtelierArith/faer fork's shared-factor `pfaffian_inverse` (via pfapack::faer_pfaffian).
use colmat::reborrow::{Reborrow, ReborrowMut};
use colmat::{MatMut, MatRef, Par};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use num_complex::Complex64;
use pfapack::faer_pfaffian::{
    ComplexPfaffianInverseWorkspace, RealPfaffianInverseWorkspace, Triangle,
};
use pfapack::{PivotIndex1Based, SqMat};
use std::hint::black_box;
use std::time::Instant;

fn median_us(reps: usize, mut run: impl FnMut()) -> f64 {
    for _ in 0..3 {
        run();
    }
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[reps / 2]
}

/// Same workload as crates/pfapack/examples/faer_rebuild_bench.rs.
fn input<T: Copy + Default>(
    n: usize,
    make: impl Fn(f64, f64) -> T,
    neg: impl Fn(T) -> T,
) -> Vec<T> {
    let mut a = vec![T::default(); n * n];
    for j in 0..n {
        for i in 0..j {
            let re = if i % 2 == 0 && j == i + 1 {
                8.0
            } else {
                ((i * 17 + j * 31) % 23) as f64 / 23.0 - 0.5
            };
            let v = make(re, ((i * 11 + j * 7) % 19) as f64 / 38.0);
            a[i + j * n] = v;
            a[j + i * n] = neg(v);
        }
    }
    a
}

macro_rules! colmat_pf_lu {
    ($t:ty) => {{
        |n: usize| {
            use colmat::linalg::lu::partial_pivoting::{factor, inverse};
            let req = StackReq::any_of(&[
                colmat::linalg::pfaffian::pfaffian_scratch::<$t>(n),
                factor::lu_in_place_scratch::<usize, $t>(
                    n,
                    n,
                    colmat::ParShape::Seq,
                    Default::default(),
                ),
                inverse::inverse_scratch::<usize, $t>(n, colmat::ParShape::Seq),
            ]);
            let mem = MemBuffer::new(req);
            let lu = vec![<$t>::default(); n * n];
            let out = vec![<$t>::default(); n * n];
            (mem, lu, out, vec![0usize; n], vec![0usize; n])
        }
    }};
}

fn run_colmat<T: colmat::traits::ComplexField + Copy>(
    a: &[T],
    n: usize,
    mem: &mut MemBuffer,
    lu: &mut [T],
    out: &mut [T],
    p: &mut [usize],
    pi: &mut [usize],
) -> T {
    use colmat::linalg::lu::partial_pivoting::{factor, inverse};
    let ar = MatRef::from_column_major_slice(a, n, n);
    let pf = colmat::linalg::pfaffian::pfaffian(ar, Par::Seq, MemStack::new(mem)).unwrap();
    lu.copy_from_slice(a);
    let mut lum = MatMut::from_column_major_slice_mut(lu, n, n);
    let (_, perm) = factor::lu_in_place(
        lum.rb_mut(),
        p,
        pi,
        Par::Seq,
        MemStack::new(mem),
        Default::default(),
    );
    let lur = lum.rb();
    inverse::inverse(
        MatMut::from_column_major_slice_mut(out, n, n),
        lur,
        lur,
        perm,
        Par::Seq,
        MemStack::new(mem),
    );
    pf
}

fn residual(a: &[f64], x: &[f64], n: usize, sign: f64) -> f64 {
    let mut m = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += a[i + k * n] * x[k + j * n];
            }
            let e = if i == j { sign } else { 0.0 };
            m = m.max((acc - e).abs());
        }
    }
    m
}

fn check() {
    let n = 64;
    let inp = input(n, |re, _| re, |v: f64| -v);
    let (mut mem, mut lu, mut out, mut p, mut pi) = colmat_pf_lu!(f64)(n);
    let pf_c = run_colmat(&inp, n, &mut mem, &mut lu, &mut out, &mut p, &mut pi);
    let mut ws = RealPfaffianInverseWorkspace::new(n);
    let mut outc = vec![0.0; n * n];
    let pf_f = ws.compute(&inp, &mut outc, Triangle::Lower).unwrap();
    let mut a = inp.clone();
    let mut work = vec![0.0; n * n];
    let mut vt = vec![0.0; n - 1];
    let mut piv = vec![PivotIndex1Based(0); n];
    let mut sm = SqMat::new(&mut a, n);
    pfapack::dsktf2(&mut sm, &mut piv).unwrap();
    let pf_p = pfapack::utu2pfa_real(&sm, &piv);
    pfapack::utu2inv_real(&mut sm, &piv, &mut vt, &mut SqMat::new(&mut work, n));
    eprintln!("check n=64: pf pfapack {pf_p:?} colmat {pf_c:?} fork {pf_f:?}");
    eprintln!("  A*X - I: colmat LU {:.1e}; fork {:.1e} (A*X + I {:.1e}); pfapack {:.1e} (A*X + I {:.1e})",
        residual(&inp, &out, n, 1.0), residual(&inp, &outc, n, 1.0), residual(&inp, &outc, n, -1.0), residual(&inp, &a, n, 1.0), residual(&inp, &a, n, -1.0));
}

fn main() {
    check();
    let reps = 41;
    println!("dtype,n,pfapack_us,colmat_pf_plus_lu_us,fork_shared_us,pfapack/colmat_lu,pfapack/fork_shared");
    for n in [16usize, 32, 64, 128, 256, 512] {
        let reps = if n >= 256 { 11 } else { reps };
        // real
        let inp = input(n, |re, _| re, |v: f64| -v);
        let mut a = inp.clone();
        let mut work = vec![0.0; n * n];
        let mut vt = vec![0.0; n - 1];
        let mut piv = vec![PivotIndex1Based(0); n];
        let mut ws = RealPfaffianInverseWorkspace::new(n);
        let mut outc = vec![0.0; n * n];
        let (mut mem, mut lu, mut out, mut p, mut pi) = colmat_pf_lu!(f64)(n);
        let mut ra = Vec::new();
        let mut rb = Vec::new();
        let mut rc = Vec::new();
        for _ in 0..3 {
            ra.push(median_us(reps, || {
                a.copy_from_slice(&inp);
                let mut sm = SqMat::new(&mut a, n);
                pfapack::dsktf2(&mut sm, &mut piv).unwrap();
                black_box(pfapack::utu2pfa_real(&sm, &piv));
                pfapack::utu2inv_real(&mut sm, &piv, &mut vt, &mut SqMat::new(&mut work, n));
                black_box(&a);
            }));
            rb.push(median_us(reps, || {
                black_box(run_colmat(
                    &inp, n, &mut mem, &mut lu, &mut out, &mut p, &mut pi,
                ));
                black_box(&out);
            }));
            rc.push(median_us(reps, || {
                black_box(ws.compute(&inp, &mut outc, Triangle::Lower).unwrap());
                black_box(&outc);
            }));
        }
        let m = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[1]
        };
        let (x, y, z) = (m(&mut ra), m(&mut rb), m(&mut rc));
        println!("f64,{n},{x:.3},{y:.3},{z:.3},{:.3},{:.3}", x / y, x / z);
        // complex
        let inp = input(n, Complex64::new, |v: Complex64| -v);
        let mut a = inp.clone();
        let mut work = vec![Complex64::default(); n * n];
        let mut vt = vec![Complex64::default(); n - 1];
        let mut ws = ComplexPfaffianInverseWorkspace::new(n);
        let mut outc = vec![Complex64::default(); n * n];
        let (mut mem, mut lu, mut out, mut p, mut pi) = colmat_pf_lu!(colmat::c64)(n);
        let inp_c: Vec<colmat::c64> = inp.iter().map(|v| colmat::c64::new(v.re, v.im)).collect();
        let mut ra = Vec::new();
        let mut rb = Vec::new();
        let mut rc = Vec::new();
        for _ in 0..3 {
            ra.push(median_us(reps, || {
                a.copy_from_slice(&inp);
                let mut sm = SqMat::new(&mut a, n);
                pfapack::zsktf2(&mut sm, &mut piv).unwrap();
                black_box(pfapack::utu2pfa_complex(&sm, &piv));
                pfapack::utu2inv_complex(&mut sm, &piv, &mut vt, &mut SqMat::new(&mut work, n));
                black_box(&a);
            }));
            rb.push(median_us(reps, || {
                black_box(run_colmat(
                    &inp_c, n, &mut mem, &mut lu, &mut out, &mut p, &mut pi,
                ));
                black_box(&out);
            }));
            rc.push(median_us(reps, || {
                black_box(ws.compute(&inp, &mut outc, Triangle::Lower).unwrap());
                black_box(&outc);
            }));
        }
        let (x, y, z) = (m(&mut ra), m(&mut rb), m(&mut rc));
        println!("c64,{n},{x:.3},{y:.3},{z:.3},{:.3},{:.3}", x / y, x / z);
    }
}
