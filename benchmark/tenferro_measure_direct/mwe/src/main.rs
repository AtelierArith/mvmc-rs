//! Does a tenferro CPU op leave the upper AVX state dirty, slowing later SSE code?
use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{DotGeneralConfig, TypedTensorView};

/// Plain SSE2 code (the default x86_64 target): independent scalar loads and arithmetic,
/// the kind of code whose non-VEX writes merge into a dirty upper register state.
#[inline(never)]
fn sse_work(x: &[f64]) -> f64 {
    let mut total = 0.0;
    for r in 0..200 {
        let s = 1.0 + r as f64 * 1e-6;
        let mut acc = [0.0f64; 4];
        for c in x.chunks_exact(4) {
            acc[0] += black_box(c[0]) * s;
            acc[1] += black_box(c[1]) / s;
            acc[2] += black_box(c[2]).sqrt();
            acc[3] += black_box(c[3]) as i64 as f64;
        }
        total += acc.iter().sum::<f64>();
    }
    total
}

fn time_sse(x: &[f64]) -> f64 {
    let t = Instant::now();
    black_box(sse_work(black_box(x)));
    t.elapsed().as_secs_f64() * 1e3
}

fn vzeroupper() {
    unsafe { std::arch::asm!("vzeroupper") };
}

fn main() {
    let x: Vec<f64> = (0..10_000).map(|k| (k % 7) as f64).collect();
    let mut eng = CpuEngine::serial();
    let (m, k) = (47usize, 32usize);
    let a: Vec<f64> = (0..m * 8 * k).map(|i| (i % 5) as f64).collect();
    let w: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let cases: Vec<(&str, Box<dyn Fn(&mut CpuEngine)>)> = vec![
        ("nothing", Box::new(|_e: &mut CpuEngine| {})),
        ("batched dot_general", Box::new(|e: &mut CpuEngine| {
            let s = [m, 8, k];
            let t = TypedTensorView::from_col_major(&s, &a).unwrap();
            let cfg = DotGeneralConfig { lhs_contracting_dims: [2].into_iter().collect(), rhs_contracting_dims: [2].into_iter().collect(), lhs_batch_dims: (0..2).collect(), rhs_batch_dims: (0..2).collect() };
            black_box(t.dot_general(&t, cfg, e).unwrap());
        })),
        ("mul (broadcast)", Box::new(|e: &mut CpuEngine| {
            let s = [m, 8];
            let t = TypedTensorView::from_col_major(&s, &a[..m * 8]).unwrap();
            let q = [8usize];
            let wt = TypedTensorView::from_col_major(&q, &w).unwrap();
            black_box(t.mul(&wt, e).unwrap());
        })),
        ("neg", Box::new(|e: &mut CpuEngine| {
            let s = [m, 8];
            let t = TypedTensorView::from_col_major(&s, &a[..m * 8]).unwrap();
            black_box(t.neg(e).unwrap());
        })),
        ("matrix-vector dot_general", Box::new(|e: &mut CpuEngine| {
            let s = [m, 8];
            let t = TypedTensorView::from_col_major(&s, &a[..m * 8]).unwrap();
            let q = [8usize];
            let wt = TypedTensorView::from_col_major(&q, &w).unwrap();
            let cfg = DotGeneralConfig { lhs_contracting_dims: [1].into_iter().collect(), rhs_contracting_dims: [0].into_iter().collect(), lhs_batch_dims: Default::default(), rhs_batch_dims: Default::default() };
            black_box(t.dot_general(&wt, cfg, e).unwrap());
        })),
    ];
    println!("avx {} avx512f {}", std::is_x86_feature_detected!("avx"), std::is_x86_feature_detected!("avx512f"));
    for (name, op) in &cases {
        let mut plain = Vec::new();
        let mut cleared = Vec::new();
        for _ in 0..15 {
            vzeroupper();
            op(&mut eng);
            plain.push(time_sse(&x));
            op(&mut eng);
            vzeroupper();
            cleared.push(time_sse(&x));
        }
        plain.sort_by(f64::total_cmp);
        cleared.sort_by(f64::total_cmp);
        println!("{name:28} SSE loop after op: {:.2} ms | after op + vzeroupper: {:.2} ms", plain[7], cleared[7]);
    }
}
