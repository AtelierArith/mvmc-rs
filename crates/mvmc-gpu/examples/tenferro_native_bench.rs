//! Time a complete host reference call on the #914 planes. See gpu-readiness.md §11.5.

use mvmc_gpu::testkit::{random_planes, TestScalar};
use mvmc_gpu::{pfaffian_inverse_batched, Backend, PlaneStatus};
use num_complex::Complex64;
use std::{hint::black_box, time::Instant};

fn measure<T: TestScalar>(n: usize, planes: usize, calls: usize) {
    let input = random_planes::<T>(n, planes, 11 + n as u64);
    let run = || pfaffian_inverse_batched(&Backend::TenferroNative, &input, n, 1, planes).unwrap();
    assert!(run().status.iter().all(|s| *s == PlaneStatus::Ok));
    let start = Instant::now();
    for _ in 0..calls {
        black_box(run());
    }
    println!(
        "{:.6} ms/call",
        start.elapsed().as_secs_f64() * 1e3 / calls as f64
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dtype = args.next().expect("expected f64 or c64");
    let mut next = || {
        args.next()
            .expect("expected n planes calls")
            .parse::<usize>()
            .unwrap()
    };
    let (n, planes, calls) = (next(), next(), next());
    assert!(planes > 0 && calls > 0);
    match dtype.as_str() {
        "f64" => measure::<f64>(n, planes, calls),
        "c64" => measure::<Complex64>(n, planes, calls),
        _ => panic!("expected f64 or c64"),
    }
}
