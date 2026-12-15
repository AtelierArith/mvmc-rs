//! Compare the resident SR solve with public tenferro Cholesky.
use std::time::Instant;
use tenferro_ext::raw_exec::{raw_exec_counters, with_raw_exec};
use tenferro_gpu::cuda::{cuda_devices, download_tensor, upload_tensor, CudaEngine};
use tenferro_linalg::provider::LinalgBackend;
use tenferro_tensor::Tensor;

const SOLVES: usize = 16;

fn raw_solves(
    engine: &mut CudaEngine,
    matrix: &[f64],
    rhs: &[f64],
    want_info: [i32; 2],
) -> Vec<f64> {
    let n = rhs.len();
    let matrix_bytes = std::mem::size_of_val(matrix);
    let rhs_bytes = std::mem::size_of_val(rhs);
    let (a, b, work_a, work_b, work, work_len, info) =
        with_raw_exec(engine, "cholesky_bench.raw.prepare", |exec| {
            let a = exec.alloc_f64(matrix.len())?;
            let b = exec.alloc_f64(n)?;
            let work_a = exec.alloc_f64(matrix.len())?;
            let work_b = exec.alloc_f64(n)?;
            // SAFETY: all buffers have precisely the matrix, RHS or status lengths.
            unsafe {
                exec.upload(exec.ptr(&a)?, matrix)?;
                exec.upload(exec.ptr(&b)?, rhs)?;
                let work_len = exec.dpotrf_workspace(exec.ptr(&work_a)?, n)?;
                Ok((
                    a,
                    b,
                    work_a,
                    work_b,
                    exec.alloc_f64(work_len)?,
                    work_len,
                    exec.alloc_bytes(8)?,
                ))
            }
        })
        .unwrap();
    let mut repeats = Vec::new();
    for repeat in 0..=7 {
        let counters = raw_exec_counters();
        let start = Instant::now();
        with_raw_exec(engine, "cholesky_bench.raw.run", |exec| {
            let work_a = exec.ptr(&work_a)?;
            let work_b = exec.ptr(&work_b)?;
            // SAFETY: the copies and in-place cuSOLVER writes use the allocated
            // addresses above and are ordered on one stream.
            unsafe {
                for _ in 0..SOLVES {
                    exec.copy_device(work_a, exec.ptr(&a)?, matrix_bytes)?;
                    exec.copy_device(work_b, exec.ptr(&b)?, rhs_bytes)?;
                    exec.dpotrf_solve(
                        work_a,
                        work_b,
                        n,
                        exec.ptr(&work)?,
                        work_len,
                        exec.ptr(&info)?,
                    )?;
                }
            }
            Ok(())
        })
        .unwrap();
        let elapsed = start.elapsed();
        let traffic = raw_exec_counters() - counters;
        assert_eq!(
            (
                traffic.upload_calls,
                traffic.download_calls,
                traffic.synchronizations
            ),
            (0, 0, 1)
        );
        if repeat != 0 {
            repeats.push(elapsed.as_secs_f64() * 1e6 / SOLVES as f64);
        }
    }
    repeats.sort_by(f64::total_cmp);
    eprintln!("n={n} raw upper potrf+potrs: {:.3} us/solve, no timed transfers, 1 sync per {SOLVES} solves", repeats[3]);
    with_raw_exec(engine, "cholesky_bench.raw.read", |exec| {
        let mut got_info = [0; 2];
        let mut solution = vec![0.0; n];
        // SAFETY: destinations span the two device status words and one RHS.
        unsafe {
            exec.download(&mut got_info, exec.ptr(&info)?)?;
            if want_info == [0, 0] {
                exec.download(&mut solution, exec.ptr(&work_b)?)?;
            }
        }
        assert_eq!(got_info, want_info);
        Ok(solution)
    })
    .unwrap()
}

fn public_solve(engine: &mut CudaEngine, matrix: &Tensor, rhs: &Tensor) -> Tensor {
    let lower = engine.cholesky(matrix).unwrap();
    let forward = engine
        .triangular_solve(&lower, rhs, true, true, false, false)
        .unwrap();
    engine
        .triangular_solve(&lower, &forward, true, true, true, false)
        .unwrap()
}

#[test]
#[ignore = "requires CUDA for the resident SR Cholesky comparison"]
fn resident_cholesky_public_api_comparison() {
    let mut engine = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    let close = |actual: &[f64], expected: &[f64]| {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            // These strictly diagonally dominant SPD systems are well conditioned.
            assert!((a - b).abs() <= 2e-12 * (1.0 + b.abs()), "{a} vs {b}");
        }
    };

    for n in [64usize, 256, 768] {
        let mut matrix = vec![0.0; n * n];
        let expected: Vec<_> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut rhs = vec![0.0; n];
        for col in 0..n {
            for row in 0..n {
                let a = if row == col {
                    2.0
                } else {
                    0.125 / (1 + row.abs_diff(col)) as f64
                };
                matrix[row + col * n] = a;
                rhs[row] += a * expected[col];
            }
        }
        let raw_solution = raw_solves(&mut engine, &matrix, &rhs, [0, 0]);
        close(&raw_solution, &expected);
        let a = upload_tensor(
            engine.runtime(),
            &Tensor::from_vec_col_major([n, n], matrix).unwrap(),
        )
        .unwrap();
        let b = upload_tensor(
            engine.runtime(),
            &Tensor::from_vec_col_major([n, 1], rhs).unwrap(),
        )
        .unwrap();
        let mut repeats = Vec::new();
        let mut solution = None;
        for repeat in 0..=7 {
            let start = Instant::now();
            for _ in 0..SOLVES {
                solution = Some(public_solve(&mut engine, &a, &b));
            }
            engine.runtime().synchronize().unwrap();
            if repeat != 0 {
                repeats.push(start.elapsed().as_secs_f64() * 1e6 / SOLVES as f64);
            }
        }
        repeats.sort_by(f64::total_cmp);
        eprintln!(
            "n={n} public lower cholesky+triangular solves: {:.3} us/solve",
            repeats[3]
        );
        let result = download_tensor(engine.runtime(), &solution.unwrap())
            .unwrap()
            .into_typed::<f64>()
            .unwrap();
        close(result.host_data().unwrap(), &raw_solution);
    }

    // Only the upper triangle is authoritative in the current resident SR ABI.
    let upper_only = [2.0, 100.0, 0.25, 2.0];
    let raw_solution = raw_solves(&mut engine, &upper_only, &[2.25, 2.25], [0, 0]);
    close(&raw_solution, &[1.0, 1.0]);
    let a = upload_tensor(
        engine.runtime(),
        &Tensor::from_vec_col_major([2, 2], upper_only.to_vec()).unwrap(),
    )
    .unwrap();
    let error = engine.cholesky(&a).unwrap_err().to_string();
    assert!(error.contains("converge"), "{error}");
    eprintln!(
        "upper-only control: public lower Cholesky fails before returning a device factor: {error}"
    );
    raw_solves(&mut engine, &[1.0, 0.0, 0.0, -1.0], &[1.0, 1.0], [2, 0]);
}
