use super::*;
use tenferro_ext::raw_exec::{raw_exec_counters, with_raw_exec};
use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

const ORBITALS: usize = 6;
const STRIDE: usize = 1 + 2 * ORBITALS;

struct Case {
    initial: Vec<i32>,
    tape: [u32; 4],
    endpoint: [f64; 5],
    proposed: [i32; STRIDE],
    moves: [i32; 3],
    probabilities: [f64; 2],
    decision: i32,
}

fn fixture() -> Vec<Case> {
    include_str!("../../../../tests/fixtures/gc_822/general_proposals.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let count: usize = fields.next().unwrap().parse().unwrap();
            let ordered: [i32; ORBITALS] = array(&mut fields);
            let tape = array(&mut fields);
            let endpoint = array(&mut fields);
            let moves = array(&mut fields);
            let probabilities = array(&mut fields);
            let decision = fields.next().unwrap().parse().unwrap();
            let proposed = array(&mut fields);
            assert!(fields.next().is_none());
            Case {
                initial: ordered[..count].to_vec(),
                tape,
                endpoint,
                proposed,
                moves,
                probabilities,
                decision,
            }
        })
        .collect()
}

fn array<T: std::str::FromStr, const N: usize>(
    fields: &mut std::str::SplitAsciiWhitespace<'_>,
) -> [T; N] {
    std::array::from_fn(|_| fields.next().unwrap().parse().ok().unwrap())
}

fn upload<T: Copy>(exec: &RawExec<'_, '_>, values: &[T]) -> Result<DeviceBuffer> {
    let buffer = exec.alloc_bytes(std::mem::size_of_val(values))?;
    // SAFETY: exact-size allocation and the raw scope retains the destination.
    unsafe { exec.upload(exec.ptr(&buffer)?, values)? };
    Ok(buffer)
}

fn download<T: Copy + Default>(exec: &RawExec<'_, '_>, buffer: &DeviceBuffer) -> Result<Vec<T>> {
    let mut values = vec![T::default(); buffer.byte_len() / size_of::<T>()];
    // SAFETY: download consumes the exact allocation and completes before use.
    unsafe { exec.download(&mut values, exec.ptr(buffer)?)? };
    Ok(values)
}

#[test]
#[ignore = "requires CUDA; compares variable-sector proposals and commits with C mVMC 1.5.0"]
fn fixed_general_proposals_and_commits_match_c() {
    let cases = fixture();
    let initial: Vec<_> = cases.iter().map(|case| case.initial.as_slice()).collect();
    let words: Vec<_> = cases.iter().flat_map(|case| case.tape).collect();
    let endpoints: Vec<_> = cases.iter().flat_map(|case| case.endpoint).collect();
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.fixed_moves", |exec| {
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0]]).is_err());
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0, 0]]).is_err());
        assert!(GeneralGcWalkers::new(exec, ORBITALS / 2, &[&[0, ORBITALS as i32]]).is_err());
        let mut state = GeneralGcWalkers::new(exec, ORBITALS / 2, &initial)?;
        let words = upload(exec, &words)?;
        let endpoints = upload(exec, &endpoints)?;
        let original = download::<i32>(exec, state.current())?;
        let proposal = state.propose_with_tape(exec, &words)?;
        let candidates = download::<i32>(exec, proposal.candidate())?;
        let moves = download::<i32>(exec, proposal.moves())?;
        let probabilities = download::<f64>(exec, proposal.probabilities())?;
        let before = raw_exec_counters();
        proposal.commit(exec, &endpoints)?;
        assert_eq!(raw_exec_counters(), before);
        let committed = download::<i32>(exec, state.current())?;
        let decisions = download::<i32>(exec, state.decisions())?;
        for (w, case) in cases.iter().enumerate() {
            let row = w * STRIDE..(w + 1) * STRIDE;
            assert_eq!(moves[3 * w..3 * (w + 1)], case.moves);
            assert_eq!(candidates[row.clone()], case.proposed);
            for (&actual, expected) in probabilities[2 * w..2 * (w + 1)]
                .iter()
                .zip(case.probabilities)
            {
                assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
            }
            assert_eq!(decisions[w], case.decision);
            let expected = if case.decision == 1 {
                &case.proposed[..]
            } else {
                &original[row.clone()]
            };
            assert_eq!(&committed[row], expected);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
#[ignore = "requires CUDA; checks four XORWOW words per general GC walker and robust repeatability"]
fn general_gc_replay_preserves_xorwow_and_particle_moments() {
    let mut backend = CudaEngine::open(cuda_devices().unwrap()[0].id()).unwrap();
    with_raw_exec(&mut backend, "test.gc.xorwow", |exec| {
        const WALKERS: usize = 13;
        let rows: [&[i32]; WALKERS] = [&[4, 2]; WALKERS];
        let mut random = GeneralGcWalkers::new(exec, ORBITALS / 2, &rows)?;
        let mut replay = GeneralGcWalkers::new(exec, ORBITALS / 2, &rows)?;
        let mut first_rng = DeviceRng::new(exec, 79)?;
        let mut replay_rng = DeviceRng::new(exec, 79)?;
        let mut exact_tape = exec.alloc_bytes(WALKERS * 4 * size_of::<u32>())?;
        let endpoints = upload(exec, &[0.; WALKERS * 5])?;
        let mut particles = [0; 2];
        for _ in 0..20 {
            let before = raw_exec_counters();
            random
                .propose_random(exec, &mut first_rng)?
                .commit(exec, &endpoints)?;
            replay_rng.fill_u32(exec, &mut exact_tape, WALKERS * 4)?;
            replay
                .propose_with_tape(exec, &exact_tape)?
                .commit(exec, &endpoints)?;
            assert_eq!(raw_exec_counters(), before);
            let current = download::<i32>(exec, random.current())?;
            assert_eq!(current, download::<i32>(exec, replay.current())?);
            for row in current.as_chunks::<STRIDE>().0 {
                let n = row[0];
                assert!((0..=ORBITALS as i32).contains(&n) && n % 2 == 0);
                assert_eq!(n, row[1 + ORBITALS..].iter().sum());
                particles[0] += n;
                particles[1] += n * n;
            }
        }
        first_rng.fill_u32(exec, &mut random.tape, 16)?;
        replay_rng.fill_u32(exec, &mut exact_tape, 16)?;
        assert_eq!(
            download::<u32>(exec, &random.tape)?[..16],
            download::<u32>(exec, &exact_tape)?[..16],
        );
        assert!(particles[0] > 0 && particles[1] > particles[0]);
        Ok(())
    })
    .unwrap();
}
