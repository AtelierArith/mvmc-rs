use std::cell::RefCell;

use super::*;

#[derive(Debug)]
struct MockSeedReducer {
    root: bool,
    broadcast: RefCell<Result<[i64; 2], String>>,
}

impl Reducer for MockSeedReducer {
    fn seed_offset(&self) -> usize {
        3
    }
    fn broadcast_i64(&self, _root: usize, values: &mut [i64]) -> Result<(), String> {
        let broadcast = self.broadcast.borrow().clone()?;
        values.copy_from_slice(&broadcast);
        Ok(())
    }

    fn allreduce_sum_f64(&self, _buf: &mut [f64]) {}
    fn allreduce_sum_c64(&self, _buf: &mut [Complex64]) {}
    fn allreduce_sum_i64(&self, _buf: &mut [i64]) {}

    fn is_output_root(&self) -> bool {
        self.root
    }
}

#[test]
fn seed_conversion_rejects_values_outside_julia_uint32_range() {
    for seed in [-1, i64::from(u32::MAX) + 1] {
        assert!(seeded_rng(seed).is_err(), "SFMT.jl UInt32 rejects {seed}");
    }
    assert!(seeded_rng(0).is_ok());
    assert!(seeded_rng(i64::from(u32::MAX)).is_ok());
}

// Julia test_unit_parallel.jl: resolve_rnd_seed C parity.
#[test]
fn resolve_seed_matches_julia_serial_and_group_policy() {
    for (input, explicit, group, expected) in [
        (FALLBACK_SEED, None, 0, 11272),
        (0, None, 0, 0),
        (123, None, 0, 123),
        (-1, None, 0, 1700000000),
        (123, Some(777), 0, 777),
        (-1, Some(777), 0, 777),
        (100, None, 3, 103),
        (-1, None, 3, 1700000003),
    ] {
        assert_eq!(
            resolve_seed_with_reducer(input, explicit, group, &SingleProcessReducer, || {
                Ok(1700000000)
            })
            .unwrap()
            .local,
            expected
        );
    }
}

#[test]
fn clock_is_only_read_for_negative_modpara_without_override() {
    assert_eq!(
        resolve_seed_with_reducer(0, None, 0, &SingleProcessReducer, || {
            panic!("unneeded clock read")
        })
        .unwrap()
        .local,
        0
    );
    assert_eq!(
        resolve_seed_with_reducer(-1, Some(7), 0, &SingleProcessReducer, || {
            panic!("override reads clock")
        })
        .unwrap()
        .local,
        7
    );
    assert!(
        resolve_seed_with_reducer(-1, None, 0, &SingleProcessReducer, || {
            Err("clock failed".into())
        })
        .is_err()
    );
}

#[test]
fn negative_seed_uses_one_root_clock_even_when_ranks_start_late() {
    let root = MockSeedReducer {
        root: true,
        broadcast: RefCell::new(Ok([0, 1_700_000_000])),
    };
    let non_root = MockSeedReducer {
        root: false,
        broadcast: RefCell::new(Ok([0, 1_700_000_000])),
    };
    assert_eq!(
        resolve_seed_with_reducer(-1, None, 0, &root, || Ok(1_700_000_000))
            .unwrap()
            .local,
        1_700_000_000
    );
    assert_eq!(
        resolve_seed_with_reducer(-1, None, 0, &non_root, || {
            panic!("a late rank must not read its local clock")
        })
        .unwrap()
        .local,
        1_700_000_000
    );
}

#[test]
fn broadcast_base_seed_precedes_group_offset() {
    let reducer = MockSeedReducer {
        root: false,
        broadcast: RefCell::new(Ok([0, 1_700_000_000])),
    };
    assert_eq!(
        resolve_seed_with_reducer(-1, None, 3, &reducer, || unreachable!())
            .unwrap()
            .local,
        1_700_000_003
    );
}

#[test]
fn clock_and_broadcast_failures_are_returned_before_rng_initialization() {
    let clock_failure = MockSeedReducer {
        root: false,
        broadcast: RefCell::new(Ok([1, 0])),
    };
    assert_eq!(
        resolve_seed_with_reducer(-1, None, 0, &clock_failure, || unreachable!()).unwrap_err(),
        "cannot resolve time-based RndSeed collectively"
    );

    let broadcast_failure = MockSeedReducer {
        root: true,
        broadcast: RefCell::new(Err("collective conversion failed".into())),
    };
    assert_eq!(
        resolve_seed_with_reducer(-1, None, 0, &broadcast_failure, || Ok(1)).unwrap_err(),
        "collective conversion failed"
    );
}

#[test]
fn invalid_seed_conversion_is_checked_collectively() {
    assert!(seeded_rng_with_reducer(-1, &SingleProcessReducer).is_err());
    assert!(seeded_rng_with_reducer(i64::from(u32::MAX) + 1, &SingleProcessReducer).is_err());
}

#[test]
fn resolved_seed_stream_matches_julia_sfmt_full_block() {
    // SFMT.jl at the pinned Julia v0.5.0 revision. Hash every word
    // of a full 624-word SFMT block; do not compare sample averages.
    for (input, explicit, group, expected_hash) in [
        (11272, None, 0, 6236248514720008343_u64),
        (0, None, 0, 859227577111010836),
        (123, None, 0, 3014287863449549136),
        (-1, None, 0, 2984471086139650888),
        (-1, Some(777), 0, 18056312496568059157),
        (100, None, 3, 8720158099669028788),
        (-1, None, 3, 8638024564356521936),
    ] {
        let seed = resolve_seed_with_reducer(input, explicit, group, &SingleProcessReducer, || {
            Ok(1700000000)
        })
        .unwrap()
        .local;
        let mut rng = seeded_rng(seed).unwrap();
        let mut hash = 0xcbf29ce484222325_u64;
        for _ in 0..624 {
            hash = (hash ^ u64::from(rng.gen_rand32())).wrapping_mul(0x100000001b3);
        }
        assert_eq!(hash, expected_hash, "resolved seed {seed}");
    }
}

#[test]
fn stabilized_physcal_uses_broadcast_base_while_sfmt_uses_group_offset() {
    let reducer = MockSeedReducer {
        root: false,
        broadcast: RefCell::new(Ok([0, 1_700_000_000])),
    };
    for (explicit, base) in [(None, 1_700_000_000), (Some(0), 0), (Some(42), 42)] {
        let mut data = ExpertModeData::new();
        data.modpara.lanczos_mode = 1;
        data.modpara.lanczos_estimator_mode = 1;
        data.modpara.rnd_seed = -1;
        let mut stream = phys_cal_rng(&mut data, explicit, &reducer).unwrap();
        assert_eq!(data.modpara.rnd_seed, base);
        let mut expected = Sfmt19937Rng::new(base as u32 + 3);
        for _ in 0..624 {
            assert_eq!(stream.gen_rand32(), expected.gen_rand32());
        }
    }
}
