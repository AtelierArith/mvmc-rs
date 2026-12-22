//! Driver-free checks for the Rust device image.
//!
//! The launch contract in tests/fixtures/kernel_abi.txt was transcribed from
//! the CUDA declarations and embedded test probes in 7fb5b9e6. A pointer is
//! p, a 32/64-bit integer is i/l and a 32/64-bit float is f/d. Signedness
//! does not change a scalar's parameter slot.
//!
//! The new image has a separate entry for independent chains and for the
//! explicit FMA control. The potential probe has a unique name. The dense
//! endpoint probe takes the number of sites as its final i32, formerly a
//! source constant. The four streamed kernels also export a wide entry
//! with the same arguments above 512 sites. No-op module cache tests
//! share retain_test_module.

use super::DEVICE_PTX;
use std::collections::BTreeMap;

fn slot(parameter: &str) -> char {
    let mut words = parameter.split_whitespace();
    assert_eq!(words.next(), Some(".param"), "{parameter}");
    let ty = words.next().unwrap();
    match (ty, words.next()) {
        (".u64", Some(".ptr")) => 'p',
        (".u64" | ".b64", _) => 'l',
        (".u32" | ".b32", _) => 'i',
        (".f64", _) => 'd',
        (".f32", _) => 'f',
        _ => panic!("unrecognized PTX kernel parameter {parameter}"),
    }
}

#[test]
fn compiled_entries_match_the_launch_contract() {
    let mut entries = BTreeMap::new();
    for entry in DEVICE_PTX.split(".visible .entry ").skip(1) {
        let (name, rest) = entry.split_once('(').unwrap();
        let (params, _) = rest.split_once(')').unwrap();
        let signature: String = params
            .split(',')
            .filter(|p| !p.trim().is_empty())
            .map(slot)
            .collect();
        assert!(
            entries.insert(name, signature).is_none(),
            "duplicate {name}"
        );
    }
    for line in include_str!("../tests/fixtures/kernel_abi.txt").lines() {
        let (name, signature) = line.strip_suffix(')').unwrap().split_once('(').unwrap();
        assert_eq!(entries.remove(name).as_deref(), Some(signature), "{name}");
    }
    assert!(entries.is_empty(), "unreviewed entry points {entries:?}");
}

#[test]
fn device_image_is_self_contained() {
    // Only the driver-provided dynamic shared memory region is external.
    // A call to a missing math routine would otherwise fail on first load.
    for line in DEVICE_PTX.lines().map(str::trim) {
        assert!(!line.starts_with(".extern .func"), "unresolved {line}");
        // A panic on one lane would strand its peers at a barrier. Check
        // the optimized image, including inlined device dependencies.
        assert!(!line.starts_with("trap;"), "unexpected trap in device code");
    }
}
