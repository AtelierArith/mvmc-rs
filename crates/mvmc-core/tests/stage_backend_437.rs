//! Issue #437: one layered backend object for production and the validation harness.

use mvmc_core::accel_validation::{reference_backend, reference_sr_s_g, replay, ReplayConfig};
use mvmc_core::measurement_batch::{parse_measurement_consumer, parse_measurement_pfaffian};
use mvmc_core::stage_backend::{acquire, PfaffianStages, PlaneOutcome, StageBackend, StageError};
use mvmc_core::tenferro_pfaffian::TenferroPfaffian;

#[test]
fn removed_c_order_selector_values_are_errors() {
    // Issue #775: the C-order stages are not selectable; the legacy CUDA stage backend was
    // removed (#643).
    for removed in ["c-order", "corder", "c", "cuda", "CUDA:3", "gpu"] {
        let err = parse_measurement_pfaffian(removed).unwrap_err();
        assert!(err.contains("is not one of calc-m-all, tenferro"), "{err}");
        let err = parse_measurement_consumer(removed).unwrap_err();
        assert!(err.contains("is not one of direct, tenferro"), "{err}");
    }
}

#[test]
fn reference_backend_provides_the_pfaffian_but_no_sr_stage() {
    let mut b = reference_backend();
    assert_eq!(b.label(), "reference-cpu");
    assert!(b.provider().contains("pfapack"), "{}", b.provider());
    // 4x4 skew-symmetric: pf = x01 x23 - x02 x13 + x03 x12 = 1*6 - 2*5 + 3*4 = 8
    let (x01, x02, x03, x12, x13, x23) = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
    let mut x = vec![0.0; 16];
    for (i, j, v) in [
        (0, 1, x01),
        (0, 2, x02),
        (0, 3, x03),
        (1, 2, x12),
        (1, 3, x13),
        (2, 3, x23),
    ] {
        x[i + j * 4] = v;
        x[j + i * 4] = -v;
    }
    let two = [x.clone(), x].concat();
    let out = b.pfaffian().pfaffian_inverse_batch(&two, 4, 2).unwrap();
    assert_eq!(out.outcome, vec![PlaneOutcome::Ok; 2]);
    for pf in &out.pf {
        assert!((pf - 8.0).abs() < 1e-12);
    }
    // Production SR runs on tenferro only (#775): the reference backend has no SR stage.
    let (o, e, w) = ([1.0, -1.0], [2.0, 4.0], [0.5, 0.5]);
    assert!(matches!(
        b.sr().sr_s_g(&o, 2, 1, &e, &w),
        Err(StageError::Unsupported(_))
    ));
    // The harness oracle: S and g of a one-parameter system from their defining sums.
    let sg = reference_sr_s_g(&o, 2, 1, &e, &w);
    assert!((sg.s[0] - 1.0).abs() < 1e-15 && (sg.g[0] + 1.0).abs() < 1e-15);
}

#[test]
fn zero_pivot_plane_is_reported_per_plane() {
    let mut p = TenferroPfaffian::default();
    let out = p.pfaffian_inverse_batch(&[0.0; 16], 4, 1).unwrap();
    assert!(matches!(out.outcome[0], PlaneOutcome::ZeroPivot { .. }));
    assert!(matches!(
        p.pfaffian_inverse(&[0.0; 16], 4),
        Err(StageError::Failed(_))
    ));
}

#[test]
fn tenferro_cpu_composite_provides_the_pfaffian_stage() {
    // Issue #613: the PfaPack extension operation in a prepared tenferro program.
    let mut b = StageBackend::tenferro_cpu().unwrap();
    let x = [0.0, -1.5, 1.5, 0.0];
    let out = b.pfaffian().pfaffian_inverse(&x, 2).unwrap();
    // Pf([[0, a], [-a, 0]]) = a and its inverse is [[0, -1/a], [1/a, 0]] (column-major);
    // the bounds allow one rounding of the reciprocal.
    assert!((out.pf - 1.5).abs() <= 2.0 * f64::EPSILON * 1.5);
    let want = [0.0, 1.0 / 1.5, -1.0 / 1.5, 0.0];
    for (got, want) in out.inv.iter().zip(want) {
        assert!((got - want).abs() <= 2.0 * f64::EPSILON, "{got} vs {want}");
    }
    // A singular plane is a numerical failure of the stage, not an unsupported capability.
    assert!(matches!(
        b.pfaffian().pfaffian_inverse(&[0.0; 4], 2),
        Err(StageError::Failed(_))
    ));
    assert!(
        b.provider().contains("mvmc.pfaffian-inverse.v1"),
        "{}",
        b.provider()
    );
}

/// Validated means deployed: the object production acquires is the object the harness
/// replays, and a replay through it matches the oracle.
#[test]
fn the_harness_drives_the_object_production_acquires() {
    let label = {
        let mut handle = acquire();
        let label = handle.backend().label();
        let rep = replay(handle.backend(), &ReplayConfig::default()).unwrap();
        assert!(rep.violations().is_empty(), "{:?}", rep.violations());
        assert!(rep.s.compared > 0 && rep.g.compared > 0);
        // the stats counter proves the very instance used by the harness is the shared one
        assert!(handle.sr().stats().is_some());
        label
    };
    assert_eq!(label, "tenferro-cpu");
    assert!(mvmc_core::stage_backend::tenferro_stats().is_some());
}
