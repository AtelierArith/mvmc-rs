//! See tests/fixtures/krylov_1160 for the diagnostic C executable.
use super::*;
use bounded::Bounded;
use mvmc_expert_parsers::{Spin, TransferTerm};

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

#[test]
fn stabilized_final_distinguishes_nodes_and_cancellation() {
    let input = std::fs::read_to_string(root().join("krylov_1160/controls.tsv")).unwrap();
    for line in input.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let value = |t: &str| Amplitude::new(C::from(t.parse::<f64>().unwrap()), 0.);
        let coeff = [value("1"), value("-1")];
        let basis = [1, 2, 3].map(|i| Bounded::pfaffian(value(f[i]), 0));
        let u = f[4].parse::<f64>().unwrap();
        let trial = bounded::combine(
            &basis,
            &coeff,
            "stabilized power-Lanczos failed: amplitude failure",
        )
        .unwrap();
        let decision = trial.accept(value("2"), u);
        match f[7] {
            "0" => assert_eq!(decision.unwrap().0, f[8] == "1", "{line}"),
            "1" => assert!(decision.err().unwrap().contains("invalid"), "{line}"),
            "5" => assert!(
                decision.err().unwrap().contains("amplitude failure"),
                "{line}"
            ),
            _ => panic!("unknown status {line}"),
        }
    }
}

struct Step {
    masks: [u64; 2],
    rng: [Rng; 3],
    uniform: f64,
    failed: bool,
}
thread_local! {static STEPS:std::cell::RefCell<Option<Vec<Step>>>=const{std::cell::RefCell::new(None)};}

pub(super) fn record(x: &[usize], y: &[usize], rng: [Rng; 3], uniform: f64, failed: bool) {
    STEPS.with_borrow_mut(|rows| {
        if let Some(rows) = rows {
            let masks = [x, y].map(|labels| labels.iter().fold(0u64, |m, i| m | (1 << i)));
            rows.push(Step {
                masks,
                rng,
                uniform,
                failed,
            });
        }
    });
}

#[test]
fn stabilized_final_cancellation_replays_c_draws() {
    let root = root();
    let base = root.join("lanczos2_809/real");
    let mut prepared = crate::prepare_phys_cal_from_namelist(
        base.join("namelist.def"),
        base.join("zqp_opt.dat"),
        "real",
        None,
    )
    .unwrap();
    let d = &mut prepared.data;
    d.modpara.lanczos_estimator_mode = 1;
    d.modpara.lanczos_step = 1;
    d.coulomb_intra_terms.clear();
    d.transfer_terms = (0..4)
        .map(|i| TransferTerm {
            site1: i,
            spin1: Spin::Up,
            site2: i,
            spin2: Spin::Up,
            value: if i == 0 { 1.5.into() } else { (-0.5).into() },
        })
        .collect();
    STEPS.with_borrow_mut(|s| *s = Some(Vec::new()));
    let result = crate::run::vmc_phys_cal_with_reducer_and_callback(
        prepared,
        None,
        &crate::SingleProcessReducer,
        None,
    );
    assert!(result.err().unwrap().contains("amplitude failure"));
    let rows = STEPS.with_borrow_mut(|s| s.take().unwrap());
    let expected = std::fs::read_to_string(root.join("krylov_1160/order1.tsv")).unwrap();
    assert_eq!(rows.len(), expected.lines().count());
    for (row, line) in rows.iter().zip(expected.lines()) {
        let f: Vec<_> = line.split_whitespace().collect();
        let get = |i: usize| f[i].parse::<u64>().unwrap();
        assert_eq!(row.masks, [get(2), get(3)]);
        for (rng, i) in row.rng.into_iter().zip([0, 8, 10]) {
            assert_eq!([rng.0, rng.1], [get(i), get(i + 1)]);
        }
        // Exact 53-bit SplitMix variate, independent of computed amplitudes.
        assert_eq!(row.uniform, f[4].parse::<f64>().unwrap());
        assert_eq!(row.failed, get(7) == 5);
    }
}

// Above the 32-epsilon error disks, but the low bit disappears in 1 + residual.
fn residual() -> f64 {
    2f64.powi(-40) + 2f64.powi(-55)
}

#[test]
fn stabilized_compensates_projection_and_rows_in_all_sectors() {
    let mut data = ExpertModeData::new();
    data.modpara.nsite = 4;
    data.modpara.nelec = 1;
    data.modpara.nmp_trans = 3;
    data.modpara.nsp_gauss_leg = 1;
    data.modpara.gc_init_nelec = 0;
    data.para_qp_trans = vec![C::ONE; 3];
    data.orbital_idx_matrix = Some(mvmc_expert_parsers::IndexTable::filled(4, 0));
    data.orbital_sgn_matrix = Some(mvmc_expert_parsers::IndexTable::filled(4, 1));
    crate::qp::init_qp_weight(&mut data);
    let mut state = VmcOptimizationState::zeros(4, 1, 0, 1, 3, 1, true, false);
    let table = &mut state.slater_matrix.slater_elm;
    // At (0 up, 0 down), sum 1, residual, -1 over three QP planes.
    // H moves the up electron to sites 1, 2, 3 with unit weights.
    // Only plane zero contributes to each child, in the same order.
    for (qp, a) in [1., residual(), -1.].into_iter().enumerate() {
        for (plane, site) in [(qp, 0), (0, qp + 1)] {
            table.set(plane, site, 4, C::from(a));
            table.set(plane, 4, site, C::from(-a));
        }
        let site = qp as i64 + 1;
        for (site1, site2) in [(0, site), (site, 0)] {
            data.transfer_terms.push(TransferTerm {
                site1,
                spin1: Spin::Up,
                site2,
                spin2: Spin::Up,
                value: -C::ONE,
            });
        }
    }
    let check = |model: &dyn Model| {
        let v = model.evaluate(&[0, 4], 1).unwrap();
        for z in v {
            // One logarithm/exponential at log magnitude about -28.
            assert!((z.as_complex() - residual()).norm() <= 32. * f64::EPSILON * residual());
        }
    };
    let canonical = |data: &ExpertModeData| {
        let independent = data.independent_lanczos();
        check(&canonical::Canonical {
            prime: independent.then(|| IndependentRows::new(data)),
            classic: (!independent).then(|| (ClassicRows::new(data), ClassicDiagonal::new(data))),
            data,
            planes: StabilizedPlanes::new(data, &state).unwrap(),
            cache: Default::default(),
        });
    };
    canonical(&data);
    data.ls_transfer_terms = data.transfer_terms.clone();
    canonical(&data);
    data.ls_transfer_terms.clear();
    data.modpara.grand_canonical = true;
    check(&crate::gc::stabilized::model(&data, &state).unwrap());
}

#[test]
fn stabilized_polynomial_compensates_both_components_and_preserves_zero_disks() {
    let exact = |z, scale| Bounded::pfaffian(Amplitude::new(z, scale), 0);
    let coeff = [Amplitude::new(C::ONE, 0.); 3];
    for scale in [-1000., 0., 1000.] {
        // Equal common exponents may lie outside the range of exp.
        let terms = [C::ONE, C::new(residual(), residual()), -C::ONE].map(|z| exact(z, scale));
        let sum = bounded::sum(&terms, &coeff).unwrap();
        let expected = C::new(residual(), residual());
        // Two log scale alignments at absolute exponents up to 1000.
        assert!((sum.value.materialize(-scale) - expected).norm() <= 4e-13 * expected.norm());
    }
    // A sub-ulp residual is unresolved. Both products and summation
    // contribute 32 eps per unit magnitude, then the discarded center
    // enlarges the radius. Even a zero center carries this into the next sum.
    let small = 2f64.powi(-60);
    let terms = [1., small, -1.].map(|x| exact(C::from(x), 0.));
    let sum = bounded::sum(&terms, &coeff).unwrap();
    assert!(sum.value.is_zero() && sum.unresolved());
    let radius = 4. * bounded::ROUND + small;
    assert!((sum.log_error.exp() - radius).abs() < 3e-14 * radius);
    let next = bounded::sum(&[sum, exact(C::from(small), 0.)], &coeff[..2]).unwrap();
    assert!(next.unresolved());
    let zero = bounded::sum(&[Bounded::ZERO], &coeff[..1]).unwrap();
    assert!(zero.value.is_zero() && !zero.unresolved());
}
