// One reachable #809 BackFlow proposal with two equally weighted translations.
use mvmc_expert_parsers::{parse_expert_mode_files, ExpertModeData, QPTransEntry};
use num_complex::Complex64;
use std::path::Path;

pub const H: f64 = 2. * f64::EPSILON; // ulp(3)
pub const OLD: [i64; 4] = [0, 1, 2, 0];
pub const NEW: [i64; 4] = [0, 1, 2, 3];
// SFMT words 20..24 (zero based): electron, spin, destination, acceptance.
pub const HOP: [u32; 4] = [455_593_297, 3_564_348_894, 2_660_341_123, 2_974_020_523];

pub fn two_sectors() -> ExpertModeData {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backflow_805/inputs/namelist.def");
    let mut data = parse_expert_mode_files(input).unwrap();
    data.modpara.rnd_seed = 252_758;
    data.modpara.nex_update_path = 0;
    data.modpara.nvmc_warmup = 0;
    data.modpara.nvmc_sample = 1;
    data.modpara.nmp_trans = 2;
    data.n_qp_trans = 2;
    data.qp_trans_entries.push(QPTransEntry {
        weight: Complex64::ONE,
        site_map: vec![2, 3, 0, 1],
        site_sign: vec![1; 4],
    });
    data.para_qp_trans.push(Complex64::ONE);
    let bf = &mut data.backflow.as_mut().unwrap().params;
    bf.fill(Complex64::ZERO);
    bf[0] = Complex64::ONE;
    // Rows are up sites. Moving the second down electron 0 -> 3 gives
    // F0 = [[3,0],[3,2h]] -> [[3,3],[3,3+h]], F1 = diag(1,-4h) -> diag(1,-6h).
    // The unused 4 fixes the gauge. Pf([0 F; -F^T 0]) = -det(F).
    data.slater_params = [
        [0., 0., 3., 3.],
        [2. * H, 0., 3., 3. + H],
        [1., 0., 0., 0.],
        [0., -6. * H, -4. * H, 4.],
    ]
    .into_iter()
    .flatten()
    .map(Complex64::from)
    .collect();
    mvmc_expert_parsers::validate_backflow(&data).unwrap();
    mvmc_expert_parsers::utils::parameter_init::sync_modified_parameter(&mut data, false);
    mvmc_expert_parsers::utils::qp_weight::init_qp_weight(&mut data);
    data
}
