//! Shared, input-ordered packing for both resident PhysCal ensembles.
pub(crate) fn tables(
    data: &mvmc_core::ExpertModeData,
    ns: usize,
) -> Result<(Vec<i32>, Vec<f64>), String> {
    let lattice = data
        .lattice
        .as_ref()
        .ok_or("Twist requires Lattice coordinates")?;
    let mut indices = Vec::new();
    let mut phases = Vec::new();
    for row in &data.twist {
        if row.len() != 2 * ns {
            return Err("Twist requires one row per spin orbital".into());
        }
        for term in row {
            if term.site >= ns || term.spin > 1 {
                return Err("invalid Twist spin orbital".into());
            }
            indices.push(
                i32::try_from(term.site + term.spin * ns).map_err(|_| "Twist index overflow")?,
            );
            let [x, y, z, _] = *lattice
                .coordinates
                .get(term.site)
                .ok_or("missing Twist coordinate")?;
            let [wx, wy, wz] = term.phase;
            let turns = (f64::from(x) * wx + f64::from(y) * wy) + f64::from(z) * wz;
            if !turns.is_finite() {
                return Err("nonfinite Twist phase".into());
            }
            phases.push(turns);
        }
    }
    Ok((indices, phases))
}
